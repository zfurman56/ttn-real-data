"""Parameter-level structure of the trained shared-core chains (uniform MPS LMs).

Gauges (every number is labelled):
  trained   = parameters as training left them
  minnorm   = least-norm point of the gauge orbit (gauge.min_norm_chain on {emb, A, h0, B_c}); B_c = B with every row centred
              across the 73 classes (the softmax shift B -> B + c 1^T is invisible, and centring is its norm-minimising choice)
  step0     = the rebuilt initial parameters (trained gauge of the init)
  gaugefree = eigenvalues of transfer matrices M_x, outputs of the model

Stationarity of the norm under the shared state gauge S = exp(eps X) (X symmetric) and the input-leg gauge T = exp(eps Y):
  d/deps ||S^-1 A_j S||^2 + ||h0 S||^2 + ||S^-1 B_c||^2  = 2 tr X [ G_out + h0 h0^T - G_in - B_c B_c^T ]
     G_in[i,i'] = sum_jk A_ijk A_i'jk  (in-state unfolding Gram),  G_out[k,k'] = sum_ij A_ijk A_ijk'  (out-state Gram)
  d/deps ||emb T||^2 + ||T^-1 A_{:,1:,:}||^2              = 2 tr Y [ emb^T emb - G_leg[1:,1:] ]
  -> balanced iff D_state = G_out + h0 h0^T - G_in - B_c B_c^T = 0 and D_leg = emb^T emb - G_leg[1:,1:] = 0.
  Note the shared core sees itself on both sides of the bond: the 'left' tensor's Gram is the out-state Gram of A (+ h0),
  the 'right' tensor's Gram is the in-state Gram of A (+ B). tr D_state = ||h0||^2 - ||B_c||^2.

Usage:
  python structure_chain_params.py part <run>     # one model -> cache (resumable; skips if cached)
  python structure_chain_params.py assemble       # cache -> report2/data/chain_params.json
  python structure_chain_params.py test           # quick sanity tests
"""
import json
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import analysis as AN
import data as D
import gauge as GA
import train as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report2", "data", "chain_params.json")
CACHE = os.environ.get("CHAIN_CACHE", "/tmp/claude-1000/-lambda-nfs-general-experiments/ba66bc31-a4c8-4451-a120-b6665fe0ddc0/scratchpad/chain_cache")

MAIN = "txt_mps_chi64_lr0.003_ce"
SEEDS = ["txt_mps_chi128_ce_lr0.001", "txt_mps_chi128_ce_lr0.001_s1", "txt_mps_chi128_ce_lr0.001_s2"]
SPECTRA_ONLY = ["txt_mps_chi32_lr0.003_ce", "txt_mps_chi256_lr0.001_ce"]
ALL = [MAIN] + SEEDS + SPECTRA_ONLY

N_EVAL = int(os.environ.get("CHAIN_NEVAL", 20000))         # val windows (n=16) for activations / deletion / leakage
T_MIN = 8               # positions t >= 8 (0-based index of the last consumed byte)
CTX = 20                # context string length shown on cards
N_CARDS = int(os.environ.get("CHAIN_NCARDS", 12))
N_FREQ = 45             # most frequent bytes for the gauge-free eigen analysis
N_REPEAT = 30


# ------------------------------------------------------------------------------------------------ utils
def r4(x):
    """Round to 4 significant digits, recursively; NaN/inf -> None."""
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        if not np.isfinite(x):
            return None
        return float(f"{x:.4g}")
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def vocab_info():
    meta = json.load(open(os.path.join(HERE, "data", "tinystories", "vocab.json")))
    voc = meta["vocab"]
    labels, raw = [], []
    for t in voc:
        if t == "<eos>":
            labels.append("¶"); raw.append(b"\xc2\xb6")
        elif t == "<unk>":
            labels.append("unk"); raw.append(b"?")
        elif t == "\n":
            labels.append("↵"); raw.append("↵".encode())
        elif t == " ":
            labels.append("␣"); raw.append(b" ")
        elif ord(t) >= 0x80:
            labels.append(f"x{ord(t):02x}"); raw.append(bytes([ord(t)]))
        else:
            labels.append(t); raw.append(t.encode())
    cls = []
    for t in voc:
        if t in ("<eos>", "\n", " "):
            cls.append("space")
        elif len(t) == 1 and t in "aeiou":
            cls.append("vowel")
        elif len(t) == 1 and "a" <= t <= "z":
            cls.append("consonant")
        elif len(t) == 1 and "A" <= t <= "Z":
            cls.append("capital")
        elif len(t) == 1 and t.isdigit():
            cls.append("digit")
        elif len(t) == 1 and ord(t) < 0x80 and t != "<unk>":
            cls.append("punct")
        else:
            cls.append("other")
    return labels, raw, cls


LABELS, RAW, CLASSES = vocab_info()
CLASS_NAMES = ["vowel", "consonant", "capital", "digit", "space", "punct", "other"]


def decode(ids):
    return b"".join(RAW[i] for i in ids).decode("utf-8", errors="replace")


def f64(p):
    return {k: np.asarray(v, np.float64) for k, v in p.items()}


def centre_B(p):
    q = dict(p)
    q["B"] = p["B"] - p["B"].mean(1, keepdims=True)
    return q


# ------------------------------------------------------------------------------------------------ forward (JAX, f32)
def _fwd(p, x, y, P, off, apply):
    """x [B,16], y [B]. After every step t with apply[t]: true state v -> |v| (P vhat + off[t]) (vhat = v/|v|), i.e.
    P = I - uu^T, off = 0 deletes direction u (identical to v <- P v); off[t] = mu_t u replaces the u-component of the normalised
    state by its mean (fluctuation-only deletion). Returns normalised states H [B,16,chi] and bits of the next byte [B,16]."""
    leaf = jnp.concatenate([jnp.ones(x.shape + (1,)), p["emb"][x]], -1)
    ln = jnp.log(jnp.linalg.norm(leaf, axis=-1))
    leafn = leaf / jnp.exp(ln)[..., None]
    tgt = jnp.concatenate([x[:, 1:], y[:, None]], 1)
    h = jnp.broadcast_to(p["h0"], (x.shape[0], p["h0"].shape[0]))
    lg = jnp.zeros(x.shape[0])

    def step(c, inp):
        h, lg = c
        lt, lnt, yt, ot, at = inp
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, p["A"])
        nv = jnp.linalg.norm(v, axis=-1) + 1e-30
        hn = v / nv[:, None]
        hm = jnp.where(at, hn @ P.T + ot[None], hn)
        nm = jnp.linalg.norm(hm, axis=-1) + 1e-30
        h, lg = hm / nm[:, None], lg + jnp.log(nv) + jnp.log(nm) + lnt
        out = (h @ p["B"]) * jnp.exp(jnp.clip(lg, -80, 80))[:, None]
        lp = jax.nn.log_softmax(out, -1)
        return (h, lg), (h, -jnp.take_along_axis(lp, yt[:, None], 1)[:, 0] / np.log(2))

    _, (H, bits) = jax.lax.scan(step, (h, lg), (jnp.swapaxes(leafn, 0, 1), ln.T, tgt.T, off, apply))
    return jnp.swapaxes(H, 0, 1), bits.T


_fwd_j = jax.jit(_fwd)


def forward(p, X, Y, P=None, off=None, steps=None, bs=2048, states=False):
    """steps: bool [16] where the modification applies (default all); off: [16, chi] or [chi] or None."""
    pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
    chi, n = pj["A"].shape[0], X.shape[1]
    P = jnp.eye(chi, dtype=jnp.float32) if P is None else jnp.asarray(P, jnp.float32)
    off = np.zeros((n, chi)) if off is None else np.broadcast_to(np.asarray(off), (n, chi))
    off = jnp.asarray(off, jnp.float32)
    ap = jnp.asarray(np.ones(n, bool) if steps is None else np.asarray(steps, bool))
    Hs, Bs = [], []
    for i in range(0, len(X), bs):
        H, b = _fwd_j(pj, jnp.asarray(X[i:i + bs]), jnp.asarray(Y[i:i + bs]), P, off, ap)
        Bs.append(np.asarray(b))
        if states:
            Hs.append(np.asarray(H))
    bits = np.concatenate(Bs)
    return (bits, np.concatenate(Hs)) if states else bits


def bpb_summary(bits):
    return {"bpb_t8": float(bits[:, T_MIN:].mean()), "bpb_last": float(bits[:, -1].mean()), "bpb_all": float(bits.mean())}


def last_logits(p, x):
    """Model logits after the full sequence x [B, L] (any L), mirroring models.mpslm_apply."""
    import models as M
    return np.asarray(M.mpslm_apply({k: jnp.asarray(v, jnp.float32) for k, v in p.items()}, jnp.asarray(x), False))


# ------------------------------------------------------------------------------------------------ 1. spectra / norms
def unfoldings(A):
    chi, d, _ = A.shape
    return {"in": A.reshape(chi, d * chi), "leg": A.transpose(1, 0, 2).reshape(d, chi * chi),
            "out": A.transpose(2, 0, 1).reshape(chi, chi * d)}


def hosvd(A):
    U = {}
    S = {}
    for k, M_ in unfoldings(A).items():
        u, s, _ = np.linalg.svd(M_, full_matrices=False)
        U[k], S[k] = u, s
    G = np.einsum("ijk,ia,jb,kc->abc", A, U["in"], U["leg"], U["out"], optimize=True)
    return U, S, G


def tucker_rebuild(G, U):
    return np.einsum("abc,ia,jb,kc->ijk", G, U["in"], U["leg"], U["out"], optimize=True)


def spectra(p):
    U, S, _ = hosvd(p["A"])
    Bc = p["B"] - p["B"].mean(1, keepdims=True)
    s_emb = np.linalg.svd(p["emb"], compute_uv=False)
    s_B = np.linalg.svd(Bc, compute_uv=False)
    s_Bu = np.linalg.svd(p["B"], compute_uv=False)
    out = {f"sv_{k}": S[k] for k in ("in", "leg", "out")}
    out.update(sv_emb=s_emb, sv_B=s_B, sv_B_uncentred=s_Bu)
    out["eff_rank"] = {k: AN.eff_rank(out[f"sv_{k}"]) for k in ("in", "leg", "out", "emb", "B")}
    # centred input leg: the constant channel j=0 dominates; also report the leg unfolding with A[:,0,:] removed
    s_leg_nc = np.linalg.svd(unfoldings(p["A"])["leg"][1:], compute_uv=False)
    out["sv_leg_noconst"] = s_leg_nc
    out["eff_rank"]["leg_noconst"] = AN.eff_rank(s_leg_nc)
    return out


def norms(p):
    Bc = p["B"] - p["B"].mean(1, keepdims=True)
    n = {"A": np.sum(p["A"] ** 2), "B": np.sum(Bc ** 2), "B_uncentred": np.sum(p["B"] ** 2), "h0": np.sum(p["h0"] ** 2),
         "emb": np.sum(p["emb"] ** 2)}
    n["total"] = n["A"] + n["B"] + n["h0"] + n["emb"]
    return {k: float(v) for k, v in n.items()}


def imbalance(p):
    """Gram mismatch across the state bond and the input leg (see module docstring); B centred."""
    A = p["A"]
    Bc = p["B"] - p["B"].mean(1, keepdims=True)
    Gin = np.einsum("ijk,ljk->il", A, A, optimize=True)
    Gout = np.einsum("ijk,ijl->kl", A, A, optimize=True)
    Gleg = np.einsum("ijk,ilk->jl", A, A, optimize=True)
    left = Gout + np.outer(p["h0"], p["h0"])
    right = Gin + Bc @ Bc.T
    Ds = left - right
    El = p["emb"].T @ p["emb"]
    Dl = El - Gleg[1:, 1:]
    Da = p["emb"].sum(0) - Gleg[0, 1:]   # affine (translation) stationarity term
    rel = lambda D_, a, b: float(np.linalg.norm(D_) / (0.5 * (np.linalg.norm(a) + np.linalg.norm(b))))
    return {"state_rel": rel(Ds, left, right), "leg_rel": rel(Dl, El, Gleg[1:, 1:]),
            "state_fro": float(np.linalg.norm(Ds)), "leg_fro": float(np.linalg.norm(Dl)),
            "state_eigs": np.sort(np.linalg.eigvalsh(Ds))[::-1], "leg_eigs": np.sort(np.linalg.eigvalsh(Dl))[::-1],
            "trace_state": float(np.trace(Ds)),
            "affine_rel": float(np.linalg.norm(Da) / (np.linalg.norm(p["emb"].sum(0)) + np.linalg.norm(Gleg[0, 1:]) + 1e-30) * 2),
            "tr_Gout_h0": float(np.trace(left)), "tr_Gin_B": float(np.trace(right)),
            "tr_embGram": float(np.trace(El)), "tr_Gleg_nc": float(np.trace(Gleg[1:, 1:])),
            # the naive A-only mismatch (ignores h0/B): G_out - G_in
            "A_only_rel": rel(Gout - Gin, Gout, Gin)}


def _min_norm_run(p, affine):
    from jax.experimental import enable_x64
    t0 = time.time()
    with enable_x64():
        q, info = GA.min_norm_chain(centre_B(f64(p)), iters=2000, tol=1e-12, affine=affine)
        q = {k: np.asarray(v, np.float64) for k, v in q.items()}
    return q, info, time.time() - t0


def min_norm(name, p):
    """Min-norm gauge of {emb, A, h0, B_c} over the full gauge group (state S, affine input leg e -> eT + c); x64, cached.
    The linear-leg min norm (earlier version) is stored alongside for comparison."""
    fn = os.path.join(CACHE, f"minnorm_aff_{name}.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in ("emb", "A", "h0", "B")}, json.loads(str(z["info"]))
    fl = os.path.join(CACHE, f"minnorm_{name}.npz")
    if os.path.exists(fl):
        z = np.load(fl); ql = {k: z[k] for k in ("emb", "A", "h0", "B")}; nl = json.loads(str(z["info"]))["norm_min"]
    else:
        ql, il, _ = _min_norm_run(p, False); nl = il["norm_min"]
        np.savez(fl, info=json.dumps({"norm_min": nl}), **ql)
    q, info, secs = _min_norm_run(p, True)
    info = {"norm_trained": info["norm_trained"], "norm_min": info["norm_min"], "norm_min_linear_leg": nl, "secs": secs,
            "affine": True, "c_norm": float(np.linalg.norm(info["c"])),
            "norm_trained_uncentredB": float(norms(p)["total"] - norms(p)["B"] + norms(p)["B_uncentred"]),
            "linear_vs_affine": {k: float(np.sum(ql[k] ** 2)) for k in ("emb", "A", "h0", "B")}}
    np.savez(fn, info=json.dumps(info), **q)
    return q, info


def charge(p0, p):
    """Gradient-flow charges in the trajectory's own coordinates (step 0 vs trained). The linear charges D_state, D_leg are exactly
    conserved by gradient flow (B centred is fine: B's row means m are GF-conserved by softmax-shift invariance, so BB^T - B_cB_c^T =
    V m m^T is constant). The affine part (translation e -> e + c) gives no conserved charge: its generator is not a gradient field;
    it only adds the stationarity condition sum_x emb(x) = G_leg[0,1:] at the min-norm point. Training used Adam, so D moves."""
    def mats(q):
        A = q["A"]; Bc = q["B"] - q["B"].mean(1, keepdims=True)
        Gin = np.einsum("ijk,ljk->il", A, A, optimize=True); Gout = np.einsum("ijk,ijl->kl", A, A, optimize=True)
        Gleg = np.einsum("ijk,ilk->jl", A, A, optimize=True)
        return {"state": Gout + np.outer(q["h0"], q["h0"]) - Gin - Bc @ Bc.T, "leg": q["emb"].T @ q["emb"] - Gleg[1:, 1:],
                "affine": q["emb"].sum(0) - Gleg[0, 1:], "scale_state": np.linalg.norm(Gout + np.outer(q["h0"], q["h0"])),
                "scale_leg": np.linalg.norm(Gleg[1:, 1:]), "B_rowmean": q["B"].mean(1)}
    a, b = mats(p0), mats(p)
    out = {}
    for k in ("state", "leg"):
        out[k] = {"eig_step0": np.sort(np.linalg.eigvalsh(a[k]))[::-1], "eig_trained": np.sort(np.linalg.eigvalsh(b[k]))[::-1],
                  "fro_step0": float(np.linalg.norm(a[k])), "fro_trained": float(np.linalg.norm(b[k])),
                  "fro_diff": float(np.linalg.norm(b[k] - a[k])), "gram_scale_step0": float(a[f"scale_{k}"]),
                  "gram_scale_trained": float(b[f"scale_{k}"])}
    out["affine"] = {"norm_step0": float(np.linalg.norm(a["affine"])), "norm_trained": float(np.linalg.norm(b["affine"])),
                     "note": "sum_x emb(x) - G_leg[0,1:]: stationarity term of the translation gauge, not a GF charge"}
    out["B_rowmean_norm"] = {"step0": float(np.linalg.norm(a["B_rowmean"])), "trained": float(np.linalg.norm(b["B_rowmean"])),
                             "note": "GF-conserved (softmax shift); moved by Adam"}
    return out


# ------------------------------------------------------------------------------------------------ 2. interpretability
def leafmat(p):
    return np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)  # [V, d]


def class_breakdown(s, freq):
    """Frequency-weighted class means of a centred byte score, and eta^2 (variance explained by class)."""
    w = freq / freq.sum()
    sc = s - np.sum(w * s)
    var = np.sum(w * sc ** 2) + 1e-30
    means, between = {}, 0.0
    for c in CLASS_NAMES:
        m = np.array([cl == c for cl in CLASSES])
        if w[m].sum() > 0:
            mu = np.sum(w[m] * sc[m]) / w[m].sum()
            means[c] = mu
            between += w[m].sum() * mu ** 2
    return {"class_mean": means, "eta2": between / var}


def sign_fix(v, w=None):
    """Sign so that the largest-|.| (weighted) entry is positive."""
    a = v if w is None else v * w
    return v * (1.0 if a[np.argmax(np.abs(a))] >= 0 else -1.0)


def input_leg_scores(p, freq, k=10):
    U, S, _ = hosvd(p["A"])
    L = leafmat(p)
    out = []
    w = np.sqrt(freq / freq.sum())
    for j in range(k):
        s = L @ U["leg"][:, j]
        sc = s - np.sum(freq / freq.sum() * s)
        sgn = 1.0 if (sc * w)[np.argmax(np.abs(sc * w))] >= 0 else -1.0
        s, sc = s * sgn, sc * sgn
        o = np.argsort(-sc)
        out.append({"k": j, "sv": S["leg"][j], "const_weight": U["leg"][0, j] ** 2, "score": s, "score_c": sc,
                    "top": [LABELS[i] for i in o[:8]], "bottom": [LABELS[i] for i in o[::-1][:8]],
                    **class_breakdown(s, freq)})
    return out


def B_output_dirs(p, k=10):
    Bc = p["B"] - p["B"].mean(1, keepdims=True)
    u, s, vt = np.linalg.svd(Bc, full_matrices=False)
    out = []
    for j in range(k):
        v = sign_fix(vt[j])
        o = np.argsort(-v)
        out.append({"k": j, "sv": s[j], "v": v, "top": [LABELS[i] for i in o[:8]], "bottom": [LABELS[i] for i in o[::-1][:8]]})
    return out


def eval_windows(task, N=N_EVAL):
    arrs, _ = D.load_text()
    X, Y = task["evset"]("val", N)
    pos = D.text_eval_positions(arrs["val"], 16, N, seed=1)
    return X, Y, pos, arrs["val"]


def ctx_string(val, pos, i, t):
    end = pos[i] - 16 + t + 1  # exclusive: x_t is val[end-1]
    return decode(val[max(0, end - CTX):end].tolist()), LABELS[int(val[end])] if end < len(val) else ""


def deletion_suite(p, X, Y, base_bits, H, u):
    """Four deletions of unit direction u from the normalised state (Delta bits/byte vs the unmodified model):
      full_all    : project u out after every step (compounds through the recurrence)        -> d_t8, d_last
      fluct_all   : replace the u-component by its per-position mean mu_t, every step         -> d_t8, d_last
      full_final  : project u out at the last step only (pure readout effect, no compounding) -> d_last
      fluct_final : mean-replace at the last step only                                         -> d_last"""
    n, chi = X.shape[1], len(u)
    P = np.eye(chi) - np.outer(u, u)
    mu = (H @ u).mean(0)                                   # [16] mean projection per position
    off = mu[:, None] * u[None, :]
    last = np.zeros(n, bool); last[-1] = True
    b0t8, b0l = base_bits[:, T_MIN:].mean(), base_bits[:, -1].mean()
    full = forward(p, X, Y, P)
    fl = forward(p, X, Y, P, off)
    ff = forward(p, X, Y, P, None, last)
    flf = forward(p, X, Y, P, off, last)
    res = {"full_all_t8": full[:, T_MIN:].mean() - b0t8, "full_all_last": full[:, -1].mean() - b0l,
           "fluct_all_t8": fl[:, T_MIN:].mean() - b0t8, "fluct_all_last": fl[:, -1].mean() - b0l,
           "full_final_last": ff[:, -1].mean() - b0l, "fluct_final_last": flf[:, -1].mean() - b0l}
    return {k: float(v) for k, v in res.items()}, full


SUITE_KEYS = ("full_all_t8", "full_all_last", "fluct_all_t8", "fluct_all_last", "full_final_last", "fluct_final_last")


def direction_cards(p, X, Y, pos, val, base_bits, H, gauge, n_cards=N_CARDS, n_show=6, n_rand=20, n_pca=12):
    """Direction cards + deletion controls (random unit directions, state-PCA directions, the mean-state direction)."""
    U, S, _ = hosvd(p["A"])
    Bc = p["B"] - p["B"].mean(1, keepdims=True)
    Hs = H[:, T_MIN:]                                   # [N, 8, chi]
    chi = H.shape[-1]
    bb = base_bits[:, T_MIN:]
    flatH = Hs.reshape(-1, chi)
    mvec = flatH.mean(0)
    mhat = mvec / np.linalg.norm(mvec)
    controls = {"gauge": gauge, "mean_state_norm": float(np.linalg.norm(mvec)),
                "mean_state_var_frac": float(np.linalg.norm(mvec) ** 2 / np.mean(np.sum(flatH ** 2, 1)))}
    # (c) null: random unit directions
    rng = np.random.default_rng(123)
    rand = []
    for r in range(n_rand):
        u = rng.standard_normal(chi); u /= np.linalg.norm(u)
        su, _ = deletion_suite(p, X, Y, base_bits, H, u)
        rand.append({**su, "cos_mean": float(abs(u @ mhat))})
    controls["random"] = rand
    print(f"  {gauge} random null: full_all_t8 median {np.median([r['full_all_t8'] for r in rand]):.4f}", flush=True)
    # mean-state direction
    su, _ = deletion_suite(p, X, Y, base_bits, H, mhat)
    controls["mean_dir"] = su
    print(f"  {gauge} mean dir: {su}", flush=True)
    # (d) state-PCA directions (centred covariance of normalised states, t >= 8)
    C = np.cov(flatH.T)
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    pca = []
    for k in range(n_pca):
        u = V[:, k]
        su, _ = deletion_suite(p, X, Y, base_bits, H, u)
        pca.append({"k": k, "var_frac": float(w[k] / w.sum()), "cos_mean": float(abs(u @ mhat)), **su})
        print(f"  {gauge} pca {k}: {su['full_all_t8']:.4f} fluct {su['fluct_all_t8']:.4f}", flush=True)
    controls["pca"] = pca
    null = {k: np.array([r[k] for r in rand]) for k in SUITE_KEYS}
    cards = []
    for mode in ("in", "out"):
        for k in range(n_cards):
            u = U[mode][:, k].copy()
            a = Hs @ u
            if np.mean(a) < 0:  # sign: mean activation positive
                u, a = -u, -a
            flat = a.ravel()
            o = np.argsort(flat)
            def ctx_list(idx, vals):
                res = []
                for f in idx:
                    i, tt = divmod(int(f), Hs.shape[1])
                    s, nxt = ctx_string(val, pos, i, tt + T_MIN)
                    res.append({"ctx": s, "t": tt + T_MIN, "next": nxt, "v": float(vals[f])})
                return res
            contrast = u @ Bc
            co = np.argsort(-contrast)
            su, bits = deletion_suite(p, X, Y, base_bits, H, u)
            dbits = bits[:, T_MIN:] - bb
            fo = np.argsort(-dbits.ravel())
            cards.append({"gauge": gauge, "mode": mode, "k": k, "sv": S[mode][k],
                          "act_mean": float(flat.mean()), "act_std": float(flat.std()),
                          "act_hist": np.histogram(flat, 24)[0].tolist(),
                          "act_hist_edges": [float(flat.min()), float(flat.max())],
                          "cos_mean": float(u @ mhat),
                          "top": ctx_list(o[::-1][:n_show], flat), "bottom": ctx_list(o[:n_show], flat),
                          "out_plus": [[LABELS[i], float(contrast[i])] for i in co[:6]],
                          "out_minus": [[LABELS[i], float(contrast[i])] for i in co[::-1][:6]],
                          "delete_dbpb_t8": su["full_all_t8"], "delete_dbpb_last": su["full_all_last"],
                          "deletion": su,
                          "deletion_null_pct": {kk: float(np.mean(null[kk] < su[kk]) * 100) for kk in SUITE_KEYS},
                          "deletion_z": {kk: float((su[kk] - null[kk].mean()) / (null[kk].std() + 1e-12)) for kk in SUITE_KEYS},
                          "delete_frac_worse": float(np.mean(dbits > 0.1)),
                          "delete_worst": ctx_list(fo[:n_show], dbits.ravel())})
            print(f"  card {gauge} {mode} {k}: {su} cos_mean {cards[-1]['cos_mean']:.3f}", flush=True)
    return cards, controls


# ------------------------------------------------------------------------------------------------ 3. block structure
def _kmeans(Z, K, seed=0, n_init=20):
    from sklearn.cluster import KMeans
    return KMeans(K, n_init=n_init, random_state=seed).fit_predict(Z)


def cocluster(W, K):
    """Dhillon spectral co-clustering of a nonnegative matrix W [m, n] -> row labels, col labels."""
    d1 = W.sum(1) + 1e-12
    d2 = W.sum(0) + 1e-12
    An = W / np.sqrt(d1)[:, None] / np.sqrt(d2)[None, :]
    u, s, vt = np.linalg.svd(An)
    l = max(1, int(np.ceil(np.log2(K))))
    Z = np.concatenate([u[:, 1:l + 1] / np.sqrt(d1)[:, None], vt[1:l + 1].T / np.sqrt(d2)[:, None]])
    lab = _kmeans(Z, K)
    return lab[:W.shape[0]], lab[W.shape[0]:]


def spectral_sym(W, K):
    """Normalised spectral clustering of a symmetric nonnegative matrix."""
    d = W.sum(1) + 1e-12
    L = W / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]
    w, V = np.linalg.eigh(L)
    Z = V[:, ::-1][:, :K]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    return _kmeans(Z, K)


def order_by(lab, score):
    return np.lexsort((-score, lab))


def block_analysis(p, X, Y, base, gauge, Ks=(2, 4, 8), n_null=3):
    A = p["A"]
    chi = A.shape[0]
    U, S, G = hosvd(A)
    res = {"gauge": gauge, "tucker_rebuild_err": float(np.linalg.norm(tucker_rebuild(G, U) - A) / np.linalg.norm(A))}
    absG = np.abs(G)
    W = absG.sum(1)                                    # [in, out]
    res["G_mass_top_leg"] = [float(np.sum(G[:, b] ** 2) / np.sum(G ** 2)) for b in range(min(8, G.shape[1]))]
    # (a) HOSVD basis, separate in/out bases: co-cluster in-index vs out-index
    hos = {"K": []}
    rng = np.random.default_rng(0)
    for K in Ks:
        rl, cl = cocluster(W, K)
        mask = (rl[:, None] == cl[None, :])
        Gm = G * mask[:, None, :]
        Am = tucker_rebuild(Gm, U)
        m = bpb_summary(forward({**p, "A": Am}, X, Y))
        offmass = float(np.sum((G * ~mask[:, None, :]) ** 2) / np.sum(G ** 2))
        null = []
        for r in range(n_null):  # same block sizes, random assignment
            rl2, cl2 = rng.permutation(rl), rng.permutation(cl)
            mk = (rl2[:, None] == cl2[None, :])
            null.append(bpb_summary(forward({**p, "A": tucker_rebuild(G * mk[:, None, :], U)}, X, Y))["bpb_t8"])
        hos["K"].append({"K": K, "row_sizes": np.bincount(rl, minlength=K).tolist(), "col_sizes": np.bincount(cl, minlength=K).tolist(),
                         "offblock_mass": offmass, "kept_frac": float(mask.mean()), **m, "null_bpb_t8": null,
                         "row_lab": rl.tolist(), "col_lab": cl.tolist()})
        # hub-preserving variant: the top in/out HOSVD index (the mean-state / constant direction) stays coupled to every block
        mh = mask.copy(); mh[0, :] = True; mh[:, 0] = True
        mhub = bpb_summary(forward({**p, "A": tucker_rebuild(G * mh[:, None, :], U)}, X, Y))
        hos["K"][-1].update(hub_bpb_t8=mhub["bpb_t8"], hub_offblock_mass=float(np.sum((G * ~mh[:, None, :]) ** 2) / np.sum(G ** 2)))
        print(f"  block {gauge} hosvd K={K}: bpb {m['bpb_t8']:.4f} (base {base['bpb_t8']:.4f}) null {np.mean(null):.4f} off {offmass:.3f} hub {mhub['bpb_t8']:.4f}", flush=True)
    # heatmap reordered by the K=4 co-clustering
    K4 = [e for e in hos["K"] if e["K"] == 4][0]
    ro = order_by(np.array(K4["row_lab"]), W.sum(1))
    co = order_by(np.array(K4["col_lab"]), W.sum(0))
    hos["heat_order_rows"], hos["heat_order_cols"] = ro.tolist(), co.tolist()
    hos["heat_sum"] = W[np.ix_(ro, co)]
    hos["heat_leg"] = [{"b": b, "sv_leg": S["leg"][b], "heat": absG[:, b][np.ix_(ro, co)]} for b in range(4)]
    hos["heat_unordered"] = W
    res["hosvd"] = hos
    # (b) one shared state basis (eigvecs of G_in + G_out): block-diagonal M_x = independent sub-chains
    Gin = np.einsum("ijk,ljk->il", A, A, optimize=True); Gout = np.einsum("ijk,ijl->kl", A, A, optimize=True)
    w, Q = np.linalg.eigh(Gin + Gout)
    Q = Q[:, ::-1]
    Ar = np.einsum("ijk,ia,kc->ajc", A, Q, Q, optimize=True)  # A in the shared basis (orthogonal state change: a true gauge)
    Wq = np.abs(Ar).sum(1)
    Ws = Wq + Wq.T
    sh = {"K": []}
    for K in Ks:
        lab = spectral_sym(Ws, K)
        mask = lab[:, None] == lab[None, :]
        Am = np.einsum("ajc,ia,kc->ijk", Ar * mask[:, None, :], Q, Q, optimize=True)
        m = bpb_summary(forward({**p, "A": Am}, X, Y))
        offmass = float(np.sum((Ar * ~mask[:, None, :]) ** 2) / np.sum(Ar ** 2))
        null = []
        for r in range(n_null):
            l2 = rng.permutation(lab)
            mk = l2[:, None] == l2[None, :]
            null.append(bpb_summary(forward({**p, "A": np.einsum("ajc,ia,kc->ijk", Ar * mk[:, None, :], Q, Q, optimize=True)}, X, Y))["bpb_t8"])
        sh["K"].append({"K": K, "sizes": np.bincount(lab, minlength=K).tolist(), "offblock_mass": offmass,
                        "kept_frac": float(mask.mean()), **m, "null_bpb_t8": null, "lab": lab.tolist()})
        mh = mask.copy(); mh[0, :] = True; mh[:, 0] = True
        mhub = bpb_summary(forward({**p, "A": np.einsum("ajc,ia,kc->ijk", Ar * mh[:, None, :], Q, Q, optimize=True)}, X, Y))
        sh["K"][-1].update(hub_bpb_t8=mhub["bpb_t8"], hub_offblock_mass=float(np.sum((Ar * ~mh[:, None, :]) ** 2) / np.sum(Ar ** 2)))
        print(f"  block {gauge} shared K={K}: bpb {m['bpb_t8']:.4f} null {np.mean(null):.4f} off {offmass:.3f} hub {mhub['bpb_t8']:.4f}", flush=True)
    lab4 = np.array([e for e in sh["K"] if e["K"] == 4][0]["lab"])
    o = order_by(lab4, Ws.sum(1))
    sh["heat_order"] = o.tolist()
    sh["heat_sum"] = Wq[np.ix_(o, o)]
    res["shared_basis"] = sh
    return res


# ------------------------------------------------------------------------------------------------ 4. gauge-free
def transfer(p, x):
    return np.einsum("j,ijk->ik", leafmat(p)[x], p["A"], optimize=True)


def eigen_analysis(p, freq_order, n_bytes=N_FREQ):
    out = []
    for x in freq_order[:n_bytes]:
        ev = np.linalg.eigvals(transfer(p, x))
        ev = ev[np.argsort(-np.abs(ev))]
        rho = np.abs(ev[0])
        evn = ev / rho
        # second-largest magnitude counting a complex-conjugate pair once (|lambda_2/lambda_1| is 1 for a leading complex pair)
        mags = np.abs(ev)
        nxt = 2 if (abs(ev[0].imag) > 1e-9 * rho and len(ev) > 2) else 1
        out.append({"byte": LABELS[x], "id": int(x), "rho": float(rho), "lam2_lam1": float(np.abs(ev[1]) / rho),
                    "lam2_lam1_distinct": float(mags[nxt] / rho), "arg1_over_pi": float(abs(np.angle(ev[0])) / np.pi),
                    "re": evn.real, "im": evn.imag, "lam1_real": bool(abs(ev[0].imag) < 1e-6 * rho),
                    "lam1_sign": float(np.sign(ev[0].real))})
    return out


def _cos_last(p, x, reps):
    h = p["h0"].copy(); hs = []
    M_ = transfer(p, x)
    for _ in range(reps):
        h = h @ M_; h /= np.linalg.norm(h); hs.append(h)
    return hs, float(abs(hs[-1] @ hs[-2]))


def repeated_fixed_points(p, freq_order, q=None, n_bytes=N_FREQ, reps=N_REPEAT):
    xs = np.array([[x] * reps for x in freq_order[:n_bytes]], np.int32)
    F = last_logits(p, xs)
    F16 = last_logits(p, xs[:, :16])
    out = []
    for i, x in enumerate(freq_order[:n_bytes]):
        P = np.exp(F[i] - F[i].max()); P /= P.sum()
        P16 = np.exp(F16[i] - F16[i].max()); P16 /= P16.sum()
        o = np.argsort(-P)
        # convergence of the normalised state: cos(h_29, h_30)
        h = p["h0"].copy(); hs = []
        M_ = transfer(p, x)
        for _ in range(reps):
            h = h @ M_; h /= np.linalg.norm(h); hs.append(h)
        def rd(h):  # temperature-free readout of the state direction: centred logits h B_c, z-scored (gauge-free ranking)
            z = h @ (p["B"] - p["B"].mean(1, keepdims=True)); z = z / (z.std() + 1e-30)
            return [[LABELS[j], float(z[j])] for j in np.argsort(-z)[:5]]
        out.append({"byte": LABELS[x], "top": [[LABELS[j], float(P[j])] for j in o[:5]],
                    "readout_dir30": rd(hs[-1]), "readout_dir16": rd(hs[15]),
                    "top16": [[LABELS[j], float(P16[j])] for j in np.argsort(-P16)[:5]],
                    "entropy_bits": float(-np.sum(P * np.log2(P + 1e-30))),
                    "cos_29_30_trained": float(abs(hs[-1] @ hs[-2])),   # gauge-dependent (normalised-state cosine)
                    "cos_29_30_minnorm": None if q is None else _cos_last(q, x, reps)[1],
                    "tv_16_30": float(0.5 * np.abs(P - P16).sum())})
    return out


# ------------------------------------------------------------------------------------------------ per-model driver
def load(name):
    run = AN.load_run(name)
    p = f64({k: np.asarray(v) for k, v in run["p"].items()})
    p0, *_ = T.build_model(run["cfg"], run["task"], jax.random.split(jax.random.PRNGKey(run["cfg"]["seed"]))[0])
    p0 = f64({k: np.asarray(v) for k, v in p0.items()})
    return run, p, p0


def gauge_check(p, q, X):
    """Max |centred logit difference| relative to the logit scale, on 512 windows."""
    a = last_logits(p, X[:512]); b = last_logits(q, X[:512])
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return float(np.abs(a - b).max() / np.abs(a).max())


def sub(gauge, what):
    """Main-model sub-job (cards+controls or blocks) in one gauge; cached so they can run as separate processes."""
    fn = os.path.join(CACHE, f"sub_{what}_{gauge}.pkl")
    lock = fn + ".running"
    while os.path.exists(lock) and not os.path.exists(fn):  # another process is computing it
        time.sleep(10)
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    open(lock, "w").write(str(os.getpid()))
    run, p, p0 = load(MAIN)
    if gauge == "minnorm":
        p, _ = min_norm(MAIN, p)
    X, Y, pos, val = eval_windows(run["task"])
    base_bits, H = forward(p, X, Y, states=True)
    out = direction_cards(p, X, Y, pos, val, base_bits, H, gauge) if what == "cards" else \
        block_analysis(p, X, Y, bpb_summary(base_bits), gauge)
    pickle.dump(out, open(fn, "wb"))
    os.remove(lock)
    print(f"done sub {what} {gauge}", flush=True)
    return out


def part(name):
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"part2_{name}.pkl")
    if os.path.exists(fn):
        print("cached", name); return
    t0 = time.time()
    run, p, p0 = load(name)
    arrs, _ = D.load_text()
    freq = np.bincount(arrs["train"][:20_000_000], minlength=len(LABELS)).astype(np.float64)
    freq_order = np.argsort(-freq)
    q, mninfo = min_norm(name, p)
    print(f"{name}: min-norm {mninfo}", flush=True)
    X, Y, pos, val = eval_windows(run["task"])
    res = {"name": name, "chi": int(run["cfg"]["chi"]), "lr": float(run["cfg"]["lr"]),
           "cfg": {k: run["cfg"][k] for k in ("chi", "lr", "seed", "steps", "d", "n")},
           "minnorm_info": mninfo, "gauge_check_minnorm": gauge_check(p, q, X), "charge": charge(p0, p)}
    G = {"trained": p, "minnorm": q, "step0": p0}
    res["spectra"] = {g: spectra(v) for g, v in G.items()}
    res["norms"] = {g: norms(v) for g, v in G.items()}
    res["imbalance"] = {g: imbalance(v) for g, v in G.items()}
    full = name != SPECTRA_ONLY[0] and name != SPECTRA_ONLY[1]
    if full:
        res["eig"] = eigen_analysis(p, freq_order)
        ev_q = eigen_analysis(q, freq_order, 10)
        res["eig_gauge_check"] = float(max(np.abs(np.sort(np.abs(a["re"] + 1j * a["im"])) - np.sort(np.abs(b["re"] + 1j * b["im"]))).max()
                                           for a, b in zip(res["eig"][:10], ev_q)))
        res["fixed_points"] = repeated_fixed_points(p, freq_order, q)
        res["leg_scores"] = {g: input_leg_scores(v, freq) for g, v in G.items() if g != "step0"}
        res["B_dirs"] = {g: B_output_dirs(v) for g, v in G.items() if g != "step0"}
        Uq = hosvd(q["A"])[0]
        res["minnorm_leg_basis"] = Uq["leg"][:, :10]
        res["minnorm_L"] = leafmat(q)
    if name == MAIN:
        base_bits = forward(p, X, Y)
        res["base"] = bpb_summary(base_bits)
        res["base_check_mps_eval"] = AN.mps_eval(run, X[:4096], Y[:4096])["bpb"]
        res["base_minnorm"] = bpb_summary(forward(q, X, Y))
        res["cards"], res["controls"], res["blocks"] = [], {}, {}
        for g in ("trained", "minnorm"):
            c = sub(g, "cards"); res["cards"] += c[0]; res["controls"][g] = c[1]
            res["blocks"][g] = sub(g, "blocks")
    res["secs"] = time.time() - t0
    pickle.dump(res, open(fn, "wb"))
    print(f"done {name} in {res['secs']:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ 5. seeds + assemble
def principal_cos(A_, B_):
    qa, _ = np.linalg.qr(A_); qb, _ = np.linalg.qr(B_)
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def seed_compare(parts, freq):
    w = np.sqrt(freq / freq.sum())[:, None]
    S = {n: parts[n]["minnorm_L"] @ parts[n]["minnorm_leg_basis"] for n in SEEDS}   # [V, 10] byte scores (min-norm gauge)
    rng = np.random.default_rng(0)
    pairs = []
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = SEEDS[i], SEEDS[j]
            # byte-score subspaces, frequency-centred and sqrt(freq)-weighted (signal and null alike). Null: 200 random k-dim
            # subspaces (random rotations) of seed b's whole centred leaf span (31-dim); per-ordered-cosine mean / 5% / 95%.
            ent = {"pair": [a, b], "subspace_cos": {}, "null_cos": {}}
            fw = freq / freq.sum()
            cw = lambda M_: w * (M_ - fw @ M_)
            Lb = cw(parts[b]["minnorm_L"][:, 1:])                         # constant channel vanishes after centring
            Qb, _ = np.linalg.qr(Lb)
            for k in (1, 2, 4, 6, 8, 10):
                ent["subspace_cos"][str(k)] = principal_cos(cw(S[a][:, :k]), cw(S[b][:, :k]))
                nul = np.array([principal_cos(cw(S[a][:, :k]), Qb @ np.linalg.qr(rng.standard_normal((Qb.shape[1], k)))[0])
                                for _ in range(200)])
                ent["null_cos"][str(k)] = {"mean": nul.mean(0), "p05": np.percentile(nul, 5, 0), "p95": np.percentile(nul, 95, 0)}
            # per-vector |corr| (freq-weighted, centred) between the top-10 score vectors
            def wc(s):
                s = s - (freq / freq.sum()) @ s
                return (w * s) / np.linalg.norm(w * s, axis=0, keepdims=True)
            ent["vec_abs_corr"] = np.abs(wc(S[a]).T @ wc(S[b]))
            ra = np.array([e["lam2_lam1_distinct"] for e in parts[a]["eig"]]); rb = np.array([e["lam2_lam1_distinct"] for e in parts[b]["eig"]])
            from scipy.stats import spearmanr
            ent["lam2_lam1_spearman"] = float(spearmanr(ra, rb).correlation)
            ent["lam2_lam1_pearson"] = float(np.corrcoef(ra, rb)[0, 1])
            pr = []
            for ea, eb in zip(parts[a]["eig"], parts[b]["eig"]):
                ma = np.sort(np.abs(ea["re"] + 1j * ea["im"]))[::-1]; mb = np.sort(np.abs(eb["re"] + 1j * eb["im"]))[::-1]
                pr.append(float(np.corrcoef(ma, mb)[0, 1]))
            ent["eig_mag_profile_corr"] = pr
            ent["fixed_point_top1_agree"] = float(np.mean([fa["top"][0][0] == fb["top"][0][0]
                                                           for fa, fb in zip(parts[a]["fixed_points"], parts[b]["fixed_points"])]))
            sa, sb = parts[a]["spectra"]["minnorm"], parts[b]["spectra"]["minnorm"]
            ent["minnorm_spectra_rel_diff"] = {k: float(np.linalg.norm(sa[f"sv_{k}"] - sb[f"sv_{k}"]) / np.linalg.norm(sa[f"sv_{k}"]))
                                               for k in ("in", "leg", "out", "emb", "B")}
            st, sbt = parts[a]["spectra"]["trained"], parts[b]["spectra"]["trained"]
            ent["trained_spectra_rel_diff"] = {k: float(np.linalg.norm(st[f"sv_{k}"] - sbt[f"sv_{k}"]) / np.linalg.norm(st[f"sv_{k}"]))
                                               for k in ("in", "leg", "out", "emb", "B")}
            pairs.append(ent)
    return {"pairs": pairs,
            "eig_clouds": {n: [{"byte": e["byte"], "re": e["re"], "im": e["im"]} for e in parts[n]["eig"][:12]] for n in SEEDS},
            "lam2_lam1": {n: [[e["byte"], e["lam2_lam1"], e["lam2_lam1_distinct"], e["arg1_over_pi"]] for e in parts[n]["eig"]] for n in SEEDS},
            "leg_scores_minnorm": {n: [{"k": e["k"], "sv": e["sv"], "score_c": e["score_c"], "top": e["top"], "bottom": e["bottom"]}
                                       for e in parts[n]["leg_scores"]["minnorm"]] for n in SEEDS},
            "spectra_minnorm": {n: {k: parts[n]["spectra"]["minnorm"][f"sv_{k}"] for k in ("in", "leg", "out", "emb", "B")} for n in SEEDS}}


def slim_model(r):
    out = {k: r[k] for k in ("name", "chi", "lr", "cfg", "minnorm_info", "gauge_check_minnorm", "spectra", "norms", "imbalance",
                             "charge")}
    for k in ("eig", "eig_gauge_check", "fixed_points", "leg_scores", "B_dirs", "base", "base_minnorm", "base_check_mps_eval",
              "cards", "controls", "blocks"):
        if k in r:
            out[k] = r[k]
    if "leg_scores" in r:  # drop the uncentred duplicate, keep centred scores
        out["leg_scores"] = {g: [{kk: vv for kk, vv in e.items() if kk != "score"} for e in L] for g, L in r["leg_scores"].items()}
    if "eig" in r and r["name"] in SEEDS:  # seed clouds live in "seeds"; keep only summaries
        out["eig"] = [{kk: vv for kk, vv in e.items() if kk not in ("re", "im")} for e in r["eig"]]
    if "blocks" in r:
        for g in r["blocks"]:
            out["blocks"][g]["hosvd"].pop("heat_unordered", None)
    return out


def make_notes(parts, seeds):
    """Auto-generated per-run lines (findings only; stationarity identities at the min-norm point go to _sanity)."""
    n = []
    for name in ALL:
        r = parts[name]
        t, m, c = r["norms"]["trained"], r["norms"]["minnorm"], r["charge"]
        n.append(f"[{name}, lr {r['lr']:g}] norm² trained/min-norm (affine gauge) = {t['total'] / m['total']:.1f}x "
                 f"(trained ‖A‖²={t['A']:.0f}, ‖B_c‖²={t['B']:.0f}, ‖emb‖²={t['emb']:.0f}, ‖h0‖²={t['h0']:.2g}; min-norm ‖A‖²={m['A']:.0f}, "
                 f"‖B_c‖²={m['B']:.0f}, ‖emb‖²={m['emb']:.0f}, ‖h0‖²={m['h0']:.2g}). GF charge ‖D_state‖: step0 {c['state']['fro_step0']:.3g} -> "
                 f"trained {c['state']['fro_trained']:.3g} (‖ΔD‖={c['state']['fro_diff']:.3g}); ‖D_leg‖: {c['leg']['fro_step0']:.3g} -> "
                 f"{c['leg']['fro_trained']:.3g} (‖ΔD‖={c['leg']['fro_diff']:.3g}) [trained-gauge trajectory; Adam does not conserve D]")
    for name in ALL:
        r = parts[name]
        er = {g: r["spectra"][g]["eff_rank"] for g in ("step0", "trained", "minnorm")}
        n.append(f"[{name}] Tucker eff. ranks in/leg/out (χ={r['chi']}, leg 32): step0 {er['step0']['in']:.1f}/{er['step0']['leg']:.1f}/{er['step0']['out']:.1f}, "
                 f"trained {er['trained']['in']:.1f}/{er['trained']['leg']:.1f}/{er['trained']['out']:.1f}, "
                 f"min-norm {er['minnorm']['in']:.1f}/{er['minnorm']['leg']:.1f}/{er['minnorm']['out']:.1f}; eff rank B_c trained {er['trained']['B']:.1f}, min-norm {er['minnorm']['B']:.1f}")
    return n


def sanity(parts):
    out = {}
    for name, r in parts.items():
        im = r["imbalance"]["minnorm"]
        out[name] = {"minnorm_state_stationarity_rel": im["state_rel"], "minnorm_leg_stationarity_rel": im["leg_rel"],
                     "minnorm_affine_stationarity_rel": im.get("affine_rel"), "minnorm_A_only_mismatch_rel": im["A_only_rel"],
                     "minnorm_h0sq_minus_Bcsq": r["norms"]["minnorm"]["h0"] - r["norms"]["minnorm"]["B"],
                     "minnorm_logit_rel_err": r["gauge_check_minnorm"], "eig_gauge_check": r.get("eig_gauge_check"),
                     "norm_min_affine": r["minnorm_info"]["norm_min"], "norm_min_linear_leg": r["minnorm_info"].get("norm_min_linear_leg")}
        if "blocks" in r:
            out[name]["tucker_rebuild_err"] = max(r["blocks"][g]["tucker_rebuild_err"] for g in r["blocks"])
        if "base" in r:
            out[name]["bpb_t8_trained_vs_minnorm"] = [r["base"]["bpb_t8"], r["base_minnorm"]["bpb_t8"]]
    out["_note"] = ("Identities that must hold at the min-norm point by construction (sanity checks, not findings): the derived "
                    "stationarity conditions, ‖h0‖² = ‖B_c‖², unchanged function, gauge-invariant eigenvalues, exact HOSVD rebuild.")
    return out


def memory_crosscheck(parts):
    """Per-byte memory step factor (report2/data/chain_behaviour.json) vs |lambda_2/lambda_1|_distinct of M_x (gauge-free)."""
    fn = os.path.join(HERE, "report2", "data", "chain_behaviour.json")
    if not os.path.exists(fn):
        return None
    beh = json.load(open(fn))["memory"]
    voc = json.load(open(os.path.join(HERE, "data", "tinystories", "vocab.json")))["vocab"]
    from scipy.stats import spearmanr
    out = {}
    for name in parts:
        if name not in beh or "eig" not in parts[name]:
            continue
        sf = beh[name]["step_factor_by_byte"]
        rows = []
        for e in parts[name]["eig"]:
            tok = voc[e["id"]]
            if tok in sf:
                rows.append([e["byte"], sf[tok]["n"], sf[tok]["factor_l2"], sf[tok]["factor_js"], e["lam2_lam1_distinct"],
                             e["lam2_lam1"], e["rho"]])
        R = np.array([r[2:] for r in rows], float)
        ent = {"rows": rows, "cols": ["byte", "n", "factor_l2", "factor_js", "lam2_lam1_distinct", "lam2_lam1", "rho"]}
        for j, fk in ((0, "factor_l2"), (1, "factor_js")):
            for i, ek in ((2, "lam2_lam1_distinct"), (3, "lam2_lam1"), (4, "rho")):
                ent[f"{fk}_vs_{ek}"] = {"pearson": float(np.corrcoef(R[:, j], R[:, i])[0, 1]),
                                        "spearman": float(spearmanr(R[:, j], R[:, i]).correlation)}
        out[name] = ent
    return out


def assemble():
    parts = {}
    for name in ALL:
        fn = os.path.join(CACHE, f"part2_{name}.pkl")
        if os.path.exists(fn):
            parts[name] = pickle.load(open(fn, "rb"))
    missing = [n for n in ALL if n not in parts]
    if missing:
        print("missing parts:", missing)
    arrs, _ = D.load_text()
    freq = np.bincount(arrs["train"][:20_000_000], minlength=len(LABELS)).astype(np.float64)
    out = {"_meta": {"runs": {"main": MAIN, "seeds": SEEDS, "spectra_only": SPECTRA_ONLY},
                     "settings": {"n_eval_windows": N_EVAL, "split": "val", "window": 16, "positions": f"t>={T_MIN} (0-based, state after x_t)",
                                  "ctx_len": CTX, "n_cards": N_CARDS, "n_freq_bytes": N_FREQ, "n_repeat": N_REPEAT,
                                  "minnorm": "gauge.min_norm_chain(affine=True) (x64, iters<=2000) on {emb, A, h0, B row-centred}: "
                                             "state gauge S + affine input-leg gauge e -> eT + c (absorbed by A_0)",
                                  "cos_29_30": "gauge-dependent: cosine of consecutive normalised states in the named gauge",
                                  "deletion": "see structure_chain_params.deletion_suite: full_all / fluct_all (mean-replace) / "
                                              "full_final / fluct_final (last step only); null = 20 random unit directions",
                                  "byte_freq": "train[:2e7]"},
                     "gauges": {"trained": "as trained", "minnorm": "least-norm point of the gauge orbit (B centred)",
                                "step0": "rebuilt init (copy init)", "gaugefree": "M_x eigenvalues / model outputs"},
                     "stationarity": "balanced iff D_state = G_out + h0 h0^T - G_in - B_c B_c^T = 0 (G_in = in-state unfolding Gram "
                                     "of A, G_out = out-state unfolding Gram), D_leg = emb^T emb - G_leg[1:,1:] = 0, and (affine "
                                     "translation) sum_x emb(x) = G_leg[0,1:]. D_state, D_leg are gradient-flow charges; the affine "
                                     "term is not conserved (translation generator is not a gradient field).",
                     "byte_labels": LABELS, "byte_classes": CLASSES, "byte_freq": freq / freq.sum()},
           "models": {n: slim_model(parts[n]) for n in parts}}
    if all(s in parts for s in SEEDS):
        out["seeds"] = seed_compare(parts, freq)
    out["_notes"] = make_notes(parts, out.get("seeds")) if not missing else []
    out["_sanity"] = sanity(parts)
    mc = memory_crosscheck(parts)
    if mc:
        out["memory_crosscheck"] = mc
    extra = os.path.join(CACHE, "notes_extra.json")
    if os.path.exists(extra):
        out["_notes"] += json.load(open(extra))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    s = json.dumps(r4(out), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    open(OUT, "w").write(s)
    print(f"wrote {OUT}: {len(s.encode()) / 1e6:.2f} MB")


def tests():
    run, p, p0 = load(MAIN)
    X, Y = run["task"]["evset"]("val", 2048)
    # forward matches models.mpslm_apply / analysis.mps_eval
    bits = forward(p, X, Y)
    F = last_logits(p, X)
    lp = F - F.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    print("forward vs mpslm_apply last-pos bits:", bits[:, -1].mean(), -lp[np.arange(len(Y)), Y].mean() / np.log(2))
    print("mps_eval bpb:", AN.mps_eval(run, X, Y)["bpb"])
    U, S, G = hosvd(p["A"])
    print("tucker rebuild rel err:", np.linalg.norm(tucker_rebuild(G, U) - p["A"]) / np.linalg.norm(p["A"]))
    print("‖G‖ = ‖A‖:", np.linalg.norm(G), np.linalg.norm(p["A"]))
    # mode-n sv of G equals those of A (all-orthogonality)
    print("sv check:", np.allclose(np.linalg.svd(G.reshape(G.shape[0], -1), compute_uv=False), S["in"]))
    # identity projector leaves function unchanged; K=1 mask = identity
    print("P=I:", np.abs(forward(p, X, Y, np.eye(64)) - bits).max())
    lab = np.zeros(64, int)
    print("K=1 mask:", np.abs(forward({**p, "A": tucker_rebuild(G * (lab[:, None] == lab[None, :])[:, None, :], U)}, X, Y) - bits).max())


if __name__ == "__main__":
    jax.config.update("jax_platforms", "cpu")
    cmd = sys.argv[1]
    if cmd == "part":
        part(sys.argv[2])
    elif cmd == "mn":
        run, p, p0 = load(sys.argv[2]); print(min_norm(sys.argv[2], p)[1])
    elif cmd == "sub":
        sub(sys.argv[2], sys.argv[3])
    elif cmd == "assemble":
        assemble()
    elif cmd == "test":
        tests()
