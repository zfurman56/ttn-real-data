"""Parameter-first search for the slow regime's quanta (report 3, hypothesis H-tucker of SLOW_PLAN.md).

python report3/paramquanta.py frames RUN            CPU: min-norm gauge (cached dyn_measure gauge) + horizontal orthogonal alignment
                                                     of consecutive checkpoints + Tucker frames -> _dyn/paramquanta/<run>/frames.npz
python report3/paramquanta.py track RUN             CPU: tracking, clusters, events -> _dyn/paramquanta/<run>/track.pkl
python report3/paramquanta.py ablate RUN            GPU: functional reading of each event -> _dyn/paramquanta/<run>/ablate.pkl
python report3/paramquanta.py analyse               CPU -> report3/data/paramquanta.json

DEFINITIONS
Model: uniform MPS byte LM (models.mpslm_apply), theta = (A [64, 32, 64], B [64, V], emb [V, 31], h0 [64]); log-loss, so B is
row-centred over bytes (its softmax-invisible part removed) before anything else.
Gauge. theta_min(t) = g_t . theta(t), g_t = dyn_measure's warm-started min-norm gauge (state S, affine input leg (T, c)), read from
the dyn cache (no re-optimisation). The min-norm set is an orbit of O(64) x O(31) (state rotation, rotation of the 31 embedding
channels). Consecutive checkpoints are put in the HORIZONTAL frame: theta~(t) = (O_t, R_t) . theta_min(t) with the rotations chosen
to minimise |theta~(t) - theta~(t-1)|^2 (L-BFGS on antisymmetric generators, started at the previous rotation). Residual frame
motion is then physical (orthogonal to the gauge orbit), not gauge drift.
Tucker frames (HOSVD) of theta~: eigen-decompositions of the mode Gramians of A (in-state leg 'I', input leg 'L' (32 channels incl.
the leaf's constant channel 0), out-state leg 'O'), of B B^T ('B', state space) and of the column-centred embedding E_c^T E_c
('E', 31 channels). ABSOLUTE singular values s = sqrt(eig).
"""
import os
import pickle
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
if os.environ.get("PQ_GPU") != "1":
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
else:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
DYNC = os.path.join(HERE, "data", "_dyn")
CACHE = os.path.join(DYNC, "paramquanta")
OUT = os.path.join(HERE, "data", "paramquanta.json")
RUNS = {e: f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")}
LEGS = ("I", "L", "O", "B", "E")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_raw(run, step):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    p = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}
    p["B"] = p["B"] - p["B"].mean(1, keepdims=True)
    return p


def apply_gauge(p, S, T, c=None):
    """numpy version of gauge.chain_apply (state gauge S, input-leg affine e -> e T + c)."""
    Si, Ti = np.linalg.inv(S), np.linalg.inv(T)
    A = p["A"]
    A_rest = np.einsum("jl,ilk->ijk", Ti, A[:, 1:])
    A0 = A[:, :1] if c is None else A[:, :1] - np.einsum("l,ilk->ik", c @ Ti, A[:, 1:])[:, None]
    A = np.concatenate([A0, A_rest], 1)
    A = np.einsum("ai,ijk,kb->ajb", Si, A, S)
    emb = p["emb"] @ T + (0 if c is None else c)
    return {"A": A, "emb": emb, "h0": p["h0"] @ S, "B": Si @ p["B"]}


def pnorm(p):
    return float(sum(np.sum(p[k] ** 2) for k in ("A", "B", "emb", "h0")))


def imbalance(p):
    """Gradient of the norm over the gauge (zero at the min-norm point): state Q_S, input Q_T, translation D_c, relative."""
    A, h0, B, E = p["A"], p["h0"], p["B"], p["emb"]
    P = np.einsum("ijk,ijl->kl", A, A) + np.outer(h0, h0)
    N = np.einsum("ijk,ljk->il", A, A) + B @ B.T
    GA = np.einsum("ijk,ilk->jl", A, A)[1:, 1:]
    Dc = E.sum(0) - np.einsum("ik,ilk->l", A[:, 0], A[:, 1:])
    return (float(np.linalg.norm(P - N) / (np.linalg.norm(P) + np.linalg.norm(N))),
            float(np.linalg.norm(E.T @ E - GA) / (np.linalg.norm(E.T @ E) + np.linalg.norm(GA))),
            float(np.linalg.norm(Dc) / np.sqrt(np.sum(E ** 2))))


def grams(p):
    A = p["A"]
    E = p["emb"] - p["emb"].mean(0)
    return {"I": np.einsum("ijk,ljk->il", A, A), "L": np.einsum("ijk,ilk->jl", A, A), "O": np.einsum("ijk,ijl->kl", A, A),
            "B": p["B"] @ p["B"].T, "E": E.T @ E}


def eigh_desc(G):
    w, U = np.linalg.eigh(G)
    w, U = w[::-1], U[:, ::-1]
    return np.sqrt(np.maximum(w, 0)), U


# ============================================================================ frames (CPU)
class Aligner:
    """Orthogonal (state O, embedding-channel R) rotation of a min-norm point closest to a reference point."""

    def __init__(self):
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import optax
        self.jnp = jnp
        n1, n2 = 64 * 63 // 2, 31 * 30 // 2
        iu1, iu2 = np.triu_indices(64, 1), np.triu_indices(31, 1)

        def rot(v):
            K = jnp.zeros((64, 64)).at[iu1].set(v[:n1])
            L = jnp.zeros((31, 31)).at[iu2].set(v[n1:])
            return jax.scipy.linalg.expm(K - K.T), jax.scipy.linalg.expm(L - L.T)

        def app(p, O, R):
            A = p["A"]
            A = jnp.concatenate([A[:, :1], jnp.einsum("lj,ilk->ijk", R, A[:, 1:])], 1)  # R^-1 = R^T along j
            A = jnp.einsum("ia,ijk,kb->ajb", O, A, O)
            return {"A": A, "emb": p["emb"] @ R, "h0": p["h0"] @ O, "B": O.T @ p["B"]}

        def f(v, p, q):
            O, R = rot(v)
            r = app(p, O, R)
            return sum(jnp.sum((r[k] - q[k]) ** 2) for k in ("A", "B", "emb", "h0"))

        opt = optax.lbfgs()

        @jax.jit
        def step(v, state, p, q):
            fv = lambda v: f(v, p, q)
            val, g = optax.value_and_grad_from_state(fv)(v, state=state)
            upd, state = opt.update(g, state, v, value=val, grad=g, value_fn=fv)
            return optax.apply_updates(v, upd), state, val, jnp.linalg.norm(g)

        self.step, self.opt, self.rot, self.app, self.f = step, opt, jax.jit(rot), app, jax.jit(f)
        self.nv = n1 + n2

    def __call__(self, p, q, iters=300):
        jnp = self.jnp
        pj = {k: jnp.asarray(v) for k, v in p.items()}
        qj = {k: jnp.asarray(v) for k, v in q.items()}
        v = jnp.zeros(self.nv)
        f0 = float(self.f(v, pj, qj))
        state = self.opt.init(v)
        prev = None
        for i in range(iters):
            v, state, val, gn = self.step(v, state, pj, qj)
            val = float(val)
            if prev is not None and abs(prev - val) <= 1e-12 * max(1.0, val) and float(gn) < 1e-7:
                break
            prev = val
        O, R = self.rot(v)
        return np.asarray(O), np.asarray(R), f0, float(self.f(v, pj, qj)), i + 1


def rot_apply(p, O, R):
    A = p["A"]
    A = np.concatenate([A[:, :1], np.einsum("lj,ilk->ijk", R, A[:, 1:])], 1)
    A = np.einsum("ia,ijk,kb->ajb", O, A, O)
    return {"A": A, "emb": p["emb"] @ R, "h0": p["h0"] @ O, "B": O.T @ p["B"]}


def frames(run):
    od = os.path.join(CACHE, run)
    os.makedirs(od, exist_ok=True)
    steps = ckpt_steps(run)
    dc = os.path.join(DYNC, run)
    al = Aligner()
    out = {k: [] for k in ("step", "norm_tr", "norm_min", "norm_min_dyn", "qS", "qT", "qc", "d_pre", "d_post", "rotO", "rotR",
                           "it", "dist_step")}
    S_ = {L: [] for L in LEGS}
    U_ = {L: [] for L in LEGS}
    Ocum, Rcum = np.eye(64), np.eye(31)
    prev = None
    gauges = []
    t0 = time.time()
    for st in steps:
        fn = os.path.join(dc, f"ckpt_{st}.pkl")
        if not os.path.exists(fn):
            log("no dyn cache for", st)
            continue
        o = pickle.load(open(fn, "rb"))
        S, T, c = o["gauge"]
        p = load_raw(run, st)
        pm = apply_gauge(p, S, T, c)
        q = rot_apply(pm, Ocum, Rcum)  # previous cumulative rotation as warm start
        if prev is not None:
            O, R, f0, f1, it = al(q, prev)
            Ocum, Rcum = Ocum @ O, Rcum @ R
            q = rot_apply(pm, Ocum, Rcum)
            out["d_pre"].append(f0)
            out["d_post"].append(f1)
            out["rotO"].append(float(np.linalg.norm(O - np.eye(64)) / np.sqrt(2)))
            out["rotR"].append(float(np.linalg.norm(R - np.eye(31)) / np.sqrt(2)))
            out["it"].append(it)
            out["dist_step"].append(float(np.sqrt(f1)))
        else:
            for k in ("d_pre", "d_post", "rotO", "rotR", "it", "dist_step"):
                out[k].append(np.nan)
        out["step"].append(st)
        out["norm_tr"].append(pnorm(p))
        out["norm_min"].append(pnorm(q))
        out["norm_min_dyn"].append(float(o["norm_min"]))
        a, b, cc = imbalance(q)
        out["qS"].append(a)
        out["qT"].append(b)
        out["qc"].append(cc)
        G = grams(q)
        for L in LEGS:
            s, U = eigh_desc(G[L])
            S_[L].append(s)
            U_[L].append(U.astype(np.float32))
        gauges.append((S @ Ocum, T @ Rcum, c @ Rcum))  # theta~ = apply_gauge(raw, S O, T R, c R)
        prev = q
        if len(out["step"]) % 20 == 0:
            log(run, st, f"rot {out['rotO'][-1]:.2e} d_pre {out['d_pre'][-1]:.3e} d_post {out['d_post'][-1]:.3e} "
                f"q {a:.1e}/{b:.1e}/{cc:.1e} ({time.time() - t0:.0f}s)")
    sav = {k: np.array(v) for k, v in out.items()}
    for L in LEGS:
        sav[f"s_{L}"] = np.array(S_[L])
        sav[f"U_{L}"] = np.array(U_[L])
    sav["gS"] = np.array([g[0] for g in gauges])
    sav["gT"] = np.array([g[1] for g in gauges])
    sav["gc"] = np.array([g[2] for g in gauges])
    np.savez(os.path.join(od, "frames.npz"), **sav)
    log("frames done", run, len(out["step"]))


def load_frame_params(run, i, F=None):
    """theta~ at frame index i (centred B), from the stored composite gauge."""
    F = F if F is not None else np.load(os.path.join(CACHE, run, "frames.npz"))
    p = load_raw(run, int(F["step"][i]))
    return apply_gauge(p, F["gS"][i], F["gT"][i], F["gc"][i])


# ============================================================================ tracking (CPU)
def unfold(p, L):
    """Mode unfolding of the leg's tensor: rows = leg space. O/I/L: A; B: B (state x bytes); E: E_c^T (channels x bytes)."""
    A = p["A"]
    if L == "I":
        return A.reshape(64, -1)
    if L == "L":
        return np.moveaxis(A, 1, 0).reshape(A.shape[1], -1)
    if L == "O":
        return np.moveaxis(A, 2, 0).reshape(64, -1)
    if L == "B":
        return p["B"]
    E = p["emb"] - p["emb"].mean(0)
    return E.T


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def track_leg(s, U, i0, gap_factor=2.0, mix_thr=0.2):
    """Diabatic tracking from frame i0 on. s [T, n] sorted SVs, U [T, n, n] eigenvectors (columns).
    Each step: Hungarian match of tracked vectors to new eigenvectors on squared overlaps; eigen-indices are grouped into
    clusters when their gap is below gap_factor x the per-step SV change (unresolvable) or when one tracked vector mixes them
    (squared overlap > mix_thr on both); inside a cluster the tracked vectors are the Procrustes rotation of the new eigenbasis
    closest to the old tracked vectors (spectral-projector tracking; no spurious rotation inside degenerate clusters)."""
    from scipy.optimize import linear_sum_assignment
    T, n = s.shape
    W = np.zeros((T, n, n))
    W[i0] = U[i0]
    csize = np.ones((T, n), int)
    for t in range(i0, T - 1):
        Wt, Un, sn = W[t], U[t + 1].astype(np.float64), s[t + 1]
        C = Wt.T @ Un
        C2 = C ** 2
        r, c = linear_sum_assignment(-C2)
        inv = np.empty(n, int)
        inv[c] = r  # eig j -> tracked inv[j]
        ds = np.abs(s[t + 1] - s[t])
        uf = UF(n)
        for j in range(n - 1):
            if sn[j] - sn[j + 1] < gap_factor * max(ds[j], ds[j + 1]):
                uf.u(j, j + 1)
        for i in range(n):
            js = np.where(C2[i] > mix_thr)[0]
            for j in js[1:]:
                uf.u(js[0], j)
        comps = {}
        for j in range(n):
            comps.setdefault(uf.f(j), []).append(j)
        Wn = np.zeros((n, n))
        for J in comps.values():
            J = np.array(J)
            I = inv[J]
            M = Un[:, J].T @ Wt[:, I]
            P_, _, Qt = np.linalg.svd(M)
            Wn[:, I] = Un[:, J] @ (P_ @ Qt)
            csize[t + 1, I] = len(J)
        W[t + 1] = Wn
    return W, csize


def track(run, t_start=20000, gap_factor=2.0, mix_thr=0.2):
    od = os.path.join(CACHE, run)
    F = dict(np.load(os.path.join(od, "frames.npz")))
    steps = F["step"]
    i0 = int(np.searchsorted(steps, t_start))
    out = {"steps": steps, "i0": i0, "gap_factor": gap_factor, "mix_thr": mix_thr}
    for L in LEGS:
        W, cs = track_leg(F[f"s_{L}"], F[f"U_{L}"], i0, gap_factor, mix_thr)
        out[f"W_{L}"], out[f"cs_{L}"] = W.astype(np.float32), cs
    # amplitudes, step overlaps of w and of v = X^T w / a (X = the leg's unfolding), from the parameters
    T = len(steps)
    for L in LEGS:
        n = out[f"W_{L}"].shape[1]
        out[f"a_{L}"] = np.full((T, n), np.nan)
        out[f"ow_{L}"] = np.full((T, n), np.nan)
        out[f"ov_{L}"] = np.full((T, n), np.nan)
        out[f"offd_{L}"] = np.full(T, np.nan)
    vprev = {}
    for t in range(i0, T):
        p = load_frame_params(run, t, F)
        for L in LEGS:
            X = unfold(p, L)
            W = out[f"W_{L}"][t].astype(np.float64)
            Y = X.T @ W  # [cols, n]
            a = np.linalg.norm(Y, axis=0)
            out[f"a_{L}"][t] = a
            G = W.T @ X @ X.T @ W
            out[f"offd_{L}"][t] = float(np.linalg.norm(G - np.diag(np.diag(G))) / np.linalg.norm(G))
            V = Y / np.maximum(a, 1e-30)
            if t > i0:
                out[f"ow_{L}"][t] = np.abs(np.sum(out[f"W_{L}"][t - 1].astype(np.float64) * W, 0))
                out[f"ov_{L}"][t] = np.abs(np.sum(vprev[L] * V, 0))
            vprev[L] = V
        if (t - i0) % 25 == 0:
            log(run, "track", steps[t])
    pickle.dump(out, open(os.path.join(od, "track.pkl"), "wb"))
    log("track done", run)


# ============================================================================ events (CPU)
X_LO, X_HI = np.log10(25000), np.log10(400000)
W_GRID = np.geomspace(0.004, 0.4, 28)  # logistic scale in dex; 10-90% width = 4.394 w
W1090 = 2 * np.log(9.0)


def _design_cache(x, deg0=3, deg1=2):
    xc = x - x.mean()
    P0 = np.stack([xc ** k for k in range(deg0 + 1)], 1)
    Q0, _ = np.linalg.qr(P0)
    x0s = np.arange(x.min() + 0.03, x.max() - 0.03 + 1e-9, 0.01)
    base = np.stack([xc ** k for k in range(deg1 + 1)], 1)
    Qs, grid = [], []
    for x0 in x0s:
        for w in W_GRID:
            sg = 1.0 / (1.0 + np.exp(-(x - x0) / w))
            Q, _ = np.linalg.qr(np.concatenate([base, sg[:, None]], 1))
            Qs.append(Q)
            grid.append((x0, w))
    return Q0, np.array(Qs), np.array(grid), base


def step_fit(x, Y, cache=None):
    """Y [N, K] curves on x (log10 steps). Smooth model M0 = cubic in x; step model M1 = quadratic + logistic(x0, w).
    Returns per curve: rss0, rss1, x0, w, amplitude (logistic coefficient)."""
    Q0, Qs, grid, base = cache if cache is not None else _design_cache(x)
    yy = np.sum(Y ** 2, 0)
    rss0 = yy - np.sum((Q0.T @ Y) ** 2, 0)
    proj = np.einsum("gnk,nc->gkc", Qs, Y)
    rss = yy[None] - np.sum(proj ** 2, 1)  # [G, K]
    b = np.argmin(rss, 0)
    rss1 = rss[b, np.arange(Y.shape[1])]
    x0, w = grid[b, 0], grid[b, 1]
    amp = np.zeros(Y.shape[1])
    for k in range(Y.shape[1]):
        sg = 1.0 / (1.0 + np.exp(-(x - x0[k]) / w[k]))
        D = np.concatenate([base, sg[:, None]], 1)
        amp[k] = np.linalg.lstsq(D, Y[:, k], rcond=None)[0][-1]
    return rss0, rss1, x0, w, amp


def jitter_sd(Y):
    """Robust checkpoint-to-checkpoint jitter: MAD of second differences / sqrt(6) (curvature negligible at this spacing)."""
    d2 = Y[2:] - 2 * Y[1:-1] + Y[:-2]
    return 1.4826 * np.median(np.abs(d2 - np.median(d2, 0)), 0) / np.sqrt(6)


# ============================================================================ smooth-trajectory test (CPU fit, GPU eval)
KEYS = ("A", "B", "emb", "h0")
SHAPES = {"A": (64, 32, 64), "B": (64, 73), "emb": (73, 31), "h0": (64,)}


def flat(p):
    return np.concatenate([np.asarray(p[k]).ravel() for k in KEYS])


def unflat(v):
    out, o = {}, 0
    for k in KEYS:
        n = int(np.prod(SHAPES[k]))
        out[k] = v[o:o + n].reshape(SHAPES[k])
        o += n
    return out


def smooth_fit(run, lo, hi, degs=(1, 2, 3, 5)):
    """theta~(x), x = log10 step, on [lo, hi]; per-coordinate polynomial fits of degree d; residual sizes vs jitter."""
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    idx = np.where((st >= lo) & (st <= hi))[0]
    x = np.log10(st[idx])
    Th = np.array([flat(load_frame_params(run, i, F)) for i in idx])
    xc = x - x.mean()
    out = {"steps": st[idx], "x": x}
    disp = np.linalg.norm(Th - Th.mean(0))
    d2 = Th[2:] - 2 * Th[1:-1] + Th[:-2]
    out["jitter_rms_per_ckpt"] = float(np.sqrt(np.mean(np.sum(d2 ** 2, 1)) / 6))
    for d in degs:
        X = np.stack([xc ** k for k in range(d + 1)], 1)
        coef = np.linalg.lstsq(X, Th, rcond=None)[0]
        fit = X @ coef
        res = Th - fit
        out[f"fit{d}"] = fit.astype(np.float32)
        out[f"res_rel{d}"] = float(np.linalg.norm(res) / disp)
        out[f"res_rms_per_ckpt{d}"] = float(np.sqrt(np.mean(np.sum(res ** 2, 1))))
        log(run, f"deg {d}: |res|/|displacement| {out[f'res_rel{d}']:.4f}  rms res per ckpt {out[f'res_rms_per_ckpt{d}']:.4f}"
            f"  (jitter {out['jitter_rms_per_ckpt']:.4f})")
    out["real"] = Th.astype(np.float32)
    np.savez(os.path.join(CACHE, run, f"smooth_{int(lo)}_{int(hi)}.npz"), **out)


def eval_smooth(run, lo, hi, every=3):
    import jax
    import jax.numpy as jnp
    import models as M
    import slow as SL
    S = SL.sets()
    ev = SL.Evaluator(S)
    Z = dict(np.load(os.path.join(CACHE, run, f"smooth_{int(lo)}_{int(hi)}.npz")))
    zj = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    sel = list(range(0, len(Z["steps"]), every))
    if sel[-1] != len(Z["steps"]) - 1:
        sel.append(len(Z["steps"]) - 1)
    res = {"steps": Z["steps"][sel].tolist()}
    for key in ["real"] + [k for k in Z if k.startswith("fit")]:
        rows = []
        for i in sel:
            p = {k: jnp.asarray(v, jnp.float32) for k, v in unflat(Z[key][i]).items()}
            m = ev.metrics(lambda X: zj(p, jnp.asarray(X)))
            rows.append({k: m[k] for k in ("bpb", "reset", "gain4", "prime", "bits_G")} | {"lpK": m["lpK"]})
        res[key] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        log(key, "bpb", np.round(res[key]["bpb"][[0, len(sel) // 2, -1]], 4), "gain4", np.round(res[key]["gain4"][[0, -1]], 3))
    pickle.dump(res, open(os.path.join(CACHE, run, f"evalsmooth_{int(lo)}_{int(hi)}.pkl"), "wb"))


# ============================================================================ localisation test vs smooth null (CPU)
DXG, LAG = 0.01, 0.04
C_LOC, C_WEAK = 0.79, 0.58  # C0.3 of a logistic with 10-90% width 0.3 dex / 0.5 dex (calibrated in conc_calib)


def conc(r, xs, width=0.3):
    """Fraction of the total |rate| inside the best window of `width` dex, and the window centre."""
    c = np.cumsum(np.abs(r)) * DXG
    nw = int(round(width / DXG))
    w = c[nw:] - c[:-nw]
    j = int(np.argmax(w))
    return float(w[j] / max(c[-1], 1e-30)), float(xs[j] + width / 2)


def conc_calib(x):
    xs = np.arange(x[0] + LAG / 2, x[-1] - LAG / 2 + 1e-9, DXG)
    out = {}
    for wid in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        y = 1 / (1 + np.exp(-(xs - xs.mean()) / (wid / W1090)))
        out[wid] = conc(np.gradient(y, xs), xs)[0]
    out["linear"] = conc(np.ones_like(xs), xs)[0]
    return out


def leg_stats(x, Gser, gap_min=0.1, npair=200):
    """Tracked amplitudes and pairwise inter-channel rotation angles of a Gram series; their time concentration."""
    xs = np.arange(x[0] + LAG / 2, x[-1] - LAG / 2 + 1e-9, DXG)
    T = len(Gser)
    s = np.zeros((T, Gser.shape[1]))
    U = np.zeros_like(Gser)
    for t in range(T):
        s[t], U[t] = eigh_desc(Gser[t])
    W, cs = track_leg(s, U, 0)
    n = s.shape[1]
    TH, AMP = np.zeros((len(xs), n, n)), np.zeros((len(xs), n))
    for a, xm in enumerate(xs):
        i1, i2, im = (int(np.argmin(np.abs(x - v))) for v in (xm - LAG / 2, xm + LAG / 2, xm))
        Wm = W[im]
        D = Wm.T @ (Gser[i2] - Gser[i1]) @ Wm / (x[i2] - x[i1])
        lam = np.diag(Wm.T @ Gser[im] @ Wm)
        AMP[a] = np.sqrt(np.maximum(lam, 0))
        gap = lam[None, :] - lam[:, None]
        th = np.where(np.abs(gap) > gap_min, D / np.where(gap == 0, 1, gap), 0.0)
        np.fill_diagonal(th, 0)
        TH[a] = th
    iu = np.triu_indices(n, 1)
    tot = np.abs(TH).sum(0)[iu] * DXG
    o = np.argsort(-tot)[:npair]
    Cr = np.array([conc(TH[:, iu[0][k], iu[1][k]], xs) for k in o])
    Ca = np.array([conc(np.gradient(AMP[:, k], xs), xs) for k in range(n)])
    pairs = np.stack([iu[0][o], iu[1][o]], 1)
    # band level: energy (sum of sigma^2) of (i) sliding sorted-index bands of the spectrum, (ii) tracked subspaces spanned by
    # b consecutive tracked directions (labels = rank at the window start), b = 2, 4, 8, 16; rotations inside a band are invisible.
    SG = np.array([np.interp(xs, x, s[:, k]) for k in range(n)]).T  # sorted spectrum on the grid
    bands = {}
    for b in (2, 4, 8, 16):
        if b >= n:
            continue
        es = np.array([np.sum(SG[:, k:k + b] ** 2, 1) for k in range(n - b + 1)]).T
        et = np.array([np.sum(AMP[:, k:k + b] ** 2, 1) for k in range(n - b + 1)]).T
        bands[b] = {"sorted": np.array([conc(np.gradient(es[:, k], xs), xs) for k in range(es.shape[1])]),
                    "tracked": np.array([conc(np.gradient(et[:, k], xs), xs) for k in range(et.shape[1])])}
    Cs = np.array([conc(np.gradient(SG[:, k], xs), xs) for k in range(n)])
    return dict(xs=xs, Cr=Cr, Ca=Ca, Cs=Cs, bands=bands, pairs=pairs, rot_tot=tot[o], amp=AMP, W=W,
                frac_cluster=float((cs > 1).mean()))


def localisation(run, lo, hi, degs=(3, 5), nrep=3, seed=0):
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    m = np.where((st >= lo) & (st <= hi))[0]
    x = np.log10(st[m])
    rng = np.random.default_rng(seed)
    out = {"run": run, "lo": lo, "hi": hi, "x": x, "calib": conc_calib(x), "legs": {}}
    xc = x - x.mean()
    for L in LEGS:
        U = F[f"U_{L}"][m].astype(np.float64)
        s = F[f"s_{L}"][m]
        Gr = np.einsum("tij,tj,tkj->tik", U, s ** 2, U)
        r = {"real": leg_stats(x, Gr)}
        flat_ = Gr.reshape(len(x), -1)
        for d in degs:
            X = np.stack([xc ** k for k in range(d + 1)], 1)
            fit = X @ np.linalg.lstsq(X, flat_, rcond=None)[0]
            res = flat_ - fit
            r[f"res_var_frac{d}"] = float(np.sum(res ** 2) / np.sum((flat_ - flat_.mean(0)) ** 2))
            d2 = res[2:] - 2 * res[1:-1] + res[:-2]
            sd = 1.4826 * np.median(np.abs(d2), 0) / np.sqrt(6)
            for k in range(nrep):
                nz = (rng.normal(size=flat_.shape) * sd).reshape(Gr.shape)
                nz = (nz + nz.transpose(0, 2, 1)) / 2
                r[f"null{d}_{k}"] = leg_stats(x, fit.reshape(Gr.shape) + nz)
        for v in r.values():
            if isinstance(v, dict):
                v.pop("W", None)
        out["legs"][L] = r
        rr = r["real"]
        nl = np.concatenate([r[f"null3_{k}"]["Ca"][:, 0] for k in range(nrep)])
        nr = np.concatenate([r[f"null3_{k}"]["Cr"][:, 0] for k in range(nrep)])
        for thr in (C_WEAK, C_LOC):
            msg = []
            for b in rr["bands"]:
                for kind in ("sorted", "tracked"):
                    re_ = np.mean(rr["bands"][b][kind][:, 0] >= thr)
                    nu_ = np.mean(np.concatenate([r[f"null3_{k}"]["bands"][b][kind][:, 0] for k in range(nrep)]) >= thr)
                    msg.append(f"{kind[0]}{b}:{re_:.2f}/{nu_:.2f}")
            log(run, L, f"BANDS C>={thr} real/null", " ".join(msg))
        nlw = np.concatenate([r[f"null3_{k}"]["Ca"][:, 0] for k in range(nrep)])
        nrw = np.concatenate([r[f"null3_{k}"]["Cr"][:, 0] for k in range(nrep)])
        log(run, L, f"C>=0.58: amp real {np.mean(rr['Ca'][:, 0] >= C_WEAK):.3f} null {np.mean(nlw >= C_WEAK):.3f} | "
            f"sorted-sv real {np.mean(rr['Cs'][:, 0] >= C_WEAK):.3f} | rot real {np.mean(rr['Cr'][:, 0] >= C_WEAK):.3f} null {np.mean(nrw >= C_WEAK):.3f}")
        log(run, L, f"amp C>=0.79 real {np.mean(rr['Ca'][:, 0] >= C_LOC):.3f} null {np.mean(nl >= C_LOC):.3f} | "
            f"rot C>=0.79 real {np.mean(rr['Cr'][:, 0] >= C_LOC):.3f} null {np.mean(nr >= C_LOC):.3f} | resvar3 {r['res_var_frac3']:.4f}")
    pickle.dump(out, open(os.path.join(CACHE, run, f"loc_{int(lo)}_{int(hi)}.pkl"), "wb"))


# ============================================================================ functional evaluation (GPU)
NL_KS = ("1", "2", "4", "8", "w")


class FEval:
    """Everything measured per parameter variant: slow.Evaluator metrics (bpb, reset, gain4, prime) and, on the 5,000 nonlocal.py
    contexts (16 val bytes -> byte 17), the last-position log-probs f and the GEOMETRIC k-local projections f_k (mean of centred
    log-probs over the 16 matched windows sharing the last k bytes, k = 1, 2, 4, 8, w = current word), plus mixture gains
    (bits of the mean probability over the matched windows minus bits of f) for k = 4 and w."""

    def __init__(self):
        import jax
        import jax.numpy as jnp
        import models as M
        import slow as SL
        self.jnp = jnp
        self.SL = SL
        self.S = SL.sets()
        self.ev = SL.Evaluator(self.S)
        N = np.load(os.path.join(DYNC, "nonlocal", "sets.npz"))
        self.NX, self.NY = N["X"].astype(np.int32), N["Y"].astype(np.int32)
        self.NW = {k: N[f"W_{k}"].astype(np.int32) for k in NL_KS}
        self.zl = jax.jit(lambda p, x: M.mpslm_apply(p, x, all_positions=False))
        self.zj = jax.jit(lambda p, x: M.mpslm_apply(p, x))

    def last_lp(self, p, X, bs=4000):
        out = []
        for i in range(0, len(X), bs):
            xb = X[i:i + bs]
            n = len(xb)
            if n < bs:
                xb = np.concatenate([xb, np.repeat(xb[:1], bs - n, 0)])
            out.append(np.asarray(self.zl(p, self.jnp.asarray(xb)))[:n])
        Z = np.concatenate(out).astype(np.float64)
        return self.SL.Evaluator.lsm(Z)

    def __call__(self, theta):
        jnp = self.jnp
        p = {k: jnp.asarray(v, jnp.float32) for k, v in unflat(theta).items()}
        m = self.ev.metrics(lambda X: self.zj(p, jnp.asarray(X)))
        r = {k: m[k] for k in ("bpb", "reset", "gain4", "prime", "bits_G", "reset_newline")}
        f = self.last_lp(p, self.NX)
        r["lp"] = f.astype(np.float32)
        ar = np.arange(len(self.NY))
        r["bits"] = (-f[ar, self.NY] / np.log(2)).astype(np.float32)
        for k in NL_KS:
            W = self.NW[k]
            lw = self.last_lp(p, W.reshape(-1, 16)).reshape(len(self.NX), W.shape[1], -1)
            fc = lw - lw.mean(-1, keepdims=True)
            r[f"fk_{k}"] = fc.mean(1).astype(np.float32)  # geometric projection (centred)
            if k in ("4", "w"):
                mx = lw.max(1, keepdims=True)
                mix = mx[:, 0] + np.log(np.exp(lw - mx).mean(1))
                r[f"gainmix_{k}"] = ((-mix[ar, self.NY] + f[ar, self.NY]) / np.log(2)).astype(np.float32)
        return r


def gpu_eval(run, tag):
    """variants_<tag>.npz: names [N], theta [N, P] -> evals_<tag>.pkl (resumable)."""
    od = os.path.join(CACHE, run)
    Z = np.load(os.path.join(od, f"variants_{tag}.npz"), allow_pickle=True)
    names, TH = list(Z["names"]), Z["theta"]
    fn = os.path.join(od, f"evals_{tag}.pkl")
    res = pickle.load(open(fn, "rb")) if os.path.exists(fn) else {}
    fe = FEval()
    t0 = time.time()
    for i, nm in enumerate(names):
        if nm in res:
            continue
        r = fe(TH[i])
        for k in list(r):
            if isinstance(r[k], np.ndarray) and r[k].ndim == 2:
                r[k] = r[k].astype(np.float16)
        res[nm] = r
        if i % 20 == 0:
            log(tag, i, nm, f"bpb {r['bpb']:.4f} gain4 {r['gain4']:.3f} reset {r['reset']:.3f} prime {r['prime']:.3f} ({time.time() - t0:.0f}s)")
        if time.time() - t0 > 120:
            pickle.dump(res, open(fn + ".tmp", "wb"))
            os.replace(fn + ".tmp", fn)
            t0 = time.time()
    pickle.dump(res, open(fn + ".tmp", "wb"))
    os.replace(fn + ".tmp", fn)
    log("gpu_eval done", tag, len(res))


def make_smooth_variants(run, lo, hi, every=3, degs=(1, 2, 3, 5)):
    Z = dict(np.load(os.path.join(CACHE, run, f"smooth_{int(lo)}_{int(hi)}.npz")))
    sel = list(range(0, len(Z["steps"]), every))
    if sel[-1] != len(Z["steps"]) - 1:
        sel.append(len(Z["steps"]) - 1)
    names, TH = [], []
    for i in sel:
        for key in ["real"] + [f"fit{d}" for d in degs]:
            names.append(f"{key}@{int(Z['steps'][i])}")
            TH.append(Z[key][i])
    np.savez(os.path.join(CACHE, run, "variants_smooth.npz"), names=np.array(names, dtype=object), theta=np.array(TH, np.float32))
    log("smooth variants", len(names))


# ============================================================================ ablation variants (CPU)
def leg_map(p, L, M):
    """Apply the linear map M (leg space) to leg L of the model (mode product)."""
    p = {k: np.array(v, np.float64) for k, v in p.items()}
    if L == "I":
        p["A"] = np.einsum("ia,ajk->ijk", M, p["A"])
    elif L == "L":
        p["A"] = np.einsum("ja,iak->ijk", M, p["A"])
    elif L == "O":
        p["A"] = np.einsum("ka,ija->ijk", M, p["A"])
    elif L == "B":
        p["B"] = M @ p["B"]
    else:
        mu = p["emb"].mean(0)
        p["emb"] = mu + (p["emb"] - mu) @ M
    return p


def rot_pair_series(x, Gser, W, i, j, xs):
    """theta_ij(x) as in leg_stats for one pair."""
    out = np.zeros(len(xs))
    for a, xm in enumerate(xs):
        i1, i2, im = (int(np.argmin(np.abs(x - v))) for v in (xm - LAG / 2, xm + LAG / 2, xm))
        w = W[im][:, [i, j]]
        D = w.T @ (Gser[i2] - Gser[i1]) @ w / (x[i2] - x[i1])
        lam = np.diag(w.T @ Gser[im] @ w)
        out[a] = D[0, 1] / (lam[1] - lam[0])
    return out


def make_ablation_variants(run, lo, hi, n_rand=5, n_rot=3, seed=0):
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    i_lo, i_hi = int(np.searchsorted(st, lo)), int(np.searchsorted(st, hi))
    i_hi = min(i_hi, len(st) - 1)
    p_lo, p_hi = load_frame_params(run, i_lo, F), load_frame_params(run, i_hi, F)
    names, TH, meta = [], [], {}
    rng = np.random.default_rng(seed)

    def add(nm, p, **kw):
        names.append(nm)
        TH.append(flat(p).astype(np.float32))
        meta[nm] = kw

    add("base_hi", p_hi, step=int(st[i_hi]))
    add("base_lo", p_lo, step=int(st[i_lo]))
    rev_all, grow_all = p_hi, p_lo
    for L in LEGS:
        U_hi, s_hi = F[f"U_{L}"][i_hi].astype(np.float64), F[f"s_{L}"][i_hi]
        U_lo, s_lo = F[f"U_{L}"][i_lo].astype(np.float64), F[f"s_{L}"][i_lo]
        r = s_lo / s_hi
        M = (U_hi * r) @ U_hi.T
        add(f"specrev_{L}", leg_map(p_hi, L, M), leg=L)
        rev_all = leg_map(rev_all, L, M)
        grow_all = leg_map(grow_all, L, (U_lo / r) @ U_lo.T)
        for k in range(len(s_hi)):
            u = U_hi[:, k]
            add(f"dir_{L}_{k}", leg_map(p_hi, L, np.eye(len(u)) - (1 - r[k]) * np.outer(u, u)), leg=L, k=k,
                s_lo=float(s_lo[k]), s_hi=float(s_hi[k]), u=u.astype(np.float32))
        rho = float(np.median(r))
        for q in range(n_rand):
            u = rng.normal(size=len(r))
            u /= np.linalg.norm(u)
            add(f"rand_{L}_{q}", leg_map(p_hi, L, np.eye(len(u)) - (1 - rho) * np.outer(u, u)), leg=L, rho=rho)
    add("specrev_all", rev_all)
    add("specgrow_all", grow_all)
    # rotation candidates: most time-concentrated inter-channel rotations of the slow window (real data)
    loc = pickle.load(open(os.path.join(CACHE, run, f"loc_{int(lo)}_{int(hi)}.pkl"), "rb"))
    m = np.where((st >= lo) & (st <= hi))[0]
    x = np.log10(st[m])
    for L in LEGS:
        U = F[f"U_{L}"][m].astype(np.float64)
        s = F[f"s_{L}"][m]
        Gr = np.einsum("tij,tj,tkj->tik", U, s ** 2, U)
        sres = np.zeros((len(m), U.shape[1]))
        Ut = np.zeros_like(Gr)
        for t in range(len(m)):
            sres[t], Ut[t] = eigh_desc(Gr[t])
        W, _ = track_leg(sres, Ut, 0)
        rr = loc["legs"][L]["real"]
        xs = rr["xs"]
        order = np.argsort(-rr["Cr"][:, 0])[:n_rot]
        for q, o in enumerate(order):
            i, j = (int(v) for v in rr["pairs"][o])
            C, xc = rr["Cr"][o]
            th = rot_pair_series(x, Gr, W, i, j, xs)
            win = (xs >= xc - 0.15) & (xs <= xc + 0.15)
            ang = float(th[win].sum() * DXG)
            t_post = int(np.argmin(np.abs(x - min(xc + 0.15, x[-1]))))
            t_pre = int(np.argmin(np.abs(x - (xc - 0.15))))
            w = W[t_post][:, [i, j]]
            best = None
            for sg in (1, -1):
                c, s_ = np.cos(sg * ang), np.sin(sg * ang)
                R2 = np.array([[c, -s_], [s_, c]])
                M = np.eye(W.shape[1]) + w @ (R2 - np.eye(2)) @ w.T
                d = np.linalg.norm(M @ Gr[t_post] @ M.T - Gr[t_pre])
                if best is None or d < best[0]:
                    best = (d, M, sg)
            d0 = float(np.linalg.norm(Gr[t_post] - Gr[t_pre]))
            ip = int(m[t_post])
            p_post = load_frame_params(run, ip, F)
            add(f"rot_{L}_{q}", leg_map(p_post, L, best[1]), leg=L, pair=(i, j), C=float(C), xc=float(xc), angle=ang,
                step_post=int(st[ip]), step_pre=int(st[m[t_pre]]), gram_dist_before=d0, gram_dist_after=float(best[0]))
            add(f"rotbase_{L}_{q}", p_post, step=int(st[ip]))
            log(L, q, f"pair {i},{j} C {C:.2f} at x {xc:.2f} angle {ang:.2f} rad; |G_post-G_pre| {d0:.3f} -> {best[0]:.3f}")
    np.savez(os.path.join(CACHE, run, "variants_abl.npz"), names=np.array(names, dtype=object), theta=np.array(TH, np.float32))
    pickle.dump(meta, open(os.path.join(CACHE, run, "variants_abl_meta.pkl"), "wb"))
    log("ablation variants", len(names))


# ============================================================================ analysis (CPU) -> report3/data/paramquanta.json
import json  # noqa: E402

DISP = {"<eos>": "¶", "<unk>": "¿", "\n": "↵", " ": "␣", "\x80": "˙", "\x93": "–", "\x99": "’", "\x9c": "“", "\x9d": "”"}


def vocab():
    v = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
    return v, [DISP.get(c, c) for c in v]


def r4(x):
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.4g}")
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    return x


def width_from_C(C, calib):
    ws = np.array([0.1, 0.2, 0.3, 0.5, 1.0, 2.0])
    cs = np.array([calib[w] for w in ws])
    return float(np.interp(-C, -cs, ws))  # cs decreasing in w


def an_frames(run):
    F = np.load(os.path.join(CACHE, run, "frames.npz"))
    st = F["step"]
    out = {"excess_norm": {}, "imbalance_max": {}, "align": {}, "unresolved_gap_frac": {}, "spectrum": {}}
    at = [10000, 20000, 30000, 60000, 100000, 200000, 400000]
    for a in at:
        i = min(int(np.searchsorted(st, a)), len(st) - 2)
        out["excess_norm"][int(st[i])] = (F["norm_tr"][i] - F["norm_min"][i]) / F["norm_tr"][i]
        out["align"][int(st[i])] = {"rot_O": F["rotO"][i], "dist_reduction": 1 - F["d_post"][i] / F["d_pre"][i]}
        d = {}
        for L in LEGS:
            s = F[f"s_{L}"][i]
            g = -np.diff(s)
            ds = np.abs(F[f"s_{L}"][i + 1] - s)
            d[L] = float(np.mean(g < 2 * np.maximum(ds[:-1], ds[1:])))
            out["spectrum"].setdefault(L, {})[int(st[i])] = {"top": s[:3], "min": s[-1], "median_gap": np.median(g)}
        out["unresolved_gap_frac"][int(st[i])] = d
    m = st >= 20000
    out["imbalance_max"] = {"state": F["qS"][m].max(), "input": F["qT"][m].max(), "translation": F["qc"][m].max()}
    jit = {}
    for a, b in [(37050, 37100), (42300, 42400), (71550, 71750), (81900, 82150), (121750, 121900), (206550, 206700),
                 (235750, 235850), (307100, 307400)]:
        if a in st and b in st:
            i, j = list(st).index(a), list(st).index(b)
            jit[f"{a}-{b}"] = {L: float(np.median(np.abs(F[f"s_{L}"][j] - F[f"s_{L}"][i]))) for L in LEGS}
            jit[f"{b}-next"] = {L: float(np.median(np.abs(F[f"s_{L}"][j + 1] - F[f"s_{L}"][j]))) for L in LEGS}
    out["sv_jitter_close_pairs_vs_2650_steps"] = jit
    return out


def an_growth_rotation(run, lo, hi, lag=0.05):
    F = np.load(os.path.join(CACHE, run, "frames.npz"))
    T = pickle.load(open(os.path.join(CACHE, run, "track.pkl"), "rb"))
    st = F["step"]
    x = np.log10(np.maximum(st, 1))
    out = {}
    for L in LEGS:
        Gf = lambda i: (F[f"U_{L}"][i].astype(np.float64) * F[f"s_{L}"][i] ** 2) @ F[f"U_{L}"][i].T.astype(np.float64)
        dg, of = 0.0, 0.0
        for xm in np.arange(np.log10(lo) + lag, np.log10(hi) - lag + 1e-9, lag):
            i1, i2, im = (int(np.argmin(np.abs(x - v))) for v in (xm - lag / 2, xm + lag / 2, xm))
            W = T[f"W_{L}"][im].astype(np.float64)
            D = W.T @ (Gf(i2) - Gf(i1)) @ W
            lam = np.diag(W.T @ Gf(im) @ W)
            far = np.abs(lam[:, None] - lam[None, :]) > 0.1
            dg += np.sum(np.diag(D) ** 2)
            of += np.sum((D * far) ** 2)
        i0, i1 = int(np.searchsorted(st, lo)), min(int(np.searchsorted(st, hi)), len(st) - 1)
        W0, W1 = T[f"W_{L}"][i0].astype(np.float64), T[f"W_{L}"][i1].astype(np.float64)
        ov = np.abs(np.sum(W0 * W1, 0))
        out[L] = {"rotation_share_of_sq_gram_change": of / (dg + of), "tracked_overlap_lo_hi_median": np.median(ov),
                  "tracked_overlap_lo_hi_top3": ov[:3]}
    return out


def an_loc(run, lo, hi):
    Lc = pickle.load(open(os.path.join(CACHE, run, f"loc_{int(lo)}_{int(hi)}.pkl"), "rb"))
    cal = Lc["calib"]
    out = {"window": [lo, hi], "calib_C03_vs_logistic_width": cal, "legs": {}}
    nulls = lambda r, key: [r[f"null3_{k}"] for k in range(3)]
    for L, r in Lc["legs"].items():
        rr = r["real"]
        o = {"cubic_residual_var_frac": r["res_var_frac3"], "quintic_residual_var_frac": r["res_var_frac5"]}
        for nm, key in (("amplitude", "Ca"), ("sorted_sv", "Cs"), ("pair_rotation", "Cr")):
            re_ = rr[key][:, 0]
            nu = np.concatenate([n[key][:, 0] for n in nulls(r, key)])
            nu5 = np.concatenate([r[f"null5_{k}"][key][:, 0] for k in range(3)])
            o[nm] = {"n": len(re_), "C_q10_50_90_max_real": np.percentile(re_, [10, 50, 90, 100]),
                     "C_q10_50_90_max_null": np.percentile(nu, [10, 50, 90, 100]),
                     "equiv_width_dex_median_real": width_from_C(np.median(re_), cal),
                     "frac_C>=0.58_real": np.mean(re_ >= C_WEAK), "frac_C>=0.58_null3": np.mean(nu >= C_WEAK),
                     "frac_C>=0.58_null5": np.mean(nu5 >= C_WEAK),
                     "frac_C>=0.79_real": np.mean(re_ >= C_LOC), "frac_C>=0.79_null3": np.mean(nu >= C_LOC),
                     "frac_C>=0.79_null5": np.mean(nu5 >= C_LOC)}
            if nm != "sorted_sv":
                hits = np.where(re_ >= C_WEAK)[0]
                o[nm]["real_hits_C>=0.58"] = [{"C": rr[key][h, 0], "centre_log10": rr[key][h, 1],
                                               **({"pair": rr["pairs"][h]} if key == "Cr" else {"index": int(h)})}
                                              for h in hits[np.argsort(-re_[hits])][:10]]
        bands = {}
        for b in rr["bands"]:
            for kind in ("sorted", "tracked"):
                re_ = rr["bands"][b][kind][:, 0]
                nu = np.concatenate([n["bands"][b][kind][:, 0] for n in nulls(r, "x")])
                bands[f"{kind}_{b}"] = {"C_median_real": np.median(re_), "C_max_real": re_.max(), "C_max_null": nu.max(),
                                        "frac_C>=0.58_real": np.mean(re_ >= C_WEAK), "frac_C>=0.58_null": np.mean(nu >= C_WEAK),
                                        "frac_C>=0.79_real": np.mean(re_ >= C_LOC), "frac_C>=0.79_null": np.mean(nu >= C_LOC)}
        o["bands"] = bands
        o["total_pair_rotation_rad_real"] = float(rr["rot_tot"].sum())
        o["total_pair_rotation_rad_null"] = float(np.mean([n["rot_tot"].sum() for n in nulls(r, "x")]))
        o["frac_tracked_in_cluster"] = rr["frac_cluster"]
        out["legs"][L] = o
    return out


MKEYS = ("bpb", "gain4", "reset", "prime", "reset_newline")


def scal(r):
    o = {k: float(r[k]) for k in MKEYS}
    o["gainmix_w"] = float(np.mean(r["gainmix_w"]))
    o["gainmix_4_5k"] = float(np.mean(r["gainmix_4"]))
    o["bits_5k"] = float(np.mean(r["bits"]))
    return o


def centred(lp):
    lp = np.asarray(lp, np.float64)
    return lp - lp.mean(-1, keepdims=True)


def kl_rows(lp_a, lp_b):
    a, b = np.asarray(lp_a, np.float64), np.asarray(lp_b, np.float64)
    return np.sum(np.exp(a) * (a - b), -1)


def locality(rb, rv):
    """Share of an effect (variant - base, centred log-probs on the 5,000 contexts) visible to the k-local projections."""
    d = centred(rv["lp"]) - centred(rb["lp"])
    tot = np.sum(d ** 2)
    out = {}
    for k in NL_KS:
        dk = np.asarray(rv[f"fk_{k}"], np.float64) - np.asarray(rb[f"fk_{k}"], np.float64)
        out[f"explained_by_last_{k}"] = 1 - np.sum((d - dk) ** 2) / tot
    out["nonlocal_share_beyond4"] = np.sum((d - (np.asarray(rv["fk_4"], np.float64) - np.asarray(rb["fk_4"], np.float64))) ** 2) / tot
    return out


class Ctx:
    def __init__(self):
        N = np.load(os.path.join(DYNC, "nonlocal", "sets.npz"))
        self.X, self.Y = N["X"], N["Y"]
        self.V, self.names = vocab()

    def text(self, i, n=14):
        return "".join(self.names[b] for b in self.X[i, -n:]) + " → " + self.names[self.Y[i]]


def card_bytes(vec, names, k=5):
    o = np.argsort(-vec)
    return {"plus": [(names[i], float(vec[i])) for i in o[:k]], "minus": [(names[i], float(vec[i])) for i in o[::-1][:k]]}


def effect_summary(rb, rv, cx, k=8):
    """What the parameter change base -> variant REMOVES, read as what the base has that the variant lacks."""
    kl = kl_rows(rb["lp"], rv["lp"])
    top = np.argsort(-kl)[:k]
    pb, pv = np.exp(np.asarray(rb["lp"], np.float64)), np.exp(np.asarray(rv["lp"], np.float64))
    dp = (pb - pv)[np.argsort(-kl)[:200]].mean(0)  # mean shift on the 200 most affected contexts
    dbits = np.asarray(rv["bits"], np.float64) - np.asarray(rb["bits"], np.float64)  # >0: the variant is worse
    lastb = cx.X[:, -1]
    byl = {}
    for b in np.unique(lastb):
        mk = lastb == b
        if mk.sum() >= 30:
            byl[cx.names[b]] = float(dbits[mk].mean())
    byn = {}
    for b in np.unique(cx.Y):
        mk = cx.Y == b
        if mk.sum() >= 30:
            byn[cx.names[b]] = float(dbits[mk].mean())
    sl = sorted(byl.items(), key=lambda z: -z[1])
    sn = sorted(byn.items(), key=lambda z: -z[1])
    return {"mean_kl_bits": float(kl.mean() / np.log(2)), "kl_top1pct_share": float(np.sort(kl)[::-1][:50].sum() / kl.sum()),
            "top_contexts": [(cx.text(i), float(kl[i] / np.log(2)), float(dbits[i])) for i in top],
            "next_byte_shift_top200": card_bytes(dp, cx.names),
            "dbits_by_last_byte_worst": sl[:5], "dbits_by_next_byte_worst": sn[:5],
            "dbits_mean": float(dbits.mean()), "locality": locality(rb, rv)}


def logit_card(p, L, u, names):
    """Direction u of leg L: state legs (I, O, B) -> centred readout u.B (which next bytes it favours when the state points along
    u); input legs (L, E) -> which input bytes load on it (E_c u; for L the constant channel 0 is dropped)."""
    if L in ("I", "O", "B"):
        v = u @ (p["B"] - p["B"].mean(1, keepdims=True))
        return {"readout": card_bytes(v, names)}
    E = p["emb"] - p["emb"].mean(0)
    uu = u[1:] if L == "L" else u
    return {"input_loading": card_bytes(E @ uu, names), "const_channel_weight": float(u[0] ** 2) if L == "L" else None}



def conc_series(x, y, width=0.3, dx=0.005):
    """C0.3 of a curve given on (non-uniform) x: interpolate, light smoothing (0.02 dex), |derivative| concentration."""
    xg = np.arange(x[0], x[-1], dx)
    yg = np.interp(xg, x, y)
    k = np.exp(-0.5 * (np.arange(-8, 9) * dx / 0.02) ** 2)
    k /= k.sum()
    ys = np.convolve(np.pad(yg, 8, mode="edge"), k, "valid")
    d = np.abs(np.gradient(ys, xg))
    c = np.cumsum(d) * dx
    n = int(round(width / dx))
    w = c[n:] - c[:-n]
    j = int(np.argmax(w))
    return float(w[j] / max(c[-1], 1e-30)), float(xg[j] + width / 2)


def an_smooth(run, lo, hi):
    Z = np.load(os.path.join(CACHE, run, f"smooth_{int(lo)}_{int(hi)}.npz"))
    E = pickle.load(open(os.path.join(CACHE, run, "evals_smooth.pkl"), "rb"))
    keys = sorted({n.split("@")[0] for n in E})
    steps = sorted({int(n.split("@")[1]) for n in E})
    x = np.log10(steps)
    out = {"param_residual_frac_of_displacement": {d: float(Z[f"res_rel{d}"]) for d in (1, 2, 3, 5)},
           "param_jitter_rms_per_ckpt": float(Z["jitter_rms_per_ckpt"]), "steps": steps, "curves": {}, "per_context": {}}
    real = {k: np.array([scal(E[f"real@{s}"])[k] for s in steps]) for k in scal(E[f"real@{steps[0]}"])}
    Breal = np.array([np.asarray(E[f"real@{s}"]["bits"], np.float64) for s in steps])
    Lreal = np.array([centred(E[f"real@{s}"]["lp"]) for s in steps])
    for key in keys:
        cur = {k: np.array([scal(E[f"{key}@{s}"])[k] for s in steps]) for k in real}
        out["curves"][key] = {k: v for k, v in cur.items()}
        if key == "real":
            continue
        dev = {k: float(np.sqrt(np.mean((cur[k] - real[k]) ** 2)) / (np.ptp(real[k]) + 1e-12)) for k in real}
        B = np.array([np.asarray(E[f"{key}@{s}"]["bits"], np.float64) for s in steps])
        Lp = np.array([centred(E[f"{key}@{s}"]["lp"]) for s in steps])
        r2_bits = 1 - np.sum((B - Breal) ** 2) / np.sum((Breal - Breal.mean(0)) ** 2)
        r2_lp = 1 - np.sum((Lp - Lreal) ** 2) / np.sum((Lreal - Lreal.mean(0)) ** 2)
        # function-side sharpness of per-context trajectories, real vs smoothed parameters (contexts with a sizeable change)
        big = np.where(np.abs(Breal[-1] - Breal[0]) > 0.5)[0][:600]
        Cr = np.array([conc_series(x, Breal[:, i])[0] for i in big])
        Cf = np.array([conc_series(x, B[:, i])[0] for i in big])
        out["per_context"][key] = {"rms_dev_over_range": dev, "R2_bits_trajectories": float(r2_bits), "R2_lp_trajectories": float(r2_lp),
                                   "n_ctx_change_gt_0.5bits": int(len(big)),
                                   "ctx_C03_real_q50_q90": np.percentile(Cr, [50, 90]), "ctx_C03_smooth_q50_q90": np.percentile(Cf, [50, 90]),
                                   "ctx_frac_C>=0.79_real": float(np.mean(Cr >= C_LOC)), "ctx_frac_C>=0.79_smooth": float(np.mean(Cf >= C_LOC)),
                                   "ctx_C03_corr_real_vs_smooth": float(np.corrcoef(Cr, Cf)[0, 1])}
    return out


def an_abl(run, cx, top_dirs=6):
    E = pickle.load(open(os.path.join(CACHE, run, "evals_abl.pkl"), "rb"))
    meta = pickle.load(open(os.path.join(CACHE, run, "variants_abl_meta.pkl"), "rb"))
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    i_hi = int(np.where(st == meta["base_hi"]["step"])[0][0])
    p_hi = load_frame_params(run, i_hi, F)
    b, l0 = E["base_hi"], E["base_lo"]
    mb, ml = scal(b), scal(l0)
    tot = {k: ml[k] - mb[k] for k in mb}
    frac = lambda r: {k: (scal(r)[k] - mb[k]) / tot[k] if abs(tot[k]) > 1e-9 else None for k in mb}
    out = {"base_hi": mb, "base_lo": ml, "slow_change_hi_minus_lo": {k: -v for k, v in tot.items()},
           "spectral": {}, "directions": {}, "random": {}, "rotations": {}}
    out["spectral"]["all_legs_reverted_at_hi"] = {"frac_of_slow_change_undone": frac(E["specrev_all"]), **effect_summary(b, E["specrev_all"], cx)}
    gr = E["specgrow_all"]
    out["spectral"]["all_legs_grown_from_lo"] = {"frac_of_slow_change_produced": {k: (scal(gr)[k] - ml[k]) / (-tot[k]) if abs(tot[k]) > 1e-9 else None for k in mb}}
    for L in LEGS:
        out["spectral"][f"{L}_reverted_at_hi"] = {"frac_of_slow_change_undone": frac(E[f"specrev_{L}"]),
                                                  "mean_kl_bits": float(kl_rows(b["lp"], E[f"specrev_{L}"]["lp"]).mean() / np.log(2))}
        dirs = [n for n in E if n.startswith(f"dir_{L}_")]
        effs = {n: float(kl_rows(b["lp"], E[n]["lp"]).mean() / np.log(2)) for n in dirs}
        rnd = [float(kl_rows(b["lp"], E[n]["lp"]).mean() / np.log(2)) for n in E if n.startswith(f"rand_{L}_")]
        out["random"][L] = {"mean_kl_bits": rnd, "rho": meta[f"rand_{L}_0"]["rho"]}
        sum_frac = {k: sum(frac(E[n])[k] or 0 for n in dirs) for k in mb}
        out["directions"][L] = {"n": len(dirs), "sum_over_single_direction_reversals_frac_undone": sum_frac,
                                "mean_kl_bits_all": sorted(effs.values(), reverse=True), "top": []}
        for n in sorted(effs, key=lambda z: -effs[z])[:top_dirs]:
            mt = meta[n]
            out["directions"][L]["top"].append({"name": n, "k": mt["k"], "s_lo": mt["s_lo"], "s_hi": mt["s_hi"],
                                                "frac_of_slow_change_undone": frac(E[n]), **effect_summary(b, E[n], cx),
                                                "card": logit_card(p_hi, L, mt["u"].astype(np.float64), cx.names)})
    for n in [n for n in E if n.startswith("rot_")]:
        mt = meta[n]
        rb = E[n.replace("rot_", "rotbase_")]
        out["rotations"][n] = {**{k: mt[k] for k in ("leg", "pair", "C", "xc", "angle", "step_post", "step_pre",
                                                    "gram_dist_before", "gram_dist_after")},
                               **effect_summary(rb, E[n], cx)}
    return out, E


def time_lock(run, abl_out, E_abl, cx):
    """Do the contexts most affected by a candidate's rotate-back change, in the real run, mostly between the candidate's pre and
    post checkpoints? Compares the share of each context's total slow-window |change| (centred log-probs) that falls inside
    [pre, post] for the 50 most affected contexts vs all contexts, and the alignment (cosine) of the real change in [pre, post]
    with the rotate-back effect."""
    ES = pickle.load(open(os.path.join(CACHE, run, "evals_smooth.pkl"), "rb"))
    steps = np.array(sorted({int(n.split("@")[1]) for n in ES}))
    Lr = np.array([centred(ES[f"real@{s}"]["lp"]) for s in steps])
    path = np.sum(np.linalg.norm(np.diff(Lr, axis=0), axis=-1), 0)  # per context total path length
    out = {}
    for n, r in abl_out["rotations"].items():
        a = int(np.argmin(np.abs(steps - r["step_pre"])))
        c = int(np.argmin(np.abs(steps - r["step_post"])))
        if c <= a:
            continue
        seg = np.sum(np.linalg.norm(np.diff(Lr[a:c + 1], axis=0), axis=-1), 0)
        share = seg / np.maximum(path, 1e-12)
        rb, rv = E_abl[n.replace("rot_", "rotbase_")], E_abl[n]
        kl = kl_rows(rb["lp"], rv["lp"])
        top = np.argsort(-kl)[:50]
        eff = centred(rb["lp"]) - centred(rv["lp"])  # what the rotation (pre -> post) added
        dreal = Lr[c] - Lr[a]
        cos = np.sum(eff[top] * dreal[top]) / (np.linalg.norm(eff[top]) * np.linalg.norm(dreal[top]) + 1e-12)
        expected = (np.log10(steps[c]) - np.log10(steps[a])) / (np.log10(steps[-1]) - np.log10(steps[0]))
        out[n] = {"steps_pre_post_evaluated": [int(steps[a]), int(steps[c])], "share_in_window_top50": float(share[top].mean()),
                  "share_in_window_all": float(share.mean()), "share_expected_uniform_in_logt": float(expected),
                  "cos_real_change_vs_rotation_effect_top50": float(cos),
                  "effect_norm_over_real_change_norm_top50": float(np.linalg.norm(eff[top]) / (np.linalg.norm(dreal[top]) + 1e-12))}
    return out


def eps_match(abl1, E1, E3):
    """Content matching of single-direction growth reversals across eps (0.1 vs 0.03): effect vectors = per-context change of the
    true-byte bits (5,000 contexts); best-cosine partner per direction vs the cosine between unrelated directions."""
    out = {}
    for L in LEGS:
        d1 = [n for n in E1 if n.startswith(f"dir_{L}_")]
        d3 = [n for n in E3 if n.startswith(f"dir_{L}_")]
        V1 = np.array([np.asarray(E1[n]["bits"], np.float64) - np.asarray(E1["base_hi"]["bits"], np.float64) for n in d1])
        V3 = np.array([np.asarray(E3[n]["bits"], np.float64) - np.asarray(E3["base_hi"]["bits"], np.float64) for n in d3])
        nz = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
        C = nz(V1) @ nz(V3).T
        mag1 = np.linalg.norm(V1, axis=1)
        top = np.argsort(-mag1)[:8]
        best = C.argmax(1)
        out[L] = {"top_by_effect": [{"k_eps0.1": int(d1[i].split("_")[-1]), "best_k_eps0.03": int(d3[best[i]].split("_")[-1]),
                                     "cos": float(C[i, best[i]])} for i in top],
                  "median_best_cos_all": float(np.median(C.max(1))), "median_cos_all_pairs": float(np.median(np.abs(C))),
                  "leg_level_cos_specrev": float(nz(np.array([np.asarray(E1[f"specrev_{L}"]["bits"], np.float64) - np.asarray(E1["base_hi"]["bits"], np.float64)]))[0]
                                                @ nz(np.array([np.asarray(E3[f"specrev_{L}"]["bits"], np.float64) - np.asarray(E3["base_hi"]["bits"], np.float64)]))[0])}
    return out



def analyse():
    r1, r3_ = RUNS["0.1"], RUNS["0.03"]
    cx = Ctx()
    out = {"_notes": [], "definitions": __doc__}
    out["frames"] = {"eps0.1": an_frames(r1), "eps0.03": an_frames(r3_)}
    out["growth_vs_rotation"] = {"eps0.1_25k_400k": an_growth_rotation(r1, 25000, 400000)}
    out["localisation"] = {"eps0.1_slow_25k_400k": an_loc(r1, 25000, 400000),
                           "eps0.1_early_control_2k_26.5k": an_loc(r1, 2000, 26500),
                           "eps0.03_slow_40k_482k": an_loc(r3_, 40000, 482400)}
    p3 = os.path.join(CACHE, r3_, "loc_3500_46000.pkl")
    if os.path.exists(p3):
        out["localisation"]["eps0.03_early_control_3.5k_46k"] = an_loc(r3_, 3500, 46000)
    if os.path.exists(os.path.join(CACHE, r1, "evals_smooth.pkl")):
        out["smooth_trajectory"] = an_smooth(r1, 25000, 400000)
    E1 = E3 = None
    if os.path.exists(os.path.join(CACHE, r1, "evals_abl.pkl")):
        out["ablation_eps0.1"], E1 = an_abl(r1, cx)
        if os.path.exists(os.path.join(CACHE, r1, "evals_smooth.pkl")):
            out["time_lock_rotation_candidates"] = time_lock(r1, out["ablation_eps0.1"], E1, cx)
    if os.path.exists(os.path.join(CACHE, r3_, "evals_abl.pkl")):
        out["ablation_eps0.03"], E3 = an_abl(r3_, cx)
    if E1 is not None and E3 is not None:
        out["eps_match"] = eps_match(out["ablation_eps0.1"], E1, E3)
    pw = os.path.join(CACHE, r1, "det_hmin_25000_400000.pkl")
    if os.path.exists(pw):
        out["power_calibration_eps0.1"] = an_power(r1)
        dets = {}
        Zs = np.load(os.path.join(CACHE, r1, "smooth_25000_400000.npz"))
        dets["tied_eps0.1_hmin_25k_400k"] = an_det(pw, Zs["real"].astype(np.float64))
        for g in ("raw", "fixed25"):
            f = os.path.join(CACHE, r1, f"det_{g}_25000_400000.pkl")
            if os.path.exists(f):
                dets[f"tied_eps0.1_{g}_25k_400k"] = an_det(f)
        ru = "r3_u_chi64_eps0.1_lr0.02"
        for pos in (3, 8, 15):
            f = os.path.join(CACHE, ru, f"det_raw_pos{pos}_30000_400000.pkl")
            if os.path.exists(f):
                dets[f"untied_eps0.1_pos{pos}_raw_30k_400k"] = an_det(f)
        out["new_detectors_real"] = dets
    for tag in ("0.1", "0.03"):
        f = os.path.join(CACHE, RUNS[tag], "evals_shape.pkl")
        if os.path.exists(f):
            Es = pickle.load(open(f, "rb"))
            mb, ml = scal(Es["base_hi"]), scal(Es["base_lo"])
            o = {}
            for n in Es:
                if n.startswith("shape"):
                    ref = mb if n != "shapegrow_all" else ml
                    o[n] = {k: (scal(Es[n])[k] - ref[k]) / ((ml[k] - mb[k]) if n != "shapegrow_all" else (mb[k] - ml[k])) for k in mb}
                    o[n]["mean_kl_bits_vs_base"] = float(kl_rows(Es["base_hi" if n != "shapegrow_all" else "base_lo"]["lp"], Es[n]["lp"]).mean() / np.log(2))
            out[f"spectral_shape_eps{tag}"] = o
    if os.path.exists(os.path.join(CACHE, "pca", "pca_e01.pkl")):
        out["pca_events"] = an_pca()
    vf = os.path.join(CACHE, "blind", "verdicts.json")
    if os.path.exists(vf):
        out["blind_tsmix"] = json.load(open(vf))
    sf = os.path.join(CACHE, "blind", "scored.json")
    if os.path.exists(sf):
        out["blind_tsmix_scored"] = json.load(open(sf))
    out["_notes"] = notes(out)
    json.dump(r4(out), open(OUT, "w"), indent=1, ensure_ascii=False)
    log("wrote", OUT)
    return out


def notes(out):
    N = []
    g = lambda v, f=".2f": format(v, f) if isinstance(v, (int, float, np.floating)) and v is not None else str(v)
    fr = out["frames"]["eps0.1"]
    N.append("[gauge/frames] Checkpoints put in the min-norm gauge (cached dyn_measure gauges) and then horizontally aligned (O(64) x "
             "O(31) rotation minimising the step distance): the alignment rotation is ~0.003 rad/step and removes only 0.1-0.3% of the "
             f"step distance, i.e. the moving min-norm gauge does not drift. Excess norm of the trained point over the min-norm point "
             f"{g(min(fr['excess_norm'].values()), '.3f')}-{g(max(fr['excess_norm'].values()), '.3f')}; gauge-fit residuals <= "
             f"{g(max(fr['imbalance_max'].values()), '.1e')}.")
    N.append("[conditioning] The in- and out-state legs (I, O) have dense spectra (64 SVs in ~[0.85, 3], median gap ~0.01): 50-73% of "
             "adjacent gaps are smaller than 2x the per-checkpoint SV change at 30k-100k (6-8% at 400k), so single I/O singular vectors "
             "are ill-defined through much of the slow regime and are tracked as clusters. L, E and B are well resolved.")
    gr = out["growth_vs_rotation"]["eps0.1_25k_400k"]
    N.append("[growth vs rotation] Share of the squared Gram change (per 0.05 dex) that is rotation between resolved directions: " +
             ", ".join(f"{L} {gr[L]['rotation_share_of_sq_gram_change']:.2f}" for L in LEGS) +
             ". Tracked frames rotate a lot overall (median overlap 25k vs 400k " +
             ", ".join(f"{L} {gr[L]['tracked_overlap_lo_hi_median']:.2f}" for L in LEGS) + "), mostly between spectral neighbours.")
    lo = out["localisation"]["eps0.1_slow_25k_400k"]["legs"]
    N.append("[D1 Tucker-frame localisation, slow regime 25k-400k] Fraction of tracked amplitudes with C0.3 >= 0.58 (~0.5-dex logistic): " +
             ", ".join(f"{L} {lo[L]['amplitude']['frac_C>=0.58_real']:.3f} (null {lo[L]['amplitude']['frac_C>=0.58_null3']:.3f})" for L in LEGS) +
             "; >= 0.79 (0.3 dex): 0 in every leg. Median amplitude C0.3 0.35-0.39 (~1.2-1.5 dex wide). Pair rotations at >= 0.58: " +
             ", ".join(f"{L} {lo[L]['pair_rotation']['frac_C>=0.58_real']:.2f}/{lo[L]['pair_rotation']['frac_C>=0.58_null3']:.2f}" for L in LEGS) +
             " (real/null). Band energies (sorted-index and tracked-subspace bands of 2-16 directions): 0 at >= 0.58 in every leg, real and null. "
             "A cubic in log t per Gram entry leaves 0.1-0.6% of the slow-window Gram variance (early-cascade control window: 2.8-6%).")
    if "power_calibration_eps0.1" in out:
        pw = out["power_calibration_eps0.1"]["events"]
        cnt = lambda d, pred: (sum(int(r["recovered"][d]) for r in pw if pred(r)), sum(1 for r in pw if pred(r)))
        real = lambda r: not r["type"].startswith("SHAM") and r["type"] != "staggered"
        N.append("[POWER, injected events into the real late trajectory, natural sizes, centres 60k/120k/250k, widths 0.1/0.3/0.5 dex] "
                 f"D1 (the original Tucker-frame detector) recovers {cnt('d1', real)[0]}/{cnt('d1', real)[1]}: steals "
                 f"{cnt('d1', lambda r: r['type'] == 'steal')[0]}/{cnt('d1', lambda r: r['type'] == 'steal')[1]} (blind to in-cluster steals), "
                 f"SV growth {cnt('d1', lambda r: r['type'] == 'growth')[0]}/{cnt('d1', lambda r: r['type'] == 'growth')[1]} (only the 250k ones: "
                 "earlier events are diluted by the drift), rewirings "
                 f"{cnt('d1', lambda r: r['type'] == 'rewire')[0]}/{cnt('d1', lambda r: r['type'] == 'rewire')[1]}. So the D1 null alone says "
                 "nothing about steals and little about growth events before ~200k. D3 (coherent-step matched filter on fixed-frame "
                 f"entries of A, B, emb, h0 and every leg Gram) recovers {cnt('d3', real)[0]}/{cnt('d3', real)[1]}: by width "
                 + ", ".join(f"{w} dex {cnt('d3', lambda r, w=w: real(r) and r['w'] == w)[0]}/{cnt('d3', lambda r, w=w: real(r) and r['w'] == w)[1]}" for w in (0.1, 0.3, 0.5))
                 + f"; staggered 3x0.1-dex steps {cnt('d3', lambda r: r['type'] == 'staggered')[0]}/{cnt('d3', lambda r: r['type'] == 'staggered')[1]}; "
                 f"3-dex-wide SHAM changes flagged {cnt('d3', lambda r: r['type'].startswith('SHAM'))[0]}/{cnt('d3', lambda r: r['type'].startswith('SHAM'))[1]} "
                 "(the broad rewiring). D2 (per-curve step share) is unreliable (fires on 4/8 shams) and is not used for conclusions.")
    if "new_detectors_real" in out:
        nd = out["new_detectors_real"]
        def mx(o, ws):
            return max(max(v["max_ratio_to_threshold_by_width"][w] for w in ws) for v in o["d3"].values())
        parts = [f"{k}: <=0.1 dex max {mx(o, (0.05, 0.1)):.2f}, 0.2-0.5 dex max {mx(o, (0.2, 0.3, 0.5)):.2f}" for k, o in nd.items()]
        N.append("[D3 on the REAL trajectories, ratio of the strongest coherent step to the family-wise null threshold "
                 "(quintic-smooth trajectory + phase-randomised residual surrogates = SGD-like correlated noise)] " + "; ".join(parts) + ".")
        t = nd.get("tied_eps0.1_hmin_25k_400k", {})
        if "strongest_A_step_w0.3" in t:
            s = t["strongest_A_step_w0.3"]
            N.append(f"[D3 real hits are diffuse] No real detection at widths <= 0.1 dex in any block, gauge (moving min-norm, raw trained, one "
                     f"fixed 25k gauge) or untied position, while injected 0.1-dex events of every type are recovered. At 0.2-0.5 dex all "
                     f"blocks exceed the threshold together (by 1.1-1.3x), in the first part of the window (tied: 34k-130k; untied: 49k-260k). "
                     f"The strongest A step (w 0.3 at 10^{s['x0_log10']:.2f}) is spread over all Tucker directions: participation "
                     f"{s['tucker_spread']['I']['participation']:.0f}/64 (I), {s['tucker_spread']['L']['participation']:.0f}/32 (L), "
                     f"{s['tucker_spread']['O']['participation']:.0f}/64 (O); top-3 share {s['tucker_spread']['O']['top3_share']:.2f} - an injected "
                     "rewiring has participation ~2 and a steal ~13. Read: a global, non-polynomial bend of the whole trajectory as the "
                     "early cascade's tail fades (a 3-dex sham also triggers D3), not a Tucker event; broad (0.3-0.5 dex) events in "
                     "40k-130k cannot be strictly excluded by this null.")
    if "smooth_trajectory" in out:
        s = out["smooth_trajectory"]
        c3 = s["per_context"]["fit3"]
        N.append(f"[functional test of the non-smooth part] Replacing theta(t) by its per-coordinate cubic in log t (deleting "
                 f"{s['param_residual_frac_of_displacement'][3]:.0%} of the slow-window parameter displacement, 97% of it in A) "
                 f"reproduces the aggregate curves (rms error / range: bpb {c3['rms_dev_over_range']['bpb']:.3f}, gain4 "
                 f"{c3['rms_dev_over_range']['gain4']:.3f}, reset {c3['rms_dev_over_range']['reset']:.3f}, prime "
                 f"{c3['rms_dev_over_range']['prime']:.3f}) and per-context trajectories (R^2 true-byte bits {c3['R2_bits_trajectories']:.2f}, "
                 f"centred log-probs {c3['R2_lp_trajectories']:.2f}; quintic {s['per_context']['fit5']['R2_bits_trajectories']:.2f} / "
                 f"{s['per_context']['fit5']['R2_lp_trajectories']:.2f}). Per-context sharpness survives smoothing: contexts with C0.3 >= 0.79 "
                 f"real {c3['ctx_frac_C>=0.79_real']:.3f} vs smoothed {c3['ctx_frac_C>=0.79_smooth']:.3f}; per-context C correlation "
                 f"{c3['ctx_C03_corr_real_vs_smooth']:.2f}. => step-like per-context function changes do not require parameter events; "
                 "they arise from smooth parameter motion through the nonlinear readout.")
    if "ablation_eps0.1" in out:
        ab = out["ablation_eps0.1"]
        fr_ = []
        for L in LEGS:
            kl = np.array(ab["directions"][L]["mean_kl_bits_all"])
            fr_.append(f"{L} {np.mean(kl > max(ab['random'][L]['mean_kl_bits'])):.2f}")
        N.append("[single-direction growth reversal at 400k] Shrinking one Tucker direction back to its 25k singular value changes the "
                 "predictions about as much as shrinking a RANDOM direction of that leg by the median factor: fraction of directions whose "
                 "effect exceeds the largest of 5 random controls: " + ", ".join(fr_) + ". Individual Tucker directions are not "
                 "privileged functional units of the slow regime.")
        tops = []
        for L in ("L", "B", "O"):
            for t in ab["directions"][L]["top"][:4]:
                if t["k"] == 0 or (t["card"].get("const_channel_weight") or 0) > 0.3:
                    continue  # scale-like directions (h0 / constant-channel pass-through) act as a temperature
                tops.append(f"{t['name']} (sv {t['s_lo']:.2f}->{t['s_hi']:.2f}; KL {t['mean_kl_bits']:.3f} bits; non-local share "
                            f"{t['locality']['nonlocal_share_beyond4']:.2f}; most hurt: {t['top_contexts'][0][0]!r}; adds "
                            f"{', '.join(b for b, _ in t['next_byte_shift_top200']['plus'][:2])})")
                break
        N.append("[cards, examples] " + "; ".join(tops) + ". Plain reading: L_26 (doubles over the slow regime) = 'after a common "
                 "phrase + space, predict t (the)', e.g. 'At the end of ' -> t; B_1 = the space-vs-letter readout of word ends; O_8 = "
                 "letter completions inside words. The largest single-direction effects (I_0, L_25: KL 3.4 / 4.1 bits) are scale "
                 "directions (h0 pass-through, constant input channel) whose shrinking acts as a softmax temperature. All of these grow "
                 "smoothly (no localised growth): they are content of the smooth drift, not quanta.")
        tl = out.get("time_lock_rotation_candidates", {})
        if tl:
            sh = [(v["share_in_window_top50"], v["share_in_window_all"]) for v in tl.values()]
            N.append("[rotation candidates, rotate-back] The 15 most time-concentrated inter-channel rotations (3 per leg; all within "
                     "the smooth-null range) were rotated back at their post checkpoint. The 50 contexts each one affects most change in "
                     f"the real run inside the candidate's window by the same share of their path as all contexts (top-50 mean "
                     f"{np.mean([a for a, b in sh]):.2f} vs all {np.mean([b for a, b in sh]):.2f}): no function-side time-locking.")
    if "eps_match" in out:
        em = out["eps_match"]
        N.append("[eps 0.03 content match of single-direction effects] median best cosine " +
                 ", ".join(f"{L} {em[L]['median_best_cos_all']:.2f} (unrelated {em[L]['median_cos_all_pairs']:.2f})" for L in LEGS) +
                 "; whole-leg spectral reversals match closely (cos " + ", ".join(f"{L} {em[L]['leg_level_cos_specrev']:.2f}" for L in LEGS) +
                 "). A few strong directions match one-to-one (I_0, L_25, B_1, O_1: cos 0.84-0.98); most do not, as expected for "
                 "near-degenerate spectra whose individual vectors are not identifiable.")
    if "spectral_shape_eps0.1" in out:
        o = out["spectral_shape_eps0.1"]["shape_all"]
        N.append("[whole-spectrum interventions are not interpretable here] Reverting every leg's spectrum (raw, or shape-only with "
                 f"the norm preserved) at 400k to its 25k values wrecks the model (shape-only: bpb change {o['bpb']:.0f}x the whole "
                 "slow-regime change): in a multiplicative chain with carried log-norms, rescaling the dominant pass-through directions "
                 "acts as a large softmax temperature. These numbers are reported in the JSON but not used for the accounting.")
    if "pca_events" in out:
        pe = out["pca_events"]
        e = pe["e01"]
        wd = pe["window_dependence_eps0.1"]
        N.append("[PCA of the displacement, eps 0.1, 25k-400k, uniform log-t grid] energy shares " +
                 ", ".join(f"PC{r['pc']} {r['energy']:.3f}" for r in e["pcs"][:4]) +
                 ". The PC time courses are the generic modes of a smooth curve (PC k has k-1 turning points), with the same energies and "
                 "C0.3 as the PCs of a quintic-smoothed trajectory (no events by construction). Sigmoid fits do not beat a quadratic for "
                 "PC2/PC3 (gain " + f"{e['pcs'][1]['gain_over_quadratic']:.2f} / {e['pcs'][2]['gain_over_quadratic']:.2f}" + "). PC2's turning point sits "
                 "at a fixed FRACTION of the analysis window (" + ", ".join(f"{w['window'][0] // 1000}k-{w['window'][1] // 1000}k: 10^{w['pc2_extrema_log10'][0]:.2f}" for w in wd) +
                 ") - a window-locked Karhunen-Loeve mode, not an event at a fixed time. The same holds in the raw trained gauge (functional "
                 "match cos 0.99), at eps 0.03 and for seed 1 (PC2 extremum 0.34-0.37 of their windows).")
        u = e.get("units", {})
        if u:
            N.append(f"[units vs PCs] Removing PC1 (the broad 90% component) removes the step of {u['per_pc'][0]['frac_units_step_explained>=0.5']:.0%} of the "
                     f"{u['n_localised']} HM-1 localised contexts; PC2 {u['per_pc'][1]['frac_units_step_explained>=0.5']:.0%}, PC3 "
                     f"{u['per_pc'][2]['frac_units_step_explained>=0.5']:.0%}. Units whose onset lies in PC2's most active window are explained by "
                     f"it more often ({u['per_pc'][1]['frac_explained_among_timelocked']:.0%} vs {u['per_pc'][1]['frac_explained_among_not_timelocked']:.0%}), "
                     "but that window moves with the analysis window, so this is not time-locking to an event.")
        tr = pe.get("transfer_spectrum", {})
        if tr:
            N.append("[byte-averaged transfer M_bar, sub-leading spectrum] eps 0.1: mu_2 is real and its g falls smoothly 0.49 -> 0.22 "
                     "(25k -> 400k); mu_3 leaves the band near 22k via a complex-pair -> real collision, then collides with mu_4 again "
                     "(a complex pair with theta ~0.05 at g ~0.7) in 32k-64k and re-splits; afterwards its g falls 0.70 -> 0.45 (64k-200k). "
                     "The rerun (same seed, different float noise) is identical. Seed 1 has a different sequence (mu_3 dives at 25k-63k, "
                     "mu_2/mu_3 meet near 100k); eps 0.03 has mu_2/mu_3 near-degenerate from ~80k on. The deeper band (g ~0.9-1.4) does NOT "
                     "compress: its spread grows and it recedes as mu_2, mu_3 separate. The collision window overlaps D3's diffuse bend (35k-130k), "
                     "but the parameter velocity puts <1% of its M_bar change into the colliding pair's eigenframe-rotation generators "
                     "(the minimal-model forecast is >= 50%); localised-unit onset histograms are almost the same for seed 0 and seed 1 despite "
                     "the different event sequences. Eq. (A) needs a lag-resolved residual drive that is not defined on TinyStories; not tested.")
    if "blind_tsmix_scored" in out:
        N.append("[BLIND planted-in-TinyStories control, scored] Per-run detectors found no parameter event in any of the 5 runs, i.e. they "
                 "MISSED the 3 planted runs (A, B, D); the planted runs were identified only from cross-run differences (B, D planted, E twin: "
                 "correct; A vs C undecided), and the planted object was located correctly (readout columns of the target capitals A-P, "
                 "embedding rows of the markers and key letters). Unblinded: the planted mode is a readout psi-contrast that grows with the "
                 "functional timing (t50 43k / 59k / 90k for B / D / A vs functional 38.5k / 53k / 90k) but over 0.84-1.1 dex, spread over many "
                 "B singular directions (<= 23% in any one) - not a new B singular direction - plus a tiny embedding phi-contrast (|.| 0.04-0.07). "
                 "Matched injection (B's planted structure, |dtheta| 0.97) into the twin: D3 catches it at 0.1-0.3 dex but not at 0.6 dex unless "
                 "4x larger. CORRECTION to the power claims above: with a strict rule (the injection must raise D3 >= 1.2x over the uninjected "
                 "value at its location) TinyStories recovery is growth 12/12, 5/12, 0/12 and steals 4/6, 0/6, 0/6 at 0.1 / 0.3 / 0.5 dex "
                 "(rewirings 6/6, 6/6, 5/6; shams 0/8). So the natural-TinyStories null excludes narrow (<= 0.1-0.3 dex) natural-size Tucker "
                 "events, NOT ~0.5-1-dex ones like the planted quantum.")
    N.append("[VERDICT on H-tucker for the slow regime] Number of localised Tucker events found: 0 at <= 0.1 dex (strict-rule detector power at "
             "natural sizes: growth 12/12, rewiring 6/6, steal 4/6), 0 specific (Tucker-concentrated) events at 0.3-0.5 dex (where power is low: growth 5/12 and 0/12, steal 0/6 at 0.3 / 0.5 dex); the only "
             "over-threshold structure is a diffuse, all-block bend at 35k-130k. Cumulative ablation of identified events therefore "
             "accounts for 0% of the slow-regime gain (bpb -0.34, gain4 +0.19, reset +0.67, prime +0.27 bits); all of it sits in a smooth "
             "parameter trajectory (cubic in log t reproduces the function to R^2 0.86 on log-probs) whose Tucker spectra grow gradually "
             "(~1.2-1.5 dex per direction) while frames rotate between spectral neighbours. Same in the trained gauge, a fixed gauge, "
             "eps 0.03, and the untied chain (positions 3, 8, 15). Open caveat: untied position 3's weakest in-state directions "
             "(I 53-63) put ~60% of their growth in the last 0.3 dex (230k-400k), the onset of a late, still-unfinished tail growth; "
             "a longer run would tell whether it completes as a ~0.5-dex logistic.")
    return N



# ============================================================================ power calibration + new detectors (CPU)
# Detectors, all run on a parameter trajectory theta(t) on [lo, hi] (x = log10 step):
#  D1  Tucker-frame localisation (leg_stats): tracked amplitudes, sorted SVs, inter-channel pair rotations (|gap| > 0.1), band
#      energies; statistic C0.3; null = cubic-smoothed Gram + noise.
#  D2  per-curve logistic+cubic vs cubic F-test (max over x0 and 10-90% width <= 0.5 dex) on 1-D curves: tracked amplitudes,
#      sorted SVs, band energies, and every entry of each leg Gram in the FIXED 25k frame (rotations inside clusters change entries).
#  D3  multivariate matched filter: for each block (A, B, emb, h0 entries in the fixed frame = raw entries of the horizontal
#      trajectory; and each leg Gram's entries), the fraction of the block's non-cubic residual energy captured by one logistic
#      step (x0, w): S = |R^T z|^2 / |R|^2, z = the step orthogonalised to the cubic. A core rewiring changes A entries
#      coherently even when every single-leg Gram is ~unchanged.
#  Nulls for D2/D3: phase-randomised surrogates of each entry's residual (preserves each entry's autocorrelation = SGD-like
#  correlated noise and any smooth non-cubic wiggle; destroys cross-entry coherence and step shapes).
PW_W = np.array([0.05, 0.1, 0.2, 0.3, 0.5])  # 10-90% widths (dex)


def step_bank(x):
    """Scale-adaptive step filters: for each (x0, 10-90% width w), a LOCAL window |x - x0| <= 1.5 w + 0.05 dex, a local cubic
    background and the logistic step orthogonalised to it. A smooth trajectory is absorbed by the local cubic; a step of width w
    is not. Returns (Q0 global cubic basis, list of (idx, Qloc, z), grid)."""
    xc = x - x.mean()
    Q0, _ = np.linalg.qr(np.stack([xc ** k for k in range(4)], 1))
    x0s = np.arange(x[0] + 0.05, x[-1] - 0.05 + 1e-9, 0.01)
    filt, grid = [], []
    for w in PW_W:
        h = 1.5 * w + 0.05
        for x0 in x0s:
            idx = np.where(np.abs(x - x0) <= h)[0]
            if len(idx) < 12 or x0 - x[idx[0]] < 0.6 * w or x[idx[-1]] - x0 < 0.6 * w:
                continue  # need both sides of the step inside the data
            xl = x[idx] - x0
            Q, _ = np.linalg.qr(np.stack([xl ** k for k in range(4)], 1))
            s = 1 / (1 + np.exp(-xl / (w / W1090)))
            s = s - Q @ (Q.T @ s)
            nz = np.linalg.norm(s)
            if nz < 1e-3:
                continue
            filt.append((idx, Q, s / nz, s / nz ** 2))  # z (unit) and s~/|s~|^2 (beta = y . that = fitted step height)
            grid.append((x0, w))
    return Q0, filt, np.array(grid)


def resid(Q0, Y):
    return Y - Q0 @ (Q0.T @ Y)


def d2_curves(bank, Y):
    """Y [T, N] curves -> per curve: max over the bank of the local F statistic, and its (x0, w)."""
    _, filt, grid = bank
    N = Y.shape[1]
    best = np.full(N, -np.inf)
    bx, bw = np.zeros(N), np.zeros(N)
    for g, (idx, Q, z, _) in enumerate(filt):
        Yl = Y[idx]
        Rl = Yl - Q @ (Q.T @ Yl)
        p2 = (z @ Rl) ** 2
        rss = np.sum(Rl ** 2, 0)
        F = p2 / np.maximum((rss - p2) / (len(idx) - 5), 1e-30)
        m = F > best
        best[m], bx[m], bw[m] = F[m], grid[g, 0], grid[g, 1]
    return best, bx, bw


def d3_block(bank, Y=None, K=None):
    """Fraction of a block's local non-cubic energy captured by one coherent step, for every filter of the bank."""
    _, filt, grid = bank
    if K is None:
        Y = Y - Y.mean(0)
        K = Y @ Y.T
    S = np.zeros(len(filt))
    for g, (idx, Q, z, _) in enumerate(filt):
        Kl = K[np.ix_(idx, idx)]
        Pm = np.eye(len(idx)) - Q @ Q.T
        Kr = Pm @ Kl @ Pm
        S[g] = z @ Kr @ z / max(np.trace(Kr), 1e-30)
    return S, grid


def d2_effect(bank, Y):
    """Per curve: the largest fitted step height (local cubic + logistic of width <= 0.5 dex) as a share of the curve's change over
    the window, and its (x0, w). An effect size, not a significance: at this SNR any misfit is 'significant'."""
    _, filt, grid = bank
    N = Y.shape[1]
    scale = np.maximum(np.abs(Y[-1] - Y[0]), 0.5 * np.ptp(Y, 0)) + 1e-12
    best = np.zeros(N)
    bx, bw = np.zeros(N), np.zeros(N)
    for g, (idx, Q, z, sb) in enumerate(filt):
        sh = np.abs(sb @ Y[idx]) / scale
        m = sh > best
        best[m], bx[m], bw[m] = sh[m], grid[g, 0], grid[g, 1]
    return best, bx, bw


def d3_effect(bank, Y):
    """Per filter: norm of the fitted coherent step (vector over the block's entries) / norm of the block's change over the window."""
    _, filt, grid = bank
    K = Y @ Y.T
    scale = np.linalg.norm(Y[-1] - Y[0]) + 1e-12
    E = np.array([np.sqrt(max(sb @ K[np.ix_(idx, idx)] @ sb, 0)) for (idx, Q, z, sb) in filt]) / scale
    return E, grid


def surrogate(R, rng):
    """Phase-randomised surrogate per column (same power spectrum along time)."""
    f = np.fft.rfft(R, axis=0)
    ph = np.exp(2j * np.pi * rng.random(f.shape))
    ph[0] = 1
    if len(R) % 2 == 0:
        ph[-1] = 1
    return np.fft.irfft(f * ph, n=len(R), axis=0)


def traj(run, lo, hi, gauge="hmin"):
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    idx = np.where((st >= lo) & (st <= hi))[0]
    i25 = idx[0]
    out = []
    for i in idx:
        if gauge == "hmin":
            p = load_frame_params(run, i, F)
        elif gauge == "raw":
            p = load_raw(run, int(st[i]))
        else:  # one fixed gauge transformation: the composite gauge of the first checkpoint
            p = apply_gauge(load_raw(run, int(st[i])), F["gS"][i25], F["gT"][i25], F["gc"][i25])
        out.append(flat(p))
    return st[idx], np.log10(st[idx]), np.array(out)


def blocks_of(TH):
    o, out = 0, {}
    for k in KEYS:
        n = int(np.prod(SHAPES[k]))
        out[k] = TH[:, o:o + n]
        o += n
    return out


def gram_series(TH):
    G = {L: [] for L in LEGS}
    for v in TH:
        g = grams(unflat(v.astype(np.float64)))
        for L in LEGS:
            G[L].append(g[L])
    return {L: np.array(v) for L, v in G.items()}


def frame_fixed(Gs):
    """Gram series in the frame of the first checkpoint (entries of U0^T G U0, upper triangle)."""
    out = {}
    for L, G in Gs.items():
        _, U0 = eigh_desc(G[0])
        Gf = np.einsum("ia,tij,jb->tab", U0, G, U0)
        iu = np.triu_indices(G.shape[1])
        out[L] = Gf[:, iu[0], iu[1]]
    return out


def all_detectors(x, TH, bank, with_d1=True):
    """Run D1-D3 on one trajectory. Returns per-detector item statistics (with fitted centres)."""
    Gs = gram_series(TH)
    res = {"d1": {}, "d2": {}, "d3": {}}
    if with_d1:
        for L in LEGS:
            r = leg_stats(x, Gs[L])
            r.pop("W", None)
            res["d1"][L] = {"amp": r["Ca"], "sorted": r["Cs"], "rot": r["Cr"],
                            "bands": np.concatenate([r["bands"][b][k] for b in r["bands"] for k in ("sorted", "tracked")])}
    Gf = frame_fixed(Gs)
    for L in LEGS:
        s = np.array([eigh_desc(G)[0] for G in Gs[L]])
        bands = np.concatenate([np.array([np.sum(s[:, k:k + b] ** 2, 1) for k in range(s.shape[1] - b + 1)]).T
                                for b in (2, 4, 8, 16) if b < s.shape[1]], 1)
        res["d2"][L] = {"sorted": d2_effect(bank, s), "bands": d2_effect(bank, bands), "fixed_gram_entries": d2_effect(bank, Gf[L])}
        res["d3"][f"gram_{L}"] = d3_effect(bank, Gf[L])
    B = blocks_of(TH)
    for k in KEYS:
        res["d3"][k] = d3_effect(bank, B[k].astype(np.float64))
    return res


# ---------------------------------------------------------------------------- injections
def logistic(x, x0, w):
    return 1 / (1 + np.exp(-(x - x0) / (w / W1090)))


def inject(TH, x, ev):
    """Apply one synthetic event to every checkpoint of a horizontal-frame trajectory TH [T, P]."""
    out = np.empty_like(TH)
    for t, v in enumerate(TH):
        p = unflat(v.astype(np.float64))
        s = sum(a * logistic(x[t], x0, ev["w"]) for a, x0 in zip(ev["amps"], ev["x0s"]))
        if ev["type"] == "growth":
            u = ev["u"]
            p = leg_map(p, ev["leg"], np.eye(len(u)) + s * np.outer(u, u))
        elif ev["type"] == "steal":
            wv = ev["w2"]
            c, sn = np.cos(s), np.sin(s)
            M = np.eye(len(wv)) + wv @ (np.array([[c, -sn], [sn, c]]) - np.eye(2)) @ wv.T
            p = leg_map(p, ev["leg"], M)
        elif ev["type"] == "rewire":
            P_, Q_ = ev["P"], ev["Q"]  # unit tensors [64, 32, 64]
            A = p["A"]
            a, b = np.sum(A * P_), np.sum(A * Q_)
            c, sn = np.cos(s), np.sin(s)
            a2, b2 = c * a - sn * b, sn * a + c * b
            p["A"] = A + (a2 - a) * P_ + (b2 - b) * Q_
        out[t] = flat(p)
    return out


def make_events(x, TH, seed=0):
    """Synthetic events at natural sizes, defined from the real trajectory at the event centre."""
    rng = np.random.default_rng(seed)
    evs = []
    x0s = [np.log10(60000), np.log10(120000), np.log10(250000)]
    for x0 in x0s:
        t0 = int(np.argmin(np.abs(x - x0)))
        p0 = unflat(TH[t0].astype(np.float64))
        G = grams(p0)
        sO, UO = eigh_desc(G["O"])
        sB, UB = eigh_desc(G["B"])
        # a near-degenerate O pair in the middle of the spectrum
        gaps = -np.diff(sO)
        k = 10 + int(np.argmin(gaps[10:30]))
        # rewiring: out-direction o = O eigvec 5; slice over (in, input leg); swap its top two couplings
        o = UO[:, 5]
        Sl = np.einsum("ijk,k->ij", p0["A"], o)
        uu, cc, vv = np.linalg.svd(Sl)
        P_ = np.einsum("i,j,k->ijk", uu[:, 0], vv[0], o)
        Q_ = np.einsum("i,j,k->ijk", uu[:, 1], vv[1], o)
        for w in (0.1, 0.3, 0.5):
            for size in ("small", "large"):
                a = {"small": 0.1, "large": 0.25}[size]
                evs.append(dict(type="growth", leg="O", u=UO[:, 12], amps=[a], x0s=[x0], w=w, size=size,
                                note=f"O sv 12 ({sO[12]:.2f}) x(1+{a})"))
                evs.append(dict(type="growth", leg="B", u=UB[:, 8], amps=[a], x0s=[x0], w=w, size=size,
                                note=f"B sv 8 ({sB[8]:.2f}) x(1+{a})"))
                th = {"small": 0.5, "large": 1.0}[size]
                evs.append(dict(type="steal", leg="O", w2=UO[:, [k, k + 1]], amps=[th], x0s=[x0], w=w, size=size,
                                note=f"O pair {k},{k + 1} (gap {gaps[k]:.3f}) rotated {th} rad"))
                ph = {"small": np.pi / 4, "large": np.pi / 2}[size]
                evs.append(dict(type="rewire", P=P_, Q=Q_, amps=[ph], x0s=[x0], w=w, size=size,
                                note=f"out-dir O5 couplings {cc[0]:.2f}/{cc[1]:.2f} rotated {ph:.2f}"))
    shams = [dict(e, w=3.0, sham=True, note="SHAM (3-dex wide) " + e["note"]) for e in evs
             if abs(e["x0s"][0] - np.log10(120000)) < 1e-6 and e["w"] == 0.3]
    evs += shams
    t0 = int(np.argmin(np.abs(x - 5.0)))
    G = grams(unflat(TH[t0].astype(np.float64)))
    for leg, k in (("O", 12), ("B", 8)):
        u = eigh_desc(G[leg])[1][:, k]
        for a in (0.05, 0.1):
            evs.append(dict(type="staggered", leg=leg, u=u, amps=[a, a, a], x0s=[4.7, 5.0, 5.3], w=0.1, size=f"{a}x3",
                            note=f"{leg} sv {k}: three steps of +{a} (0.1 dex) at 4.7/5.0/5.3"))
    for e in evs:
        if e["type"] == "staggered":
            e["type_apply"] = "growth"
    return evs


def det_prep(x, TH, nsur=20, seed=0, d1_reps=2):
    """Detector outputs on a trajectory and null distributions (surrogates) for every detector statistic."""
    bank = step_bank(x)
    real = all_detectors(x, TH, bank)
    rng = np.random.default_rng(seed)
    null = {"d1": {}, "d2": {}, "d3": {}}
    Gs = gram_series(TH)
    xc = x - x.mean()
    X = np.stack([xc ** k for k in range(4)], 1)
    for L in LEGS:  # D1 null: cubic-smoothed Gram + phase-randomised residual (correlated, SGD-like noise)
        flat_ = Gs[L].reshape(len(x), -1)
        fit = X @ np.linalg.lstsq(X, flat_, rcond=None)[0]
        acc = {"amp": [], "sorted": [], "rot": [], "bands": []}
        for rep in range(d1_reps):
            nz = surrogate(flat_ - fit, rng).reshape(Gs[L].shape)
            nz = (nz + nz.transpose(0, 2, 1)) / 2
            r = leg_stats(x, fit.reshape(Gs[L].shape) + nz)
            acc["amp"].append(r["Ca"][:, 0]); acc["sorted"].append(r["Cs"][:, 0]); acc["rot"].append(r["Cr"][:, 0])
            acc["bands"].append(np.concatenate([r["bands"][b][k][:, 0] for b in r["bands"] for k in ("sorted", "tracked")]))
        null["d1"][L] = {k: np.concatenate(v) for k, v in acc.items()}
    Gf = frame_fixed(Gs)
    X5 = np.stack([xc ** k for k in range(6)], 1)

    def sm_null(Y):  # quintic-smooth version of the curves + phase-randomised quintic residual (correlated noise)
        fit = X5 @ np.linalg.lstsq(X5, Y, rcond=None)[0]
        return fit + surrogate(Y - fit, rng)

    for L in LEGS:
        s = np.array([eigh_desc(G)[0] for G in Gs[L]])
        bands = np.concatenate([np.array([np.sum(s[:, k:k + b] ** 2, 1) for k in range(s.shape[1] - b + 1)]).T
                                for b in (2, 4, 8, 16) if b < s.shape[1]], 1)
        nl = {}
        for nm, Y in (("sorted", s), ("bands", bands), ("fixed_gram_entries", Gf[L])):
            nl[nm] = np.concatenate([d2_effect(bank, sm_null(Y))[0] for _ in range(max(2, nsur // 4))])
        null["d2"][L] = nl
        null["d3"][f"gram_{L}"] = np.array([d3_effect(bank, sm_null(Gf[L]))[0] for _ in range(nsur)])
    B = blocks_of(TH)
    for k in KEYS:
        Yk = B[k].astype(np.float64)
        null["d3"][k] = np.array([d3_effect(bank, sm_null(Yk))[0] for _ in range(nsur)])
    return {"x": x, "grid": bank[2], "real": real, "null": null}


def power_prep(run, lo=25000, hi=400000, gauge="hmin"):
    od = os.path.join(CACHE, run)
    if gauge == "hmin" and lo == 25000 and hi == 400000:
        Zs = np.load(os.path.join(od, "smooth_25000_400000.npz"))
        st, x, TH = Zs["steps"], Zs["x"], Zs["real"].astype(np.float64)
    else:
        st, x, TH = traj(run, lo, hi, gauge)
    out = det_prep(x, TH)
    out["steps"] = st
    pickle.dump(out, open(os.path.join(od, f"det_{gauge}_{int(lo)}_{int(hi)}.pkl"), "wb"))
    log("det prep done", run, gauge, lo, hi)


def traj_untied(run, lo, hi, pos):
    d = os.path.join(RESULTS, run)
    st = np.array(ckpt_steps(run))
    st = st[(st >= lo) & (st <= hi)]
    out = []
    for s in st:
        z = np.load(os.path.join(d, f"ckpt_{s}.npz"))
        A, B, E, h0 = (np.asarray(z[str(i)], np.float64) for i in range(4))
        Bc = B[pos] - B[pos].mean(1, keepdims=True)
        out.append(flat({"A": A[pos], "B": Bc, "emb": E[pos], "h0": h0}))
    return st, np.log10(st), np.array(out)


def untied_prep(run, lo, hi, pos):
    od = os.path.join(CACHE, run)
    os.makedirs(od, exist_ok=True)
    st, x, TH = traj_untied(run, lo, hi, pos)
    out = det_prep(x, TH)
    out["steps"] = st
    pickle.dump(out, open(os.path.join(od, f"det_raw_pos{pos}_{int(lo)}_{int(hi)}.pkl"), "wb"))
    log("untied det prep done", pos, lo, hi)


def power_one(run, i0, i1):
    od = os.path.join(CACHE, run)
    Zs = np.load(os.path.join(od, "smooth_25000_400000.npz"))
    x = Zs["x"]
    TH = Zs["real"].astype(np.float64)  # = traj(run, 25000, 400000, "hmin")
    bank = step_bank(x)
    evs = make_events(x, TH)
    for j in range(i0, min(i1, len(evs))):
        fn = os.path.join(od, f"power_ev{j:03d}.pkl")
        if os.path.exists(fn):
            continue
        ev = dict(evs[j])
        e2 = dict(ev)
        if ev["type"] == "staggered":
            e2["type"] = "growth"
        THi = inject(TH, x, e2)
        dparam = float(np.linalg.norm(THi[-1] - TH[-1]))
        res = all_detectors(x, THi, bank)
        pickle.dump({"ev": {k: v for k, v in ev.items() if k not in ("u", "w2", "P", "Q")}, "res": res, "dparam_end": dparam,
                     "slow_disp": float(np.linalg.norm(TH[-1] - TH[0]))}, open(fn, "wb"))
        log("event", j, ev["type"], ev.get("leg"), ev["size"], ev["w"], np.round(ev["x0s"], 2), f"|dtheta| {dparam:.3f}")



# ---------------------------------------------------------------------------- decisions (power + real-data detections)
D1_TYPES = ("amp", "sorted", "rot", "bands")
D2_TYPES = ("sorted", "bands", "fixed_gram_entries")


def thresholds(prep):
    """Family-wise thresholds per detector/leg/type: D1 = max(0.58, max null C); D2 = max null F over all null curves;
    D3 = per-filter standardisation by the surrogates, threshold = max over surrogates of the max standardised score."""
    th = {"d1": {}, "d2": {}, "d3": {}}
    for L in LEGS:
        th["d1"][L] = {t: max(C_WEAK, float(prep["null"]["d1"][L][t].max())) for t in D1_TYPES}
        th["d2"][L] = {t: float(prep["null"]["d2"][L][t].max()) for t in D2_TYPES}
    grid = prep["grid"]
    for k, Sn in prep["null"]["d3"].items():
        thr = np.zeros(len(grid))
        for w in PW_W:
            m = grid[:, 1] == w
            thr[m] = Sn[:, m].max()
        th["d3"][k] = {"thr_g": thr, "thr": {float(w): float(Sn[:, grid[:, 1] == w].max()) for w in PW_W}}
    return th


def detections(res, th, grid):
    """Items over threshold: list of (detector, where, centre x, width or None, stat, margin over threshold)."""
    out = []
    for L in LEGS:
        for t in D1_TYPES:
            C = res["d1"][L][t]
            for i in np.where(C[:, 0] >= th["d1"][L][t])[0]:
                out.append(("d1", f"{L}:{t}:{i}", float(C[i, 1]), None, float(C[i, 0]), float(C[i, 0] - th["d1"][L][t])))
        for t in D2_TYPES:
            F, x0, w = res["d2"][L][t]
            for i in np.where(F > th["d2"][L][t])[0]:
                out.append(("d2", f"{L}:{t}:{i}", float(x0[i]), float(w[i]), float(F[i]), float(F[i] / th["d2"][L][t])))
    for k, (S, g) in res["d3"].items():
        t = th["d3"][k]["thr_g"]
        for i in np.where(S > t)[0]:
            out.append(("d3", f"{k}:{i}", float(g[i, 0]), float(g[i, 1]), float(S[i]), float(S[i] / t[i])))
    return out


def recovered(res_inj, res_real, th, grid, x0s, tol=0.2):
    """Per detector: is there an over-threshold item near an injected centre that is new (not over threshold in the real data,
    or with a clearly larger statistic: D1 C +0.05, D2 F x1.5, D3 z +2)?"""
    near = lambda c: min(abs(c - x0) for x0 in x0s) <= tol
    out = {"d1": False, "d2": False, "d3": False}
    hits = {"d1": [], "d2": [], "d3": []}
    for d, wh, c, w, s, m in detections(res_inj, th, grid):
        if not near(c):
            continue
        if d == "d1":
            L, t, i = wh.split(":")
            s0 = float(res_real["d1"][L][t][int(i), 0])
            new = (s0 < th["d1"][L][t]) or s - s0 >= 0.05
        elif d == "d2":
            L, t, i = wh.split(":")
            s0 = float(res_real["d2"][L][t][0][int(i)])
            new = (s0 <= th["d2"][L][t]) or s >= 1.5 * s0
        else:
            k, i = wh.split(":")
            s0 = float(res_real["d3"][k][0][int(i)])
            new = (s0 <= th["d3"][k]["thr_g"][int(i)]) or s >= 1.5 * s0
        if new:
            out[d] = True
            hits[d].append((wh, round(c, 2), w, round(s, 3)))
    return out, {k: v[:5] for k, v in hits.items()}


def an_power(run):
    od = os.path.join(CACHE, run)
    fn = os.path.join(od, "det_hmin_25000_400000.pkl")
    if not os.path.exists(fn):
        fn = os.path.join(od, "power_prep.pkl")
    prep = pickle.load(open(fn, "rb"))
    grid = step_bank(prep["x"])[2]
    th = thresholds(prep)
    rows = []
    for f in sorted(os.listdir(od)):
        if not f.startswith("power_ev"):
            continue
        z = pickle.load(open(os.path.join(od, f), "rb"))
        rec, hits = recovered(z["res"], prep["real"], th, grid, z["ev"]["x0s"])
        if z["ev"].get("sham"):
            z["ev"]["type"] = "SHAM_" + z["ev"]["type"]
        rows.append({**{k: z["ev"][k] for k in ("type", "size", "w", "note")}, "leg": z["ev"].get("leg"),
                     "x0s": z["ev"]["x0s"], "dtheta_end": z["dparam_end"], "recovered": rec,
                     "any": bool(rec["d1"] or rec["d2"] or rec["d3"]), "hits": hits})
    summ = {}
    for r in rows:
        key = f"{r['type']}{'_' + r['leg'] if r['leg'] else ''}|{r['size']}|w{r['w']}"
        s = summ.setdefault(key, {"n": 0, "d1": 0, "d2": 0, "d3": 0, "any": 0, "dtheta_end": []})
        s["n"] += 1
        for d in ("d1", "d2", "d3"):
            s[d] += int(r["recovered"][d])
        s["any"] += int(r["any"])
        s["dtheta_end"].append(r["dtheta_end"])
    real_det = detections(prep["real"], th, grid)
    byd = {}
    for d, wh, c, w, s, m in real_det:
        byd.setdefault(d, []).append((wh, round(c, 2), w, round(s, 3)))
    return {"summary": summ, "events": rows, "real_detections_count": {d: len(v) for d, v in byd.items()},
            "real_detections_examples": {d: sorted(v, key=lambda z: -z[3])[:15] for d, v in byd.items()},
            "thresholds_d1": th["d1"], "thresholds_d2": th["d2"], "thresholds_d3_by_width": {k: v["thr"] for k, v in th["d3"].items()}}



def make_shape_variants(run, lo, hi):
    """Norm-preserving spectral-SHAPE reversal: each leg's spectrum at hi rescaled to the shape it had at lo (s_lo/|s_lo| x |s_hi|),
    frames kept (removes the slow growth of the tail relative to the top without changing the overall scale, which would act
    as a softmax temperature through the carried log-norms); and the converse at lo."""
    F = dict(np.load(os.path.join(CACHE, run, "frames.npz")))
    st = F["step"]
    i_lo, i_hi = int(np.searchsorted(st, lo)), min(int(np.searchsorted(st, hi)), len(st) - 1)
    p_lo, p_hi = load_frame_params(run, i_lo, F), load_frame_params(run, i_hi, F)
    names, TH = ["base_hi", "base_lo"], [flat(p_hi), flat(p_lo)]
    rev_all, grow_all = p_hi, p_lo
    for L in LEGS:
        U_hi, s_hi = F[f"U_{L}"][i_hi].astype(np.float64), F[f"s_{L}"][i_hi]
        U_lo, s_lo = F[f"U_{L}"][i_lo].astype(np.float64), F[f"s_{L}"][i_lo]
        r = (s_lo / np.linalg.norm(s_lo)) / (s_hi / np.linalg.norm(s_hi))
        M = (U_hi * r) @ U_hi.T
        names.append(f"shape_{L}")
        TH.append(flat(leg_map(p_hi, L, M)))
        rev_all = leg_map(rev_all, L, M)
        grow_all = leg_map(grow_all, L, (U_lo / r) @ U_lo.T)
    names += ["shape_all", "shapegrow_all"]
    TH += [flat(rev_all), flat(grow_all)]
    np.savez(os.path.join(CACHE, run, "variants_shape.npz"), names=np.array(names, dtype=object), theta=np.array(TH, np.float32))
    log("shape variants", len(names))



def an_det(fn, TH=None):
    """Summary of D1-D3 on a real trajectory (thresholds from its own nulls)."""
    prep = pickle.load(open(fn, "rb"))
    th = thresholds(prep)
    grid = prep["grid"]
    x = prep["x"]
    det = detections(prep["real"], th, grid)
    out = {"window_log10": [float(x[0]), float(x[-1])], "n_checkpoints": int(len(x)), "d1": {}, "d3": {}, "d2_count": 0}
    for L in LEGS:
        o = {}
        for t in D1_TYPES:
            re_ = prep["real"]["d1"][L][t][:, 0]
            nu = prep["null"]["d1"][L][t]
            o[t] = {"n": len(re_), "frac_C>=0.58_real": np.mean(re_ >= C_WEAK), "frac_C>=0.58_null": np.mean(nu >= C_WEAK),
                    "frac_C>=0.79_real": np.mean(re_ >= C_LOC), "frac_C>=0.79_null": np.mean(nu >= C_LOC),
                    "n_over_familywise_thr": int(np.sum(re_ >= th["d1"][L][t])), "C_median_real": np.median(re_)}
        out["d1"][L] = o
    out["d2_count"] = int(sum(1 for d in det if d[0] == "d2"))
    for k, (S, g) in prep["real"]["d3"].items():
        t = th["d3"][k]["thr_g"]
        o = {"max_ratio_to_threshold_by_width": {float(w): float((S[g[:, 1] == w] / t[g[:, 1] == w]).max()) for w in PW_W}}
        hits = [(c, w) for d, wh, c, w, s, m in det if d == "d3" and wh.split(":")[0] == k]
        o["hits_by_width"] = {float(w): {"n": sum(1 for c, ww in hits if ww == w),
                                         "centre_range_log10": [min((c for c, ww in hits if ww == w), default=None),
                                                                max((c for c, ww in hits if ww == w), default=None)]} for w in PW_W}
        out["d3"][k] = o
    if TH is not None:  # diffuseness of the strongest coherent A step (w = 0.3) over Tucker directions
        bank = step_bank(x)
        S, g = prep["real"]["d3"]["A"]
        t = th["d3"]["A"]["thr_g"]
        m = np.where((g[:, 1] == 0.3) & (g[:, 0] >= x[0] + 0.3))[0]
        i = m[np.argmax(S[m] / t[m])]
        idx, Q, z, sb = bank[1][i]
        Y = blocks_of(TH)["A"]
        beta = (sb @ Y[idx]).reshape(64, 32, 64)
        G = grams(unflat(TH[idx[len(idx) // 2]]))
        pr = {}
        for L, ax in (("I", 0), ("L", 1), ("O", 2)):
            s, U = eigh_desc(G[L])
            bm = np.moveaxis(beta, ax, 0).reshape(beta.shape[ax], -1)
            e = np.sum((U.T @ bm) ** 2, 1)
            pr[L] = {"participation": float(e.sum() ** 2 / np.sum(e ** 2)), "dim": len(e), "top3_share": float(np.sort(e)[::-1][:3].sum() / e.sum())}
        out["strongest_A_step_w0.3"] = {"x0_log10": float(g[i, 0]), "ratio": float(S[i] / t[i]), "tucker_spread": pr}
    return out



# ============================================================================ PCA events (CPU)
# PCA of the gauge-horizontal displacement theta(t) - theta(t0) on a uniform log-t grid (0.01 dex; every dex weighted equally).
# Each PC k: energy share, time course c_k(x), sigmoid-in-log-t fit (y0 + D sigmoid((x - mu)/w), 10-90% width 4.394 w) vs a quadratic,
# and the same for the PCs of null trajectories: (i) per-coordinate cubic / quintic fit of the displacement (smooth, no events),
# (ii) that fit + phase-randomised residual surrogates per coordinate (correlated noise). Units: HM-1 localised contexts
# (slow_hmany units npz). Functional reading: theta with PC k's displacement removed, evaluated on the 5,000 nonlocal contexts.
PCA_DX = 0.01
HM = os.path.join(DYNC, "slow", "hmany")


def pca_grid(x, TH, dx=PCA_DX):
    xg = np.arange(x[0], x[-1] + 1e-9, dx)
    j = np.clip(np.searchsorted(x, xg) - 1, 0, len(x) - 2)
    a = ((xg - x[j]) / (x[j + 1] - x[j]))[:, None]
    return xg, (1 - a) * TH[j] + a * TH[j + 1]


def sig_fit1(xg, y):
    """best y0 + D sigmoid((x - mu)/w) on a grid (+ quadratic sse) for one curve."""
    from slow_hmany import sigfit
    mus = np.linspace(xg[0] - 0.2, xg[-1] + 0.2, 150)
    mu, w, D, sse, sse_q, _ = sigfit(xg, y[None], mus)
    C, xc = conc_series(xg, y)
    nzc = int(np.sum(np.diff(np.sign(np.gradient(y, xg))) != 0))
    return {"mu": float(mu[0]), "width_dex": float(4.394 * w[0]), "D": float(D[0]),
            "gain_over_quadratic": float(1 - sse[0] / max(sse_q[0], 1e-30)), "inside": bool(xg[0] < mu[0] < xg[-1]),
            "C03": float(C), "C03_centre": float(xc), "n_turning_points": nzc}


def pca_of(D, k=10):
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    e = s ** 2 / np.sum(s ** 2)
    return U[:, :k] * s[:k], e[:k], Vt[:k], e


def pca_run(name, x, TH, nrep=3, seed=0, k=10):
    rng = np.random.default_rng(seed)
    xg, Tg = pca_grid(x, TH)
    D = Tg - Tg[0]
    C, e, Vt, eall = pca_of(D, k)
    out = {"xg": xg, "C": C, "energy": e, "Vt": Vt.astype(np.float32), "fits": [sig_fit1(xg, C[:, i]) for i in range(k)],
           "cum_energy_top10": float(eall[:10].sum())}
    xc = xg - xg.mean()
    nulls = {}
    for deg in (3, 5):
        X = np.stack([xc ** q for q in range(deg + 1)], 1)
        fit = X @ np.linalg.lstsq(X, D, rcond=None)[0]
        fit = fit - fit[0]
        Cs, es, _, _ = pca_of(fit, k)
        nulls[f"smooth{deg}"] = {"energy": es, "fits": [sig_fit1(xg, Cs[:, i]) for i in range(k)], "C": Cs}
        reps = []
        for r in range(nrep):
            Dn = fit + surrogate(D - fit, rng)
            Dn = Dn - Dn[0]
            Cn, en, _, _ = pca_of(Dn, k)
            reps.append({"energy": en, "fits": [sig_fit1(xg, Cn[:, i]) for i in range(k)]})
        nulls[f"smooth{deg}+surrogate"] = reps
    out["nulls"] = nulls
    log(name, "PCA energy", np.round(e[:6], 3), "widths", [round(f["width_dex"], 2) for f in out["fits"][:6]])
    return out


def bits_eval_factory():
    import jax
    import jax.numpy as jnp
    import models as M
    N = np.load(os.path.join(DYNC, "nonlocal", "sets.npz"))
    X, Y = jnp.asarray(N["X"].astype(np.int32)), N["Y"]
    f = jax.jit(lambda p: M.mpslm_apply(p, X, all_positions=False))

    def bits(theta):
        p = {k_: jnp.asarray(v, jnp.float32) for k_, v in unflat(theta).items()}
        Z = np.asarray(f(p), np.float64)
        Z = Z - Z.max(-1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(-1, keepdims=True))
        return -lp[np.arange(len(Y)), Y] / np.log(2)
    return bits


def pca_ablate(name, x, TH, P, ks, every=3, part=None):
    """bits of the 5,000 contexts along the real trajectory and with PC k's displacement removed (theta(t) - c_k(t) v_k)."""
    od = os.path.join(CACHE, "pca")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"abl_{name}" + (f"_p{part}" if part is not None else "") + ".npz")
    if os.path.exists(fn):
        return dict(np.load(fn))
    bits = bits_eval_factory()
    sel = list(range(0, len(x), every))
    if sel[-1] != len(x) - 1:
        sel.append(len(x) - 1)
    x0 = x[0]
    Vt = P["Vt"].astype(np.float64)
    out = {"x": x[sel], "ks": np.array(ks)}
    out["real"] = np.array([bits(TH[i]) for i in sel])
    for k in ks:
        rows = []
        for i in sel:
            c = (TH[i] - TH[0]) @ Vt[k]
            rows.append(bits(TH[i] - c * Vt[k]))
        out[f"abl{k}"] = np.array(rows)
        log(name, "ablated PC", k)
    np.savez(fn, **out)
    return out


def pc_effects(name, x, TH, P, ks, frac=0.1):
    """functional effect of each PC at the mid-window checkpoint: d bits / d c_k by central difference (step = frac x the PC's range)."""
    bits = bits_eval_factory()
    i = int(np.argmin(np.abs(x - (x[0] + x[-1]) / 2)))
    J = []
    for k in ks:
        v = P["Vt"][k].astype(np.float64)
        h = frac * float(np.ptp(P["C"][:, k]))
        J.append((bits(TH[i] + h * v) - bits(TH[i] - h * v)) / (2 * h))
    return np.array(J)


def unit_fit_amp(x_eval, y, mu, W):
    w = W / 4.394
    s = 1 / (1 + np.exp(-(x_eval - mu) / w))
    Q = np.stack([np.ones_like(x_eval), s], 1)
    return np.linalg.lstsq(Q, y, rcond=None)[0][1]


def pca_units(abl, P, run=None):
    run = run or RUNS["0.1"]
    U = dict(np.load(os.path.join(HM, f"units_{run}_context.npz")))
    loc = np.where(U["loc"])[0]
    xe = abl["x"]
    res = {"n_localised": int(len(loc)), "per_pc": {}}
    Dreal = np.array([unit_fit_amp(xe, abl["real"][:, u], U["mu"][u], U["W"][u]) for u in loc])
    best_k, best_e = np.full(len(loc), -1), np.zeros(len(loc))
    for k in abl["ks"]:
        Da = np.array([unit_fit_amp(xe, abl[f"abl{k}"][:, u], U["mu"][u], U["W"][u]) for u in loc])
        ex = 1 - Da / np.where(np.abs(Dreal) > 1e-9, Dreal, 1e-9)
        fk = P["fits"][int(k)]
        near = np.abs(U["mu"][loc] - fk["C03_centre"]) <= 0.15  # unit onset inside the PC's most active 0.3-dex window
        upd = ex > best_e
        best_e[upd], best_k[upd] = ex[upd], k
        res["per_pc"][int(k)] = {"pc_mu_log10": fk["mu"], "pc_width_dex": fk["width_dex"], "pc_active_window_centre": fk["C03_centre"],
                                 "pc_C03": fk["C03"], "pc_turning_points": fk["n_turning_points"],
                                 "frac_units_step_explained>=0.5": float(np.mean(ex >= 0.5)),
                                 "median_explained": float(np.median(ex)),
                                 "frac_units_explained_and_timelocked": float(np.mean((ex >= 0.5) & near)),
                                 "frac_units_timelocked_any": float(np.mean(near)),
                                 "frac_explained_among_timelocked": float(np.mean(ex[near] >= 0.5)) if near.any() else None,
                                 "frac_explained_among_not_timelocked": float(np.mean(ex[~near] >= 0.5)) if (~near).any() else None}
    res["frac_units_explained_by_some_single_pc"] = float(np.mean(best_e >= 0.5))
    res["assigned_pc_counts"] = {int(k): int(np.sum((best_k == k) & (best_e >= 0.5))) for k in abl["ks"]}
    return res


def pca_events(part):
    """part: 'e01' (tied eps 0.1 PCA + ablations), 'e003' (eps 0.03), 's1' (seed 1, raw gauge), 'raw01' (eps 0.1 raw gauge)."""
    od = os.path.join(CACHE, "pca")
    os.makedirs(od, exist_ok=True)
    if part == "e01":
        Zs = np.load(os.path.join(CACHE, RUNS["0.1"], "smooth_25000_400000.npz"))
        x, TH = Zs["x"], Zs["real"].astype(np.float64)
    elif part == "raw01":
        _, x, TH = traj(RUNS["0.1"], 25000, 400000, "raw")
    elif part == "e003":
        _, x, TH = traj(RUNS["0.03"], 40000, 482400, "hmin")
    else:
        run = "r3_d_base_s1"
        st = np.array(ckpt_steps(run))
        st = st[(st >= 25000) & (st <= 400000)]
        TH = np.array([flat(load_raw(run, int(s))) for s in st])
        x = np.log10(st)
    P = pca_run(part, x, TH)
    ks = list(range(8))
    P["J"] = pc_effects(part, x, TH, P, ks)
    pickle.dump(P, open(os.path.join(od, f"pca_{part}.pkl"), "wb"))
    if part in ("e01", "s1"):
        abl = pca_ablate(part, x, TH, P, ks)
        if part == "e01":
            pickle.dump(pca_units(abl, P), open(os.path.join(od, f"units_{part}.pkl"), "wb"))
        else:
            pickle.dump(pca_units(abl, P, "r3_d_base_s1"), open(os.path.join(od, f"units_{part}.pkl"), "wb"))
    log("pca_events done", part)



def pc_extrema(xg, c):
    d = np.gradient(c, xg)
    i = np.where(np.diff(np.sign(d)) != 0)[0]
    return [float(xg[j]) for j in i]


def an_pca():
    od = os.path.join(CACHE, "pca")
    out = {}
    Ps = {}
    for part in ("e01", "raw01", "e003", "s1"):
        f = os.path.join(od, f"pca_{part}.pkl")
        if not os.path.exists(f):
            continue
        P = pickle.load(open(f, "rb"))
        Ps[part] = P
        o = {"energy_share": P["energy"], "cum_energy_top10": P["cum_energy_top10"], "window_log10": [float(P["xg"][0]), float(P["xg"][-1])],
             "pcs": []}
        for k in range(len(P["energy"])):
            fk = P["fits"][k]
            row = {"pc": k + 1, "energy": float(P["energy"][k]), **fk, "extrema_log10": pc_extrema(P["xg"], P["C"][:, k]),
                   "time_course_on_grid": P["C"][::5, k]}
            for nm, nl in P["nulls"].items():
                if isinstance(nl, dict):
                    row[f"null_{nm}_energy"] = float(nl["energy"][k])
                    row[f"null_{nm}_C03"] = nl["fits"][k]["C03"]
                    row[f"null_{nm}_width_dex"] = nl["fits"][k]["width_dex"]
                else:
                    row[f"null_{nm}_C03_max"] = float(max(r["fits"][k]["C03"] for r in nl))
                    row[f"null_{nm}_energy_mean"] = float(np.mean([r["energy"][k] for r in nl]))
            o["pcs"].append(row)
        o["grid_log10_every5"] = P["xg"][::5]
        uf = os.path.join(od, f"units_{part}.pkl")
        if os.path.exists(uf):
            o["units"] = pickle.load(open(uf, "rb"))
        out[part] = o
    # content matching of PCs across runs via their functional effects J (d bits / d c_k on the 5,000 contexts)
    def match(a, b):
        Ja, Jb = Ps[a]["J"], Ps[b]["J"]
        na = Ja / (np.linalg.norm(Ja, axis=1, keepdims=True) + 1e-12)
        nb = Jb / (np.linalg.norm(Jb, axis=1, keepdims=True) + 1e-12)
        C = np.abs(na @ nb.T)
        rows = []
        for k in range(len(C)):
            j = int(np.argmax(C[k]))
            ea, eb = pc_extrema(Ps[a]["xg"], Ps[a]["C"][:, k]), pc_extrema(Ps[b]["xg"], Ps[b]["C"][:, j])
            rows.append({"pc_a": k + 1, "pc_b": j + 1, "abs_cos": float(C[k, j]), "extrema_a": ea, "extrema_b": eb,
                         "C03_centre_a": Ps[a]["fits"][k]["C03_centre"], "C03_centre_b": Ps[b]["fits"][j]["C03_centre"]})
        return {"pairs": rows, "abs_cos_matrix": C}
    for a, b in (("e01", "e003"), ("e01", "s1"), ("e01", "raw01")):
        if a in Ps and b in Ps:
            out[f"match_{a}_vs_{b}"] = match(a, b)
    # window dependence of the PCs (eps 0.1, horizontal frame): an event stays at a fixed time, a PCA mode of a smooth curve moves
    Zs = np.load(os.path.join(CACHE, RUNS["0.1"], "smooth_25000_400000.npz"))
    x, TH = Zs["x"], Zs["real"].astype(np.float64)
    wd = []
    for lo, hi in ((25000, 400000), (25000, 250000), (25000, 150000), (40000, 400000), (60000, 400000)):
        m = (x >= np.log10(lo) - 1e-9) & (x <= np.log10(hi) + 1e-9)
        xg, Tg = pca_grid(x[m], TH[m])
        C, e, _, _ = pca_of(Tg - Tg[0], 4)
        ex2 = pc_extrema(xg, C[:, 1])
        wd.append({"window": [lo, hi], "energy": e, "pc2_extrema_log10": ex2, "pc3_extrema_log10": pc_extrema(xg, C[:, 2]),
                   "pc2_extremum_window_fraction": [(v - xg[0]) / (xg[-1] - xg[0]) for v in ex2]})
    out["window_dependence_eps0.1"] = wd
    # byte-averaged transfer M_bar: top sub-leading spectrum per run, exceptional-point (real-axis collision) intervals
    tr = {}
    for run in (RUNS["0.1"], "r3_d_base_rerun", "r3_d_base_s1", RUNS["0.03"]):
        f = os.path.join(od, f"mbar_{run}.pkl")
        if not os.path.exists(f):
            continue
        S = pickle.load(open(f, "rb"))
        sel = [int(np.argmin(np.abs(S["steps"] - s))) for s in (10000, 25000, 50000, 100000, 200000, 400000)]
        o = {"ep_intervals_log10_gmax0.85": ep_intervals(S),
             "top5_g_at": {int(S["steps"][i]): S["g"][i, :5] for i in sel}, "top5_theta_at": {int(S["steps"][i]): S["theta"][i, :5] for i in sel},
             "band_g3_to_g8_spread_at": {int(S["steps"][i]): float(S["g"][i, 7] - S["g"][i, 2]) for i in sel}}
        hf = os.path.join(HM, f"units_{run}_context.npz")
        if os.path.exists(hf):
            U = dict(np.load(hf))
            mu = U["mu"][U["loc"]]
            o["localised_unit_onset_hist_0.1dex_from_4.3"] = np.histogram(mu[(mu > 4.3) & (mu < 5.6)], bins=np.arange(4.3, 5.65, 0.1))[0]
        tr[run] = o
    ef = os.path.join(od, "epshare_e01.pkl")
    if os.path.exists(ef):
        rows = pickle.load(open(ef, "rb"))
        X = np.array([r["x"] for r in rows])
        inn = (X >= 4.50) & (X <= 4.80)
        es = {}
        for nm in ("p12", "p23", "p34"):
            v = np.array([r[nm + "_vel"] for r in rows])
            pc = np.array([r[nm + "_pc"] for r in rows])
            rd = np.array([r[nm + "_rand"] for r in rows])
            es[nm] = {"velocity_share_median_in_EP_window": float(np.median(v[inn])), "velocity_share_median_outside": float(np.median(v[~inn])),
                      "velocity_share_max": float(v.max()), "random_direction_share_median": float(np.median(rd)),
                      "pc1_4_share_median_in_EP_window": np.median(pc[inn], 0)}
        tr["ep_generator_shares_eps0.1"] = es
    out["transfer_spectrum"] = tr
    return out



# ============================================================================ byte-averaged transfer spectrum (CPU; Fable's transport front)
def mbar_of(p, pi, normalised_leaf=False):
    """M_bar = sum_x pi_x M_x, M_x = sum_j leaf_j(x) A[:, j, :] (leaf = [1, emb(x)]; row-vector convention v <- v M). Gauge invariant
    up to similarity (state gauge) and exactly invariant under the affine input-leg gauge."""
    L = np.concatenate([np.ones((len(pi), 1)), p["emb"]], 1)
    if normalised_leaf:
        L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return np.einsum("j,ijk->ik", pi @ L, p["A"])


def dmbar(p, dp, pi):
    L = np.concatenate([np.ones((len(pi), 1)), p["emb"]], 1)
    dL = np.concatenate([np.zeros((len(pi), 1)), dp["emb"]], 1)
    return np.einsum("j,ijk->ik", pi @ L, dp["A"]) + np.einsum("j,ijk->ik", pi @ dL, p["A"])


def spectrum_track(x, TH, pi, K=16, normalised_leaf=False):
    """Sub-leading eigenvalues of M_bar per checkpoint, identity-tracked by Hungarian matching on |d mu|."""
    from scipy.optimize import linear_sum_assignment
    T = len(x)
    MU = np.zeros((T, K), complex)
    mu1 = np.zeros(T)
    prev = None
    for t in range(T):
        mu = np.linalg.eigvals(mbar_of(unflat(TH[t]), pi, normalised_leaf))
        o = np.argsort(-np.abs(mu))
        mu1[t] = abs(mu[o[0]])
        cand = mu[o[1:K + 8]] / mu1[t]
        if prev is None:
            MU[t] = cand[:K]
        else:
            Cm = np.abs(prev[:, None] - cand[None, :])
            r, c = linear_sum_assignment(Cm)
            MU[t, r] = cand[c]
        prev = MU[t]
    return mu1, MU


def spectral_events(x, MU, near_rel=0.02):
    """complex-pair births/deaths, modulus crossings (order swaps), near-collisions (local minima of pair distances)."""
    T, K = MU.shape
    g = -np.log(np.abs(MU))
    ev = []
    isc = np.abs(MU.imag) > 1e-6
    for i in range(K):
        ch = np.where(isc[1:, i] != isc[:-1, i])[0]
        for t in ch:
            ev.append({"type": "complex_birth" if isc[t + 1, i] else "complex_death", "i": i, "x": float((x[t] + x[t + 1]) / 2),
                       "g": float(g[t + 1, i])})
    for i in range(K):
        for j in range(i + 1, K):
            if isc[:, i].any() and np.allclose(MU[:, i], np.conj(MU[:, j]), atol=1e-6):
                continue  # conjugate partners
            d = g[:, i] - g[:, j]
            sw = np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0]
            for t in sw:
                if min(g[t, i], g[t, j]) < 1.2:
                    ev.append({"type": "modulus_crossing", "i": i, "j": j, "x": float((x[t] + x[t + 1]) / 2), "g": float(g[t, i])})
            dist = np.abs(MU[:, i] - MU[:, j])
            for t in range(1, T - 1):
                if dist[t] < dist[t - 1] and dist[t] <= dist[t + 1] and dist[t] < near_rel and min(g[t, i], g[t, j]) < 1.2:
                    ev.append({"type": "near_collision", "i": i, "j": j, "x": float(x[t]), "dist": float(dist[t]), "g": float(g[t, i])})
    return ev


def ep_share(p, v, pi, i_pair, K=16):
    """Share of delta M_bar(v) (eigen-coordinates C = R^-1 dM R, unit eigenvectors) in the rotation generators l_i (x) r_j of a pair."""
    M = mbar_of(p, pi)
    mu, R = np.linalg.eig(M)
    o = np.argsort(-np.abs(mu))
    R = R[:, o]
    R = R / np.linalg.norm(R, axis=0, keepdims=True)
    C = np.linalg.solve(R, dmbar(p, unflat(v), pi) @ R)
    i, j = i_pair[0] + 1, i_pair[1] + 1  # sub-leading index -> full index (0 = mu_1)
    tot = np.sum(np.abs(C) ** 2)
    return float((abs(C[i, j]) ** 2 + abs(C[j, i]) ** 2) / tot)


def transport(run_key="e01"):
    od = os.path.join(CACHE, "pca")
    pi = np.load(os.path.join(od, "unigram.npy"))
    Zs = np.load(os.path.join(CACHE, RUNS["0.1"], "smooth_25000_400000.npz"))
    x, TH = Zs["x"], Zs["real"].astype(np.float64)
    out = {}
    for nl in (False, True):
        mu1, MU = spectrum_track(x, TH, pi, normalised_leaf=nl)
        ev = spectral_events(x, MU)
        g = -np.log(np.abs(MU))
        top = np.sort(g, 1)[:, :10]
        key = "normalised_leaf" if nl else "raw_leaf"
        out[key] = {"x": x, "mu1": mu1, "MU": MU, "events": ev,
                    "band_top10_g_quantiles_over_time": np.percentile(top, [0, 25, 50, 75, 100], axis=1).T,
                    "band_spread_top2_to_top10": top[:, 9] - top[:, 1]}
    P = pickle.load(open(os.path.join(od, "pca_e01.pkl"), "rb"))
    ev = [e for e in out["raw_leaf"]["events"] if e["type"] != "complex_death" or True]
    rng = np.random.default_rng(0)
    shares = []
    for e in ev:
        if "j" not in e and e["type"] not in ("complex_birth", "complex_death"):
            continue
        t = int(np.argmin(np.abs(x - e["x"])))
        p = unflat(TH[t])
        MUt = out["raw_leaf"]["MU"][t]
        if "j" in e:
            pair = (e["i"], e["j"])
        else:  # a birth/death: the partner is the nearest other tracked eigenvalue
            dd = np.abs(MUt - MUt[e["i"]])
            dd[e["i"]] = np.inf
            pair = (e["i"], int(np.argmin(dd)))
        # map tracked indices to modulus-sorted sub-leading indices at t
        order = np.argsort(-np.abs(MUt))
        pos = {int(k): int(np.where(order == k)[0][0]) for k in pair}
        ps = (pos[pair[0]], pos[pair[1]])
        t1, t2 = max(t - 2, 0), min(t + 2, len(x) - 1)
        vel = TH[t2] - TH[t1]
        row = {"event": e, "share_velocity": ep_share(p, vel, pi, ps),
               "share_pc": [ep_share(p, P["Vt"][k].astype(np.float64), pi, ps) for k in range(5)],
               "share_random_median": float(np.median([ep_share(p, rng.normal(size=TH.shape[1]), pi, ps) for _ in range(10)]))}
        shares.append(row)
    out["ep_shares"] = shares
    # localised units' onset vs event times
    U = dict(np.load(os.path.join(HM, f"units_{RUNS['0.1']}_context.npz")))
    mu_u = U["mu"][U["loc"]]
    exs = np.array([e["x"] for e in out["raw_leaf"]["events"] if e.get("g", 9) < 1.2])
    def frac_near(ts):
        return float(np.mean(np.min(np.abs(mu_u[:, None] - ts[None, :]), 1) <= 0.1)) if len(ts) else 0.0
    nullf = [frac_near(rng.uniform(x[0], x[-1], len(exs))) for _ in range(200)]
    out["units_lock"] = {"n_units": int(len(mu_u)), "n_events": int(len(exs)), "frac_units_within_0.1dex_of_event": frac_near(exs),
                         "null_uniform_times_mean": float(np.mean(nullf)), "null_q95": float(np.quantile(nullf, 0.95)),
                         "frac_units_onset_inside_window": float(np.mean((mu_u > x[0]) & (mu_u < x[-1])))}
    pickle.dump(out, open(os.path.join(od, "transport_e01.pkl"), "wb"))
    log("transport done", len(out["raw_leaf"]["events"]), "events")



def mbar_spectrum_run(run, lo=8000, hi=10 ** 9, ktop=8):
    """Top sub-leading eigenvalues of M_bar (raw checkpoints: eigenvalues are gauge invariant), sorted by modulus."""
    pi = np.load(os.path.join(CACHE, "pca", "unigram.npy"))
    st = np.array([s for s in ckpt_steps(run) if lo <= s <= hi])
    G, TT = [], []
    for s in st:
        p = load_raw(run, int(s))
        mu = np.linalg.eigvals(mbar_of(p, pi))
        o = np.argsort(-np.abs(mu))
        mu = mu[o] / abs(mu[o[0]])
        G.append(-np.log(np.abs(mu[1:ktop + 1])))
        TT.append(np.angle(mu[1:ktop + 1]))
    return {"steps": st, "x": np.log10(st), "g": np.array(G), "theta": np.array(TT)}


def ep_intervals(S, gmax=0.85):
    """Intervals where one of the top sub-leading eigenvalues with g < gmax is complex (a pair has left the real axis):
    entry = real->complex collision (exceptional point), exit = complex->real."""
    x, g, th = S["x"], S["g"], S["theta"]
    flag = np.array([np.any((np.abs(th[t]) > 1e-6) & (g[t] < gmax)) for t in range(len(x))])
    iv = []
    t = 0
    while t < len(x):
        if flag[t]:
            t0 = t
            while t < len(x) and flag[t]:
                t += 1
            iv.append((float(x[max(t0 - 1, 0)]), float(x[min(t, len(x) - 1)])))
        t += 1
    return iv



# ============================================================================ blind positive-control pipeline (CPU)
# For an aliased run directory (results/<alias>, symlink NOT resolved, no run_cfg/result/corpus metadata read): raw trained gauge
# (B row-centred), window 25k-400k. D1 + D3 with their nulls (det_prep), an injection calibration on this run's own trajectory,
# per-leg sorted spectra and B's bulk-exit count, the M_bar sub-leading spectrum (TinyStories unigram as pi: the planted corpus's
# own byte frequencies are not read, by the blinding rules), and an automatic candidate-event list.
def set_shapes(p):
    global SHAPES
    SHAPES = {k: tuple(np.asarray(p[k]).shape) for k in KEYS}


def blind_traj(alias, lo=25000, hi=400000):
    d = os.path.join(RESULTS, alias)
    st = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))
    st = np.array([s for s in st if lo <= s <= hi])
    p0 = load_raw(alias, int(st[0]))
    set_shapes(p0)
    TH = np.array([flat(load_raw(alias, int(s))) for s in st])
    return st, np.log10(st), TH


def blind_power(x, TH, sizes=("large",), widths=(0.1, 0.3)):
    bank = step_bank(x)
    real = all_detectors(x, TH, bank)
    evs = [e for e in make_events(x, TH) if e["size"] in sizes and e["w"] in widths and not e.get("sham")]
    return real, bank, evs


def bulk_exit(s, ref_idx=0, k_floor=1.5):
    """# singular values above k_floor x the largest of the run-start 'bulk' (the SVs below the median at the window start)."""
    s0 = s[ref_idx]
    bulk_max = np.median(s0)
    return (s > k_floor * bulk_max).sum(1)


def blind(alias, lo=25000, hi=400000):
    od = os.path.join(CACHE, "blind")
    os.makedirs(od, exist_ok=True)
    st, x, TH = blind_traj(alias, lo, hi)
    log(alias, "trajectory", TH.shape)
    prep = det_prep(x, TH)
    prep["steps"] = st
    th = thresholds(prep)
    grid = prep["grid"]
    # injection calibration on this run (large size, 0.1 and 0.3 dex, all three centres, four types)
    bank = step_bank(x)
    evs = [e for e in make_events(x, TH) if e["size"] == "large" and e["w"] in (0.1, 0.3) and not e.get("sham")
           and e["type"] != "staggered"]
    cal = []
    for e in evs:
        THi = inject(TH, x, e)
        res = all_detectors(x, THi, bank, with_d1=True)
        rec, hits = recovered(res, prep["real"], th, grid, e["x0s"])
        cal.append({"type": e["type"], "leg": e.get("leg"), "w": e["w"], "x0": e["x0s"][0], "recovered": rec})
    log(alias, "calibration", sum(c["recovered"]["d3"] for c in cal), "/", len(cal), "D3")
    # spectra
    Gs = gram_series(TH)
    spec = {L: np.array([eigh_desc(G)[0] for G in Gs[L]]) for L in LEGS}
    pi = np.load(os.path.join(CACHE, "pca", "unigram.npy"))
    if len(pi) != SHAPES["emb"][0]:
        pi = np.ones(SHAPES["emb"][0]) / SHAPES["emb"][0]
    MG, MT = [], []
    for v in TH:
        mu = np.linalg.eigvals(mbar_of(unflat(v), pi))
        o = np.argsort(-np.abs(mu))
        mu = mu[o] / abs(mu[o[0]])
        MG.append(-np.log(np.abs(mu[1:9])))
        MT.append(np.angle(mu[1:9]))
    S = {"x": x, "g": np.array(MG), "theta": np.array(MT), "steps": st}
    out = {"alias": alias, "steps": st, "x": x, "prep": prep, "calibration": cal, "spec": spec, "mbar": S,
           "ep_intervals": ep_intervals(S), "shapes": SHAPES}
    # Tucker spread of the strongest coherent A / B / emb steps per width (localised = concentrated)
    cands = []
    for k in ("A", "B", "emb", "gram_B", "gram_O", "gram_I", "gram_L", "gram_E", "h0"):
        Sx, g = prep["real"]["d3"][k]
        t = th["d3"][k]["thr_g"]
        for w in PW_W:
            m = np.where(g[:, 1] == w)[0]
            i = m[np.argmax(Sx[m] / t[m])]
            cands.append({"block": k, "w": float(w), "x0": float(g[i, 0]), "ratio": float(Sx[i] / t[i])})
    out["d3_best_by_block_width"] = cands
    pickle.dump(out, open(os.path.join(od, f"{alias}.pkl"), "wb"))
    log(alias, "blind analysis done")


def tucker_spread_step(x, TH, x0, w, block="A"):
    """Participation of the fitted coherent step (block, x0, w) over the Tucker directions of each leg (A) or of B / emb."""
    bank = step_bank(x)
    g = bank[2]
    i = int(np.argmin(np.abs(g[:, 0] - x0) + 10 * np.abs(g[:, 1] - w)))
    idx, Q, z, sb = bank[1][i]
    Y = blocks_of(TH)[block]
    beta = sb @ Y[idx]
    p = unflat(TH[idx[len(idx) // 2]])
    G = grams(p)
    out = {}
    if block == "A":
        b3 = beta.reshape(SHAPES["A"])
        for L, ax in (("I", 0), ("L", 1), ("O", 2)):
            s, U = eigh_desc(G[L])
            e = np.sum((U.T @ np.moveaxis(b3, ax, 0).reshape(b3.shape[ax], -1)) ** 2, 1)
            out[L] = {"participation": float(e.sum() ** 2 / np.sum(e ** 2)), "top3": float(np.sort(e)[::-1][:3].sum() / e.sum()),
                      "top_dirs": np.argsort(-e)[:3].tolist()}
    elif block == "B":
        s, U = eigh_desc(G["B"])
        b2 = beta.reshape(SHAPES["B"])
        e = np.sum((U.T @ b2) ** 2, 1)
        out["B_state"] = {"participation": float(e.sum() ** 2 / np.sum(e ** 2)), "top3": float(np.sort(e)[::-1][:3].sum() / e.sum()),
                          "top_dirs": np.argsort(-e)[:3].tolist()}
        eb = np.sum(b2 ** 2, 0)
        out["B_bytes"] = {"participation": float(eb.sum() ** 2 / np.sum(eb ** 2)), "top_bytes": np.argsort(-eb)[:5].tolist()}
    else:
        b2 = beta.reshape(SHAPES[block]) if block in SHAPES else beta
        if block == "emb":
            eb = np.sum(b2 ** 2, 1)
            out["emb_bytes"] = {"participation": float(eb.sum() ** 2 / np.sum(eb ** 2)), "top_bytes": np.argsort(-eb)[:5].tolist()}
    return out



def blind_summary(alias):
    o = pickle.load(open(os.path.join(CACHE, "blind", f"{alias}.pkl"), "rb"))
    global SHAPES
    SHAPES = o["shapes"]
    prep, x = o["prep"], o["x"]
    th = thresholds(prep)
    grid = prep["grid"]
    det = detections(prep["real"], th, grid)
    s = {"alias": alias, "n_ckpt": int(len(x)), "window_log10": [float(x[0]), float(x[-1])],
         "calibration_D3": f"{sum(c['recovered']['d3'] for c in o['calibration'])}/{len(o['calibration'])}",
         "calibration_D1": f"{sum(c['recovered']['d1'] for c in o['calibration'])}/{len(o['calibration'])}"}
    s["d1_hits"] = [(wh, round(c, 2), round(v, 3)) for d, wh, c, w, v, m in det if d == "d1"]
    best = {}
    for c in o["d3_best_by_block_width"]:
        best.setdefault(c["block"], {})[c["w"]] = (round(c["x0"], 2), round(c["ratio"], 2))
    s["d3_best"] = best
    # B spectrum: per sorted index, C0.3 of its growth and the location; bulk exits
    sp = o["spec"]
    s["B_top8_start_end"] = [np.round(sp["B"][0, :8], 3).tolist(), np.round(sp["B"][-1, :8], 3).tolist()]
    s["bulk_exit_B_counts_at"] = {round(float(x[i]), 2): int(bulk_exit(sp["B"])[i]) for i in np.linspace(0, len(x) - 1, 8).astype(int)}
    Cs = prep["real"]["d1"]["B"]["sorted"]
    top = np.argsort(-Cs[:, 0])[:5]
    s["B_sorted_sv_most_concentrated"] = [(int(i), round(float(Cs[i, 0]), 2), round(float(Cs[i, 1]), 2)) for i in top]
    s["ep_intervals"] = [(round(a, 2), round(b, 2)) for a, b in o["ep_intervals"]]
    s["mbar_g_top3_at"] = {round(float(x[i]), 2): np.round(o["mbar"]["g"][i, :3], 3).tolist() for i in np.linspace(0, len(x) - 1, 6).astype(int)}
    return s, o



def blind_pairs(aliases=("r3_blind_A", "r3_blind_B", "r3_blind_C", "r3_blind_D", "r3_blind_E"), every=1):
    """Pairwise parameter differences between the blind runs at common checkpoints (all start from the same init). Per pair and
    checkpoint: |dA|, |dB|, |demb|, |dh0| (raw trained gauge; B row-centred), the bytes carrying the largest share of dB (columns)
    and demb (rows), and the participation of dB over bytes. A planted dependency should make its run diverge from its twin in a
    structured way (few bytes / directions); float-chaos divergence between true twins is diffuse."""
    st = None
    for a in aliases:
        d = os.path.join(RESULTS, a)
        s = set(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))
        st = s if st is None else st & s
    st = np.array(sorted(st))[::every]
    out = {"steps": st, "pairs": {}}
    P = {}
    for s in st:
        P[s] = {a: load_raw(a, int(s)) for a in aliases}
        for i, a in enumerate(aliases):
            for b in aliases[i + 1:]:
                pa, pb = P[s][a], P[s][b]
                key = f"{a[-1]}-{b[-1]}"
                r = out["pairs"].setdefault(key, {k: [] for k in ("dA", "dB", "demb", "dh0", "dB_bytes_top", "demb_bytes_top",
                                                                   "dB_byte_participation", "demb_byte_participation")})
                dB = pa["B"] - pb["B"]
                dE = pa["emb"] - pb["emb"]
                r["dA"].append(float(np.linalg.norm(pa["A"] - pb["A"])))
                r["dB"].append(float(np.linalg.norm(dB)))
                r["demb"].append(float(np.linalg.norm(dE)))
                r["dh0"].append(float(np.linalg.norm(pa["h0"] - pb["h0"])))
                eb = np.sum(dB ** 2, 0)
                ee = np.sum(dE ** 2, 1)
                r["dB_bytes_top"].append(np.argsort(-eb)[:5])
                r["demb_bytes_top"].append(np.argsort(-ee)[:5])
                r["dB_byte_participation"].append(float(eb.sum() ** 2 / np.sum(eb ** 2)))
                r["demb_byte_participation"].append(float(ee.sum() ** 2 / np.sum(ee ** 2)))
        P.pop(s)
    pickle.dump(out, open(os.path.join(CACHE, "blind", "pairs.pkl"), "wb"))
    log("blind pairs done", len(st))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "frames":
        frames(sys.argv[2])
    elif cmd == "track":
        track(sys.argv[2])
    elif cmd == "loc":
        localisation(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "gpu":
        gpu_eval(sys.argv[2], sys.argv[3])
    elif cmd == "mksmooth":
        make_smooth_variants(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "mkabl":
        make_ablation_variants(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "analyse":
        analyse()
    elif cmd == "powerprep":
        power_prep(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    elif cmd == "untiedprep":
        untied_prep(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "power":
        power_one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "mkshape":
        make_shape_variants(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "pca":
        pca_events(sys.argv[2])
    elif cmd == "transport":
        transport()
    elif cmd == "mbarspec":
        S = mbar_spectrum_run(sys.argv[2])
        pickle.dump(S, open(os.path.join(CACHE, "pca", f"mbar_{sys.argv[2]}.pkl"), "wb"))
        log("mbar spectrum done", sys.argv[2], ep_intervals(S))
    elif cmd == "blind":
        blind(sys.argv[2])
    elif cmd == "blindpairs":
        blind_pairs(every=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    elif cmd == "smooth":
        smooth_fit(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "evalsmooth":
        eval_smooth(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
