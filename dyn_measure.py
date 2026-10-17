"""Per-checkpoint measurement suite for training-dynamics runs (report 3). Cheap enough for ~200 checkpoints per run.

python dyn_measure.py <run> [--sections a,b,..] [--minnorm-every K] [--nwin N] [--probe-iters K] [--every K] [--force] [--final]
python dyn_measure.py --test            (tiny synthetic checks, no data needed beyond data/tinystories)
  -> report3/data/dyn/<run>.json ; per-checkpoint cache report3/data/_dyn/<run>/ckpt_<step>.pkl (resumable; a run that is still
     training can be measured repeatedly: only new checkpoints are added). Reads results/<run>/ckpt_*.npz and result.json
     (or run_cfg.json, written by train.py at the start of runs with ckpt_every).

PRIMARY (parameter space; the theory: fixed-Tucker-rank strata are invariant manifolds of gradient flow, escapes raise a core's
Tucker rank). From a balanced init with small charge drift the trained gauge stays balanced up to orthogonal rotations, which do
not change Tucker spectra, so the spectra of the parameters as trained are the primary object.
  tucker   : chain (uniform MPS LM, A[chi_in, d, chi_out], h <- h . sum_j leaf_j(x) A[:, j, :]): full mode-unfolding singular values
             of A on the in-state leg (mode 0), the input leg (mode 1) and the out-state leg (mode 2); singular values of the leaf
             matrix [1, emb] (V x d), of the readout B (row-centred over bytes for log-loss models: the softmax-invisible part is
             removed) and |h0|. Tree runs (model ttn): per core and per leg (left, right, out) + the leaf map.   [trained gauge]
  minnorm  : the same spectra at the min-norm (balanced) point of the gauge orbit (gauge.min_norm_chain, affine input leg,
             warm-started from the previous checkpoint's gauge), and the excess norm (|theta|^2 - |theta_min|^2)/|theta|^2: how far
             the run is from balance (spectra should coincide with 'tucker' when the charge drift is small).  [min-norm gauge]
  Ranks (in assemble()): per leg, rank_bulk = #(s > C_BULK * max s(step 0)) (singular values that have left the random-init
  bulk; the default staircase counter, because the report-2 "small balanced init" is only ~3-8x below the final spectra: at
  eps = 0.1 on A only, A's SVs are ~0.8 at step 0 vs 2.4-5.9 at the end), rank_floor = #(s > K_FLOOR * s_rms(step 0)) (for
  genuinely small inits), rank_rel = #(s > REL * s_max), and effective ranks (participation, entropy) of every spectrum.
  emb_c = SVs of the column-centred embedding (the leaf matrix's top SV is the fixed constant channel).
SECONDARY (gauge-free cross-checks):
  loss     : val bits/byte at positions 8..15 of fixed 16-byte val windows; per target byte (all bytes, n >= 20).
  output   : "output spectrum": singular values of the [prefix x next byte] matrix of centred log-probabilities from the start
             state over a FIXED set of frequent prefixes (lengths 1..6, structure_chain_behaviour.choose_prefixes), and the
             two-step version [prefix x (x, next byte)] for the top-12 bytes x. (A one-step slice through a softmax, not a Hankel
             matrix of a WFA; rank <= chi for the centred logits.)
  input    : input-bond logit map: rows = bytes x, columns = (context c, output byte v), entries = centred logits after c.x minus
             their mean over x; c = fixed val 8-byte contexts. SVs for the top-45 bytes (unweighted) and for all bytes weighted by
             sqrt(unigram). rank <= d - 1.
  charge   : conserved charges (state bond D_S, input leg D_T; train.chain_charges) -> relative drift
             ||D(t) - D(0)||_F / (||G_out(t)||_F + ||G_in(t)||_F) (assemble()), plus the affine translation charge |D_c(t) - D_c(0)|.
  lag      : linear softmax-probe information (bits) about x_{t-j}, j = 0..4, from the normalised state at t = 8..15
             (interp_emergence's definition; fit / eval split = val windows before / after the median position).
  reset    : per-step shrink factor of the centred-logit difference after a one-letter change, by class of the consumed byte
             (letter / space / newline / sentence / comma; structure_chain_behaviour.memory_analysis); reset_space = log(f_letter /
             f_space).
  quote    : balanced accuracy / info of a logistic probe for "inside quotation marks" from the state (interp_chain's in_quote
             definition, smaller fit / eval sets, one ridge value); the last-3-bytes one-hot control is computed once.
events(trace): Tucker-rank increments (which leg of which tensor) with coincident loss-rate peaks (peaks of -d bpb / d log t after
Gaussian smoothing in log t) and output-spectrum changes (log-midpoint crossings of each output singular value).
"""
import json
import os
import pickle
import sys
import time

import jax  # noqa: E402  (import jax before structure_chain_behaviour, whose JAX_PLATFORMS=cpu default would then pin the CPU)
import jax.numpy as jnp
import numpy as np

import structure_chain_behaviour as SB  # noqa: E402  (enables x64)
import structure_emergence as SE  # noqa: E402
import interp_emergence as IE  # noqa: E402
import interp_chain as IC  # noqa: E402
import data as D  # noqa: E402
import train as T  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "report3", "data", "dyn")
CACHE = os.path.join(HERE, "report3", "data", "_dyn")
LN2 = np.log(2.0)
T_MIN, LAGS = 8, list(range(5))
K_FLOOR, REL, C_BULK = 10.0, 0.05, 1.5
EVENT_SKIP = ("h0", "leaf")  # |h0| is a norm, not a spectrum; the leaf's top SV is the fixed constant channel (use emb_c)
SECTIONS = ("tucker", "minnorm", "loss", "output", "input", "charge", "lag", "reset", "quote")
OPT = dict(nwin=8000, npairs=2000, n_per=150, k2=12, nctx=128, n_input_bytes=45, n_qwin=6000, n_qfit=6000, n_qev=3000,
           probe_iters=300, minnorm_every=1, ngram_bytes=20_000_000)


def r4(x):
    return SB.sig4(x)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ runs / checkpoints
def run_cfg(name):
    d = os.path.join(T.RESULTS, name)
    for fn in ("result.json", "run_cfg.json"):
        if os.path.exists(os.path.join(d, fn)):
            c = json.load(open(os.path.join(d, fn)))
            return {**T.DEFAULTS, **(c["cfg"] if fn == "result.json" else c)}
    raise FileNotFoundError(f"no result.json / run_cfg.json in {d}")


def ckpt_list(name):
    d = os.path.join(T.RESULTS, name)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_params(name, step, cfg):
    """Checkpoint leaves are saved in jax.tree_util order: chain {A, B, emb, h0} (sorted keys); tree [cores..., emb].
    step = "final" reads params.npz."""
    fn = "params.npz" if step == "final" else f"ckpt_{step}.npz"
    z = np.load(os.path.join(T.RESULTS, name, fn))
    L = [np.asarray(z[str(i)], np.float64) for i in range(len(z.files))]
    if cfg["model"] == "mpslm":
        return dict(zip(("A", "B", "emb", "h0"), L))
    return {"cores": L[:-1], "emb": L[-1]}


def is_ce(cfg):
    return T.out_kind(cfg) == "ce"


# ============================================================================================ fixed data
class Fixed:
    """Everything that must be identical across checkpoints (and across runs on the same corpus)."""

    def __init__(self, corpus=None, opt=OPT):
        self.T = Tx = SB.Text()
        if corpus:
            arrs, meta = T.load_corpus(corpus)
            Tx.arrs = arrs
            Tx.unigram = np.bincount(arrs["train"], minlength=Tx.V) / len(arrs["train"])
            order = np.argsort(-Tx.unigram)
            Tx.freq_order = [int(i) for i in order if Tx.vocab[i] != "<unk>" and Tx.unigram[i] > 0]
        val = Tx.arrs["val"]
        pos = D.text_eval_positions(val, 16, min(opt["nwin"], len(val) - 16), seed=1)
        X, Y = D.text_windows(val, pos, 16)
        self.X, self.Y = X.astype(np.int32), Y.astype(np.int32)
        self.fit = pos < np.median(pos)
        self.nxt = np.concatenate([X[:, 1:], Y[:, None]], 1)[:, T_MIN:].astype(np.int32)
        self.lag_y = np.stack([X[:, T_MIN - j:16 - j] for j in LAGS], 0)
        Xo, Xm, J, _ = SB.memory_pairs(Tx, n_win=opt["npairs"])
        self.pairs = (Xo, Xm, J)
        ng = SB.NGram(Tx.arrs["train"][:opt["ngram_bytes"]], Tx.V, 6)
        self.prefs = SB.choose_prefixes(Tx, ng, n_per=opt["n_per"], maxlen=6)
        del ng
        self.top2 = np.array(Tx.top(opt["k2"]), np.int32)
        rng = np.random.default_rng(21)
        cp = np.sort(rng.choice(np.arange(8, len(val)), opt["nctx"], replace=False))
        self.Xctx = D.text_windows(val, cp, 8)[0].astype(np.int32)
        self.in_bytes = np.array(Tx.top(opt["n_input_bytes"]), np.int32)
        # quote probe (interp_chain.prep / run_job definitions, smaller sets)
        G = IC.global_features(Tx, val)
        qp = D.text_eval_positions(val, IC.NCTX, min(opt["n_qwin"], len(val) - IC.NCTX - 1), seed=7)
        qp = qp[(qp < len(val) - 1) & (qp >= IC.NCTX + IC.NLAG)]
        QX, _ = D.text_windows(val, qp, IC.NCTX)
        fit_win = np.zeros(len(qp), bool)
        fit_win[np.random.default_rng(8).permutation(len(qp))[: int(round(len(qp) * 2 / 3))]] = True
        F = IC.window_features(G, val, qp, QX)
        fitw = np.broadcast_to(fit_win[:, None], F["t"].shape)
        elig = np.ones(F["t"].shape, bool)
        seed = 5000 + sorted(IC.FEATURES).index("in_quote")
        self.QX = QX.astype(np.int32)
        self.q_if, self.q_ie = IC.sample(elig & fitw, opt["n_qfit"], seed), IC.sample(elig & ~fitw, opt["n_qev"], seed + 1)
        yq = F["in_quote"].reshape(-1).astype(np.int64)
        self.q_yf, self.q_ye = yq[self.q_if], yq[self.q_ie]
        self.q_ok = len(np.unique(self.q_yf)) == 2 and len(np.unique(self.q_ye)) == 2
        self.q_frac = float(yq.mean())
        self.q_ctrl = None
        if self.q_ok:
            XL = F["xlag"].reshape(-1, IC.NLAG)
            self.q_ctrl = IC.fit_softmax(IC.one_hot_last3(XL[self.q_if]), self.q_yf, IC.one_hot_last3(XL[self.q_ie]), self.q_ye, 2,
                                         lams=(1e-4,), maxit=opt["probe_iters"])
        Tx.arrs = {}  # the per-checkpoint code only needs vocab / classes / unigram; keeps the cached pickle small

    @staticmethod
    def get(corpus=None, opt=OPT):
        os.makedirs(CACHE, exist_ok=True)
        tag = "_".join(f"{k}{opt[k]}" for k in ("nwin", "npairs", "n_per", "k2", "nctx", "n_qwin", "n_qfit", "n_qev"))
        fn = os.path.join(CACHE, f"fixed_{corpus or 'tinystories'}_{tag}.pkl")
        if os.path.exists(fn):
            fx = pickle.load(open(fn, "rb"))
            return fx
        fx = Fixed(corpus, opt)
        tmp = fn + f".tmp{os.getpid()}"
        pickle.dump(fx, open(tmp, "wb"))
        os.replace(tmp, fn)
        return fx


# ============================================================================================ primary: parameter spectra
def tucker_sv(W):
    W = np.asarray(W, np.float64)
    return [np.linalg.svd(np.moveaxis(W, m, 0).reshape(W.shape[m], -1), compute_uv=False) for m in range(W.ndim)]


def sv(Mx):
    return np.linalg.svd(np.asarray(Mx, np.float64), compute_uv=False)


def chain_spectra(p, ce):
    s_in, s_leg, s_out = tucker_sv(p["A"])
    B = np.asarray(p["B"], np.float64)
    Bc = B - B.mean(1, keepdims=True) if ce else B
    L = np.concatenate([np.ones((p["emb"].shape[0], 1)), np.asarray(p["emb"], np.float64)], 1)
    E = np.asarray(p["emb"], np.float64)
    return {"A_in": s_in, "A_leg": s_leg, "A_out": s_out, "leaf": sv(L), "emb_c": sv(E - E.mean(0)), "B": sv(Bc),
            "h0": np.array([np.linalg.norm(p["h0"])])}


def tree_spectra(p):
    out = {"leaf": sv(p["emb"])}
    for s, W in enumerate(p["cores"]):
        W = np.asarray(W)
        if W.ndim == 3:
            W = W[None]
        for t in range(W.shape[0]):
            sl, sr, so = tucker_sv(W[t])
            out[f"s{s}n{t}_left"], out[f"s{s}n{t}_right"], out[f"s{s}n{t}_out"] = sl, sr, so
    return out


def chain_norm(p, ce):
    B = p["B"] - p["B"].mean(1, keepdims=True) if ce else p["B"]
    return float(sum(np.sum(np.asarray(a, np.float64) ** 2) for a in (p["A"], B, p["emb"], p["h0"])))


class Balancer:
    """Warm-started min-norm gauge for a sequence of chain checkpoints (structure_emergence.MinNorm, affine input leg)."""

    def __init__(self):
        self.solver, self.prev = None, None

    def __call__(self, p, ce):
        pj = {k: jnp.asarray(np.asarray(p[k], np.float64)) for k in ("emb", "A", "h0", "B")}
        if ce:
            pj = SE.centre_B(pj)
        if self.solver is None:
            self.solver = SE.MinNorm("chain", pj, affine=True, iters=2000)
        pm, nmin, g = SE.min_norm_warm(pj, self.prev, self.solver)
        self.prev = g
        pm = {k: np.asarray(v) for k, v in pm.items()}
        return pm, nmin, g


# ============================================================================================ secondary: gauge-free
def output_spectra(ch, fx):
    W = len(fx.prefs)
    Hs, Ss, Zs = np.zeros((W, ch.chi)), np.zeros(W), np.zeros((W, ch.V))
    for L in sorted(set(map(len, fx.prefs))):
        idx = [i for i, w in enumerate(fx.prefs) if len(w) == L]
        H, S, Z = ch.run(np.array([fx.prefs[i] for i in idx], np.int32), last_only=True)
        Hs[idx], Ss[idx], Zs[idx] = H, S, Z
    k2 = len(fx.top2)
    _, _, Z2 = ch.run(np.tile(fx.top2, W)[:, None], np.repeat(Hs, k2, 0), np.repeat(Ss, k2, 0), last_only=True)
    return {"out1": sv(SB.centred(Zs)), "out2": sv(SB.centred(Z2).reshape(W, -1))}


def input_spectra(ch, fx, unigram):
    H, S, _ = ch.run(fx.Xctx, last_only=True)
    N = len(fx.Xctx)

    def F(bytes_):
        K = len(bytes_)
        _, _, Z = ch.run(np.tile(bytes_, N)[:, None], np.repeat(H, K, 0), np.repeat(S, K, 0), last_only=True)
        return SB.centred(Z).reshape(N, K, -1).transpose(1, 0, 2)  # [K, N, V]

    Ft = F(fx.in_bytes)
    Ft = (Ft - Ft.mean(0, keepdims=True)).reshape(len(fx.in_bytes), -1)
    allb = np.arange(ch.V, dtype=np.int32)
    w = unigram / unigram.sum()
    Fa = F(allb)
    Fa = (np.sqrt(w)[:, None, None] * (Fa - np.einsum("x,xnv->nv", w, Fa)[None])).reshape(ch.V, -1)
    return {"in_top": sv(Ft), "in_w": sv(Fa)}


def lag_probe(H, fx):
    """interp_emergence.probe with float32 features (32x cheaper on the GPU than float64)."""
    chi = H.shape[-1]
    Ht = H[:, T_MIN:]
    f, e = fx.fit, ~fx.fit
    Hf, He = Ht[f].reshape(-1, chi), Ht[e].reshape(-1, chi)
    mu, sd = Hf.mean(0), Hf.std(0) + 1e-8
    aug = lambda Hx: jnp.asarray(np.concatenate([(Hx - mu) / sd, np.ones((len(Hx), 1))], 1).astype(np.float32))
    Yf = fx.lag_y[:, f].reshape(len(LAGS), -1)
    Ye = fx.lag_y[:, e].reshape(len(LAGS), -1)
    from jax.experimental import disable_x64
    with disable_x64():  # optax L-BFGS mixes dtypes if x64 is on and the parameters are float32
        Ff, Fe = aug(Hf), aug(He)
        W, vals = IE._fit(jnp.zeros((len(LAGS), Ff.shape[1], ch_V(fx)), jnp.float32), Ff, jnp.asarray(Yf, jnp.int32))
        ce, acc = IE._eval(W, Fe, jnp.asarray(Ye, jnp.int32))
    base = []
    for k in range(len(LAGS)):
        cnt = np.bincount(Yf[k], minlength=ch_V(fx)) + 0.5
        base.append(float(-np.mean(np.log2((cnt / cnt.sum())[Ye[k]]))))
    vals = np.asarray(vals)
    return dict(lag_info=np.array(base) - np.asarray(ce), lag_acc=np.asarray(acc),
                probe_rel_change_last50=float(abs(vals[-50] - vals[-1]) / abs(vals[-1])) if len(vals) > 50 else None)


def ch_V(fx):
    return fx.T.V


def measure(p, fx, cfg, sections, balancer=None, do_minnorm=True):
    ce = is_ce(cfg)
    out = {}
    if cfg["model"] != "mpslm":
        out["spec"] = tree_spectra(p)
        return out
    if "tucker" in sections:
        out["spec"] = chain_spectra(p, ce)
        out["norm"] = chain_norm(p, ce)
    if "minnorm" in sections and do_minnorm and balancer is not None:
        pm, nmin, g = balancer(p, ce)
        out["spec_min"] = chain_spectra(pm, False)
        out["norm_min"] = nmin
        out["gauge"] = g
    if "charge" in sections:
        pc = {**p, "B": p["B"] - p["B"].mean(1, keepdims=True)} if ce else p
        Q = T.chain_charges(pc, False)
        out["D"] = [q[0] for q in Q]
        out["G_fro"] = [[float(np.linalg.norm(q[1])), float(np.linalg.norm(q[2]))] for q in Q]
        out["Dc"] = SE.chain_Dc(pc)
    need_chain = any(s in sections for s in ("loss", "output", "input", "lag", "reset", "quote"))
    if not need_chain:
        return out
    ch = SB.Chain(p)
    if "loss" in sections or "lag" in sections:
        H, _, Z = ch.run(fx.X)
        if "loss" in sections:
            lp = SB.log_softmax(Z[:, T_MIN:])
            bits = -np.take_along_axis(lp, fx.nxt[..., None], -1)[..., 0] / LN2
            out["bpb_t8"], out["bpb_last"] = float(bits.mean()), float(bits[:, -1].mean())
            y = fx.nxt.reshape(-1)
            b = bits.reshape(-1)
            cnt = np.bincount(y, minlength=ch.V)
            out["byte_bits"] = np.where(cnt >= 20, np.bincount(y, weights=b, minlength=ch.V) / np.maximum(cnt, 1), np.nan)
            out["byte_n"] = cnt
        if "lag" in sections:
            out.update(lag_probe(H, fx))
    if "output" in sections:
        out.update(output_spectra(ch, fx))
    if "input" in sections:
        out.update(input_spectra(ch, fx, fx.T.unigram + 1e-12))
    if "reset" in sections:
        res, _ = SB.memory_analysis(fx.T, ch, *fx.pairs)
        sf = res["step_factor_by_class"]
        out["step_factor"] = {c: (sf[c]["factor_l2"] if c in sf else None) for c in ("letter", "space", "newline", "sentence", "comma")}
        fl, fs = out["step_factor"]["letter"], out["step_factor"]["space"]
        out["reset_space"] = float(np.log(fl / fs)) if fl and fs else None
        fn_ = out["step_factor"]["newline"]
        out["reset_newline"] = float(np.log(fl / fn_)) if fl and fn_ else None
    if "quote" in sections and fx.q_ok:
        Hq, _, _ = ch.run(fx.QX)
        Hq = Hq[:, IC.T_MIN:].reshape(-1, ch.chi)
        Hq = Hq - Hq.mean(0)
        r = IC.fit_softmax(Hq[fx.q_if], fx.q_yf, Hq[fx.q_ie], fx.q_ye, 2, lams=(1e-4,), maxit=OPT["probe_iters"])
        out["quote_bacc"], out["quote_info"] = r["bacc"], r["info_bits"]
    return out


# ============================================================================================ driver
def measure_run(name, sections=SECTIONS, every=1, force=False, opt=OPT, final=False):
    """final=True: measure only the final parameters (params.npz, recorded as step = cfg steps), e.g. for the chi-ladder."""
    cfg = run_cfg(name)
    steps = ["final"] if final else ckpt_list(name)[::every]
    if not steps:
        raise SystemExit(f"{name}: no checkpoints")
    cdir = os.path.join(CACHE, name)
    os.makedirs(cdir, exist_ok=True)
    chain = cfg["model"] == "mpslm"
    fx = Fixed.get(cfg.get("corpus"), opt) if chain and any(
        s in sections for s in ("loss", "output", "input", "lag", "reset", "quote")) else None
    IE.ITERS = opt["probe_iters"]
    balancer = Balancer() if chain and "minnorm" in sections else None
    for i, st in enumerate(steps):
        fn = os.path.join(cdir, f"ckpt_{st}.pkl")
        if os.path.exists(fn) and not force:
            if balancer is not None:
                o = pickle.load(open(fn, "rb"))
                balancer.prev = o.get("gauge", balancer.prev)
            continue
        t0 = time.time()
        p = load_params(name, st, cfg)
        do_min = (i % opt["minnorm_every"] == 0) or i == len(steps) - 1
        o = measure(p, fx, cfg, sections, balancer, do_min)
        o["step"], o["secs"] = (cfg["steps"] if st == "final" else st), time.time() - t0
        pickle.dump(o, open(fn + ".tmp", "wb"))
        os.replace(fn + ".tmp", fn)
        msg = f"{name} step {st}: " + (f"bpb_t8 {o['bpb_t8']:.3f} " if "bpb_t8" in o else "")
        if "spec" in o and chain:
            msg += f"A_in top {np.round(o['spec']['A_in'][:4], 4)} "
        log(msg + f"({o['secs']:.1f}s)")
    return assemble(name, cfg, steps)


def eff(s):
    s = np.asarray(s, np.float64)
    if s.size == 0 or s.max() <= 0:
        return 0.0, 0.0
    e = s ** 2 / np.sum(s ** 2)
    return float(np.sum(s ** 2) ** 2 / np.sum(s ** 4)), float(np.exp(-np.sum(e[e > 0] * np.log(e[e > 0]))))


def thresholds(S0, rule, k_floor=K_FLOOR, c_bulk=C_BULK):
    """Rank-counting threshold from the first checkpoint's spectrum S0: 'bulk' = c_bulk * max(S0), 'floor' = k_floor * rms(S0)."""
    S0 = np.asarray(S0, np.float64)
    return float(c_bulk * S0.max()) if rule == "bulk" else float(k_floor * np.sqrt(np.mean(S0 ** 2)))


def rank_counts(spec_series, k_floor=K_FLOOR, rel=REL, c_bulk=C_BULK):
    """spec_series: list over checkpoints of 1-d spectra; thresholds from the first checkpoint."""
    S = np.array([np.asarray(s, np.float64) for s in spec_series])
    tb, tf = thresholds(S[0], "bulk", c_bulk=c_bulk), thresholds(S[0], "floor", k_floor=k_floor)
    rb = (S > tb).sum(1) if tb > 0 else np.zeros(len(S), int)
    rf = (S > tf).sum(1) if tf > 0 else np.zeros(len(S), int)
    rr = (S > rel * S.max(1, keepdims=True)).sum(1)
    pe = np.array([eff(s) for s in S])
    return dict(thr_bulk=tb, thr_floor=tf, rank_bulk=rb, rank_floor=rf, rank_rel=rr, participation=pe[:, 0], entropy=pe[:, 1])


def assemble(name, cfg, steps):
    cdir = os.path.join(CACHE, name)
    per = [pickle.load(open(os.path.join(cdir, f"ckpt_{s}.pkl"), "rb")) for s in steps
           if os.path.exists(os.path.join(cdir, f"ckpt_{s}.pkl"))]
    steps = [o["step"] for o in per]
    out = {"run": name, "cfg": cfg, "steps": steps, "k_floor": K_FLOOR, "rel": REL, "c_bulk": C_BULK, "opt": OPT}
    # spectra (+ ranks)
    for key in ("spec", "spec_min"):
        have = [i for i, o in enumerate(per) if key in o]
        if not have:
            continue
        legs = list(per[have[0]][key])
        out[key] = {"idx": have, "sv": {l: [per[i][key][l] for i in have] for l in legs}}
        out[key]["ranks"] = {l: rank_counts(out[key]["sv"][l]) for l in legs}
    if "norm" in per[0]:
        out["norm"] = [o["norm"] for o in per]
        if "spec_min" in out:
            out["excess_norm"] = [(per[i]["norm"] - per[i]["norm_min"]) / per[i]["norm"] for i in out["spec_min"]["idx"]]
    if "D" in per[0] and len(per) > 1:
        D0, c0 = per[0]["D"], per[0]["Dc"]
        out["charge_rel"] = [[float(np.linalg.norm(d - d0) / sum(g)) for d, d0, g in zip(o["D"], D0, o["G_fro"])] for o in per]
        out["charge_D_fro"] = [[float(np.linalg.norm(d)) for d in o["D"]] for o in per]
        out["G_fro"] = [o["G_fro"] for o in per]
        out["Dc_drift"] = [float(np.linalg.norm(o["Dc"] - c0)) for o in per]
    for k in ("bpb_t8", "bpb_last", "reset_space", "reset_newline", "quote_bacc", "quote_info", "probe_rel_change_last50"):
        if any(k in o for o in per):
            out[k] = [o.get(k) for o in per]
    for k in ("lag_info", "lag_acc", "byte_bits", "out1", "out2", "in_top", "in_w"):
        if any(k in o for o in per):
            out[k] = [o.get(k) for o in per]
    if any("step_factor" in o for o in per):
        out["step_factor"] = {c: [o["step_factor"][c] if "step_factor" in o else None for o in per]
                              for c in ("letter", "space", "newline", "sentence", "comma")}
    if "byte_n" in per[0]:
        out["byte_n"] = per[0]["byte_n"]
    rj = os.path.join(T.RESULTS, name, "result.json")
    if os.path.exists(rj):
        res = json.load(open(rj))
        out["curve"] = [{k: c.get(k) for k in ("step", "bpb", "charge_rel")} for c in res["curve"]]
        out["train_loss"] = res["train_loss"]
    if "bpb_t8" in out and "spec" in out and len(steps) >= 4:
        out["events"] = events(out)
    os.makedirs(OUT_DIR, exist_ok=True)
    fn = os.path.join(OUT_DIR, f"{name}.json")
    json.dump(r4(out), open(fn, "w"))
    log(f"wrote {fn} ({len(steps)} checkpoints)")
    return out


# ============================================================================================ events
def loss_rate_peaks(steps, loss, sigma=0.15, min_frac=0.1, n_grid=512):
    """Peaks of -d loss / d ln t: loss interpolated on a uniform ln t grid (steps > 0), Gaussian-smoothed with width sigma (in ln t),
    differentiated. Returns [(step, rate)] for local maxima with rate > min_frac * max rate, and the smoothed (grid, rate)."""
    t = np.asarray(steps, float)
    L = np.asarray([np.nan if v is None else v for v in loss], float)
    ok = (t > 0) & np.isfinite(L)
    t, L = t[ok], L[ok]
    if len(t) < 4:
        return [], (np.array([]), np.array([]))
    u = np.log(t)
    ug = np.linspace(u[0], u[-1], n_grid)
    Lg = np.interp(ug, u, L)
    du = ug[1] - ug[0]
    half = int(np.ceil(4 * sigma / du))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) * du / sigma) ** 2)
    k /= k.sum()
    Lp = np.concatenate([np.full(half, Lg[0]), Lg, np.full(half, Lg[-1])])
    Ls = np.convolve(Lp, k, mode="valid")
    rate = -np.gradient(Ls, du)
    mx = rate.max()
    pk = [i for i in range(1, n_grid - 1) if rate[i] >= rate[i - 1] and rate[i] > rate[i + 1] and rate[i] > min_frac * mx and rate[i] > 0]
    return [(float(np.exp(ug[i])), float(rate[i])) for i in pk], (np.exp(ug), rate)


def crossing(series, steps, thr):
    """First checkpoint index after which series stays > thr for at least 2 checkpoints (or to the end)."""
    v = np.asarray(series, float)
    above = v > thr
    for i in range(len(v)):
        if above[i] and (i == len(v) - 1 or above[i + 1]):
            return i
    return None


def log_mid_cross(series):
    """Index of the first crossing of the log-midpoint between the first value and the maximum (exponential-growth half-rise)."""
    v = np.maximum(np.asarray(series, float), 1e-300)
    if v.max() <= v[0] * 1.5:
        return None
    thr = np.exp(0.5 * (np.log(v[0]) + np.log(v.max())))
    return int(np.argmax(v >= thr))


def events(trace, sigma=0.15, rule="bulk", k_floor=K_FLOOR, c_bulk=C_BULK, spec_key="spec", loss_key="bpb_t8", min_frac=0.1,
           skip=EVENT_SKIP):
    """Escape candidates keyed on Tucker-rank increments.
    For every leg of every tensor (spec_key spectra, except `skip`) and every singular value index i whose value first rises
    above the rank threshold (rule 'bulk': c_bulk x max SV at step 0; 'floor': k_floor x RMS SV at step 0), persistently for
    >= 2 checkpoints: event = (leg, i, step). Events on different legs within +-1 local
    checkpoint spacing are grouped into one cluster (e.g. A_in, A_out and B rising together). For each cluster: the nearest
    loss-rate peak (peaks of -d loss / d ln t, smoothing sigma in ln t) with its offset in ln t and in checkpoint spacings
    (coincident if |offset| <= max(1 spacing, sigma)), and the output-spectrum singular values (out1, out2) whose log-midpoint
    crossing lies within +-1 spacing (or sigma in ln t) of the cluster."""
    steps = np.asarray(trace["steps"], float)
    peaks, _ = loss_rate_peaks(steps, trace[loss_key], sigma=sigma, min_frac=min_frac)
    sp = trace[spec_key]
    idx = np.asarray(sp["idx"])
    st = steps[idx]
    evs = []
    for leg, series in sp["sv"].items():
        if leg in skip:
            continue
        S = np.array([np.asarray(s, float) for s in series])
        if S.ndim != 2 or S.shape[1] < 1:
            continue
        thr = thresholds(S[0], rule, k_floor, c_bulk)
        if thr <= 0:
            continue
        for i in range(S.shape[1]):
            c = crossing(S[:, i], st, thr)
            if c is None or c == 0:
                continue
            evs.append(dict(leg=leg, sv=i, step=float(st[c]), k=int(c), value=float(S[c, i]) / thr))
    evs.sort(key=lambda e: e["step"])

    def spacing(k):
        lo, hi = max(k - 1, 0), min(k + 1, len(st) - 1)
        return max((st[hi] - st[lo]) / max(hi - lo, 1), 1.0)

    clusters = []
    for e in evs:
        if clusters and e["step"] - clusters[-1]["step_last"] <= spacing(e["k"]) + 1e-9:
            clusters[-1]["members"].append(e)
            clusters[-1]["step_last"] = e["step"]
        else:
            clusters.append(dict(step=e["step"], step_last=e["step"], k=e["k"], members=[e]))
    out_cross = {}
    for key in ("out1", "out2", "in_top"):
        if key in trace and trace[key] and trace[key][0] is not None:
            O = np.array([np.asarray(s, float) for s in trace[key]])
            out_cross[key] = [(j, log_mid_cross(O[:, j])) for j in range(O.shape[1])]
    res = []
    for c in clusters:
        t, sp_ = c["step"], spacing(c["k"])
        row = dict(step=t, step_last=c["step_last"], spacing=sp_,
                   legs=sorted({f"{m['leg']}" for m in c["members"]}),
                   members=[(m["leg"], m["sv"]) for m in c["members"]],
                   rank_after={l: int(sum(1 for e in evs if e["leg"] == l and e["step"] <= c["step_last"]))
                               for l in sp["sv"] if l not in skip})
        if peaks:
            j = int(np.argmin([abs(np.log(pk[0]) - np.log(t)) for pk in peaks]))
            dlog = float(np.log(peaks[j][0]) - np.log(t))
            row["loss_peak"] = dict(step=peaks[j][0], rate=peaks[j][1], dlog=dlog, dspacings=float((peaks[j][0] - t) / sp_),
                                    coincident=bool(abs(peaks[j][0] - t) <= sp_ or abs(dlog) <= sigma))
        for key, cr in out_cross.items():
            row[key] = [j for j, ci in cr if ci is not None and (abs(steps[ci] - t) <= sp_ or
                                                                abs(np.log(max(steps[ci], 1)) - np.log(t)) <= sigma)]
        res.append(row)
    return dict(sigma=sigma, rule=rule, k_floor=k_floor, c_bulk=c_bulk, loss_peaks=peaks, clusters=res, n_rank_events=len(evs))


def stratum_leak(trace, leg, r, spec_key="spec"):
    """s_r / s_0 over checkpoints for one leg (0-based r = the first singular value outside a rank-r stratum)."""
    S = np.array([np.asarray(s, float) for s in trace[spec_key]["sv"][leg]])
    return S[:, r] / np.maximum(S[:, 0], 1e-300)


# ============================================================================================ test
def test():
    """(1) Tucker spectra invariant under orthogonal state / input-leg gauges, changed by non-orthogonal ones; (2) secondary
    quantities gauge-free under a general gauge; (3) min-norm spectra of a gauge-transformed balanced model = original;
    (4) events() finds a planted rank step and loss drop."""
    rng = np.random.default_rng(0)
    V, chi, d = 73, 6, 5
    p = {"A": rng.standard_normal((chi, d, chi)) * 0.3, "B": rng.standard_normal((chi, V)), "emb": rng.standard_normal((V, d - 1)),
         "h0": rng.standard_normal(chi)}
    pb = {k: np.asarray(v) for k, v in SB.min_norm(p)[0].items()}
    Q, _ = np.linalg.qr(rng.standard_normal((chi, chi)))
    R, _ = np.linalg.qr(rng.standard_normal((d - 1, d - 1)))
    Sg = np.eye(chi) + 0.3 * rng.standard_normal((chi, chi))
    import gauge as GA
    ap = lambda p, S, Tt, c=None: {k: np.asarray(v) for k, v in GA.chain_apply({k: jnp.asarray(v) for k, v in p.items()}, jnp.asarray(S),
                                                                                jnp.asarray(np.linalg.inv(S)), jnp.asarray(Tt),
                                                                                jnp.asarray(np.linalg.inv(Tt)),
                                                                                None if c is None else jnp.asarray(c)).items()}
    po, pg = ap(pb, Q, R), ap(pb, Sg, np.eye(d - 1) + 0.2 * rng.standard_normal((d - 1, d - 1)), 0.1 * rng.standard_normal(d - 1))
    s0, so, sg = chain_spectra(pb, True), chain_spectra(po, True), chain_spectra(pg, True)
    err_orth = max(np.max(np.abs(s0[k] - so[k])) for k in ("A_in", "A_out", "A_leg", "B"))
    err_gen = max(np.max(np.abs(s0[k] - sg[k])) for k in ("A_in", "A_out"))
    print(f"orthogonal gauge: max spectrum change {err_orth:.2e} (should be ~1e-14); general gauge: {err_gen:.2e} (should be O(1))")
    assert err_orth < 1e-10 and err_gen > 1e-3
    bal = Balancer()
    pm, nmin, _ = bal(pg, True)
    sm = chain_spectra(pm, False)
    err_min = max(np.max(np.abs(s0[k] - sm[k])) for k in ("A_in", "A_out", "A_leg", "B"))
    print(f"min-norm spectra of the gauge-transformed balanced model vs original: {err_min:.2e} (should be small)")
    assert err_min < 1e-4
    opt = dict(OPT, nwin=400, npairs=200, n_per=20, nctx=16, n_qwin=600, n_qfit=800, n_qev=400, probe_iters=60,
               ngram_bytes=2_000_000)
    IE.ITERS = opt["probe_iters"]
    fx = Fixed(None, opt)
    cfg = {**T.DEFAULTS, "model": "mpslm", "loss": "ce"}
    m1 = measure(pb, fx, cfg, ("loss", "output", "input", "reset", "quote", "lag"))
    m2 = measure(pg, fx, cfg, ("loss", "output", "input", "reset", "quote", "lag"))
    for k in ("bpb_t8", "out1", "out2", "in_top", "in_w", "reset_space"):
        a, b = np.asarray(m1[k], float), np.asarray(m2[k], float)
        print(f"  gauge-free {k}: rel diff {np.max(np.abs(a - b)) / (np.max(np.abs(a)) + 1e-300):.1e}")
        assert np.allclose(a, b, rtol=1e-6, atol=1e-9 * np.max(np.abs(a))), k
    print(f"  lag_info {np.round(m1['lag_info'], 3)} vs {np.round(m2['lag_info'], 3)}; quote bacc {m1.get('quote_bacc')} vs "
          f"{m2.get('quote_bacc')} (probes: equal up to optimiser tolerance)")
    # events on a synthetic trace: one rank step at step 500 on A_in coinciding with a loss drop
    steps = list(range(0, 1001, 20))
    sA = [np.r_[1e-3 if s < 500 else 1.0, np.full(5, 1e-3)] for s in steps]
    loss = [3.0 - 1.0 / (1 + np.exp(-(s - 500) / 15)) for s in steps]
    tr = {"steps": steps, "bpb_t8": loss, "spec": {"idx": list(range(len(steps))), "sv": {"A_in": sA}},
          "out1": [np.r_[1e-4 if s < 500 else 1.0, 1e-4] for s in steps]}
    ev = events(tr, sigma=0.05, rule="floor")
    assert events(tr, sigma=0.05)["clusters"][0]["step"] == 500  # bulk rule
    c = ev["clusters"][0]
    print("  synthetic event:", {k: c[k] for k in ("step", "legs", "loss_peak", "out1")})
    assert c["step"] == 500 and c["loss_peak"]["coincident"] and c["out1"] == [0]
    print("dyn_measure tests passed")


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--test" in a:
        test()
        sys.exit()

    def arg(flag, default, typ=int):
        return typ(a[a.index(flag) + 1]) if flag in a else default
    secs = tuple(arg("--sections", ",".join(SECTIONS), str).split(","))
    OPT.update(minnorm_every=arg("--minnorm-every", OPT["minnorm_every"]), nwin=arg("--nwin", OPT["nwin"]),
               probe_iters=arg("--probe-iters", OPT["probe_iters"]))
    names = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    for nm in names:
        measure_run(nm, secs, every=arg("--every", 1), force="--force" in a, final="--final" in a)
