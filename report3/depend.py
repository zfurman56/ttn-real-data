"""Is 'name memory starts only after its capital's local quantum' a DEPENDENCY or mere ORDERING? (report 3)

python report3/depend.py cfgs [--names | --one NAME]   the r3_d_ init-steering configs (used by report3/depend_train.sh)
python report3/depend.py sweep [run,...]               every checkpoint of the given runs on the copymech context sets (+ the
                                                       capital-swap set of this script) -> _dyn/depend/<run>/ (resumable)
python report3/depend.py observe                       part 1: observational table on the three eps runs
python report3/depend.py causal                        parts 2-3: steering runs vs the baseline
python report3/depend.py assemble                      -> report3/data/depend.json

Definitions (all on held-out val/test windows of the copymech context sets, copymech.prep):
  local quantum of capital X  — G contexts (last byte a word-initial X, any history) WITHOUT an earlier word-initial X in the
      window (no copy available). "X-information" I_X(t) = mean over those contexts of log2 p(y | ctx) - log2 p(y | ctx with the
      final X replaced by another frequent capital) (capital-swap counterfactual; the swap partner is fixed per context).
      Onset = t10 / t50 of I_X's rise to its final value; also the loss-drop measure of copymech (t50/t90 of the drop).
  name memory of capital X / of name w — copy effect = log2 p(y|P ctx) - log2 p(y|Pb ctx) (earlier capital broken), mean over
      P contexts whose final capital is X (or whose earlier word is w); onset = first t at which it reaches 0.02 / 0.05 bits
      (smoothed in log t), plus t50 of the rise.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_dyn", "depend")
CM_CACHE = os.path.join(HERE, "data", "_dyn", "copymech")
OUT = os.path.join(HERE, "data", "depend.json")
BASE = "r3_a2_chi64_eps0.1_lr0.02"
EPS_RUNS = {"r3_a2_chi64_eps0.1_lr0.02": 0.1, "r3_a2_chi64_eps0.03_lr0.02": 0.03, "r3_a2_chi64_eps0.01_lr0.02": 0.01}
LN2 = np.log(2.0)

# init-steering runs (priority order). Rows rescaled BEFORE small_balanced balancing (charges stay 0).
STEER = [("r3_d_S0.1", {"S": 0.1}, 0), ("r3_d_T0.1", {"T": 0.1}, 0), ("r3_d_z0.1", {"z": 0.1}, 0), ("r3_d_S3", {"S": 3.0}, 0),
         ("r3_d_base_rerun", None, 0), ("r3_d_base_s1", None, 1)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cfg_of(name):
    base = json.load(open(os.path.join(RESULTS, BASE, "result.json")))["cfg"]
    for nm, steer, seed in STEER:
        if nm == name:
            cfg = dict(base, name=nm, seed=seed, ckpt_dense=[250, 60000])
            if steer:
                cfg["emb_row_scale"] = steer
                cfg["emb_row_scale_at"] = "pre"
            return cfg
    raise KeyError(name)


# ============================================================================================ context sets (CPU, once)
N_LOCAL = 1500   # local contexts per capital
MIN_LOCAL = 300  # capitals with fewer available local contexts are dropped


def prep():
    """P / Pb: ALL copy contexts of val+test (copymech definition: last byte a word-initial capital X, the same capital starts a
    word at window index i in 1..11, followed by a lowercase letter = copy byte c; most recent such i); Pb = P with that earlier
    capital replaced by another of the 12 most frequent capitals (!= X). L: local contexts (last byte a word-initial capital X,
    NO earlier word-initial X in the window), <= N_LOCAL per capital; w_cap = natural frequency of each capital among them."""
    import corpora as C
    rng = np.random.default_rng(23)
    V = C.V
    caps, lower = np.zeros(V, bool), np.zeros(V, bool)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        caps[C.ID[ch]] = True
        lower[C.ID[ch.lower()]] = True
    bnd = np.zeros(V, bool)
    for ch in (" ", "\n", '"'):
        bnd[C.ID[ch]] = True
    bnd[C.EOS] = True
    capf = np.bincount(C.ARRS["train"], minlength=V) * caps
    top_caps = np.argsort(-capf)[:12]
    P, L = [], []
    for sp, split in enumerate(("val", "test")):
        b = C.ARRS[split]
        pp = np.arange(18, len(b))
        pp = pp[caps[b[pp - 1]] & bnd[b[pp - 2]]]
        W = b[pp[:, None] + np.arange(-16, 0)].astype(np.int32)
        i_ = np.arange(1, 12)
        isw = bnd[W[:, i_ - 1]] & caps[W[:, i_]] & lower[W[:, i_ + 1]]
        same = isw & (W[:, i_] == W[:, 15:16])
        has = same.any(1)
        last_i = 11 - np.argmax(same[:, ::-1], 1)
        P.append((W[has], b[pp[has]], last_i[has]))
        anyX = (bnd[W[:, 0:14]] & (W[:, 1:15] == W[:, 15:16])).any(1)
        L.append((W[~anyX], b[pp[~anyX]]))
    PX = np.concatenate([x[0] for x in P])
    PY = np.concatenate([x[1] for x in P]).astype(np.int32)
    PI = np.concatenate([x[2] for x in P]).astype(np.int32)
    n = len(PX)
    PC = PX[np.arange(n), PI + 1]
    PXb = PX.copy()
    for j in range(n):
        PXb[j, PI[j]] = rng.choice([c for c in top_caps if c != PX[j, 15]])
    words = []
    for j in range(n):
        k = PI[j]
        while k < 16 and C.IS_LETTER[PX[j, k]]:
            k += 1
        words.append("".join(C.VOCAB[x] for x in PX[j, PI[j]:k]))
    LX = np.concatenate([x[0] for x in L])
    LY = np.concatenate([x[1] for x in L]).astype(np.int32)
    lcap = LX[:, 15]
    keep, wcap, capl = [], [], []
    for x in np.unique(lcap):
        idx = np.flatnonzero(lcap == x)
        if len(idx) < MIN_LOCAL:
            continue
        capl.append(x)
        wcap.append(len(idx))
        keep.append(np.sort(rng.choice(idx, min(N_LOCAL, len(idx)), replace=False)))
    keep = np.concatenate(keep)
    import copymech as CM
    pool = [str(w) for w in np.load(os.path.join(CM_CACHE, "sets.npz"))["pool"]]
    out = dict(P_X=PX, P_Y=PY, P_i=PI, P_c=PC.astype(np.int32), Pb_X=PXb, P_word=np.array(words), L_X=LX[keep], L_Y=LY[keep],
               L_cap=LX[keep, 15].astype(np.int32), caps_L=np.array(capl, np.int32), w_cap=np.array(wcap, float) / sum(wcap),
               pool=np.array(pool + ["Spot"]), top_caps=top_caps)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "sets.npz"), **out)
    log("P", n, "L", len(keep), "capitals", "".join(C.VOCAB[x] for x in capl))


def load_sets():
    z = np.load(os.path.join(CACHE, "sets.npz"))
    return {k: z[k] for k in z.files}


# ============================================================================================ sweep (CPU workers)
def ckpts_of(run, settle=60):
    d = os.path.join(RESULTS, run)
    out = []
    for f in os.listdir(d):
        if f.startswith("ckpt_") and f.endswith(".npz") and time.time() - os.path.getmtime(os.path.join(d, f)) > settle:
            out.append((int(f[5:-4]), os.path.join(d, f)))
    return sorted(out)


def leaf_stats(A, emb, uni):
    """X-specific input size per byte: leaf l_x = [1, e_x]/|.|, m = unigram-weighted mean leaf; |l_x - m| and
    |A x_2 (l_x - m)|_F (size of the byte-specific part of the transfer map), and the same relative to |A x_2 m|_F."""
    Lf = np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)
    Lf /= np.linalg.norm(Lf, axis=1, keepdims=True)
    m = uni @ Lf
    D_ = Lf - m
    AD = np.einsum("ijk,xj->xik", A, D_)
    Am = np.einsum("ijk,j->ik", A, m)
    return np.linalg.norm(D_, axis=1), np.sqrt((AD ** 2).sum((1, 2))), np.sqrt((AD ** 2).sum((1, 2))) / np.linalg.norm(Am)


def sweep_worker(runs, k, K):
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
    import copymech as CM
    F = CM.model_fns()
    S = load_sets()
    X = np.concatenate([S["P_X"], S["Pb_X"], S["L_X"]]).astype(np.int32)
    nP, nL = len(S["P_X"]), len(S["L_X"])
    Y = np.concatenate([S["P_Y"], S["P_Y"], S["L_Y"]])
    Cc = np.concatenate([S["P_c"], S["P_c"]])
    capl, w = S["caps_L"], S["w_cap"]
    ci = np.searchsorted(capl, S["L_cap"])
    uni = CM.UNIGRAM
    for run in runs:
        d = os.path.join(CACHE, run)
        os.makedirs(d, exist_ok=True)
        ck = ckpts_of(run)
        for j, (st, fn) in enumerate(ck):
            if j % K != k or os.path.exists(os.path.join(d, f"ck_{st}.npz")):
                continue
            pr = CM.load_p(fn)
            p = [F["jnp"].asarray(a) for a in pr]
            lp = CM.batched(F["fwd"], p, X, 8000)
            lpy = lp[np.arange(len(Y)), Y]
            lpc = lp[np.arange(2 * nP), Cc]
            pL = np.exp(lp[2 * nP:].astype(np.float64))
            q = np.zeros((len(capl), lp.shape[1]))
            np.add.at(q, ci, pL)
            q /= np.bincount(ci, minlength=len(capl))[:, None]
            pbar = w @ q
            lpbar = np.log(pbar[S["L_Y"]])
            ls = leaf_stats(np.asarray(pr[0], np.float64), np.asarray(pr[2], np.float64), uni)
            tmp = os.path.join(d, f"tmp_{st}_{k}.npz")
            np.savez(tmp, lpy=(lpy / LN2).astype(np.float32), lpc=(lpc / LN2).astype(np.float32),
                     lpbar=(lpbar / LN2).astype(np.float32), q=q.astype(np.float32), leaf_dev=ls[0], leaf_Adev=ls[1],
                     leaf_Arel=ls[2])
            os.replace(tmp, os.path.join(d, f"ck_{st}.npz"))
        log(run, "worker", k, "done")


def gather(run):
    d = os.path.join(CACHE, run)
    fs = sorted((int(f[3:-4]), f) for f in os.listdir(d) if f.startswith("ck_") and f.endswith(".npz"))
    zs = [np.load(os.path.join(d, f)) for _, f in fs]
    out = {k: np.stack([z[k] for z in zs]) for k in zs[0].files}
    out["steps"] = np.array([s for s, _ in fs], float)
    return out


def sweep(runs, workers=6):
    import subprocess
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    ncpu = os.cpu_count()  # pin each worker to one core (XLA's CPU client otherwise spreads over ~3 threads)
    ps = [subprocess.Popen(["taskset", "-c", str(ncpu - 1 - k), sys.executable, __file__, "sweep_worker", ",".join(runs), str(k),
                            str(workers)], env=env) for k in range(workers)]
    for p_ in ps:
        p_.wait()
    log("swept", runs)


# ============================================================================================ curves and onsets
SIG = 0.04          # smoothing width in log10(step)
MIN_NAME = 80       # P contexts per name
LEVELS = (0.02, 0.05)


def smooth(y, tau, sig=SIG):
    W = np.exp(-(tau[:, None] - tau[None, :]) ** 2 / (2 * sig ** 2))
    W /= W.sum(1, keepdims=True)
    return W @ y


def _interp_t(y, steps, i, level):
    if i == 0:
        return float(steps[0])
    f = (level - y[i - 1]) / max(y[i] - y[i - 1], 1e-12)
    return float(10 ** (np.log10(steps[i - 1]) + f * (np.log10(steps[i]) - np.log10(steps[i - 1]))))


def t_cross(y, steps, level, sustained=False):
    """first step with y >= level (sustained: the up-crossing after the LAST step with y < level); None if never / not at the end."""
    ok = y >= level
    if not ok.any() or (sustained and not ok[-1]):
        return None
    if sustained:
        below = np.flatnonzero(~ok)
        i = 0 if not len(below) else below[-1] + 1
    else:
        i = int(np.argmax(ok))
    return _interp_t(y, steps, i, level)


def t_frac(y, steps, q, ref=None, sustained=True):
    """time at which y has risen a fraction q from its minimum (before the reference point) to ref (default: final value)."""
    ref = y[-1] if ref is None else ref
    i0 = int(np.argmin(y))
    if ref <= y[i0]:
        return None
    lev = y[i0] + q * (ref - y[i0])
    t = t_cross(y[i0:], steps[i0:], lev, sustained)
    return t


class Curves:
    """per-run curves from the depend sweep: local X-information per capital, name-memory (copy effect) per capital / name,
    byte-specific input size of each capital's leaf."""

    def __init__(self, run, S=None):
        import copymech as CM
        self.run = run
        S = load_sets() if S is None else S
        G = gather(run)
        st = G["steps"]
        m = st >= 250
        self.steps = st[m]
        self.tau = np.log10(self.steps)
        nP = len(S["P_X"])
        lpy = G["lpy"][m]
        E = lpy[:, :nP] - lpy[:, nP:2 * nP]          # copy effect per context (bits), log2 p(y|P) - log2 p(y|Pb)
        Ec = G["lpc"][m][:, :nP] - G["lpc"][m][:, nP:]  # same for the copy byte
        gain = lpy[:, 2 * nP:] - G["lpbar"][m]        # local X-information per context (bits)
        vocab = CM.VOC
        self.vocab = vocab
        names = set(S["pool"].tolist())
        isname = np.array([w in names for w in S["P_word"]])
        Xp = S["P_X"][:, 15]
        self.local, self.loss, self.mem_cap, self.memc_cap, self.mem_name, self.memc_name = {}, {}, {}, {}, {}, {}
        self.n_local, self.n_cap, self.n_name, self.name_cap = {}, {}, {}, {}
        for x in S["caps_L"]:
            mm = S["L_cap"] == x
            ch = vocab[x]
            self.local[ch] = gain[:, mm].mean(1)
            self.loss[ch] = -lpy[:, 2 * nP:][:, mm].mean(1)
            self.n_local[ch] = int(mm.sum())
        for x in np.unique(Xp[isname]):
            mm = isname & (Xp == x)
            if mm.sum() >= MIN_NAME:
                self.mem_cap[vocab[x]] = E[:, mm].mean(1)
                self.memc_cap[vocab[x]] = Ec[:, mm].mean(1)
                self.n_cap[vocab[x]] = int(mm.sum())
        u, c = np.unique(S["P_word"][isname], return_counts=True)
        for w, n in zip(u, c):
            if n >= MIN_NAME:
                mm = S["P_word"] == w
                self.mem_name[w] = E[:, mm].mean(1)
                self.memc_name[w] = Ec[:, mm].mean(1)
                self.n_name[w] = int(n)
                self.name_cap[w] = w[0]
        # per-context name memory (for the per-name bootstrap)
        self._E, self._isname, self._word = E, isname, S["P_word"]
        self.leaf_Adev = {vocab[x]: G["leaf_Adev"][m][:, x] for x in range(len(vocab))}
        self.leaf_Arel = {vocab[x]: G["leaf_Arel"][m][:, x] for x in range(len(vocab))}
        self.leaf_dev = {vocab[x]: G["leaf_dev"][m][:, x] for x in range(len(vocab))}

    def sm(self, y):
        return smooth(np.asarray(y, np.float64), self.tau)

    def local_onsets(self, ch):
        y = self.sm(self.local[ch])
        ref = y[-3:].mean()
        out = {f"t{int(q * 100)}": t_frac(y, self.steps, q, ref) for q in (0.1, 0.5, 0.9)}
        out["final_bits"] = float(ref)
        yl = self.sm(self.loss[ch])
        drop = yl[0] - yl
        out["lossdrop_t50"] = t_frac(drop, self.steps, 0.5, drop[-3:].mean())
        out["lossdrop_t90"] = t_frac(drop, self.steps, 0.9, drop[-3:].mean())
        return out

    def mem_onsets(self, y):
        y = self.sm(y)
        out = {}
        for l in LEVELS:
            out[f"t{l}"] = t_cross(y, self.steps, l)
            out[f"t{l}_sus"] = t_cross(y, self.steps, l, sustained=True)
        out["t50"] = t_frac(y, self.steps, 0.5, y[-3:].mean())
        out["final_bits"] = float(y[-3:].mean())
        return out


# ============================================================================================ part 1: observational table
MIN_FINAL = 0.1  # bits: memory curves with a smaller final effect have no meaningful onset


def _r(v, nd=0):
    return None if v is None else (round(float(v), nd) if nd else int(round(float(v))))


def _lag(a, b):
    return None if (a is None or b is None) else round(float(np.log10(a / b)), 3)


def _pcorr(y, x, Z):
    """partial correlation of y and x given the columns of Z (+ intercept) and its two-sided p (t-test, n - 2 - k df)."""
    from scipy import stats
    y, x, Z = np.asarray(y, float), np.asarray(x, float), np.asarray(Z, float).reshape(len(y), -1)
    A_ = np.hstack([Z, np.ones((len(y), 1))])
    ry = y - A_ @ np.linalg.lstsq(A_, y, rcond=None)[0]
    rx = x - A_ @ np.linalg.lstsq(A_, x, rcond=None)[0]
    r = float(np.corrcoef(ry, rx)[0, 1])
    df = len(y) - 2 - Z.shape[1]
    t = r * np.sqrt(df / max(1 - r * r, 1e-12))
    return dict(r=round(r, 3), p=float(2 * stats.t.sf(abs(t), df)), n=len(y), df=int(df))


def observe(runs=tuple(EPS_RUNS)):
    import copymech as CM
    DS = json.load(open(os.path.join(CM_CACHE, "datasig.json")))["orig"]
    S = load_sets()
    CV = {r: Curves(r, S) for r in runs}
    ref = CV[BASE]
    caps = [x for x in ref.mem_cap if ref.mem_onsets(ref.mem_cap[x])["final_bits"] >= MIN_FINAL and x in ref.local]
    names = [w for w in ref.mem_name if ref.mem_onsets(ref.mem_name[w])["final_bits"] >= MIN_FINAL and w[0] in ref.local]
    out = dict(capitals=caps, names=names, by_run={})
    viol = dict(first=[], sus=[])
    for r, C in CV.items():
        rows = {}
        for x in caps:
            lo, mo = C.local_onsets(x), C.mem_onsets(C.mem_cap[x])
            rows[x] = dict(n_local=C.n_local[x], n_mem=C.n_cap[x], local={k: _r(v, 3 if "bits" in k else 0) for k, v in lo.items()},
                           mem={k: _r(v, 3 if "bits" in k else 0) for k, v in mo.items()},
                           lag_dex_sus05_vs_local50=_lag(mo["t0.05_sus"], lo["t50"]),
                           lag_dex_sus05_vs_local90=_lag(mo["t0.05_sus"], lo["t90"]),
                           lag_dex_first02_vs_local10=_lag(mo["t0.02"], lo["t10"]))
        nrows = {}
        for w in names:
            x = w[0]
            lo, mo = C.local_onsets(x), C.mem_onsets(C.mem_name[w])
            ds = DS["word"].get(w, {})
            nrows[w] = dict(n=C.n_name[w], freq=ds.get("freq_per_byte"), sigma=ds.get("sigma"), gain=ds.get("gain_bits"),
                            mem={k: _r(v, 3 if "bits" in k else 0) for k, v in mo.items()},
                            local50=_r(lo["t50"]), local90=_r(lo["t90"]), local10=_r(lo["t10"]),
                            lag_dex_sus05_vs_local50=_lag(mo["t0.05_sus"], lo["t50"]),
                            lag_dex_t50_vs_local50=_lag(mo["t50"], lo["t50"]))
            for kind, tm, tl in (("first", mo["t0.02"], lo["t10"]), ("sus", mo["t0.05_sus"], lo["t50"])):
                if tm is not None and tl is not None and tm < tl:
                    viol[kind].append(f"{r}:{w} mem {tm:.0f} < local {tl:.0f}")
        out["by_run"][r] = dict(capitals=rows, names=nrows, local_all={x: {k: _r(v, 3 if "bits" in k else 0)
                                                                             for k, v in C.local_onsets(x).items()} for x in C.local})
    out["violations"] = {"first_0.02_before_local_t10": viol["first"], "sustained_0.05_before_local_t50": viol["sus"]}
    # lag statistics (names, sustained 0.05 vs local t50) and spread of local onsets
    lag = {}
    for r in runs:
        L_ = [v["lag_dex_sus05_vs_local50"] for v in out["by_run"][r]["names"].values() if v["lag_dex_sus05_vs_local50"] is not None]
        loc50 = [v["t50"] for x, v in out["by_run"][r]["local_all"].items() if v["t50"] and x in caps]  # capitals with names
        mem = [v["mem"]["t0.05_sus"] for v in out["by_run"][r]["names"].values() if v["mem"]["t0.05_sus"]]
        lag[r] = dict(n=len(L_), min_dex=min(L_), median_dex=float(np.median(L_)), max_dex=max(L_),
                      local_t50_range=[min(loc50), max(loc50)], local_t50_spread_dex=round(float(np.log10(max(loc50) / min(loc50))), 3),
                      mem_sus05_range=[min(mem), max(mem)], mem_spread_dex=round(float(np.log10(max(mem) / min(mem))), 3))
    out["lag_stats"] = lag
    # null for "never precedes": assign each name the local t50 of a RANDOM name capital (within run) - how often still 0 violations?
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(2000):
        v = 0
        for r in runs:
            loc = {x: out["by_run"][r]["local_all"][x]["t50"] for x in caps}
            perm = dict(zip(caps, rng.permutation([loc[x] for x in caps])))
            for w, e in out["by_run"][r]["names"].items():
                if e["mem"]["t0.05_sus"] and perm.get(w[0]) and e["mem"]["t0.05_sus"] < perm[w[0]]:
                    v += 1
        ok += v == 0
    out["perm_null_frac_zero_violations"] = ok / 2000
    # partial correlation across names x runs: log t_mem vs log t_local(capital) | log freq, log sigma, run
    Y, Xl, Z = [], [], []
    for i, r in enumerate(runs):
        for w, v in out["by_run"][r]["names"].items():
            tm, tl = v["mem"]["t0.05_sus"], v["local50"]
            if tm and tl and v["freq"] and v["sigma"] and v["sigma"] > 0:
                Y.append(np.log10(tm))
                Xl.append(np.log10(tl))
                Z.append([np.log10(v["freq"]), np.log10(v["sigma"])] + [float(i == j) for j in range(1, len(runs))])
    if len(Y) > 6:
        from scipy.stats import spearmanr
        out["pcorr_names"] = dict(zero_order_r=round(float(np.corrcoef(Y, Xl)[0, 1]), 3),
                                  spearman=round(float(spearmanr(Y, Xl)[0]), 3),
                                  partial_given_logfreq_logsigma_run=_pcorr(Y, Xl, Z),
                                  partial_given_run_only=_pcorr(Y, Xl, np.array(Z)[:, 2:]) if len(runs) > 1 else None)
    # eps scaling per capital (local t50, memory sustained 0.05) and per name
    if len(runs) == 3:
        le = np.array([np.log(1 / EPS_RUNS[r]) for r in runs])
        sc = {}
        for kind, getter in (("local_t50", lambda r, x: out["by_run"][r]["local_all"].get(x, {}).get("t50")),
                             ("local_t10", lambda r, x: out["by_run"][r]["local_all"].get(x, {}).get("t10")),
                             ("mem_cap_sus05", lambda r, x: out["by_run"][r]["capitals"].get(x, {}).get("mem", {}).get("t0.05_sus"))):
            for x in caps:
                t = [getter(r, x) for r in runs]
                if all(t):
                    co = np.polyfit(le, t, 1)
                    sc.setdefault(x, {})[kind] = {"t": t, "steps_per_efold": round(float(co[0])), "ratio_0.01": round(t[2] / t[0], 2)}
        for w in names:
            t = [out["by_run"][r]["names"][w]["mem"]["t0.05_sus"] for r in runs]
            if all(t):
                co = np.polyfit(le, t, 1)
                sc.setdefault("names", {})[w] = {"t": t, "steps_per_efold": round(float(co[0])), "ratio_0.01": round(t[2] / t[0], 2)}
        out["eps_scaling"] = sc
    return out, CV


# ============================================================================================ parts 2-3: causal test
def shift_fit(tau, yb, yr, lo, hi, grid=np.arange(-0.6, 0.9001, 0.005), amp=False):
    """log-time shift d (dex) minimising sum over tau in [lo, hi] of (yr(tau) - yb(tau - d))^2 (yb linearly interpolated);
    returns d, rms residual, rms of the unshifted difference, and the rms of yr over the window (scale)."""
    m = (tau >= lo) & (tau <= hi)
    if m.sum() < 8:
        return None
    best = None
    for d in grid:
        yi = np.interp(tau[m] - d, tau, yb)
        a = float(np.clip((yr[m] @ yi) / max(yi @ yi, 1e-12), 0.25, 4.0)) if amp else 1.0
        e = float(np.sqrt(np.mean((yr[m] - a * yi) ** 2)))
        if best is None or e < best[1]:
            best = (float(d), e, a)
    e0 = float(np.sqrt(np.mean((yr[m] - np.interp(tau[m], tau, yb)) ** 2)))
    return dict(shift_dex=round(best[0], 3), rms=round(best[1], 4), rms_unshifted=round(e0, 4), amp=round(best[2], 3),
                scale=round(float(np.sqrt(np.mean(yr[m] ** 2))), 4), at_edge=bool(abs(best[0]) >= 0.595 or best[0] >= 0.895))


def _on_grid(C, y, tau):
    return np.interp(tau, C.tau, C.sm(y))


def dose(C, x, t_end, kind):
    """prerequisite 'dose' int_0^t_end a_X(t) dt with a_X = local X-information (bits, clipped >= 0) or the byte-specific
    input size leaf_Arel(X) (minus its minimum, i.e. the growth since the first-quanta dip)."""
    if t_end is None:
        return None
    if kind == "local":
        a = C.sm(C.local[x]).clip(0)
    elif kind == "leafdev":
        a = C.sm(C.leaf_dev[x])
    elif kind == "leafdev2":  # the capital's leaf enters the copy twice (write at the earlier X, gate at the final X)
        a = C.sm(C.leaf_dev[x]) ** 2
    else:
        a = C.sm(C.leaf_Arel[x]) - C.sm(C.leaf_Arel[x]).min()
    st = C.steps
    grid = np.linspace(st[0], t_end, 4000)
    return float(np.trapz(np.interp(grid, st, a), grid))


TARGET = {"r3_d_S0.1": "S", "r3_d_S3": "S", "r3_d_T0.1": "T", "r3_d_z0.1": "z", "r3_d_base_rerun": None, "r3_d_base_s1": None}
LOCAL_WIN = (np.log10(6000), np.log10(60000))
MEM_WIN = (np.log10(8000), np.log10(200000))
LATE_WIN = (np.log10(20000), np.log10(300000))  # the slow late growth (after the first-quanta transients), shift x amplitude


def causal(runs, base=BASE, S=None, Cb=None):
    S = load_sets() if S is None else S
    Cb = Curves(base, S) if Cb is None else Cb
    caps = [x for x in Cb.mem_cap if Cb.mem_onsets(Cb.mem_cap[x])["final_bits"] >= MIN_FINAL and x in Cb.local]
    names = [w for w in Cb.mem_name if Cb.mem_onsets(Cb.mem_name[w])["final_bits"] >= MIN_FINAL and w[0] in Cb.local]
    out = dict(base=base, capitals=caps, names=names, runs={})
    for r in runs:
        try:
            C = Curves(r, S)
        except Exception as e:  # not swept yet
            log("skip", r, e)
            continue
        tau = C.tau
        row = dict(target=TARGET.get(r), steps_max=float(C.steps[-1]), local={}, mem_cap={}, mem_name={})
        for x in sorted(set(caps) | ({TARGET.get(r)} - {None}) & set(C.local)):
            lb, lr = Cb.local_onsets(x), C.local_onsets(x)
            row["local"][x] = dict(base={k: _r(v, 3 if "bits" in k else 0) for k, v in lb.items()},
                                   run={k: _r(v, 3 if "bits" in k else 0) for k, v in lr.items()},
                                   delay_dex={k: _lag(lr[k], lb[k]) for k in ("t10", "t50", "t90")},
                                   delay_steps={k: (None if lr[k] is None or lb[k] is None else _r(lr[k] - lb[k])) for k in ("t10", "t50")},
                                   shift=shift_fit(tau, _on_grid(Cb, Cb.local[x], tau), C.sm(C.local[x]), *LOCAL_WIN))
        for key, cb, cr in (("mem_cap", Cb.mem_cap, C.mem_cap), ("mem_name", Cb.mem_name, C.mem_name)):
            for u in (caps if key == "mem_cap" else names):
                if u not in cr:
                    continue
                ob, orr = Cb.mem_onsets(cb[u]), C.mem_onsets(cr[u])
                x = u[0]
                ent = dict(base={k: _r(v, 3 if "bits" in k else 0) for k, v in ob.items()},
                           run={k: _r(v, 3 if "bits" in k else 0) for k, v in orr.items()},
                           delay_dex={k: _lag(orr[k], ob[k]) for k in ("t0.02", "t0.05_sus", "t50")},
                           delay_steps={k: (None if orr[k] is None or ob[k] is None else _r(orr[k] - ob[k])) for k in ("t0.05_sus", "t50")},
                           shift=shift_fit(tau, _on_grid(Cb, cb[u], tau), C.sm(cr[u]), *MEM_WIN),
                           shift_late=shift_fit(tau, _on_grid(Cb, cb[u], tau), C.sm(cr[u]), *LATE_WIN, amp=True))
                # dependency-mechanism check: prerequisite dose up to the memory onset, base vs run
                for kind in ("local", "leaf", "leafdev", "leafdev2"):
                    db, dr = dose(Cb, x, ob["t0.05_sus"], kind), dose(C, x, orr["t0.05_sus"], kind)
                    ent[f"dose_{kind}"] = dict(base=db, run=dr, ratio=None if not db or dr is None else round(dr / db, 3))
                # matched-prerequisite time: when does the run's X-local information / X leaf offset reach the base's value at the
                # base memory onset? (a dependent feature delayed by its prerequisite should start near that time)
                if ob["t0.05_sus"] is not None:
                    for kind, yb_, yr_ in (("local", Cb.sm(Cb.local[x]), C.sm(C.local[x])),
                                           ("leafdev", Cb.sm(Cb.leaf_dev[x]), C.sm(C.leaf_dev[x]))):
                        lev = float(np.interp(np.log10(ob["t0.05_sus"]), Cb.tau, yb_))
                        ent[f"t_match_{kind}"] = _r(t_cross(yr_, C.steps, lev))
                # lag from the capital's local quantum (t50) to the memory onset, base vs run (steps)
                lb, lr = Cb.local_onsets(x)["t50"], C.local_onsets(x)["t50"]
                ent["lag_steps"] = dict(base=None if ob["t0.05_sus"] is None or lb is None else _r(ob["t0.05_sus"] - lb),
                                        run=None if orr["t0.05_sus"] is None or lr is None else _r(orr["t0.05_sus"] - lr))
                row[key][u] = ent
        # selectivity: memories of the target capital vs the others (sustained 0.05 delay, dex; and fitted shifts)
        tx = TARGET.get(r)
        if tx:
            dn = {w: e["delay_dex"]["t0.05_sus"] for w, e in row["mem_name"].items()}
            sh = {w: e["shift"]["shift_dex"] for w, e in row["mem_name"].items() if e["shift"]}
            on = [v for w, v in dn.items() if w[0] == tx and v is not None]
            off = [v for w, v in dn.items() if w[0] != tx and v is not None]
            son = [v for w, v in sh.items() if w[0] == tx]
            soff = [v for w, v in sh.items() if w[0] != tx]
            sl = {w: e["shift_late"]["shift_dex"] for w, e in row["mem_name"].items() if e["shift_late"]}
            row["selectivity_late"] = dict(target={w: v for w, v in sl.items() if w[0] == tx},
                                           others_median=None if not [v for w, v in sl.items() if w[0] != tx] else
                                           float(np.median([v for w, v in sl.items() if w[0] != tx])),
                                           others={w: v for w, v in sl.items() if w[0] != tx})
            row["selectivity"] = dict(target_names_delay_dex=on, other_names_delay_dex_median=None if not off else float(np.median(off)),
                                      other_names_delay_dex_mad=None if not off else float(np.median(np.abs(np.array(off) - np.median(off)))),
                                      target_names_shift=son, other_names_shift_median=None if not soff else float(np.median(soff)),
                                      other_names_shift_abs_max=None if not soff else float(np.max(np.abs(soff))))
            if tx in row["local"]:
                ld = row["local"][tx]["delay_steps"]["t50"]
                row["transfer"] = {w: dict(mem_delay_steps=e["delay_steps"]["t0.05_sus"], local_delay_steps=ld,
                                           ratio_steps=None if not ld or e["delay_steps"]["t0.05_sus"] is None else round(e["delay_steps"]["t0.05_sus"] / ld, 2),
                                           mem_shift_dex=(e["shift"] or {}).get("shift_dex"),
                                           local_shift_dex=(row["local"][tx]["shift"] or {}).get("shift_dex"))
                                   for w, e in row["mem_name"].items() if w[0] == tx}
        out["runs"][r] = row
    return out


# ============================================================================================ init steering: pre vs post balancing
def initcheck():
    """CPU: the steered inits (rows scaled before vs after small_balanced balancing): charge of the balanced init, and how much of
    the intended asymmetry survives (byte-specific offset of the row from the unigram-weighted mean, embedding and unit leaf)."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import train as T
    import copymech as CM
    base = json.load(open(os.path.join(RESULTS, BASE, "result.json")))["cfg"]
    task = T.text_task(base)
    uni = task["unigram"]
    voc = task["meta"]["vocab"]

    def init(steer=None, at="pre"):
        cfg = dict(T.DEFAULTS, **base)
        if steer:
            cfg.update(emb_row_scale=steer, emb_row_scale_at=at)
        kinit, _ = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
        p, _l, _pr, _i, tree = T.build_model(cfg, task, kinit)
        if steer and at == "pre":
            p = T.scale_emb_rows(p, cfg, task)
        p = T.balance_init(p, cfg, tree)
        if steer and at == "post":
            p = T.scale_emb_rows(p, cfg, task)
        return {k: np.asarray(v, np.float64) for k, v in p.items()}

    def dev(p, ch):
        E = p["emb"]
        i = voc.index(ch)
        Lf = np.concatenate([np.ones((len(E), 1)), E], 1)
        Lf /= np.linalg.norm(Lf, axis=1, keepdims=True)
        ld, ad, ar = leaf_stats(p["A"], E, uni)
        return dict(emb_dev=float(np.linalg.norm(E[i] - uni @ E)), leaf_dev=float(ld[i]), leaf_Arel=float(ar[i]))

    b = init()
    out = {"base": {ch: dev(b, ch) for ch in ("S", "T", "z")}}
    for steer, at in (({"S": 0.1}, "pre"), ({"S": 0.1}, "post"), ({"S": 3.0}, "pre"), ({"S": 3.0}, "post"), ({"T": 0.1}, "pre"),
                      ({"z": 0.1}, "pre")):
        p = init(steer, at)
        ch = list(steer)[0]
        cr = [float(np.linalg.norm(D) / (np.linalg.norm(Go) + np.linalg.norm(Gi))) for D, Go, Gi in T.chain_charges(p, True)]
        d, db = dev(p, ch), out["base"][ch]
        out[f"{ch}x{steer[ch]}_{at}"] = dict(charge_rel_state_input=cr, **{k + "_ratio": round(d[k] / db[k], 3) for k in d},
                                            A_rel_change=float(np.linalg.norm(p["A"] - b["A"]) / np.linalg.norm(b["A"])))
    json.dump(out, open(os.path.join(CACHE, "initcheck.json"), "w"), indent=1)
    log(out)


# ============================================================================================ assemble -> data/depend.json
def _f(v, nd=0):
    if v is None:
        return "n/a"
    return f"{v / 1000:.1f}k" if nd == "k" else (f"{v:+.2f}" if nd == "+" else f"{v:.{nd}f}")


def notes_observe(o):
    n = []
    b = o["by_run"]
    runs = list(b)
    tot = sum(len([v for v in b[r]["names"].values() if v["mem"]["t0.05_sus"]]) for r in runs)
    n.append(f"[obs, 3 eps runs] sustained name-memory onset (copy effect >= 0.05 bits for good) NEVER precedes its capital's local "
             f"quantum t50: 0/{tot} name x run cases ({len(o['names'])} names with final effect >= {MIN_FINAL} bits, capitals "
             f"{''.join(o['capitals'])}; but {100 * o['perm_null_frac_zero_violations']:.0f}% of random capital<->name reassignments also "
             f"give 0 violations); first touches of 0.02 bits do precede local t10 in {len(o['violations']['first_0.02_before_local_t10'])} "
             f"cases ({'/'.join(sorted(set(v.split(':')[1].split()[0] for v in o['violations']['first_0.02_before_local_t10'])))}: early "
             "transients of the generic copy at the first quanta that vanish again, not the memory).")
    ls = o["lag_stats"]
    n.append("[obs] lag memory(sustained 0.05) / local t50 per name: median " + ", ".join(
        f"{ls[r]['median_dex']:.2f} dex (min {ls[r]['min_dex']:.2f}, max {ls[r]['max_dex']:.2f}) at eps {EPS_RUNS[r]}" for r in runs)
             + "; but local t50 spread across the name capitals is only " + "/".join(f"{ls[r]['local_t50_spread_dex']:.2f}" for r in runs)
             + " dex vs memory-onset spread " + "/".join(f"{ls[r]['mem_spread_dex']:.2f}" for r in runs)
             + " dex: almost every local quantum is done before almost every memory starts, so precedence is nearly automatic (ordering).")
    T_ = {r: b[r]["capitals"].get("T") for r in runs}
    tim = {r: b[r]["names"].get("Tim") for r in runs}
    if all(T_.values()) and all(tim.values()):
        n.append("[obs] tightest pair T -> Tim: T local t50/t90 vs Tim onset (0.05 sustained) = " + "; ".join(
            f"{_f(T_[r]['local']['t50'], 'k')}/{_f(T_[r]['local']['t90'], 'k')} vs {_f(tim[r]['mem']['t0.05_sus'], 'k')}" for r in runs)
                 + f" (eps 0.1/0.03/0.01): lag ratio t_mem/t_local50 " + "/".join(f"{10 ** tim[r]['lag_dex_sus05_vs_local50']:.2f}" for r in runs)
                 + " - a constant ratio across eps (both inherit the log(1/eps) delay).")
    S_ = {r: b[r]["capitals"].get("S") for r in runs}
    if all(S_.values()):
        n.append("[obs] S: local t50 " + "/".join(_f(S_[r]["local"]["t50"], "k") for r in runs) + ", S-name memory (all S names, 0.05 sustained) "
                 + "/".join(_f(S_[r]["mem"]["t0.05_sus"], "k") for r in runs) + "; Sam " + "/".join(_f(b[r]["names"]["Sam"]["mem"]["t0.05_sus"], "k") for r in runs)
                 + ", Sue " + "/".join(_f(b[r]["names"]["Sue"]["mem"]["t0.05_sus"], "k") for r in runs) + ", Spot "
                 + "/".join(_f(b[r]["names"]["Spot"]["mem"]["t0.05_sus"], "k") for r in runs) + " (eps 0.1/0.03/0.01).")
    pc = o.get("pcorr_names")
    if pc:
        q = pc["partial_given_logfreq_logsigma_run"]
        n.append(f"[obs] across names x runs (n={q['n']}): corr(log t_mem, log t_local of its capital) zero-order {pc['zero_order_r']:+.2f} "
                 f"(driven by eps), partial given run {pc['partial_given_run_only']['r']:+.2f} (p {pc['partial_given_run_only']['p']:.2f}), "
                 f"given log freq + log copy signal + run {q['r']:+.2f} (p {q['p']:.2f}): no positive within-run association - "
                 "the observational data cannot separate dependency from ordering.")
    sc = o.get("eps_scaling", {})
    if sc:
        loc = [sc[x]["local_t50"]["ratio_0.01"] for x in o["capitals"] if "local_t50" in sc.get(x, {})]
        nm = sc.get("names", {})
        n.append(f"[obs eps] local quanta t50 ratio eps0.01/eps0.1 = {min(loc):.2f}-{max(loc):.2f} (log(1/eps) predicts 2.00), "
                 f"{min(sc[x]['local_t50']['steps_per_efold'] for x in o['capitals'] if 'local_t50' in sc.get(x, {})) / 1000:.1f}-"
                 f"{max(sc[x]['local_t50']['steps_per_efold'] for x in o['capitals'] if 'local_t50' in sc.get(x, {})) / 1000:.1f}k steps per e-fold; "
                 "memory onsets: " + ", ".join(f"{w} {v['ratio_0.01']:.2f}" for w, v in sorted(nm.items(), key=lambda t: t[1]['ratio_0.01']))
                 + " - only the frequent early names (Tim, Sue) keep the local quanta's ratio; later memories scatter (0.7-8.7x).")
    return n


ROBUST = 0.2  # bits: names whose base final effect is >= this have well-defined late curves (noise-floor set)


def notes_causal(c, ic):
    n = []
    if ic:
        a, p_ = ic.get("Sx0.1_pre", {}), ic.get("Sx0.1_post", {})
        n.append(f"[steering] rows scaled BEFORE balancing (used): charge stays at rounding level ({max(a.get('charge_rel_state_input', [0])):.0e}); the "
                 f"S row's offset from the mean embedding x{a.get('emb_dev_ratio')} (unit leaf x{a.get('leaf_dev_ratio')}, byte-specific "
                 f"transfer-map size x{a.get('leaf_Arel_ratio')}) vs x{p_.get('emb_dev_ratio')} / x{p_.get('leaf_dev_ratio')} if scaled "
                 f"after balancing, which breaks the input charge by {p_.get('charge_rel_state_input', [0, 0])[1]:.3f} (x3: "
                 f"{ic.get('Sx3.0_post', {}).get('charge_rel_state_input', [0, 0])[1]:.2f}); x3 pre: offset x{ic.get('Sx3.0_pre', {}).get('emb_dev_ratio')}, "
                 f"leaf x{ic.get('Sx3.0_pre', {}).get('leaf_dev_ratio')}, transfer-map x{ic.get('Sx3.0_pre', {}).get('leaf_Arel_ratio')}. "
                 "Leaf normalisation caps the lever: x0.1 shrinks the unit-leaf offset only ~2.3x.")
    runs = c.get("runs", {})
    base_final = {}
    for r, row in runs.items():
        for w, e in row["mem_name"].items():
            base_final[w] = e["base"]["final_bits"]
    robust = [w for w, v in base_final.items() if v is not None and v >= ROBUST]
    ctrl = [r for r in runs if not runs[r].get("target") or runs[r]["target"] == "z"]
    floor = {}
    for r in ctrl:
        row = runs[r]
        ls = [abs(v["shift"]["shift_dex"]) for v in row["local"].values() if v["shift"]]
        ms = [abs(row["mem_name"][w]["shift_late"]["shift_dex"]) for w in robust if w in row["mem_name"] and row["mem_name"][w]["shift_late"]]
        cs = [abs(e["shift_late"]["shift_dex"]) for e in row["mem_cap"].values() if e["shift_late"]]
        floor[r] = (max(ls) if ls else None, max(ms) if ms else None, max(cs) if cs else None)
        n.append(f"[{r}] (control) |shift| max: local quanta {_f(floor[r][0], 3)} dex; late memory growth of the robust names "
                 f"({'/'.join(sorted(robust))}, base final >= {ROBUST} bits) {_f(floor[r][1], 3)} dex; per-capital memory {_f(floor[r][2], 3)} dex; "
                 f"Tim onset {_f(row['mem_name']['Tim']['base']['t0.05_sus'], 'k')} -> {_f(row['mem_name']['Tim']['run']['t0.05_sus'], 'k')}.")
    for r, row in runs.items():
        tx = row.get("target")
        if not tx or tx == "z":
            continue
        L = row["local"]
        if tx in L:
            ld = L[tx]
            oth = [v["shift"]["shift_dex"] for k, v in L.items() if k != tx and v["shift"]]
            n.append(f"[{r}] PREREQUISITE: {tx} local quantum t10/t50 {_f(ld['base']['t10'], 'k')}/{_f(ld['base']['t50'], 'k')} -> "
                     f"{_f(ld['run']['t10'], 'k')}/{_f(ld['run']['t50'], 'k')} (t50 {_f(ld['delay_dex']['t50'], '+')} dex, whole-curve shift "
                     f"{_f((ld['shift'] or {}).get('shift_dex'), '+')} dex; other capitals {_f(min(oth), '+')}..{_f(max(oth), '+')}).")
        mn, mc = row["mem_name"], row["mem_cap"]
        tn = [w for w in mn if w[0] == tx]
        parts = [f"{w}: onset {_f(mn[w]['base']['t0.05_sus'], 'k')}->{_f(mn[w]['run']['t0.05_sus'], 'k')}, late-growth shift "
                 f"{_f((mn[w]['shift_late'] or {}).get('shift_dex'), '+')} dex (amp x{(mn[w]['shift_late'] or {}).get('amp')})" for w in tn]
        if tx in mc:
            e = mc[tx]
            parts.append(f"all {tx}-names: onset {_f(e['base']['t0.05_sus'], 'k')}->{_f(e['run']['t0.05_sus'], 'k')}, late shift "
                         f"{_f((e['shift_late'] or {}).get('shift_dex'), '+')} dex")
        n.append(f"[{r}] DEPENDENT: " + "; ".join(parts))
        sl = row.get("selectivity_late", {})
        oth_r = {w: v for w, v in sl.get("others", {}).items() if w in robust}
        n.append(f"[{r}] selectivity: other robust names' late shifts median {_f(float(np.median(list(oth_r.values()))) if oth_r else None, '+')} dex, "
                 f"max |.| {_f(max(abs(v) for v in oth_r.values()) if oth_r else None, 3)} ("
                 + ", ".join(f"{w} {v:+.2f}" for w, v in sorted(oth_r.items())) + ").")
        tr = row.get("transfer")
        if tr:
            n.append(f"[{r}] transfer: " + "; ".join(
                f"{w}: memory onset delay {_f(v['mem_delay_steps'], 'k')} steps vs local-quantum delay {_f(v['local_delay_steps'], 'k')}; "
                f"time the run's {tx} local info / {tx} leaf offset reach the base's value at the base onset {_f(mn[w].get('t_match_local'), 'k')} / "
                f"{_f(mn[w].get('t_match_leafdev'), 'k')} vs actual onset {_f(mn[w]['run']['t0.05_sus'], 'k')}; prerequisite dose to onset (run/base): "
                f"local info x{mn[w]['dose_local']['ratio']}, leaf offset x{mn[w]['dose_leafdev']['ratio']}, leaf offset^2 "
                f"x{mn[w]['dose_leafdev2']['ratio']}" for w, v in tr.items()))
    return n


def assemble():
    obs = json.load(open(os.path.join(CACHE, "observe.json")))
    cau = json.load(open(os.path.join(CACHE, "causal.json"))) if os.path.exists(os.path.join(CACHE, "causal.json")) else {}
    ic = json.load(open(os.path.join(CACHE, "initcheck.json"))) if os.path.exists(os.path.join(CACHE, "initcheck.json")) else {}
    status = {}
    for nm, _, _ in STEER:
        d = os.path.join(RESULTS, nm)
        status[nm] = "done" if os.path.exists(os.path.join(d, "result.json")) else ("running" if os.path.isdir(d) else "queued")
    out = dict(_notes=notes_observe(obs) + notes_causal(cau, ic) + notes_verdict(cau) + MANUAL_NOTES,
               definitions=__doc__, steering_runs=status, init_check=ic, observational=obs, causal=cau)
    json.dump(out, open(OUT, "w"), indent=1)
    log("->", OUT)


def notes_verdict(c):
    runs = c.get("runs", {})
    st = [r for r in ("r3_d_S0.1", "r3_d_S3", "r3_d_T0.1") if r in runs]
    if not st:
        return []
    loc, mem, oth = [], [], []
    for r in st:
        row, tx = runs[r], runs[r]["target"]
        loc.append(f"{r[5:]} {row['local'][tx]['shift']['shift_dex']:+.2f}")
        mem.append(f"{r[5:]} {row['mem_cap'][tx]['shift_late']['shift_dex']:+.2f}")
        robust = [w for w, e in row["mem_name"].items() if e["base"]["final_bits"] >= ROBUST and w[0] != tx and e["shift_late"]]
        if robust:
            ws = sorted(robust, key=lambda w: -abs(row["mem_name"][w]["shift_late"]["shift_dex"]))
            oth.append(f"{r[5:]}: max {ws[0]} {row['mem_name'][ws[0]]['shift_late']['shift_dex']:+.2f}"
                       + (f", next {ws[1]} {row['mem_name'][ws[1]]['shift_late']['shift_dex']:+.2f}" if len(ws) > 1 else ""))
    ctrl = {r: max(abs(v["shift"]["shift_dex"]) for v in runs[r]["local"].values() if v["shift"]) for r in ("r3_d_z0.1", "r3_d_base_rerun") if r in runs}
    ctm = {r: max(abs(e["shift_late"]["shift_dex"]) for e in runs[r]["mem_cap"].values() if e["shift_late"]) for r in ctrl}
    n = [f"[verdict] init steering moves the DEPENDENT without its putative PREREQUISITE: the steered capital's local quantum shifts "
         f"{', '.join(loc)} dex (whole curve) while its names' late memory growth shifts {', '.join(mem)} dex (all names of that "
         f"capital; other robust names {'; '.join(oth)}); paired noise: local {', '.join(f'{r[5:]} {v:.2f}' for r, v in ctrl.items())}, "
         f"memory {', '.join(f'{r[5:]} {v:.2f}' for r, v in ctm.items())} dex. Memory timing is set by the capital's own embedding row, "
         "not by when its local quantum forms -> the 'memory only after the local quantum' regularity is ORDERING (all local quanta "
         "finish within ~0.1 dex at 10-13k, before any sustained memory), not a dependency on the local quantum."]
    if "r3_d_T0.1" in runs:
        tim = runs["r3_d_T0.1"]["mem_name"]["Tim"]
        n.append(f"[verdict] the sharp Tim step (base {_f(tim['base']['t0.05_sus'], 'k')}) is unmoved by T x0.1 ({_f(tim['run']['t0.05_sus'], 'k')}) and by "
                 "every other run; T x0.1 removes the early 'earlier T hurts' dip (-0.63 bits at 10k) and ADVANCES the late T-name growth, "
                 "S x0.1 removes the S dip but DELAYS the late S-name growth, S x3 advances it: sign not monotone in the row scale across capitals.")
    if "r3_d_S0.1" in runs and "r3_d_S3" in runs:
        d = {r: {w: runs[r]["mem_name"][w]["dose_leafdev2"]["ratio"] for w in ("Sue", "Spot")} for r in ("r3_d_S0.1", "r3_d_S3")}
        n.append("[mechanism] growth-rate ∝ prerequisite test (prerequisite dose int a dt to the 0.05-bit onset, run/base; 1 = consistent): "
                 f"with a = S local information the dose ratios are far from 1 (S x0.1 Sue/Spot x{runs['r3_d_S0.1']['mem_name']['Sue']['dose_local']['ratio']}/"
                 f"x{runs['r3_d_S0.1']['mem_name']['Spot']['dose_local']['ratio']}); with a = (S leaf offset)^2 (the row enters the copy twice: write + gate) "
                 f"S x3 gives Sue/Spot x{d['r3_d_S3']['Sue']}/x{d['r3_d_S3']['Spot']} (consistent) but S x0.1 needs x{d['r3_d_S0.1']['Sue']}/x{d['r3_d_S0.1']['Spot']}: "
                 "the delay exceeds what a multiplicative gradient on the (recovering) row offset predicts.")
    return n


MANUAL_NOTES = [
    "[seed] second baseline seed (r3_d_base_s1, other init + data order): local quanta shift up to 0.18 dex (T -0.13, S -0.09), Tim onset "
    "15.1k -> 12.9k, late memory growth of the robust names/capitals by up to 0.6-0.9 dex (S +0.26, T -0.60): late-memory timing is "
    "as seed-sensitive as the steering effects, so the steering evidence rests on the PAIRED design (shared init otherwise and data "
    "order; paired noise 0.01-0.06 dex) and on selectivity (only the steered capital's names move).",
    "[precedence in the new runs] sustained 0.05-bit memory onsets still follow the capital's local t50 in every steered/seed run "
    "(min t_mem/t_local50 1.35-1.54) except Fin (F-name, final ~0.2-0.3 bits) whose effect from the first-quanta transient persists "
    "in T x0.1 and z x0.1 (ratio 0.74-0.75).",
    "[caveats] (1) the theory's lever did not move the putative prerequisite: x0.1 / x3 on a capital's row shifts its local quantum by "
    "<= 0.07 dex (the local quanta are one collective first-quanta escape; the S row's byte-specific transfer-map size is back at the "
    "baseline value by ~12k), so 'prerequisite delayed -> dependent delayed' could not be tested directly - only that the dependent moves "
    "without it; (2) the row steers both the write (earlier capital) and the gate (final capital) of the memory, i.e. it is a common "
    "input of both features, not an intervention on the local quantum alone; (3) threshold onsets are fragile for names with plateaus "
    "(Sam: sustained 0.05-bit onset 17k -> 162k under S x0.1 from one dip at 100k, while its late-growth shift is -0.10 dex), so curve "
    "shifts are the primary delay measure; (4) one seed per arm; paired runs share init and data order, so they are far below seed noise."]


def main():
    cmd = sys.argv[1]
    if cmd == "cfgs":
        if "--names" in sys.argv:
            print(" ".join(nm for nm, _, _ in STEER))
        elif "--one" in sys.argv:
            print(json.dumps(cfg_of(sys.argv[sys.argv.index("--one") + 1])))
        return
    if cmd == "prep":
        prep()
    elif cmd == "sweep":
        sweep(sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    elif cmd == "observe":
        o, _ = observe()
        os.makedirs(os.path.join(CACHE), exist_ok=True)
        json.dump(o, open(os.path.join(CACHE, "observe.json"), "w"), indent=1)
        log("observe -> _dyn/depend/observe.json")
    elif cmd == "causal":
        runs = sys.argv[2].split(",") if len(sys.argv) > 2 else \
            [nm for nm, _, _ in STEER if os.path.exists(os.path.join(RESULTS, nm, "result.json"))]
        o = causal(runs)
        json.dump(o, open(os.path.join(CACHE, "causal.json"), "w"), indent=1)
        log("causal -> _dyn/depend/causal.json")
    elif cmd == "initcheck":
        initcheck()
    elif cmd == "assemble":
        assemble()
    elif cmd == "sweep_worker":
        sweep_worker(sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]))


if __name__ == "__main__":
    main()
