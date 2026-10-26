"""Phase L of report3/SLOW_PLAN.md: the incremental simplification ladder. One fixed checklist (C0-C5 + side items), measured with
the SAME code at every rung, on each run's OWN data law (TinyStories windows, teacher samples, class-mapped teacher samples, or an
enumerated window law).

CPU jobs (single-threaded; LADDER_CORE=c pins the process to core c before numpy/jax are imported):
python report3/ladder.py prep SRC                 data source SRC: pool (8M windows), probe windows (+ exact teacher log-probs when
                                                  the law is known), matched windows for the non-local gains, reset pairs
python report3/ladder.py profile SRC              teacher precondition: dependency-vs-lag profile of the data law
python report3/ladder.py ckpts RUN NW WK          per-checkpoint metrics (worker WK of NW) -> _dyn/ladder/m/RUN/s<step>.npz
python report3/ladder.py teacher SRC              the same per-checkpoint metrics on the (byte-level) teacher itself
python report3/ladder.py d3 RUN                   C4: D3 coherent-step detector (paramquanta) on the late trajectory + injections
python report3/ladder.py measure RUN [EPS_TWIN]   C0-C5 + side items -> _dyn/ladder/rung_RUN.json
python report3/ladder.py assemble                 -> report3/data/ladder.json
GPU (LADDER_GPU=1, lock-free measurement job): prep (teacher sampling) and ckpts run unchanged on the GPU.

SOURCES (SRC keys). 'TS_n16': TinyStories (pool = 8M random train windows, probes = random val windows). '<T>_n<n>' : teacher
parameter file <T>.npz (report3/data/_dyn/ladder/teachers or stuteach/teachers): x_1 ~ TinyStories unigram, then the teacher's
conditionals (models.mpslm_sample, = train.py teacher_task); suffix '_m<m>' = controlled-memory teacher; '_c<name>' = the byte
samples mapped to classes by _dyn/ladder/classmaps/<name>.npz (train.py teacher_classes). A run's source is read from its cfg.

PER-CHECKPOINT METRICS (all in bits; last position = the full n-symbol context):
  ce_pos[t]    CE by position on 4,000 probe windows; kl_pos[t] = KL(teacher || model) by position when the law is known exactly.
  bits_ctx     -log2 q(y | context) on 3,000 probe contexts (last position): the per-context units of the side item.
  gain[k]      non-local gain from context older than k symbols (nonlocal.py's gain_mix_k): bits of the mixture of the model over
               R = 16 pool windows whose last k symbols equal the context's, minus the model's bits; 3,000 contexts. Computed on a
               ~48-point log grid of checkpoints. Contexts with no match use themselves (gain 0); coverage is recorded.
  lyap_s       top-3 Lyapunov exponents of h <- h M_x along a stream of 1,000 concatenated probe windows (tied models; as slow.py);
  lyap_w       finite-window exponents inside the probe windows (burn-in 4 symbols; tied and untied). Memory length l = 1/(l1-l2).
  sv_*         singular values of A's out-state unfolding, centred B and centred embedding.
  reset        per-step log shrink of the centred log-prob difference after a one-symbol change, attributed to the symbol consumed
               (sums and counts per symbol); reset_s = mean over other symbols - mean over s (dyn_measure's reset, all-symbol version).
"""
import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
if os.environ.get("LADDER_GPU") == "1":
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
else:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["JAX_PLATFORMS"] = "cpu"
if os.environ.get("LADDER_CORE") and hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {int(os.environ["LADDER_CORE"])})
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_dyn", "ladder")
TEACH_DIRS = [os.path.join(CACHE, "teachers"), os.path.join(HERE, "data", "_dyn", "stuteach", "teachers")]
CMAPS = os.path.join(CACHE, "classmaps")
OUT = os.path.join(HERE, "data", "ladder.json")
LN2 = np.log(2.0)
KEYS = ("A", "B", "emb", "h0")
NPOOL, NPROBE, NCTX, NG, NRES, R = 8_000_000, 4000, 3000, 3000, 2000, 16
CHUNK = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(o, fn):
    tmp = fn + f".tmp{os.getpid()}"
    json.dump(o, open(tmp, "w"), default=_jdef)
    os.replace(tmp, fn)


def _jdef(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    return str(o)


def lsm(Z):
    Z = Z - Z.max(-1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(-1, keepdims=True))


# ============================================================================ runs and sources
def run_cfg(run):
    d = os.path.join(RESULTS, run)
    for f in ("result.json", "run_cfg.json"):
        fn = os.path.join(d, f)
        if os.path.exists(fn):
            c = json.load(open(fn))
            return c.get("cfg", c)
    raise FileNotFoundError(run)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def teacher_file(name):
    for d in TEACH_DIRS:
        fn = os.path.join(d, f"{name}.npz")
        if os.path.exists(fn):
            return fn
    raise FileNotFoundError(name)


def src_of_cfg(cfg):
    n = int(cfg.get("n", 16))
    if cfg.get("enum_dist"):
        return f"E{os.path.basename(cfg['enum_dist'])[:-4]}_n{n}"
    if cfg.get("corpus"):  # reset ladder (2026-10-26): data/corpora/<corpus>.npz; '_' -> '-' so the src key stays '_'-separated
        return f"C{cfg['corpus'].replace('_', '-')}_n{n}"
    if not cfg.get("teacher"):
        return f"TS_n{n}"
    key = os.path.basename(cfg["teacher"])[:-4]
    if cfg.get("teacher_markov"):
        key += f"_m{int(cfg['teacher_markov'])}"
    if cfg.get("teacher_temp", 1.0) != 1.0:
        key += f"_t{cfg['teacher_temp']}"
    if cfg.get("teacher_classes"):
        key += "_c" + os.path.basename(cfg["teacher_classes"])[:-4]
    return f"{key}_n{n}"


def parse_src(src):
    """'A64_n16', 'T1_m4_n16', 'A16_cK4f_n8', 'TS_n16', 'E<name>_n8' -> dict."""
    parts = src.split("_")
    n = int(parts[-1][1:])
    s = dict(key=src, n=n, teacher=None, markov=None, temp=1.0, classes=None, enum=None)
    if parts[0] == "TS":
        s["kind"] = "TS"
    elif parts[0].startswith("C"):
        s["kind"] = "corpus"
        s["corpus"] = parts[0][1:].replace("-", "_")
    elif parts[0].startswith("E"):
        s["kind"] = "enum"
        s["enum"] = os.path.join(CACHE, "enum", f"{'_'.join(parts[:-1])[1:]}.npz")
    else:
        s["kind"] = "teacher"
        s["teacher"] = parts[0]
        for p in parts[1:-1]:
            if p.startswith("m"):
                s["markov"] = int(p[1:])
            elif p.startswith("t"):
                s["temp"] = float(p[1:])
            elif p.startswith("c"):
                s["classes"] = p[1:]
    return s


def ts_meta():
    import data as D
    arrs, meta = D.load_text()
    V = len(meta["vocab"])
    return arrs, meta, V


def class_map(name):
    return np.asarray(np.load(os.path.join(CMAPS, f"{name}.npz"))["map"], np.int64)


def src_V(S):
    if S["classes"]:
        return int(class_map(S["classes"]).max()) + 1
    if S["kind"] == "enum":
        return int(np.load(S["enum"])["V"])
    return 73


def space_symbol(S):
    _, meta, _ = ts_meta()
    sp = meta["vocab"].index(" ")
    if S["classes"]:
        return int(class_map(S["classes"])[sp])
    if S["kind"] == "enum":
        z = np.load(S["enum"])
        return int(z["space"]) if "space" in z.files else -1
    return sp


# ============================================================================ sampling
class TeacherSampler:
    def __init__(self, S, bs=8192, with_lp=False):
        import jax
        import jax.numpy as jnp
        import models as M
        self.jax = jax
        z = np.load(teacher_file(S["teacher"]))
        self.p = {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(KEYS)}
        arrs, meta, V = ts_meta()
        uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
        x1l = jnp.asarray(np.where(uni > 0, np.log(np.maximum(uni, 1e-300)), -1e9), jnp.float32)
        n, mk, temp = S["n"], S["markov"], S["temp"]
        self.bs = bs
        self.with_lp = with_lp and not S["classes"]
        lp = self.with_lp
        if mk:
            self.f = jax.jit(lambda k: M.mpslm_sample_markov(self.p, k, bs, n, x1l, mk, temp, return_lp=lp))
        else:
            self.f = jax.jit(lambda k: M.mpslm_sample(self.p, k, bs, n, x1l, temp, return_lp=lp))
        self.cmap = class_map(S["classes"]) if S["classes"] else None

    def draw(self, N, seed):
        W, L = [], []
        key = self.jax.random.PRNGKey(seed)
        for i in range(0, N, self.bs):
            key, k = self.jax.random.split(key)
            out = self.f(k)
            if self.with_lp:
                W.append(np.asarray(out[0], np.uint8))
                L.append(np.asarray(out[1], np.float32))
            else:
                W.append(np.asarray(out, np.uint8))
        W = np.concatenate(W)[:N]
        if self.cmap is not None:
            W = self.cmap[W].astype(np.uint8)
        return W, (np.concatenate(L)[:N] if self.with_lp else None)


def enum_law(S):
    """Enumerated window law: npz with P [V^(n+1)] (window probabilities, oldest symbol most significant) and V."""
    z = np.load(S["enum"])
    return np.asarray(z["P"], np.float64), int(z["V"])


def enum_draw(S, N, seed, with_lp=False):
    P, V = enum_law(S)
    n = S["n"]
    rng = np.random.default_rng(seed)
    idx = np.minimum(np.searchsorted(np.cumsum(P) / P.sum(), rng.random(N)), len(P) - 1)
    W = np.array(np.unravel_index(idx, (V,) * (n + 1))).T.astype(np.uint8)
    LP = None
    if with_lp:
        LP = np.zeros((N, n, V), np.float32)
        for t in range(1, n + 1):  # law of x_{t+1} given x_1..x_t: prefix marginal of length t+1
            Pm = P.reshape(V ** (t + 1), -1).sum(1).reshape(V ** t, V)
            Pm = Pm / np.maximum(Pm.sum(1, keepdims=True), 1e-300)
            c = np.ravel_multi_index(W[:, :t].T.astype(np.int64), (V,) * t)
            LP[:, t - 1] = np.log(np.maximum(Pm[c], 1e-300))
    return W, LP


def draw_windows(S, N, seed, with_lp=False):
    if S["kind"] in ("TS", "corpus"):
        if S["kind"] == "TS":
            arrs, _, _ = ts_meta()
        else:
            arrs = np.load(os.path.join(ROOT, "data", "corpora", S["corpus"] + ".npz"))
        a = arrs["train"] if seed < 500 else arrs["val"]
        rng = np.random.default_rng(seed)
        pos = rng.integers(0, len(a) - S["n"] - 1, N)
        return a[pos[:, None] + np.arange(S["n"] + 1)].astype(np.uint8), None
    if S["kind"] == "enum":
        return enum_draw(S, N, seed, with_lp)
    return TeacherSampler(S, with_lp=with_lp).draw(N, seed)


# ============================================================================ prep (per source)
def KS_of(n, V):
    ks = [k for k in (1, 2, 3, 4, 6, 8, 12) if k < n]
    return [k for k in ks if V ** k < 2 ** 62]


def src_dir(src):
    d = os.path.join(CACHE, "src", src)
    os.makedirs(d, exist_ok=True)
    return d


def prep(src):
    S = parse_src(src)
    d = src_dir(src)
    n, V = S["n"], src_V(S)
    fp = os.path.join(d, "probe.npz")
    if not os.path.exists(fp):
        t0 = time.time()
        W, LP = draw_windows(S, NPROBE + NCTX + NRES, seed=777 if S["kind"] != "TS" else 777, with_lp=True)
        log(src, "probe", W.shape, f"{time.time() - t0:.0f}s")
        out = dict(W=W)
        if LP is not None:
            out["LP"] = LP.astype(np.float32)
        np.savez(fp, **out)
    fpool = os.path.join(d, "pool.npy")
    if not os.path.exists(fpool):
        t0 = time.time()
        P, _ = draw_windows(S, NPOOL, seed=77 if S["kind"] in ("TS", "corpus") else 4242, with_lp=False)
        np.save(fpool, P)
        log(src, "pool", P.shape, f"{time.time() - t0:.0f}s")
    fm = os.path.join(d, "matched.npz")
    keep = None
    if os.path.exists(fm):
        z = dict(np.load(fm))
        if z["M"].shape[0] != NG:  # NG changed: redo the matched sets, keep the reset pairs already in use
            keep = {k: z[k] for k in ("Wr", "Wr2", "jj", "uni")}
            os.remove(fm)
    if not os.path.exists(fm):
        pool = np.load(fpool, mmap_mode="r")
        W = np.load(fp)["W"]
        X = W[NPROBE:NPROBE + NG, :n].astype(np.int64)
        KS = KS_of(n, V)
        rng = np.random.default_rng(7)
        Mt = np.zeros((NG, len(KS), R, n), np.uint8)
        nm = np.zeros((NG, len(KS)), np.int64)
        Pk = np.asarray(pool[:, :n], np.int64)
        for j, k in enumerate(KS):
            code = np.zeros(len(Pk), np.uint64)
            cq = np.zeros(NG, np.uint64)
            for i in range(n - k, n):
                code = code * np.uint64(V) + Pk[:, i].astype(np.uint64)
                cq = cq * np.uint64(V) + X[:, i].astype(np.uint64)
            o = np.argsort(code, kind="stable")
            sc = code[o]
            lo, hi = np.searchsorted(sc, cq, "left"), np.searchsorted(sc, cq, "right")
            for c in range(NG):
                m = hi[c] - lo[c]
                nm[c, j] = m
                if m == 0:
                    Mt[c, j] = X[c]
                else:
                    sel = o[lo[c] + (rng.choice(m, R, replace=False) if m >= R else rng.choice(m, R, replace=True))]
                    Mt[c, j] = Pk[sel]
            assert (Mt[:, j, :, n - k:] == X[:, None, n - k:]).all()
            log(src, "matched k", k, "median matches", int(np.median(nm[:, j])), "frac >= R", float(np.mean(nm[:, j] >= R)))
        # reset pairs: one symbol changed at j in [1, n-6], replacement drawn from the pool marginal (!= original)
        Wr = W[NPROBE + NCTX:NPROBE + NCTX + NRES, :n].astype(np.int64)
        uni = np.bincount(Pk[:200000].ravel(), minlength=V).astype(np.float64)
        uni /= uni.sum()
        jj = rng.integers(1, n - 5, NRES)
        rep = Wr.copy()
        for i in range(NRES):
            pr = uni.copy()
            pr[Wr[i, jj[i]]] = 0
            rep[i, jj[i]] = rng.choice(V, p=pr / pr.sum())
        rst = dict(Wr=Wr.astype(np.uint8), Wr2=rep.astype(np.uint8), jj=jj, uni=uni) if keep is None else keep
        np.savez(fm, M=Mt, nmatch=nm, KS=np.array(KS), **rst)
        log(src, "matched done")


LAW_FOR_SRC = {"A16_cA16K4_n8": "A16K4w8", "T2_cA16K4_n8": "T2K4w8"}  # class-level teacher sources whose window law has an enumerated (2e9-sample) estimate


def law_of(src):
    """Explicit window law for exact (population) metrics: enum sources, or a registered estimate of a class-level teacher's law."""
    S = parse_src(src)
    fn = S["enum"] if S["kind"] == "enum" else (os.path.join(CACHE, "enum", LAW_FOR_SRC[src] + ".npz") if src in LAW_FOR_SRC else None)
    if not fn or not os.path.exists(fn):
        return None
    z = np.load(fn)
    P, V, n = np.asarray(z["P"], np.float64), int(z["V"]), S["n"]
    P = P / P.sum()
    J = P.reshape(V ** n, V)  # (context, next symbol) at the last position
    Pc = J.sum(1)
    Py = J / np.maximum(Pc[:, None], 1e-300)
    keep = Pc > 0
    idx = np.where(keep)[0]
    X = np.array(np.unravel_index(idx, (V,) * n)).T.astype(np.uint8)
    return dict(X=X, Pc=Pc[keep], Py=Py[keep], cidx=idx, V=V, n=n)


def load_src(src):
    d = src_dir(src)
    z = dict(np.load(os.path.join(d, "probe.npz")))
    z.update(dict(np.load(os.path.join(d, "matched.npz"))))
    L = law_of(src)
    if L is not None:
        z["law"] = L
    return z


def law_metrics(pj, model, L, V):
    """Exact last-position quantities under the explicit law: excess loss KL(P || q) and the non-local gain from context older than
    k (q's mixture over the older symbols weighted by P given the last k), k = 1..n-1 (bits)."""
    n = L["n"]
    lq = model.lp_last(pj, L["X"], V)
    Pc, Py = L["Pc"], L["Py"]
    lpy = np.log(np.maximum(Py, 1e-300))
    kl = float(np.sum(Pc[:, None] * Py * np.where(Py > 0, lpy - lq, 0)) / LN2)
    q = np.exp(lq)
    g = np.zeros(n - 1)
    for k in range(1, n):
        gid = L["cidx"] % (V ** k)
        w = np.bincount(gid, weights=Pc, minlength=V ** k)
        qk = np.stack([np.bincount(gid, weights=Pc * q[:, y], minlength=V ** k) for y in range(V)], 1) / np.maximum(w[:, None], 1e-300)
        g[k - 1] = float(np.sum(Pc[:, None] * Py * (lq - np.log(np.maximum(qk[gid], 1e-300)))) / LN2)
    return {"kl_x_last": np.array(kl), "gain_x": g}


# ============================================================================ teacher precondition: lag profile of the data law
def profile(src):
    import stuteach as STT
    S = parse_src(src)
    n, V = S["n"], src_V(S)
    d = src_dir(src)
    pool = np.load(os.path.join(d, "pool.npy"), mmap_mode="r")
    Wp = np.asarray(pool[:4_000_000])
    pr = np.load(os.path.join(d, "probe.npz"))
    res = dict(src=src, V=V, n=n)
    res["lag_mi"] = {k: v["mi_bits"] for k, v in STT.lag_stats(Wp, V, dmax=n).items()}
    res["lag_cancorr_top"] = {k: v["cancorr_top"][0] for k, v in STT.lag_stats(Wp, V, dmax=n).items()}
    # n-gram (Witten-Bell, window-internal) bits at the last position vs context order k = 0..Kmax, on the probe windows
    Kmax = min(n - 1, 9 if V <= 16 else 7)
    ng = STT.window_ngram(Wp, V, Kmax + 1)
    full = ng.tables
    W = pr["W"][:NPROBE].astype(np.int64)
    x, y = W[:, :n], W[:, n]
    Pt = np.exp(pr["LP"][:NPROBE, -1].astype(np.float64)) if "LP" in pr.files else None
    bits, xent = [], []
    for k in range(Kmax + 1):
        ng.tables = full[:k]
        P = ng.predict(x[:, n - k:]) if k > 0 else np.tile(ng.uni, (len(y), 1))
        bits.append(float(-np.log2(P[np.arange(len(y)), y]).mean()))
        if Pt is not None:
            xent.append(float(-(Pt * np.log2(np.maximum(P, 1e-300))).sum(1).mean()))
    res["ngram_bits_last_by_order"] = bits
    res["ngram_dH_by_order"] = (np.array(bits[:-1]) - np.array(bits[1:])).tolist()  # information added by the (k+1)-th symbol back
    if Pt is not None:
        LP = pr["LP"][:NPROBE].astype(np.float64)
        H = -(np.exp(LP) * LP).sum(-1) / LN2  # exact entropies [N, n]
        res["exact_H_by_position"] = H.mean(0).tolist()
        res["exact_H_last"] = float(H[:, -1].mean())
        res["ngram_xent_last_by_order"] = xent
        res["gain_beyond_k_ngram_upper"] = (np.array(xent) - H[:, -1].mean()).tolist()  # >= true info beyond k (n-gram estimation)
        # the teacher's own (exact) position profile: info its prediction gains from symbols older than k: H(pos k) - H(pos n)
        res["exact_H_pos_minus_last"] = (H.mean(0) - H[:, -1].mean()).tolist()
    jdump(res, os.path.join(d, "profile.json"))
    log(src, "profile", "MI", {k: round(v, 4) for k, v in res["lag_mi"].items() if int(k) in (1, 2, 4, 8, 12, 15)})
    return res


# ============================================================================ per-checkpoint metrics
def to_lp(Z, kind, V):
    Z = np.asarray(Z, np.float64)
    if kind == "ce":
        return lsm(Z)
    P = np.clip(Z, 0, None)
    s = P.sum(-1, keepdims=True)
    P = np.where(s > 0, P / np.where(s > 0, s, 1), 1.0 / V)
    return np.log(0.999 * P + 0.001 / V)


def load_params(run, step):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    return {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}


def transfer(p, untied=False):
    """M_x = sum_j leaf_j(x) A[:, j, :] with the normalised leaf [1, e(x)] / |.| (h <- h M_x); untied: per position [T, V, chi, chi]."""
    if untied:
        return np.stack([transfer({"A": p["A"][t], "emb": p["emb"][t]}) for t in range(p["A"].shape[0])])
    L = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return np.einsum("xj,ijk->xik", L, p["A"])


def lyap_stream(Ms, seq, k=3, burn=200):
    chi = Ms.shape[1]
    k = min(k, chi)
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((chi, k)))[0]
    acc = np.zeros(k)
    for i, x in enumerate(seq):
        Q, Rr = np.linalg.qr(Ms[x].T @ Q)
        if i >= burn:
            acc += np.log(np.abs(np.diag(Rr)) + 1e-300)
    return acc / (len(seq) - burn)


def _bqr(Z):
    """batched modified Gram-Schmidt: Z [N, chi, k] -> (Q, |diag R| [N, k]) (the system numpy has no stacked qr)."""
    Q = np.empty_like(Z)
    d = np.empty(Z.shape[::2])
    for i in range(Z.shape[2]):
        v = Z[:, :, i].copy()
        for j in range(i):
            v -= np.einsum("nc,nc->n", Q[:, :, j], v)[:, None] * Q[:, :, j]
        d[:, i] = np.linalg.norm(v, axis=1)
        Q[:, :, i] = v / np.maximum(d[:, i], 1e-300)[:, None]
    return Q, d


def lyap_win(Ms, W, untied=False, k=3, burn=4):
    """Finite-time exponents inside windows (vectorised over windows), averaged over positions >= burn."""
    N, n = W.shape
    chi = Ms.shape[-1]
    k = min(k, chi)
    Q = np.broadcast_to(np.linalg.qr(np.random.default_rng(0).standard_normal((chi, k)))[0], (N, chi, k)).copy()
    acc = np.zeros(k)
    for t in range(n):
        Mx = (Ms[t] if untied else Ms)[W[:, t]]  # [N, chi, chi]
        Q, dR = _bqr(np.einsum("nij,nik->njk", Mx, Q))
        if t >= burn:
            acc += np.log(dR + 1e-300).sum(0)
    return acc / (N * (n - burn))


class Model:
    def __init__(self, cfg):
        import jax
        import jax.numpy as jnp
        import models as M
        self.jnp = jnp
        self.untied = cfg.get("model") == "mpslm_untied"
        self.kind = "ce" if cfg.get("loss", "mse") in ("ce", "brier_sm") else "mse"
        ap = M.mpslm_untied_apply if self.untied else M.mpslm_apply
        self.f_all = jax.jit(lambda p, x: ap(p, x))
        self.f_last = jax.jit(lambda p, x: ap(p, x, all_positions=False))

    def _run(self, f, pj, X):
        out = []
        for i in range(0, len(X), CHUNK):
            xb = X[i:i + CHUNK]
            m = len(xb)
            if m < CHUNK:
                xb = np.concatenate([xb, np.zeros((CHUNK - m, xb.shape[1]), xb.dtype)])
            out.append(np.asarray(f(pj, self.jnp.asarray(xb.astype(np.int32))))[:m])
        return np.concatenate(out)

    def lp_all(self, pj, X, V):
        return to_lp(self._run(self.f_all, pj, X), self.kind, V)

    def lp_last(self, pj, X, V):
        return to_lp(self._run(self.f_last, pj, X), self.kind, V)


def gain_grid(steps, npts=48, t0=1000):
    st = np.array([s for s in steps if s >= t0])
    if not len(st):
        return set()
    g = np.exp(np.linspace(np.log(st[0]), np.log(st[-1]), npts))
    return {int(st[np.argmin(np.abs(np.log(st) - np.log(x)))]) for x in g} | {int(st[-1])}


def metrics_of(p, model, D, n, V, with_gain=True):
    jnp = model.jnp
    pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
    W = D["W"]
    out = {}
    X = W[:NPROBE, :n]
    lq = model.lp_all(pj, X, V)  # [N, n, V]
    nxt = W[:NPROBE, 1:n + 1].astype(np.int64)
    out["ce_pos"] = (-np.take_along_axis(lq, nxt[..., None], -1)[..., 0].mean(0) / LN2).astype(np.float32)
    if "LP" in D:
        lp = D["LP"][:NPROBE].astype(np.float64)
        out["kl_pos"] = ((np.exp(lp) * (lp - lq)).sum(-1).mean(0) / LN2).astype(np.float32)
    # per-context bits (last position)
    C = W[NPROBE:NPROBE + NCTX]
    lc = model.lp_last(pj, C[:, :n], V)
    yc = C[:, n].astype(np.int64)
    bits = -lc[np.arange(NCTX), yc] / LN2
    out["bits_ctx"] = bits.astype(np.float32)
    if "LP" in D:
        lpc = D["LP"][NPROBE:NPROBE + NCTX, -1].astype(np.float64)
        out["kl_ctx"] = ((np.exp(lpc) * (lpc - lc)).sum(-1) / LN2).astype(np.float32)
    if with_gain:
        out.update(gains_of(p, model, D, n, V, pj=pj, bits=bits))
    if "law" in D:
        out.update(law_metrics(pj, model, D["law"], V))
    return _rest_metrics(p, model, D, n, V, pj, out)


def gains_of(p, model, D, n, V, pj=None, bits=None):
    jnp = model.jnp
    pj = pj or {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
    C = D["W"][NPROBE:NPROBE + NG]
    yc = C[:, n].astype(np.int64)
    if bits is None:
        bits = -model.lp_last(pj, C[:, :n], V)[np.arange(NG), yc] / LN2
    out = {}
    if True:
        Mt, KS = D["M"], D["KS"]
        g = np.zeros(len(KS))
        for j in range(len(KS)):
            Xm = Mt[:, j].reshape(-1, n)
            lm = model.lp_last(pj, Xm, V).reshape(NG, R, V)
            mx = lm.max(1, keepdims=True)
            mix = np.log(np.exp(lm - mx).mean(1)) + mx[:, 0]  # log of the mixture mean_r q_r(.), per symbol (already normalised)
            g[j] = float(np.mean(-mix[np.arange(NG), yc[:NG]] / LN2 - bits[:NG]))
        out["gain"] = g.astype(np.float32)
        out["gain_ng"] = np.array(NG)
    return out


def _rest_metrics(p, model, D, n, V, pj, out):
    W = D["W"]
    # Lyapunov exponents
    Ms = transfer(p, model.untied)
    if not model.untied:
        out["lyap_s"] = lyap_stream(Ms, W[:1000].reshape(-1).astype(np.int64))
    out["lyap_w"] = lyap_win(Ms, W[:1000, :n].astype(np.int64), model.untied)
    # spectra (untied: last position)
    A = p["A"][-1] if model.untied else p["A"]
    B = p["B"][-1] if model.untied else p["B"]
    E = p["emb"][-1] if model.untied else p["emb"]
    sv = lambda Mm: np.linalg.svd(Mm, compute_uv=False)
    out["sv_Aout"] = sv(A.transpose(2, 0, 1).reshape(A.shape[2], -1))
    out["sv_B"] = sv(B - B.mean(1, keepdims=True))
    out["sv_E"] = sv(E - E.mean(0, keepdims=True))
    # reset: propagate a one-symbol change
    Wr, Wr2, jj = D["Wr"].astype(np.int64), D["Wr2"].astype(np.int64), D["jj"]
    l1, l2 = model.lp_all(pj, Wr, V), model.lp_all(pj, Wr2, V)
    c = lambda l_: l_ - l_.mean(-1, keepdims=True)
    dn = np.linalg.norm(c(l1) - c(l2), axis=-1) + 1e-30  # [N, n]: after consuming symbol t
    rs, rc = np.zeros(V), np.zeros(V)
    for t in range(1, n):
        m = jj < t  # the changed symbol is already behind; step t consumes x_t (0-indexed column t)
        r = np.log(dn[m, t]) - np.log(dn[m, t - 1])
        np.add.at(rs, Wr[m, t], r)
        np.add.at(rc, Wr[m, t], 1)
    out["reset_sum"], out["reset_cnt"] = rs, rc
    return out


def ckpts(run, nw=1, wk=0, steps=None):
    cfg = run_cfg(run)
    src = src_of_cfg(cfg)
    D = load_src(src)
    S = parse_src(src)
    n, V = S["n"], src_V(S)
    model = Model(cfg)
    od = os.path.join(CACHE, "m", run)
    os.makedirs(od, exist_ok=True)
    st = steps or ckpt_steps(run)
    gg = gain_grid(ckpt_steps(run))
    def stale(s):
        fn = os.path.join(od, f"s{s}.npz")
        if not os.path.exists(fn):
            return True
        z = np.load(fn)
        if "law" in D and "gain_x" not in z.files:
            return True
        if s in gg:
            return "gain_ng" not in z.files or int(z["gain_ng"]) != NG
        return False
    todo = [s for s in st if stale(s)]
    todo = sorted(todo, key=lambda s: (s not in gg, s))  # gain-grid checkpoints first, so a partial pass is already usable
    mine = todo[::-1] if wk < 0 else todo[wk::nw]  # wk = -1: a helper that walks the list from the other end
    log(run, src, "worker", wk, "of", nw, len(mine), "checkpoints")
    t0 = time.time()
    for i, s in enumerate(mine):
        fn = os.path.join(od, f"s{s}.npz")
        if not stale(s):
            continue
        try:
            p = load_params(run, s)
        except Exception as ex:  # checkpoint being written
            log("skip", s, repr(ex)[:80])
            continue
        if os.path.exists(fn):  # only the gains are stale (NG changed / exact law added): recompute them, keep the rest
            m = dict(np.load(fn))
            if s in gg and ("gain_ng" not in m or int(m["gain_ng"]) != NG):
                m.update(gains_of(p, model, D, n, V))
            if "law" in D and "gain_x" not in m:
                m.update(law_metrics({k: model.jnp.asarray(v, model.jnp.float32) for k, v in p.items()}, model, D["law"], V))
        else:
            m = metrics_of(p, model, D, n, V, with_gain=s in gg)
        np.savez(fn + ".tmp.npz", **m)
        os.replace(fn + ".tmp.npz", fn)
        if i % 10 == 0:
            log(run, wk, i, "/", len(mine), s, f"{time.time() - t0:.0f}s", "ce16", round(float(m["ce_pos"][-1]), 4),
                "gain" if "gain" in m else "", np.round(m.get("gain", []), 3))
    log(run, "worker", wk, "done")


def teacher_metrics(src):
    """The per-checkpoint metrics on the teacher itself (byte-level teachers; tied CE model)."""
    S = parse_src(src)
    if S["kind"] != "teacher" or S["classes"] or S["markov"]:
        return None
    D = load_src(src)
    n, V = S["n"], src_V(S)
    model = Model({"model": "mpslm", "loss": "ce"})
    z = np.load(teacher_file(S["teacher"]))
    p = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}
    m = metrics_of(p, model, D, n, V)
    np.savez(os.path.join(src_dir(src), "teacher_metrics.npz"), **m)
    log(src, "teacher metrics: gain", np.round(m["gain"], 4), "ell", 1 / (m["lyap_s"][0] - m["lyap_s"][1]))
    return m


def load_series(run):
    od = os.path.join(CACHE, "m", run)
    fs = sorted((int(f[1:-4]), f) for f in os.listdir(od) if f.startswith("s") and f.endswith(".npz") and ".tmp" not in f)
    rows = [(s, dict(np.load(os.path.join(od, f)))) for s, f in fs]
    out = {"steps": np.array([s for s, _ in rows], float)}
    for k in ("ce_pos", "kl_pos", "bits_ctx", "kl_ctx", "lyap_s", "lyap_w", "reset_sum", "reset_cnt", "gain_x", "kl_x_last"):
        if k in rows[0][1]:
            out[k] = np.array([r[k] for _, r in rows])
    for k in ("sv_Aout", "sv_B", "sv_E"):
        out[k] = [r[k] for _, r in rows]
    gi = [i for i, (_, r) in enumerate(rows) if "gain" in r]
    out["gain_steps"] = out["steps"][gi]
    out["gain"] = np.array([rows[i][1]["gain"] for i in gi])
    return out


# ============================================================================ C4: D3 detector with injection calibration
def d3(run, lo=25000, hi=None, nsur=20):
    import paramquanta as PQ
    cfg = run_cfg(run)
    untied = cfg.get("model") == "mpslm_untied"
    st = np.array(ckpt_steps(run))
    hi = hi or st[-1]
    st = st[(st >= lo) & (st <= hi)]
    TH = []
    for s in st:
        p = load_params(run, int(s))
        if untied:
            p = {"A": p["A"][-1], "B": p["B"][-1], "emb": p["emb"][-1], "h0": p["h0"]}
        p["B"] = p["B"] - p["B"].mean(1, keepdims=True)
        TH.append(np.concatenate([p[k].ravel() for k in KEYS]))
    TH = np.array(TH)
    PQ.SHAPES = {"A": p["A"].shape, "B": p["B"].shape, "emb": p["emb"].shape, "h0": p["h0"].shape}
    x = np.log10(st)
    bank = PQ.step_bank(x)
    rng = np.random.default_rng(0)
    X5 = np.stack([(x - x.mean()) ** k for k in range(6)], 1)

    def sm_null(Y):
        fit = X5 @ np.linalg.lstsq(X5, Y, rcond=None)[0]
        return fit + PQ.surrogate(Y - fit, rng)

    def blocks(T_):
        o, out = 0, {}
        for k in KEYS:
            m_ = int(np.prod(PQ.SHAPES[k]))
            out[k] = T_[:, o:o + m_]
            o += m_
        return out
    B0 = blocks(TH)
    grid = bank[2]
    PW = [w for w in PQ.PW_W if (grid[:, 1] == w).any()]  # widths that fit inside the window
    real, thr = {}, {}
    for k in KEYS:
        real[k] = PQ.d3_effect(bank, B0[k])[0]
        nul = np.array([PQ.d3_effect(bank, sm_null(B0[k]))[0] for _ in range(nsur)])
        thr[k] = np.zeros(len(grid))
        thr[k][:] = np.inf
        for w in PW:
            mm = grid[:, 1] == w
            thr[k][mm] = nul[:, mm].max()
    ratio = {k: {float(w): float((real[k][grid[:, 1] == w] / thr[k][grid[:, 1] == w]).max()) for w in PW} for k in KEYS}
    best = {k: (float(grid[np.argmax(real[k] / thr[k]), 0]), float(grid[np.argmax(real[k] / thr[k]), 1])) for k in KEYS}
    where = {k: {float(w): float(grid[grid[:, 1] == w][np.argmax(real[k][grid[:, 1] == w] / thr[k][grid[:, 1] == w]), 0]) for w in PW}
             for k in KEYS}
    # injections at natural sizes (paramquanta make_events 'growth' type): O-leg / B-leg singular direction x (1 + a) logistic
    inj = []
    x0s = [x0 for x0 in (np.log10(60000), np.log10(150000), np.log10(250000)) if x[0] + 0.3 < x0 < x[-1] - 0.3][:2]
    if len(x0s) < 2:  # short window: inject at its thirds
        x0s = [x[0] + (x[-1] - x[0]) / 3, x[0] + 2 * (x[-1] - x[0]) / 3]
    for x0 in x0s:
        t0 = int(np.argmin(np.abs(x - x0)))
        G = PQ.grams(PQ.unflat(TH[t0]))
        for leg, kk in (("O", min(12, PQ.SHAPES["A"][2] // 2)), ("B", min(8, PQ.SHAPES["B"][0] // 2))):
            sv_, U_ = PQ.eigh_desc(G[leg])
            kk = int(min(kk, max(0, (sv_ > 0.05 * sv_[0]).sum() - 1)))  # stay inside the active spectrum (B has rank <= V-1)
            u = U_[:, kk]
            for w in (0.1, 0.3):
                for a in (0.1, 0.25):
                    ev = dict(type="growth", leg=leg, u=u, amps=[a], x0s=[x0], w=w)
                    THi = PQ.inject(TH, x, ev)
                    Bi = blocks(THi)
                    det, rs = False, {}
                    for k in KEYS:
                        Si = PQ.d3_effect(bank, Bi[k])[0]
                        near = (np.abs(grid[:, 0] - x0) <= 0.2) & (grid[:, 1] <= max(0.3, w))
                        over = near & (Si > thr[k]) & ((real[k] <= thr[k]) | (Si >= 1.5 * real[k]))
                        rs[k] = float((Si[near] / thr[k][near]).max()) if near.any() else None
                        det |= bool(over.any())
                    inj.append(dict(leg=leg, sv_index=kk, a=a, w=w, x0=float(x0), detected=det, max_ratio=rs,
                                    dtheta_end=float(np.linalg.norm(THi[-1] - TH[-1]))))
    out = dict(window=[int(st[0]), int(st[-1])], n_ckpt=int(len(st)), real_ratio_by_width=ratio, best_filter=best, best_x0_by_width=where,
               slow_displacement=float(np.linalg.norm(TH[-1] - TH[0])), injections=inj,
               injected_detected_frac={f"w{w}": float(np.mean([e["detected"] for e in inj if e["w"] == w])) for w in (0.1, 0.3)} if inj else None)
    jdump(out, os.path.join(CACHE, f"d3_{run}.json"))
    log(run, "d3 real max ratio (w<=0.3)", max(max(v[w] for w in (0.05, 0.1, 0.2, 0.3)) for v in ratio.values()),
        "injected detected", out["injected_detected_frac"])
    return out


# ============================================================================ checklist
def _interp(st, y, t):
    st, y = np.asarray(st, float), np.asarray(y, float)
    if not len(st) or t < st[0] * 0.9 or t > st[-1] * 1.1:
        return None
    return float(np.interp(np.log(t), np.log(st), y))


def _fit(x, y):
    if len(x) < 4:
        return None, None
    c = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((np.polyval(c, x) - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)
    return float(c[0]), float(r2)


def _tq(st, y, q, final):
    """first step at which y reaches q * final (y smoothed by a 3-point running median)."""
    if final is None or final <= 0:
        return None
    ys = np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(y))])
    i = np.where(ys >= q * final)[0]
    return float(st[i[0]]) if len(i) else None


def _ell(lam):
    g = lam[:, 0] - lam[:, 1]
    return np.where(g > 1e-6, 1 / np.maximum(g, 1e-6), np.nan)


TIMES = (15e3, 30e3, 100e3, 200e3, 400e3)


def checklist(run, D=None):
    """C0-C3 + side items for one run (C4 from d3_RUN.json, C5 from a twin run in measure())."""
    cfg = run_cfg(run)
    src = src_of_cfg(cfg)
    S = parse_src(src)
    n, V = S["n"], src_V(S)
    D = D or load_src(src)
    a = load_series(run)
    st = a["steps"]
    o = dict(run=run, src=src, n=n, V=V, chi=int(cfg["chi"]), eps=cfg.get("init_scale"), seed=cfg.get("seed", 0),
             model=cfg.get("model"), loss=cfg.get("loss"), lr=cfg.get("lr"), final_step=float(st[-1]), n_ckpt=int(len(st)))
    ce = a["ce_pos"][:, n // 2:].mean(1)  # positions n/2.. (bpb_t8 analogue)
    ce_last = a["ce_pos"][:, -1]
    # ---------------- C0: early cascade
    i1 = int(np.argmin(np.abs(st - 1000)))
    plateau, final = float(ce[i1]), float(ce[-1])
    drop = plateau - final
    t_of = lambda frac: float(st[np.argmax(ce <= plateau - frac * drop)]) if (ce <= plateau - frac * drop).any() else None
    esc, t25, t75 = t_of(0.1), t_of(0.25), t_of(0.75)
    sv = a["sv_Aout"]
    s0 = float(sv[0][0])  # grown directions: singular values above twice the largest one at init (init spectra are flat)
    rank = np.array([int((s_ > 2 * s0).sum()) for s_ in sv])
    rk_final = int(rank[-1])
    first_inc = float(st[np.argmax(rank > rank[0])]) if (rank > rank[0]).any() else None
    t_rank = {f"{q}": (float(st[np.argmax(rank >= q * rk_final)]) if (rank >= q * rk_final).any() else None) for q in (0.25, 0.5, 0.9)}
    o["C0"] = dict(plateau_bits=plateau, final_bits=final, escape_step_10pct=esc, drop_t25=t25, drop_t75=t75,
                   drop_width_dex=(float(np.log10(t75 / t25)) if t25 and t75 else None),
                   plateau_len_dex=(float(np.log10(esc / 1000)) if esc else None),
                   Aout_grown_initial=int(rank[0]), Aout_grown_final=rk_final, first_rank_increment=first_inc,
                   t_rank_frac=t_rank, frac_rank_by_4x_escape=(float(rank[np.argmin(np.abs(st - 4 * esc))] / max(rk_final, 1)) if esc else None),
                   ce_at={f"{int(t / 1000)}k": _interp(st, ce, t) for t in (1e3, 5e3, 10e3) + TIMES})
    o["C0"]["present"] = bool(esc and esc >= 2000 and o["C0"]["drop_width_dex"] is not None and o["C0"]["drop_width_dex"] < 1.0)
    # ---------------- C1: memory length and long-lag gain growing ~ log t (unsaturated?)
    lam = a["lyap_s"] if "lyap_s" in a else a["lyap_w"]
    ell = _ell(lam)
    ellw = _ell(a["lyap_w"])
    late = (st >= 40e3) & np.isfinite(ell)
    s_all, r2 = _fit(np.log10(st[late]), ell[late])
    e1 = late & (st <= 130e3)
    e2 = late & (st >= 130e3)
    s1, _ = _fit(np.log10(st[e1]), ell[e1])
    s2, _ = _fit(np.log10(st[e2]), ell[e2])
    gst, G = a["gain_steps"], a["gain"]
    KS = list(D["KS"])
    cover = {int(k): float(np.mean(D["nmatch"][:, j] >= R)) for j, k in enumerate(KS)}
    o["gain_estimator"] = "sampled matched mixture (R=16, 3,000 contexts)"
    if "gain_x" in a:  # exact gains under the explicit law (all checkpoints, k = 1..n-1); the sampled ones are kept for reference
        o["gain_sampled_final_by_k"] = {int(k): float(G[-1, j]) for j, k in enumerate(KS)}
        gst, G, KS = st, a["gain_x"], list(range(1, n))
        cover = {k: 1.0 for k in KS}
        o["gain_estimator"] = "exact under the enumerated window law (last position)"
    j4 = KS.index(4)
    jL = len(KS) - 1
    gl = gst >= 40e3
    gs4, gr4 = _fit(np.log10(gst[gl]), G[gl, j4])
    g1_, _ = _fit(np.log10(gst[gl & (gst <= 130e3)]), G[gl & (gst <= 130e3), j4])
    g2_, _ = _fit(np.log10(gst[gl & (gst >= 130e3)]), G[gl & (gst >= 130e3), j4])
    T = None
    tm = os.path.join(src_dir(src), "teacher_metrics.npz")
    if os.path.exists(tm):
        T = dict(np.load(tm))
    prof = json.load(open(os.path.join(src_dir(src), "profile.json"))) if os.path.exists(os.path.join(src_dir(src), "profile.json")) else {}
    ell_T = float(1 / (T["lyap_s"][0] - T["lyap_s"][1])) if T is not None and "lyap_s" in T else None
    o["C1"] = dict(ell_at={f"{int(t / 1000)}k": _interp(st, ell, t) for t in TIMES},
                   ell_window_at={f"{int(t / 1000)}k": _interp(st, ellw, t) for t in TIMES},
                   ell_slope_per_decade_40k_end=s_all, ell_r2_log_linear=r2, ell_slope_40_130k=s1, ell_slope_130k_end=s2,
                   ell_late_over_early_slope=(s2 / s1 if s1 and s2 is not None and abs(s1) > 1e-6 else None),
                   ell_teacher=ell_T, ell_final_over_teacher=(float(ell[-1] / ell_T) if ell_T else None),
                   gain4_at={f"{int(t / 1000)}k": _interp(gst, G[:, j4], t) for t in TIMES},
                   gain_longest_k=int(KS[jL]), gain_longest_at={f"{int(t / 1000)}k": _interp(gst, G[:, jL], t) for t in TIMES},
                   gain4_slope_bits_per_decade_40k_end=gs4, gain4_r2=gr4, gain4_slope_40_130k=g1_, gain4_slope_130k_end=g2_,
                   gain4_late_over_early_slope=(g2_ / g1_ if g1_ and g2_ is not None and abs(g1_) > 1e-6 else None),
                   gain_final_by_k={int(k): float(G[-1, j]) for j, k in enumerate(KS)},
                   gain_teacher_by_k=({int(k): float(T["gain"][j]) for j, k in enumerate(D["KS"]) if np.isfinite(T["gain"][j])} if T is not None else None),
                   match_coverage_by_k=cover)
    if T is not None and 4 in list(D["KS"]):
        o["C1"]["gain4_final_over_teacher"] = float(G[-1, j4] / max(T["gain"][list(D["KS"]).index(4)], 1e-9))
    L = D.get("law")
    if L is not None:  # data-side information beyond k, exact under the law: H(y | last k) - H(y | n symbols)
        Pc, Py = L["Pc"], L["Py"]
        av = {}
        for k in range(1, n):
            gid = L["cidx"] % (V ** k)
            w = np.bincount(gid, weights=Pc, minlength=V ** k)
            pk = np.stack([np.bincount(gid, weights=Pc * Py[:, y], minlength=V ** k) for y in range(V)], 1) / np.maximum(w[:, None], 1e-300)
            av[k] = float(np.sum(Pc[:, None] * Py * np.where(Py > 0, np.log(np.maximum(Py, 1e-300)) - np.log(np.maximum(pk[gid], 1e-300)), 0)) / LN2)
        o["C1"]["data_gain_beyond_k_exact"] = av
    avail4 = (o["C1"]["data_gain_beyond_k_exact"][4] if L is not None else float(T["gain"][j4]) if T is not None else None)
    g40, gend = _interp(gst, G[:, j4], 40e3), float(np.mean(G[-3:, j4]))
    o["C1"]["gain4_end_over_40k"] = (gend / g40 if g40 and g40 > 1e-4 else None)
    o["C1"]["gain4_end_over_available"] = (gend / avail4 if avail4 else None)
    availk = (o["C1"]["data_gain_beyond_k_exact"] if L is not None else
              {int(k): float(T["gain"][j]) for j, k in enumerate(KS)} if T is not None and len(T["gain"]) == len(KS) else {})
    o["C1"]["gain_frac_of_teacher_by_k"] = {int(k): (float(np.mean(G[-3:, j])) / availk[int(k)] if availk.get(int(k)) and np.isfinite(availk[int(k)])
                                                     and availk[int(k)] > 1e-3 else None) for j, k in enumerate(KS)}
    o["C1"]["teacher_reference"] = ("exact law" if L is not None else (str(T["kind"]) if T is not None and "kind" in T else
                                    "byte teacher (same estimator)") if T is not None else None)
    sat = o["C1"]["ell_late_over_early_slope"]
    gsat = o["C1"]["gain4_late_over_early_slope"]
    ell_grow = (s2 or 0) >= 0.3 and (sat is None or sat >= 0.4)
    gain_grow = (g2_ or 0) > 0 and (gsat is None or gsat >= 0.4) and (o["C1"]["gain4_end_over_40k"] or 0) >= 1.2
    early = (s1 or 0) >= 0.3 or (g1_ or 0) > 0.01
    o["C1"]["ell_growing_late"], o["C1"]["gain4_growing_late"] = bool(ell_grow), bool(gain_grow)
    o["C1"]["verdict"] = ("present" if ell_grow and gain_grow else
                          "partial (one of l / gain4 still growing)" if ell_grow or gain_grow else
                          "saturating (grew, then flattened)" if early else "absent")
    # ---------------- C2: lag-ordered learning (per-lag t50 / t90 of gain_k from the start)
    fin = {int(k): float(np.mean(G[-3:, j])) for j, k in enumerate(KS)}
    t50 = {int(k): _tq(gst, G[:, j], 0.5, fin[int(k)]) for j, k in enumerate(KS)}
    t90 = {int(k): _tq(gst, G[:, j], 0.9, fin[int(k)]) for j, k in enumerate(KS)}
    from scipy.stats import spearmanr
    ok = [k for k in t50 if t50[k] and fin[k] > 0.003]
    o["C2"] = dict(t50_by_k=t50, t90_by_k=t90, final_gain_by_k=fin,
                   spearman_k_t50=(float(spearmanr(ok, [t50[k] for k in ok])[0]) if len(ok) >= 3 else None))
    k14 = [k for k in (1, 2, 3, 4) if k in ok and t90[k]]
    if len(k14) >= 3:
        o["C2"]["dln_t50_dk_k1to4"] = float(np.polyfit(k14, np.log([t50[k] for k in k14]), 1)[0])
        o["C2"]["dln_t90_dk_k1to4"] = float(np.polyfit(k14, np.log([t90[k] for k in k14]), 1)[0])
    if len(ok) >= 3:
        o["C2"]["dln_t50_dk_all"] = float(np.polyfit(ok, np.log([t50[k] for k in ok]), 1)[0])
    o["C2"]["verdict"] = ("lag-ordered" if (o["C2"]["spearman_k_t50"] or 0) >= 0.8 and (o["C2"].get("dln_t50_dk_k1to4", 0) > 0.05)
                          else "partly ordered" if (o["C2"]["spearman_k_t50"] or 0) >= 0.5 else "not ordered")
    # ---------------- C3 (proxy): strength dependence of the per-lag clocks, t90_k ~ gain_k^alpha across k = 1..4
    if len(k14) >= 3:
        sg = float(np.polyfit(k14, np.log([fin[k] for k in k14]), 1)[0])
        st90 = o["C2"]["dln_t90_dk_k1to4"]
        alpha = st90 / sg if abs(sg) > 1e-6 else None
        a50 = o["C2"]["dln_t50_dk_k1to4"] / sg if abs(sg) > 1e-6 else None
        both = [a_ for a_ in (alpha, a50) if a_ is not None]
        o["C3"] = dict(method="proxy: per-lag clock vs per-lag gain across k=1..4 (t_k ~ gain_k^alpha; Saxe-like alpha = -1); "
                              "lag and strength co-vary, so this is not an intervention",
                       dln_gain_dk=sg, dln_t90_dk=st90, alpha=alpha, alpha_t50=a50,
                       verdict=("weak" if both and all(-0.75 < a_ < 0.1 for a_ in both) else
                                "strong (Saxe-like)" if both and all(a_ <= -0.75 for a_ in both) else "mixed"))
    else:
        o["C3"] = dict(method="proxy", verdict="inconclusive (too few lags with gain)")
    # ---------------- side: reset of the space symbol, per-context steps, excess-loss tail
    sp = space_symbol(S)
    rs, rc = a["reset_sum"], a["reset_cnt"]
    mean_r = rs / np.maximum(rc, 1)
    other = lambda i, s_: (rs[i].sum() - rs[i, s_]) / max(rc[i].sum() - rc[i, s_], 1)
    if sp >= 0:
        reset = np.array([other(i, sp) - mean_r[i, sp] for i in range(len(st))])
        rf = float(np.mean(reset[-3:]))
        o["side_reset"] = dict(space_symbol=int(sp), reset_at={f"{int(t / 1000)}k": _interp(st, reset, t) for t in TIMES},
                               t50=_tq(st, reset, 0.5, rf), t90=_tq(st, reset, 0.9, rf))
    allr = np.array([other(-1, s_) - mean_r[-1, s_] if rc[-1, s_] >= 50 else np.nan for s_ in range(V)])
    o["side_reset"] = {**o.get("side_reset", {}), "max_symbol_reset_final": float(np.nanmax(allr)), "argmax_symbol": int(np.nanargmax(allr))}
    o["side_hm"] = hm_units(st, a["bits_ctx"])
    if "kl_ctx" in a:
        o["side_hm_exact"] = hm_units(st, a["kl_ctx"])
    if "kl_pos" in a:
        klm = a["kl_pos"].mean(1)
        m = (st >= 100e3) & (klm > 0)
        o["side_kl"] = dict(kl_mean_at={f"{int(t / 1000)}k": _interp(st, klm, t) for t in TIMES},
                            loglog_slope_100k_end=(float(np.polyfit(np.log(st[m]), np.log(klm[m]), 1)[0]) if m.sum() > 5 else None))
    o["_series"] = dict(steps=st, ce=ce, ce_last=ce_last, ell=ell, rank=rank, gain_steps=gst, gain=G, KS=KS)
    return o


def hm_units(st, Bc, late0=20000):
    """slow_hmany.units() logic on per-context curves Bc [T, N]: sigmoid in log10 t vs quadratic null (permuted and phase nulls)."""
    import slow_hmany as SH
    m = st >= late0
    if m.sum() < 15:
        return None
    x = np.log10(st[m])
    Yu = np.asarray(Bc[m].T, np.float64)
    mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 120)
    mu, w, Dd, sse, sse_q, Qfit = SH.sigfit(x, Yu, mus)
    rng = np.random.default_rng(0)
    resid = Yu - Qfit
    Yn = Qfit + np.array([r_[rng.permutation(len(r_))] for r_ in resid])
    _, _, _, ssen, sse_qn, _ = SH.sigfit(x, Yn, mus)
    F_ = np.fft.rfft(resid, axis=1)
    ph = np.exp(2j * np.pi * rng.uniform(size=F_.shape))
    ph[:, 0] = 1
    Yp = Qfit + np.fft.irfft(np.abs(F_) * ph, n=resid.shape[1], axis=1)
    _, _, _, ssep, sse_qp, _ = SH.sigfit(x, Yp, mus)
    gain, thr = 1 - sse / sse_q, max(np.quantile(1 - ssen / sse_qn, 0.95), np.quantile(1 - ssep / sse_qp, 0.95))
    noise = np.std(np.diff(resid, axis=1), 1) / np.sqrt(2)
    big = (np.abs(Dd) > 3 * noise) & (mu > x[0]) & (mu < x[-1])
    loc = (gain > thr) & big
    W = 4.394 * w
    return dict(n_units=int(len(Yu)), n_big=int(big.sum()), n_localised=int(loc.sum()),
                frac_localised=float(loc.sum() / max(len(Yu), 1)),
                median_width_dex_localised=(float(np.median(W[loc])) if loc.any() else None),
                onset_iqr_dex=(float(np.subtract(*np.quantile(mu[big], [0.75, 0.25]))) if big.sum() > 5 else None),
                onset_median_step=(float(10 ** np.median(mu[loc])) if loc.any() else None), late0=late0)


def fit_shift_rescale(t_ref, y_ref, t, y, t_lo, t_hi):
    import stuteach as STT
    return STT.fit_shift_rescale(np.asarray(t_ref, float), np.asarray(y_ref, float), np.asarray(t, float), np.asarray(y, float), t_lo, t_hi)


def c5(ra, rb):
    """eps signature: collapse the eps-0.03 curves (rb) onto the eps-0.1 curves (ra) by a shift or a rescale of t (absolute units)."""
    A, B = ra["_series"], rb["_series"]
    out = {}
    j4 = list(A["KS"]).index(4)
    for nm, (ta, ya, tb, yb) in {"gain4": (A["gain_steps"], A["gain"][:, j4], B["gain_steps"], B["gain"][:, j4]),
                                 "ell": (A["steps"], A["ell"], B["steps"], B["ell"])}.items():
        ma, mb = np.isfinite(ya), np.isfinite(yb)
        f = fit_shift_rescale(ta[ma], ya[ma], tb[mb], yb[mb], 30e3, min(tb[-1], 400e3))
        best = min(f["rms_shift"], f["rms_factor"])
        f["verdict"] = ("no eps offset late" if f["rms_none"] <= 1.1 * best else
                        "shift" if f["rms_shift"] < 0.75 * f["rms_factor"] else "rescale" if f["rms_factor"] < 0.75 * f["rms_shift"]
                        else "ambiguous (shift ~ rescale)")
        out[nm] = f
    ca, cb = ra["C0"]["escape_step_10pct"], rb["C0"]["escape_step_10pct"]
    out["escape_ratio"] = (cb / ca) if ca and cb else None
    out["log_eps_ratio"] = float(np.log(1 / rb["eps"]) / np.log(1 / ra["eps"]))
    return out


def measure(run, twin=None):
    o = checklist(run)
    fd = os.path.join(CACHE, f"d3_{run}.json")
    if os.path.exists(fd):
        d = json.load(open(fd))
        rr = d["real_ratio_by_width"]
        sharp = max(max(r_ for w, r_ in v.items() if float(w) <= 0.1) for v in rr.values())
        mid = max(max(r_ for w, r_ in v.items() if 0.1 < float(w) <= 0.3) for v in rr.values())
        x0lo = np.log10(d["window"][0])
        locs = sorted({round(d["best_x0_by_width"][k][w], 2) for k in rr for w in d["best_x0_by_width"][k]
                       if 0.1 < float(w) <= 0.3 and rr[k][w] >= 1})
        edge = bool(locs) and max(locs) <= x0lo + 0.25
        o["C4"] = dict(real_ratio_sharp_w_le_0p1=sharp, real_ratio_w_0p2_0p3=mid, hit_log10_steps_w_0p2_0p3=locs,
                       hits_only_at_window_start=edge, injected_detected=d["injected_detected_frac"], window=d["window"])
        o["C4"]["verdict"] = ("no localised events" if sharp < 1 and (mid < 1 or edge) else
                              "broad (0.2-0.3 dex) coherent bend" if sharp < 1 else "sharp detection")
        if d["injected_detected_frac"] and max(d["injected_detected_frac"].values()) == 0:
            o["C4"]["verdict"] += " (detector blind to injections: inconclusive)"
    if twin:
        o["C5"] = c5(o, checklist(twin))
        o["C5"]["twin"] = twin
    jdump({k: v for k, v in o.items()}, os.path.join(CACHE, f"rung_{run}.json"))
    return o


# ============================================================================ CLI
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2])
    elif cmd == "profile":
        profile(sys.argv[2])
    elif cmd == "ckpts":
        ckpts(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "teacher":
        teacher_metrics(sys.argv[2])
    elif cmd == "d3":
        d3(sys.argv[2], lo=int(sys.argv[3]) if len(sys.argv) > 3 else 25000)
    elif cmd == "measure":
        o = measure(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
        print(json.dumps({k: v for k, v in o.items() if not k.startswith("_")}, default=_jdef, indent=1)[:6000])
    elif cmd not in ("classmap", "assemble", "enum", "export_minimal", "tilt", "classteacher", "planted", "c3", "sslaws", "ssmodes", "ssanalyse", "flip", "klfsmc", "klfrung", "klfassemble", "smallchi"):
        raise SystemExit(__doc__)


# ============================================================================ L5: byte -> class maps
def classmap(teacher, K):
    """Ward clustering of the teacher's byte transfer matrices M_x (Frobenius distance = embedding distance in the metric of A's
    input leg: how a byte acts on the state), on bytes with TinyStories frequency >= 1e-5; rarer bytes join the nearest cluster
    centroid. -> classmaps/<teacher>K<K>.npz (map [73], names)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    arrs, meta, V = ts_meta()
    uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
    z = np.load(teacher_file(teacher))
    p = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}
    F = transfer(p).reshape(V, -1)
    common = np.where(uni >= 1e-5)[0]
    Z = linkage(F[common], method="ward")
    lab = fcluster(Z, K, criterion="maxclust") - 1
    cen = np.array([F[common][lab == c].mean(0) for c in range(lab.max() + 1)])
    mp = np.zeros(V, np.int64)
    mp[common] = lab
    for x in np.setdiff1d(np.arange(V), common):
        mp[x] = int(np.argmin(((cen - F[x]) ** 2).sum(1)))
    # order classes by frequency (class 0 = most frequent)
    fr = np.bincount(mp, weights=uni, minlength=mp.max() + 1)
    order = np.argsort(-fr)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    mp = inv[mp]
    voc = meta["vocab"]
    names = ["".join(voc[x] if len(voc[x]) == 1 else "|" for x in np.where(mp == c)[0]) for c in range(mp.max() + 1)]
    os.makedirs(CMAPS, exist_ok=True)
    np.savez(os.path.join(CMAPS, f"{teacher}K{K}.npz"), map=mp, names=np.array(names))
    fr = np.bincount(mp, weights=uni)
    log(teacher, "K", K, "classes:", " ".join(f"[{nm!r} {f:.3f}]" for nm, f in zip(names, fr)))
    return mp


if __name__ == "__main__" and sys.argv[1] == "classmap":
    classmap(sys.argv[2], int(sys.argv[3]))


# ============================================================================ assembly -> report3/data/ladder.json
RUNGS = [  # (rung id, label, run, eps twin or None, removed ingredient)
    ("L1", "TinyStories, chi 64", "r3_a2_chi64_eps0.1_lr0.02", "r3_a2_chi64_eps0.03_lr0.02", "-"),
    ("L2", "student chi 64 of the chi-128 Adam teacher T2", "r3_st_T2_eps0.1", "r3_L2_T2_eps0.03", "real data -> teacher samples"),
    ("L3", "student chi 64 of the realisable chi-64 teacher T1 (seed 1)", "r3_st_T1_eps0.1_s1", "r3_L3_T1_eps0.03_s1", "unrealisable -> realisable"),
    ("L4a", "teacher A64 (chi 64 Adam) / student chi 32", "r3_L4_A64c32_eps0.1", "r3_L4_A64c32_eps0.03", "lockstep shrink 128/64 -> 64/32"),
    ("L4b", "teacher A32 / student chi 16", "r3_L4_A32c16_eps0.1", "r3_L4_A32c16_eps0.03", "lockstep shrink -> 32/16"),
    ("L4c", "teacher A16 / student chi 8", "r3_L4_A16c8_eps0.1", "r3_L4_A16c8_eps0.03", "lockstep shrink -> 16/8"),
    ("Ls-untied", "side: untied student of T1 (seed 1)", "r3_Ls_T1_untied_s1", None, "tied -> untied (at L3)"),
    ("Ls-mse", "side: squared-loss student of T1 (seed 1)", "r3_Ls_T1_mse_s1", None, "softmax CE -> squared loss (at L3)"),
]
EXTRA_RUNGS = os.path.join(CACHE, "rungs_extra.json")  # later rungs appended by the driver (same tuple layout)


def rung_row(rid, label, run, twin, removed):
    fn = os.path.join(CACHE, f"rung_{run}.json")
    if not os.path.exists(fn):
        return dict(rung=rid, label=label, run=run, status="pending")
    o = json.load(open(fn))
    g = lambda *ks: _dig(o, *ks)
    row = dict(rung=rid, label=label, run=run, eps_twin=twin, removed=removed, src=o["src"], chi=o["chi"], V=o["V"], n=o["n"],
               C0=dict(verdict="present" if g("C0", "present") else "absent", plateau_bits=g("C0", "plateau_bits"),
                       escape_step=g("C0", "escape_step_10pct"), drop_width_dex=g("C0", "drop_width_dex"),
                       Aout_grown_final=g("C0", "Aout_grown_final"), first_grown=g("C0", "first_rank_increment"),
                       t_grown_frac=g("C0", "t_rank_frac"), final_bits=g("C0", "final_bits")),
               C1=dict(verdict=g("C1", "verdict"), ell_at=g("C1", "ell_at"), ell_slope_per_decade=g("C1", "ell_slope_per_decade_40k_end"),
                       ell_r2=g("C1", "ell_r2_log_linear"), ell_late_over_early=g("C1", "ell_late_over_early_slope"),
                       ell_teacher=g("C1", "ell_teacher"), gain4_at=g("C1", "gain4_at"),
                       gain4_slope_per_decade=g("C1", "gain4_slope_bits_per_decade_40k_end"),
                       gain4_late_over_early=g("C1", "gain4_late_over_early_slope"), gain_final_by_k=g("C1", "gain_final_by_k"),
                       gain_teacher_by_k=g("C1", "gain_teacher_by_k"), gain4_frac_of_teacher=g("C1", "gain4_end_over_available"),
                       gain_frac_of_teacher_by_k=g("C1", "gain_frac_of_teacher_by_k"), teacher_reference=g("C1", "teacher_reference")),
               C2=dict(verdict=g("C2", "verdict"), t50_by_k=g("C2", "t50_by_k"), t90_by_k=g("C2", "t90_by_k"),
                       spearman_k_t50=g("C2", "spearman_k_t50"), dln_t50_dk=g("C2", "dln_t50_dk_k1to4"), dln_t90_dk=g("C2", "dln_t90_dk_k1to4")),
               C3=o.get("C3"), C4=o.get("C4"), C5=o.get("C5"),
               side=dict(reset=o.get("side_reset"), per_context_steps=o.get("side_hm"), per_context_steps_exact=o.get("side_hm_exact"),
                         kl_tail=o.get("side_kl")))
    return row


def _dig(o, *ks):
    for k in ks:
        if not isinstance(o, dict) or k not in o:
            return None
        o = o[k]
    return o


def _f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table_line(r):
    if r.get("status") == "pending":
        return f"{r['rung']:<10} pending"
    c1, c2, c3, c4, c5, sd = r["C1"], r["C2"], r["C3"] or {}, r["C4"] or {}, r["C5"] or {}, r["side"]
    c5s = "-" if not c5 else f"g4 {c5['gain4']['verdict']}, l {c5['ell']['verdict']}"
    hm = sd.get("per_context_steps") or {}
    rs = (sd.get("reset") or {}).get("reset_at") or {}
    return (f"{r['rung']:<10} C0 {r['C0']['verdict']:<7}| C1 {c1['verdict']:<10} l {_f((c1['ell_at'] or {}).get('400k'))} "
            f"({_f(c1['ell_slope_per_decade'])}/dec) g4 {_f((c1['gain4_at'] or {}).get('400k'))} (frac of teacher {_f(c1.get('gain4_frac_of_teacher'))}) | C2 {c2['verdict']:<14} "
            f"dlnt50/dk {_f(c2['dln_t50_dk'])} | C3 a90 {_f(c3.get('alpha'))} a50 {_f(c3.get('alpha_t50'))} | C4 {c4.get('verdict', '-')} | C5 {c5s} | "
            f"reset {_f(rs.get('400k'))} | steps {hm.get('n_localised', '-')} w {_f(hm.get('median_width_dex_localised'))}")


def assemble():
    rungs = list(RUNGS)
    if os.path.exists(EXTRA_RUNGS):
        rungs += [tuple(x) for x in json.load(open(EXTRA_RUNGS))]
    rows = [rung_row(*x) for x in rungs]
    teach = {}
    for s in sorted(os.listdir(os.path.join(CACHE, "src"))):
        pf = os.path.join(CACHE, "src", s, "profile.json")
        if os.path.exists(pf):
            p = json.load(open(pf))
            t = dict(lag_mi={k: p["lag_mi"][k] for k in p["lag_mi"] if int(k) in (1, 2, 4, 8, 12, 15)},
                     ngram_info_added_by_order=p["ngram_dH_by_order"])
            tm = os.path.join(CACHE, "src", s, "teacher_metrics.npz")
            if os.path.exists(tm):
                z = np.load(tm)
                KS = list(np.load(os.path.join(CACHE, "src", s, "matched.npz"))["KS"])
                t["teacher_gain_beyond_k"] = {int(k): float(z["gain"][j]) for j, k in enumerate(KS) if np.isfinite(z["gain"][j])}
                if "lyap_s" in z.files:
                    t["teacher_ell"] = float(1 / (z["lyap_s"][0] - z["lyap_s"][1]))
                if "kind" in z.files:
                    t["teacher_kind"] = str(z["kind"])
            if "exact_H_last" in p:
                t["exact_H_last_bits"] = p["exact_H_last"]
            teach[s] = t
    notes = json.load(open(os.path.join(CACHE, "notes.json"))) if os.path.exists(os.path.join(CACHE, "notes.json")) else []
    out = dict(_notes=notes, summary_table=[table_line(r) for r in rows], rungs=rows, teacher_profiles=teach)
    for key, fn in (("stepstone_prereg", "stepstone_prereg.json"), ("stepstone_results", "stepstone_results.json"),
                    ("flip_prereg", "flip_prereg.json"), ("flip_results", "flip_results.json"), ("kl_fidelity", "kl_fidelity.json"),
                    ("smallchi_prereg", "smallchi_prereg.json"), ("smallchi_results", "smallchi_results.json")):
        if os.path.exists(os.path.join(CACHE, fn)):
            out[key] = json.load(open(os.path.join(CACHE, fn)))
    fc3 = os.path.join(CACHE, "c3_intervention.json")
    if os.path.exists(fc3):
        c3 = json.load(open(fc3))
        out["C3_intervention_L7"] = {**{k: v for k, v in c3.items() if k != "runs"},
                                     "runs": {r: {k: v for k, v in x.items() if k != "_series"} for r, x in c3["runs"].items()},
                                     "method": "exact GD, chi 32, L7 law tilted by exp(beta sum_t phi(x_t) psi(x_{t+6})), phi = psi = vowel-class "
                                               "minus consonant-class; Delta a(t) = learned amplitude of phi(x_{-6}) psi(y) in the last-position "
                                               "log-probs (tilted run minus base run), target beta; exponent = d ln t_q / d ln beta"}
    jdump(out, OUT)
    print("\n".join(out["summary_table"]))
    return out


if __name__ == "__main__" and sys.argv[1] == "assemble":
    assemble()


# ============================================================================ L7: enumerated class-level window law
def enum_build(src, N, name):
    """Monte-Carlo estimate of the (n+1)-symbol window law of a class-level teacher source (GPU sampling), saved as an explicit
    law -> enum/<name>.npz (P [V^(n+1)], V, counts N, space symbol). This estimated law IS the L7 teacher for both SGD and exact GD."""
    S = parse_src(src)
    V, n = src_V(S), S["n"]
    chi_t = int(np.load(teacher_file(S["teacher"]))["3"].shape[0])
    TS_ = TeacherSampler(S, bs=(1 << 20) if chi_t <= 32 else (1 << 17))
    cnt = np.zeros(V ** (n + 1), np.int64)
    pw = (V ** np.arange(n, -1, -1)).astype(np.int64)
    t0 = time.time()
    done = 0
    for i in range(0, int(N), TS_.bs):
        W, _ = TS_.draw(TS_.bs, seed=10_000 + i // TS_.bs)
        cnt += np.bincount(W.astype(np.int64) @ pw, minlength=len(cnt))
        done += len(W)
        if (i // TS_.bs) % 200 == 0:
            log(name, done, f"{time.time() - t0:.0f}s", "zero cells", int((cnt == 0).sum()))
    os.makedirs(os.path.join(CACHE, "enum"), exist_ok=True)
    np.savez(os.path.join(CACHE, "enum", f"{name}.npz"), P=cnt / cnt.sum(), V=V, N=done, counts=cnt, space=space_symbol(S), src=src)
    log(name, "saved", done, "windows; zero cells", int((cnt == 0).sum()), "of", len(cnt))


if __name__ == "__main__" and sys.argv[1] == "enum":
    enum_build(sys.argv[2], float(sys.argv[3]), sys.argv[4])


# ============================================================================ the hand-built minimal model on the same checklist
def export_minimal(tag, run, lr_equiv=0.02):
    """report3/minimal.py run <tag> (exact GD on a planted log-linear chain, V=4, window 8) -> results/<run>/ckpt_<step'>.npz with
    step' = step * lr / lr_equiv (gradient flow: the minimal model collapses in lr*t), plus its window law as enum/min_<tag>.npz, so
    the ladder checklist runs on it unchanged."""
    os.environ["MINIMAL_CORE"] = os.environ.get("LADDER_CORE", "20")
    import minimal as MN
    z = np.load(os.path.join(MN.CACHE, tag + ".npz"), allow_pickle=True)
    cfg = json.loads(str(z["cfg"]))
    V, n, chi = cfg["V"], cfg["n"], cfg["chi"]
    modes = [tuple(m) for m in cfg["modes"]]
    K = max(m[0] for m in modes)
    P = MN.window_probs(V, K, modes, n + 1)
    os.makedirs(os.path.join(CACHE, "enum"), exist_ok=True)
    np.savez(os.path.join(CACHE, "enum", f"min_{tag}.npz"), P=P / P.sum(), V=V, space=-1, src=f"minimal:{tag}")
    od = os.path.join(RESULTS, run)
    os.makedirs(od, exist_ok=True)
    shapes = {"A": (chi, V, chi), "B": (chi, V), "emb": (V, V - 1), "h0": (chi,)}
    for s, th in zip(z["steps"], z["theta"]):
        o, out = 0, {}
        for i, k in enumerate(KEYS):
            m = int(np.prod(shapes[k]))
            out[str(i)] = np.asarray(th[o:o + m], np.float32).reshape(shapes[k])
            o += m
        np.savez(os.path.join(od, f"ckpt_{int(round(s * cfg['lr'] / lr_equiv))}.npz"), **out)
    rc = dict(task="text", model="mpslm", loss="ce", chi=chi, d=V, n=n, init_scale=cfg["eps"], seed=cfg.get("seed", 0), lr=lr_equiv,
              opt="gd", exact_gd=True, enum_dist=os.path.join(CACHE, "enum", f"min_{tag}.npz"), name=run,
              note=f"exported from report3/minimal.py {tag} (lr {cfg['lr']}); steps rescaled to lr {lr_equiv}")
    json.dump(rc, open(os.path.join(od, "run_cfg.json"), "w"))
    json.dump({"cfg": rc, "exported": True}, open(os.path.join(od, "result.json"), "w"))
    log("exported", tag, "->", run, len(z["steps"]), "checkpoints")


if __name__ == "__main__" and sys.argv[1] == "export_minimal":
    export_minimal(sys.argv[2], sys.argv[3])


# ============================================================================ C3 intervention at the exact rung: upweight one dependency
def enum_tilt(base, name, d, beta, phi, psi):
    """P'(w) ~ P(w) exp(beta sum_t phi(x_t) psi(x_{t+d})) over the window positions: strengthens one lag-d dependency of the
    enumerated law (everything else is only renormalised). -> enum/<name>.npz"""
    z = np.load(os.path.join(CACHE, "enum", f"{base}.npz"))
    P, V = np.asarray(z["P"], np.float64), int(z["V"])
    m = int(round(np.log(len(P)) / np.log(V)))
    X = np.array(np.unravel_index(np.arange(len(P)), (V,) * m)).T
    phi, psi = np.asarray(phi, float), np.asarray(psi, float)
    f = sum(phi[X[:, t]] * psi[X[:, t + d]] for t in range(m - d))
    Q = P * np.exp(beta * f)
    Q /= Q.sum()
    np.savez(os.path.join(CACHE, "enum", f"{name}.npz"), P=Q, V=V, space=z["space"], src=f"tilt of {base}: d={d} beta={beta}",
             d=d, beta=beta, phi=phi, psi=psi)
    return Q


def law_info_beyond(P, V, n):
    """exact info beyond k at the last position, k = 1..n-1 (bits)."""
    J = P.reshape(V ** n, V)
    Pc = J.sum(1)
    out = {}
    for k in range(1, n):
        Jk = J.reshape(-1, V ** k, V).sum(0)
        Pk = Jk / np.maximum(Jk.sum(1, keepdims=True), 1e-300)
        H = -np.sum(J * np.log2(np.maximum(J / np.maximum(Pc[:, None], 1e-300), 1e-300)))
        Hk = -np.sum(Jk * np.log2(np.maximum(Pk, 1e-300)))
        out[k] = float(Hk - H)
    return out


if __name__ == "__main__" and sys.argv[1] == "tilt":
    base, d = sys.argv[2], int(sys.argv[3])
    P0 = np.load(os.path.join(CACHE, "enum", f"{base}.npz"))["P"]
    print("base", {k: round(v, 4) for k, v in law_info_beyond(P0, 4, 8).items()})
    for beta in [float(b) for b in sys.argv[4].split(",")]:
        Q = enum_tilt(base, f"{base}_t{d}b{beta}", d, beta, [1, -1, 0, 0], [1, -1, 0, 0])
        print(beta, {k: round(v, 4) for k, v in law_info_beyond(Q, 4, 8).items()})


# ============================================================================ class-level teacher (SMC marginalisation of the byte teacher)
def class_teacher_lp(S, C, M=256, bs=128, seed=0):
    """log q_T(c_{n+1} | c_1..c_n) of the class-level teacher on class contexts C [N, n] (uint8): the byte teacher marginalised
    over the byte histories consistent with the classes, by sequential Monte Carlo (M particles per context, proposal = the
    teacher restricted to the observed class, multinomial resampling every step; x_1 ~ TinyStories unigram restricted to c_1).
    Same arithmetic as models.mpslm_sample. Returns [N, K] log-probs."""
    import jax
    import jax.numpy as jnp
    z = np.load(teacher_file(S["teacher"]))
    p = {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(KEYS)}
    cmap_np = class_map(S["classes"])
    K = int(cmap_np.max()) + 1
    arrs, meta, V = ts_meta()
    uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
    onehot = jnp.asarray(np.eye(K)[cmap_np].T, jnp.float32)  # [K, V] class membership
    lu = jnp.asarray(np.log(np.maximum(uni, 1e-300)), jnp.float32)
    n = C.shape[1]

    def run(Cb, key):
        B = Cb.shape[0]
        R_ = B * M
        cls = jnp.repeat(Cb, M, axis=0)  # [R_, n]
        key, k0 = jax.random.split(key)
        lg0 = lu[None, :] + jnp.where(onehot[cls[:, 0]] > 0, 0.0, -1e30)
        x = jax.random.categorical(k0, lg0).astype(jnp.int32)
        h = jnp.broadcast_to(p["h0"], (R_, p["h0"].shape[0]))
        lg = jnp.zeros(R_)
        ls = jnp.zeros(R_)

        def consume(h, lg, ls, x):
            leaf = jnp.concatenate([jnp.ones((R_, 1)), p["emb"][x]], -1)
            nl = jnp.linalg.norm(leaf, axis=-1)
            v = jnp.einsum("bi,bj,ijk->bk", h, leaf / nl[:, None], p["A"])
            vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
            h, lg, ls = v / vn, lg + jnp.log(vn[:, 0]), ls + jnp.log(nl)
            zz = ((h @ p["B"]) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]) * jnp.exp(ls)[:, None]
            return h, lg, ls, jax.nn.log_softmax(zz, -1)

        h, lg, ls, lpx = consume(h, lg, ls, x)
        for t in range(1, n):
            c = cls[:, t]
            mask = jnp.where(onehot[c] > 0, 0.0, -1e30)
            lw = jax.scipy.special.logsumexp(lpx + mask, -1)  # log p_T(class c_t | particle history)
            key, k1, k2 = jax.random.split(key, 3)
            # resample particles within each context by weight
            lwm = lw.reshape(B, M)
            idx = jax.random.categorical(k1, lwm[:, None, :].repeat(M, 1), axis=-1)  # [B, M]
            src = (jnp.arange(B)[:, None] * M + idx).reshape(-1)
            h, lg, ls, lpx = h[src], lg[src], ls[src], lpx[src]
            x = jax.random.categorical(k2, lpx + mask).astype(jnp.int32)
            h, lg, ls, lpx = consume(h, lg, ls, x)
        pc = jnp.exp(lpx) @ onehot.T  # [R_, K] class probs per particle
        return jnp.log(jnp.maximum(pc.reshape(B, M, K).mean(1), 1e-30))

    f = jax.jit(run)
    out = []
    key = jax.random.PRNGKey(seed)
    for i in range(0, len(C), bs):
        cb = C[i:i + bs]
        m = len(cb)
        if m < bs:
            cb = np.concatenate([cb, np.zeros((bs - m, n), cb.dtype)])
        key, k = jax.random.split(key)
        out.append(np.asarray(f(jnp.asarray(cb, jnp.int32), k))[:m])
    return np.concatenate(out).astype(np.float64)


def class_teacher_metrics(src, Ms=(512, 2048), ks=(2, 4, 8)):
    """The class-level teacher's own non-local gains on the source's probe contexts, with the students' estimator (mixture over
    the same R=16 matched windows), at two particle counts; SMC's bias is ~1/M (KL(law || SMC) = 0.18/0.046/0.012/0.003 bits at
    M = 64/256/1024/4096 on the enumerated K=4 window-8 law), so the reported gain is the 1/M extrapolation. -> teacher_metrics.npz"""
    S = parse_src(src)
    D = load_src(src)
    n, K = S["n"], src_V(S)
    t0 = time.time()
    C = D["W"][NPROBE:NPROBE + NG]
    y = C[:, n].astype(np.int64)
    KS = list(D["KS"])
    G = np.full((len(Ms), len(KS)), np.nan)
    for a, M in enumerate(Ms):
        bits = -class_teacher_lp(S, C[:, :n], M, bs=max(4, 32768 // M))[np.arange(NG), y] / LN2
        for j, k in enumerate(KS):
            if k not in ks:
                continue
            lm = class_teacher_lp(S, D["M"][:, j].reshape(-1, n), M, bs=max(4, 32768 // M), seed=j + 1).reshape(NG, R, K)
            mx = lm.max(1, keepdims=True)
            mix = np.log(np.exp(lm - mx).mean(1)) + mx[:, 0]
            G[a, j] = float(np.mean(-mix[np.arange(NG), y] / LN2 - bits))
            log(src, "class teacher M", M, "gain k", k, round(G[a, j], 4), f"{time.time() - t0:.0f}s")
    M1, M2 = Ms
    g = (M2 * G[1] - M1 * G[0]) / (M2 - M1)
    out = dict(gain=g.astype(np.float32), gain_by_M=G, Ms=np.array(Ms), kind=np.array("class-level SMC, 1/M extrapolated"))
    np.savez(os.path.join(src_dir(src), "teacher_metrics.npz"), **out)
    log(src, "class teacher gains (extrapolated)", np.round(g, 4), "by M", np.round(G, 4))


if __name__ == "__main__" and sys.argv[1] == "classteacher":
    class_teacher_metrics(sys.argv[2])


# ============================================================================ L9: simplified planted teachers (V=4, window 8)
def planted_laws():
    """L9 laws from report3/minimal.py's log-linear chain (strong lag-1 'skeleton' s=1 plus weak Walsh modes):
    P9few  one mode per lag d=1..8, strengths 0.25 e^{-0.3(d-1)} (fewer dependencies);
    P9flat one mode per lag, all strengths 0.15 (flat in lag);
    P9one  a single long-lag mode at lag 6 (s=0.25)."""
    os.environ["MINIMAL_CORE"] = os.environ.get("LADDER_CORE", "20")
    import minimal as MN
    laws = {"P9few": MN.spectrum_v2(per_lag=1),
            "P9flat": MN.spectrum_v2(per_lag=1, s0=0.15, kappa_s=0.0),
            "P9one": [(1, 1.0, 1, 1), (6, 0.25, 2, 3)]}
    for nm, modes in laws.items():
        K = max(m[0] for m in modes)
        P = MN.window_probs(4, K, [tuple(m) for m in modes], 9)
        np.savez(os.path.join(CACHE, "enum", f"{nm}.npz"), P=P / P.sum(), V=4, space=-1, src=f"planted {modes}")
        log(nm, "modes", len(modes), "info beyond k", {k: round(v, 4) for k, v in law_info_beyond(P / P.sum(), 4, 8).items()})


if __name__ == "__main__" and sys.argv[1] == "planted":
    planted_laws()


# ============================================================================ C3 at the exact rung: learning time vs strength of one dependency
def c3_amplitude(run, base_law="T2K4w8", d=6, phi=(1, -1, 0, 0), psi=(1, -1, 0, 0)):
    """Learned amplitude of the planted lag-d feature f = phi(x_{n+1-d}) psi(y) in the model's last-position log-probs: weighted
    least squares of the y-centred log q on the y-centred feature over all contexts (weights = the base law's context law).
    Under the tilted law the true last-position log-odds contain exactly beta * f (+ the base law's own component)."""
    cfg = run_cfg(run)
    model = Model(cfg)
    S = parse_src(src_of_cfg(cfg))
    L = law_of(f"E{base_law}_n8")
    X, Pc, V = L["X"], L["Pc"], L["V"]
    n = S["n"]
    f = np.asarray(phi, float)[X[:, n - d].astype(int)][:, None] * np.asarray(psi, float)[None, :]  # y = window index n; partner n-d
    fc = f - f.mean(1, keepdims=True)
    den = float(np.sum(Pc[:, None] * fc ** 2))
    out = []
    for s in ckpt_steps(run):
        p = load_params(run, s)
        pj = {k: model.jnp.asarray(v, model.jnp.float32) for k, v in p.items()}
        lq = model.lp_last(pj, X, V)
        zc = lq - lq.mean(1, keepdims=True)
        out.append((s, float(np.sum(Pc[:, None] * fc * zc) / den)))
    # the base law's own amplitude (target for the base run)
    lp = np.log(np.maximum(L["Py"], 1e-300))
    a_law = float(np.sum(Pc[:, None] * fc * (lp - lp.mean(1, keepdims=True))) / den)
    return np.array(out), a_law


def c3_intervention(base, tilts):
    """tilts: {run: beta}. Delta a(t) = a_tilt(t) - a_base(t) should approach beta; t50 / t90 of Delta a / beta, and the exponent
    d ln t / d ln beta (Saxe-like: -1)."""
    A0, a_law = c3_amplitude(base)
    res = dict(base=base, base_law_amplitude=a_law, base_final=float(A0[-1, 1]), runs={})
    for run, beta in tilts.items():
        A, _ = c3_amplitude(run)
        st = A[:, 0]
        da = A[:, 1] - np.interp(st, A0[:, 0], A0[:, 1])
        r = dict(beta=beta, final_delta_amplitude=float(da[-1]), final_over_beta=float(da[-1] / beta))
        for q in (0.25, 0.5, 0.9):
            i = np.where(da >= q * beta)[0]
            r[f"t{int(q * 100)}"] = float(st[i[0]]) if len(i) else None
        r["_series"] = [(float(s_), float(x_)) for s_, x_ in zip(st, da)]
        res["runs"][run] = r
    for q in ("t25", "t50", "t90"):
        pts = [(np.log(x["beta"]), np.log(x[q])) for x in res["runs"].values() if x[q]]
        if len(pts) >= 2:
            pts = np.array(pts)
            res[f"exponent_{q}"] = float(np.polyfit(pts[:, 0], pts[:, 1], 1)[0])
            res[f"{q}_by_beta"] = {float(np.exp(a)): float(np.exp(b)) for a, b in pts}
    for q in (0.5, 0.9):  # the base run's own (natural) lag-6 component: when it reaches q of the law's amplitude
        i = np.where(A0[:, 1] >= q * a_law)[0]
        res[f"base_natural_t{int(q * 100)}"] = float(A0[i[0], 0]) if len(i) else None
    jdump(res, os.path.join(CACHE, "c3_intervention.json"))
    log("C3 intervention", {k: v for k, v in res.items() if k != "runs"}, {r: {k: v for k, v in x.items() if k != "_series"} for r, x in res["runs"].items()})
    return res


if __name__ == "__main__" and sys.argv[1] == "c3":
    c3_intervention(sys.argv[2], {r: float(b) for r, b in (x.split("=") for x in sys.argv[3:])})


# ============================================================================ stepping-stone study (pre-registered: _dyn/ladder/stepstone_prereg.json)
def stepstone_laws():
    os.environ["MINIMAL_CORE"] = os.environ.get("LADDER_CORE", "24")
    import minimal as MN
    pre = json.load(open(os.path.join(CACHE, "stepstone_prereg.json")))
    for nm, modes in pre["laws"].items():
        modes = [tuple(m) for m in modes]
        K = max(m[0] for m in modes)
        P = MN.window_probs(4, K, modes, 9)
        P = P / P.sum()
        np.savez(os.path.join(CACHE, "enum", f"{nm}.npz"), P=P, V=4, space=-1, src=f"stepstone {modes}", modes=np.array(modes, float))
        log(nm, "info beyond k", {k: round(v, 4) for k, v in law_info_beyond(P, 4, 8).items()})


if __name__ == "__main__" and sys.argv[1] == "sslaws":
    stepstone_laws()


def ss_modes(run):
    """Per-mode learned amplitudes a_m(t) / a_m* and exact gains, every checkpoint -> _dyn/ladder/ss/<run>.npz"""
    cfg = run_cfg(run)
    law = os.path.basename(cfg["enum_dist"])[:-4]
    z = np.load(cfg["enum_dist"])
    modes = [tuple(m) for m in z["modes"]]
    L = law_of(f"E{law}_n8")
    X, Pc, Py, V, n = L["X"], L["Pc"], L["Py"], L["V"], 8
    walsh = lambda S_, V_: np.array([(-1.0) ** bin(int(v) & int(S_)).count("1") for v in range(V_)])  # = minimal.walsh (no x64 import)
    F = np.stack([walsh(int(pS), V)[X[:, n - int(d)].astype(int)][:, None] * walsh(int(qS), V)[None, :] for d, s, pS, qS in modes], -1)
    F = F - F.mean(1, keepdims=True)  # [C, V, M]
    G = np.einsum("c,cym,cyk->mk", Pc, F, F)
    Gi = np.linalg.inv(G)
    amp = lambda Z: Gi @ np.einsum("c,cym,cy->m", Pc, F, Z - Z.mean(1, keepdims=True))
    a_star = amp(np.log(np.maximum(Py, 1e-300)))
    model = Model(cfg)
    st, A, GX = [], [], []
    for s_ in ckpt_steps(run):
        p = load_params(run, s_)
        pj = {k: model.jnp.asarray(v, model.jnp.float32) for k, v in p.items()}
        A.append(amp(model.lp_last(pj, X, V)))
        GX.append(law_metrics(pj, model, L, V)["gain_x"])
        st.append(s_)
    os.makedirs(os.path.join(CACHE, "ss"), exist_ok=True)
    np.savez(os.path.join(CACHE, "ss", f"{run}.npz"), steps=np.array(st), amp=np.array(A), a_star=a_star, modes=np.array(modes, float),
             gain_x=np.array(GX))
    log(run, "a*", np.round(a_star, 3), "final a/a*", np.round(A[-1] / a_star, 3))


if __name__ == "__main__" and sys.argv[1] == "ssmodes":
    ss_modes(sys.argv[2])


def ss_analyse():
    """Per-mode t10/t50/t90, chain delays, eps alignment and the pre-registered verdicts -> _dyn/ladder/stepstone_results.json"""
    pre = json.load(open(os.path.join(CACHE, "stepstone_prereg.json")))
    D = {}
    for f in sorted(os.listdir(os.path.join(CACHE, "ss"))):
        z = dict(np.load(os.path.join(CACHE, "ss", f)))
        D[f[:-4]] = z
    lab = lambda m: f"lag{int(m[0])}" + ("_skel" if m[1] == 1.0 else "") + (f"_p{int(m[2])}{int(m[3])}")
    def tq(st, y, q):
        i = np.where(y >= q)[0]
        return float(st[i[0]]) if len(i) else None
    res = {"runs": {}}
    for run, z in D.items():
        st, A, a = z["steps"].astype(float), z["amp"], z["a_star"]
        R_ = A / a
        r = {}
        for j, m in enumerate(z["modes"]):
            r[lab(m)] = dict(t10=tq(st, R_[:, j], 0.1), t50=tq(st, R_[:, j], 0.5), t90=tq(st, R_[:, j], 0.9), final=float(R_[-1, j]),
                             a_star=float(a[j]))
        res["runs"][run] = r
    # A: learnability, chain order, delays, eps alignment
    A_ = {}
    for law in ("SS2", "SS23", "SS24", "SS25", "SS26"):
        o = {}
        for e in ("0.1", "0.03", "0.01"):
            run = f"r3_SS_{law}_eps{e}"
            if run not in res["runs"]:
                continue
            r = res["runs"][run]
            tg = r["lag6_p23"]
            chain = sorted([(int(k[3]), v["t50"]) for k, v in r.items() if k.startswith("lag") and "skel" not in k and not k.endswith("_p31")])
            sk = r["lag1_skel_p11"]["t50"]
            stones = [v for _, v in chain if v is not None][:-1]
            last = max(stones) if stones else None
            o[e] = dict(target_learnable=bool(tg["t50"] is not None), target_t50=tg["t50"], target_t90=tg["t90"], target_final=tg["final"],
                        skeleton_t50=sk, last_stone_t50=last, first_stone_t50=(min(stones) if stones else None),
                        target_delay_after_last_stone=(tg["t50"] - last if tg["t50"] and last else None),
                        stones_after_skeleton=(last - sk if last and sk else None),
                        chain_t50=chain, chain_ordered=bool(all(b is not None and a_ is not None and b >= a_ for (_, a_), (_, b) in zip(chain, chain[1:]))),
                        delays={f"{d1}->{d2}": (b - a_ if a_ and b else None) for (d1, a_), (d2, b) in zip(chain, chain[1:])})
        # eps alignment of each mode curve onto eps 0.1
        ref = D.get(f"r3_SS_{law}_eps0.1")
        al = {}
        if ref is not None:
            for e in ("0.03", "0.01"):
                z = D.get(f"r3_SS_{law}_eps{e}")
                if z is None:
                    continue
                for j, m in enumerate(ref["modes"]):
                    yr, yy = ref["amp"][:, j] / ref["a_star"][j], z["amp"][:, j] / z["a_star"][j]
                    t10 = tq(ref["steps"].astype(float), yr, 0.1)
                    if t10 is None:
                        continue
                    f_ = fit_shift_rescale(ref["steps"].astype(float), yr, z["steps"].astype(float), yy, t10, float(z["steps"][-1]))
                    f_["verdict"] = ("shift" if f_["rms_shift"] < 0.75 * f_["rms_factor"] else "rescale" if f_["rms_factor"] < 0.75 * f_["rms_shift"]
                                     else "ambiguous")
                    al[f"{lab(m)}@{e}"] = f_
            # delay ratios vs eps 0.1
            rat = {}
            for e in ("0.03", "0.01"):
                if e in o and "0.1" in o:
                    rr = [o[e]["delays"][k] / o["0.1"]["delays"][k] for k in o["0.1"]["delays"]
                          if o[e]["delays"].get(k) and o["0.1"]["delays"].get(k) and o["0.1"]["delays"][k] > 0]
                    rat[e] = dict(ratios=rr, median=(float(np.median(rr)) if rr else None),
                                  seed_clock_prediction=float(np.log(1 / float(e)) / np.log(10)))
            o["delay_ratio_vs_eps0.1"] = rat
            for key in ("target_delay_after_last_stone", "skeleton_t50", "last_stone_t50", "target_t50"):
                o[f"{key}_ratio_vs_eps0.1"] = {e: (o[e][key] / o["0.1"][key] if e in o and o[e][key] and o["0.1"][key] else None)
                                               for e in ("0.03", "0.01")}
            o["onset_ratio_vs_eps0.1"] = {e: (o[e]["chain_t50"][0][1] / o["0.1"]["chain_t50"][0][1]
                                               if e in o and o[e]["chain_t50"] and o[e]["chain_t50"][0][1] and o["0.1"]["chain_t50"][0][1] else None)
                                          for e in ("0.03", "0.01")}
        o["alignment"] = al
        A_[law] = o
    res["A"] = A_
    # B: removal of lag 3
    B_ = {}
    for e in ("0.1", "0.03"):
        f0, f1 = res["runs"].get(f"r3_SS_SF7_eps{e}"), res["runs"].get(f"r3_SS_SF7no3_eps{e}")
        if not (f0 and f1):
            continue
        rows = {}
        for k in f0:
            if k in f1:
                a_, b = f0[k]["t50"], f1[k]["t50"]
                rows[k] = dict(t50_full=a_, t50_no3=b, ratio=(b / a_ if a_ and b else None), final_no3=f1[k]["final"])
        lo = [v for k, v in rows.items() if int(k[3]) <= 2]
        hi = [v for k, v in rows.items() if int(k[3]) >= 4]
        lo_ok = all(v["ratio"] is not None and abs(v["ratio"] - 1) < 0.2 for v in lo)
        hi_ok = all(v["t50_no3"] is None or (v["ratio"] or 0) >= 1.5 for v in hi)
        B_[e] = dict(per_mode=rows, lags_1_2_unchanged=lo_ok, lags_ge4_delayed_or_blocked=hi_ok)
    res["B"] = B_
    jdump(res, os.path.join(CACHE, "stepstone_results.json"))
    return res


if __name__ == "__main__" and sys.argv[1] == "ssanalyse":
    r = ss_analyse()
    for law, o in r["A"].items():
        print(law, {e: (v["target_t50"], v["chain_t50"]) for e, v in o.items() if e in ("0.1", "0.03", "0.01")}, o.get("delay_ratio_vs_eps0.1"))
    print(json.dumps(r["B"], default=_jdef)[:2000])


def flip_analyse():
    """eps-signature flip test (pre-registered in flip_prereg.json): C5 fits and per-lag clock for K = 16 / 8 / 4, seeds 0 / 1."""
    out = {"rows": []}
    for K in (16, 8, 4):
        for s in ("", "_s1"):
            a, b = f"r3_L5_T2c64_K{K}_eps0.1{s}", f"r3_L5_T2c64_K{K}_eps0.03{s}"
            if not all(os.path.isdir(os.path.join(CACHE, "m", r)) for r in (a, b)):
                out["rows"].append(dict(K=K, seed=1 if s else 0, status="pending"))
                continue
            ra, rb = checklist(a), checklist(b)
            c = c5(ra, rb)
            out["rows"].append(dict(K=K, seed=1 if s else 0,
                                    gain4=dict(rms_shift=c["gain4"]["rms_shift"], rms_rescale=c["gain4"]["rms_factor"], best_shift=c["gain4"]["best_shift"],
                                               best_factor=c["gain4"]["best_factor"], rms_none=c["gain4"]["rms_none"], verdict=c["gain4"]["verdict"]),
                                    ell=dict(rms_shift=c["ell"]["rms_shift"], rms_rescale=c["ell"]["rms_factor"], best_shift=c["ell"]["best_shift"],
                                             best_factor=c["ell"]["best_factor"], rms_none=c["ell"]["rms_none"], verdict=c["ell"]["verdict"]),
                                    escape_ratio=c["escape_ratio"],
                                    dln_t50_dk_eps0p1=ra["C2"].get("dln_t50_dk_k1to4"), dln_t50_dk_eps0p03=rb["C2"].get("dln_t50_dk_k1to4")))
    jdump(out, os.path.join(CACHE, "flip_results.json"))
    for r in out["rows"]:
        print(json.dumps(r, default=_jdef))
    return out


if __name__ == "__main__" and sys.argv[1] == "flip":
    flip_analyse()


# ============================================================================ KL fidelity curve down the ladder (function distance to TinyStories)
KLF = os.path.join(CACHE, "klfid")
KLF_STEPS = (10000, 20000, 50000, 100000, 200000, 400000)
TS0, TS1 = "r3_a2_chi64_eps0.1_lr0.02", "r3_d_base_s1"


def klf_windows(N=2000):
    os.makedirs(KLF, exist_ok=True)
    fn = os.path.join(KLF, "windows.npy")
    if not os.path.exists(fn):
        import data as D_
        arrs, _ = D_.load_text()
        val = arrs["val"]
        pos = D_.text_eval_positions(val, 16, N, seed=4242)
        X, Y = D_.text_windows(val, pos, 16)
        np.save(fn, np.concatenate([X, Y[:, None]], 1).astype(np.uint8))
    return np.load(fn)


def nearest(run, t):
    st = np.array(ckpt_steps(run))
    s = int(st[np.argmin(np.abs(st - t))])
    return s if abs(s - t) <= 0.15 * t else None


def klf_smc(mapname, M=2048, chunk=16, teacher="T2"):
    """Class-level teacher predictive p(c_{t+1} | c_1..c_t) at EVERY position of the fixed TinyStories windows (byte teacher marginalised over
    byte histories by SMC, as class_teacher_lp, recording the predictive before each resampling) -> klfid/smc_<teacher>_<map>.npy [N, 16, K]"""
    import jax
    import jax.numpy as jnp
    fn = os.path.join(KLF, f"smc_{teacher}_{mapname}.npy")
    if os.path.exists(fn):
        return np.load(fn)
    W = klf_windows()
    cm = class_map(mapname)
    C = cm[W.astype(np.int64)]
    z = np.load(teacher_file(teacher))
    p = {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(KEYS)}
    K = int(cm.max()) + 1
    arrs, meta, V = ts_meta()
    uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
    onehot = jnp.asarray(np.eye(K)[cm].T, jnp.float32)
    lu = jnp.asarray(np.log(np.maximum(uni, 1e-300)), jnp.float32)
    n = 16

    def run(Cb, key):
        B = Cb.shape[0]
        R_ = B * M
        cls = jnp.repeat(Cb, M, axis=0)
        key, k0 = jax.random.split(key)
        x = jax.random.categorical(k0, lu[None, :] + jnp.where(onehot[cls[:, 0]] > 0, 0.0, -1e30)).astype(jnp.int32)
        h = jnp.broadcast_to(p["h0"], (R_, p["h0"].shape[0]))
        lg = jnp.zeros(R_)
        ls = jnp.zeros(R_)

        def consume(h, lg, ls, x):
            leaf = jnp.concatenate([jnp.ones((R_, 1)), p["emb"][x]], -1)
            nl = jnp.linalg.norm(leaf, axis=-1)
            v = jnp.einsum("bi,bj,ijk->bk", h, leaf / nl[:, None], p["A"])
            vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
            h, lg, ls = v / vn, lg + jnp.log(vn[:, 0]), ls + jnp.log(nl)
            zz = ((h @ p["B"]) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]) * jnp.exp(ls)[:, None]
            return h, lg, ls, jax.nn.log_softmax(zz, -1)

        h, lg, ls, lpx = consume(h, lg, ls, x)
        preds = []
        for t in range(1, n + 1):
            preds.append((jnp.exp(lpx) @ onehot.T).reshape(B, M, K).mean(1))  # predictive of c_{t+1} (window index t)
            if t == n:
                break
            c = cls[:, t]
            mask = jnp.where(onehot[c] > 0, 0.0, -1e30)
            lw = jax.scipy.special.logsumexp(lpx + mask, -1)
            key, k1, k2 = jax.random.split(key, 3)
            idx = jax.random.categorical(k1, lw.reshape(B, M)[:, None, :].repeat(M, 1), axis=-1)
            src = (jnp.arange(B)[:, None] * M + idx).reshape(-1)
            h, lg, ls, lpx = h[src], lg[src], ls[src], lpx[src]
            x = jax.random.categorical(k2, lpx + mask).astype(jnp.int32)
            h, lg, ls, lpx = consume(h, lg, ls, x)
        return jnp.stack(preds, 1)  # [B, 16, K]

    f = jax.jit(run)
    out = []
    key = jax.random.PRNGKey(7)
    t0 = time.time()
    for i in range(0, len(C), chunk):
        key, k = jax.random.split(key)
        out.append(np.asarray(f(jnp.asarray(C[i:i + chunk], jnp.int32), k)))
        if i % (chunk * 10) == 0:
            log("smc", mapname, i, f"{time.time() - t0:.0f}s")
    P = np.concatenate(out).astype(np.float64)
    np.save(fn, np.log(np.maximum(P, 1e-30)))
    return np.load(fn)


def _kl(lp, lq):
    return float(np.mean(np.sum(np.exp(lp) * (lp - lq), -1)) / LN2)


def klf_byte_lp(run, step, W):
    cfg = run_cfg(run)
    model = Model(cfg)
    p = load_params(run, step)
    pj = {k: model.jnp.asarray(v, model.jnp.float32) for k, v in p.items()}
    return model.lp_all(pj, W[:, :16].astype(np.int64), 73)


def klf_ts(run, step):
    """cached TinyStories-run byte log-probs on the fixed windows"""
    fn = os.path.join(KLF, f"ts_{run}_{step}.npy")
    if not os.path.exists(fn):
        np.save(fn, klf_byte_lp(run, step, klf_windows()).astype(np.float32))
    return np.load(fn).astype(np.float64)


def project(lp_byte, cm):
    K = int(cm.max()) + 1
    P = np.exp(lp_byte) @ np.eye(K)[cm]
    return np.log(np.maximum(P, 1e-30))


def class_model_lp(run, step, C, n):
    """coarse model on class windows; window n: positions < n use the prefix, positions >= n the last n symbols."""
    cfg = run_cfg(run)
    model = Model(cfg)
    V = int(C.max()) + 1 if "enum_dist" not in cfg else int(np.load(cfg["enum_dist"])["V"])
    V = src_V(parse_src(src_of_cfg(cfg)))
    p = load_params(run, step)
    pj = {k: model.jnp.asarray(v, model.jnp.float32) for k, v in p.items()}
    if n >= 16:
        return model.lp_all(pj, C[:, :16], V)
    out = np.zeros((len(C), 16, V))
    out[:, :n] = model.lp_all(pj, C[:, :n], V)
    for t in range(n, 16):
        out[:, t] = model.lp_last(pj, C[:, t - n + 1:t + 1], V)
    return out


def law_lp(law, C, n=8):
    """enumerated window law's conditionals on class windows (window n: prefix marginals, then the last n symbols)."""
    z = np.load(os.path.join(CACHE, "enum", f"{law}.npz"))
    P, V = np.asarray(z["P"], np.float64), int(z["V"])
    P = P / P.sum()
    out = np.zeros((len(C), 16, V))
    for t in range(16):
        L_ = min(t + 1, n)
        Pm = P.reshape(V ** (L_ + 1), -1).sum(1).reshape(V ** L_, V)
        Pm = Pm / np.maximum(Pm.sum(1, keepdims=True), 1e-300)
        ctx = C[:, t - L_ + 1:t + 1].astype(np.int64)
        out[:, t] = np.log(np.maximum(Pm[np.ravel_multi_index(ctx.T, (V,) * L_)], 1e-30))
    return out


KLF_RUNGS = {  # rung: (run, twin TS run, map or None, window, target kind, target name)
    "L2": ("r3_st_T2_eps0.1", TS0, None, 16, "byte", "T2"),
    "L3": ("r3_st_T1_eps0.1_s1", TS1, None, 16, "byte", "T1"),
    "L4a": ("r3_L4_A64c32_eps0.1", TS0, None, 16, "byte", "A64"),
    "L4b": ("r3_L4_A32c16_eps0.1", TS0, None, 16, "byte", "A32"),
    "L4c": ("r3_L4_A16c8_eps0.1", TS0, None, 16, "byte", "A16"),
    "Ls-untied": ("r3_Ls_T1_untied_s1", TS1, None, 16, "byte", "T1"),
    "Ls-mse": ("r3_Ls_T1_mse_s1", TS1, None, 16, "byte", "T1"),
    "L5a": ("r3_L5_T2c64_K32_eps0.1", TS0, "A16K32", 16, "smc", "T2"),
    "L5b": ("r3_L5_T2c64_K16_eps0.1", TS0, "A16K16", 16, "smc", "T2"),
    "L5c": ("r3_L5_T2c64_K4_eps0.1", TS0, "A16K4", 16, "smc", "T2"),
    "L6": ("r3_L6_T2c64_K4_eps0.1_n8", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L6-c32": ("r3_L6_T2c32_K4_eps0.1_n8", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L6-c16": ("r3_L6_T2c16_K4_eps0.1_n8", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L7-gd": ("r3_L7_T2K4w8_c32_gd_eps0.1", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L7-sgd": ("r3_L7_T2K4w8_c32_sgd_eps0.1", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L8-untied": ("r3_L8_T2K4w8_c32_untied_eps0.1", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L8-mse": ("r3_L8_T2K4w8_c32_mse_eps0.1", TS0, "A16K4", 8, "law", "T2K4w8"),
    "L8-definit": ("r3_L8_T2K4w8_c32_definit_eps0.1", TS0, "A16K4", 8, "law", "T2K4w8"),
}


def klf_rung(rid):
    run, twin, mp, n, tk, tname = KLF_RUNGS[rid]
    W = klf_windows()
    other = TS1 if twin == TS0 else TS0
    cm = class_map(mp) if mp else None
    C = cm[W.astype(np.int64)] if mp else None
    if tk == "byte":
        z = np.load(teacher_file(tname))
        pT = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}
        model = Model({"model": "mpslm", "loss": "ce"})
        tgt = model.lp_all({k: model.jnp.asarray(v, model.jnp.float32) for k, v in pT.items()}, W[:, :16].astype(np.int64), 73)
    elif tk == "smc":
        tgt = klf_smc(mp)
    else:
        tgt = law_lp(tname, C, n)
    rows = {}
    for t in KLF_STEPS:
        s_m, s_t, s_o = nearest(run, t), nearest(twin, t), nearest(other, t)
        if s_m is None or s_t is None:
            continue
        lt = klf_ts(twin, s_t)
        lo = klf_ts(other, s_o) if s_o else None
        if mp:
            lt, lo = project(lt, cm), (project(lo, cm) if lo is not None else None)
            lm = class_model_lp(run, s_m, C, n)
        else:
            lm = klf_byte_lp(run, s_m, W)
        rows[f"{t // 1000}k"] = dict(kl_ts_model=_kl(lt, lm), kl_seed_noise=(_kl(lt, lo) if lo is not None else None),
                                     kl_floor_ts_target=_kl(lt, tgt), kl_target_model=_kl(tgt, lm), steps=[s_m, s_t, s_o])
    out = dict(rung=rid, run=run, twin=twin, map=mp, window=n, target=f"{tk}:{tname}", curve=rows)
    jdump(out, os.path.join(KLF, f"rung_{rid}.json"))
    log(rid, {k: {a: round(b, 4) for a, b in v.items() if isinstance(b, float)} for k, v in rows.items()})
    return out


if __name__ == "__main__" and sys.argv[1] == "klfsmc":
    klf_windows()
    klf_smc(sys.argv[2])
if __name__ == "__main__" and sys.argv[1] == "klfrung":
    for r in sys.argv[2:]:
        klf_rung(r)


def klf_assemble():
    out = {"_method": "Fixed set of 2000 TinyStories val windows (seed 4242), all 16 positions. Byte rungs: KL(TS twin(t) || model(t)) per next byte. "
                      "Class rungs: text mapped to classes; TS next-byte prediction (full byte context) projected onto classes by summing byte "
                      "probabilities; coarse model predicts from the class context (window-8 rungs: the last 8 classes). Yardsticks on the same "
                      "windows, projected identically: seed noise = KL(TS twin || other TS seed); floor = KL(TS twin || the rung's own target) "
                      "(byte teacher / class-level teacher by SMC, M=2048, T2 byte teacher marginalised over byte histories / enumerated window-8 "
                      "law); model-to-target = KL(target || model). Twin = TS seed 0 (r3_a2_chi64_eps0.1_lr0.02) for seed-0 rungs, TS seed 1 "
                      "(r3_d_base_s1) for the seed-1 rungs (L3, untied, squared loss). Bits per symbol, averaged over positions.", "rungs": {}}
    for rid in KLF_RUNGS:
        fn = os.path.join(KLF, f"rung_{rid}.json")
        if not os.path.exists(fn):
            out["rungs"][rid] = {"status": "pending"}
            continue
        d = json.load(open(fn))
        c = d["curve"]
        last = c.get("400k") or c[list(c)[-1]]
        m, s, f_, tm = last["kl_ts_model"], last["kl_seed_noise"], last["kl_floor_ts_target"], last["kl_target_model"]
        ex = m - f_
        if m <= (s or 0):
            v = f"within TS seed noise ({m:.3f} vs {s:.3f} bits)"
        elif ex < 0:
            v = (f"closer to TS than its own target is: {m:.3f} vs floor {f_:.3f} (seed noise {s:.3f}); the target (class-level teacher) is not "
                 f"the ideal coarse predictor, so the floor is not a strict bound here")
        elif ex <= max(0.25 * (s or 0), 0.01):
            v = (f"at its information floor: {m:.3f} = floor {f_:.3f} + {ex:.3f}; the floor itself is {f_ / max(s, 1e-9):.1f}x TS seed noise "
                 f"({s:.3f}), i.e. the gap is the coarse context/target, not the dynamics")
        else:
            v = (f"above both: {m:.3f} vs seed noise {s:.3f} and floor {f_:.3f} (excess {ex:.3f} bits; model->target {tm:.3f})")
        out["rungs"][rid] = dict(run=d["run"], twin=d["twin"], map=d["map"], window=d["window"], target=d["target"], curve=c, verdict=v)
    jdump(out, os.path.join(CACHE, "kl_fidelity.json"))
    for k, v in out["rungs"].items():
        print(k, v.get("verdict", v.get("status")))
    return out


if __name__ == "__main__" and sys.argv[1] == "klfassemble":
    klf_assemble()


# ============================================================================ same-size TinyStories twins for the small-chi students
SC = {32: dict(ts=("r3_TS_chi32_s0", "r3_TS_chi32_s1"), st=("r3_L4_A64c32_eps0.1", "r3_L4_A64c32_eps0.1_s1"), old=0.241),
      16: dict(ts=("r3_TS_chi16_s0", "r3_TS_chi16_s1"), st=("r3_L4_A32c16_eps0.1", "r3_L4_A32c16_eps0.1_s1"), old=0.589)}


def smallchi_analyse():
    W = klf_windows()
    out = {"a_checklist": {}, "b_kl": {}, "c_rebaseline": {}, "verdicts": {}}
    pick = lambda o: dict(ell_at=o["C1"]["ell_at"], ell_slope_40_130k=o["C1"]["ell_slope_40_130k"], ell_slope_130k_end=o["C1"]["ell_slope_130k_end"],
                          gain4_at=o["C1"]["gain4_at"], gain_final_by_k=o["C1"]["gain_final_by_k"], C1=o["C1"]["verdict"],
                          t50_by_k=o["C2"]["t50_by_k"], dln_t50_dk=o["C2"].get("dln_t50_dk_k1to4"), final_bits=o["C0"]["final_bits"])
    for r in ("r3_a2_chi64_eps0.1_lr0.02", "r3_d_base_s1", "r3_c_rankfix22k") + SC[32]["ts"] + SC[16]["ts"] + SC[32]["st"] + SC[16]["st"]:
        try:
            out["a_checklist"][r] = pick(checklist(r))
        except Exception as ex:
            out["a_checklist"][r] = {"error": repr(ex)[:200]}
    for chi, d in SC.items():
        rows = {}
        for t in KLF_STEPS:
            row = {}
            for s in (0, 1):
                tw, st = d["ts"][s], d["st"][s]
                a, b = nearest(tw, t), nearest(st, t)
                if a and b:
                    row[f"kl_twin_student_s{s}"] = _kl(klf_ts(tw, a), klf_byte_lp(st, b, W))
            a, b = nearest(d["ts"][0], t), nearest(d["ts"][1], t)
            if a and b:
                row["seed_noise_same_chi"] = _kl(klf_ts(d["ts"][0], a), klf_ts(d["ts"][1], b))
            a, b = nearest(TS0, t), nearest(TS1, t)
            row["seed_noise_chi64"] = _kl(klf_ts(TS0, a), klf_ts(TS1, b))
            rows[f"{t // 1000}k"] = row
        out["b_kl"][f"chi{chi}"] = rows
        late = [rows[k] for k in ("100k", "200k", "400k") if k in rows]
        flags = [r_[f"kl_twin_student_s{s}"] <= r_["seed_noise_same_chi"] for r_ in late for s in (0, 1)
                 if f"kl_twin_student_s{s}" in r_ and "seed_noise_same_chi" in r_]
        out["verdicts"][f"chi{chi}"] = ("faithful" if flags and all(flags) else "unfaithful" if flags and not any(flags) else "partial") + \
            f" ({sum(flags)}/{len(flags)} late points at or below same-chi seed noise)"
        r4 = rows.get("400k", {})
        out["c_rebaseline"][f"chi{chi}"] = dict(old_distance_to_chi64_TS=d["old"], same_size_twin_s0=r4.get("kl_twin_student_s0"),
                                                same_size_twin_s1=r4.get("kl_twin_student_s1"), same_chi_seed_noise=r4.get("seed_noise_same_chi"),
                                                fraction_removed_s0=(1 - r4["kl_twin_student_s0"] / d["old"]) if "kl_twin_student_s0" in r4 else None)
    jdump(out, os.path.join(CACHE, "smallchi_results.json"))
    print(json.dumps({k: out[k] for k in ("b_kl", "c_rebaseline", "verdicts")}, default=_jdef, indent=0)[:4000])
    return out


if __name__ == "__main__" and sys.argv[1] == "smallchi":
    smallchi_analyse()
