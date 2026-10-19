"""Student-teacher test of the slow regime (report 3, SLOW_PLAN Phase S): train the r3_a2 student recipe (tied MPS LM, chi 64,
plain SGD lr 0.02, batch 512, small balanced init) on FRESH windows sampled every step from a fixed teacher MPS LM, so the data
distribution is known exactly (per-sample teacher conditionals; infinite data).

python report3/stuteach.py validate T [N]        CPU: sampler == mpslm_apply logits; empirical log-loss on own samples == mean entropy
python report3/stuteach.py stats T               CPU: exact-teacher statistics (entropy by position, lag MI / correlation operator,
                                                  conditional n-gram decrements, Lyapunov spectra, Tucker spectra) -> _dyn/stuteach/stats_T.json
python report3/stuteach.py sets T                CPU: evaluation sets built from teacher samples (same definitions as slow.py /
                                                  slow_hmany.py on TinyStories) -> _dyn/stuteach/sets_T.npz
python report3/stuteach.py eval RUN [W K]        CPU: metrics at every checkpoint of RUN (worker K of W) -> _dyn/stuteach/eval/RUN.*.json
python report3/stuteach.py analyse               CPU -> report3/data/stuteach.json

Teachers (report3/data/_dyn/stuteach/teachers/):
  T1  final state (400k) of r3_a2_chi64_eps0.1_lr0.02: tied chi 64, the student recipe itself (realisable).
  T2  txt_mps_chi128_ce_lr0.001: tied chi 128, Adam, every-position CE, copy init (40k steps; 1.10 bits/byte on TinyStories).
A teacher defines the law of a 17-byte window: x_1 ~ TinyStories train unigram (the model never predicts the first byte of a
window), then x_{t+1} ~ softmax(z_t) with z_t the teacher's logits after x_1..x_t (models.mpslm_sample). The student's every-
position CE then equals E[H_teacher] + KL(teacher || student) averaged over positions, with exact per-prefix teacher entropies.
"""
import json
import os
import sys
import time

# every stuteach.py subcommand is a CPU job: single-threaded BLAS / XLA, set before numpy / jax are imported
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_dyn", "stuteach")
TEACH = os.path.join(CACHE, "teachers")
OUT = os.path.join(HERE, "data", "stuteach.json")
LN2 = np.log(2.0)
KEYS = ("A", "B", "emb", "h0")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cpu_env():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)


def load_np(path):
    z = np.load(path)
    return {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}


def teacher_path(T):
    """T1 / T2, or a controlled-memory variant 'T1m4' (= T1 with every conditional on the last 4 bytes only)."""
    return os.path.join(TEACH, f"{T.split('m')[0]}.npz")


def teacher_markov(T):
    return int(T.split("m")[1]) if "m" in T else None


def ts_unigram():
    import data as D
    arrs, meta = D.load_text()
    V = len(meta["vocab"])
    return np.bincount(arrs["train"], minlength=V) / len(arrs["train"]), meta


class Sampler:
    """Teacher windows with exact per-step log-probs (jitted, fixed batch)."""

    def __init__(self, T, bs=4096, n=16):
        import jax
        import jax.numpy as jnp
        import models as M
        self.jax, self.jnp = jax, jnp
        z = np.load(teacher_path(T))
        self.p = {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(KEYS)}
        uni, self.meta = ts_unigram()
        x1l = jnp.asarray(np.where(uni > 0, np.log(np.maximum(uni, 1e-300)), -1e9), jnp.float32)
        self.bs, self.n = bs, n
        mk = teacher_markov(T)
        self.f = jax.jit(lambda k: (M.mpslm_sample_markov(self.p, k, bs, n, x1l, mk, 1.0, return_lp=True) if mk
                                    else M.mpslm_sample(self.p, k, bs, n, x1l, 1.0, return_lp=True)))

    def draw(self, N, seed):
        """N windows [N, n+1] int32 and log-probs [N, n, V] float32 (row t = law of x_{t+1})."""
        W, L = [], []
        key = self.jax.random.PRNGKey(seed)
        for i in range(0, N, self.bs):
            key, k = self.jax.random.split(key)
            w, lp = self.f(k)
            W.append(np.asarray(w))
            L.append(np.asarray(lp))
        return np.concatenate(W)[:N], np.concatenate(L)[:N]


def lsm(Z):
    Z = Z - Z.max(-1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(-1, keepdims=True))


# ============================================================================ validate (CPU)
def validate(T, N=200000):
    cpu_env()
    import jax.numpy as jnp
    import models as M
    S = Sampler(T)
    t0 = time.time()
    W, LP = S.draw(N, seed=12345)
    log(T, "sampled", W.shape, f"{time.time() - t0:.0f}s")
    # (a) the sampler's per-step distributions are the model's own logits on the sampled window
    f = __import__("jax").jit(lambda x: M.mpslm_apply(S.p, x))
    nchk = 8192
    Z = np.concatenate([np.asarray(f(jnp.asarray(W[i:i + 4096, :16]))) for i in range(0, nchk, 4096)])
    lpa = lsm(Z.astype(np.float64))
    dmax = float(np.abs(lpa - LP[:nchk]).max())
    P = np.exp(LP[:nchk].astype(np.float64))
    tv = float(0.5 * np.abs(np.exp(lpa) - P).sum(-1).max())
    # (b) empirical log-loss of the teacher on its own samples == mean entropy, by position
    LPd = LP.astype(np.float64)
    nll = -np.take_along_axis(LPd, W[:, 1:, None].astype(np.int64), -1)[..., 0]  # [N, 16] nats
    ent = -(np.exp(LPd) * LPd).sum(-1)
    d = nll - ent  # zero-mean per prefix
    pos = dict(nll_bits=(nll.mean(0) / LN2).round(5).tolist(), ent_bits=(ent.mean(0) / LN2).round(5).tolist(),
               diff_bits=(d.mean(0) / LN2).round(5).tolist(), se_bits=(d.std(0) / np.sqrt(N) / LN2).round(5).tolist(),
               z=(d.mean(0) / (d.std(0) / np.sqrt(N))).round(2).tolist())
    dm = d.mean(1)
    out = dict(teacher=T, N=N, logprob_maxabs_diff_vs_mpslm_apply=dmax, tv_max=tv,
               mean_nll_bits=float(nll.mean() / LN2), mean_entropy_bits=float(ent.mean() / LN2),
               diff_bits=float(dm.mean() / LN2), diff_se_bits=float(dm.std() / np.sqrt(N) / LN2),
               z=float(dm.mean() / (dm.std() / np.sqrt(N))), by_position=pos,
               last_pos_entropy_bits=float(ent[:, -1].mean() / LN2))
    # (c) teacher on TinyStories val windows (every position) for comparison
    import data as D
    arrs, meta = D.load_text()
    val = arrs["val"]
    vp = D.text_eval_positions(val, 16, 20000, seed=1)
    VX, VY = D.text_windows(val, vp, 16)
    Zt = np.concatenate([np.asarray(f(jnp.asarray(VX[i:i + 4096].astype(np.int32)))) for i in range(0, len(VX), 4096)])
    nxt = np.concatenate([VX[:, 1:], VY[:, None]], 1).astype(np.int64)
    lt = lsm(Zt.astype(np.float64))
    ce_ts = -np.take_along_axis(lt, nxt[..., None], -1)[..., 0]
    out["ts_val_ce_bits_by_position"] = (ce_ts.mean(0) / LN2).round(4).tolist()
    out["ts_val_ce_bits_mean"] = float(ce_ts.mean() / LN2)
    out["ts_val_teacher_entropy_bits_by_position"] = (-(np.exp(lt) * lt).sum(-1).mean(0) / LN2).round(4).tolist()
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(os.path.join(CACHE, f"validate_{T}.json"), "w"))
    log(json.dumps({k: v for k, v in out.items() if k != "by_position"}))
    log("by position", json.dumps(pos))
    # a few decoded samples
    voc = meta["vocab"]
    for w in W[:6]:
        print(repr("".join(voc[i] if len(voc[i]) == 1 else "|" for i in w)))
    return out


# ============================================================================ pools of teacher windows (CPU)
def pool(T, shard, nshard, N):
    """Teacher windows for the statistics and the evaluation sets: N windows per shard (seed 1000 + shard), uint8 tokens [N, 17]
    and the exact per-step entropies [N, 16] (nats) -> _dyn/stuteach/pool_T_shard.npz."""
    cpu_env()
    S = Sampler(T, bs=8192)
    W, H = [], []
    t0 = time.time()
    seed = 1000 + int(shard)
    import jax
    key = jax.random.PRNGKey(seed)
    for i in range(0, N, S.bs):
        key, k = jax.random.split(key)
        w, lp = S.f(k)
        lp = np.asarray(lp, np.float64)
        W.append(np.asarray(w, np.uint8))
        H.append((-(np.exp(lp) * lp).sum(-1)).astype(np.float32))
        if i % (S.bs * 50) == 0:
            log(T, shard, i, f"{time.time() - t0:.0f}s")
    W, H = np.concatenate(W)[:N], np.concatenate(H)[:N]
    np.savez(os.path.join(CACHE, f"pool_{T}_{shard}.npz"), W=W, H=H)
    log(T, shard, "pool done", W.shape, f"{time.time() - t0:.0f}s")


def load_pool(T, nmax=None):
    if T == "TS":  # TinyStories train windows (random positions, the training law)
        import data as D
        arrs, _ = D.load_text()
        tr = arrs["train"]
        rng = np.random.default_rng(77)
        n = nmax or 10_000_000
        pos = rng.integers(0, len(tr) - 17, n)
        return tr[pos[:, None] + np.arange(17)].astype(np.uint8), None
    fs = sorted(f for f in os.listdir(CACHE) if f.startswith(f"pool_{T}_") and f.endswith(".npz"))
    W, H = [], []
    for f in fs:
        z = np.load(os.path.join(CACHE, f))
        W.append(z["W"])
        H.append(z["H"])
    W, H = np.concatenate(W), np.concatenate(H)
    return (W[:nmax], H[:nmax]) if nmax else (W, H)


# ============================================================================ exact / large-sample teacher statistics (CPU)
def transfer(p):
    """Byte transfer matrices M_x = sum_j leaf_j(x) A[:, j, :] with the normalised leaf [1, e(x)] / |.| (h <- h M_x)."""
    L = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return np.einsum("xj,ijk->xik", L, p["A"])


def lyap_stream(Ms, seq, k=None, burn=200):
    """QR Lyapunov exponents (nats/byte) of h <- h M_x along a byte stream (as slow.py _lyap_one, all k exponents)."""
    chi = Ms.shape[1]
    k = k or chi
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((chi, k)))[0]
    acc = np.zeros(k)
    for x in seq[:burn]:
        Q, _ = np.linalg.qr(Ms[x].T @ Q)
    for x in seq[burn:]:
        Q, R = np.linalg.qr(Ms[x].T @ Q)
        acc += np.log(np.abs(np.diag(R)) + 1e-300)
    return acc / (len(seq) - burn)


def lyap_windows(Ms, W, k=8, burn=4):
    """Finite-time exponents inside 17-byte windows (teacher samples): burn-in on bytes 1..burn, average over the rest."""
    chi = Ms.shape[1]
    acc, n = np.zeros(k), 0
    Q0 = np.linalg.qr(np.random.default_rng(0).standard_normal((chi, k)))[0]
    for w in W:
        Q = Q0
        for x in w[:burn]:
            Q, _ = np.linalg.qr(Ms[x].T @ Q)
        for x in w[burn:]:
            Q, R = np.linalg.qr(Ms[x].T @ Q)
            acc += np.log(np.abs(np.diag(R)) + 1e-300)
            n += 1
    return acc / n


def ts_stream(n=8200):
    import data as D
    arrs, _ = D.load_text()
    return arrs["val"][100000:100000 + n].astype(np.int64)  # = slow.py's Lyapunov stream


def tucker_spectra(p, ce=True):
    A = p["A"]
    B = p["B"] - p["B"].mean(1, keepdims=True) if ce else p["B"]
    E = p["emb"] - p["emb"].mean(0, keepdims=True)
    sv = lambda M: np.linalg.svd(M, compute_uv=False)
    return dict(A_out=sv(A.transpose(2, 0, 1).reshape(A.shape[2], -1)), A_in=sv(A.reshape(A.shape[0], -1)),
                A_leg=sv(A.transpose(1, 0, 2).reshape(A.shape[1], -1)), B=sv(B), emb_c=sv(E))


def window_ngram(W, V, K=10):
    """Witten-Bell n-gram tables (ngram.NGram layout) from WINDOWS: only (context, next) pairs inside a window (no
    cross-window contexts), all positions."""
    from ngram import NGram
    ng = NGram.__new__(NGram)
    ng.V, ng.K = V, K
    a = W.astype(np.int64)
    ng.uni = (np.bincount(a[:, 1:].ravel(), minlength=V) + 1) / (a[:, 1:].size + V)
    ng.tables = []
    for k in range(1, K):
        c = np.zeros((a.shape[0], a.shape[1] - k), np.int64)
        for i in range(k):
            c = c * V + a[:, i:a.shape[1] - k + i]
        pair = (c * V + a[:, k:]).ravel()
        pu, pc = np.unique(pair, return_counts=True)
        cu, cstart = np.unique(pu // V, return_index=True)
        n1 = np.diff(np.append(cstart, len(pu)))
        ccnt = np.add.reduceat(pc, cstart)
        ng.tables.append((cu, ccnt, n1, pu, pc))
        log(f"  window n-gram order {k + 1}: {len(cu)} contexts")
    return ng


def lag_stats(W, V, dmax=16):
    """Plug-in pairwise MI (bits) between bytes d apart inside windows (pooled over positions) and the singular values of the
    whitened lag-d correlation operator D_a^-1/2 (P_ab - p_a p_b) D_b^-1/2 (canonical correlations of the one-hot codes)."""
    a = W.astype(np.int64)
    out = {}
    for d in range(1, min(dmax, a.shape[1] - 1) + 1):
        code = (a[:, :-d] * V + a[:, d:]).ravel()
        P = np.bincount(code, minlength=V * V).reshape(V, V).astype(np.float64)
        P /= P.sum()
        pa, pb = P.sum(1), P.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mi = np.nansum(np.where(P > 0, P * np.log2(P / np.outer(pa, pb)), 0))
            C = (P - np.outer(pa, pb)) / np.sqrt(np.outer(np.maximum(pa, 1e-300), np.maximum(pb, 1e-300)))
        C[~np.isfinite(C)] = 0
        sv = np.linalg.svd(C, compute_uv=False)
        out[str(d)] = dict(mi_bits=float(mi), cancorr_top=sv[:8].round(5).tolist(), chi2=float((sv ** 2).sum()))
    return out


def stats(T):
    cpu_env()
    import data as D
    arrs, meta = D.load_text()
    V = len(meta["vocab"])
    res = dict(teacher=T)
    W, H = load_pool(T, 10_000_000)
    log(T, "pool", W.shape)
    if H is not None:
        res["entropy_bits_by_position"] = (H.mean(0) / LN2).round(5).tolist()
        res["entropy_bits_mean"] = float(H.mean() / LN2)
        res["entropy_bits_last"] = float(H[:, -1].mean() / LN2)
        res["entropy_rate_bits_est"] = float(H[:, -4:].mean() / LN2)
    res["lag"] = lag_stats(W, V)
    log(T, "lag MI", {d: round(v["mi_bits"], 4) for d, v in res["lag"].items()})
    # conditional n-gram decrements at the last position, same estimator on teacher samples and TinyStories windows
    ng = window_ngram(W, V, 10)
    full = ng.tables
    if T == "TS":
        import data as D_
        val = arrs["val"]
        vp = D_.text_eval_positions(val, 16, 20000, seed=1)
        x, y = D_.text_windows(val, vp, 16)
        P_true = None
    else:
        Sm = Sampler(T)
        Wv, LPv = Sm.draw(20000, seed=999)
        x, y = Wv[:, :16], Wv[:, 16]
        P_true = np.exp(LPv[:, -1].astype(np.float64))
    x, y = x.astype(np.int64), y.astype(np.int64)
    bits, xent = [], []
    for k in range(10):
        ng.tables = full[:k]
        P = ng.predict(x[:, 16 - k:]) if k > 0 else np.tile(ng.uni, (len(y), 1))
        bits.append(float(-np.log2(P[np.arange(len(y)), y]).mean()))
        if P_true is not None:
            xent.append(float(-(P_true * np.log2(np.maximum(P, 1e-300))).sum(1).mean()))
    res["ngram_bits_k_last"] = bits
    res["ngram_dH"] = (np.array(bits[:-1]) - np.array(bits[1:])).round(5).tolist()
    kk = np.arange(1, 10)
    dH = np.array(res["ngram_dH"])
    m = (kk >= 3) & (dH > 0)
    res["kappa_nats_per_byte_k3to9"] = float(-np.polyfit(kk[m], np.log(dH[m]), 1)[0])
    if P_true is not None:
        res["ngram_xent_bits_k_last_RB"] = xent
        res["exact_H_last_bits_on_eval"] = float(-(P_true * np.log2(np.maximum(P_true, 1e-300))).sum(1).mean())
        res["gain_beyond_k_exact_bits"] = (np.array(xent) - res["exact_H_last_bits_on_eval"]).round(5).tolist()
    log(T, "ngram bits", np.round(bits, 4), "kappa", res["kappa_nats_per_byte_k3to9"])
    # transfer-family Lyapunov spectra and Tucker spectra of the teacher itself
    if T != "TS":
        p = load_np(teacher_path(T))
        Ms = transfer(p)
        ly = lyap_stream(Ms, ts_stream())
        lw = lyap_windows(Ms, W[:3000].astype(np.int64))
        res["lyap_ts_stream"] = ly.round(5).tolist()
        res["gap_ts_stream"] = float(ly[0] - ly[1])
        res["ell_ts_stream"] = float(1 / (ly[0] - ly[1]))
        res["lyap_own_windows_top8"] = lw.round(5).tolist()
        res["gap_own_windows"] = float(lw[0] - lw[1])
        uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
        w = np.sort(np.abs(np.linalg.eigvals(np.einsum("x,xij->ij", uni, Ms))))[::-1]
        res["mbar_rel2"] = float(w[1] / w[0])
        res["tucker_trained"] = {k: v.round(6).tolist() for k, v in tucker_spectra(p).items()}
        import jax.numpy as jnp
        import gauge as GA
        pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
        pj["B"] = pj["B"] - jnp.mean(pj["B"], 1, keepdims=True)
        pm, info = GA.min_norm_chain(pj, iters=2000, affine=True)
        res["tucker_minnorm"] = {k: v.round(6).tolist() for k, v in tucker_spectra({k: np.asarray(v, np.float64) for k, v in pm.items()}).items()}
        res["minnorm_info"] = {k: float(v) for k, v in info.items() if np.ndim(v) == 0}
        log(T, "gap", res["gap_ts_stream"], "ell", res["ell_ts_stream"], "own-window gap", res["gap_own_windows"])
    json.dump(res, open(os.path.join(CACHE, f"stats_{T}.json"), "w"))
    log(T, "stats done")


# ============================================================================ per-checkpoint own-distribution metrics (CPU)
def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def eval_sets(T):
    """Fixed probe windows with the teacher's exact log-probs: 4000 teacher samples (seed 777) and 4000 TinyStories val windows."""
    fn = os.path.join(CACHE, f"evalsets_{T}.npz")
    if os.path.exists(fn):
        return dict(np.load(fn))
    import jax.numpy as jnp
    import models as M
    import data as D
    Sm = Sampler(T)
    Wt, LPt = Sm.draw(4000, seed=777)
    arrs, _ = D.load_text()
    val = arrs["val"]
    vp = D.text_eval_positions(val, 16, 4000, seed=5)
    VX, VY = D.text_windows(val, vp, 16)
    Ws = np.concatenate([VX, VY[:, None]], 1).astype(np.int32)
    f = __import__("jax").jit(lambda x: M.mpslm_apply(Sm.p, x))
    LPs = lsm(np.concatenate([np.asarray(f(jnp.asarray(Ws[i:i + 2000, :16]))) for i in range(0, 4000, 2000)]).astype(np.float64))
    mk = teacher_markov(T)
    if mk:  # controlled-memory teacher: position t conditions on the last mk bytes only
        for t in range(mk, 16):
            Zt = np.asarray(M.mpslm_apply(Sm.p, jnp.asarray(Ws[:, t - mk + 1:t + 1]), all_positions=False))
            LPs[:, t] = lsm(Zt.astype(np.float64))
    out = dict(Wt=Wt, LPt=LPt.astype(np.float32), Ws=Ws, LPs=LPs.astype(np.float32))
    np.savez(fn, **out)
    return out


def eval_run(run, T="T1", nw=1, wk=0):
    cpu_env()
    import jax
    import jax.numpy as jnp
    import models as M
    od = os.path.join(CACHE, "eval")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}__{T}.w{wk}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    E = eval_sets(T)
    seq = ts_stream()
    Wl = E["Wt"][:1000].astype(np.int64)
    f = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    st = [s_ for i, s_ in enumerate(ckpt_steps(run)) if i % nw == wk]
    t0 = time.time()
    for s_ in st:
        if str(s_) in res:
            continue
        p = load_np(os.path.join(RESULTS, run, f"ckpt_{s_}.npz"))
        pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
        r = {}
        for nm, W, LP in (("teacher", E["Wt"], E["LPt"]), ("ts", E["Ws"], E["LPs"])):
            Z = np.concatenate([np.asarray(f(pj, jnp.asarray(W[i:i + 2000, :16]))) for i in range(0, len(W), 2000)])
            lq = lsm(Z.astype(np.float64))
            lp = LP.astype(np.float64)
            kl = (np.exp(lp) * (lp - lq)).sum(-1)  # nats [N, 16]
            ce = -np.take_along_axis(lq, W[:, 1:, None].astype(np.int64), -1)[..., 0]
            r[f"kl_{nm}"] = (kl.mean(0) / LN2).round(6).tolist()
            r[f"ce_{nm}"] = (ce.mean(0) / LN2).round(6).tolist()
        Ms = transfer(p)
        ly = lyap_stream(Ms, seq, k=6)
        r["lyap_ts"] = ly.round(6).tolist()
        r["lyap_win"] = lyap_windows(Ms, Wl, k=6).round(6).tolist()
        res[str(s_)] = r
        if time.time() - t0 > 60:
            json.dump(res, open(fn, "w"))
            t0 = time.time()
    json.dump(res, open(fn, "w"))
    log(run, T, "eval worker", wk, "done", len(res))


def load_eval(run, T="T1"):
    od = os.path.join(CACHE, "eval")
    res = {}
    for f in os.listdir(od):
        if f.startswith(f"{run}__{T}.w"):
            res.update(json.load(open(os.path.join(od, f))))
    st = sorted(int(k) for k in res)
    out = {"steps": np.array(st)}
    for k in res[str(st[0])]:
        out[k] = np.array([res[str(s_)][k] for s_ in st])
    return out


# ============================================================================ re-use of the TinyStories measurement code (CPU parts)
TS_RUNS = {e: f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")}


def quanta_family(tag, runs):
    """report3/quanta.py analyse() for RUNS (first = reference of cross_eps; ties in eps keep this order), with the absolute
    thresholds of the TinyStories eps-0.1 run (quanta.json abs_thr; same init) -> _dyn/stuteach/quanta_TAG.json."""
    import quanta as Q
    thr = json.load(open(Q.OUT))["abs_thr"]
    results, traces, evs_all, segs_all = {}, {}, {}, {}
    lad = Q.ladder()
    for run in runs:
        R, t, evs, segs = Q.analyse(run, thr)
        R["ladder"] = Q.ladder_compare(t, lad, thr)
        results[run], traces[run], evs_all[run], segs_all[run] = R, t, evs, segs
        log(tag, run, R["n_increments"][Q.PRIMARY], "increments", len(segs), "segments")
    out = dict(primary_rule=Q.PRIMARY, abs_thr=thr, runs_order=list(runs))
    out["cross_eps"] = Q.cross_eps(results, traces, evs_all, segs_all)
    out["runs"] = results
    try:
        out["_notes"] = Q.notes(out)
    except Exception as ex:
        out["_notes"] = [f"quanta.notes failed: {ex!r}"]
    json.dump(Q.r3(out), open(os.path.join(CACHE, f"quanta_{tag}.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    log("quanta", tag, "written")


def unsup_family(tag, runs, pairs):
    """report3/unsup_quanta.py analyse_run for RUNS (label-free switch-on components, cards) and cross_eps for each (a, b) in
    PAIRS (a = reference) -> _dyn/stuteach/unsup_TAG.json."""
    import unsup_quanta as UQ
    cx = UQ.Ctx()
    import quanta as Q
    thr = json.load(open(Q.OUT))["abs_thr"]
    res, keep = {}, {}
    for run in runs:
        res[run], keep[run] = UQ.analyse_run(run, cx, thr)
    ce = {}
    for a_, b_ in pairs:
        try:
            ce[f"{a_}->{b_}"] = UQ.cross_eps(keep[a_], keep[b_], res[a_], res[b_])
        except Exception as ex:
            ce[f"{a_}->{b_}"] = {"error": repr(ex)}
    json.dump(UQ.r4(dict(cross=ce, runs=res)), open(os.path.join(CACHE, f"unsup_{tag}.json"), "w"), ensure_ascii=False,
              separators=(",", ":"))
    log("unsup", tag, "written")


def nonlocal_family(tag, runs):
    """report3/nonlocal.py analyse with RUNS appended to its SGD run list -> _dyn/stuteach/nonlocal_TAG.json."""
    import importlib.util
    sp = importlib.util.spec_from_file_location("nl_mod", os.path.join(HERE, "nonlocal.py"))
    NL = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(NL)
    for r in runs:
        if r not in NL.SGD_RUNS:
            NL.SGD_RUNS.append(r)
    NL.OUT = os.path.join(CACHE, f"nonlocal_{tag}.json")
    NL.analyse()
    log("nonlocal", tag, "written")


def hmany(tag, runs):
    """report3/slow_hmany.py HM-1 units (+ seed jitter if a second run is given), margin v3 (P2b) and tracked Tucker directions
    (HM-4) on RUNS[0], with its CACHE redirected to _dyn/stuteach/hmany_TAG (contexts = the nonlocal.py 5,000 TinyStories val
    contexts, read from the nonlocal eval cache of each run)."""
    import slow_hmany as SH
    SH.CACHE = os.path.join(CACHE, f"hmany_{tag}")
    os.makedirs(SH.CACHE, exist_ok=True)
    SH.REF, SH.RUNS = runs[0], list(runs)
    for r in runs[1:]:  # units() reads non-reference runs from CACHE/lp_<run>.npz: write it from the nonlocal eval cache
        st_, lp_ = SH.load_lp(r)
        np.savez(os.path.join(SH.CACHE, f"lp_{r}.npz"), steps=st_, lp=lp_.astype(np.float16))
    out = dict(units=SH.units())
    out["margin_v3_context"] = SH.margin_v3(runs[0], "context")
    out["margin_v3_group"] = SH.margin_v3(runs[0], "group")
    out["tucker"] = {leg: {k: v for k, v in d.items() if k != "per_direction"} for leg, d in SH.tucker(runs[0])["legs"].items()}
    json.dump(out, open(os.path.join(CACHE, f"hmany_{tag}.json"), "w"), default=float)
    log("hmany", tag, "written")


def fit_shift_rescale(t_ref, y_ref, t, y, t_lo, t_hi):
    """Collapse y(t) onto y_ref by an absolute time shift (y_ref(t - D)) or a rescale (y_ref(t / k)); rms of each best fit."""
    m = (t >= t_lo) & (t <= t_hi)
    ts, ys = t[m], y[m]
    f = lambda tt: np.interp(np.log(np.maximum(tt, 1)), np.log(t_ref), y_ref)
    shifts = np.arange(-30000, 60001, 250)
    rs = np.array([np.sqrt(np.mean((ys - f(np.maximum(ts - D_, 500))) ** 2)) for D_ in shifts])
    facs = np.exp(np.linspace(np.log(0.5), np.log(4), 300))
    rf = np.array([np.sqrt(np.mean((ys - f(ts / k_)) ** 2)) for k_ in facs])
    return dict(best_shift=float(shifts[rs.argmin()]), rms_shift=float(rs.min()), best_factor=float(facs[rf.argmin()]),
                rms_factor=float(rf.min()), rms_none=float(rs[np.argmin(np.abs(shifts))]), n=int(m.sum()))


# ============================================================================ comparison student vs TinyStories run (items 1-3)
DYN = os.path.join(HERE, "data", "dyn")


def _interp_log(st, y, t):
    st, y = np.asarray(st, float), np.asarray(y, float)
    return float(np.interp(np.log(t), np.log(np.maximum(st, 1)), y)) if st[0] <= t <= st[-1] else None


def loss_summary(run, T="T1"):
    d = json.load(open(os.path.join(DYN, f"{run}.json")))
    st, b = np.array(d["steps"], float), np.array(d["bpb_t8"], float)
    pre = b[(st >= 500) & (st <= 3000)]
    esc6 = float(st[np.argmax(b < 6.0)]) if (b < 6.0).any() else None
    esc5 = float(st[np.argmax(b < 5.0)]) if (b < 5.0).any() else None
    m = st >= 1000
    x, y = np.log(st[m]), b[m]
    rate = -np.gradient(y, x)
    o = dict(plateau_bpb=float(np.median(pre)) if len(pre) else None, escape_bpb_lt6=esc6, escape_bpb_lt5=esc5,
             loss_rate_peak_step=float(st[m][np.argmax(rate)]), loss_rate_peak=float(rate.max()),
             bpb_ts_text={f"{int(t / 1000)}k": _interp_log(st, b, t) for t in (5e3, 8e3, 10e3, 15e3, 30e3, 100e3, 200e3, 400e3, 6e5)},
             final_bpb_ts_text=float(b[-1]), final_step=float(st[-1]))
    try:
        E = load_eval(run, T)
        es = E["steps"]
        for nm in ("teacher", "ts"):
            klm, kll = E[f"kl_{nm}"].mean(1), E[f"kl_{nm}"][:, -1]
            o[f"kl_{nm}_mean_bits"] = {f"{int(t / 1000)}k": _interp_log(es, klm, t) for t in (5e3, 10e3, 15e3, 30e3, 100e3, 200e3, 400e3, 6e5)}
            o[f"kl_{nm}_last_bits"] = {f"{int(t / 1000)}k": _interp_log(es, kll, t) for t in (10e3, 30e3, 100e3, 400e3)}
            o[f"ce_{nm}_mean_bits"] = {f"{int(t / 1000)}k": _interp_log(es, E[f"ce_{nm}"].mean(1), t) for t in (10e3, 30e3, 100e3, 400e3)}
            for lo, hi in ((20e3, 100e3), (100e3, 400e3)):
                mm = (es >= lo) & (es <= hi) & (klm > 0)
                if mm.sum() > 5:
                    o[f"kl_{nm}_loglog_slope_{int(lo / 1000)}k_{int(hi / 1000)}k"] = float(np.polyfit(np.log(es[mm]), np.log(klm[mm]), 1)[0])
        g = E["lyap_ts"][:, 0] - E["lyap_ts"][:, 1]
        o["ell_ts_stream"] = {f"{int(t / 1000)}k": (1 / _interp_log(es, g, t) if _interp_log(es, g, t) else None)
                              for t in (15e3, 30e3, 60e3, 100e3, 200e3, 400e3, 6e5)}
        gw = E["lyap_win"][:, 0] - E["lyap_win"][:, 1]
        o["ell_own_windows"] = {f"{int(t / 1000)}k": (1 / _interp_log(es, gw, t) if _interp_log(es, gw, t) else None)
                                for t in (15e3, 30e3, 100e3, 400e3)}
        for lo, hi in ((40e3, 400e3), (40e3, 100e3)):
            mm = (es >= lo) & (es <= hi)
            if mm.sum() > 5:
                o[f"ell_slope_bytes_per_decade_{int(lo / 1000)}k_{int(hi / 1000)}k"] = float(np.polyfit(np.log10(es[mm]), 1 / g[mm], 1)[0])
    except Exception as ex:
        o["eval_error"] = repr(ex)
    return o


def spectra_compare(ts, st, steps=(8000, 10000, 15000, 30000, 100000, 400000)):
    a, b = json.load(open(os.path.join(DYN, f"{ts}.json"))), json.load(open(os.path.join(DYN, f"{st}.json")))
    out = {}
    for gauge in ("spec", "spec_min"):
        o = {}
        for leg in ("A_out", "A_in", "A_leg", "B", "emb_c"):
            r = {}
            for t in steps:
                ia = int(np.argmin(np.abs(np.array(a["steps"]) - t)))
                ib = int(np.argmin(np.abs(np.array(b["steps"]) - t)))
                if abs(a["steps"][ia] - t) > 0.1 * t or abs(b["steps"][ib] - t) > 0.1 * t:
                    continue
                sa, sb = np.array(a[gauge]["sv"][leg][ia]), np.array(b[gauge]["sv"][leg][ib])
                n = min(len(sa), len(sb))
                sa, sb = sa[:n], sb[:n]
                r[f"{int(t / 1000)}k"] = dict(top_ts=float(sa[0]), top_st=float(sb[0]), sum_ts=float(sa.sum()), sum_st=float(sb.sum()),
                                              median_abs_log_ratio=float(np.median(np.abs(np.log((sb + 1e-9) / (sa + 1e-9))))),
                                              corr_log=float(np.corrcoef(np.log(sa + 1e-9), np.log(sb + 1e-9))[0, 1]))
            o[leg] = r
        out[gauge] = o
    return out


def early_summary(qtag, ts, st):
    """Items 2-3 from a quanta_family(qtag, [ts, st]) file: first increments, cascade order vs the TS run, quanta Q1-Q4, bytes."""
    q = json.load(open(os.path.join(CACHE, f"quanta_{qtag}.json")))
    ce = q["cross_eps"]
    o = {}
    for run in (ts, st):
        R = q["runs"][run]
        segs = R["segments"]
        o[run] = dict(n_increments=R["n_increments"]["edge1.5"], final_ranks=R["final_ranks"]["edge1.5"],
                      first_increment=R["first_increment_per_leg"]["edge1.5"], first_increment_abs=R["first_increment_per_leg"]["abs"],
                      charge_rel_when_bpb_le4=R["charge_rel_when_bpb_le4"], step_bpb_le4=R["step_bpb_le4"], charge_rel_final=R["charge_rel_final"],
                      transit_A_out=R["transit"]["A_out"].get("in_transit_median"), transit_A_in=R["transit"]["A_in"].get("in_transit_median"),
                      quanta=[dict(lo=x["step_lo"], hi=x["step_hi"], label=x["label"], frac_bpb=x["frac_bpb"]) for x in segs[:6]],
                      byte_median_log10_width=R["byte_summary"]["median_log10_width"],
                      byte_t50_q10_q90=R["byte_summary"]["t50_q10_q90"], spearman_t50_vs_logfreq=R["byte_summary"]["spearman_t50_vs_logfreq"],
                      harm_by_class={c: v.get("median_harm_ratio") for c, v in R["byte_summary"]["by_class"].items()},
                      reset_space=R["features"]["reset_space"], lag2=R["features"].get("lag2"),
                      reset_frac_after_A_out_saturates=R["reset_vs_ranks"].get("frac_rise_after_A_out_saturates"),
                      gram_motion_late=R["gram_motion"].get("late_100k_end"))
    for rule in ("abs", "edge1.5"):
        if st in ce.get(rule, {}):
            c = ce[rule][st]
            o[f"cross_{rule}"] = {k: c[k] for k in ("n_common", "kendall_tau", "kendall_tau_first40", "median_ratio", "ratio_q10_q90",
                                                    "median_ratio_first20", "median_shift_first20")}
            o[f"cross_{rule}"]["per_leg_first_ratio"] = {l: v["first_ratio"] for l, v in c["per_leg"].items()}
    if st in ce.get("byte_t50_across_eps", {}):
        o["byte_t50_vs_ts"] = ce["byte_t50_across_eps"][st]
    if st in ce.get("segment_match_to_ref", {}):
        sm = ce["segment_match_to_ref"][st]
        o["segment_match"] = dict(kendall_tau_vs_own_order=sm.get("kendall_tau_vs_own_order"),
                                  first6=[(x["label"][:60], x["ref_segment"], x["sim"]) for x in sm["match"][:6]])
    if st in ce.get("feature_onset_ratio", {}):
        o["feature_onset_ratio_vs_ts"] = ce["feature_onset_ratio"][st]
    return o


def late_summary(run, nl_file=None, hm_file=None):
    """Item 4 for one run from dyn (reset step factors), nonlocal (gain, priming), copymech (copy by distance, survival, Lyapunov)."""
    o = {}
    d = json.load(open(os.path.join(DYN, f"{run}.json")))
    st = np.array(d["steps"], float)
    o["step_factor_final"] = {c: d["step_factor"][c][-1] for c in d["step_factor"]}
    o["reset_space"] = {f"{int(t / 1000)}k": _interp_log(st, d["reset_space"], t) for t in (10e3, 13e3, 30e3, 100e3, 400e3, 6e5)}
    o["reset_newline_final"] = d["reset_newline"][-1]
    nl = json.load(open(nl_file or os.path.join(HERE, "data", "nonlocal.json")))
    if run in nl["runs"]:
        R = nl["runs"][run]
        o["nonlocal_final"] = {k: R["final"].get(k) for k in ("bits", "gain_mix_1", "gain_mix_2", "gain_mix_3", "gain_mix_4", "gain_mix_8", "gain_mix_w")}
        o["nonlocal_timing"] = {k: R["timing"].get(k) for k in ("gain_mix_1", "gain_mix_2", "gain_mix_3", "gain_mix_4", "gain_mix_8")}
        o["gain4_regrowth"] = R.get("regrowth", {}).get("gain_mix_4")
        o["corr_gain4_reset_over_time"] = R.get("corr_gain4_reset_over_time")
        iv = R.get("interventions_final", {})
        o["priming_P_break_dbits"] = iv.get("P_break_dbits")
        o["quote_Q_del_dbits_far"] = iv.get("Q_del_dbits_far")
        o["P_break_regrowth"] = R.get("regrowth", {}).get("P_break_dbits")
        o["_series"] = {k: R["series"][k] for k in ("steps", "gain_mix_4", "gain_mix_8", "gain_mix_2")}
        o["_series"]["P_break_dbits"] = R["interventions_series"]["P_break_dbits"]
        o["_series"]["P_steps"] = R["interventions_series"]["steps"]
    cm = os.path.join(HERE, "data", "_dyn", "copymech")
    try:
        tr = json.load(open(os.path.join(cm, f"traj_{run}.json")))
        o["copy_cost_by_d_final"] = {k: round(v, 3) for k, v in tr[-1]["cost_by_d"].items()}
        o["copy_cost_final"] = tr[-1]["cost"]
        o["survival_final"] = tr[-1]["survival"]
        o["lyap_gap_traj"] = [(x["step"], x["lyap_gap"]) for x in tr[::4]] + [(tr[-1]["step"], tr[-1]["lyap_gap"])]
    except Exception as ex:
        o["traj_error"] = repr(ex)
    try:
        fs = json.load(open(os.path.join(cm, f"fside_{run}.json")))
        o["copy_t_level"] = fs["units"]["all"].get("t_level")
        o["copy_final_cost_by_d_fside"] = {k: v.get("final_cost") for k, v in fs["units"]["d"].items()}
    except Exception as ex:
        o["fside_error"] = repr(ex)
    try:
        me = json.load(open(os.path.join(cm, f"mech_{run}.json")))
        o["mech"] = {k: me.get(k) for k in ("survival_log_per_byte", "memory_bytes_from_gap12", "delta14_participation")}
        o["mech"]["binding_arbitrary"] = (me.get("binding") or {}).get("dlogp_b_arbitrary")
    except Exception as ex:
        o["mech_error"] = repr(ex)
    return o


def byte_subspaces(p, k=16):
    """Byte-side singular vectors (gauge-free row spaces): readout B (centred over bytes) and the input map x -> M_x (transfer
    matrices, centred over bytes, weighted by sqrt(unigram))."""
    uni, _ = ts_unigram()
    B = p["B"] - p["B"].mean(1, keepdims=True)
    _, sb, VB = np.linalg.svd(B, full_matrices=False)
    Ms = transfer(p).reshape(p["emb"].shape[0], -1)
    Mc = (Ms - uni @ Ms) * np.sqrt(uni)[:, None]
    UI, si, _ = np.linalg.svd(Mc, full_matrices=False)
    UI = UI / np.maximum(np.sqrt(uni)[:, None], 1e-12)  # back to byte coordinates (not orthonormal; re-orthonormalise below)
    return dict(B=VB[:k].T, B_sv=sb[:k], I=np.linalg.qr(UI[:, :k])[0], I_sv=si[:k])


def subspace_overlap(U, W, ks=(1, 2, 4, 8, 16)):
    """mean squared cosine of the principal angles between the top-k column spaces (1 = same subspace; k/73 = random)."""
    out = {}
    for k in ks:
        Q1, Q2 = np.linalg.qr(U[:, :k])[0], np.linalg.qr(W[:, :k])[0]
        out[str(k)] = float((np.linalg.svd(Q1.T @ Q2, compute_uv=False) ** 2).mean())
    return out


def struct_compare(pa, pb):
    a, b = byte_subspaces(pa), byte_subspaces(pb)
    ta, tb = tucker_spectra(pa), tucker_spectra(pb)
    Ma, Mb = transfer(pa), transfer(pb)
    seq = ts_stream()
    la, lb = lyap_stream(Ma, seq, k=6), lyap_stream(Mb, seq, k=6)
    rel = lambda v: (v / v[0])
    return dict(readout_byte_overlap=subspace_overlap(a["B"], b["B"]), input_byte_overlap=subspace_overlap(a["I"], b["I"]),
                tucker_rel={leg: dict(corr_log=float(np.corrcoef(np.log(rel(ta[leg])[:min(len(ta[leg]), len(tb[leg]))] + 1e-9),
                                                                 np.log(rel(tb[leg])[:min(len(ta[leg]), len(tb[leg]))] + 1e-9))[0, 1]),
                                      top_a=float(ta[leg][0]), top_b=float(tb[leg][0]), sum_a=float(ta[leg].sum()), sum_b=float(tb[leg].sum()),
                                      n_rel_gt_0p1_a=int((rel(ta[leg]) > 0.1).sum()), n_rel_gt_0p1_b=int((rel(tb[leg]) > 0.1).sum()))
                            for leg in ta},
                gap_a=float(la[0] - la[1]), gap_b=float(lb[0] - lb[1]), lyap_a=la.round(4).tolist(), lyap_b=lb.round(4).tolist())


# ============================================================================ exploiting the exact data (step 5): what the student learns when
def context_profiles(T="T1", K=8):
    """For the 5,000 nonlocal.py TinyStories contexts: the teacher's exact next-byte law p_T(.|c) and its information beyond the
    last k bytes, I_k(c) = KL(p_T(.|c) || p_k(.|last k bytes of c)) with p_k from Witten-Bell tables on 10M teacher windows (k = 0..K);
    the context length the teacher needs d*(c) = min{k : I_k(c) < 0.05 bits}; the teacher-law frequency of the last-4-byte suffix.
    -> _dyn/stuteach/ctxprof_T.npz"""
    fn = os.path.join(CACHE, f"ctxprof_{T}.npz")
    if os.path.exists(fn):
        return dict(np.load(fn))
    cpu_env()
    import jax.numpy as jnp
    import models as M
    S = np.load(os.path.join(HERE, "data", "_dyn", "nonlocal", "sets.npz"))
    X, Y = S["X"].astype(np.int64), S["Y"].astype(np.int64)
    p = load_np(teacher_path(T))
    pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
    mk = teacher_markov(T)
    Xin = X[:, -mk:] if mk else X
    lpT = lsm(np.asarray(M.mpslm_apply(pj, jnp.asarray(Xin.astype(np.int32)), all_positions=False), np.float64))
    W, _ = load_pool(T, 10_000_000)
    ng = window_ngram(W, 73, K + 1)
    full = ng.tables
    PT = np.exp(lpT)
    I = np.zeros((K + 1, len(Y)))
    for k in range(K + 1):
        ng.tables = full[:k]
        P = ng.predict(X[:, 16 - k:]) if k > 0 else np.tile(ng.uni, (len(Y), 1))
        I[k] = (PT * (lpT - np.log(np.maximum(P, 1e-300)))).sum(1) / LN2
    ng.tables = full
    # suffix frequency (last 4 bytes) under the teacher law: context count of the order-5 table
    cu, ccnt = full[3][0], full[3][1]
    c = np.zeros(len(Y), np.int64)
    for i in range(12, 16):
        c = c * 73 + X[:, i]
    j = np.minimum(np.searchsorted(cu, c), len(cu) - 1)
    freq4 = np.where(cu[j] == c, ccnt[j], 0) / W.shape[0]
    dstar = np.array([next((k for k in range(7) if I[k, i] < 0.05), 7) for i in range(len(Y))])  # k <= 6 (estimation bias above)
    out = dict(lpT=lpT.astype(np.float32), I=I.astype(np.float32), dstar=dstar, freq4=freq4, HT=-(PT * lpT).sum(1) / LN2)
    np.savez(fn, **out)
    return out


def unit_learning_times(run, T="T1", t_lo=15000):
    """Per-context exact excess loss KL_c(t) = KL(p_T(.|c) || q_t(.|c)) on the 5,000 contexts (student log-probs from the nonlocal
    eval cache); t50(c) = when KL_c falls half-way from its value at t_lo to its final value (log-t interpolation)."""
    pr = context_profiles(T)
    nld = os.path.join(HERE, "data", "_dyn", "nonlocal", run)
    if os.path.exists(os.path.join(nld, "f.npy")):
        f = np.load(os.path.join(nld, "f.npy"), mmap_mode="r")
        st = np.array(json.load(open(os.path.join(nld, "progress.json")))["steps"], float)
    else:  # slow_hmany ctx cache (log-probs from 8k on)
        z = np.load(os.path.join(HERE, "data", "_dyn", "slow", "hmany", f"lp_{run}.npz"))
        st, f = z["steps"].astype(float), z["lp"]
    lpT = pr["lpT"].astype(np.float64)
    PT = np.exp(lpT)
    KL = np.zeros((len(st), len(lpT)), np.float32)
    for i in range(len(st)):
        lq = lsm(np.asarray(f[i], np.float64))
        KL[i] = (PT * (lpT - lq)).sum(1) / LN2
    m = st >= t_lo
    K0, K1 = KL[m][0], KL[m][-1]
    half = 0.5 * (K0 + K1)
    t50 = np.full(KL.shape[1], np.nan)
    stm = st[m]
    for c in range(KL.shape[1]):
        y = KL[m][:, c]
        if K0[c] - K1[c] < 0.05:
            continue
        below = np.where(y <= half[c])[0]
        if len(below):
            t50[c] = stm[below[0]]
    return dict(steps=st, KL=KL, t50=t50, drop=K0 - K1)


def step5(run, T="T1", t_lo=15000, ref=None):
    """Per-context learning times vs the teacher's exact dependency profile; with ref (another run), also the per-context timing
    agreement between the two runs."""
    from scipy.stats import spearmanr
    pr = context_profiles(T)
    U = unit_learning_times(run, T, t_lo)
    ok = np.isfinite(U["t50"])
    lt = np.log10(U["t50"][ok])
    res = dict(n_units=int(ok.sum()), t50_quantiles=np.quantile(U["t50"][ok], [0.1, 0.5, 0.9]).tolist())
    feats = dict(dstar=pr["dstar"], I4=pr["I"][4], I2=pr["I"][2], I1=pr["I"][1], log_freq4=np.log10(pr["freq4"] + 1e-9),
                 H_teacher=pr["HT"], drop=U["drop"])
    res["spearman_log_t50"] = {k: float(spearmanr(lt, v[ok])[0]) for k, v in feats.items()}
    res["median_t50_by_dstar"] = {str(d): (float(np.median(U["t50"][ok & (pr["dstar"] == d)])), int((ok & (pr["dstar"] == d)).sum()))
                                  for d in range(0, 10) if (ok & (pr["dstar"] == d)).sum() >= 20}
    # aggregate excess loss carried by each context-length class over time
    st = U["steps"]
    res["kl_by_dstar_series"] = {str(d): [float(U["KL"][i][pr["dstar"] == d].mean()) for i in range(len(st))]
                                 for d in range(0, 10) if (pr["dstar"] == d).sum() >= 20}
    res["series_steps"] = st.tolist()
    if ref is not None:
        V = unit_learning_times(ref, T, t_lo)
        both = ok & np.isfinite(V["t50"])
        res["vs_ref"] = dict(ref=ref, n=int(both.sum()), spearman_log_t50=float(spearmanr(U["t50"][both], V["t50"][both])[0]),
                             median_abs_dlog10_t50=float(np.median(np.abs(np.log10(U["t50"][both] / V["t50"][both])))),
                             spearman_drop=float(spearmanr(U["drop"], V["drop"])[0]))
    return res


def dyn_cpu(run, nw, wk, tmax=None, tmin=0):
    """dyn_measure.py on CPU for a contiguous chunk of RUN's checkpoints (worker wk of nw, steps in [tmin, tmax]); the per-checkpoint
    pickles are the same files the GPU job writes/skips, so CPU workers and a later GPU pass can share the work. A final plain
    `dyn_measure.py RUN` (or dyn_assemble) writes report3/data/dyn/RUN.json from all pickles."""
    cpu_env()
    sys.path.insert(0, ROOT)
    import dyn_measure as DM
    st = [s_ for s_ in DM.ckpt_list(run) if s_ >= tmin and (tmax is None or s_ <= tmax)]
    chunks = np.array_split(np.array(st), nw)
    mine = [int(x) for x in chunks[wk]]
    DM.ckpt_list = lambda name: mine
    log("dyn_cpu", run, wk, len(mine), mine[:1], mine[-1:])
    DM.measure_run(run)


def pair_function(run_a, run_b, T="T1", n=4000):
    """Function-space distance between two runs at matched steps on the 4000 TinyStories val windows of eval_sets (every
    position): symmetric-ish KL(a || b) in bits/byte, and per-target-byte bits curves (for per-byte learning times).
    -> _dyn/stuteach/pair_A__B.json"""
    cpu_env()
    import jax
    import jax.numpy as jnp
    import models as M
    E = eval_sets(T)
    W = E["Ws"][:n]
    f = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    sa, sb = set(ckpt_steps(run_a)), set(ckpt_steps(run_b))
    common = sorted(sa & sb)
    tgt = W[:, 1:].astype(np.int64)
    rows = {}
    for s_ in common:
        L = []
        for run in (run_a, run_b):
            pj = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(os.path.join(RESULTS, run, f"ckpt_{s_}.npz")).items()}
            L.append(lsm(np.concatenate([np.asarray(f(pj, jnp.asarray(W[i:i + 2000, :16]))) for i in range(0, n, 2000)]).astype(np.float64)))
        kl = (np.exp(L[0]) * (L[0] - L[1])).sum(-1).mean() / LN2
        bits = [-np.take_along_axis(l_, tgt[..., None], -1)[..., 0] / LN2 for l_ in L]
        bb = [np.array([b_[tgt == v].mean() if (tgt == v).sum() >= 20 else np.nan for v in range(73)]) for b_ in bits]
        rows[str(s_)] = dict(kl_ab=float(kl), bits_a=float(bits[0].mean()), bits_b=float(bits[1].mean()),
                             byte_bits_a=np.round(bb[0], 4).tolist(), byte_bits_b=np.round(bb[1], 4).tolist())
    json.dump(rows, open(os.path.join(CACHE, f"pair_{run_a}__{run_b}.json"), "w"))
    log("pair", run_a, run_b, len(rows))


def slow_real_cpu(run, nmax=45, nw=1, wk=0):
    """report3/slow.py 'real' metrics (bpb, reset, gain4 on 1000 contexts, name priming) with its Evaluator and sets, on CPU, at
    ~nmax log-spaced checkpoints >= 6k -> _dyn/stuteach/slowreal/RUN.wK.json"""
    cpu_env()
    import jax
    import jax.numpy as jnp
    import models as M
    import slow as SL
    od = os.path.join(CACHE, "slowreal")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}.w{wk}.json")
    met = json.load(open(fn)) if os.path.exists(fn) else {}
    S = SL.sets()
    ev = SL.Evaluator(S)
    st = np.array([s_ for s_ in ckpt_steps(run) if s_ >= 6000])
    grid = np.exp(np.linspace(np.log(st[0]), np.log(st[-1]), nmax))
    pick = sorted({int(st[np.argmin(np.abs(np.log(st) - np.log(g)))]) for g in grid})
    zj = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    for i, s_ in enumerate(pick):
        if i % nw != wk or str(s_) in met:
            continue
        p = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(os.path.join(RESULTS, run, f"ckpt_{s_}.npz")).items()}
        m = ev.metrics(lambda X: zj(p, jnp.asarray(X)))
        met[str(s_)] = {k: v for k, v in m.items() if k in ("bpb", "reset", "gain4", "prime", "bits_G", "logf", "reset_newline")}
        json.dump(met, open(fn, "w"))
    log("slowreal", run, wk, len(met))


def load_slowreal(run):
    res = {}
    for d_, pat in ((os.path.join(CACHE, "slowreal"), f"{run}.w"), (os.path.join(HERE, "data", "_dyn", "slow", "real"), f"{run}.")):
        if os.path.isdir(d_):
            for f in os.listdir(d_):
                if f.startswith(pat):
                    res.update(json.load(open(os.path.join(d_, f))))
    st = sorted(int(k) for k in res)
    return {"steps": np.array(st, float), **{k: np.array([res[str(s_)].get(k, np.nan) for s_ in st], float)
                                             for k in ("bpb", "reset", "gain4", "prime")}}


# ============================================================================ assembly -> report3/data/stuteach.json
STUDENTS = {  # student -> (teacher, matching TinyStories run, label)
    "r3_st_T1_eps0.1": ("T1", TS_RUNS["0.1"], "T1 eps0.1"),
    "r3_st_T1_eps0.1_s1": ("T1", "r3_d_base_s1", "T1 eps0.1 seed1"),  # same-init TS twin; quanta/unsup/nonlocal vs TS seed 0 (no dyn for r3_d_base_s1)
    "r3_st_T2_eps0.1": ("T2", TS_RUNS["0.1"], "T2 eps0.1"),
    "r3_st_T1_eps0.03": ("T1", TS_RUNS["0.03"], "T1 eps0.03"),
    "r3_st_T1_eps0.01": ("T1", TS_RUNS["0.01"], "T1 eps0.01"),
    "r3_st_T1m4_eps0.1": ("T1m4", TS_RUNS["0.1"], "T1m4 eps0.1"),
    "r3_st_T1m8_eps0.1": ("T1m8", TS_RUNS["0.1"], "T1m8 eps0.1"),
}


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as ex:
        return {"error": repr(ex)[:300]}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(f"{float(o):.5g}")
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _strip(o.tolist())
    return o


def slow_summary(run):
    a = load_slowreal(run)
    if not len(a["steps"]):
        return {"error": "no slowreal"}
    pick = lambda k: {f"{int(t / 1000)}k": float(a[k][np.argmin(np.abs(np.log(a["steps"]) - np.log(t)))])
                      for t in (15e3, 30e3, 60e3, 100e3, 200e3, 400e3, 6e5) if a["steps"][0] <= t * 1.1 and t <= a["steps"][-1] * 1.1}
    return {k: pick(k) for k in ("bpb", "reset", "gain4", "prime")}


def pair_summary(a, b):
    fn = os.path.join(CACHE, f"pair_{a}__{b}.json")
    if not os.path.exists(fn):
        return {"error": "missing"}
    d = json.load(open(fn))
    ks = sorted(d, key=int)
    st = np.array([int(k) for k in ks], float)
    kl = np.array([d[k]["kl_ab"] for k in ks])
    out = dict(kl_bits={f"{int(t / 1000)}k": float(kl[np.argmin(np.abs(st - t))]) for t in (8e3, 9e3, 10e3, 20e3, 50e3, 100e3, 200e3, 400e3)
                        if np.min(np.abs(st - t)) < 0.05 * t})
    A = np.array([d[k]["byte_bits_a"] for k in ks], float)
    B = np.array([d[k]["byte_bits_b"] for k in ks], float)

    def t50(M):
        r = []
        for j in range(M.shape[1]):
            y = M[:, j]
            if np.isnan(y).any():
                r.append(np.nan)
                continue
            y0, y1 = y[np.argmin(np.abs(st - 6000))], y[-1]
            if y0 - y1 < 0.3:
                r.append(np.nan)
                continue
            m = st >= 6000
            i = np.where(y[m] <= 0.5 * (y0 + y1))[0]
            r.append(st[m][i[0]] if len(i) else np.nan)
        return np.array(r)
    from scipy.stats import spearmanr
    ta, tb = t50(A), t50(B)
    ok = np.isfinite(ta) & np.isfinite(tb)
    out["byte_t50"] = dict(n=int(ok.sum()), spearman=float(spearmanr(ta[ok], tb[ok])[0]), median_ratio=float(np.median(tb[ok] / ta[ok])))
    return out


def unsup_summary(tag, ts, st):
    fn = os.path.join(CACHE, f"unsup_{tag}.json")
    if not os.path.exists(fn):
        return {"error": "missing"}
    u = json.load(open(fn))
    o = {}
    for r in (ts, st):
        R = u["runs"][r]
        o[r] = dict(explained=R["sigmoid_fit"]["explained"][:6],
                    sigmoid_components=[(c["id"], c.get("mid"), c.get("width_dex"), c.get("desc", "")[:70]) for c in R["components"] if c["kind"] == "sigmoid"],
                    harm_frac=R["loss_curves"]["raw"]["harm_recover"].get("frac"),
                    trans_eta2=R["loss_curves"].get("resid", {}).get("onset_shift", {}).get("desc", {}).get("eta2", {}).get("trans"),
                    cards_first8=[(c["id"], c["desc"][:80]) for c in R["cards"][:8]], card_stability_cos2t=R["card_stability"]["cos_2t"]["median"])
    c = u["cross"].get(f"{ts}->{st}", {})
    o["cross"] = dict(sigmoid_pairs=[(p_["ref"], p_["other"], p_["cos"], p_["ratio"]) for p_ in c.get("sigmoid", {}).get("pairs", [])],
                      increments={k: v for k, v in c.get("increments", {}).items() if k not in ("same_id", "best_match_same_leg")},
                      context_t50=c.get("context_t50"), loss_clusters_ari=c.get("loss_clusters_ari"))
    return o


def hmany_summary(tag, run):
    fn = os.path.join(CACHE, f"hmany_{tag}.json")
    if not os.path.exists(fn):
        return {"error": "missing"}
    h = json.load(open(fn))
    keys = ("n_big_inside", "n_localised", "frac_localised_of_big", "width_dex_quantiles_localised", "width_dex_quantiles_big",
            "null_width_dex_quantiles", "onset_spread_iqr_dex", "onset_quantiles_dex")
    o = {lev: {k: v.get(k) for k in keys} for lev, v in h["units"]["runs"][run].items()}
    o["seed_jitter"] = h["units"].get("seed_jitter")
    for lev in ("context", "group"):
        m = h[f"margin_v3_{lev}"]
        o[f"margin_{lev}"] = {k: m.get(k) for k in ("n_units", "ratio_quantiles", "frac_ratio_lt_0p1", "frac_ratio_gt_0p2",
                                                       "dlnmdot_dt_times_tc_quantiles", "margin_width_dex_quantiles")}
    o["tucker_tracked"] = {leg: {k: v.get(k) for k in ("n_big", "n_localised", "width_dex_quantiles_big", "cum_rotation_late_quantiles")}
                           for leg, v in h["tucker"].items()}
    return o


def ts_hmany_summary():
    sj = json.load(open(os.path.join(HERE, "data", "slow.json")))
    U = sj["HM_units"]["runs"][TS_RUNS["0.1"]]
    keys = ("n_big_inside", "n_localised", "frac_localised_of_big", "width_dex_quantiles_localised", "width_dex_quantiles_big",
            "null_width_dex_quantiles", "onset_spread_iqr_dex", "onset_quantiles_dex")
    o = {lev: {k: v.get(k) for k in keys} for lev, v in U.items()}
    o["seed_jitter"] = sj["HM_units"].get("seed_jitter")
    o["margin_v3"] = sj["HM_margin"].get("v3_ratio_and_width")
    o["tucker_tracked"] = {leg: {k: v.get(k) for k in ("n_big", "n_localised", "width_dex_quantiles_big", "cum_rotation_late_quantiles")}
                           for leg, v in sj["HM_tucker_tracked"]["legs"].items()}
    return o


def spec_series(run):
    """Trained-gauge Tucker spectra (same unfoldings as dyn_measure 'spec') at every checkpoint, cached."""
    fn = os.path.join(CACHE, f"spec_{run}.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return dict(steps=z["steps"], spec={l: z[l] for l in ("A_in", "A_leg", "A_out", "emb_c", "B")})
    st = ckpt_steps(run)
    sp = {l: [] for l in ("A_in", "A_leg", "A_out", "emb_c", "B")}
    for s_ in st:
        t = tucker_spectra(load_np(os.path.join(RESULTS, run, f"ckpt_{s_}.npz")))
        for l in sp:
            sp[l].append(t[l])
    out = dict(steps=np.array(st, float), spec={l: np.array(v) for l, v in sp.items()})
    np.savez(fn, steps=out["steps"], **out["spec"])
    return out


def quick_increments(ra, rb):
    """Rank increments (quanta.py rules; abs thresholds of the TS eps-0.1 run) from trained-gauge spectra of two runs (b vs a)."""
    import quanta as Q
    from scipy.stats import kendalltau
    a, b = spec_series(ra), spec_series(rb)
    thr = json.load(open(Q.OUT))["abs_thr"]
    out = {}
    for rule in ("abs", "edge1.5"):
        ea, eb = Q.increments(a, "spec", rule, thr if rule == "abs" else None), Q.increments(b, "spec", rule, thr if rule == "abs" else None)
        ma, mb = {(e["leg"], e["k"]): e["step"] for e in ea}, {(e["leg"], e["k"]): e["step"] for e in eb}
        com = sorted(set(ma) & set(mb), key=lambda k: ma[k])
        sa, sb = np.array([ma[k] for k in com]), np.array([mb[k] for k in com])
        r = sb / np.maximum(sa, 1)
        out[rule] = dict(n_a=len(ea), n_b=len(eb), n_common=len(com), kendall_tau=float(kendalltau(sa, sb)[0]),
                         kendall_tau_first40=float(kendalltau(sa[:40], sb[:40])[0]), median_ratio=float(np.median(r)),
                         ratio_q10_q90=np.quantile(r, [0.1, 0.9]).round(3).tolist(), median_ratio_first20=float(np.median(r[:20])),
                         median_ratio_after30k=float(np.median(r[sa > 30000])) if (sa > 30000).any() else None,
                         first={l: (min([e["step"] for e in ea if e["leg"] == l] or [np.nan]), min([e["step"] for e in eb if e["leg"] == l] or [np.nan]))
                                for l in Q.LEGS})
    sums = {}
    for t in (8000, 10000, 15000, 30000, 100000, 400000):
        i, j = np.argmin(np.abs(a["steps"] - t)), np.argmin(np.abs(b["steps"] - t))
        sums[f"{int(t / 1000)}k"] = {l: round(float(b["spec"][l][j].sum() / a["spec"][l][i].sum()), 4) for l in Q.LEGS}
    out["sv_sum_ratio_b_over_a"] = sums
    return out


def student_summary(st):
    T, ts, label = STUDENTS[st]
    o = dict(label=label, teacher=T, ts_twin=ts, cfg={k: json.load(open(os.path.join(RESULTS, st, "result.json")))["cfg"].get(k)
                                                     for k in ("init_scale", "lr", "seed", "steps", "teacher", "teacher_markov")})
    o["loss"] = _safe(loss_summary, st, T)
    o["loss_ts_twin"] = _safe(loss_summary, ts, "T1") if os.path.exists(os.path.join(DYN, f"{ts}.json")) else None
    o["function_distance_to_ts_twin"] = _safe(pair_summary, ts, st)
    if ts != TS_RUNS["0.1"] and "eps0.1" in st:
        o["function_distance_to_ts_eps0.1"] = _safe(pair_summary, TS_RUNS["0.1"], st)
    o["increments_quick_vs_ts_twin"] = _safe(quick_increments, ts, st)
    if os.path.exists(os.path.join(DYN, f"{st}.json")) and os.path.exists(os.path.join(DYN, f"{ts}.json")):
        o["spectra_vs_ts_twin"] = _safe(spectra_compare, ts, st)
    tag = "pair_" + st
    pref = ts if os.path.exists(os.path.join(DYN, f"{ts}.json")) else TS_RUNS[str(o["cfg"]["init_scale"])]  # reference with a dyn json
    o["pair_reference"] = pref
    if os.path.exists(os.path.join(CACHE, f"quanta_{tag}.json")):
        o["early"] = _safe(early_summary, tag, pref, st)
    if os.path.exists(os.path.join(CACHE, f"unsup_{tag}.json")):
        o["unsup"] = _safe(unsup_summary, tag, pref, st)
    nlf = os.path.join(CACHE, f"nonlocal_{st}.json")
    if os.path.exists(nlf):
        o["late"] = _safe(late_summary, st, nlf)
        o["late_ts_twin"] = _safe(late_summary, pref, nlf)
    o["slow"] = _safe(slow_summary, st)
    o["slow_ts_twin"] = _safe(slow_summary, ts)
    if os.path.exists(os.path.join(CACHE, f"hmany_{st}.json")):
        o["hmany"] = _safe(hmany_summary, st, st)
    sfn = os.path.join(CACHE, f"step5_{st}.json")
    if os.path.exists(sfn):
        o["step5"] = json.load(open(sfn))
    try:
        pS = load_np(os.path.join(RESULTS, st, "params.npz"))
        o["final_vs_teacher"] = struct_compare(load_np(teacher_path(T)), pS)
        o["final_vs_ts_twin"] = struct_compare(load_np(os.path.join(RESULTS, ts, "params.npz")), pS)
    except Exception as ex:
        o["final_error"] = repr(ex)
    return o


def analyse():
    cpu_env()
    out = dict(_notes=list(NOTES), proxy_table=PROXY_TABLE, prereg=json.load(open(os.path.join(CACHE, "prereg.json"))))
    out["teachers"] = {}
    for T in ("T1", "T2", "T1m4", "T1m8", "TS"):
        fn = os.path.join(CACHE, f"stats_{T}.json")
        if os.path.exists(fn):
            d = json.load(open(fn))
            d.pop("lyap_ts_stream", None)
            out["teachers"][T] = d
        vf = os.path.join(CACHE, f"validate_{T}.json")
        if os.path.exists(vf):
            out["teachers"][T]["validation"] = json.load(open(vf))
    out["ts_reference"] = dict(hmany=_safe(ts_hmany_summary), ts_seed_pairs={b: _safe(pair_summary, TS_RUNS["0.1"], b) for b in ("r3_d_base_s1", "r3_d_base_rerun")},
                               increments_ts0_vs_ts1=_safe(quick_increments, TS_RUNS["0.1"], "r3_d_base_s1"),
                               loss=_safe(loss_summary, TS_RUNS["0.1"]), slow=_safe(slow_summary, TS_RUNS["0.1"]),
                               slow_ts_s1=_safe(slow_summary, "r3_d_base_s1"))
    out["students"] = {}
    for st in STUDENTS:
        if os.path.exists(os.path.join(RESULTS, st, "result.json")):
            log("summary", st)
            out["students"][st] = _safe(student_summary, st)
    for fam in ("familyT1", "familyTS"):
        fn = os.path.join(CACHE, f"{fam}.json")
        if os.path.exists(fn):
            out[fam] = json.load(open(fn))
    out["ts_reference"]["hmany"] = out["ts_reference"]["hmany"]
    out["proxy_table"] = build_table(_strip(out), VERDICTS)
    json.dump(_strip(out), open(OUT, "w"), indent=1, ensure_ascii=False)
    log("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


NOTES = []
PROXY_TABLE = []
VERDICTS = {}


COLS = [("T1_s0", "r3_st_T1_eps0.1"), ("T1_s1", "r3_st_T1_eps0.1_s1"), ("T2", "r3_st_T2_eps0.1"), ("T1_e0.03", "r3_st_T1_eps0.03"),
        ("T1_e0.01", "r3_st_T1_eps0.01"), ("T1m4", "r3_st_T1m4_eps0.1"), ("T1m8", "r3_st_T1m8_eps0.1")]


def _g(d, *path, f=None):
    try:
        for k in path:
            d = d[k]
        return f(d) if f else d
    except Exception:
        return None


def _fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def build_table(d, verdicts=None):
    """Proxy-quality table: one row per item, value strings per column (TinyStories run at the student's eps / seed twin, and each
    student), plus verdicts (filled from VERDICTS after reading the numbers)."""
    ref = d.get("ts_reference", {})
    S = d.get("students", {})
    rows = []

    def row(item, ts_val, fn):
        r = dict(item=item, TinyStories=ts_val)
        for c, st in COLS:
            r[c] = fn(S[st]) if st in S and "error" not in S[st] else "-"
        r["verdict"] = (verdicts or {}).get(item, {})
        rows.append(r)

    kl = lambda s, t: _fmt(_g(s, "loss", "kl_teacher_mean_bits", t))
    row("1a plateau at uniform; escape step (bpb<6 on TS text)", f"6.19; {_fmt(_g(ref, 'loss', 'escape_bpb_lt6'))}",
        lambda s: f"{_fmt(_g(s, 'loss', 'plateau_bpb'))}; {_fmt(_g(s, 'loss', 'escape_bpb_lt6'))} (twin {_fmt(_g(s, 'loss_ts_twin', 'escape_bpb_lt6'))})")
    row("1b drop shape: bpb on TS text at 10k/30k/100k/400k",
        "/".join(_fmt(_g(ref, "loss", "bpb_ts_text", t)) for t in ("10k", "30k", "100k", "400k")),
        lambda s: "/".join(_fmt(_g(s, "loss", "bpb_ts_text", t)) for t in ("10k", "30k", "100k", "400k")))
    row("1c function distance KL(TS twin || student) at 20k/100k/400k, bits (seed-noise baseline TS s0 vs s1)",
        "/".join(_fmt(_g(ref, "ts_seed_pairs", "r3_d_base_s1", "kl_bits", t)) for t in ("20k", "100k", "400k")),
        lambda s: "/".join(_fmt(_g(s, "function_distance_to_ts_twin", "kl_bits", t)) for t in ("20k", "100k", "400k")))
    row("1d per-byte learning times: Spearman t50 vs TS twin; median ratio",
        f"s0 vs s1: {_fmt(_g(ref, 'ts_seed_pairs', 'r3_d_base_s1', 'byte_t50', 'spearman'))}; {_fmt(_g(ref, 'ts_seed_pairs', 'r3_d_base_s1', 'byte_t50', 'median_ratio'))}",
        lambda s: f"{_fmt(_g(s, 'function_distance_to_ts_twin', 'byte_t50', 'spearman'))}; {_fmt(_g(s, 'function_distance_to_ts_twin', 'byte_t50', 'median_ratio'))}")
    row("1e excess loss KL(teacher || student) at 10k/30k/100k/400k (TS: KL(T1 || TS run))",
        "/".join(_fmt(_g(ref, "loss", "kl_teacher_mean_bits", t)) for t in ("10k", "30k", "100k", "200k")) + " (to its own endpoint)",
        lambda s: "/".join(kl(s, t) for t in ("10k", "30k", "100k", "400k")) + f"; slope 100-400k {_fmt(_g(s, 'loss', 'kl_teacher_loglog_slope_100k_400k'))}")
    row("1f final gap KL at the last position (bits)", "unknown (TS entropy unknown)",
        lambda s: _fmt(_g(s, "loss", "kl_teacher_last_bits", "400k")))
    row("2a Tucker spectra (trained) vs TS twin: SV-sum ratio A_out at 15k/100k/400k",
        "TS s1/s0: " + "/".join(_fmt(_g(ref, "increments_ts0_vs_ts1", "sv_sum_ratio_b_over_a", t, "A_out")) for t in ("15k", "100k", "400k")),
        lambda s: "/".join(_fmt(_g(s, "increments_quick_vs_ts_twin", "sv_sum_ratio_b_over_a", t, "A_out")) for t in ("15k", "100k", "400k")))
    row("2b balanced (min-norm) spectra vs reference: median |log ratio| A_out / B at 100k",
        "-", lambda s: f"{_fmt(_g(s, 'spectra_vs_ts_twin', 'spec_min', 'A_out', '100k', 'median_abs_log_ratio'))} / {_fmt(_g(s, 'spectra_vs_ts_twin', 'spec_min', 'B', '100k', 'median_abs_log_ratio'))}")
    row("2c charge drift at bpb<=4 (state, input leg)", _fmt(_g(S, "r3_st_T1_eps0.1", "early", TS_RUNS["0.1"], "charge_rel_when_bpb_le4")),
        lambda s: _fmt(_g(s, "early", s.get("label") and list(s["early"].keys())[1], "charge_rel_when_bpb_le4")))
    row("3a first increments B / A_in / A_out / A_leg / emb_c (steps, edge1.5)",
        _fmt(_g(S, "r3_st_T1_eps0.1", "early", TS_RUNS["0.1"], "first_increment")),
        lambda s: _fmt(_g(s, "early", list(s["early"].keys())[1], "first_increment")) if "early" in s else "-")
    row("3b cascade vs TS twin: n common, Kendall tau, median time ratio (first 20 / after 30k)",
        "TS s0 vs s1: " + _fmt(_g(ref, "increments_ts0_vs_ts1", "abs", "n_common")) + ", " + _fmt(_g(ref, "increments_ts0_vs_ts1", "abs", "kendall_tau")) +
        ", " + _fmt(_g(ref, "increments_ts0_vs_ts1", "abs", "median_ratio_first20")) + "/" + _fmt(_g(ref, "increments_ts0_vs_ts1", "abs", "median_ratio_after30k")),
        lambda s: ", ".join(_fmt(_g(s, "increments_quick_vs_ts_twin", "abs", k)) for k in ("n_common", "kendall_tau")) + ", " +
        _fmt(_g(s, "increments_quick_vs_ts_twin", "abs", "median_ratio_first20")) + "/" + _fmt(_g(s, "increments_quick_vs_ts_twin", "abs", "median_ratio_after30k")))
    row("3d early quanta Q1-Q4 (labels, % of drop)",
        "; ".join(f"{q['label'][:22]} {100 * q['frac_bpb']:.0f}%" for q in (_g(S, "r3_st_T1_eps0.1", "early", TS_RUNS["0.1"], "quanta") or [])[:4]),
        lambda s: "; ".join(f"{q['label'][:22]} {100 * q['frac_bpb']:.0f}%" for q in (_g(s, "early", list(s["early"].keys())[1], "quanta") or [])[:4]) if "early" in s else "-")
    row("3e label-free switch-on: variance explained by 1 / 6 sigmoids; matched-component cosines (first 3)",
        _fmt(_g(S, "r3_st_T1_eps0.1", "unsup", TS_RUNS["0.1"], "explained", f=lambda v: f"{v[0]}/{v[5]}")),
        lambda s: (_fmt(_g(s, "unsup", list(s["unsup"].keys())[1], "explained", f=lambda v: f"{v[0]}/{v[5]}")) + "; cos " +
                   "/".join(_fmt(p_[2]) for p_ in (_g(s, "unsup", "cross", "sigmoid_pairs") or [])[:3])) if "unsup" in s else "-")
    row("3f parameter cards: increment-direction context-score |corr| with reference (first 40)", "-",
        lambda s: _fmt(_g(s, "unsup", "cross", "increments", "median_abs_score_corr_first40")))
    row("4a space reset final; t50/t90 (quanta features)",
        _fmt(_g(S, "r3_st_T1_eps0.1", "early", TS_RUNS["0.1"], "reset_space", f=lambda r: f"{r['final']}; {r['t50']}/{r['t90']}")),
        lambda s: _fmt(_g(s, "early", list(s["early"].keys())[1], "reset_space", f=lambda r: f"{r['final']}; {r['t50']}/{r['t90']}")) if "early" in s else "-")
    row("4b step factors final (letter/space/newline/sentence/comma)",
        _fmt(_g(S, "r3_st_T1_eps0.1", "late_ts_twin", "step_factor_final", f=lambda v: "/".join(f"{x:.2f}" for x in v.values()))),
        lambda s: _fmt(_g(s, "late", "step_factor_final", f=lambda v: "/".join(f"{x:.2f}" for x in v.values()))))
    row("4c non-local gain (gain_mix_4) final; t50/t90",
        _fmt(_g(S, "r3_st_T1_eps0.1", "late_ts_twin", f=lambda L: f"{L['nonlocal_final']['gain_mix_4']}; {L['nonlocal_timing']['gain_mix_4']['t50']}/{L['nonlocal_timing']['gain_mix_4']['t90']}")),
        lambda s: _fmt(_g(s, "late", f=lambda L: f"{L['nonlocal_final']['gain_mix_4']}; {L['nonlocal_timing']['gain_mix_4']['t50']}/{L['nonlocal_timing']['gain_mix_4']['t90']}")))
    row("4d memory length l at 30k/100k/400k; slope 40-400k (bytes/decade)",
        "/".join(_fmt(_g(ref, "loss", "ell_ts_stream", t)) for t in ("30k", "100k", "400k")) + "; " + _fmt(_g(ref, "loss", "ell_slope_bytes_per_decade_40k_400k")),
        lambda s: "/".join(_fmt(_g(s, "loss", "ell_ts_stream", t)) for t in ("30k", "100k", "400k")) + "; " + _fmt(_g(s, "loss", "ell_slope_bytes_per_decade_40k_400k")))
    row("4e name priming (P_break) final; copy cost d=4/5/6",
        _fmt(_g(S, "r3_st_T1_eps0.1", "late_ts_twin", f=lambda L: f"{L['priming_P_break_dbits']}; {L['copy_cost_by_d_final']['4']}/{L['copy_cost_by_d_final']['5']}/{L['copy_cost_by_d_final']['6']}")),
        lambda s: _fmt(_g(s, "late", f=lambda L: f"{L['priming_P_break_dbits']}; {L['copy_cost_by_d_final']['4']}/{L['copy_cost_by_d_final']['5']}/{L['copy_cost_by_d_final']['6']}")))
    row("4g HM-1 units: localised contexts; median width (dex); onset IQR (dex)",
        _fmt(_g(ref, "hmany", "context", f=lambda h: f"{h['n_localised']}; {h['width_dex_quantiles_localised'][2]}; {h['onset_spread_iqr_dex']:.2f}")),
        lambda s: _fmt(_g(s, "hmany", "context", f=lambda h: f"{h['n_localised']}; {h['width_dex_quantiles_localised'][2]}; {h['onset_spread_iqr_dex']:.2f}")))
    row("4h P2b margins: acceleration ratio median; frac > 1/5; d ln|m'|/dt x t_c median", "1.12; 0.905; -3.8",
        lambda s: _fmt(_g(s, "hmany", "margin_context", f=lambda m: f"{m['ratio_quantiles'][2]}; {m['frac_ratio_gt_0p2']:.3f}; {m['dlnmdot_dt_times_tc_quantiles'][1]}")))
    row("4i P5 parameter smoothness: tracked A_out directions big / localised; width q50 (dex)",
        _fmt(_g(ref, "hmany", "tucker_tracked", "out", f=lambda t: f"{t['n_big']}/{t['n_localised']}; {t['width_dex_quantiles_big'][2]}")),
        lambda s: _fmt(_g(s, "hmany", "tucker_tracked", "out", f=lambda t: f"{t['n_big']}/{t['n_localised']}; {t['width_dex_quantiles_big'][2]}")))
    row("5b readout byte-subspace overlap with TS twin (top 1/4/16)", "TS e0.1 vs e0.03: 0.99/0.89/0.79",
        lambda s: _fmt(_g(s, "final_vs_ts_twin", "readout_byte_overlap", f=lambda v: f"{v['1']:.2f}/{v['4']:.2f}/{v['16']:.2f}")))
    row("5c input-map byte-subspace overlap with TS twin (top 1/4/16)", "TS e0.1 vs e0.03: 0.94/0.89/0.88",
        lambda s: _fmt(_g(s, "final_vs_ts_twin", "input_byte_overlap", f=lambda v: f"{v['1']:.2f}/{v['4']:.2f}/{v['16']:.2f}")))
    row("6 final vs teacher: KL; gap (teacher/student); readout / input overlap top 4; A_out spectrum log-corr", "-",
        lambda s: f"{_fmt(_g(s, 'loss', 'kl_teacher_mean_bits', '400k'))}; {_fmt(_g(s, 'final_vs_teacher', 'gap_a'))}/{_fmt(_g(s, 'final_vs_teacher', 'gap_b'))}; "
                  f"{_fmt(_g(s, 'final_vs_teacher', 'readout_byte_overlap', '4'))}/{_fmt(_g(s, 'final_vs_teacher', 'input_byte_overlap', '4'))}; "
                  f"{_fmt(_g(s, 'final_vs_teacher', 'tucker_rel', 'A_out', 'corr_log'))}")
    return rows


def eps_family(tag, runs, nl_file=None):
    """P4: eps dependence of the late features within a family (runs[0] = eps 0.1 reference): best absolute shift vs best
    multiplicative rescale of gain4 (nonlocal gain_mix_4 series) and of l(t) (Lyapunov gap on the TS stream), window from 15k after
    each run's escape to the end of the reference. -> _dyn/stuteach/eps_TAG.json"""
    nl = json.load(open(nl_file or os.path.join(HERE, "data", "nonlocal.json")))["runs"]
    out = {}
    ref = runs[0]
    Er = load_eval(ref)
    lr_ = 1 / (Er["lyap_ts"][:, 0] - Er["lyap_ts"][:, 1])
    gr = nl[ref]["series"]
    for r in runs[1:]:
        o = {}
        E = load_eval(r)
        l = 1 / (E["lyap_ts"][:, 0] - E["lyap_ts"][:, 1])
        esc = float(E["steps"][np.argmax(E["kl_teacher"].mean(1) < 4.0)]) if "kl_teacher" in E else 10000
        o["escape_kl_lt4"] = esc
        o["ell"] = fit_shift_rescale(Er["steps"], lr_, E["steps"], l, esc + 15000, Er["steps"][-1])
        if r in nl:
            g = nl[r]["series"]
            o["gain4"] = fit_shift_rescale(np.array(gr["steps"], float), np.array(gr["gain_mix_4"]), np.array(g["steps"], float),
                                           np.array(g["gain_mix_4"]), esc + 15000, gr["steps"][-1])
        out[r] = o
    json.dump(_strip(out), open(os.path.join(CACHE, f"eps_{tag}.json"), "w"))
    return out


def hmany_exact(tag, run, T="T1"):
    """HM-1 per-unit sharpness on the EXACT per-context excess loss KL(p_T(.|c) || q_t(.|c)) (no sampled-target noise) instead of
    bits on the sampled next byte. -> _dyn/stuteach/hmexact_TAG.json"""
    import slow_hmany as SH
    SH.CACHE = os.path.join(CACHE, f"hmexact_{tag}")
    os.makedirs(SH.CACHE, exist_ok=True)
    SH.REF, SH.RUNS = run, [run]
    pr = context_profiles(T)
    lpT = pr["lpT"].astype(np.float64)
    PT = np.exp(lpT)

    def unit_curves(r, units="ctx"):
        st, lp = SH.load_lp(r)
        m = st >= SH.LATE0
        st, lp = st[m], lp[m].astype(np.float64)
        kl = np.einsum("nv,tnv->tn", PT, lpT[None] - lp) / LN2
        return st, kl.T, lp
    SH.unit_curves = unit_curves
    res = SH.units()
    o = {lev: {k: v.get(k) for k in ("n_big_inside", "n_localised", "frac_localised_of_big", "width_dex_quantiles_localised",
                                      "null_width_dex_quantiles", "onset_spread_iqr_dex", "onset_quantiles_dex")} for lev, v in res["runs"][run].items()}
    json.dump(_strip(o), open(os.path.join(CACHE, f"hmexact_{tag}.json"), "w"))
    log("hmexact", tag, json.dumps(_strip(o)))


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "validate":
        validate(a[0], int(a[1]) if len(a) > 1 else 200000)
    elif cmd == "stats":
        stats(a[0])
    elif cmd == "eval":
        eval_run(a[0], a[1] if len(a) > 1 else "T1", int(a[2]) if len(a) > 2 else 1, int(a[3]) if len(a) > 3 else 0)
    elif cmd == "quanta":
        quanta_family(a[0], a[1:])
    elif cmd == "unsup":
        unsup_family(a[0], a[1].split(","), [tuple(x.split(":")) for x in a[2:]])
    elif cmd == "nonlocal":
        nonlocal_family(a[0], a[1:])
    elif cmd == "hmany":
        hmany(a[0], a[1:])
    elif cmd == "ctxprof":
        context_profiles(a[0])
    elif cmd == "dyncpu":
        dyn_cpu(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else None, int(a[4]) if len(a) > 4 else 0)
    elif cmd == "pair":
        pair_function(a[0], a[1])
    elif cmd == "slowreal":
        slow_real_cpu(a[0], int(a[1]) if len(a) > 1 else 45, int(a[2]) if len(a) > 2 else 1, int(a[3]) if len(a) > 3 else 0)
    elif cmd == "analyse":
        analyse()
    elif cmd == "step5":
        r = step5(a[0], a[1] if len(a) > 1 else "T1", int(a[2]) if len(a) > 2 else 30000, a[3] if len(a) > 3 else None)
        json.dump(_strip(r), open(os.path.join(CACHE, f"step5_{a[0]}.json"), "w"))
    elif cmd == "eps":
        print(json.dumps(_strip(eps_family(a[0], a[1:])), indent=0))
    elif cmd == "hmexact":
        hmany_exact(a[0], a[1], a[2] if len(a) > 2 else "T1")
    elif cmd == "pool":
        pool(a[0], int(a[1]), int(a[2]), int(a[3]))
    else:
        raise SystemExit(__doc__)
