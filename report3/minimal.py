"""Phase S: the simplest MPS-LM setting that reproduces the slow regime (P1-P6 of report3/SLOW_PLAN.md).

Data: a stationary log-linear order-K Markov chain over V symbols,
    P(x_{t+1} = y | past) ∝ exp( sum_k s_k phi_k(x_{t+1-d_k}) psi_k(y) ),
with +-1 Walsh patterns, many planted modes (lag d_k, strength s_k: Zipf within a lag, decaying exponentially with lag).
Its joint law is explicit; the stationary law of K-grams is computed exactly (power iteration on V^K states), and when
V^(n+1) is small enough the window distribution is enumerated, so the population loss / gradient are exact sums
(prefix-tree contraction as in report3/toy.py). The Bayes logit is exactly linear in the planted features (for t >= K).

Model: the tied (or untied) MPS LM of models.mpslm_apply (multilinear chain; normalisation + log-norm computes the same
function, see toy.py verify) with the report-3 small-balanced init; variant 'nolog' = normalised state WITHOUT the
log-norm scale (logits = B h_hat_t), a genuinely different model.

python report3/minimal.py bench
python report3/minimal.py run <tag> '<json cfg>'      one run -> report3/data/_minimal/<tag>.npz (checkpoints)
python report3/minimal.py measure <tag>               per-checkpoint measures -> _minimal/<tag>_meas.json
python report3/minimal.py pool <group> [workers]
python report3/minimal.py analyse                      -> report3/data/minimal.json
"""
import json
import os
import sys
import time

for k, v in dict(JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1",
                 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
    os.environ[k] = v

# hard single-core guarantee (XLA:CPU may still spawn worker threads): pin the process to ONE core.
# MINIMAL_CORE selects it (launchers set it); GPU runs are not pinned.
if os.environ.get("JAX_PLATFORMS", "cpu") == "cpu" and hasattr(os, "sched_setaffinity"):
    _core = int(os.environ.get("MINIMAL_CORE", os.getpid() % os.cpu_count()))
    os.sched_setaffinity(0, {_core % os.cpu_count()})

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import models as M  # noqa: E402
import gauge as GA  # noqa: E402

OUT_JSON = os.path.join(HERE, "data", "minimal.json")
CACHE = os.path.join(HERE, "data", "_minimal")
os.makedirs(CACHE, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save(key, val):
    d = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"_notes": []}
    d[key] = val
    tmp = OUT_JSON + f".tmp{os.getpid()}"
    json.dump(d, open(tmp, "w"), indent=1, default=_jdef)
    os.replace(tmp, OUT_JSON)


def _jdef(o):
    if isinstance(o, (complex, np.complexfloating)):
        return [float(np.real(o)), float(np.imag(o))]
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)


# ============================================================================ process
def walsh(S, V):
    if isinstance(S, (list, tuple, np.ndarray)):
        return np.asarray(S, np.float64)
    x = np.arange(V)
    return np.array([(-1.0) ** bin(int(v) & S).count("1") for v in x])


def spectrum(V, D, per_lag, s0, kappa_s, seed=0, zipf=1.0):
    """Planted modes: for each lag d = 1..D, `per_lag` distinct random Walsh pairs (phiS, psiS) with strengths
    s0 exp(-kappa_s (d-1)) (j+1)^-zipf, j = 0..per_lag-1; random signs."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(1, V) for b in range(1, V)]
    modes = []
    for d in range(1, D + 1):
        idx = rng.choice(len(pairs), size=min(per_lag, len(pairs)), replace=False)
        for j, i in enumerate(idx):
            s = s0 * np.exp(-kappa_s * (d - 1)) * (j + 1) ** (-zipf) * rng.choice([-1.0, 1.0])
            modes.append((d, float(s), int(pairs[i][0]), int(pairs[i][1])))
    return modes


def cond_table(V, K, modes):
    """log-linear conditional P(y | x_{t-K+1..t}) as [V^K, V] (state index: oldest token most significant)."""
    st = np.array(np.unravel_index(np.arange(V ** K), (V,) * K)).T  # [V^K, K], column K-1 = x_t
    logit = np.zeros((V ** K, V))
    for d, s, pS, qS in modes:
        phi, psi = walsh(pS, V), walsh(qS, V)
        logit += s * phi[st[:, K - d]][:, None] * psi[None, :]
    logit -= logit.max(1, keepdims=True)
    P = np.exp(logit)
    return P / P.sum(1, keepdims=True)


def stationary(V, K, C):
    pi = np.full(V ** K, 1.0 / V ** K)
    for it in range(200000):
        new = (pi.reshape(V, V ** (K - 1))[:, :, None] * C.reshape(V, V ** (K - 1), V)).sum(0).reshape(-1)
        if np.abs(new - pi).max() < 1e-17:
            break
        pi = new
    return new


def window_probs(V, K, modes, ntok):
    C = cond_table(V, K, modes)
    pi = stationary(V, K, C)
    if ntok <= K:
        return pi.reshape(V ** ntok, -1).sum(1)
    P = pi
    for _ in range(ntok - K):
        last = P.reshape(-1, V ** K)  # trailing K tokens are the state
        P = (last[:, :, None] * C[None]).reshape(-1)
    return P


def prefix_marginals(Pw, V, n):
    return {t: Pw.reshape(V ** (t + 1), -1).sum(1).reshape(V ** t, V) for t in range(1, n + 1)}


def sample_sequence(V, K, modes, length, seed=0, burn=200):
    C = cond_table(V, K, modes)
    rng = np.random.default_rng(seed)
    x = list(rng.integers(0, V, K))
    out = []
    pw = V ** np.arange(K - 1, -1, -1)
    for t in range(length + burn):
        s = int(np.dot(x[-K:], pw))
        y = rng.choice(V, p=C[s])
        x.append(y)
        if t >= burn:
            out.append(y)
    return np.array(out)


def bayes_loss(Pm, n):
    return np.array([-np.sum(Pm[t] * np.log(Pm[t] / Pm[t].sum(1, keepdims=True))) for t in range(1, n + 1)])


# ============================================================================ model
def init_params(key, V, chi, eps, recipe="real", d=None):
    d = d or V
    p = M.init_mpslm(key, V, chi, d, init_scale=eps, copy=False)
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)
    if recipe == "uniform":
        p = {**p, "emb": p["emb"] * eps, "h0": p["h0"] * eps, "B": p["B"] * eps / 0.1}
    p = {**p, "B": p["B"] - jnp.mean(p["B"], 1, keepdims=True)}
    p, _ = GA.min_norm_chain(p, iters=3000, tol=1e-14, affine=True)
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)


def prefix_logits(p, n, untied=False, variant="mult"):
    """Logits for every prefix (list over t of [V^t, V]). variant 'mult' = the multilinear chain (== mpslm_apply);
    'nolog' = normalise the state every step and DROP the log-norm (logits = B h_hat)."""
    V = p["B"].shape[-1]
    v = p["h0"][None]
    out = []
    for t in range(n):
        A = p["A"][t] if untied else p["A"]
        Bm = p["B"][t] if untied else p["B"]
        E = p["emb"][t] if untied else p["emb"]
        if variant == "additive":  # v_t = v_{t-1} A_0 + e(x_t) W, W = A[0, 1:, :]: no products of tokens
            v = ((v @ A[:, 0, :])[:, None, :] + (E @ A[0, 1:, :])[None, :, :]).reshape(-1, v.shape[-1])
        else:
            l = jnp.concatenate([jnp.ones((V, 1)), E], -1)
            v = jnp.einsum("pi,xj,ijk->pxk", v, l, A).reshape(-1, v.shape[-1])
        if variant == "nolog":
            v = v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30)
        out.append(v @ Bm)
    return out


POS_MODE = {"mode": "all"}  # 'all' (every position, the report-3 objective) or 'last' (full-context position only)


def pop_loss(p, Pm, n, untied=False, variant="mult"):
    fs = prefix_logits(p, n, untied, variant)
    if POS_MODE["mode"] == "last":  # weight 1/n: the same per-position weight as in the all-position mean (fair clock)
        return -jnp.sum(Pm[n] * jax.nn.log_softmax(fs[n - 1], -1)) / n
    return jnp.mean(jnp.stack([-jnp.sum(Pm[t + 1] * jax.nn.log_softmax(fs[t], -1)) for t in range(n)]))


def window_logits(p, X, untied=False, variant="mult"):
    N, n = X.shape
    v = jnp.broadcast_to(p["h0"], (N, p["h0"].shape[0]))
    outs = []
    for t in range(n):
        A = p["A"][t] if untied else p["A"]
        Bm = p["B"][t] if untied else p["B"]
        E = p["emb"][t] if untied else p["emb"]
        if variant == "additive":
            v = v @ A[:, 0, :] + E[X[:, t]] @ A[0, 1:, :]
        else:
            l = jnp.concatenate([jnp.ones((N, 1)), E[X[:, t]]], -1)
            v = jnp.einsum("bi,bj,ijk->bk", v, l, A)
        if variant == "nolog":
            v = v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30)
        outs.append(v @ Bm)
    return jnp.stack(outs, 1)


def batch_loss(p, X, untied=False, variant="mult"):
    f = window_logits(p, X[:, :-1], untied, variant)
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(f, -1), X[:, 1:, None], -1))


KEYS = ("A", "B", "emb", "h0")


def flat(p):
    return np.concatenate([np.asarray(p[k]).ravel() for k in KEYS])


def unflat(v, like):
    out, i = {}, 0
    for k in KEYS:
        sz = int(np.prod(like[k].shape))
        out[k] = jnp.asarray(np.asarray(v[i:i + sz]).reshape(like[k].shape))
        i += sz
    return out


def unflat_j(v, like):
    out, i = {}, 0
    for k in KEYS:
        sz = int(np.prod(like[k].shape))
        out[k] = v[i:i + sz].reshape(like[k].shape)
        i += sz
    return out


# ============================================================================ training with log-spaced checkpoints
def ckpt_grid(total, per_decade=24, first=10):
    g = np.unique(np.round(np.logspace(np.log10(first), np.log10(total), int(per_decade * np.log10(total / first)) + 1)).astype(int))
    return np.concatenate([[0], g])


def train(cfg, tag):
    """cfg: V, n, chi, eps, recipe, seed, lr, steps, untied, variant, opt ('gd' | 'sgd'), batch, proc (modes list), K."""
    fn = os.path.join(CACHE, tag + ".npz")
    if os.path.exists(fn):
        return fn
    V, n, chi = cfg["V"], cfg["n"], cfg["chi"]
    modes = [tuple(m) for m in cfg["modes"]]
    K = max(m[0] for m in modes)
    Pw = window_probs(V, K, modes, n + 1)
    Pm = prefix_marginals(Pw, V, n)
    ut, var, lr = cfg.get("untied", False), cfg.get("variant", "mult"), cfg["lr"]
    POS_MODE["mode"] = cfg.get("positions", "all")
    p = init_params(jax.random.PRNGKey(cfg.get("seed", 0)), V, chi, cfg["eps"], cfg.get("recipe", "real"))
    if ut:
        p = M.untie_mpslm(p, n)
    if cfg.get("opt", "gd") == "gd":
        g = jax.grad(lambda q: pop_loss(q, Pm, n, ut, var))
        step = lambda q, k: (jax.tree_util.tree_map(lambda a, b: a - lr * b, q, g(q)), k)
    else:
        Xall = jnp.asarray(np.array(np.unravel_index(np.arange(V ** (n + 1)), (V,) * (n + 1))).T)
        cdf = jnp.asarray(np.cumsum(Pw) / np.sum(Pw))
        gb = jax.grad(lambda q, X: batch_loss(q, X, ut, var))
        bs = cfg.get("batch", 512)

        def step(q, k):
            k, k1 = jax.random.split(k)
            X = Xall[jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(k1, (bs,))), cdf.shape[0] - 1)]  # inverse-CDF sampling
            return jax.tree_util.tree_map(lambda a, b: a - lr * b, q, gb(q, X)), k
    runs = {}

    def run_chunk(c):
        if c not in runs:
            runs[c] = jax.jit(lambda q, k: jax.lax.fori_loop(0, c, lambda i, s: step(*s), (q, k)))
        return runs[c]
    lossf = jax.jit(lambda q: pop_loss(q, Pm, n, ut, var))
    grid = ckpt_grid(cfg["steps"], cfg.get("per_decade", 24))
    key = jax.random.PRNGKey(1000 + cfg.get("seed", 0))
    th, Ls, st = [], [], []
    cur = 0
    t0 = time.time()
    part = os.path.join(CACHE, tag + ".partial.npz")
    if os.path.exists(part):  # resume
        z = np.load(part)
        th, Ls, st = list(z["theta"]), list(z["loss"]), list(z["steps"])
        cur = int(st[-1]); p = unflat(th[-1], p); key = jnp.asarray(z["key"])
        log(tag, "resumed at step", cur)
    for s in grid:
        if s <= cur and len(st):
            continue
        todo = int(s - cur)
        while todo > 0:
            c = 1 << (todo.bit_length() - 1)
            c = min(c, 4096)
            p, key = run_chunk(c)(p, key)
            todo -= c
        cur = int(s)
        th.append(flat(p)); Ls.append(float(lossf(p))); st.append(cur)
        if not np.isfinite(Ls[-1]):
            log(tag, "non-finite loss at", cur); break
        if len(st) % 6 == 0:
            np.savez(part, theta=np.array(th), loss=np.array(Ls), steps=np.array(st), key=np.asarray(key))
    np.savez(fn, steps=np.array(st), theta=np.array(th), loss=np.array(Ls), cfg=json.dumps(cfg),
             bayes=bayes_loss(Pm, n).mean(), secs=time.time() - t0)
    if os.path.exists(part):
        os.remove(part)
    log(tag, "done", f"{time.time() - t0:.0f}s", "L", Ls[-1], "bayes", bayes_loss(Pm, n).mean())
    return fn


def load(tag):
    z = np.load(os.path.join(CACHE, tag + ".npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def cmd_bench():
    for V, n, chi in ((2, 16, 4), (2, 16, 8), (2, 14, 8), (4, 8, 8), (4, 8, 16), (4, 7, 16)):
        modes = spectrum(V, n, 1 if V == 2 else 3, 0.8, 0.25)
        K = max(m[0] for m in modes)
        t0 = time.time()
        Pw = window_probs(V, K, modes, n + 1)
        Pm = prefix_marginals(Pw, V, n)
        tp = time.time() - t0
        p = init_params(jax.random.PRNGKey(0), V, chi, 0.1)
        g = jax.jit(jax.grad(lambda q: pop_loss(q, Pm, n)))
        jax.block_until_ready(g(p))
        t0 = time.time()
        for _ in range(20):
            gg = g(p)
        jax.block_until_ready(gg)
        log(f"V{V} n{n} chi{chi}: proc {tp:.1f}s, grad {1000 * (time.time() - t0) / 20:.1f} ms, bayes {bayes_loss(Pm, n).mean():.4f}"
            f" vs ln V {np.log(V):.4f}")




# ============================================================================ run groups
def base_cfg(**kw):
    c = dict(V=4, n=8, chi=8, eps=0.1, recipe="real", seed=0, lr=0.05, steps=200000, untied=False, variant="mult", opt="gd")
    c.update(kw)
    if "modes" not in c:
        if c["V"] == 2:
            c["modes"] = spectrum(2, c["n"], 1, c.pop("s0", 0.5), c.pop("kappa_s", 0.25), seed=c.pop("proc_seed", 0))
        else:
            c["modes"] = spectrum(c["V"], c.pop("D", c["n"]), c.pop("per_lag", 3), c.pop("s0", 0.8), c.pop("kappa_s", 0.25),
                                  seed=c.pop("proc_seed", 0))
    return c


def spectrum_v2(V=4, D=8, per_lag=6, s0=0.25, kappa_s=0.3, zipf=1.0, skeleton=1.0, seed=0):
    """Weak, broad spectrum + one strong lag-1 'skeleton' mode (the early escape); strengths 0.25 -> ~0.005."""
    modes = spectrum(V, D, per_lag, s0, kappa_s, seed=seed, zipf=zipf)
    if skeleton:
        used = {(m[2], m[3]) for m in modes if m[0] == 1}
        pair = next((a, b) for a in range(1, V) for b in range(1, V) if (a, b) not in used)
        modes = [(1, skeleton, pair[0], pair[1])] + modes
    return modes


def spectrum_v2bin(n=16, s0=0.2, kappa_s=0.2, jitter=0.5, seed=0, sign="random"):
    """V=2: one +-1 pattern per lag; s_d = s0 exp(-kappa_s (d-1)) x lognormal(jitter); random or positive signs."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(1, n + 1):
        s = s0 * np.exp(-kappa_s * (d - 1)) * np.exp(jitter * rng.standard_normal())
        if sign == "random":
            s *= rng.choice([-1.0, 1.0])
        out.append((d, float(s), 1, 1))
    return out


def S2(**kw):
    return base_cfg(V=4, n=8, lr=0.1, steps=200000, modes=spectrum_v2(), **kw)


def S2l(lr, tau=2e4, **kw):
    return base_cfg(V=4, n=8, lr=lr, steps=int(tau / lr), modes=spectrum_v2(), **kw)


GROUPS = {
    "gpu_chi32": lambda: {"s2_v4n8_chi32_seed2": S2(chi=32, seed=2)},
    "cpu_chi32": lambda: {"s2_v4n8_chi32" + ("" if sd == 0 else f"_seed{sd}"): S2(chi=32, seed=sd) for sd in (0, 1)},
    "cpu_ladder_a": lambda: {"s2_v4n8_chi4" + ("" if sd == 0 else f"_seed{sd}"): S2(chi=4, seed=sd) for sd in (0, 1, 2)},
    "cpu_ladder_b": lambda: {"s2_v4n8_chi8_seed2": S2(chi=8, seed=2), "s2_v4n8_chi16_seed2": S2(chi=16, seed=2)},
    "gpu_lr": lambda: {"s2_v4n8_chi16_lr0.05": S2l(0.05, chi=16), "s2_v4n8_chi16_lr0.025": S2l(0.025, chi=16)},
    "gpu_ladder": lambda: {f"L_chi{c}_seed{sd}": S2l(0.05, chi=c, seed=sd) for sd in (0, 1, 2) for c in (4, 8, 16, 32)},
    "gpu_ablate": lambda: {"A_untied": S2l(0.05, chi=16, untied=True), "A_nolog": S2l(0.05, chi=16, variant="nolog"),
                           "A_eps0.03": S2l(0.05, chi=16, eps=0.03), "A_eps0.01": S2l(0.05, chi=16, eps=0.01),
                           "A_sgd512": S2l(0.05, chi=16, opt="sgd", batch=512), "A_sgd512_lr0.2": S2l(0.2, chi=16, opt="sgd", batch=512),
                           "A_gd_lr0.2": S2l(0.2, chi=16),
                           "A_fewmodes": base_cfg(V=4, n=8, lr=0.05, steps=400000, chi=16, modes=spectrum_v2(per_lag=1))},
    "cpu_ablate": lambda: {"s2_v4n8_chi16_untied": S2(chi=16, untied=True), "s2_v4n8_chi16_nolog": S2(chi=16, variant="nolog"),
                           "s2_v4n8_chi16_fewmodes": base_cfg(V=4, n=8, lr=0.1, steps=200000, chi=16, modes=spectrum_v2(per_lag=1))},
    "s_interv": lambda: {f"s2_v4n8_chi16_k{k}x{f}": base_cfg(V=4, n=8, lr=0.1, steps=200000, chi=16, modes=[(m_[0], m_[1] * (f if j == k else 1.0), m_[2], m_[3])
                                                                       for j, m_ in enumerate(spectrum_v2())]) for k, f in ((44, 2.0), (32, 2.0), (44, 4.0))},
    "cpu_sgd": lambda: {"s2_v4n8_chi16_sgd512": S2(chi=16, opt="sgd", batch=512)},
    "cpu_eos": lambda: {"s2_v4n8_chi16_gd_lr0.2": base_cfg(V=4, n=8, lr=0.2, steps=100000, chi=16, modes=spectrum_v2()),
                        "s2_v4n8_chi16_sgd512_lr0.4": base_cfg(V=4, n=8, lr=0.4, steps=50000, chi=16, modes=spectrum_v2(), opt="sgd", batch=512)},
    "additive": lambda: {"s2_v4n8_chi16_additive": S2(chi=16, variant="additive")},
    "c16a": lambda: {"s2_v4n8_chi16_seed1": S2(chi=16, seed=1), "s2_v4n8_chi16_eps0.03": S2(chi=16, eps=0.03)},
    "ladder": lambda: {f"s2_v4n8_chi{c}" + ("" if sd == 0 else f"_seed{sd}"): S2(chi=c, seed=sd) for c in (4, 8, 16, 32) for sd in (0, 1, 2)},
    "spec2b": lambda: {**{f"s2bin_v2n16_chi{c}": base_cfg(V=2, n=16, chi=c, lr=0.1, steps=200000, modes=spectrum_v2bin()) for c in (4, 8)},
                       "s2_v4n8_chi8_seed1": base_cfg(V=4, n=8, chi=8, lr=0.1, steps=200000, modes=spectrum_v2(), seed=1),
                       "s2_v4n8_chi8_eps0.03": base_cfg(V=4, n=8, chi=8, lr=0.1, steps=200000, modes=spectrum_v2(), eps=0.03)},
    "spec2": lambda: {f"s2_v4n8_chi{c}": base_cfg(V=4, n=8, chi=c, lr=0.1, steps=200000, modes=spectrum_v2()) for c in (8, 16)},
    "first": lambda: {
        "v2n16_chi4": base_cfg(V=2, n=16, chi=4), "v2n16_chi8": base_cfg(V=2, n=16, chi=8),
        "v4n8_chi4": base_cfg(V=4, n=8, chi=4), "v4n8_chi8": base_cfg(V=4, n=8, chi=8), "v4n8_chi16": base_cfg(V=4, n=8, chi=16)},
}


def _run(args):
    tag, cfg = args
    try:
        train(cfg, tag)
    except Exception as e:  # noqa: BLE001
        log("FAILED", tag, repr(e))
    return tag


def run_pool(group, workers):
    import multiprocessing as mp
    jobs = [(t, c) for t, c in GROUPS[group]().items() if not os.path.exists(os.path.join(CACHE, t + ".npz"))]
    log(f"{len(jobs)} jobs")
    with mp.get_context("spawn").Pool(min(workers, max(1, len(jobs)))) as pool:
        for t in pool.imap_unordered(_run, jobs):
            pass


# ============================================================================ measurement
def lyapunov(p, seq, k=3):
    """QR Lyapunov exponents (per byte) of the row-state map v <- v M_x along a sequence (normalised; tied)."""
    A = np.asarray(p["A"]); E = np.asarray(p["emb"])
    V = E.shape[0]
    L = np.concatenate([np.ones((V, 1)), E], 1)
    Mx = np.einsum("ijk,xj->xik", A, L)  # [V, chi, chi]
    chi = A.shape[0]
    k = min(k, chi)
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((chi, k)))[0]
    acc = np.zeros(k)
    for t, x in enumerate(seq):
        Z = Mx[x].T @ Q  # columns evolve by v -> v M  <=>  v^T -> M^T v^T
        Q, R = np.linalg.qr(Z)
        if t >= 100:
            acc += np.log(np.abs(np.diag(R)) + 1e-300)
    return acc / (len(seq) - 100)


def measure(tag, n_units=2000, curv=True, every=1):
    out_fn = os.path.join(CACHE, tag + "_meas.npz")
    if os.path.exists(out_fn):
        return out_fn
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, chi = cfg["V"], cfg["n"], cfg["chi"]
    ut, var = cfg.get("untied", False), cfg.get("variant", "mult")
    modes = [tuple(m) for m in cfg["modes"]]
    K = max(m[0] for m in modes)
    Pw = window_probs(V, K, modes, n + 1)
    Pm = prefix_marginals(Pw, V, n)
    like = init_params(jax.random.PRNGKey(0), V, chi, 0.1)
    if ut:
        like = M.untie_mpslm(like, n)
    J = Pm[n]  # [V^n, V] joint of (context, y) at the last position
    Pc = J.sum(1)
    shape = (V,) * n + (V,)
    Jr = J.reshape(shape)
    # Bayes lag usage
    lpB = np.log(J / Pc[:, None]).reshape(shape)

    def usage(lp):
        b0 = -np.sum(Jr * lp)
        return np.array([-np.sum(Jr * np.broadcast_to(lp.mean(axis=n - d, keepdims=True), shape)) - b0 for d in range(1, n + 1)])
    uB = usage(lpB)
    # planted-feature regression design at the last position
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))  # [n, V^n]
    F = np.stack([(walsh(pS, V)[idx[n - d]][:, None] * walsh(qS, V)[None, :]).reshape(-1) for d, s, pS, qS in modes], 1)
    w = np.repeat(Pc, V) / V
    FW = F * w[:, None]
    G = np.linalg.inv(F.T @ FW)

    def betas(f):
        c = (f - f.mean(1, keepdims=True)).reshape(-1)
        return G @ (FW.T @ c)
    # units: (context, target) pairs at the last position
    rng = np.random.default_rng(123)
    flat_idx = rng.choice(V ** (n + 1), size=n_units, p=Pw / Pw.sum())
    uc, uy = flat_idx // V, flat_idx % V
    seq = sample_sequence(V, K, modes, 8000, seed=7)
    lpos = jax.jit(lambda q: prefix_logits(q, n, ut, var)[-1])
    g = jax.grad(lambda q: pop_loss(q, Pm, n, ut, var))
    hvp = jax.jit(lambda q, v: jax.jvp(g, (q,), (v,))[1])
    steps = r["steps"]
    res = dict(steps=[], usage=[], beta=[], bits=[], margin=[], lyap=[], curv=[], curv_steps=[], gnorm=[])
    gn = jax.jit(lambda q: jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g(q)))))
    for i in range(0, len(steps), every):
        p = unflat(r["theta"][i], like)
        f = np.asarray(lpos(p))
        lp = f - f.max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        res["steps"].append(int(steps[i]))
        res["usage"].append(usage(lp.reshape(shape)))
        res["beta"].append(betas(f))
        res["bits"].append(-lp[uc, uy] / np.log(2))
        zt = f[uc, uy]
        fo = f[uc].copy(); fo[np.arange(n_units), uy] = -np.inf
        mx = fo.max(1)
        res["margin"].append(zt - (np.log(np.exp(fo - mx[:, None]).sum(1)) + mx))
        res["lyap"].append(lyapunov(p, seq) if not ut else np.full(3, np.nan))
        res["gnorm"].append(float(gn(p)))
        if curv and i + every < len(steps):
            q = unflat(r["theta"][i + every], like)
            v = jax.tree_util.tree_map(lambda a, b: b - a, p, q)
            mid = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), p, q)
            vv = sum(float(jnp.sum(x ** 2)) for x in jax.tree_util.tree_leaves(v))
            if vv > 0:
                Hv = hvp(mid, v)
                res["curv"].append(sum(float(jnp.sum(a * b)) for a, b in zip(jax.tree_util.tree_leaves(v), jax.tree_util.tree_leaves(Hv))) / vv)
                res["curv_steps"].append(0.5 * (steps[i] + steps[i + every]))
    out = {k: np.array(v) for k, v in res.items()}
    out.update(loss=r["loss"][::every], usage_bayes=uB, beta_bayes=np.array([m[1] for m in modes]),
               mode_lags=np.array([m[0] for m in modes]), units_ctx=uc, units_y=uy, lr=cfg["lr"], bayes=r["bayes"])
    np.savez(out_fn, **out)
    log(tag, "measured", len(out["steps"]), "ckpts")
    return out_fn


def load_meas(tag):
    z = np.load(os.path.join(CACHE, tag + "_meas.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}



# ============================================================================ phenomena analysis (P1-P6)
def _fit_line(x, y):
    A = np.stack([np.ones_like(x), x], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - np.sum((A @ c - y) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-30)
    return float(c[1]), float(r2)


def late_start(steps, loss, frac=0.5, mult=3.0):
    L0, L1 = loss[0], loss.min()
    i = int(np.argmax(loss <= L0 - frac * (L0 - L1)))
    return max(steps[i], 1) * mult


def analyse_run(tag, late0=None, n_null_seed=0):
    import slow_hmany as SH
    m = load_meas(tag)
    st = m["steps"].astype(float)
    lr = float(m["lr"])
    loss = m["loss"]
    late0 = late0 or late_start(st, loss)
    late = st >= late0
    x = np.log10(np.maximum(st, 1))
    o = dict(tag=tag, late0_steps=float(late0), late0_tau=float(late0 * lr), n_late=int(late.sum()),
             loss_end=float(loss[-1]), bayes=float(m["bayes"]), gap_end=float(loss[-1] - m["bayes"]),
             loss_at_late0=float(np.interp(late0, st, loss)))
    if late.sum() < 8:
        o["warning"] = "late window too short"
        return o
    # ---- P1: long-lag use / memory vs log t
    U = m["usage"] / np.maximum(m["usage_bayes"][None], 1e-12)
    n = U.shape[1]
    dstar = np.array([max([d + 1 for d in range(n) if U[i, d] >= 0.5] or [0]) for i in range(len(st))])
    Dmean = (m["usage"] * np.arange(1, n + 1)).sum(1) / np.maximum(m["usage"].sum(1), 1e-12)
    G3 = m["usage"][:, 2:].sum(1)
    lyap = m["lyap"]
    ell = 1.0 / np.maximum(lyap[:, 0] - lyap[:, 1], 1e-9) if np.isfinite(lyap).all() else np.full(len(st), np.nan)
    p1 = {}
    for name, y in (("ell", ell), ("frontier_dstar", dstar.astype(float)), ("mean_used_lag", Dmean), ("gain_lag_ge3", G3)):
        if not np.all(np.isfinite(y[late])):
            continue
        sl, r2 = _fit_line(x[late], y[late])
        sl_t, r2_t = _fit_line(st[late], y[late])
        p1[name] = dict(slope_per_decade=sl, R2_log=r2, R2_linear_t=r2_t, start=float(y[late][0]), end=float(y[late][-1]),
                        rel_change=float((y[late][-1] - y[late][0]) / max(abs(y[late][-1]), 1e-12)))
    p1["usage_frac_end"] = U[-1].round(3).tolist()
    p1["usage_frac_at_late0"] = U[np.argmax(late)].round(3).tolist()
    p1["decades_late"] = float(x[late][-1] - x[late][0])
    o["P1"] = p1
    # ---- P2: per-unit steps (bits), with the HM detection; P2b: margin acceleration
    B = m["bits"].T  # [N, T]
    xl = x[late]
    mus = np.linspace(xl[0] - 0.3, xl[-1] + 0.3, 120)
    rng = np.random.default_rng(n_null_seed)
    loc, mu_b, W_b = SH._detect_loc(xl, B[:, late], mus, rng)
    big = np.abs(B[:, late][:, -1] - B[:, late][:, 0]) > 0.02
    o["P2"] = dict(n_units=int(len(B)), n_localised=int(loc.sum()), frac_localised=float(loc.mean()),
                   width_dex_q=np.quantile(W_b[loc], [0.1, 0.5, 0.9]).round(3).tolist() if loc.sum() > 3 else None,
                   onset_q_dex=np.quantile(mu_b[loc], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if loc.sum() > 3 else None,
                   onset_iqr_dex=float(np.subtract(*np.quantile(mu_b[loc], [0.75, 0.25]))) if loc.sum() > 3 else None,
                   frac_units_moving=float(big.mean()))
    Mg = m["margin"].T
    idx = np.where(loc)[0]

    def mdot(mm, t):
        w = (st >= t / 1.25) & (st <= t * 1.25)
        return np.polyfit(st[w], mm[w], 1)[0] if w.sum() >= 3 else np.nan
    ratio, lsl = [], []
    for u in idx:
        tc = 10 ** mu_b[u]
        d1, dh = mdot(Mg[u], tc), mdot(Mg[u], tc / 2)
        ratio.append(abs(dh) / max(abs(d1), 1e-30) if np.isfinite(d1 * dh) else np.nan)
        ts = np.array([tc / 4, tc / 2, 3 * tc / 4])
        md = np.array([mdot(Mg[u], t) for t in ts])
        ok = np.isfinite(md) & (np.abs(md) > 0)
        lsl.append(np.polyfit(ts[ok], np.log(np.abs(md[ok])), 1)[0] * tc if ok.sum() >= 2 else np.nan)
    ratio, lsl = np.array(ratio), np.array(lsl)
    if np.isfinite(ratio).sum() > 3:
        f = np.isfinite(ratio)
        o["P2b"] = dict(n=int(f.sum()), accel_ratio_q=np.nanquantile(ratio, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
                        frac_ratio_lt_0p1=float(np.mean(ratio[f] < 0.1)), frac_ratio_gt_0p2=float(np.mean(ratio[f] > 0.2)),
                        dlnmdot_dt_x_tc_q=np.nanquantile(lsl, [0.25, 0.5, 0.75]).round(2).tolist(),
                        margin_crosses_zero_frac=float(np.mean([np.sign(Mg[u][late][0]) != np.sign(Mg[u][late][-1]) for u in idx])))
    # ---- P2c: what shape of margin makes the bits step? local fits of m(t) around the step centre, then softplus.
    if len(idx) > 3:
        import slow_hmany as SH2
        res_w = {"linear_t": [], "quad_logt": [], "linear_logt": []}
        wb = []
        rr2 = {"linear_t": [], "quad_logt": [], "linear_logt": []}
        for u in idx[:400]:
            tc = 10 ** mu_b[u]
            w = (st >= tc / 3) & (st <= tc * 3)
            if w.sum() < 6:
                continue
            tt, mm, xx = st[w], Mg[u][w], np.log10(st[w])
            fits = {"linear_t": np.polyval(np.polyfit(tt, mm, 1), tt), "quad_logt": np.polyval(np.polyfit(xx, mm, 2), xx),
                    "linear_logt": np.polyval(np.polyfit(xx, mm, 1), xx)}
            bits_u = B[u][w]
            mu1, w1, _, _, _, _ = SH2.sigfit(xx, bits_u[None], np.linspace(xx[0], xx[-1], 60))
            wb.append(4.394 * w1[0])
            for kf, mf in fits.items():
                bf = np.log1p(np.exp(-mf)) / np.log(2)
                muf, wf, _, _, _, _ = SH2.sigfit(xx, bf[None], np.linspace(xx[0], xx[-1], 60))
                res_w[kf].append(4.394 * wf[0])
                rr2[kf].append(1 - np.sum((mf - mm) ** 2) / max(np.sum((mm - mm.mean()) ** 2), 1e-30))
        wb = np.array(wb)
        o["P2c"] = dict(n=int(len(wb)), bits_width_median=float(np.median(wb)),
                        **{f"width_ratio_bits_over_{k}": float(np.median(wb / np.maximum(np.array(v), 1e-9))) for k, v in res_w.items()},
                        **{f"R2_margin_{k}": float(np.median(v)) for k, v in rr2.items()})
    # ---- P5: curvature along the velocity in the late window
    cs, cv = m["curv_steps"], m["curv"]
    lw = cs >= late0
    if lw.sum() > 2:
        o["P5"] = dict(frac_negative=float(np.mean(cv[lw] < 0)), min=float(cv[lw].min()), q=np.quantile(cv[lw], [0.1, 0.5, 0.9]).tolist(),
                       frac_negative_early=float(np.mean(cv[~lw] < 0)) if (~lw).sum() else None)
    # ---- P6: planted-mode coefficients: onsets vs strength, pre-onset decay
    beta = m["beta"] / m["beta_bayes"][None]
    s = np.abs(m["beta_bayes"])
    lags = m["mode_lags"]
    rows = []
    for k in range(beta.shape[1]):
        b = beta[:, k]
        on = st[np.argmax(b >= 0.5)] if (b >= 0.5).any() else np.nan
        # pre-onset trend after the early cascade: slope of b over [late0, onset/2]
        w = (st >= late0) & (st <= (on / 2 if np.isfinite(on) else st[-1]))
        pre = float(np.polyfit(st[w], b[w], 1)[0]) if w.sum() >= 3 else np.nan
        dip = float(b[st >= late0].min() - b[np.argmax(st >= late0)]) if late.any() else np.nan
        rows.append(dict(k=k, lag=int(lags[k]), s=float(s[k]), onset=float(on), pre_onset_slope=pre, b_at_late0=float(b[np.argmax(late)]),
                         b_end=float(b[-1]), dip_after_late0=dip))
    o["P6_modes"] = rows
    ons = np.array([r_["onset"] for r_ in rows])
    fin = np.isfinite(ons) & (ons > late0)
    if fin.sum() >= 3:
        o["P6"] = dict(n_late_onsets=int(fin.sum()),
                       corr_logonset_logs=float(np.corrcoef(np.log(ons[fin]), np.log(s[fin]))[0, 1]),
                       slope_logonset_vs_logs=float(np.polyfit(np.log(s[fin]), np.log(ons[fin]), 1)[0]),
                       frac_late_modes_decaying_first=float(np.mean([r_["pre_onset_slope"] < 0 for r_, f_ in zip(rows, fin) if f_])),
                       never_learned=int(np.sum(~np.isfinite(ons))))
    return o



# ============================================================================ cross-run comparisons (P3 seeds, P4 eps, P7 lr, chi ladder)
def agg_curves(m):
    st = m["steps"].astype(float)
    U = m["usage"]
    n = U.shape[1]
    ly = m["lyap"]
    return dict(st=st, loss=m["loss"], gain_ge3=U[:, 2:].sum(1), mean_lag=(U * np.arange(1, n + 1)).sum(1) / np.maximum(U.sum(1), 1e-12),
                ell=1 / np.maximum(ly[:, 0] - ly[:, 1], 1e-9))


def seed_compare(tags, late0=None):
    ms = [load_meas(t) for t in tags]
    C = [agg_curves(m) for m in ms]
    st = C[0]["st"]
    late0 = late0 or late_start(st, C[0]["loss"])
    late = st >= late0
    out = dict(tags=tags, late0=float(late0))
    for k in ("loss", "gain_ge3", "mean_lag", "ell"):
        Y = np.array([c[k][late] for c in C])
        spread = Y.std(0).mean()
        change = np.abs(Y.mean(0)[-1] - Y.mean(0)[0])
        out[k] = dict(seed_sd_mean=float(spread), late_change=float(change), sd_over_change=float(spread / max(change, 1e-12)),
                      end_values=Y[:, -1].tolist())
    # unit-level onsets
    import slow_hmany as SH
    x = np.log10(st[late])
    mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 120)
    L, MU = [], []
    for m in ms:
        loc, mu_b, W_b = SH._detect_loc(x, m["bits"].T[:, late], mus, np.random.default_rng(0))
        L.append(loc); MU.append(mu_b)
    pairs = []
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            both = L[i] & L[j]
            if both.sum() > 5:
                pairs.append(dict(n_both=int(both.sum()), corr_mu=float(np.corrcoef(MU[i][both], MU[j][both])[0, 1]),
                                  median_abs_dmu=float(np.median(np.abs(MU[i][both] - MU[j][both])))))
    out["unit_onsets"] = pairs
    return out


def shift_vs_rescale(t_ref, y_ref, t, y, window):
    """best absolute time shift D (y(t) ~ y_ref(t - D)) vs best rescale a (y(t) ~ y_ref(t / a)) over window."""
    f = lambda tt: np.interp(np.log(np.maximum(tt, 1)), np.log(np.maximum(t_ref, 1)), y_ref)
    w = window
    sc = np.std(y[w]) + 1e-12
    Ds = np.linspace(-0.5 * t[w][0], 3 * t[w][0], 400)
    rs_shift = [np.sqrt(np.mean((y[w] - f(t[w] - D)) ** 2)) / sc for D in Ds]
    As = np.exp(np.linspace(np.log(0.3), np.log(10), 400))
    rs_scale = [np.sqrt(np.mean((y[w] - f(t[w] / a)) ** 2)) / sc for a in As]
    i, j = int(np.argmin(rs_shift)), int(np.argmin(rs_scale))
    return dict(best_shift=float(Ds[i]), rms_shift=float(rs_shift[i]), best_rescale=float(As[j]), rms_rescale=float(rs_scale[j]),
                rms_none=float(np.sqrt(np.mean((y[w] - f(t[w])) ** 2)) / sc))



def logistic_fit_t(t, y):
    """y ~ y0 + D / (1 + exp(-lam (t - tc))) in LINEAR t (grid over tc, lam; linear LS for y0, D). Returns tc, lam, L = lam tc, R2."""
    best = (np.inf, None)
    tcs = np.exp(np.linspace(np.log(t[0] * 0.5), np.log(t[-1] * 1.5), 80))
    for tc in tcs:
        for L in np.exp(np.linspace(np.log(0.5), np.log(40), 40)):
            lam = L / tc
            S = 1 / (1 + np.exp(-np.clip(lam * (t - tc), -60, 60)))
            A = np.stack([np.ones_like(t), S], 1)
            c, *_ = np.linalg.lstsq(A, y, rcond=None)
            sse = np.sum((A @ c - y) ** 2)
            if sse < best[0]:
                best = (sse, (tc, lam, L, c[1]))
    tc, lam, L, D = best[1]
    r2 = 1 - best[0] / max(np.sum((y - y.mean()) ** 2), 1e-30)
    return dict(tc=float(tc), lam=float(lam), L=float(L), D=float(D), R2=float(r2))


def step_mechanism(tag, max_units=400):
    """P2b/P2c mechanism. (a) Each planted mode's amplitude beta_k(t): logistic in linear t, L = lam t_c (= ln of the
    inverse seed for a two-factor escape). (b) Each localised unit's margin change decomposed (linearised in the logits)
    into the planted modes' contributions; the dominant mode's share and timing; the acceleration ratio of the dominant
    contribution alone vs of the full margin (is the full ratio ~1 because a smooth background drift dilutes the escape?)."""
    import slow_hmany as SH
    m = load_meas(tag)
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    st = m["steps"].astype(float)
    late0 = late_start(st, m["loss"])
    late = st >= late0
    beta = m["beta"]
    sB = m["beta_bayes"]
    # (a) per-mode logistics
    mrows = []
    for k in range(beta.shape[1]):
        y = beta[late, k] / sB[k]
        if np.ptp(y) < 0.1:
            continue
        f = logistic_fit_t(st[late], y)
        f.update(k=k, lag=modes[k][0], s=float(abs(sB[k])), change=float(y[-1] - y[0]))
        mrows.append(f)
    # (b) unit decomposition
    xl = np.log10(st[late])
    mus = np.linspace(xl[0] - 0.3, xl[-1] + 0.3, 120)
    B = m["bits"].T
    loc, mu_b, W_b = SH._detect_loc(xl, B[:, late], mus, np.random.default_rng(0))
    uc, uy = m["units_ctx"], m["units_y"]
    idx = np.array(np.unravel_index(uc, (V,) * n))  # tokens of each unit's context [n, N]
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    lpos = jax.jit(lambda q: prefix_logits(q, n, False, cfg.get("variant", "mult"))[-1])
    Z = np.array([np.asarray(lpos(unflat(th, like)))[uc] for th in r["theta"]])  # [T, N, V]
    Mg = m["margin"]  # [T, N]
    phis = np.array([walsh(pS, V) for d, s_, pS, qS in modes])
    psis = np.array([walsh(qS, V) for d, s_, pS, qS in modes])
    lags = np.array([d for d, *_ in modes])

    def mdot(y, t):
        w = (st >= t / 1.25) & (st <= t * 1.25)
        return np.polyfit(st[w], y[w], 1)[0] if w.sum() >= 3 else np.nan
    rows = []
    for u in np.where(loc)[0][:max_units]:
        tc = 10 ** mu_b[u]
        i0, i1 = np.searchsorted(st, tc / 2), min(np.searchsorted(st, 2 * tc), len(st) - 1)
        imid = np.searchsorted(st, tc)
        z = Z[imid, u]
        q = np.exp(z - z.max()); q[uy[u]] = 0; q /= q.sum()
        # d m / d z: +1 on the target, -q on the others; mode k moves z by dbeta_k phi_k(x_{n+1-d}) psi_k(.)
        gk = np.array([phis[k][idx[n - lags[k], u]] * (psis[k][uy[u]] - q @ psis[k]) for k in range(len(modes))])  # [K]
        contrib = beta[:, :] * gk[None, :]  # [T, K] (linearised contribution of each mode to m, up to a constant)
        dC = contrib[i1] - contrib[i0]
        dM = Mg[i1, u] - Mg[i0, u]
        kd = int(np.argmax(np.abs(dC)))
        cd = contrib[:, kd]
        rf, rd = mdot(Mg[:, u], tc / 2) / mdot(Mg[:, u], tc), mdot(cd, tc / 2) / mdot(cd, tc)
        rows.append(dict(dM=float(dM), planted_sum_share=float(dC.sum() / dM) if abs(dM) > 1e-9 else np.nan,
                         dominant_share=float(dC[kd] / dM) if abs(dM) > 1e-9 else np.nan, dominant_mode=kd,
                         ratio_full=float(abs(rf)), ratio_dominant=float(abs(rd)), width=float(W_b[u]), tc=float(tc)))
    mt = {x["k"]: x for x in mrows}
    for x in rows:
        k = x["dominant_mode"]
        x["dominant_mode_tc"] = mt[k]["tc"] if k in mt else np.nan
        x["dominant_mode_L"] = mt[k]["L"] if k in mt else np.nan
    q = lambda key: np.nanquantile([x[key] for x in rows], [0.25, 0.5, 0.75]).round(3).tolist() if rows else None
    out = dict(tag=tag, n_modes_moving=len(mrows),
               mode_L_q=np.quantile([x["L"] for x in mrows], [0.1, 0.5, 0.9]).round(2).tolist() if mrows else None,
               mode_R2_q=np.quantile([x["R2"] for x in mrows], [0.1, 0.5, 0.9]).round(3).tolist() if mrows else None,
               corr_log_mode_tc_vs_log_s=float(np.corrcoef(np.log([x["tc"] for x in mrows]), np.log([x["s"] for x in mrows]))[0, 1]) if len(mrows) > 3 else None,
               slope_log_mode_tc_vs_log_s=float(np.polyfit(np.log([x["s"] for x in mrows]), np.log([x["tc"] for x in mrows]), 1)[0]) if len(mrows) > 3 else None,
               n_units=len(rows), planted_sum_share_q=q("planted_sum_share"), dominant_share_q=q("dominant_share"),
               accel_ratio_full_q=q("ratio_full"), accel_ratio_dominant_q=q("ratio_dominant"),
               unit_tc_over_mode_tc_q=np.nanquantile([x["tc"] / x["dominant_mode_tc"] for x in rows], [0.25, 0.5, 0.75]).round(3).tolist() if rows else None,
               modes=mrows)
    return out



def residual_drive(tag, every=1):
    """Per planted mode k and checkpoint: residual correlation rho_k(t) = E[(e_y - p(.|c)) . psi_k phi_k(x_{n+1-d_k})] / V
    at the last position (the current-model drive of that mode's read/write pair; = s_k-like at init)."""
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    K = max(x[0] for x in modes)
    Pm = prefix_marginals(window_probs(V, K, modes, n + 1), V, n)
    J = Pm[n]; Pc = J.sum(1)
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    lpos = jax.jit(lambda q: jax.nn.softmax(prefix_logits(q, n, False, cfg.get("variant", "mult"))[-1], -1))
    phis = [walsh(pS, V)[idx[n - d]] for d, s_, pS, qS in modes]
    psis = [walsh(qS, V) for d, s_, pS, qS in modes]
    emp = np.array([np.sum(J * (ph[:, None] * ps[None, :])) for ph, ps in zip(phis, psis)]) / V
    out = []
    for th in r["theta"][::every]:
        P = np.asarray(lpos(unflat(th, like)))
        mod = np.array([np.sum(Pc * ph * (P @ ps)) for ph, ps in zip(phis, psis)]) / V
        out.append(emp - mod)
    return r["steps"][::every], np.array(out), np.array([x[0] for x in modes]), np.array([x[1] for x in modes])


def frontier_laws(tag, thr=0.5):
    """Per-lag half-times t_half(d) (usage fraction U_d crosses thr) vs candidate laws:
    (A) one power: t ~ 1/(c_d R_d);  (v3) overdamped: t ~ 1/(c_d R_d)^2;  with c_d = exp(-g (d-1)) (g = Lyapunov gap at the
    late start) and R_d = the lag-d residual drive sqrt(sum_k rho_k^2) at the late start. Also the slope d(lag)/d ln t."""
    m = load_meas(tag)
    st = m["steps"].astype(float)
    late0 = late_start(st, m["loss"])
    U = m["usage"] / np.maximum(m["usage_bayes"][None], 1e-12)
    n = U.shape[1]
    th = {}
    for d in range(1, n + 1):
        u = U[:, d - 1]
        ok = np.where(u >= thr)[0]
        if len(ok):
            j = ok[0]
            th[d] = float(np.exp(np.interp(thr, [u[j - 1], u[j]], [np.log(max(st[j - 1], 1)), np.log(st[j])]))) if j > 0 else float(st[j])
    ly = m["lyap"]
    i0 = int(np.searchsorted(st, late0))
    g = float(ly[i0, 0] - ly[i0, 1])
    steps_r, rho, lags, s = residual_drive(tag)
    j0 = int(np.searchsorted(steps_r, late0))
    R = {d: float(np.sqrt(np.sum(rho[j0, lags == d] ** 2))) for d in range(1, n + 1)}
    late_lags = [d for d in th if th[d] > late0]
    out = dict(tag=tag, late0=float(late0), g_gap_at_late0=g, t_half_by_lag=th, R_drive_at_late0=R, late_lags=late_lags,
               kappa_s=0.3)
    if len(late_lags) >= 3:
        lt = np.log([th[d] for d in late_lags])
        dd = np.array(late_lags, float)
        out["slope_lag_per_efold"] = float(np.polyfit(lt, dd, 1)[0])
        out["slope_lag_per_decade"] = float(np.polyfit(lt / np.log(10), dd, 1)[0])
        gl = np.array([ly[np.searchsorted(st, th[d]), 0] - ly[np.searchsorted(st, th[d]), 1] for d in late_lags])
        out["g_gap_at_t_half"] = gl.tolist()
        gm = float(np.mean(gl))
        out["pred_slope_per_efold"] = {"A_one_power_1/(kappa_s+g)": 1 / (0.3 + gm), "v3_1/(2(kappa_s+g))": 1 / (2 * (0.3 + gm)),
                                       "strength_only_1/kappa_s": 1 / 0.3}
        x = np.log([np.exp(-g * (d - 1)) * max(R[d], 1e-12) for d in late_lags])
        out["power_p_fit_log_t_vs_log_cR"] = float(-np.polyfit(x, lt, 1)[0])
        out["corr_log_t_vs_log_cR"] = float(np.corrcoef(x, lt)[0, 1])
    return out



def mode_geometry(tag, ks=None, every=1):
    """For planted modes k: the read vector r_k = B psi_k / |psi_k|^2 (state -> the mode's output pattern) and the carried
    contrast c_k = E_stat[phi_k(x_{n+1-d_k}) v_n] (unnormalised last-position state's dependence on the mode's input, carried
    d_k - 1 steps). a_k = r_k . c_k is the stationary-weighted mode amplitude; d ln a = d ln|r| + d ln|c| + d ln cos(r, c)
    splits its change into read norm, write/transport norm, and read-carrier alignment. Gauge-covariant (r . c invariant)."""
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    K = max(x[0] for x in modes)
    Pm = prefix_marginals(window_probs(V, K, modes, n + 1), V, n)
    Pc = Pm[n].sum(1)
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    ks = range(len(modes)) if ks is None else ks

    @jax.jit
    def states(q):
        v = q["h0"][None]
        l = jnp.concatenate([jnp.ones((V, 1)), q["emb"]], -1)
        for t in range(n):
            v = jnp.einsum("pi,xj,ijk->pxk", v, l, q["A"]).reshape(-1, v.shape[-1])
        return v
    out = {k: dict(rn=[], cn=[], cos=[], a=[]) for k in ks}
    for th in r["theta"][::every]:
        q = unflat(th, like)
        v = np.asarray(states(q))
        Bc = np.asarray(q["B"]); Bc = Bc - Bc.mean(1, keepdims=True)
        for k in ks:
            d, s_, pS, qS = modes[k]
            psi = walsh(qS, V)
            rk = Bc @ psi / (psi @ psi)
            ck = (walsh(pS, V)[idx[n - d]] @ v) / V ** n  # uniform-measure (Walsh) contrast: no leakage from correlated tokens
            out[k]["rn"].append(np.linalg.norm(rk)); out[k]["cn"].append(np.linalg.norm(ck))
            out[k]["cos"].append(rk @ ck / (np.linalg.norm(rk) * np.linalg.norm(ck) + 1e-300)); out[k]["a"].append(rk @ ck)
    return r["steps"][::every], {k: {kk: np.array(vv) for kk, vv in v.items()} for k, v in out.items()}



def mode_amp_fn(cfg, k):
    """a_k(theta) = r_k . c_k (read of the mode's output pattern times the uniform-measure carried contrast), jax."""
    V, n = cfg["V"], cfg["n"]
    d, s_, pS, qS = [tuple(x) for x in cfg["modes"]][k]
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    phi = jnp.asarray(walsh(pS, V)[idx[n - d]]) / V ** n
    psi = jnp.asarray(walsh(qS, V))

    def a(q):
        v = q["h0"][None]
        l = jnp.concatenate([jnp.ones((V, 1)), q["emb"]], -1)
        for t in range(n):
            v = jnp.einsum("pi,xj,ijk->pxk", v, l, q["A"]).reshape(-1, v.shape[-1])
        Bc = q["B"] - jnp.mean(q["B"], 1, keepdims=True)
        return (phi @ v) @ (Bc @ psi) / (psi @ psi)
    return a


def frozen_control(tag, k, steps=150000, out_tag=None):
    """Frozen-background control for planted mode k: from theta* (late start of run `tag`) train ONLY inside the 4-dim
    subspace spanned by the block gradients of a_k (A, emb, B, h0) at theta*; everything else frozen. Records a_k and the
    loss; compare with a_k along the full run."""
    out_tag = out_tag or f"{tag}_frozen_k{k}"
    fn = os.path.join(CACHE, out_tag + ".npz")
    if os.path.exists(fn):
        return fn
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    st = r["steps"].astype(float)
    i0 = int(np.searchsorted(st, late_start(st, r["loss"])))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    th0 = jnp.asarray(r["theta"][i0])
    afn = mode_amp_fn(cfg, k)
    ga = np.asarray(jax.grad(lambda v: afn(unflat_j(v, like)))(th0))
    off, dirs = 0, []
    for b in KEYS:
        sz = int(np.prod(like[b].shape))
        d_ = np.zeros_like(ga); d_[off:off + sz] = ga[off:off + sz]; off += sz
        if np.linalg.norm(d_) > 1e-12:
            dirs.append(d_ / np.linalg.norm(d_))
    D = jnp.asarray(np.stack(dirs, 0))
    Lf = lambda x: pop_loss(unflat_j(th0 + x @ D, like), Pm, n)
    g = jax.grad(Lf)
    run = jax.jit(lambda x: jax.lax.fori_loop(0, 500, lambda i, y: y - lr * g(y), x))
    af = jax.jit(lambda x: afn(unflat_j(th0 + x @ D, like)))
    x = jnp.zeros(len(dirs))
    T, A_, L_ = [0], [float(af(x))], [float(Lf(x))]
    for s_ in range(steps // 500):
        x = run(x)
        T.append((s_ + 1) * 500); A_.append(float(af(x))); L_.append(float(Lf(x)))
    full = np.array([float(afn(unflat(th, like))) for th in r["theta"][i0:]])
    np.savez(fn, t=np.array(T) + st[i0], a=np.array(A_), loss=np.array(L_), t_full=st[i0:], a_full=full, k=k, s=modes[k][1],
             x=np.asarray(x))
    log(out_tag, "done")
    return fn



def continue_masked(tag, freeze, steps=None, out_tag=None):
    """Continue run `tag` from its late start theta* with whole parameter blocks frozen (freeze: subset of KEYS);
    saves checkpoints like train() so measure()/analyse_run() apply."""
    out_tag = out_tag or f"{tag}_freeze_{'+'.join(freeze)}"
    fn = os.path.join(CACHE, out_tag + ".npz")
    if os.path.exists(fn):
        return fn
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    st = r["steps"]
    i0 = int(np.searchsorted(st.astype(float), late_start(st.astype(float), r["loss"])))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    p = unflat(r["theta"][i0], like)
    g = jax.grad(lambda q: pop_loss(q, Pm, n))
    mask = {k: (0.0 if k in freeze else 1.0) for k in KEYS}
    step = lambda q: {k: q[k] - lr * mask[k] * gq for k, gq in g(q).items()}
    runs = {}
    lossf = jax.jit(lambda q: pop_loss(q, Pm, n))
    th, Ls, ss = [], [], []
    cur = int(st[i0])
    for s_ in st[i0:]:
        todo = int(s_) - cur
        while todo > 0:
            c = min(1 << (todo.bit_length() - 1), 4096)
            if c not in runs:
                runs[c] = jax.jit(lambda q, c=c: jax.lax.fori_loop(0, c, lambda j, x: step(x), q))
            p = runs[c](p); todo -= c
        cur = int(s_)
        th.append(flat(p)); Ls.append(float(lossf(p))); ss.append(cur)
    c2 = dict(cfg); c2["continued_from"] = tag; c2["freeze"] = list(freeze)
    np.savez(fn, steps=np.array(ss), theta=np.array(th), loss=np.array(Ls), cfg=json.dumps(c2), bayes=r["bayes"], secs=0.0)
    log(out_tag, "done")
    return fn



def verdicts(o):
    """Automatic pass/fail per phenomenon from an analyse_run() dict (criteria written down before the ablation table)."""
    v = {}
    p1 = o.get("P1", {})
    g = p1.get("gain_lag_ge3", {})
    f = p1.get("frontier_dstar", {})
    v["P1"] = bool(g and g["R2_log"] >= 0.9 and g["rel_change"] >= 0.15 and p1.get("decades_late", 0) >= 1.0
                   and f and f["end"] - f["start"] >= 2)
    p2 = o.get("P2", {})
    v["P2"] = bool(p2 and p2["frac_localised"] >= 0.2 and p2["width_dex_q"] and 0.1 <= p2["width_dex_q"][1] <= 0.5
                   and (p2["onset_iqr_dex"] or 0) >= 0.3)
    p2b = o.get("P2b")
    v["P2b"] = bool(p2b and p2b["frac_ratio_gt_0p2"] >= 0.5 and p2b["dlnmdot_dt_x_tc_q"][1] < 0)
    p2c = o.get("P2c")
    v["P2c"] = bool(p2c and p2c["width_ratio_bits_over_quad_logt"] < 0.5)
    p5 = o.get("P5")
    v["P5"] = bool(p5 and p5["frac_negative"] <= 0.1)
    p6 = o.get("P6")
    v["P6"] = bool(p6 and p6["frac_late_modes_decaying_first"] >= 0.2 and p6["slope_logonset_vs_logs"] <= -1.0)
    return v


def analyse_all(tags=None):
    tags = tags or sorted(t[:-9] for t in os.listdir(CACHE) if t.endswith("_meas.npz"))
    res = {}
    for t in tags:
        try:
            o = analyse_run(t)
            o["verdicts"] = verdicts(o)
            res[t] = o
        except Exception as e:  # noqa: BLE001
            res[t] = dict(error=repr(e))
        log("analysed", t, res[t].get("verdicts"))
    save("runs", res)
    return res



def step_origin(tag, order=(1, 2)):
    """Where do per-unit steps come from? Recompute the units' margins m_u(t) from (i) the exact trajectory, (ii) a
    parameter trajectory smoothed by a cubic in log t over the late window (every parameter separately), and (iii) the
    Taylor expansion of m_u in the parameter displacement theta(t) - theta(t*) about the late start t*, to first and second
    order (jvp). Then run the same HM detector on bits = softplus(-m)/ln 2 for each version."""
    import slow_hmany as SH
    r = load(tag); m = load_meas(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    st = r["steps"].astype(float)
    late0 = late_start(st, r["loss"])
    late = st >= late0
    i0 = int(np.argmax(late))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    uc, uy = jnp.asarray(m["units_ctx"]), jnp.asarray(m["units_y"])
    N = len(uc)

    def marg(v):
        f = prefix_logits(unflat_j(v, like), n, False, cfg.get("variant", "mult"))[-1][uc]
        zt = f[jnp.arange(N), uy]
        fo = f.at[jnp.arange(N), uy].set(-jnp.inf)
        return zt - jax.scipy.special.logsumexp(fo, axis=1)
    margj = jax.jit(marg)
    TH = r["theta"]
    th0 = jnp.asarray(TH[i0])
    xs = np.log10(st[late])
    Q = np.stack([np.ones_like(xs), xs, xs ** 2, xs ** 3], 1)
    C, *_ = np.linalg.lstsq(Q, TH[late], rcond=None)
    THs = Q @ C
    versions = {"exact": np.array([np.asarray(margj(jnp.asarray(t))) for t in TH[late]]),
                "cubic_smoothed_params": np.array([np.asarray(margj(jnp.asarray(t))) for t in THs])}
    m0 = np.asarray(margj(th0))
    jv = jax.jit(lambda dv: jax.jvp(marg, (th0,), (dv,))[1])
    hv = jax.jit(lambda dv: jax.jvp(lambda w: jax.jvp(marg, (w,), (dv,))[1], (th0,), (dv,))[1])
    lin, quad = [], []
    for t in TH[late]:
        dv = jnp.asarray(t) - th0
        a1 = np.asarray(jv(dv)); lin.append(m0 + a1)
        if 2 in order:
            quad.append(m0 + a1 + 0.5 * np.asarray(hv(dv)))
    versions["taylor1"] = np.array(lin)
    if quad:
        versions["taylor2"] = np.array(quad)
    mus = np.linspace(xs[0] - 0.3, xs[-1] + 0.3, 120)
    out = dict(tag=tag)
    for k, Mv in versions.items():
        bits = (np.logaddexp(0, -Mv) / np.log(2)).T
        loc, mu_b, W_b = SH._detect_loc(xs, bits, mus, np.random.default_rng(0))
        err = float(np.median(np.abs(Mv - versions["exact"]).max(0))) if k != "exact" else 0.0
        out[k] = dict(frac_localised=float(loc.mean()), width_q=np.quantile(W_b[loc], [0.1, 0.5, 0.9]).round(3).tolist() if loc.sum() > 3 else None,
                      onset_iqr=float(np.subtract(*np.quantile(mu_b[loc], [0.75, 0.25]))) if loc.sum() > 3 else None,
                      median_max_abs_margin_err=err)
    return out



def mode_kernel(tag, ks, every=2):
    """Mode-space kernel along the run: K_kj(t) = <grad a_k, grad a_j> over all parameters (a_k = r_k . c_k), the residual
    drive rho_j(t) of every planted mode, and the realised da_k/dtau vs the planted-subspace prediction
    sum_j K_kj rho_j * V (the gradient of the loss along a_k contributed by the planted residuals; the rest is the
    non-planted residual and second-order terms)."""
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    allk = list(range(len(modes)))
    afns = [mode_amp_fn(cfg, k) for k in allk]
    grads = jax.jit(lambda v: jnp.stack([jax.grad(lambda w, f=f: f(unflat_j(w, like)))(v) for f in afns]))
    amps = jax.jit(lambda v: jnp.stack([f(unflat_j(v, like)) for f in afns]))
    stp, rho, lags, s_ = residual_drive(tag, every=every)
    Ks, A = [], []
    for th in r["theta"][::every]:
        G = np.asarray(grads(jnp.asarray(th)))
        Ks.append(G[ks] @ G.T)
        A.append(np.asarray(amps(jnp.asarray(th))))
    Ks, A = np.array(Ks), np.array(A)
    tau = stp * lr
    adot = np.gradient(A[:, ks], tau, axis=0)
    pred = np.einsum("tkj,tj->tk", Ks, rho) * V
    return dict(steps=stp, K=Ks, rho=rho, a=A, adot=adot, pred=pred, ks=ks, s=s_, lags=lags)



def lyap_spectrum(tag, every=3, length=4000):
    fn = os.path.join(CACHE, tag + "_lyap.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return z["steps"], z["lyap"]
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, chi = cfg["V"], cfg["chi"]
    modes = [tuple(x) for x in cfg["modes"]]
    seq = sample_sequence(V, max(x[0] for x in modes), modes, length, seed=7)
    like = init_params(jax.random.PRNGKey(0), V, chi, 0.1)
    out = [lyapunov(unflat(th, like), seq, k=chi) for th in r["theta"][::every]]
    np.savez(fn, steps=r["steps"][::every], lyap=np.array(out))
    return r["steps"][::every], np.array(out)


def ladder_summary(chis=(4, 8, 16, 32), seeds=(0, 1, 2)):
    """H-dmft: per chi, seed spread of the late aggregates (sd / mean late change), unit-onset reproducibility across seeds,
    and seed spread of the Lyapunov spectrum (sd over seeds / spread of the spectrum), at matched times."""
    out = {}
    for c in chis:
        tags = ["s2_v4n8_chi%d" % c + ("" if sd == 0 else f"_seed{sd}") for sd in seeds]
        tags = [t for t in tags if os.path.exists(os.path.join(CACHE, t + "_meas.npz"))]
        if len(tags) < 2:
            continue
        sc = seed_compare(tags)
        sp = [lyap_spectrum(t) for t in tags]
        st = sp[0][0].astype(float)
        late = st >= sc["late0"]
        L = np.array([s_[1] for s_ in sp])  # [seed, T, chi]
        sd = L[:, late].std(0)  # [T, chi]
        spread = np.ptp(L[:, late].mean(0), axis=1, keepdims=True)
        out[str(c)] = dict(tags=tags, aggregate={k: sc[k]["sd_over_change"] for k in ("loss", "gain_ge3", "mean_lag", "ell")},
                           loss_end_sd=float(np.std([x for x in sc["loss"]["end_values"]])),
                           unit_onsets=sc["unit_onsets"],
                           lyap_sd_over_spread_median=float(np.median(sd / np.maximum(spread, 1e-12))),
                           lyap_top2_late=L[:, late][:, -1, :2].tolist())
        log("ladder", c, out[str(c)]["aggregate"], out[str(c)]["unit_onsets"], out[str(c)]["lyap_sd_over_spread_median"])
    save("chi_ladder", out)
    return out



def onset_last(m, k, thr=0.5):
    b = m["beta"][:, k] / m["beta_bayes"][k]
    st = m["steps"].astype(float)
    below = np.where(b < thr)[0]
    if len(below) == 0 or below[-1] == len(b) - 1:
        return np.nan
    j = below[-1] + 1
    return float(np.exp(np.interp(thr, [b[j - 1], b[j]], [np.log(st[j - 1]), np.log(st[j])])))


def final_collect():
    """Cross-run results -> minimal.json keys (seeds, eps, lr, interventions, controls, frontier, step origin)."""
    ex = lambda t: os.path.exists(os.path.join(CACHE, t + "_meas.npz"))
    out = {}
    pairs = {"seeds_chi16": ["s2_v4n8_chi16", "s2_v4n8_chi16_seed1", "s2_v4n8_chi16_seed2"],
             "seeds_chi8": ["s2_v4n8_chi8", "s2_v4n8_chi8_seed1", "s2_v4n8_chi8_seed2"],
             "seeds_chi4": ["s2_v4n8_chi4", "s2_v4n8_chi4_seed1", "s2_v4n8_chi4_seed2"],
             "seeds_chi32": ["s2_v4n8_chi32", "s2_v4n8_chi32_seed1", "s2_v4n8_chi32_seed2"]}
    for k, tags in pairs.items():
        tags = [t for t in tags if ex(t)]
        if len(tags) >= 2:
            out[k] = seed_compare(tags)
    for ref, alt, key in (("s2_v4n8_chi16", "s2_v4n8_chi16_eps0.03", "eps_chi16"), ("s2_v4n8_chi8", "s2_v4n8_chi8_eps0.03", "eps_chi8"),
                          ("s2_v4n8_chi16_lr0.05", "A_eps0.03", "eps_chi16_lr0.05"), ("s2_v4n8_chi16_lr0.05", "A_eps0.01", "eps0.01_chi16_lr0.05")):
        if ex(ref) and ex(alt):
            a, b = agg_curves(load_meas(ref)), agg_curves(load_meas(alt))
            w = b["st"] >= late_start(a["st"], a["loss"]) * 1.5
            out[key] = {k: shift_vs_rescale(a["st"], a[k], b["st"], b[k], w) for k in ("loss", "gain_ge3", "mean_lag", "ell")}
    lrc = {}
    for alt, lr in (("s2_v4n8_chi16_lr0.05", 0.05), ("s2_v4n8_chi16_lr0.025", 0.025), ("s2_v4n8_chi16_gd_lr0.2", 0.2)):
        if ex(alt):
            a, b = agg_curves(load_meas("s2_v4n8_chi16")), agg_curves(load_meas(alt))
            ta, tb = a["st"] * 0.1, b["st"] * lr
            w = (tb > 600) & (tb < 1e4)
            lrc[alt] = {k: float(np.sqrt(np.mean((np.interp(np.log(tb[w]), np.log(np.maximum(ta, 1e-9)), a[k]) - b[k][w]) ** 2))
                                 / max(np.ptp(b[k][w]), 1e-12)) for k in ("loss", "gain_ge3", "mean_lag", "ell")}
    out["lr_collapse_rms_over_change"] = lrc
    base = load_meas("s2_v4n8_chi16")
    iv = {}
    for t, k, f in (("s2_v4n8_chi16_k44x2.0", 44, 2.0), ("s2_v4n8_chi16_k32x2.0", 32, 2.0), ("s2_v4n8_chi16_k44x4.0", 44, 4.0)):
        if ex(t):
            m = load_meas(t)
            o0, o1 = onset_last(base, k), onset_last(m, k)
            iv[t] = dict(mode=k, factor=f, onset_base=o0, onset_new=o1, speedup=o0 / o1, exponent=float(np.log(o0 / o1) / np.log(f)),
                         pred_one_power=f, pred_v3_overdamped=f ** 2,
                         other_modes_onset_ratio={str(j): onset_last(m, j) / onset_last(base, j) for j in (21, 31, 32, 35, 37, 40, 44) if j != k})
    out["strength_interventions"] = iv
    if ex("s2_v4n8_chi16_freeze_B+h0"):
        fz = load_meas("s2_v4n8_chi16_freeze_B+h0")
        out["freeze_read_control"] = dict(gap_end_full=float(base["loss"][-1] - base["bayes"]), gap_end_frozen_read=float(fz["loss"][-1] - fz["bayes"]),
                                          onsets={str(k): [onset_last(base, k), onset_last(fz, k)] for k in (21, 31, 32, 35, 37, 40, 44)})
    fr = {}
    for k in (44, 40):
        fn = os.path.join(CACHE, f"s2_v4n8_chi16_frozen_k{k}.npz")
        if os.path.exists(fn):
            z = np.load(fn)
            fr[str(k)] = dict(a_over_s_frozen_end=float(z["a"][-1] / z["s"]), a_over_s_full_end=float(z["a_full"][-1] / z["s"]),
                              a_over_s_start=float(z["a"][0] / z["s"]))
    out["frozen_mode_subspace_control"] = fr
    out["frontier_laws_chi16"] = frontier_laws("s2_v4n8_chi16")
    return out



# ============================================================================ transport-front tests (Fable)
def mbar(q, V):
    lbar = jnp.concatenate([jnp.ones(1), jnp.mean(q["emb"], 0)])
    return jnp.einsum("ijk,j->ik", q["A"], lbar), lbar


def eig_lr(Mb):
    """eigenvalues (sorted by |mu| desc), left (row: l M = mu l) and right (M r = mu r) eigenvectors, l_i r_i = 1."""
    w, R = np.linalg.eig(Mb)
    o = np.argsort(-np.abs(w))
    w, R = w[o], R[:, o]
    L = np.linalg.inv(R)  # rows are left eigenvectors with L R = I
    return w, L, R


def a_lin_fn(cfg):
    """Linear-response (mean-field transport) amplitude of every planted mode at every position t >= d:
    a_k(t) = h0 Mbar^(t-d) Delta_phi Mbar^(d-1) B_c psi / |psi|^2, Delta_phi = sum_x phi(x) (M_x - Mbar) / sum phi^2.
    Returns f(params) -> [K, n] (zero where t < d)."""
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    PH = jnp.asarray(np.array([walsh(pS, V) for d, s_, pS, qS in modes]))
    PS = jnp.asarray(np.array([walsh(qS, V) for d, s_, pS, qS in modes]))
    lags = [d for d, *_ in modes]

    def f(q):
        Mb, lbar = mbar(q, V)
        L = jnp.concatenate([jnp.ones((V, 1)), q["emb"]], 1)
        Mx = jnp.einsum("ijk,xj->xik", q["A"], L)
        D = Mx - Mb[None]
        Dphi = jnp.einsum("kx,xab->kab", PH, D) / jnp.sum(PH ** 2, 1)[:, None, None]
        Bc = q["B"] - jnp.mean(q["B"], 1, keepdims=True)
        readv = (Bc @ PS.T) / jnp.sum(PS ** 2, 1)[None]  # [chi, K]
        pw = [jnp.eye(Mb.shape[0])]
        for _ in range(n):
            pw.append(pw[-1] @ Mb)
        hs = [q["h0"] @ pw[m] for m in range(n)]
        out = []
        for k, d in enumerate(lags):
            carried = Dphi[k] @ pw[d - 1] @ readv[:, k]  # [chi]: state at the write step -> logit coefficient
            row = [hs[t - d] @ carried if t >= d else jnp.zeros(()) for t in range(1, n + 1)]
            out.append(jnp.stack(row))
        return jnp.stack(out)
    return f


def feature_grads(q, Pm, cfg):
    """G[k, t] = dL / d(coefficient of phi_k(x_{t+1-d}) psi_k(y) added to the logits at position t) (exact)."""
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    fs = prefix_logits(q, n, False, cfg.get("variant", "mult"))
    G = np.zeros((len(modes), n))
    for t in range(1, n + 1):
        P = np.asarray(jax.nn.softmax(fs[t - 1], -1))
        J = Pm[t]
        idx = np.array(np.unravel_index(np.arange(V ** t), (V,) * t))
        for k, (d, s_, pS, qS) in enumerate(modes):
            if d > t:
                continue
            phi = walsh(pS, V)[idx[t - d]]
            psi = walsh(qS, V)
            # d/dc of -sum P(c,y) log softmax(f + c phi psi)_y  =  -sum_c phi(c) [sum_y J(c,y) psi(y) - J(c) p(c).psi]
            G[k, t - 1] = -(np.sum(phi * (J @ psi)) - np.sum(phi * J.sum(1) * (P @ psi))) / n
    return G


def transport_tests(tag, every=2, tmin_frac=0.5):
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    st = r["steps"].astype(float)
    late0 = late_start(st, r["loss"])
    sel = [i for i in range(0, len(st), every) if st[i] >= tmin_frac * late0]
    afn = a_lin_fn(cfg)
    rows = []
    prev = None
    for i in sel:
        q = unflat(r["theta"][i], like)
        Mb, lbar = mbar(q, V)
        w, Lm, Rm = eig_lr(np.asarray(Mb))
        G = feature_grads(q, Pm, cfg)
        alin = np.asarray(afn(q))
        # directional derivatives of a_lin along d mu_i / d theta (A and emb parts), for the top 8 eigenvalues
        rhs = []
        for ii in range(min(8, len(w))):
            dA = np.einsum("a,j,b->ajb", Lm[ii], np.asarray(lbar), Rm[:, ii])  # d mu_i / d A[a, j, b]
            demb = np.tile(np.einsum("a,ajb,b->j", Lm[ii], np.asarray(q["A"])[:, 1:, :], Rm[:, ii]) / V, (V, 1))
            def jv(part):
                tang = {"A": jnp.asarray(part(dA)), "B": jnp.zeros_like(q["B"]), "emb": jnp.asarray(part(demb)), "h0": jnp.zeros_like(q["h0"])}
                return np.asarray(jax.jvp(afn, (q,), (tang,))[1])
            dad = jv(np.real) + 1j * jv(np.imag)  # sum_theta (d mu_i/d theta)(d a_k(t)/d theta)
            mudot = -np.sum(G * dad)
            rhs.append(mudot / w[ii])
        rows.append(dict(step=st[i], mu=w, rhs=np.array(rhs), alin_last=alin[:, -1], G=G))
    # track eigenvalues by Hungarian matching on |mu_a - mu_b|
    from scipy.optimize import linear_sum_assignment
    MU = [rows[0]["mu"]]
    RH = [rows[0]["rhs"]]
    for j in range(1, len(rows)):
        a, b = MU[-1], rows[j]["mu"]
        C = np.abs(a[:, None] - b[None, :])
        ri, ci = linear_sum_assignment(C)
        order = ci[np.argsort(ri)]
        MU.append(b[order])
        rr = np.full(len(a), np.nan + 0j)
        top = order[:8]
        full = rows[j]["rhs"]
        rr[:8] = [full[t] if t < 8 else np.nan for t in top]
        RH.append(rr)
    MU = np.array(MU)
    taus = np.array([x["step"] for x in rows]) * lr
    lhs = np.diff(np.log(np.abs(MU)), axis=0) / np.diff(taus)[:, None]
    RHm = np.array([0.5 * (np.real(RH[j][:8]) + np.real(RH[j + 1][:8])) for j in range(len(RH) - 1)])
    out = dict(tag=tag, steps=taus.tolist(), mu_tracked=[[complex(z) for z in m_[:8]] for m_ in MU])
    late_mask = np.array([x["step"] for x in rows])[1:] >= late0
    res = {}
    for ii in range(1, 6):
        y, x = lhs[late_mask, ii], RHm[late_mask, ii]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 4:
            sl = float(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2))
            r2 = float(1 - np.sum((y[ok] - sl * x[ok]) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2))
            res[str(ii)] = dict(slope_through0=sl, R2=r2, corr=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                                lhs_median=float(np.median(y[ok])), rhs_median=float(np.median(x[ok])),
                                mu_start=complex(MU[np.argmax(np.array([x_["step"] for x_ in rows]) >= late0), ii]), mu_end=complex(MU[-1, ii]))
    out["eqA_by_eig"] = res
    # linear-response amplitude vs measured regression amplitudes (last position)
    m = load_meas(tag)
    beta = m["beta"]
    stm = m["steps"].astype(float)
    AL = np.array([x["alin_last"] for x in rows])
    Bi = np.array([np.interp(x["step"], stm, beta[:, k]) for x in rows for k in range(beta.shape[1])]).reshape(len(rows), -1)
    lm = np.array([x["step"] for x in rows]) >= late0
    out["alin_vs_beta"] = dict(corr_all=float(np.corrcoef(AL[lm].ravel(), Bi[lm].ravel())[0, 1]),
                               slope=float(np.sum(AL[lm] * Bi[lm]) / np.sum(AL[lm] ** 2)),
                               corr_change=float(np.corrcoef((AL[lm][-1] - AL[lm][0]), (Bi[lm][-1] - Bi[lm][0]))[0, 1]))
    return out



def transport_surgery(tag, sign, at_step=20000, frac=0.1):
    """Test 3: at checkpoint ~at_step add (e^{sign*frac} - 1) Mbar_sub to A_0 (the constant leaf channel: every M_x shifts by
    the same matrix, so the backbone l1, mu1 are unchanged and the transport band is rescaled), then continue exact GD."""
    out_tag = f"{tag}_surg{'p' if sign > 0 else 'm'}{frac}"
    fn = os.path.join(CACHE, out_tag + ".npz")
    if os.path.exists(fn):
        return fn
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    st = r["steps"]
    i0 = int(np.argmin(np.abs(st - at_step)))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    p = unflat(r["theta"][i0], like)
    Mb, lbar = mbar(p, V)
    w, Lm, Rm = eig_lr(np.asarray(Mb))
    Msub = np.asarray(Mb) - np.real(w[0] * np.outer(Rm[:, 0], Lm[0]))  # row-state: Mbar = sum_i mu_i r_i l_i (columns r, rows l)
    A = np.asarray(p["A"]).copy()
    A[:, 0, :] += (np.exp(sign * frac) - 1) * Msub
    p = {**p, "A": jnp.asarray(A)}
    w2, _, _ = eig_lr(np.asarray(mbar(p, V)[0]))
    log(out_tag, "mu before", np.round(w[:5], 3), "after", np.round(w2[:5], 3))
    g = jax.grad(lambda q: pop_loss(q, Pm, n))
    runs = {}
    lossf = jax.jit(lambda q: pop_loss(q, Pm, n))
    th, Ls, ss = [], [], []
    cur = int(st[i0])
    for s_ in st[i0:]:
        todo = int(s_) - cur
        while todo > 0:
            c = min(1 << (todo.bit_length() - 1), 4096)
            if c not in runs:
                runs[c] = jax.jit(lambda q, c=c: jax.lax.fori_loop(0, c, lambda j, x: jax.tree_util.tree_map(lambda a, b: a - lr * b, x, g(x)), q))
            p = runs[c](p); todo -= c
        cur = int(s_)
        th.append(flat(p)); Ls.append(float(lossf(p))); ss.append(cur)
    c2 = dict(cfg); c2["surgery"] = dict(at=int(st[i0]), sign=sign, frac=frac)
    np.savez(fn, steps=np.array(ss), theta=np.array(th), loss=np.array(Ls), cfg=json.dumps(c2), bayes=r["bayes"], secs=0.0,
             mu_before=w[:8], mu_after=w2[:8])
    log(out_tag, "done")
    return fn



def spurious_energy(q, Pm, n, variant="mult"):
    """S_F = sum_t (1/n) E_pi[ df^T (diag p - p p^T) df ], df = the centred logit ERROR (model minus Bayes) minus its
    uniform-measure first-order (single-position ANOVA) part, i.e. the product-feature (interference) error; p stop-gradient."""
    V = q["B"].shape[-1]
    fs = prefix_logits(q, n, False, variant)
    tot = 0.0
    for t in range(1, n + 1):
        f = fs[t - 1]
        p = jax.lax.stop_gradient(jax.nn.softmax(f, -1))
        fb = jnp.asarray(np.log(Pm[t] / Pm[t].sum(1, keepdims=True)))  # Bayes logits: only the model's ERROR is decomposed
        e = f - fb
        fc = (e - jnp.mean(e, 1, keepdims=True)).reshape((V,) * t + (V,))
        f0 = jnp.mean(fc, axis=tuple(range(t)), keepdims=True)
        f1 = f0
        for s_ in range(t):
            ax = tuple(a for a in range(t) if a != s_)
            f1 = f1 + (jnp.mean(fc, axis=ax, keepdims=True) - f0)
        df = (fc - f1).reshape(V ** t, V)
        w = jnp.asarray(Pm[t].sum(1))
        tot = tot + jnp.sum(w * (jnp.sum(p * df ** 2, 1) - jnp.sum(p * df, 1) ** 2)) / n
    return tot


def band_eigs(q, V, k=6, variant="mult"):
    Mb = np.asarray(q["A"][:, 0, :]) if variant == "additive" else np.asarray(mbar(q, V)[0])
    w = np.linalg.eigvals(Mb)
    return w[np.argsort(-np.abs(w))][:k]


def continue_custom(tag, kind, lam=0.0, at_step=20000, out_tag=None):
    """Continue run `tag` from ~at_step with: kind='reweight' (L + lam S_F/2), 'A0only' (only A[:,0,:] trains),
    'planted_only' (gradient = sum_kt G_kt grad a_k^lin(t), G from the current logits), 'plain' (control).
    Records loss, S_F and the top transport eigenvalues at every checkpoint."""
    out_tag = out_tag or f"{tag}_cont_{kind}{'' if kind != 'reweight' else lam}"
    fn = os.path.join(CACHE, out_tag + ".npz")
    if os.path.exists(fn):
        return fn
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    var = cfg.get("variant", "mult")
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    st = r["steps"]
    i0 = int(np.argmin(np.abs(st - at_step)))
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    p = unflat(r["theta"][i0], like)
    L = lambda q: pop_loss(q, Pm, n, False, var)
    if kind == "reweight":
        g = jax.grad(lambda q: L(q) + 0.5 * lam * spurious_energy(q, Pm, n, var))
    elif kind == "lastpos":  # full-context (last position) objective only, from the all-position checkpoint
        POS_MODE["mode"] = "last"
        g = jax.grad(L)
    elif kind in ("A0only", "plain"):
        g0 = jax.grad(L)
        if kind == "A0only":
            def g(q):
                gg = g0(q)
                return {k: (jnp.zeros_like(v).at[:, 0, :].set(v[:, 0, :]) if k == "A" else jnp.zeros_like(v)) for k, v in gg.items()}
        else:
            g = g0
    elif kind == "planted_only":
        afn = a_lin_fn(cfg)
        PH = np.array([walsh(pS, V) for d, s_, pS, qS in modes]); PS = np.array([walsh(qS, V) for d, s_, pS, qS in modes])
        lags = [d for d, *_ in modes]
        feats = []  # per position t: [K, V^t, V] feature tensors F_k(c, y)
        for t in range(1, n + 1):
            idx = np.array(np.unravel_index(np.arange(V ** t), (V,) * t))
            feats.append(jnp.asarray(np.stack([(PH[k][idx[t - lags[k]]][:, None] * PS[k][None, :]) if lags[k] <= t else np.zeros((V ** t, V))
                                                for k in range(len(modes))])))

        def Gfun(q):
            fs = prefix_logits(q, n, False, var)
            def Lc(c):
                return jnp.mean(jnp.stack([-jnp.sum(Pm[t + 1] * jax.nn.log_softmax(fs[t] + jnp.einsum("k,kcy->cy", c[:, t], feats[t]), -1))
                                           for t in range(n)]))
            return jax.grad(Lc)(jnp.zeros((len(modes), n)))

        def g(q):
            G = jax.lax.stop_gradient(Gfun(q))
            return jax.grad(lambda w: jnp.sum(G * afn(w)))(q)
    else:
        raise ValueError(kind)
    lossf = jax.jit(L)
    Sf = jax.jit(lambda q: spurious_energy(q, Pm, n, var))
    runs = {}
    th, Ls, Ss, EG, ss = [], [], [], [], []
    cur = int(st[i0])
    part = os.path.join(CACHE, out_tag + ".partial.npz")
    if os.path.exists(part):
        z = np.load(part)
        th, Ls, Ss, EG, ss = list(z["theta"]), list(z["loss"]), list(z["S"]), list(z["eigs"]), list(z["steps"])
        cur = int(ss[-1]); p = unflat(th[-1], like)
        log(out_tag, "resumed at", cur)
    for s_ in st[i0:]:
        if ss and s_ <= cur:
            continue
        todo = int(s_) - cur
        while todo > 0:
            c = min(1 << (todo.bit_length() - 1), 2048)
            if c not in runs:
                runs[c] = jax.jit(lambda q, c=c: jax.lax.fori_loop(0, c, lambda j, x: jax.tree_util.tree_map(lambda a, b: a - lr * b, x, g(x)), q))
            p = runs[c](p); todo -= c
        cur = int(s_)
        fl_ = flat(p)
        if not np.all(np.isfinite(fl_)):
            log(out_tag, "diverged (non-finite parameters) before step", cur)
            break
        th.append(fl_); Ls.append(float(lossf(p))); Ss.append(float(Sf(p))); EG.append(band_eigs(p, V, variant=var)); ss.append(cur)
        if not np.isfinite(Ls[-1]):
            log(out_tag, "non-finite loss at", cur)
            break
        if len(ss) % 5 == 0:
            np.savez(part, theta=np.array(th), loss=np.array(Ls), S=np.array(Ss), eigs=np.array(EG), steps=np.array(ss))
    c2 = dict(cfg); c2["continued"] = dict(from_=tag, kind=kind, lam=lam, at=int(st[i0]))
    np.savez(fn, steps=np.array(ss), theta=np.array(th), loss=np.array(Ls), S=np.array(Ss), eigs=np.array(EG), cfg=json.dumps(c2),
             bayes=r["bayes"], secs=0.0)
    log(out_tag, "done")
    return fn


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bench":
        cmd_bench()
    elif cmd == "run":
        train(json.loads(sys.argv[3]), sys.argv[2])
    elif cmd == "gpu":  # sequential GPU runs, one flock per job (writes a shell script and execs it)
        jobs = [(t, c) for g_ in sys.argv[2].split(",") for t, c in GROUPS[g_]().items()]
        sh = os.path.join(CACHE, "gpu_jobs.sh")
        with open(sh, "w") as f:
            f.write("#!/bin/bash\n")
            if len(sys.argv) > 3:
                f.write(f"while [ $(date +%s) -lt $(date -d '{sys.argv[3]}' +%s) ]; do sleep 30; done\n")
            f.write("yield_gpu() { for i in $(seq 1 24); do pgrep -f report3/planted_multi.py >/dev/null && break; sleep 5; done; }\n")
            for t, c in jobs:
                f.write(f"[ -f {CACHE}/{t}.npz ] || yield_gpu\n")
                f.write(f"[ -f {CACHE}/{t}.npz ] || flock /tmp/r3_gpu.lock env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false "
                        f"{sys.executable} {os.path.abspath(__file__)} run {t} '{json.dumps(c)}'\n")
        os.execv("/bin/bash", ["/bin/bash", sh])
    elif cmd == "pool":
        run_pool(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    elif cmd == "measure":
        measure(sys.argv[2])
    elif cmd == "step_mech":
        o = step_mechanism(sys.argv[2])
        print(json.dumps({k: v for k, v in o.items() if k != "modes"}, indent=1, default=float))
        for x in sorted(o["modes"], key=lambda z: -z["s"]):
            print("  mode", x["k"], "lag", x["lag"], "s %.3f" % x["s"], "tc %.0f" % x["tc"], "L %.1f" % x["L"], "R2 %.3f" % x["R2"], "change %.2f" % x["change"])
    elif cmd == "frontier":
        print(json.dumps(frontier_laws(sys.argv[2]), indent=1, default=float))
    elif cmd == "continue_masked":
        continue_masked(sys.argv[2], sys.argv[3].split("+"))
    elif cmd == "analyse_all":
        analyse_all(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "step_origin":
        print(json.dumps(step_origin(sys.argv[2]), indent=1, default=float))
    elif cmd == "ladder":
        ladder_summary()
    elif cmd == "final_collect":
        save("cross_run", final_collect())
    elif cmd == "transport":
        o = transport_tests(sys.argv[2])
        import pickle
        pickle.dump(o, open(os.path.join(CACHE, sys.argv[2] + "_transport.pkl"), "wb"))
        save("test1_eqA_" + sys.argv[2], o)
        print(json.dumps(o["eqA_by_eig"], indent=1, default=str)); print(o["alin_vs_beta"])
    elif cmd == "surgery":
        transport_surgery(sys.argv[2], float(sys.argv[3]))
    elif cmd == "cont":
        continue_custom(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
    elif cmd == "frozen":
        frozen_control(sys.argv[2], int(sys.argv[3]))
    elif cmd == "analyse_run":
        print(json.dumps({k: v for k, v in analyse_run(sys.argv[2]).items() if k != "P6_modes"}, indent=1, default=float))
