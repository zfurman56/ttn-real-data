"""Zero-parameter local forecasts of the late constant-lr SGD tail of the TinyStories tied MPS LMs (2026-10-26).
Does a frozen local model at a late checkpoint theta0 (t0 = 50k, 100k) forecast the rest of the loss curve with no fitted parameters?

Objective F(theta) = the training loss (mean CE in nats over all 16 positions of every window, train.py's mpslm 'ce' loss) on a
FIXED panel of NPANEL train windows drawn the way train.py draws batches (jax.random.randint target positions in [n, len(train)),
fixed key PANEL_SEED). A second panel of val windows (same construction on the val split) checks that F tracks held-out loss.

python report3/quadfc.py curve RUN                     F (train + val panels, all positions and last position) on every checkpoint
                                                       >= 30k -> data/quadfc/curve_RUN.json
python report3/quadfc.py lanczos RUN STEP M [NP]       M-step Lanczos (full reorthogonalisation) on the exact Hessian of F at
                                                       checkpoint STEP, started from g = grad F; float64 if QF_X64=1 (else float32,
                                                       highest matmul precision); NP panel windows (default NPANEL)
                                                       -> data/quadfc/lz_RUN_sSTEP_<f64|f32>_<NP>.npz (alpha, beta, |g|, F0)
python report3/quadfc.py train RUN STEP MODE [END]     MODE 'tangent': SGD on the frozen-Jacobian model z0 + J (theta - theta0) with
                                                       exact CE; MODE 'control': the real model; both from checkpoint STEP with the
                                                       run's own data stream (train.py key chain replayed), lr / batch of the run, to
                                                       step END (default the run's last step); panel F of the true and the tangent
                                                       model at the run's checkpoint steps -> data/quadfc/tr_RUN_sSTEP_MODE.json
python report3/quadfc.py assemble                      Ritz values / weights for several m, quadratic forecasts, curves
                                                       -> data/quadfc/quadfc.json

Quadratic forecast of GD with step eta from theta0 (Ritz pairs lambda_i, weights w_i = |g|^2 (e_1 . s_i)^2):
  F(t0) - F(t0 + k) = sum_{lambda_i > 0} w_i / (2 lambda_i) [1 - (1 - eta lambda_i)^(2k)],  asymptote sum w_i / (2 lambda_i).
For k <= m the m-step Lanczos value is exact (Gauss quadrature of a degree 2k-1 polynomial); for larger k it is converged when the
m-sensitivity is small.
Every GPU job runs with XLA_PYTHON_CLIENT_PREALLOCATE=false, so several can share the A10.
"""
import json
import os
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
if hasattr(os, "sched_setaffinity"):  # host side is light; keep off the other session's cores 12-21
    os.sched_setaffinity(0, {int(os.environ.get("QF_CORE", "24"))})

import numpy as np  # noqa: E402
import jax  # noqa: E402

X64 = os.environ.get("QF_X64") == "1"
if X64:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.flatten_util import ravel_pytree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import models as M  # noqa: E402
os.environ["LADDER_GPU"] = "1"  # ladder.py: no CPU pinning / platform override on import
from ladder import KEYS, RESULTS, ckpt_steps, jdump, log, run_cfg  # noqa: E402

OUTD = os.path.join(HERE, "data", "quadfc")
os.makedirs(OUTD, exist_ok=True)
RUNS = {"chi16": "r3_TS_chi16_s0", "chi64": "r3_a2_chi64_eps0.1_lr0.02"}
T0S = (50350, 100700, 198750, 299450)
NPANEL, CHUNK, PANEL_SEED, T_MIN = 131072, 4096, 20261026, 30000
PANEL_ALT = int(os.environ.get("QF_PANEL_ALT", "0"))  # > 0: an independent train panel (panel-resampling check of the spectrum)
LN2 = np.log(2.0)
DT = jnp.float64 if X64 else jnp.float32


# ============================================================================ data, parameters, objective
def train_array(split="train"):
    import data as D
    arrs, meta = D.load_text()
    return arrs[split]


def panel(n, split="train", N=NPANEL):
    """[N, n+1] windows (context + every next byte), target positions drawn as train.py's text_task sample()."""
    alt = PANEL_ALT if split == "train" else 0
    fn = os.path.join(OUTD, f"panel_{split}_n{n}_{N}" + (f"_alt{alt}" if alt else "") + ".npy")
    if os.path.exists(fn):
        return np.load(fn)
    a = train_array(split)
    pos = np.asarray(jax.random.randint(jax.random.PRNGKey(PANEL_SEED + (split != "train") + 1000 * alt), (N,), n, a.shape[0],
                                        dtype=jnp.int32)).astype(np.int64)
    W = a[pos[:, None] + np.arange(-n, 1)].astype(np.int32)
    np.save(fn, W)
    return W


def load_p(run, step, dt=None):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    return {k: jnp.asarray(z[str(i)], dt or DT) for i, k in enumerate(KEYS)}


def ce_windows(z, W):
    """mean CE (nats) of logits z [B, n, V] against the next bytes W[:, 1:] (train.py: every position of the window)."""
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z, -1), W[:, 1:, None], -1))


def ce_last(z, W):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z[:, -1], -1), W[:, -1:], -1))


def chunk_loss(p, W):
    return ce_windows(M.mpslm_apply(p, W[:, :-1]), W)


def make_panel_ops(W, chunk=CHUNK):
    """F, grad F, Hessian-vector product on the panel (equal chunks: mean of chunk means = panel mean), flat parameter vectors."""
    nc = W.shape[0] // chunk
    Wc = jnp.asarray(W[:nc * chunk].reshape(nc, chunk, -1))

    @jax.jit
    def F(p):
        return jax.lax.map(lambda w: jnp.stack([chunk_loss(p, w), ce_last(M.mpslm_apply(p, w[:, :-1]), w)]), Wc).mean(0)

    @jax.jit
    def grad(p):
        def body(acc, w):
            l, g = jax.value_and_grad(chunk_loss)(p, w)
            return (acc[0] + l, jax.tree_util.tree_map(jnp.add, acc[1], g)), None
        z = jax.tree_util.tree_map(jnp.zeros_like, p)
        (l, g), _ = jax.lax.scan(body, (jnp.zeros((), DT), z), Wc)
        return l / nc, jax.tree_util.tree_map(lambda a: a / nc, g)

    @jax.jit
    def hvp(p, v):
        def body(acc, w):
            hv = jax.jvp(lambda q: jax.grad(chunk_loss)(q, w), (p,), (v,))[1]
            return jax.tree_util.tree_map(jnp.add, acc, hv), None
        acc, _ = jax.lax.scan(body, jax.tree_util.tree_map(jnp.zeros_like, p), Wc)
        return jax.tree_util.tree_map(lambda a: a / nc, acc)

    @jax.jit
    def F_tan(p0, d):  # frozen-Jacobian model: logits z0 + J d
        def one(w):
            z0, jd = jax.jvp(lambda q: M.mpslm_apply(q, w[:, :-1]), (p0,), (d,))
            return jnp.stack([ce_windows(z0 + jd, w), ce_last(z0 + jd, w)])
        return jax.lax.map(one, Wc).mean(0)

    return F, grad, hvp, F_tan


# ============================================================================ 1. the actual curve on the panel
def cmd_curve(run):
    cfg = run_cfg(run)
    n = int(cfg["n"])
    ops = {s: make_panel_ops(panel(n, s))[0] for s in ("train", "val")}
    steps = [s for s in ckpt_steps(run) if s >= T_MIN]
    fn = os.path.join(OUTD, f"curve_{run}.json")
    out = json.load(open(fn)) if os.path.exists(fn) else {"run": run, "rows": {}}
    for s in steps:
        if str(s) in out["rows"]:
            continue
        p = load_p(run, s)
        row = {}
        for sp, F in ops.items():
            v = np.asarray(F(p), np.float64)
            row[f"F_{sp}"], row[f"bits_last_{sp}"] = float(v[0]), float(v[1] / LN2)
        out["rows"][str(s)] = row
        log(run, s, row)
    res = json.load(open(os.path.join(RESULTS, run, "result.json")))
    out["val_curve"] = [[c["step"], c["bpb"]] for c in res["curve"] if c["step"] >= T_MIN]
    out["precision"] = "f64" if X64 else "f32-highest"
    jdump(out, fn)


# ============================================================================ 2. Lanczos on the exact Hessian
def lanczos(hvp_flat, g, m, save=None):
    """m steps of Lanczos with full (twice-applied) reorthogonalisation from g / |g|; returns alpha [m], beta [m-1].
    save(alpha, beta) is called every 50 steps (partial results of long runs)."""
    Q = jnp.zeros((m, g.shape[0]), g.dtype)
    q = g / jnp.linalg.norm(g)
    alpha, beta = [], []

    @jax.jit
    def reorth(Q, w, k):
        mask = (jnp.arange(Q.shape[0]) < k)[:, None]
        for _ in range(2):
            w = w - (Q * mask).T @ ((Q * mask) @ w)
        return w

    for k in range(m):
        Q = Q.at[k].set(q)
        w = hvp_flat(q)
        a = jnp.dot(q, w)
        w = reorth(Q, w, k + 1)
        alpha.append(float(a))
        if k == m - 1:
            break
        b = jnp.linalg.norm(w)
        beta.append(float(b))
        q = w / b
        if (k + 1) % 25 == 0:
            log(f"lanczos {k + 1}/{m} alpha {float(a):.4g} beta {float(b):.4g}")
        if save and (k + 1) % 50 == 0:
            save(np.array(alpha), np.array(beta[:-1]))
    return np.array(alpha), np.array(beta)


def cmd_lanczos(run, step, m, npan=NPANEL):
    cfg = run_cfg(run)
    n = int(cfg["n"])
    W = panel(n, "train")[:npan]
    F, grad, hvp, _ = make_panel_ops(W, chunk=min(CHUNK, npan))
    p = load_p(run, step)
    flat0, unravel = ravel_pytree(p)
    t = time.time()
    F0, gp = grad(p)
    g = ravel_pytree(gp)[0]
    jax.block_until_ready(hvp(p, gp))
    t_h = time.time()
    jax.block_until_ready(hvp(p, gp))
    log(f"{run} s{step} F0 {float(F0):.6f} |g| {float(jnp.linalg.norm(g)):.4e} P {flat0.shape[0]} hvp {time.time() - t_h:.2f}s")
    tag = "f64" if X64 else "f32"

    def save(alpha, beta):
        fn = os.path.join(OUTD, f"lz_{run}_s{step}_{tag}_{npan}" + (f"_alt{PANEL_ALT}" if PANEL_ALT else "") + ".npz")
        np.savez(fn, alpha=alpha, beta=beta, gnorm=float(jnp.linalg.norm(g)), F0=float(F0), P=flat0.shape[0], wall=time.time() - t)
    save(*lanczos(lambda v: ravel_pytree(hvp(p, unravel(v)))[0], g, m, save))
    log("done", time.time() - t)


def ritz(alpha, beta, m, gnorm):
    T = np.diag(alpha[:m]) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
    lam, S = np.linalg.eigh(T)
    return lam, gnorm ** 2 * S[0] ** 2, np.abs(beta[m - 1] * S[-1]) if m - 1 < len(beta) else None


def forecast(lam, w, eta, ks):
    pos = lam > 0
    l, ww = lam[pos], w[pos]
    r = np.clip(1 - eta * l, -1.0, 1.0)  # (lambda > 2/eta is reported separately; it would diverge)
    return np.array([np.sum(ww / (2 * l) * (1 - r ** (2 * k))) for k in ks])


def phi(lam, eta, k):
    """per-unit-weight quadratic GD gain after k steps; phi(0+) = eta k."""
    lam = np.asarray(lam, np.float64)
    r = np.clip(1 - eta * lam, -1.0, 1.0)
    return np.where(lam > 0, (1 - r ** (2 * k)) / (2 * np.maximum(lam, 1e-300)), eta * k)


def forecast_bounds(lam, w, eta, k):
    """Chebyshev-Markov-Stieltjes bounds on sum_{lambda > 0} w phi_k over ALL spectral measures with the same first 2m moments as
    the m-node Gauss rule (lam, w): with sigma the true distribution of g, sum_{i<j} w_i <= sigma(x) <= sum_{i<=j+1} w_i for
    theta_j <= x < theta_{j+1}; phi_k is decreasing on (0, 2/eta), so int phi dsigma = int (-phi') sigma((0, x]) dx + ..."""
    o = np.argsort(lam)
    lam, w = lam[o], w[o]
    c = np.concatenate([[0.0], np.cumsum(w)])
    m = len(lam)
    j_of = lambda x: np.searchsorted(lam, x, side="right") - 1
    L = lambda x: 0.0 if j_of(x) < 0 else c[j_of(x)]
    U = lambda x: c[min(j_of(x) + 2, m)]
    pts = np.concatenate([[0.0], lam[lam > 0]])
    ph = phi(np.maximum(pts, 1e-300), eta, k)
    ph[0] = eta * k
    lo = hi = 0.0
    for a, b, pa, pb in zip(pts[:-1], pts[1:], ph[:-1], ph[1:]):
        x = 0.5 * (a + b)
        lo += max(0.0, L(x) - U(0.0)) * (pa - pb)
        hi += (U(x) - L(0.0)) * (pa - pb)
    lo += max(0.0, L(lam[-1]) - U(0.0)) * ph[-1]
    hi += (c[-1] - L(0.0)) * ph[-1]
    return lo, hi


# ============================================================================ 4. tangent model and matched control
def cmd_train(run, step, mode, end=None):
    cfg = run_cfg(run)
    n, B, lr = int(cfg["n"]), int(cfg["batch"]), float(cfg["lr"])
    end = int(end or cfg["steps"])
    CH = 50
    assert step % CH == 0
    tr = jnp.asarray(train_array("train"))
    offs = jnp.arange(-n, 0)

    def sample(key, b):  # train.py text_task.sample (full train split, no fixed windows)
        pos = jax.random.randint(key, (b,), n, tr.shape[0])
        return tr[pos[:, None] + offs], tr[pos]

    p0 = load_p(run, step)
    if mode == "tangent":
        def loss(d, x, y):
            z0, jd = jax.jvp(lambda q: M.mpslm_apply(q, x), (p0,), (d,))
            return ce_windows(z0 + jd, jnp.concatenate([x, y[:, None]], 1))
    else:
        def loss(p, x, y):
            return chunk_loss(p, jnp.concatenate([x, y[:, None]], 1))

    @jax.jit
    def chunk(th, kk):
        def body(th, k):
            x, y = sample(k, B)
            l, g = jax.value_and_grad(loss)(th, x, y)
            return jax.tree_util.tree_map(lambda a, b: a - lr * b, th, g), l
        return jax.lax.scan(body, th, jax.random.split(kk, CH))

    F, _, _, F_tan = make_panel_ops(panel(n, "train"))
    marks = sorted({s for s in ckpt_steps(run) if step < s <= end} | {step + k for k in (50, 250, 1000) if step + k <= end})
    fn = os.path.join(OUTD, f"tr_{run}_s{step}_{mode}.json")
    st_fn = fn[:-5] + "_state.npz"
    key = jax.random.PRNGKey(int(cfg["seed"]))
    _, kdata = jax.random.split(key)
    for _ in range(step // CH):  # replay the data-key sequence (train.py run())
        kdata, _k = jax.random.split(kdata)
    th = jax.tree_util.tree_map(jnp.zeros_like, p0) if mode == "tangent" else p0
    s, rows = step, []
    if os.path.exists(st_fn):  # resume
        z = np.load(st_fn)
        th = {k: jnp.asarray(z[k], DT) for k in KEYS}
        kdata, s = jnp.asarray(z["kdata"]), int(z["s"])
        rows = json.load(open(fn))["rows"]
        log(f"resume at {s}")

    def evaluate(th, s, lt):
        pt = jax.tree_util.tree_map(jnp.add, p0, th) if mode == "tangent" else th
        r = {"step": s, "train_loss": lt}
        v = np.asarray(F(pt), np.float64)
        r["F_true"], r["bits_last_true"] = float(v[0]), float(v[1] / LN2)
        if mode == "tangent":
            v = np.asarray(F_tan(p0, th), np.float64)
            r["F_tan"], r["bits_last_tan"] = float(v[0]), float(v[1] / LN2)
            r["d_norm"] = float(ravel_pytree(th)[0].__abs__().max())
            r["d_l2"] = float(jnp.linalg.norm(ravel_pytree(th)[0]))
        else:
            ref = np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz")) if os.path.exists(
                os.path.join(RESULTS, run, f"ckpt_{s}.npz")) else None
            if ref is not None:
                a = ravel_pytree({k: jnp.asarray(ref[str(i)], DT) for i, k in enumerate(KEYS)})[0]
                b = ravel_pytree(th)[0]
                r["rel_dist_orig"] = float(jnp.linalg.norm(a - b) / jnp.linalg.norm(a))
        r["d_from_p0_l2"] = float(jnp.linalg.norm(ravel_pytree(jax.tree_util.tree_map(jnp.subtract, pt, p0))[0]))
        return r

    if not rows:
        rows.append(evaluate(th, s, None))
    t = time.time()
    lsum, lcnt = 0.0, 0
    for mk in marks:
        if mk <= s:
            continue
        while s < mk:
            kdata, kk = jax.random.split(kdata)
            th, ls = chunk(th, kk)
            lsum, lcnt = lsum + float(ls.mean()), lcnt + 1
            s += CH
        rows.append(evaluate(th, s, lsum / lcnt))
        lsum, lcnt = 0.0, 0
        log(f"{run} {mode} s{step} -> {s} {rows[-1]} {(s - step) / (time.time() - t + 1e-9):.0f} st/s")
        jdump({"run": run, "t0": step, "mode": mode, "lr": lr, "batch": B, "rows": rows}, fn)
        np.savez(st_fn, kdata=np.asarray(kdata), s=s, **{k: np.asarray(th[k]) for k in KEYS})
    log("done")


# ============================================================================ assemble
def cmd_assemble():
    out = {"panel": {"N": NPANEL, "seed": PANEL_SEED, "objective": "mean CE (nats) over all 16 positions"}, "runs": {}}
    for lab, run in RUNS.items():
        cfg = run_cfg(run)
        eta = float(cfg["lr"])
        R = {"run": run, "eta": eta}
        cfn = os.path.join(OUTD, f"curve_{run}.json")
        if os.path.exists(cfn):
            c = json.load(open(cfn))
            st = sorted(int(s) for s in c["rows"])
            R["curve"] = {"step": st, **{k: [c["rows"][str(s)][k] for s in st] for k in c["rows"][str(st[0])]}}
            R["val_curve_5k"] = c["val_curve"]
        R["t0"] = {}
        for t0 in T0S:
            E = {}
            lzs = sorted(f for f in os.listdir(OUTD) if f.startswith(f"lz_{run}_s{t0}_"))
            for f in lzs:
                z = np.load(os.path.join(OUTD, f))
                a, b, gn = z["alpha"], z["beta"], float(z["gnorm"])
                mmax = len(a)
                ms = sorted({m for m in (25, 50, 100, 150, 200, 250, 300, 400, 600, 800, 1000, 1500, 2000) if m <= mmax} | {mmax})
                if "curve" in R:
                    ks = [s - t0 for s in R["curve"]["step"] if s > t0]
                else:
                    ks = [2650 * i for i in range(1, 114)]
                L = {"F0": float(z["F0"]), "gnorm": gn, "P": int(z["P"]), "wall": float(z["wall"]), "k": ks, "m": {}}
                for m in ms:
                    lam, w, res = ritz(a, b, m, gn)
                    neg = lam < 0
                    pos = lam > 0
                    asym = float(np.sum(w[pos] / (2 * lam[pos])))
                    d = {"lam": lam, "w": w, "n_neg": int(neg.sum()), "w_neg": float(w[neg].sum() / gn ** 2),
                         "lam_min": float(lam.min()), "lam_max": float(lam.max()), "n_above_2_over_eta": int((lam > 2 / eta).sum()),
                         "forecast_drop": forecast(lam, w, eta, ks), "asymptote": asym,
                         "forecast_bounds": np.array([forecast_bounds(lam, w, eta, k) for k in ks])}
                    for H in (2650, 10600, 50000, 100000, 300000):  # share of the asymptote in modes too slow to finish within H
                        slow = pos & (lam < 1 / (eta * H))
                        d[f"asym_frac_lam_lt_1_over_eta_{H}"] = float(np.sum(w[slow] / (2 * lam[slow])) / asym) if asym else None
                    if res is not None:
                        d["ritz_resid"] = res
                    L["m"][str(m)] = d
                L["m_sweep"] = []  # spread of the Gauss value over m windows (step 10): the convergence diagnostic
                for lo_m, hi_m in ((200, 400), (400, 700), (700, 1000), (1000, 1500), (1500, 2000)):
                    if mmax >= hi_m or (mmax > lo_m + 100 and hi_m >= mmax):
                        mm = list(range(lo_m, min(hi_m, mmax) + 1, 10))
                        fm = np.array([forecast(*ritz(a, b, m, gn)[:2], eta, ks) for m in mm])
                        L["m_sweep"].append({"m": [mm[0], mm[-1]], "q10": np.percentile(fm, 10, 0), "median": np.median(fm, 0),
                                             "q90": np.percentile(fm, 90, 0)})
                E[f[len(f"lz_{run}_s{t0}_"):-4]] = L
            for mode in ("tangent", "control"):
                tf = os.path.join(OUTD, f"tr_{run}_s{t0}_{mode}.json")
                if os.path.exists(tf):
                    E[mode] = json.load(open(tf))["rows"]
            R["t0"][str(t0)] = E
        out["runs"][lab] = R
    jdump(out, os.path.join(OUTD, "quadfc.json"))
    jdump(plot_curves(out), os.path.join(OUTD, "quadfc_curves.json"))
    log("wrote", os.path.join(OUTD, "quadfc.json"), "and quadfc_curves.json")
    summary(out)


def plot_curves(out):
    """Lean plotting file: per run and t0, horizons k, actual drop F(t0) - F(t0 + k), the quadratic forecast (main panel, largest
    m: Gauss value, CMS bounds, last m-sweep window), and the tangent / control panel drops."""
    P = {}
    for lab, R in out["runs"].items():
        st, F = np.array(R["curve"]["step"]), np.array(R["curve"]["F_train"])
        P[lab] = {"step": st, "F_train": F, "F_val": R["curve"]["F_val"], "bits_last_val_panel": R["curve"]["bits_last_val"],
                  "val_bpb_5k": R["val_curve_5k"], "t0": {}}
        for t0, E in R["t0"].items():
            main = [t for t in E if t.endswith(f"_{NPANEL}")]
            d = {"k": (st[st > int(t0)] - int(t0)), "actual_drop": F[st == int(t0)][0] - F[st > int(t0)]}
            if main:
                L = E[main[0]]
                mx = max(L["m"], key=int)
                d.update(forecast_tag=main[0], m=int(mx), forecast_gauss=L["m"][mx]["forecast_drop"],
                         forecast_cms_lo=L["m"][mx]["forecast_bounds"][:, 0], forecast_cms_hi=L["m"][mx]["forecast_bounds"][:, 1])
                if L["m_sweep"]:
                    q = L["m_sweep"][-1]
                    d.update(m_sweep_window=q["m"], forecast_sweep_median=q["median"], forecast_sweep_q10=q["q10"],
                             forecast_sweep_q90=q["q90"])
            for mode in ("tangent", "control"):
                if mode in E:
                    rows = E[mode]
                    d[mode] = {"k": [r["step"] - int(t0) for r in rows],
                               "drop_true": [rows[0]["F_true"] - r["F_true"] for r in rows]}
                    if mode == "tangent":
                        d[mode]["drop_tan"] = [rows[0]["F_true"] - r["F_tan"] for r in rows]
            P[lab]["t0"][t0] = d
    return {"note": "drops in nats of the panel objective (mean CE over all 16 positions, 131072 train windows)", "runs": P}


def summary(out, H=(2650, 10600, 47700, 98050, 148400, 299300, 349650)):
    """Actual vs forecast drops (nats of the panel objective) at horizons k = t - t0; actual also smoothed over +-3 checkpoints."""
    for lab, R in out["runs"].items():
        st, F = np.array(R["curve"]["step"]), np.array(R["curve"]["F_train"])
        Fs = np.array([F[max(0, i - 3):i + 4].mean() for i in range(len(F))])
        for t0, E in R["t0"].items():
            t0 = int(t0)
            i0 = int(np.where(st == t0)[0][0])
            hs = [h for h in H if t0 + h <= st[-1] and (st == t0 + h).any()]
            act = {h: F[i0] - F[st == t0 + h][0] for h in hs}
            print(f"\n== {lab} t0={t0}  actual drop " + " ".join(f"{h}:{act[h]:.4f}" for h in hs)
                  + "   smoothed " + " ".join(f"{h}:{Fs[i0] - Fs[st == t0 + h][0]:.4f}" for h in hs))
            for tag, L in E.items():
                if tag in ("tangent", "control"):
                    rows = {r["step"]: r for r in L}
                    key = "F_tan" if tag == "tangent" else "F_true"
                    line = " ".join(f"{h}:{rows[t0]['F_true'] - rows[t0 + h][key]:.4f}" for h in hs if t0 + h in rows)
                    extra = (" true-at-tangent-params " + " ".join(f"{h}:{rows[t0]['F_true'] - rows[t0 + h]['F_true']:.4f}"
                                                                    for h in hs if t0 + h in rows)) if tag == "tangent" else ""
                    print(f"  {tag:8s} drop {line}{extra}")
                    continue
                for m, d in L["m"].items():
                    k = np.array(L["k"])
                    fc = {h: d["forecast_drop"][int(np.where(k == h)[0][0])] for h in hs}
                    b = {h: d["forecast_bounds"][int(np.where(k == h)[0][0])] for h in hs}
                    print(f"  {tag} m={m:>4s} neg {d['n_neg']:2d} (w {d['w_neg']:.1e}, min {d['lam_min']:.3f}) max {d['lam_max']:.1f} "
                          f"asym {d['asymptote']:.4f} [frac lam<1/(eta 2650) {d['asym_frac_lam_lt_1_over_eta_2650']:.2f}] fc "
                          + " ".join(f"{h}:{fc[h]:.4f}[{b[h][0]:.4f},{b[h][1]:.4f}]" for h in hs))
                k = np.array(L["k"])
                ix = {h: int(np.where(k == h)[0][0]) for h in hs}
                for q in L["m_sweep"]:
                    print(f"  {tag} m-sweep {q['m'][0]}..{q['m'][1]} median [q10,q90] "
                          + " ".join(f"{h}:{q['median'][ix[h]]:.4f}[{q['q10'][ix[h]]:.4f},{q['q90'][ix[h]]:.4f}]" for h in hs))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "curve":
        cmd_curve(sys.argv[2])
    elif c == "lanczos":
        cmd_lanczos(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), *(int(x) for x in sys.argv[5:6]))
    elif c == "train":
        cmd_train(sys.argv[2], int(sys.argv[3]), sys.argv[4], *sys.argv[5:6])
    elif c == "assemble":
        cmd_assemble()
    else:
        raise SystemExit(__doc__)
