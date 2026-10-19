"""Exactly solvable MPS-LM toy (report 3, T-toy / Fable E1 / Astra 1 and 6).

A tiny tied (and untied) MPS byte LM, identical in form to models.mpslm_apply (h_t = A(h_{t-1}, [1, e(x_t)]) with the
log-norm carried, logits B h_t e^{logn}, mean CE over every position), trained on planted stationary processes whose window
distribution is enumerated exactly (V^(n+1) <= 65k windows), so the population loss, its gradient and Hessian are exact.

python report3/toy.py verify                     model == models.mpslm_apply / mpslm_untied_apply (f64, 1e-10)
python report3/toy.py <experiment> [...]          see the EXPERIMENTS dict at the bottom
Results: report3/data/toy.json (merged per experiment key, with a `_notes` list of plain-language findings).

Conventions.
* Parameters p = {A [chi, d, chi], B [chi, V], emb [V, d-1], h0 [chi]}; row-vector state v_t = v_{t-1} M_{x_t},
  M_x = sum_j l_j(x) A[:, j, :], l = [1, e(x)]; logits f_t = v_t B (v_t UNnormalised: the normalisation + log-norm of
  models.mpslm_apply computes exactly this multilinear function, so every gradient here includes the log-norm scale paths).
* n = number of input positions; a window has n+1 tokens; f_t (t = 1..n) predicts x_{t+1}; loss = mean over t of CE.
* Time is reported as tau = lr * steps (gradient-flow time).
"""
import json
import os
import sys
import time

for k, v in dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
    os.environ[k] = v

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import models as M  # noqa: E402
import gauge as GA  # noqa: E402

OUT_JSON = os.path.join(HERE, "data", "toy.json")
CACHE = os.path.join(HERE, "data", "_toy")
os.makedirs(CACHE, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ processes
def walsh(S, V):
    """+-1 Walsh pattern (-1)^popcount(x & S) for an int S; an explicit zero-mean pattern for a list/tuple."""
    if isinstance(S, (list, tuple, np.ndarray)):
        return np.asarray(S, np.float64)
    x = np.arange(V)
    return np.array([(-1.0) ** bin(int(v) & S).count("1") for v in x])


def kernel(V, modes):
    """Order-2 Markov kernel K[a, b, c] = P(x_{t+1} = c | x_{t-1} = a, x_t = b) =
    (1/V) (1 + sum_k s_k phi_k(x_{t+1-lag_k}) psi_k(x_{t+1})), modes = [(lag in {1,2}, s, phiS, psiS)].
    Balanced +-1 Walsh patterns => uniform stationary marginal; sum |s_k| < 1 => positive kernel."""
    K = np.ones((V, V, V))
    for lag, s, pS, qS in modes:
        phi, psi = walsh(pS, V), walsh(qS, V)
        if lag == 1:
            K = K + s * phi[None, :, None] * psi[None, None, :]
        elif lag == 2:
            K = K + s * phi[:, None, None] * psi[None, None, :]
        else:
            raise ValueError(lag)
    K = K / V
    assert K.min() > 0 and np.allclose(K.sum(-1), 1)
    return K


def stationary_pairs(K):
    V = K.shape[0]
    pi = np.full((V, V), 1.0 / V ** 2)
    for _ in range(100000):
        new = np.einsum("ab,abc->bc", pi, K)
        if np.abs(new - pi).max() < 1e-16:
            break
        pi = new
    return new


def window_probs(K, ntok):
    """Exact stationary distribution of windows of ntok tokens, flat array in lexicographic order (first token most significant)."""
    P = stationary_pairs(K)
    for _ in range(ntok - 2):
        P = np.einsum("...ab,abc->...abc", P, K)
    return P.reshape(-1)


def process_probs(proc, n):
    """proc = {"V": V, "modes": [...]} or {"V": V, "mix": [(weight, modes), ...]} (a window-level mixture of populations).
    Returns the flat window distribution over V^(n+1)."""
    V = proc["V"]
    if "mix" in proc:
        return sum(w * window_probs(kernel(V, m), n + 1) for w, m in proc["mix"])
    return window_probs(kernel(V, proc["modes"]), n + 1)


def prefix_marginals(Pw, V, n):
    """Pm[t] (t = 1..n) = joint probability of (x_1..x_t, x_{t+1}) as [V^t, V]."""
    out = {}
    for t in range(1, n + 1):
        out[t] = Pw.reshape(V ** (t + 1), -1).sum(1).reshape(V ** t, V)
    return out


def all_windows(V, ntok):
    return np.array(np.unravel_index(np.arange(V ** ntok), (V,) * ntok)).T  # [V^ntok, ntok]


# ============================================================================ model
def leafmat(p):
    return jnp.concatenate([jnp.ones((p["emb"].shape[-2], 1)), p["emb"]], -1)


def init_params(key, V, chi, d, eps, recipe="real"):
    """recipe 'real' = exactly the report-3 init: models.init_mpslm(copy=False, init_scale=eps, out_scale 0.1), B row-centred
    (log-loss), then the affine min-norm (small_balanced) gauge point.  recipe 'uniform': same but B, emb, h0 also scaled by eps
    before balancing (every factor O(eps))."""
    p = M.init_mpslm(key, V, chi, d, init_scale=eps, copy=False)
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)
    if recipe == "uniform":
        p = {**p, "emb": p["emb"] * eps, "h0": p["h0"] * eps, "B": p["B"] * eps / 0.1}
    p = {**p, "B": p["B"] - jnp.mean(p["B"], 1, keepdims=True)}
    p, info = GA.min_norm_chain(p, iters=3000, tol=1e-14, affine=True)
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)


def untie(p, n):
    return M.untie_mpslm(p, n)


def logits_windows(p, X, untied=False):
    """X [N, n] tokens -> logits [N, n, V], plain multilinear contraction (no normalisation)."""
    N, n = X.shape
    v = jnp.broadcast_to(p["h0"], (N, p["h0"].shape[0]))
    outs = []
    for t in range(n):
        A = p["A"][t] if untied else p["A"]
        Bm = p["B"][t] if untied else p["B"]
        E = p["emb"][t] if untied else p["emb"]
        l = jnp.concatenate([jnp.ones((N, 1)), E[X[:, t]]], -1)
        v = jnp.einsum("bi,bj,ijk->bk", v, l, A)
        outs.append(v @ Bm)
    return jnp.stack(outs, 1)


def prefix_logits(p, n, untied=False):
    """Logits for every prefix: list over t = 1..n of [V^t, V] (prefix order lexicographic, first token most significant)."""
    V = p["B"].shape[-1]
    v = p["h0"][None]
    out = []
    for t in range(n):
        A = p["A"][t] if untied else p["A"]
        Bm = p["B"][t] if untied else p["B"]
        E = p["emb"][t] if untied else p["emb"]
        l = jnp.concatenate([jnp.ones((V, 1)), E], -1)
        v = jnp.einsum("pi,xj,ijk->pxk", v, l, A).reshape(-1, v.shape[-1])
        out.append(v @ Bm)
    return out


def pop_loss(p, Pm, n, untied=False, per_pos=False):
    """Exact population loss: mean over positions t of E[-log softmax(f_t)_{x_{t+1}}]."""
    fs = prefix_logits(p, n, untied)
    Ls = jnp.stack([-jnp.sum(Pm[t + 1] * jax.nn.log_softmax(fs[t], -1)) for t in range(n)])
    return Ls if per_pos else jnp.mean(Ls)


def batch_loss(p, X, untied=False):
    """Empirical loss on full windows X [N, n+1]."""
    f = logits_windows(p, X[:, :-1], untied)
    lsm = jax.nn.log_softmax(f, -1)
    return -jnp.mean(jnp.take_along_axis(lsm, X[:, 1:, None], -1))


def bayes_loss(Pm, n):
    Ls = []
    for t in range(1, n + 1):
        J = Pm[t]
        c = J / J.sum(1, keepdims=True)
        Ls.append(-np.sum(J * np.log(c)))
    return np.array(Ls)


# ============================================================================ function-space observables
def _proj_vectors(n, V, modes):
    """For each mode (lag, phiS, psiS) and position t >= lag: the vector phi(x_{t+1-lag}) over all V^t prefixes."""
    out = []
    for lag, pS, qS in modes:
        phi = walsh(pS, V)
        out.append([phi[np.unravel_index(np.arange(V ** t), (V,) * t)[t - lag]] for t in range(lag, n + 1)])
    return out


def mode_amplitudes(p, Pm, n, V, modes, untied=False, per_pos=False, measure="uniform"):
    """Projected amplitude of each planted mode (lag, phiS, psiS) on the logits: m = <(psi . f_t / V) phi(x_{t+1-lag})>
    averaged over the positions t >= lag. measure='uniform': average over all prefixes with equal weight (the
    Walsh-Fourier coefficient of the logit function: unique, orthogonal across lags, no leakage from correlated tokens);
    measure='stationary': expectation under the process (the joint covariance; leaks between correlated lags).
    The Bayes value of the uniform projection of log P(y|ctx) is the target."""
    fs = prefix_logits(p, n, untied)
    pv = _proj_vectors(n, V, modes)
    res = []
    for k, (lag, pS, qS) in enumerate(modes):
        psi = jnp.asarray(walsh(qS, V))
        vals = []
        for i, t in enumerate(range(lag, n + 1)):
            w = Pm[t].sum(1) if measure == "stationary" else jnp.full(V ** t, 1.0 / V ** t)
            c = fs[t - 1] @ psi / jnp.sum(psi ** 2)
            vals.append(jnp.sum(w * c * jnp.asarray(pv[k][i])) / (jnp.sum(w * jnp.asarray(pv[k][i]) ** 2)))
        vals = jnp.stack(vals)
        res.append(vals if per_pos else jnp.mean(vals))
    return res


def bayes_mode_amplitudes(Pm, n, V, modes, measure="uniform"):
    """The same projection applied to the Bayes log-conditional log P(x_{t+1} | x_1..x_t)."""
    fl = [jnp.asarray(np.log(Pm[t] / Pm[t].sum(1, keepdims=True))) for t in range(1, n + 1)]
    fake = {"fs": fl}
    pv = _proj_vectors(n, V, modes)
    res = []
    for k, (lag, pS, qS) in enumerate(modes):
        psi = walsh(qS, V)
        vals = []
        for i, t in enumerate(range(lag, n + 1)):
            w = Pm[t].sum(1) if measure == "stationary" else np.full(V ** t, 1.0 / V ** t)
            c = np.asarray(fake["fs"][t - 1]) @ psi / np.sum(psi ** 2)
            vals.append(float(np.sum(w * c * pv[k][i]) / np.sum(w * pv[k][i] ** 2)))
        res.append(float(np.mean(vals)))
    return res


# ============================================================================ verification
def cmd_verify():
    rng = jax.random.PRNGKey(0)
    out = {}
    for V, chi, n in ((2, 2, 7), (3, 3, 6), (4, 4, 7)):
        d = V
        k1, k2, rng = jax.random.split(rng, 3)
        p = M.init_mpslm(k1, V, chi, d, init_scale=1.0, copy=False)
        p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)
        p = {**p, "h0": jax.random.normal(k2, (chi,)), "B": p["B"] * 3}
        X = all_windows(V, n)[:: max(1, V ** n // 4096)]
        ref = M.mpslm_apply(p, jnp.asarray(X))
        mine = logits_windows(p, jnp.asarray(X))
        e_t = float(jnp.max(jnp.abs(ref - mine)) / jnp.max(jnp.abs(ref)))
        pu = untie(p, n)
        ku = jax.random.split(k2, 3)
        pu = {**pu, "A": pu["A"] + 0.3 * jax.random.normal(ku[0], pu["A"].shape),
              "B": pu["B"] + 0.3 * jax.random.normal(ku[1], pu["B"].shape),
              "emb": pu["emb"] + 0.3 * jax.random.normal(ku[2], pu["emb"].shape)}
        refu = M.mpslm_untied_apply(pu, jnp.asarray(X))
        mineu = logits_windows(pu, jnp.asarray(X), untied=True)
        e_u = float(jnp.max(jnp.abs(refu - mineu)) / jnp.max(jnp.abs(refu)))
        # prefix enumeration == window evaluation
        fs = prefix_logits(p, n)
        Xall = all_windows(V, n)
        lw = logits_windows(p, jnp.asarray(Xall))
        e_p = max(float(jnp.max(jnp.abs(fs[t] - lw[:: V ** (n - t - 1), t]))) for t in range(n))
        # exact loss == window-average loss under the window distribution
        pat = [1.0, -1.0, 0.0] if V == 3 else 1
        proc = {"V": V, "modes": [(1, 0.3, pat, pat)] + ([(2, 0.2, pat, pat)] if V > 2 else [])}
        Pw = process_probs(proc, n)
        Pm = prefix_marginals(Pw, V, n)
        Xw = all_windows(V, n + 1)
        f = logits_windows(p, jnp.asarray(Xw[:, :-1]))
        ce = -jnp.take_along_axis(jax.nn.log_softmax(f, -1), jnp.asarray(Xw[:, 1:, None]), -1)[..., 0].mean(1)
        e_l = abs(float(jnp.sum(jnp.asarray(Pw) * ce) - pop_loss(p, Pm, n)))
        out[f"V{V}_chi{chi}_n{n}"] = dict(tied_rel_err=e_t, untied_rel_err=e_u, prefix_vs_window=e_p, loss_err=e_l,
                                          max_abs_logit=float(jnp.max(jnp.abs(ref))))
        log(V, chi, n, out[f"V{V}_chi{chi}_n{n}"])
    save("verify", out)


# ============================================================================ results file
def save(key, val, notes=None):
    d = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"_notes": []}
    d[key] = val
    if notes:
        d["_notes"] = [x for x in d.get("_notes", []) if not x.startswith(f"[{key}]")] + [f"[{key}] {x}" for x in notes]
    tmp = OUT_JSON + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, OUT_JSON)




# ============================================================================ training
def make_gd(Pm, n, lr, untied=False, chunk=100):
    """Full-batch GD on the exact population loss; returns a jitted function running `chunk` steps."""
    g = jax.grad(lambda p: pop_loss(p, Pm, n, untied))

    @jax.jit
    def run(p):
        return jax.lax.fori_loop(0, chunk, lambda i, q: jax.tree_util.tree_map(lambda a, b: a - lr * b, q, g(q)), p)
    return run


def make_sgd(Pw, n, V, lr, batch=512, untied=False, chunk=100):
    """SGD on windows sampled iid from the exact stationary window distribution."""
    Xall = jnp.asarray(all_windows(V, n + 1))
    logits = jnp.log(jnp.asarray(Pw) + 1e-300)
    g = jax.grad(lambda p, X: batch_loss(p, X, untied))

    @jax.jit
    def run(p, key):
        def body(i, c):
            q, k = c
            k, k1 = jax.random.split(k)
            X = Xall[jax.random.categorical(k1, logits, shape=(batch,))]
            return jax.tree_util.tree_map(lambda a, b: a - lr * b, q, g(q, X)), k
        return jax.lax.fori_loop(0, chunk, body, (p, key))
    return run


def flat(p):
    return np.concatenate([np.asarray(p[k]).ravel() for k in ("A", "B", "emb", "h0")])


def unflat(v, like):
    out, i = {}, 0
    for k in ("A", "B", "emb", "h0"):
        sz = int(np.prod(like[k].shape))
        out[k] = jnp.asarray(v[i:i + sz].reshape(like[k].shape))
        i += sz
    return out


def trajectory(p0, Pm, n, V, modes, lr, steps, nrec=2000, untied=False, sgd=None, key=0, stop_tol=None):
    """Run GD (or SGD with sgd = Pw) for `steps` steps, recording every steps/nrec steps: tau, loss, mode amplitudes, params.
    stop_tol: stop early once the loss has changed by < stop_tol over the last 10% of the records (converged)."""
    K = max(1, steps // nrec)
    run = make_gd(Pm, n, lr, untied, chunk=K) if sgd is None else make_sgd(sgd, n, V, lr, untied=untied, chunk=K)
    obs = jax.jit(lambda p: (pop_loss(p, Pm, n, untied), jnp.stack(mode_amplitudes(p, Pm, n, V, modes, untied))
                             if modes else jnp.zeros(0)))
    p, k = p0, jax.random.PRNGKey(key)
    rec = dict(tau=[], loss=[], m=[], theta=[])
    for i in range(nrec + 1):
        L, m = obs(p)
        rec["tau"].append(i * K * lr)
        rec["loss"].append(float(L))
        rec["m"].append(np.asarray(m))
        rec["theta"].append(flat(p))
        if (stop_tol and i > 50 and i % 10 == 0 and abs(rec["loss"][-1] - rec["loss"][int(0.9 * i)]) < stop_tol
                and rec["loss"][-1] < rec["loss"][0] - 1e-3):
            break
        if sgd is None:
            p = run(p)
        else:
            p, k = run(p, k)
    return {k2: np.array(v) for k2, v in rec.items()}


def trajectory_adaptive(p0, Pm, n, V, modes, lr, tau_max, untied=False, sgd=None, key=0, dm=0.002, dL=2e-4,
                        stop_tol=1e-9, min_tau=0.0, grad_mask=None, keep_theta=True):
    """Like trajectory() but with adaptive recording: chunk sizes in {1, 4, 16, ..., 4^9} steps, refined whenever a mode
    amplitude moves by more than dm (or the loss by more than dL) within one record, coarsened when it moves < 1/8 of that.
    Stops at tau_max, or once converged (loss change < stop_tol per record at the largest chunk, after min_tau).
    grad_mask: optional pytree of 0/1 multipliers on the gradient (frozen components)."""
    chunks = [4 ** k for k in range(10)]
    runs = {}

    def get(c):
        if c not in runs:
            if sgd is None:
                g = jax.grad(lambda p: pop_loss(p, Pm, n, untied))
                gm = (lambda q: jax.tree_util.tree_map(lambda a, m: a * m, g(q), grad_mask)) if grad_mask is not None else g
                runs[c] = jax.jit(lambda p: jax.lax.fori_loop(
                    0, c, lambda i, q: jax.tree_util.tree_map(lambda a, b: a - lr * b, q, gm(q)), p))
            else:
                runs[c] = make_sgd(sgd, n, V, lr, untied=untied, chunk=c)
        return runs[c]
    obs = jax.jit(lambda p: (pop_loss(p, Pm, n, untied), jnp.stack(mode_amplitudes(p, Pm, n, V, modes, untied))
                             if modes else jnp.zeros(0)))
    p, k = p0, jax.random.PRNGKey(key)
    L, m = obs(p)
    rec = dict(tau=[0.0], loss=[float(L)], m=[np.asarray(m)], theta=[flat(p)] if keep_theta else [])
    step, ci = 0, 2
    while step * lr < tau_max:
        c = chunks[ci]
        if sgd is None:
            q = get(c)(p)
        else:
            q, k2 = get(c)(p, k)
        L2, m2 = obs(q)
        dmx = float(np.max(np.abs(np.asarray(m2) - rec["m"][-1]))) if len(m2) else 0.0
        dLx = abs(float(L2) - rec["loss"][-1])
        if (dmx > dm or dLx > dL) and ci > 0 and sgd is None:
            ci -= 1
            continue
        p = q
        if sgd is not None:
            k = k2
        step += c
        rec["tau"].append(step * lr)
        rec["loss"].append(float(L2))
        rec["m"].append(np.asarray(m2))
        if keep_theta:
            rec["theta"].append(flat(p))
        if dmx < dm / 8 and dLx < dL / 8 and ci < len(chunks) - 1 and sgd is None:  # SGD: fixed 16-step records
            ci += 1
        if (ci >= len(chunks) - 2 and dLx < stop_tol and dmx < 1e-6 and step * lr > min_tau
                and rec["loss"][-1] < rec["loss"][0] - 1e-3):
            break
    out = {k2: np.array(v) for k2, v in rec.items()}
    out["final"] = p
    return out


def crossing(tau, y, level):
    """First time y crosses `level` (linear interpolation); nan if never."""
    y = np.asarray(y)
    idx = np.where(y >= level)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return tau[0]
    return tau[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (tau[i] - tau[i - 1])


# ============================================================================ local analysis at a state (Hessian, gauge, slices)
KEYS = ("A", "B", "emb", "h0")


def block_slices(like):
    out, i = {}, 0
    for k in KEYS:
        sz = int(np.prod(like[k].shape))
        out[k] = slice(i, i + sz)
        i += sz
    return out


def flat_loss(like, Pm, n, untied=False):
    return lambda v: pop_loss(unflat_j(v, like), Pm, n, untied)


def unflat_j(v, like):
    out, i = {}, 0
    for k in KEYS:
        sz = int(np.prod(like[k].shape))
        out[k] = v[i:i + sz].reshape(like[k].shape)
        i += sz
    return out


def gauge_tangents(p):
    """Tangent vectors (flat) of the tied chain's gauge orbit at p: state-bond GL(chi) (A_j -> S^-1 A_j S, h0 -> h0 S,
    B -> S^-1 B), input-leg affine gauge (emb -> emb T + c, A_{1:} -> T^-1 A_{1:}, A_0 -> A_0 - c T^-1 A_{1:}), and the
    softmax-invisible logit shifts (B[k, :] += alpha_k 1)."""
    chi, d = p["A"].shape[0], p["A"].shape[1]
    V = p["B"].shape[1]
    vs = []
    for i in range(chi):
        for j in range(chi):
            X = np.zeros((chi, chi)); X[i, j] = 1.0
            dA = -np.einsum("ai,ijk->ajk", X, p["A"]) + np.einsum("ijk,kb->ijb", p["A"], X)
            vs.append(dict(A=dA, B=-X @ np.asarray(p["B"]), emb=np.zeros_like(p["emb"]), h0=np.asarray(p["h0"]) @ X))
    for i in range(d - 1):
        for j in range(d - 1):
            Y = np.zeros((d - 1, d - 1)); Y[i, j] = 1.0
            dA = np.zeros_like(np.asarray(p["A"]))
            dA[:, 1:] = -np.einsum("jl,ilk->ijk", Y, np.asarray(p["A"])[:, 1:])
            vs.append(dict(A=dA, B=np.zeros_like(p["B"]), emb=np.asarray(p["emb"]) @ Y, h0=np.zeros_like(p["h0"])))
        cvec = np.zeros(d - 1); cvec[i] = 1.0
        dA = np.zeros_like(np.asarray(p["A"]))
        dA[:, 0] = -np.einsum("l,ilk->ik", cvec, np.asarray(p["A"])[:, 1:])
        vs.append(dict(A=dA, B=np.zeros_like(p["B"]), emb=np.tile(cvec, (V, 1)), h0=np.zeros_like(p["h0"])))
    for k in range(chi):
        dB = np.zeros((chi, V)); dB[k] = 1.0
        vs.append(dict(A=np.zeros_like(p["A"]), B=dB, emb=np.zeros_like(p["emb"]), h0=np.zeros_like(p["h0"])))
    G = np.stack([flat(v) for v in vs], 1)
    return G


def gauge_projector(p):
    G = gauge_tangents(p)
    U, S, _ = np.linalg.svd(G, full_matrices=False)
    U = U[:, S > 1e-10 * S.max()]
    return np.eye(G.shape[0]) - U @ U.T, U.shape[1]


def local_hessian(p, Pm, n):
    v = jnp.asarray(flat(p))
    f = flat_loss(p, Pm, n)
    g = np.asarray(jax.grad(f)(v))
    H = np.asarray(jax.hessian(f)(v))
    return g, 0.5 * (H + H.T)


def softest_modes(p, Pm, n, k=4):
    """Eigen-decomposition of the gauge-projected exact Hessian at p: the k most negative (softest) eigenpairs and the share
    of each eigenvector in each parameter block."""
    g, H = local_hessian(p, Pm, n)
    P, ng = gauge_projector(p)
    Hp = P @ H @ P
    w, U = np.linalg.eigh(Hp)
    sl = block_slices(p)
    # drop the gauge null space (eigenvectors inside the gauge subspace)
    keep = [i for i in range(len(w)) if np.linalg.norm(P @ U[:, i]) > 0.99]
    out = []
    for i in keep[:k]:
        u = U[:, i]
        out.append(dict(eig=float(w[i]), share={b: float(np.sum(u[sl[b]] ** 2)) for b in KEYS}, vec=u))
    return out, g, H, P


# ============================================================================ cached runs
def run_cached(tag, proc, chi, n, eps, recipe="real", seed=0, lr=0.1, tau_max=1e5, untied=False, sgd=False, modes=None,
               p0=None, dm=0.002, force=False, **kw):
    """Run (or load) one trajectory; cached in report3/data/_toy/<tag>.npz. modes = observables (lag, phiS, psiS); default =
    the planted modes of proc."""
    fn = os.path.join(CACHE, tag + ".npz")
    if os.path.exists(fn) and not force:
        z = np.load(fn, allow_pickle=True)
        return {k: z[k] for k in z.files}
    V = proc["V"]
    if modes is None:
        ms = proc["modes"] if "modes" in proc else proc["mix"][0][1]
        modes = [(m[0], m[2], m[3]) for m in ms]
    Pw = process_probs(proc, n)
    Pm = prefix_marginals(Pw, V, n)
    if p0 is None:
        p0 = init_params(jax.random.PRNGKey(seed), V, chi, V, eps, recipe)
        if untied:
            p0 = untie(p0, n)
    t0 = time.time()
    r = trajectory_adaptive(p0, Pm, n, V, modes, lr, tau_max, untied=untied, sgd=Pw if sgd else None, key=seed, dm=dm, **kw)
    r.pop("final")
    r["bayes_m"] = np.array(bayes_mode_amplitudes(Pm, n, V, modes))
    r["bayes_L"] = bayes_loss(Pm, n).mean()
    r["modes"] = np.array(modes, dtype=object)
    r["meta"] = np.array(json.dumps(dict(proc=proc, chi=chi, n=n, eps=eps, recipe=recipe, seed=seed, lr=lr, untied=untied,
                                         sgd=sgd, secs=time.time() - t0), default=str))
    np.savez(fn, **r)
    log(tag, "done", f"{time.time() - t0:.0f}s", "tau_end", r["tau"][-1], "L", r["loss"][-1], "bayesL", r["bayes_L"])
    return r


def t_half(r, k, frac=0.5, ref="final"):
    """Time at which mode k first reaches frac of its final (or Bayes) amplitude."""
    target = r["m"][-1, k] if ref == "final" else r["bayes_m"][k]
    return crossing(r["tau"], r["m"][:, k] / target, frac)


def taylor2(fun, order=4):
    """Taylor coefficients c[i, j] of fun(a, b) at (0, 0) for i + j <= order (c[i, j] multiplies a^i b^j)."""
    from math import factorial
    c = np.zeros((order + 1, order + 1))
    # derivatives via nested jacfwd on a 2-vector
    f = lambda x: fun(x[0], x[1])
    ders = [f]
    for k in range(order):
        ders.append(jax.jacfwd(ders[-1]))
    x0 = jnp.zeros(2)
    for k in range(order + 1):
        D = np.asarray(ders[k](x0)) if k > 0 else np.asarray(f(x0))
        for i in range(k + 1):
            j = k - i
            if k == 0:
                c[0, 0] = float(D)
                continue
            idx = (0,) * i + (1,) * j
            c[i, j] = float(D[idx]) / (factorial(i) * factorial(j))
    return c


def slice_functions(p, Pm, n, V, dirs, modes, untied=False):
    """Loss and mode amplitudes on the affine slice p + sum_i a_i dirs[i] (dirs = flat unit vectors)."""
    v0 = jnp.asarray(flat(p))
    D = jnp.asarray(np.stack(dirs, 0))
    point = lambda a: unflat_j(v0 + a @ D, p)
    Lf = lambda a: pop_loss(point(a), Pm, n, untied)
    mf = lambda a: jnp.stack(mode_amplitudes(point(a), Pm, n, V, modes, untied))
    return Lf, mf


def integrate_slice(Lf, a0, lr, tau_max, n_out=400, mobility=None):
    """Exact GD restricted to the slice: a <- a - lr * mobility * grad L(a); returns tau grid and a(tau)."""
    g = jax.jit(jax.grad(Lf))
    mob = jnp.ones_like(a0) if mobility is None else jnp.asarray(mobility)
    steps = int(round(tau_max / lr))
    K = max(1, steps // n_out)
    run = jax.jit(lambda a: jax.lax.fori_loop(0, K, lambda i, x: x - lr * mob * g(x), a))
    a = jnp.asarray(a0)
    taus, As = [0.0], [np.asarray(a)]
    for i in range(n_out):
        a = run(a)
        taus.append((i + 1) * K * lr)
        As.append(np.asarray(a))
    return np.array(taus), np.array(As)


# ============================================================================ job pool
def _job(args):
    tag, kw = args
    try:
        r = run_cached(tag, **kw)
        return tag, True
    except Exception as e:  # noqa: BLE001
        log("FAILED", tag, repr(e))
        return tag, False


def run_pool(jobs, workers=5):
    """jobs = [(tag, kwargs for run_cached)]; runs the missing ones in `workers` single-threaded spawn processes."""
    import multiprocessing as mp
    todo = [j for j in jobs if not os.path.exists(os.path.join(CACHE, j[0] + ".npz"))]
    log(f"{len(todo)} / {len(jobs)} jobs to run")
    if not todo:
        return
    with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
        for tag, ok in pool.imap_unordered(_job, todo):
            pass


# ============================================================================ experiment definitions
EPS = (0.5, 0.3, 0.2, 0.1, 0.05)
PROCS = {
    # V = 2 (single +-1 pattern; lag-2 needs chi >= 3 to be representable)
    "v2_lag1": ({"V": 2, "modes": [(1, 0.5, 1, 1)]}, 2, 7),
    "v2_lag2": ({"V": 2, "modes": [(2, 0.5, 1, 1)]}, 3, 7),
    "v2_lag12": ({"V": 2, "modes": [(1, 0.5, 1, 1), (2, 0.1, 1, 1)]}, 3, 7),
    # V = 4: lag 1 (S1 -> S1) and a lag-2 mode that re-uses lag 1's write but needs its own carrier + read (S1 -> S2)
    "v4_lag1": ({"V": 4, "modes": [(1, 0.5, 1, 1)]}, 3, 5),
    "v4_lag2": ({"V": 4, "modes": [(2, 0.1, 1, 2)]}, 3, 5),
    "v4_lag12": ({"V": 4, "modes": [(1, 0.5, 1, 1), (2, 0.1, 1, 2)]}, 3, 5),
}


def escape_jobs(recipes=("uniform", "real"), untied=(False, True), eps=EPS):
    jobs = []
    for name, (proc, chi, n) in PROCS.items():
        for rec in recipes:
            for ut in untied:
                for e in eps:
                    tag = f"esc_{name}_{rec}_eps{e}" + ("_untied" if ut else "")
                    jobs.append((tag, dict(proc=proc, chi=chi, n=n, eps=e, recipe=rec, untied=ut,
                                           tau_max=4e5 if rec == "uniform" else 1e5, dm=0.002)))
    return jobs


PROCS_SCALE = {
    "v4_lag12_chi4": ({"V": 4, "modes": [(1, 0.5, 1, 1), (2, 0.1, 1, 2)]}, 4, 5),
    "v4_lag2_chi4": ({"V": 4, "modes": [(2, 0.1, 1, 2)]}, 4, 5),
    "v3_lag12": ({"V": 3, "modes": [(1, 0.5, [1.0, -1.0, 0.0], [1.0, -1.0, 0.0]), (2, 0.1, [1.0, -1.0, 0.0], [1.0, 1.0, -2.0])]}, 3, 6),
    "v4_comp_a": ({"V": 4, "modes": [(1, 0.3, 1, 1)]}, 3, 5),
    "v4_comp_b": ({"V": 4, "modes": [(1, 0.3, 2, 2)]}, 3, 5),
    "v4_comp_ab": ({"V": 4, "modes": [(1, 0.3, 1, 1), (1, 0.3, 2, 2)]}, 3, 5),
}


def scale_jobs():
    jobs = []
    for name, (proc, chi, n) in PROCS_SCALE.items():
        obs = None
        if name.startswith("v4_comp"):
            obs = [(1, 1, 1), (1, 2, 2)]
        for e in (0.3, 0.2, 0.1):
            jobs.append((f"esc_{name}_uniform_eps{e}", dict(proc=proc, chi=chi, n=n, eps=e, recipe="uniform",
                                                             tau_max=1.5e5, dm=0.002, modes=obs)))
    return jobs


def escape_jobs2():
    """Re-ordered remainder: V=4 lag12 first (tied, untied), real recipe, then V=4 lag2 untied at the larger eps only."""
    jobs = []
    for name, rec, ut, eps in (("v4_lag12", "uniform", False, EPS), ("v4_lag12", "uniform", True, (0.5, 0.3, 0.2, 0.1)),
                               ("v4_lag12", "real", False, EPS), ("v4_lag2", "real", False, EPS),
                               ("v4_lag12", "real", True, EPS), ("v4_lag2", "uniform", True, (0.5, 0.3, 0.2)),
                               ("v4_lag2", "real", True, EPS)):
        proc, chi, n = PROCS[name]
        for e in eps:
            tag = f"esc_{name}_{rec}_eps{e}" + ("_untied" if ut else "")
            jobs.append((tag, dict(proc=proc, chi=chi, n=n, eps=e, recipe=rec, untied=ut,
                                   tau_max=(4e5 if name == "v4_lag2" else 6e4) if rec == "uniform" else 5e4, dm=0.002)))
    return jobs



# ============================================================================ two-factor plateau analysis (regime A test)
def slice_derivs(Lf, x):
    """Gradient, Hessian and the 4th mixed derivative d^4/da^2 db^2 of a 2-variable function at x."""
    g = jax.grad(Lf)
    H = jax.hessian(Lf)
    d4 = jax.jacfwd(jax.jacfwd(jax.hessian(Lf)))
    x = jnp.asarray(x)
    return np.asarray(g(x)), np.asarray(H(x)), float(np.asarray(d4(x))[0, 0, 1, 1])


def two_factor_ode(kappa, Phi, a0, b0, tau_max, n_out=400, ha=0.0, hb=0.0, ga=0.0, gb=0.0):
    """Theory ODE (regime A, unit mobilities, tau = lr * steps): L = -kappa a b + Phi/2 a^2 b^2 [+ ha/2 a^2 + hb/2 b^2
    + ga a + gb b]  =>  a' = kappa b - Phi a b^2 - ha a - ga,  b' = kappa a - Phi a^2 b - hb b - gb."""
    from scipy.integrate import solve_ivp
    f = lambda t, y: [kappa * y[1] - Phi * y[0] * y[1] ** 2 - ha * y[0] - ga,
                      kappa * y[0] - Phi * y[0] ** 2 * y[1] - hb * y[1] - gb]
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(f, (0, tau_max), [a0, b0], t_eval=ts, rtol=1e-10, atol=1e-13, method="LSODA")
    return ts, sol.y.T


def pick_plateau(r, k1=0, k2=1, frac1=0.97, max2=0.25):
    """Pre-escape state for the late mode k2: first record where mode k1 has reached frac1 of its final amplitude, provided
    mode k2 is still below max2 of its final amplitude there (else None: no separate plateau)."""
    m = r["m"]
    i = int(np.argmax(m[:, k1] >= frac1 * m[-1, k1]))
    if m[i, k2] > max2 * m[-1, k2]:
        return None
    return i


def chain_bond_terms(p, w):
    """The pieces of the conserved state-bond charge D = G_out(A) + h0 h0^T - G_in(A) - B B^T along a unit state vector w."""
    A, h0, B = (np.asarray(p[k]) for k in ("A", "h0", "B"))
    B = B - B.mean(1, keepdims=True)
    Gout = np.einsum("ijk,ijl->kl", A, A)
    Gin = np.einsum("ijk,ljk->il", A, A)
    return dict(out=float(w @ Gout @ w), h0=float((h0 @ w) ** 2), inn=float(w @ Gin @ w), read=float(w @ B @ B.T @ w))


def plateau_analysis(r, proc, chi, n, k1=0, k2=1, horizon=None, i_star=None, lr=0.1):
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pw = process_probs(proc, n)
    Pm = prefix_marginals(Pw, V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    if i_star is None:
        i_star = pick_plateau(r, k1, k2)
    if i_star is None:
        return dict(separate_plateau=False)
    tau_star = float(r["tau"][i_star])
    p = unflat(r["theta"][i_star], like)
    ms, g, H, P = softest_modes(p, Pm, n, k=3)
    sl = block_slices(like)
    u = ms[0]["vec"]
    d1 = np.zeros_like(u); d1[sl["A"]] = u[sl["A"]]; d1 /= np.linalg.norm(d1)
    d2 = np.zeros_like(u); d2[sl["B"]] = u[sl["B"]]; d2 /= np.linalg.norm(d2)
    Lf, mf = slice_functions(p, Pm, n, V, [d1, d2], modes)
    L2 = lambda a, b: Lf(jnp.stack([a, b]))
    m2f = lambda a, b: mf(jnp.stack([a, b]))[k2]
    cL = taylor2(L2, order=4)
    cm = taylor2(m2f, order=2)
    mu = cm[1, 1]
    a_s, b_s = -cm[0, 1] / mu, -cm[1, 0] / mu  # zero of the mode (bilinear structure of m on the slice)
    # refine the zero: solve m-bilinear exactly (Newton on the exact m gradient) -- keep the Taylor estimate if it fails
    gs, Hs, d4s = slice_derivs(Lf, [a_s, b_s])
    kappa, Phi = -Hs[0, 1], d4s / 4.0 * 2.0  # L = -kappa ab + (Phi/2) a^2 b^2  => d^4/da^2db^2 = 2 Phi
    Phi = d4s / 2.0
    m_bg = float(m2f(jnp.asarray(a_s), jnp.asarray(b_s)))
    # out-leg state direction of the A-block (carrier / write target) and the B row direction (read source)
    dA = d1[sl["A"]].reshape(chi, V, chi)
    w_out = np.linalg.svd(dA.reshape(-1, chi), full_matrices=False)[2][0]
    dB = d2[sl["B"]].reshape(chi, V)
    w_read = np.linalg.svd(dB, full_matrices=False)[0][:, 0]
    # horizon: until the full trajectory reaches 95% of its final value of mode k2 (or given)
    m_full = r["m"][:, k2]
    if horizon is None:
        j95 = int(np.argmax(m_full >= 0.95 * m_full[-1]))
        horizon = max(3 * (r["tau"][j95] - tau_star), 50.0)
    sel = (r["tau"] >= tau_star) & (r["tau"] <= tau_star + horizon)
    tf, mfull = r["tau"][sel] - tau_star, m_full[sel]
    # R1: exact GD restricted to the 2-D slice (everything else frozen at theta*)
    ts1, As1 = integrate_slice(Lf, jnp.zeros(2), lr, horizon, n_out=300)
    mR1 = np.array([float(m2f(jnp.asarray(a[0]), jnp.asarray(a[1]))) for a in As1])
    # R2: theory two-factor ODE about the mode zero, seeds = -(a_s, b_s), coefficients at the zero, output m_bg + mu a b
    ts2, Y2 = two_factor_ode(kappa, Phi, -a_s, -b_s, horizon, 300)
    mR2 = m_bg + mu * Y2[:, 0] * Y2[:, 1]
    # R2c: + the measured pure-factor curvatures and linear terms at the zero (what the 2-factor form leaves out)
    ts3, Y3 = two_factor_ode(kappa, Phi, -a_s, -b_s, horizon, 300, ha=Hs[0, 0], hb=Hs[1, 1], ga=gs[0], gb=gs[1])
    mR2c = m_bg + mu * Y3[:, 0] * Y3[:, 1]

    def err(ts, mr):
        mi = np.interp(tf, ts, mr)
        return float(np.max(np.abs(mi - mfull)) / abs(m_full[-1]))

    def thalf(ts, mr, lev):
        return crossing(ts, mr, lev)
    lev = mfull[0] + 0.5 * (m_full[-1] - mfull[0])
    t_full = thalf(tf, mfull, lev)
    # charges: bond-charge pieces along the read direction over the full trajectory (fixed direction from theta*)
    ch = []
    for j in np.where(sel)[0][:: max(1, sel.sum() // 40)]:
        q = unflat(r["theta"][j], like)
        ch.append(dict(tau=float(r["tau"][j] - tau_star), **chain_bond_terms(q, w_read)))
    return dict(
        separate_plateau=True, tau_star=tau_star, m_star=r["m"][i_star].tolist(), m_final=r["m"][-1].tolist(),
        softest=[dict(eig=x["eig"], share=x["share"]) for x in ms],
        slice_taylor_L=cL.tolist(), slice_taylor_m=cm.tolist(),
        mode_zero=dict(a_s=float(a_s), b_s=float(b_s)), seeds=dict(a0=float(-a_s), b0=float(-b_s)),
        at_zero=dict(kappa=float(kappa), Phi=float(Phi), mu=float(mu), h_a=float(Hs[0, 0]), h_b=float(Hs[1, 1]),
                     g_a=float(gs[0]), g_b=float(gs[1]), m_bg=m_bg),
        charge_pair_Q0=float(a_s ** 2 - b_s ** 2), w_out_dot_w_read=float(abs(w_out @ w_read)),
        horizon=float(horizon),
        err=dict(R1_slice=err(ts1, mR1), R2_theory=err(ts2, mR2), R2c_corrected=err(ts3, mR2c)),
        t_half=dict(full=t_full, R1_slice=thalf(ts1, mR1, lev), R2_theory=thalf(ts2, mR2, lev),
                    R2c_corrected=thalf(ts3, mR2c, lev)),
        curves=dict(tau_full=tf[:: max(1, len(tf) // 150)].tolist(), m_full=mfull[:: max(1, len(tf) // 150)].tolist(),
                    tau_red=ts1[::2].tolist(), m_R1=mR1[::2].tolist(), m_R2=mR2[::2].tolist(), m_R2c=mR2c[::2].tolist()),
        bond_terms=ch,
    )


# ============================================================================ canonical regime-A state (hand-built)
def canonical_lag2(V=2, chi=3, h=1.0, rho=1.0, eta=1.0, c=1.0, a=0.01, b=0.01, phiS=1, psiS=1, noise=0.0, key=0):
    """Hand-built tied MPS in an orthonormal state basis (e0 backbone, e1 write target, e2 carried):
    h0 = h e0;  M_0 = rho e0 e0^T + c e1 e2^T (carrier e1 -> e2; e2 -> 0 reset);  M_1 = write a: e0 -> e1 on the embedding
    channel;  e(x) = eta phi(x) (first embedding coordinate, others 0);  B = b e2 (x) psi / |psi|.
    Lag-2 logit at every t >= 2: h rho^(t-2) a eta c b phi(x_{t-1}) psi / |psi|.  The two small factors are a (write) and b
    (read); the carrier c, backbone rho, embedding eta and h0 are established: Fable's regime A by construction."""
    d = V
    A = np.zeros((chi, d, chi))
    A[0, 0, 0] = rho
    A[1, 0, 2] = c
    A[0, 1, 1] = a
    emb = np.zeros((V, d - 1))
    emb[:, 0] = eta * walsh(phiS, V)
    psi = walsh(psiS, V)
    B = np.zeros((chi, V))
    B[2] = b * psi / np.linalg.norm(psi)
    h0 = np.zeros(chi); h0[0] = h
    p = dict(A=A, B=B, emb=emb, h0=h0)
    if noise:
        rng = np.random.default_rng(key)
        p = {k: v + noise * rng.standard_normal(v.shape) for k, v in p.items()}
    return {k: jnp.asarray(v) for k, v in p.items()}


def growth_rate(tau, m, m_final, lo=None, hi=0.1):
    """Initial exponential growth rate of m(tau): slope of log m over the records with m between lo (default 2 m(0)) and
    hi * m_final."""
    m = np.asarray(m)
    lo = 2 * abs(m[0]) if lo is None else lo
    sel = (m > lo) & (m < hi * m_final)
    if sel.sum() < 4:
        sel = (m > 0) & (m < hi * m_final)
    if sel.sum() < 3:
        return np.nan
    return float(np.polyfit(np.asarray(tau)[sel], np.log(m[sel]), 1)[0])


def two_factor_pred(kappa, Phi, mu, a0, b0, tau_max, q=1.0, n_out=2000):
    """Regime-A prediction for the canonical pair with readout mobility q: a' = b(kappa - Phi ab), b' = q a(kappa - Phi ab);
    returns tau, f = mu a b."""
    from scipy.integrate import solve_ivp
    f = lambda t, y: [y[1] * (kappa - Phi * y[0] * y[1]), q * y[0] * (kappa - Phi * y[0] * y[1])]
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(f, (0, tau_max), [a0, b0], t_eval=ts, rtol=1e-11, atol=1e-14, method="LSODA")
    return ts, mu * sol.y[0] * sol.y[1]


def nfactor_pred(kN, PhiN, mu, x0, N, tau_max, n_out=2000):
    """Balanced N-factor (regime B) prediction: every small factor has amplitude x, L = -kN x^N + PhiN/2 x^(2N)
    per factor => x' = kN x^(N-1) - PhiN x^(2N-1); f = mu x^N."""
    from scipy.integrate import solve_ivp
    f = lambda t, y: [kN * y[0] ** (N - 1) - PhiN * y[0] ** (2 * N - 1)]
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(f, (0, tau_max), [x0], t_eval=ts, rtol=1e-11, atol=1e-16, method="LSODA")
    return ts, mu * sol.y[0] ** N


CANON_DIRS = {  # unit parameter directions of the canonical factors (flat index builders)
    "a": lambda like: ("A", (0, 1, 1)),
    "c": lambda like: ("A", (1, 0, 2)),
}


def unit_dir(like, key, idx=None, vec=None):
    """Flat unit vector: a single tensor element (idx) or a given block vector (vec, normalised)."""
    out = {k: np.zeros(like[k].shape) for k in KEYS}
    if idx is not None:
        out[key][idx] = 1.0
    else:
        out[key] = np.asarray(vec, np.float64).reshape(like[key].shape)
        out[key] = out[key] / np.linalg.norm(out[key])
    return flat(out)


def canon_dirs(p, V=2, phiS=1, psiS=1):
    """Unit directions of the canonical factors: write a, read b, carrier c, embedding pattern eta, h0."""
    like = {k: np.asarray(v) for k, v in p.items()}
    chi = like["A"].shape[0]
    psi = walsh(psiS, V); phi = walsh(phiS, V)
    Bv = np.zeros((chi, V)); Bv[2] = psi
    Ev = np.zeros_like(like["emb"]); Ev[:, 0] = phi
    return dict(a=unit_dir(like, "A", (0, 1, 1)), c=unit_dir(like, "A", (1, 0, 2)), b=unit_dir(like, "B", vec=Bv),
                eta=unit_dir(like, "emb", vec=Ev), h=unit_dir(like, "h0", (0,)))


def amplitudes(theta, dirs):
    return {k: float(theta @ v) for k, v in dirs.items()}


def chain_pred(kP, PhiP, mu, x0, tau_max, n_out=2000, mob=None):
    """All factors of one multiplicative path as dynamical variables (the corrected regime-A equation): P = prod x_i,
    L = -kP P + PhiP/2 P^2  =>  x_i' = mob_i (P / x_i)(kP - PhiP P); conserved: x_i^2/mob_i - x_j^2/mob_j. f = mu P."""
    from scipy.integrate import solve_ivp
    x0 = np.asarray(x0, np.float64)
    mob = np.ones_like(x0) if mob is None else np.asarray(mob, np.float64)

    def f(t, x):
        P = np.prod(x)
        return mob * (P / x) * (kP - PhiP * P)
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(f, (0, tau_max), x0, t_eval=ts, rtol=1e-11, atol=1e-16, method="LSODA")
    return ts, mu * np.prod(sol.y, 0), sol.y.T


def mixed_derivative(Lf, N):
    """d^N L / dt_1 ... dt_N at t = 0 for Lf: R^N -> R (nested forward-mode)."""
    f = Lf
    for k in range(N):
        f = (lambda g, k: (lambda t: jax.jvp(g, (t,), (jnp.eye(N)[k],))[1]))(f, k)
    return float(f(jnp.zeros(N)))


def canon_setup(lag_s=0.3, n=7, proc=None):
    proc = proc or {"V": 2, "modes": [(2, lag_s, 1, 1)]}
    Pw = process_probs(proc, n)
    Pm = prefix_marginals(Pw, 2, n)
    return proc, Pw, Pm


def run_from(p, Pm, n, V, modes, lr, tau_max, **kw):
    r = trajectory_adaptive(p, Pm, n, V, modes, lr, tau_max, dm=kw.pop("dm", 0.002), **kw)
    return r


def exp_canonical():
    """Regime-A tests on the hand-built canonical state (V=2, chi=3, n=7, lag-2 s=0.3, tied)."""
    V, n, lr = 2, 7, 0.05
    proc, Pw, Pm = canon_setup(0.3, n)
    mm = [(2, 1, 1)]
    mstar = bayes_mode_amplitudes(Pm, n, V, mm)[0]
    out = {"setup": dict(V=V, chi=3, n=n, lag2_s=0.3, lr=lr, m_bayes=mstar,
                         state="h0=e0, M0 = e0e0^T + c e1e2^T, write a e0->e1 on the embedding channel, e = eta phi, "
                               "B = b e2 psi/|psi|; a, b small (unit-direction amplitudes)")}
    notes = []

    def base(c=1.0, a=1e-3, b=1e-3, eta=1.0, h=1.0):
        return canonical_lag2(c=c, a=a, b=b, eta=eta, h=h)

    def coeffs(p, dirs_ab):
        """kappa, Phi, mu on the (a, b) slice through p with the mode amplitudes removed; also all Taylor coefficients."""
        th = flat(p)
        a0, b0 = th @ dirs_ab[0], th @ dirs_ab[1]
        p0 = unflat(th - a0 * dirs_ab[0] - b0 * dirs_ab[1], p)
        Lf, mf = slice_functions(p0, Pm, n, V, dirs_ab, mm)
        cL = taylor2(lambda x, y: Lf(jnp.stack([x, y])), order=4)
        cm = taylor2(lambda x, y: mf(jnp.stack([x, y]))[0], order=2)
        return dict(kappa=-cL[1, 1], Phi=2 * cL[2, 2], mu=cm[1, 1], taylor_L=cL, taylor_m=cm, a0=a0, b0=b0, Lf=Lf, mf=mf)

    # ---------------- C1/C2: polynomial order + point-by-point reduced ODE
    p = base()
    D = canon_dirs(p)
    co = coeffs(p, [D["a"], D["b"]])
    cL = co["taylor_L"]
    # exact fixed-c two-factor prediction (theory) and the all-factor chain (corrected)
    r = run_from(p, Pm, n, V, mm, lr, 400)
    amp0 = amplitudes(flat(p), D)
    ts, f2 = two_factor_pred(co["kappa"], co["Phi"], co["mu"], co["a0"], co["b0"], 400)
    big = amp0["h"] * amp0["eta"] * amp0["c"]
    tsc, fc, X = chain_pred(co["kappa"] / big, co["Phi"] / big ** 2, co["mu"] / big,
                            [amp0["h"], co["a0"], amp0["eta"], amp0["c"], co["b0"]], 400)
    ts1, As1 = integrate_slice(co["Lf"], jnp.asarray([co["a0"], co["b0"]]), lr, 400, n_out=400)
    mR1 = np.array([float(co["mf"](jnp.asarray(x))[0]) for x in As1])
    mfin = r["m"][-1, 0]

    def err(tp, fp):
        return float(np.max(np.abs(np.interp(r["tau"], tp, fp) - r["m"][:, 0])) / mfin)
    th_full = crossing(r["tau"], r["m"][:, 0], 0.5 * mfin)
    # charges along the full run
    amps = [amplitudes(t, D) for t in r["theta"]]
    Qab = np.array([x["a"] ** 2 - x["b"] ** 2 for x in amps])
    Qac = np.array([x["a"] ** 2 - x["c"] ** 2 for x in amps])
    Qah = np.array([x["a"] ** 2 - x["h"] ** 2 for x in amps])
    Qae = np.array([x["a"] ** 2 - x["eta"] ** 2 for x in amps])
    scale = np.array([x["a"] ** 2 + x["b"] ** 2 for x in amps])
    out["C1_polynomial"] = dict(
        taylor_L=cL.tolist(), kappa=co["kappa"], Phi=co["Phi"], mu=co["mu"],
        linear_terms=[cL[1, 0], cL[0, 1]], pure_quadratic=[cL[2, 0], cL[0, 2]], cubic=[cL[3, 0], cL[2, 1], cL[1, 2], cL[0, 3]],
        quartic_other=[cL[4, 0], cL[3, 1], cL[1, 3], cL[0, 4]],
        ratio_abs_max_nontheory_to_kappa=float(max(abs(cL[i, j]) for i in range(5) for j in range(5)
                                                    if (i, j) not in ((0, 0), (1, 1), (2, 2)) and i + j <= 4) / co["kappa"]))
    out["C2_reduced_vs_GD"] = dict(
        t_half=dict(full=th_full, theory_2factor=crossing(ts, f2, 0.5 * mfin), slice_R1=crossing(ts1, mR1, 0.5 * mfin),
                    chain_allfactors=crossing(tsc, fc, 0.5 * mfin)),
        max_err_over_m_final=dict(theory_2factor=err(ts, f2), slice_R1=err(ts1, mR1), chain_allfactors=err(tsc, fc)),
        m_final=dict(full=mfin, theory_2factor=f2[-1], slice_R1=mR1[-1], chain_allfactors=fc[-1], bayes=mstar),
        factor_growth=dict(c_final_over_c0=amps[-1]["c"] / amps[0]["c"], h_final_over_h0=amps[-1]["h"] / amps[0]["h"],
                           eta_final_over_eta0=amps[-1]["eta"] / amps[0]["eta"]),
        charge_drift_rel=dict(a2_minus_b2=float(np.max(np.abs(Qab - Qab[0])) / scale[-1]),
                              a2_minus_c2=float(np.max(np.abs(Qac - Qac[0])) / scale[-1]),
                              a2_minus_h2=float(np.max(np.abs(Qah - Qah[0])) / scale[-1]),
                              a2_minus_eta2=float(np.max(np.abs(Qae - Qae[0])) / scale[-1])),
        curves=dict(tau=r["tau"][::max(1, len(r["tau"]) // 200)].tolist(),
                    m=r["m"][::max(1, len(r["tau"]) // 200), 0].tolist(),
                    tau_pred=ts[::10].tolist(), m_2factor=f2[::10].tolist(), m_chain=fc[::10].tolist()))
    log("C1/C2", out["C2_reduced_vs_GD"]["t_half"], out["C2_reduced_vs_GD"]["max_err_over_m_final"])

    # ---------------- C3: seed law (I1)
    rows = []
    for dlt in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        p = base(a=dlt, b=dlt)
        co = coeffs(p, [D["a"], D["b"]])
        r = run_from(p, Pm, n, V, mm, lr, 1500)
        mfin = r["m"][-1, 0]
        ts, f2 = two_factor_pred(co["kappa"], co["Phi"], co["mu"], dlt, dlt, 1500)
        amp0 = amplitudes(flat(p), D)
        big = amp0["h"] * amp0["eta"] * amp0["c"]
        tsc, fc, _ = chain_pred(co["kappa"] / big, co["Phi"] / big ** 2, co["mu"] / big,
                                [amp0["h"], dlt, amp0["eta"], amp0["c"], dlt], 1500)
        rows.append(dict(delta=dlt, t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin),
                         t_half_2factor=crossing(ts, f2, 0.5 * mfin), t_half_chain=crossing(tsc, fc, 0.5 * mfin),
                         rate=growth_rate(r["tau"], r["m"][:, 0], mfin), two_kappa=2 * co["kappa"]))
    x = np.log(1 / np.array([q["delta"] for q in rows]) ** 2)
    y = np.array([q["t_half"] for q in rows])
    out["C3_seed_law"] = dict(rows=rows, slope_t_half_vs_ln_inv_f0=float(np.polyfit(x, y, 1)[0]),
                              predicted_slope_1_over_2kappa=float(1 / rows[1]["two_kappa"]))
    log("C3", out["C3_seed_law"]["slope_t_half_vs_ln_inv_f0"], out["C3_seed_law"]["predicted_slope_1_over_2kappa"])

    # ---------------- C4: carrier power (Astra 4): c varied at fixed f0 = c a0 b0
    rows = []
    for c in (0.25, 0.5, 1.0, 2.0, 4.0):
        dlt = 1e-3 / np.sqrt(c)
        p = base(c=c, a=dlt, b=dlt)
        co = coeffs(p, [D["a"], D["b"]])
        ms, *_ = softest_modes(p, Pm, n, k=2)
        r = run_from(p, Pm, n, V, mm, lr, 3000 / c)
        mfin = r["m"][-1, 0]
        rows.append(dict(c=c, kappa=co["kappa"], hess_softest=ms[0]["eig"], hess_second=ms[1]["eig"],
                         rate=growth_rate(r["tau"], r["m"][:, 0], mfin),
                         t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin)))
    lc = np.log([q["c"] for q in rows])
    out["C4_carrier_power"] = dict(rows=rows, slope_log_kappa_vs_log_c=float(np.polyfit(lc, np.log([q["kappa"] for q in rows]), 1)[0]),
                                   slope_log_rate_vs_log_c=float(np.polyfit(lc, np.log([q["rate"] for q in rows]), 1)[0]),
                                   slope_log_rate_vs_log_c_c_ge_1=float(np.polyfit(lc[2:], np.log([q["rate"] for q in rows[2:]]), 1)[0]))
    log("C4", out["C4_carrier_power"]["slope_log_kappa_vs_log_c"], out["C4_carrier_power"]["slope_log_rate_vs_log_c"])

    # ---------------- C5: balance at fixed function (Astra 2)
    rows = []
    p = base()
    co = coeffs(p, [D["a"], D["b"]])
    for q in (1.0, 3.0, 10.0, 30.0):
        a0, b0 = 1e-3 * q, 1e-3 / q
        p = base(a=a0, b=b0)
        r = run_from(p, Pm, n, V, mm, lr, 1500)
        mfin = r["m"][-1, 0]
        ts, f2 = two_factor_pred(co["kappa"], co["Phi"], co["mu"], a0, b0, 1500)
        amp0 = amplitudes(flat(p), D)
        big = amp0["h"] * amp0["eta"] * amp0["c"]
        tsc, fc, _ = chain_pred(co["kappa"] / big, co["Phi"] / big ** 2, co["mu"] / big,
                                [amp0["h"], a0, amp0["eta"], amp0["c"], b0], 1500)
        rows.append(dict(q=q, t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin),
                         t_half_2factor=crossing(ts, f2, 0.5 * mfin), t_half_chain=crossing(tsc, fc, 0.5 * mfin)))
    out["C5_balance"] = dict(rows=rows)
    log("C5", rows)

    # ---------------- C6: readout mobility (Astra 3), rebalanced (b0 = sqrt(q) a0)
    rows = []
    for q in (0.25, 1.0, 4.0, 16.0):
        a0 = 1e-3 / q ** 0.25
        b0 = a0 * np.sqrt(q)
        p = base(a=a0, b=b0)
        mask = {k: jnp.ones_like(v) * (q if k == "B" else 1.0) for k, v in p.items()}
        r = run_from(p, Pm, n, V, mm, lr / max(1.0, q), 1500, grad_mask=mask)  # keep lr*q stable
        mfin = r["m"][-1, 0]
        ts, f2 = two_factor_pred(co["kappa"], co["Phi"], co["mu"], a0, b0, 1500, q=q)
        rows.append(dict(q=q, rate=growth_rate(r["tau"], r["m"][:, 0], mfin), pred_rate=2 * np.sqrt(q) * co["kappa"],
                         t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin), t_half_2factor=crossing(ts, f2, 0.5 * mfin)))
    out["C6_mobility"] = dict(rows=rows, slope_log_rate_vs_log_q=float(np.polyfit(np.log([x["q"] for x in rows]),
                                                                                   np.log([x["rate"] for x in rows]), 1)[0]))
    log("C6", out["C6_mobility"]["slope_log_rate_vs_log_q"])
    save("canonical", out)
    return out



def chain_rho_pred(sigma, Phi1, mu1, x0, rho0, n, lag, tau_max, n_out=2000):
    """Corrected regime-A equation for a TIED chain: the mode's logit at position t is ~ rho^(t-lag) P (P = product of the
    path factors x_i, rho = backbone eigenvalue, which the tied core applies (t - lag) times), so
    L = (1/n) sum_{t=lag}^{n} [ -sigma rho^(t-lag) P + Phi1/2 rho^(2(t-lag)) P^2 ];  all x_i and rho follow -grad L
    (x_i^2 - x_j^2 conserved). Output: the position-averaged amplitude mu1 * mean_t rho^(t-lag) P."""
    from scipy.integrate import solve_ivp
    ks = np.arange(0, n - lag + 1)
    x0 = np.asarray(x0, np.float64)

    def f(t, y):
        x, rho = y[:-1], y[-1]
        P = np.prod(x)
        rk = rho ** ks
        dLdP = np.sum(-sigma * rk + Phi1 * rk ** 2 * P) / n
        dLdrho = np.sum(ks * rho ** np.maximum(ks - 1, 0) * (-sigma * P + Phi1 * rk * P ** 2)) / n
        return np.concatenate([-(P / x) * dLdP, [-dLdrho]])
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(f, (0, tau_max), np.concatenate([x0, [rho0]]), t_eval=ts, rtol=1e-11, atol=1e-16, method="LSODA")
    Y = sol.y.T
    P = np.prod(Y[:, :-1], 1)
    amp = mu1 * P * np.mean(Y[:, -1:] ** ks[None, :], 1)
    return ts, amp, Y


def exp_canonical2():
    """Regime B, cancellation, untied, SGD and lr checks on the canonical state."""
    V, n, lr = 2, 7, 0.05
    proc, Pw, Pm = canon_setup(0.3, n)
    mm = [(2, 1, 1)]
    out = {}
    p1 = canonical_lag2(a=1e-3, b=1e-3)
    D = canon_dirs(p1)
    rho_dir = unit_dir({k: np.asarray(v) for k, v in p1.items()}, "A", (0, 0, 0))
    names = ["h", "a", "eta", "c", "b"]

    def pred_chain(p, Pm_, tau_max, sigma_scale=1.0):
        """Corrected equation (path factors + backbone rho) with coefficients from the exact Taylor at the mode zero."""
        th = flat(p)
        amp = np.array([th @ D[k] for k in names])
        rho0 = th @ rho_dir
        # coefficients per unit product P: slice along (a, b) with the others held, at a = b = 0
        th0 = th - amp[1] * D["a"] - amp[4] * D["b"]
        Lf, mf = slice_functions(unflat(th0, p), Pm_, n, V, [D["a"], D["b"]], mm)
        cL = taylor2(lambda x, y: Lf(jnp.stack([x, y])), order=4)
        cm = taylor2(lambda x, y: mf(jnp.stack([x, y]))[0], order=2)
        big = amp[0] * amp[2] * amp[3]
        npos = n - 1
        # rho^(t-2) weights at rho0 != 1: per-position coefficients from the rho0-weighted sums
        w1 = np.mean(rho0 ** np.arange(npos)) * npos / n
        w2 = np.mean(rho0 ** (2 * np.arange(npos))) * npos / n
        sigma = -cL[1, 1] / big / w1 * sigma_scale
        Phi1 = 2 * cL[2, 2] / big ** 2 / w2
        mu1 = cm[1, 1] / big / np.mean(rho0 ** np.arange(npos))
        return chain_rho_pred(sigma, Phi1, mu1, amp, rho0, n, 2, tau_max), dict(kappa=-cL[1, 1], Phi=2 * cL[2, 2], mu=cm[1, 1])

    # ---------------- C7: regime B -- more small factors on the same path
    rows = []
    for N, small in ((2, ["a", "b"]), (3, ["a", "b", "eta"]), (4, ["a", "b", "eta", "c"]), (5, ["a", "b", "eta", "c", "h"])):
        for dlt in (0.1, 0.03, 0.01):
            kw = dict(a=dlt, b=dlt)
            if "eta" in small:
                kw["eta"] = dlt / np.sqrt(2)
            if "c" in small:
                kw["c"] = dlt
            if "h" in small:
                kw["h"] = dlt
            p = canonical_lag2(**kw)
            th = flat(p)
            # kappa_N: mixed derivative along the unit directions of the small factors at their zero
            amps = np.array([th @ D[k] for k in small])
            th0 = th - sum(a * D[k] for a, k in zip(amps, small))
            Lf, _ = slice_functions(unflat(th0, p), Pm, n, V, [D[k] for k in small], mm)
            kN = -mixed_derivative(Lf, N)
            t_star = (dlt ** (2 - N) / ((N - 2) * kN)) if N > 2 else np.log(1 / dlt ** 2) / (2 * kN)
            tmax = min(6 * t_star + 200, 2e5)
            r = run_from(p, Pm, n, V, mm, lr, tmax)
            mfin = r["m"][-1, 0]
            (tsc, fc, _), _ = pred_chain(p, Pm, tmax)
            rows.append(dict(N=N, delta=dlt, kappa_N=kN, t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin),
                             t_star_fable=t_star, t_half_chain=crossing(tsc, fc, 0.5 * mfin), m_final=mfin))
            log("C7", rows[-1])
    slopes = {}
    for N in (2, 3, 4, 5):
        rr = [x for x in rows if x["N"] == N]
        slopes[N] = float(np.polyfit(np.log(1 / np.array([x["delta"] for x in rr])), np.log([x["t_half"] for x in rr]), 1)[0])
    out["C7_regimeB"] = dict(rows=rows, slope_ln_t_vs_ln_inv_delta=slopes)

    # ---------------- C8: cancellation mixture (Astra 6)
    rows = []
    for pm in (1.0, 0.9, 0.75, 0.6, 0.55):
        procm = {"V": 2, "mix": [(pm, [(2, 0.3, 1, 1)]), (1 - pm, [(2, -0.3, 1, 1)])]}
        Pwm = process_probs(procm, n)
        Pmm = prefix_marginals(Pwm, V, n)
        (tsc, fc, _), co = pred_chain(p1, Pmm, 3000)
        r = run_from(p1, Pmm, n, V, mm, lr, min(3000, 60 / abs(2 * pm - 1) + 200))
        mfin = r["m"][-1, 0]
        rows.append(dict(p=pm, kappa=co["kappa"], rate=growth_rate(r["tau"], r["m"][:, 0], mfin),
                         t_half=crossing(r["tau"], r["m"][:, 0], 0.5 * mfin), t_half_chain=crossing(tsc, fc, 0.5 * mfin),
                         m_final=mfin))
        log("C8", rows[-1])
    k1 = rows[0]["kappa"]
    for x in rows:
        x["kappa_over_kappa1"] = x["kappa"] / k1
        x["abs_2p_minus_1"] = abs(2 * x["p"] - 1)
    # p = 1/2 decay from the grown state
    r1 = run_from(p1, Pm, n, V, mm, lr, 300)
    pg = unflat(r1["theta"][-1], p1)
    proch = {"V": 2, "mix": [(0.5, [(2, 0.3, 1, 1)]), (0.5, [(2, -0.3, 1, 1)])]}
    Pmh = prefix_marginals(process_probs(proch, n), V, n)
    rh = run_from(pg, Pmh, n, V, mm, lr, 4000, dm=0.0005)
    t, m = rh["tau"], rh["m"][:, 0]
    sel = (t > 0) & (m > 0)
    # algebraic m0 / (1 + t / T) vs exponential m0 exp(-t / T): least squares in log m
    from scipy.optimize import curve_fit
    fa = lambda t, m0, T: np.log(m0 / (1 + t / T))
    fe = lambda t, m0, T: np.log(m0) - t / T
    pa, _ = curve_fit(fa, t[sel], np.log(m[sel]), p0=[m[0], 10.0], maxfev=20000)
    pe, _ = curve_fit(fe, t[sel], np.log(m[sel]), p0=[m[0], 100.0], maxfev=20000)
    ra = float(np.sqrt(np.mean((fa(t[sel], *pa) - np.log(m[sel])) ** 2)))
    re_ = float(np.sqrt(np.mean((fe(t[sel], *pe) - np.log(m[sel])) ** 2)))
    late = t > 0.25 * t[-1]
    loglog_slope = float(np.polyfit(np.log(t[late]), np.log(m[late]), 1)[0])
    (tsd, fd, _), cod = pred_chain(pg, Pmh, 4000)
    out["C8_cancellation"] = dict(rows=rows, decay_p_half=dict(
        m0=float(m[0]), m_end=float(m[-1]), tau_end=float(t[-1]), rms_log_err_algebraic=ra, rms_log_err_exponential=re_,
        late_loglog_slope=loglog_slope, chain_pred_m_end=float(np.interp(t[-1], tsd, fd)),
        chain_pred_rms_log_err=float(np.sqrt(np.mean((np.log(np.interp(t[sel], tsd, fd)) - np.log(m[sel])) ** 2))),
        curves=dict(tau=t[::max(1, len(t) // 150)].tolist(), m=m[::max(1, len(t) // 150)].tolist(),
                    tau_pred=tsd[::10].tolist(), m_pred=fd[::10].tolist())))
    log("C8 decay", {k: v for k, v in out["C8_cancellation"]["decay_p_half"].items() if k != "curves"})

    # ---------------- C9: untied canonical (each position has its own write/read pair)
    pu = untie(p1, n)
    ru = trajectory_adaptive(pu, Pm, n, V, mm, lr, 3000, untied=True)
    rt = run_from(p1, Pm, n, V, mm, lr, 300)
    mt, mu_ = rt["m"][-1, 0], ru["m"][-1, 0]
    out["C9_untied"] = dict(t_half_tied=crossing(rt["tau"], rt["m"][:, 0], 0.5 * mt),
                            t_half_untied=crossing(ru["tau"], ru["m"][:, 0], 0.5 * mu_),
                            rate_tied=growth_rate(rt["tau"], rt["m"][:, 0], mt),
                            rate_untied=growth_rate(ru["tau"], ru["m"][:, 0], mu_), n_pos=n - 1,
                            m_final_tied=mt, m_final_untied=mu_)
    out["C9_untied"]["rate_ratio_tied_over_untied"] = out["C9_untied"]["rate_tied"] / out["C9_untied"]["rate_untied"]
    log("C9", out["C9_untied"])

    # ---------------- C10: SGD (batch 512) vs exact GD at the same lr; C11: lr halving
    rows = []
    for seed in range(8):
        rs = trajectory_adaptive(p1, Pm, n, V, mm, lr, 120, sgd=Pw, key=seed)
        rows.append(dict(seed=seed, t_half=crossing(rs["tau"], rs["m"][:, 0], 0.5 * mt),
                         max_abs_dev=float(np.max(np.abs(np.interp(rs["tau"], rt["tau"], rt["m"][:, 0]) - rs["m"][:, 0])))))
    th = [x["t_half"] for x in rows]
    out["C10_sgd"] = dict(rows=rows, t_half_gd=out["C9_untied"]["t_half_tied"], t_half_sgd_mean=float(np.mean(th)),
                          t_half_sgd_sd=float(np.std(th)), max_abs_dev_over_m_final=float(max(x["max_abs_dev"] for x in rows) / mt))
    log("C10", {k: v for k, v in out["C10_sgd"].items() if k != "rows"})
    lr_rows = []
    for l in (0.2, 0.1, 0.05, 0.025):
        rl = run_from(p1, Pm, n, V, mm, l, 120)
        lr_rows.append(dict(lr=l, t_half=crossing(rl["tau"], rl["m"][:, 0], 0.5 * mt), tau=rl["tau"], m=rl["m"][:, 0]))
    ref = lr_rows[-1]
    for x in lr_rows:
        x["max_abs_dev_vs_lr0.025"] = float(np.max(np.abs(np.interp(ref["tau"], x["tau"], x["m"]) - ref["m"])) / mt)
        x.pop("tau"); x.pop("m")
    out["C11_lr"] = lr_rows
    log("C11", lr_rows)
    save("canonical2", out)
    return out



def analyse_escape():
    out = {}
    for name, (proc, chi, n) in list(PROCS.items()) + list(PROCS_SCALE.items()):
        for rec in ("uniform", "real"):
            for ut in (False, True):
                rows = []
                for e in EPS:
                    tag = f"esc_{name}_{rec}_eps{e}" + ("_untied" if ut else "")
                    fn = os.path.join(CACHE, tag + ".npz")
                    if not os.path.exists(fn):
                        continue
                    r = run_cached(tag, None, chi, n, e)
                    K = r["m"].shape[1]
                    ths = [t_half(r, k) if abs(r["m"][-1, k]) > 0.5 * abs(r["bayes_m"][k]) and abs(r["bayes_m"][k]) > 1e-3
                           else np.nan for k in range(K)]  # nan: not escaped within tau_end
                    rows.append(dict(eps=e, t_half=ths, m_final=r["m"][-1].tolist(), bayes_m=r["bayes_m"].tolist(),
                                     loss=float(r["loss"][-1]), bayes_loss=float(r["bayes_L"]), tau_end=float(r["tau"][-1])))
                if not rows:
                    continue
                res = dict(rows=rows)
                for k in range(len(rows[0]["t_half"])):
                    ok = [x for x in rows if np.isfinite(x["t_half"][k])]
                    if len(ok) >= 2:
                        xs = np.log(1 / np.array([x["eps"] for x in ok]))
                        ys = np.log([x["t_half"][k] for x in ok])
                        res[f"slope_mode{k}"] = float(np.polyfit(xs, ys, 1)[0])
                        res[f"local_slopes_mode{k}"] = (np.diff(ys) / np.diff(xs)).tolist()
                if len(rows[0]["t_half"]) == 2:
                    dl = [x["t_half"][1] - x["t_half"][0] for x in rows]
                    res["delay_t2_minus_t1"] = dl
                    ok = [(x["eps"], d) for x, d in zip(rows, dl) if np.isfinite(d) and d > 0]
                    if len(ok) >= 2:
                        res["slope_ln_delay"] = float(np.polyfit(np.log(1 / np.array([o[0] for o in ok])),
                                                                 np.log([o[1] for o in ok]), 1)[0])
                out[f"{name}_{rec}" + ("_untied" if ut else "")] = res
    return out



def canonical_multi(V, chans, h=1.0, rho=1.0, chi=None):
    """Several canonical lag-2 channels on one backbone. chans = [dict(phiS, psiS, a, b, c, eta)]; channel k uses state
    dims (1 + 2k: write target, 2 + 2k: carried) and embedding coordinate k (e(x)[k] = eta_k phi_k(x))."""
    K = len(chans)
    chi = chi or 1 + 2 * K
    d = V
    assert K <= d - 1
    A = np.zeros((chi, d, chi)); A[0, 0, 0] = rho
    emb = np.zeros((V, d - 1)); B = np.zeros((chi, V)); h0 = np.zeros(chi); h0[0] = h
    for k, ch in enumerate(chans):
        w1, w2 = 1 + 2 * k, 2 + 2 * k
        A[w1, 0, w2] = ch.get("c", 1.0)
        A[0, 1 + k, w1] = ch["a"]
        emb[:, k] = ch.get("eta", 1.0) * walsh(ch["phiS"], V)
        psi = walsh(ch["psiS"], V)
        B[w2] = ch["b"] * psi / np.linalg.norm(psi)
    return {k2: jnp.asarray(v) for k2, v in dict(A=A, B=B, emb=emb, h0=h0).items()}


def exp_competition():
    """Two equal-strength orthogonal regime-A lag-2 modes (V=4, chi=5): alone vs together; cross couplings measured
    beforehand from the exact loss."""
    V, n, lr, s = 4, 5, 0.05, 0.25
    mm = [(2, 1, 1), (2, 2, 2)]
    out = {}
    dl = 1e-3
    chans = [dict(phiS=1, psiS=1, a=dl, b=dl), dict(phiS=2, psiS=2, a=dl, b=dl)]
    p = canonical_multi(V, chans)
    like = {k: np.asarray(v) for k, v in p.items()}
    da = [unit_dir(like, "A", (0, 1 + k, 1 + 2 * k)) for k in range(2)]
    db = []
    for k in range(2):
        Bv = np.zeros((5, V)); Bv[2 + 2 * k] = walsh(chans[k]["psiS"], V)
        db.append(unit_dir(like, "B", vec=Bv))
    res = {}
    for name, modes in (("mode1_alone", [(2, s, 1, 1)]), ("mode2_alone", [(2, s, 2, 2)]),
                        ("together", [(2, s, 1, 1), (2, s, 2, 2)])):
        proc = {"V": V, "modes": modes}
        Pm = prefix_marginals(process_probs(proc, n), V, n)
        th = flat(p)
        dirs = [da[0], db[0], da[1], db[1]]
        amps = np.array([th @ d for d in dirs])
        th0 = th - sum(a * d for a, d in zip(amps, dirs))
        Lf, mf = slice_functions(unflat(th0, p), Pm, n, V, dirs, mm)
        # couplings: kappa_k = -d2L/da_k db_k; Phi_kk = d4 L/da_k^2 db_k^2 / 2; F_12 = d4 L / da1 db1 da2 db2
        kap = [-mixed_derivative(lambda t, i=i: Lf(jnp.zeros(4).at[2 * i].set(t[0]).at[2 * i + 1].set(t[1])), 2) for i in range(2)]
        F12 = mixed_derivative(Lf, 4)
        r = run_from(p, Pm, n, V, mm, lr, 400)
        res[name] = dict(kappa=kap, F12_cross=F12,
                         t_half=[crossing(r["tau"], r["m"][:, k], 0.5 * r["m"][-1, k]) if abs(r["m"][-1, k]) > 1e-3 else None
                                 for k in range(2)], m_final=r["m"][-1].tolist(), loss=float(r["loss"][-1]))
        log("competition", name, res[name])
    out["canonical_regimeA"] = res
    save("competition", out)
    return out



def backbone_dir(p):
    """Unit A-space direction that changes the dominant eigenvalue of the mean transfer M_bar = sum_j lbar_j A_j fastest:
    u (x) lbar (x) w with u, w the left/right dominant eigenvectors (row-state convention v <- v M)."""
    A = np.asarray(p["A"]); E = np.asarray(p["emb"])
    lbar = np.concatenate([[1.0], E.mean(0)])
    Mb = np.einsum("ijk,j->ik", A, lbar)
    ev, R = np.linalg.eig(Mb)
    i = np.argmax(np.abs(ev))
    w = np.real(R[:, i])
    evl, Lm = np.linalg.eig(Mb.T)
    u = np.real(Lm[:, np.argmax(np.abs(evl))])
    dA = np.einsum("i,j,k->ijk", u, lbar, w)
    like = {k: np.asarray(v) for k, v in p.items()}
    return unit_dir(like, "A", vec=dA), float(np.real(ev[i]))


def extended_slices(r, proc, chi, n, i_star, k2=1, lr=0.1, horizon=400.0):
    """Frozen-rest reductions with more coordinates: (write/read blocks of the softest Hessian mode) + backbone,
    + the remaining blocks of that eigenvector, + the next softest eigenvectors. Error vs the full GD over `horizon`."""
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pm = prefix_marginals(process_probs(proc, n), V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    p = unflat(r["theta"][i_star], like)
    tau_star = float(r["tau"][i_star])
    ms, g, H, P = softest_modes(p, Pm, n, k=6)
    sl = block_slices(like)

    def blocks(u, keys):
        out = []
        for k in keys:
            d = np.zeros_like(u); d[sl[k]] = u[sl[k]]
            if np.linalg.norm(d) > 1e-8:
                out.append(d / np.linalg.norm(d))
        return out
    u0 = ms[0]["vec"]
    drho, rho = backbone_dir(p)
    sets = {
        "AB": blocks(u0, ["A", "B"]),
        "AB+rho": blocks(u0, ["A", "B"]) + [drho],
        "all_blocks+rho": blocks(u0, KEYS) + [drho],
        "all_blocks+rho+3soft": blocks(u0, KEYS) + [drho] + [ms[j]["vec"] for j in range(1, 4)],
        "6soft_eigvecs+rho": [ms[j]["vec"] for j in range(6)] + [drho],
    }
    sel = (r["tau"] >= tau_star) & (r["tau"] <= tau_star + horizon)
    tf, mfull = r["tau"][sel] - tau_star, r["m"][sel, k2]
    mfin = r["m"][-1, k2]
    lev = mfull[0] + 0.5 * (mfin - mfull[0])
    res = dict(tau_star=tau_star, backbone_eig=rho, t_half_full=crossing(tf, mfull, lev))
    for name, dirs in sets.items():
        Q, _ = np.linalg.qr(np.stack(dirs, 1))
        dirs = [Q[:, j] for j in range(Q.shape[1])]
        Lf, mf = slice_functions(p, Pm, n, V, dirs, modes)
        ts, As = integrate_slice(Lf, jnp.zeros(len(dirs)), lr, horizon, n_out=300)
        mr = np.array([float(mf(jnp.asarray(a))[k2]) for a in As])
        res[name] = dict(dim=len(dirs), t_half=crossing(ts, mr, lev),
                         max_err_over_m_final=float(np.max(np.abs(np.interp(tf, ts, mr) - mfull)) / abs(mfin)),
                         m_at_horizon=float(mr[-1]))
    res["m_full_at_horizon"] = float(mfull[-1])
    # where does the full displacement go? (diagnostic, uses the trajectory)
    j = np.where(sel)[0][-1]
    dv = r["theta"][j] - r["theta"][i_star]
    share = {}
    for name, dirs in sets.items():
        Q, _ = np.linalg.qr(np.stack(dirs, 1))
        share[name] = float(np.linalg.norm(Q.T @ (P @ dv)) / np.linalg.norm(P @ dv))
    res["displacement_share_in_slice"] = share
    res["displacement_block_share"] = {k: float(np.sum((P @ dv)[sl[k]] ** 2) / np.sum((P @ dv) ** 2)) for k in KEYS}
    return res


def path_factor_dirs(p, Pm, n, V, modes, ks=None, untied=False):
    """Per-block gradients of each mode amplitude m_k (the directions of its path factors: for a product of factors,
    d m / d x_i points along factor i). Returns a list of flat unit vectors (one per (mode, block))."""
    ks = range(len(modes)) if ks is None else ks
    sl = block_slices(p)
    v0 = jnp.asarray(flat(p))
    out, labels = [], []
    for k in ks:
        gk = np.asarray(jax.grad(lambda v: mode_amplitudes(unflat_j(v, p), Pm, n, V, modes, untied)[k])(v0))
        for b in KEYS:
            d = np.zeros_like(gk); d[sl[b]] = gk[sl[b]]
            if np.linalg.norm(d) > 1e-10:
                out.append(d / np.linalg.norm(d)); labels.append(f"m{k}:{b}")
    return out, labels


def path_slice_test(r, proc, chi, n, i_star, k2=1, lr=0.1, horizon=400.0, extra=None):
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pm = prefix_marginals(process_probs(proc, n), V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    p = unflat(r["theta"][i_star], like)
    tau_star = float(r["tau"][i_star])
    dirs, labels = path_factor_dirs(p, Pm, n, V, modes)
    ms, g, H, P = softest_modes(p, Pm, n, k=2)
    sl = block_slices(like)
    u0 = ms[0]["vec"]
    ab = []
    for b in ("A", "B"):
        d = np.zeros_like(u0); d[sl[b]] = u0[sl[b]]; ab.append(d / np.linalg.norm(d))
    drho, _ = backbone_dir(p)
    sets = {"AB(softest)": ab, "AB+path_factors": ab + dirs, "AB+path_factors+rho": ab + dirs + [drho],
            "path_factors_only": dirs}
    if extra:
        sets.update(extra(p))
    sel = (r["tau"] >= tau_star) & (r["tau"] <= tau_star + horizon)
    tf, mfull = r["tau"][sel] - tau_star, r["m"][sel, k2]
    mfin = r["m"][-1, k2]
    lev = mfull[0] + 0.5 * (mfin - mfull[0])
    res = dict(tau_star=tau_star, labels=labels, t_half_full=crossing(tf, mfull, lev), m_full_at_horizon=float(mfull[-1]))
    j = np.where(sel)[0][-1]
    dv = P @ (r["theta"][j] - r["theta"][i_star])
    for name, ds in sets.items():
        Q, S, _ = np.linalg.svd(np.stack(ds, 1), full_matrices=False)
        Q = Q[:, S > 1e-6]
        ds = [Q[:, i] for i in range(Q.shape[1])]
        Lf, mf = slice_functions(p, Pm, n, V, ds, modes)
        ts, As = integrate_slice(Lf, jnp.zeros(len(ds)), lr, horizon, n_out=300)
        mr = np.array([np.asarray(mf(jnp.asarray(a))) for a in As])
        res[name] = dict(dim=len(ds), t_half=crossing(ts, mr[:, k2], lev),
                         max_err_over_m_final=float(np.max(np.abs(np.interp(tf, ts, mr[:, k2]) - mfull)) / abs(mfin)),
                         max_err_other_modes=[float(np.max(np.abs(np.interp(tf, ts, mr[:, k]) - r["m"][sel, k])))
                                              for k in range(len(modes)) if k != k2],
                         m_at_horizon=float(mr[-1, k2]), displacement_share=float(np.linalg.norm(Q.T @ dv) / np.linalg.norm(dv)))
    return res


def adiabatic_slice(r, proc, chi, n, i_star, k2=1, lr=0.1, horizon=400.0, stiff_factor=5.0, n_newton=2):
    """Two-factor slice (softest mode's A and B blocks) with the STIFF background slaved: at every step the directions
    whose Hessian eigenvalue at theta* exceeds stiff_factor * |softest| are relaxed to their minimum (Newton, warm start);
    soft directions other than the slice stay frozen. Compares to the full GD."""
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pm = prefix_marginals(process_probs(proc, n), V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    p = unflat(r["theta"][i_star], like)
    tau_star = float(r["tau"][i_star])
    ms, g, H, P = softest_modes(p, Pm, n, k=1)
    sl = block_slices(like)
    u0 = ms[0]["vec"]
    ab = []
    for b in ("A", "B"):
        d = np.zeros_like(u0); d[sl[b]] = u0[sl[b]]; ab.append(d / np.linalg.norm(d))
    S = np.stack(ab, 1)
    Ps = np.eye(len(u0)) - S @ np.linalg.pinv(S)
    Hc = Ps @ P @ H @ P @ Ps
    w, U = np.linalg.eigh(Hc)
    stiff = U[:, w > stiff_factor * abs(ms[0]["eig"])]
    v0 = jnp.asarray(flat(p))
    Sj, Zj = jnp.asarray(S), jnp.asarray(stiff)
    Lfull = lambda v: pop_loss(unflat_j(v, like), Pm, n)
    Lz = lambda ab_, z: Lfull(v0 + Sj @ ab_ + Zj @ z)
    gz = jax.jit(jax.grad(Lz, argnums=1))
    Hz = jax.jit(jax.hessian(Lz, argnums=1))
    gab = jax.jit(jax.grad(Lz, argnums=0))
    mfun = jax.jit(lambda ab_, z: jnp.stack(mode_amplitudes(unflat_j(v0 + Sj @ ab_ + Zj @ z, like), Pm, n, V, modes)))
    abv, z = jnp.zeros(2), jnp.zeros(stiff.shape[1])
    steps = int(horizon / lr)
    every = max(1, steps // 300)
    ts, mr = [0.0], [np.asarray(mfun(abv, z))]
    for s in range(steps):
        for _ in range(n_newton if s % 5 == 0 else 1):
            z = z - jnp.linalg.solve(Hz(abv, z) + 1e-9 * jnp.eye(z.shape[0]), gz(abv, z))
        abv = abv - lr * gab(abv, z)
        if (s + 1) % every == 0:
            ts.append((s + 1) * lr); mr.append(np.asarray(mfun(abv, z)))
    ts, mr = np.array(ts), np.array(mr)
    sel = (r["tau"] >= tau_star) & (r["tau"] <= tau_star + horizon)
    tf, mfull = r["tau"][sel] - tau_star, r["m"][sel, k2]
    mfin = r["m"][-1, k2]
    lev = mfull[0] + 0.5 * (mfin - mfull[0])
    return dict(n_stiff=int(stiff.shape[1]), n_total=len(u0), softest=ms[0]["eig"],
                hess_spectrum_complement=np.sort(w)[::-1][:12].tolist(),
                t_half_full=crossing(tf, mfull, lev), t_half=crossing(ts, mr[:, k2], lev),
                max_err_over_m_final=float(np.max(np.abs(np.interp(tf, ts, mr[:, k2]) - mfull)) / abs(mfin)),
                m_at_horizon=float(mr[-1, k2]), m_full_at_horizon=float(mfull[-1]))


def pair_charge_drift(r, proc, chi, n, i_star, horizon, k2=1):
    """Per-pair charge of the late mode on the fixed slice directions from theta*: Q = (a - a_s)^2 - (b - b_s)^2 along
    the FULL trajectory (a, b = projections on the softest mode's A and B blocks), relative to (a-a_s)^2 + (b-b_s)^2."""
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pm = prefix_marginals(process_probs(proc, n), V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    p = unflat(r["theta"][i_star], like)
    ms, g, H, P = softest_modes(p, Pm, n, k=1)
    sl = block_slices(like)
    u0 = ms[0]["vec"]
    d = []
    for b in ("A", "B"):
        x = np.zeros_like(u0); x[sl[b]] = u0[sl[b]]; d.append(x / np.linalg.norm(x))
    Lf, mf = slice_functions(p, Pm, n, V, d, modes)
    cm = taylor2(lambda x, y: mf(jnp.stack([x, y]))[k2], order=2)
    a_s, b_s = -cm[0, 1] / cm[1, 1], -cm[1, 0] / cm[1, 1]
    th0 = r["theta"][i_star]
    sel = np.where((r["tau"] >= r["tau"][i_star]) & (r["tau"] <= r["tau"][i_star] + horizon))[0]
    A_ = np.array([(r["theta"][j] - th0) @ d[0] - a_s for j in sel])
    B_ = np.array([(r["theta"][j] - th0) @ d[1] - b_s for j in sel])
    Q = A_ ** 2 - B_ ** 2
    return dict(a_end=float(A_[-1]), b_end=float(B_[-1]), a0=float(A_[0]), b0=float(B_[0]),
                Q_drift_rel=float(np.max(np.abs(Q - Q[0])) / (A_[-1] ** 2 + B_[-1] ** 2)))


def exp_natural(tags=None):
    """Natural late two-factor mode (V=4, chi=3, n=5): lag 1 (S1->S1) + lag 2 (S1->S2) from a small init.
    At the plateau: softest Hessian mode, slice polynomial (Astra 1), frozen-rest reductions (2-factor theory, exact
    slice), corrected reduction (stiff background slaved adiabatically), per-pair charge."""
    tags = tags or [("v4_lag12b_s20.05_uniform_eps0.1", 0.05, 3), ("v4_lag12b_s20.05_uniform_eps0.3", 0.05, 3),
                    ("v4_lag12b_s20.05_real_eps0.3", 0.05, 3), ("v4_lag12b_s20.05_real_eps0.1", 0.05, 3),
                    ("esc_v4_lag12_uniform_eps0.1", 0.1, 3), ("esc_v4_lag12_uniform_eps0.05", 0.1, 3),
                    ("esc_v4_lag12_chi4_uniform_eps0.1", 0.1, 4), ("esc_v4_lag12_chi4_uniform_eps0.2", 0.1, 4)]
    out = json.load(open(OUT_JSON)).get("natural_plateau", {}) if os.path.exists(OUT_JSON) else {}
    for tag, s2, chi in tags:
        if tag in out:
            continue
        if not os.path.exists(os.path.join(CACHE, tag + ".npz")):
            continue
        r = run_cached(tag, None, chi, 5, 0)
        proc = {"V": 4, "modes": [(1, 0.5, 1, 1), (2, s2, 1, 2)]}
        i = pick_plateau(r, frac1=0.97, max2=0.4)
        if i is None:
            out[tag] = dict(separate_plateau=False, m_at_lag1_97pct=r["m"][int(np.argmax(r["m"][:, 0] >= 0.97 * r["m"][-1, 0]))].tolist())
            continue
        pa = plateau_analysis(r, proc, chi, 5, i_star=i)
        hz = 3 * max(pa["t_half"]["full"], 30.0)
        ad = adiabatic_slice(r, proc, chi, 5, i, horizon=hz, stiff_factor=5.0)
        ch = pair_charge_drift(r, proc, chi, 5, i, hz)
        ps = path_slice_test(r, proc, chi, 5, i, horizon=hz)
        try:
            ep = effective_polynomial(r, proc, chi, 5, i)
        except Exception as e:  # noqa: BLE001
            ep = dict(error=repr(e))
        pa.pop("bond_terms")
        out[tag] = dict(s2=s2, chi=chi, plateau=pa, adiabatic=ad, pair_charge=ch, effective_polynomial=ep,
                        path_slices={k: v for k, v in ps.items() if isinstance(v, dict)})
        log("natural", tag, "t_half full", pa["t_half"]["full"], "2f", pa["t_half"]["R2_theory"], "slice",
            pa["t_half"]["R1_slice"], "adiabatic", ad["t_half"], "err adiab", ad["max_err_over_m_final"])
        save("natural_plateau", out)
    save("natural_plateau", out)
    return out



def exp_sgd_natural():
    """SGD (batch 512, same lr) vs exact GD for natural escapes from the small init: the whole SGD-noise contribution."""
    out = {}
    for name, e, tau_max in (("v2_lag1", 0.1, 3000), ("v2_lag2", 0.2, 2200), ("v4_lag12", 0.3, 700), ("v2_lag2", 0.1, 16000)):
        proc, chi, n = PROCS[name]
        V = proc["V"]
        gd = run_cached(f"esc_{name}_uniform_eps{e}", proc, chi, n, e, "uniform", tau_max=4e5)
        rows = []
        for seed in range(2):
            r = run_cached(f"sgd_{name}_uniform_eps{e}_s{seed}", proc, chi, n, e, "uniform", sgd=True, seed=0,
                           tau_max=tau_max, keep_theta=False, key=seed) if False else None
            Pw = process_probs(proc, n)
            Pm = prefix_marginals(Pw, V, n)
            p0 = init_params(jax.random.PRNGKey(0), V, chi, V, e, "uniform")
            modes = [(m[0], m[2], m[3]) for m in proc["modes"]]
            rs = trajectory_adaptive(p0, Pm, n, V, modes, 0.1, tau_max, sgd=Pw, key=seed + 1, keep_theta=False)
            rows.append(dict(seed=seed, t_half=[crossing(rs["tau"], rs["m"][:, k], 0.5 * gd["m"][-1, k]) for k in range(len(modes))],
                             m_end=rs["m"][-1].tolist()))
            log("sgd", name, e, rows[-1])
        out[f"{name}_eps{e}"] = dict(t_half_gd=[t_half(gd, k) for k in range(gd["m"].shape[1])], sgd=rows)
    save("sgd_natural", out)
    return out



def strength_defs(proc, lag, phiS, psiS, n=None):
    """Three data-side definitions of a lag-`lag` mode's strength (patterns +-1, uniform marginals => unit variance):
    joint   = E[phi(x_{t+1-lag}) psi(x_{t+1})]                      (raw joint covariance; includes indirect paths)
    cond    = the planted kernel coefficient(s) on (lag, phi, psi)  (conditional deviation)
    partial = corr(psi(x_{t+1}) - E[psi | x_{t+2-lag..t}], phi(x_{t+1-lag}) - E[phi | x_{t+2-lag..t}])  (whitened)."""
    V = proc["V"]
    ntok = lag + 1
    Pw = process_probs(proc, ntok - 1).reshape((V,) * ntok)
    phi, psi = walsh(phiS, V), walsh(psiS, V)
    joint = float(np.einsum("...", Pw * phi.reshape((V,) + (1,) * (ntok - 1)) * psi.reshape((1,) * (ntok - 1) + (V,))).sum())
    mid_axes = tuple(range(1, ntok - 1))
    Pmid = Pw.sum(axis=(0, ntok - 1), keepdims=True)  # P(mid)
    Epsi = (Pw * psi.reshape((1,) * (ntok - 1) + (V,))).sum(axis=(0, ntok - 1), keepdims=True) / Pmid
    Ephi = (Pw * phi.reshape((V,) + (1,) * (ntok - 1))).sum(axis=(0, ntok - 1), keepdims=True) / Pmid
    rpsi = psi.reshape((1,) * (ntok - 1) + (V,)) - Epsi
    rphi = phi.reshape((V,) + (1,) * (ntok - 1)) - Ephi
    cov = float((Pw * rpsi * rphi).sum())
    vpsi = float((Pw * rpsi ** 2).sum()); vphi = float((Pw * rphi ** 2).sum())
    cond = 0.0
    ms = proc["modes"] if "modes" in proc else []
    for lg, s, pS, qS in ms:
        if lg == lag and np.allclose(walsh(pS, V), phi) and np.allclose(walsh(qS, V), psi):
            cond += s
    if "mix" in proc:
        cond = sum(w * sum(s for lg, s, pS, qS in m if lg == lag and np.allclose(walsh(pS, V), phi)
                           and np.allclose(walsh(qS, V), psi)) for w, m in proc["mix"])
    return dict(joint=joint, cond=cond, partial=cov / np.sqrt(vpsi * vphi), partial_cov=cov)


def effective_polynomial(r, proc, chi, n, i_star, k2=1, stiff_factor=5.0, half_width=None, ngrid=9):
    """Taylor coefficients (to 4th order, by least squares on a grid) of the frozen-rest slice loss L(a,b) and of the
    adiabatic effective loss L_eff(a,b) = min_z L(theta* + a d1 + b d2 + Z z) (stiff directions Z slaved), both about
    the mode zero (a_s, b_s). Shows how slaving renormalises kappa, Phi and the pure-factor curvatures."""
    V = proc["V"]
    modes = [tuple(x) for x in r["modes"]]
    Pm = prefix_marginals(process_probs(proc, n), V, n)
    like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
    p = unflat(r["theta"][i_star], like)
    ms, g, H, P = softest_modes(p, Pm, n, k=1)
    sl = block_slices(like)
    u0 = ms[0]["vec"]
    ab = []
    for b in ("A", "B"):
        d = np.zeros_like(u0); d[sl[b]] = u0[sl[b]]; ab.append(d / np.linalg.norm(d))
    S = np.stack(ab, 1)
    Ps = np.eye(len(u0)) - S @ np.linalg.pinv(S)
    w, U = np.linalg.eigh(Ps @ P @ H @ P @ Ps)
    Z = jnp.asarray(U[:, w > stiff_factor * abs(ms[0]["eig"])])
    v0 = jnp.asarray(flat(p)); Sj = jnp.asarray(S)
    Lz = jax.jit(lambda x, z: pop_loss(unflat_j(v0 + Sj @ x + Z @ z, like), Pm, n))
    mfun = jax.jit(lambda x: jnp.stack(mode_amplitudes(unflat_j(v0 + Sj @ x, like), Pm, n, V, modes))[k2])
    gz = jax.jit(jax.grad(Lz, argnums=1)); Hz = jax.jit(jax.hessian(Lz, argnums=1))
    cm = taylor2(lambda x, y: mfun(jnp.stack([x, y])), order=2)
    a_s, b_s = -cm[0, 1] / cm[1, 1], -cm[1, 0] / cm[1, 1]
    hw = half_width or 1.5 * max(abs(a_s), abs(b_s))
    grid = np.linspace(-hw, hw, ngrid)
    rows, Lfz, Lef = [], [], []
    z = jnp.zeros(Z.shape[1])
    for x in grid:
        for y in grid:
            xy = jnp.asarray([a_s + x, b_s + y])
            Lfz.append(float(Lz(xy, jnp.zeros(Z.shape[1]))))
            zz = z
            for _ in range(6):
                zz = zz - jnp.linalg.solve(Hz(xy, zz) + 1e-10 * jnp.eye(zz.shape[0]), gz(xy, zz))
            Lef.append(float(Lz(xy, zz)))
            rows.append((x, y))
    X = np.array(rows)
    terms = [(i, j) for i in range(5) for j in range(5) if i + j <= 4]
    M_ = np.stack([X[:, 0] ** i * X[:, 1] ** j for i, j in terms], 1)
    out = {}
    for name, Lv in (("frozen", np.array(Lfz)), ("adiabatic", np.array(Lef))):
        c, *_ = np.linalg.lstsq(M_, Lv - Lv.mean(), rcond=None)
        C = dict(zip(terms, c))
        kap = -C[(1, 1)]
        out[name] = dict(kappa=kap, Phi=2 * C[(2, 2)], h_a=2 * C[(2, 0)], h_b=2 * C[(0, 2)], g_a=C[(1, 0)], g_b=C[(0, 1)],
                         cubic_a2b=C[(2, 1)], cubic_ab2=C[(1, 2)], a3=C[(3, 0)], b3=C[(0, 3)],
                         rate_softest_2x2=float(-np.linalg.eigvalsh(np.array([[2 * C[(2, 0)], C[(1, 1)]], [C[(1, 1)], 2 * C[(0, 2)]]]))[0]))
    out.update(mode_zero=dict(a_s=float(a_s), b_s=float(b_s)), mu=float(cm[1, 1]), n_stiff=int(Z.shape[1]), half_width=float(hw))
    return out


def integrate_poly(Lpoly, x0, tau_max, n_out=2000):
    """Gradient flow x' = -grad Lpoly(x) of a reduced polynomial loss (jax function), scipy LSODA."""
    from scipy.integrate import solve_ivp
    g = jax.jit(jax.grad(Lpoly))
    ts = np.linspace(0, tau_max, n_out + 1)
    sol = solve_ivp(lambda t, x: -np.asarray(g(jnp.asarray(x))), (0, tau_max), np.asarray(x0, np.float64), t_eval=ts,
                    rtol=1e-10, atol=1e-14, method="LSODA")
    return ts, sol.y.T


def competition_pred(kappas, Phis, mus, n, lag, h, rho, others, a0, b0, tau_max):
    """Shared-factor chain model for K regime-A channels on one backbone: P_k = h a_k eta_k c_k b_k, shared h and rho;
    L = (1/n) sum_t sum_k [-sigma_k rho^(t-lag) P_k + Phi_k/2 rho^(2(t-lag)) P_k^2] (no cross-Fisher: F_12 = 0 measured).
    others[k] = (eta_k, c_k). Returns tau and per-channel amplitudes mu_k mean_t rho^(t-lag) P_k / big_k."""
    K = len(kappas)
    npos = n - lag + 1
    ks = jnp.arange(npos)
    big = [h * others[k][0] * others[k][1] for k in range(K)]
    sig = [kappas[k] / big[k] * n / npos for k in range(K)]
    Ph = [Phis[k] / big[k] ** 2 * n / npos for k in range(K)]

    def L(x):
        hh, rr = x[0], x[1]
        tot = 0.0
        for k in range(K):
            a, e, c, b = x[2 + 4 * k: 6 + 4 * k]
            P = hh * a * e * c * b
            rk = rr ** ks
            tot = tot + jnp.sum(-sig[k] * rk * P + 0.5 * Ph[k] * rk ** 2 * P ** 2) / n
        return tot
    x0 = [h, rho]
    for k in range(K):
        x0 += [a0, others[k][0], others[k][1], b0]
    ts, X = integrate_poly(L, x0, tau_max)
    amps = []
    for k in range(K):
        P = X[:, 0] * np.prod(X[:, 2 + 4 * k: 6 + 4 * k], 1)
        amps.append(mus[k] / big[k] * P * np.mean(X[:, 1:2] ** np.arange(npos)[None, :], 1))
    return ts, np.array(amps).T, X


def regimeB_seed_check():
    """Small-init escapes vs the balanced N-factor law t* = x0^-(N-2) / ((N-2) kappa_N): kappa_N from the exact loss
    along aligned unit factor directions at theta = 0; the effective seed x0 implied by the measured t_half is compared
    with eps and with the init factor norms."""
    out = {}
    for name, N, small in (("v2_lag1", 4, ["h", "w", "e", "b"]), ("v2_lag2", 5, ["h", "w", "e", "c", "b"])):
        proc, chi, n = PROCS[name]
        V = proc["V"]
        Pm = prefix_marginals(process_probs(proc, n), V, n)
        lag = proc["modes"][0][0]
        like = {"A": np.zeros((chi, V, chi)), "B": np.zeros((chi, V)), "emb": np.zeros((V, V - 1)), "h0": np.zeros(chi)}
        psi = walsh(1, V); phi = walsh(1, V)
        Bv = np.zeros((chi, V)); Bv[lag] = psi
        Ev = np.zeros((V, V - 1)); Ev[:, 0] = phi
        dirs = dict(h=unit_dir(like, "h0", (0,)), w=unit_dir(like, "A", (0, 1, 1)), e=unit_dir(like, "emb", vec=Ev),
                    c=unit_dir(like, "A", (1, 0, 2)) if chi > 2 else None, b=unit_dir(like, "B", vec=Bv))
        p0 = {k: jnp.asarray(v) for k, v in like.items()}
        Lf, _ = slice_functions(p0, Pm, n, V, [dirs[k] for k in small], [])
        kN = -mixed_derivative(Lf, N)
        rows = []
        for e in EPS:
            fn = os.path.join(CACHE, f"esc_{name}_uniform_eps{e}.npz")
            if not os.path.exists(fn):
                continue
            r = run_cached(f"esc_{name}_uniform_eps{e}", None, chi, n, e)
            th = t_half(r, 0)
            x0 = (1.0 / ((N - 2) * kN * th)) ** (1.0 / (N - 2))
            pi = init_params(jax.random.PRNGKey(0), V, chi, V, e, "uniform")
            norms = {k: float(jnp.linalg.norm(v)) for k, v in pi.items()}
            rows.append(dict(eps=e, t_half=th, x0_implied=x0, x0_over_eps=x0 / e, init_norms=norms,
                             geo_mean_norm_over_eps=float(np.prod([norms[k] for k in ("h0", "A", "emb", "B")]) ** 0.25 / e)))
        out[name] = dict(N=N, kappa_N=kN, rows=rows)
        log("regimeB seed", name, kN, [(x["eps"], round(x["x0_over_eps"], 3)) for x in rows])
    save("regimeB_seed_check", out)
    return out



def exp_natural_effpoly():
    """Closed-form corrected equation at each natural plateau: two-factor ODE about the mode zero with coefficients of
    the adiabatic effective loss (stiff background slaved), vs the frozen-rest coefficients; seeds from theta*."""
    d = json.load(open(OUT_JSON))
    nat = d.get("natural_plateau", {})
    for tag, v in nat.items():
        if not v.get("plateau") or "corrected_closed_form" in v:
            continue
        chi = v.get("chi", 3)
        r = run_cached(tag, None, chi, 5, 0)
        proc = {"V": 4, "modes": [(1, 0.5, 1, 1), (2, v["s2"], 1, 2)]}
        i = int(np.argmin(np.abs(r["tau"] - v["plateau"]["tau_star"])))
        ep = effective_polynomial(r, proc, chi, 5, i)
        tau0 = r["tau"][i]
        hz = 3 * max(v["plateau"]["t_half"]["full"], 30.0)
        sel = (r["tau"] >= tau0) & (r["tau"] <= tau0 + hz)
        tf, mfull = r["tau"][sel] - tau0, r["m"][sel, 1]
        mfin = r["m"][-1, 1]
        lev = mfull[0] + 0.5 * (mfin - mfull[0])
        mu, a_s, b_s = ep["mu"], ep["mode_zero"]["a_s"], ep["mode_zero"]["b_s"]
        m_bg = mfull[0] - mu * a_s * b_s
        res = {}
        for name in ("frozen", "adiabatic"):
            c = ep[name]
            for terms in ("2factor", "quartic_fit"):
                def L(x, c=c, terms=terms):
                    a, b = x[0], x[1]
                    val = -c["kappa"] * a * b + 0.5 * c["Phi"] * a * a * b * b
                    if terms != "2factor":
                        val += (0.5 * c["h_a"] * a * a + 0.5 * c["h_b"] * b * b + c["cubic_a2b"] * a * a * b + c["cubic_ab2"] * a * b * b
                                + c["a3"] * a ** 3 + c["b3"] * b ** 3 + c["g_a"] * a + c["g_b"] * b)
                    return val
                ts, X = integrate_poly(L, [-a_s, -b_s], hz)
                mr = m_bg + mu * X[:, 0] * X[:, 1]
                res[f"{name}_{terms}"] = dict(t_half=crossing(ts, mr, lev),
                                              max_err_over_m_final=float(np.max(np.abs(np.interp(tf, ts, mr) - mfull)) / abs(mfin)))
        v["effective_polynomial"] = ep
        v["corrected_closed_form"] = dict(t_half_full=crossing(tf, mfull, lev), **res)
        log("effpoly", tag, v["corrected_closed_form"])
        d = json.load(open(OUT_JSON)); d["natural_plateau"][tag] = v
        json.dump(d, open(OUT_JSON, "w"), indent=1, default=float)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify":
        cmd_verify()
    elif cmd == "pool":
        which = sys.argv[2]
        jobs = {"escape": escape_jobs, "scale": scale_jobs, "escape2": escape_jobs2}[which]()
        run_pool(jobs, workers=int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    elif cmd == "analyse_escape":
        res = analyse_escape()
        for k, v in res.items():
            print(k, {kk: (np.round(vv, 3).tolist() if isinstance(vv, list) else round(vv, 3)) for kk, vv in v.items() if kk != "rows"})
            for x in v["rows"]:
                print("    eps", x["eps"], "t_half", np.round(x["t_half"], 1), "m", np.round(x["m_final"], 3), "bayes",
                      np.round(x["bayes_m"], 3), "L-Lb %.2e" % (x["loss"] - x["bayes_loss"]), "tau_end", round(x["tau_end"]))
        save("escape", res)
    else:
        {"canonical": exp_canonical, "canonical2": exp_canonical2, "competition": exp_competition, "natural": exp_natural,
         "sgd_natural": exp_sgd_natural, "regimeB_seed": regimeB_seed_check, "natural_effpoly": exp_natural_effpoly}[cmd]()
