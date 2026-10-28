"""Realizable-teacher study (2026-10-27): does the slow late tail survive when the target is EXACTLY representable?
Exact rung: V = 4, window n = 8, leaf dim d = 4, exact population CE, exact full-batch GD (ladder_runs r3_L9_<law>_c<chi>_gd_eps<e>_D4).

python report3/realiz.py build                  teachers -> report3/data/_dyn/ladder/enum/RZ<fam><chi>.npz (law P + teacher params)
python report3/realiz.py warm LAW SIGMA [U]     warm start: min-norm-gauged teacher + relative Gaussian noise sigma (U: untied copy)
python report3/realiz.py analyse RUN            exact KL per checkpoint (f64); for chi_S = chi_T: polish the endpoint to the optimum,
                                                full Hessian there (null count vs the symmetry count), and the zero-fit quadratic
                                                forecast KL(t0 + k) = 1/2 sum_i lam_i (delta_i (1 - eta lam_i)^k)^2 from checkpoints t0
                                                -> report3/data/realiz/<RUN>.json

Teacher families (tied uniform MPS LMs of the student's own architecture; window law P(x0..x8) = u(x0) prod_t p_T(x_{t+1} | x_<=t), u
uniform, so a student with chi_S >= chi_T reaches KL = 0):
  G<chi>  generic: random Gaussian per-symbol transfer matrices M_x, rescaled to zero mean log-growth; readout scale set for a mean
          conditional entropy of 1.5 bits.
  W<chi>  broad-weak: a constant channel plus chi-1 leaky modes, s_k <- r_k s_k + c_k(x) with r_k geometric 0.9 .. 0.3, logits
          B_0 + w sum_k s_k u_k; w set so that the context is worth ~0.3 bits in total (weak, spread over lags).
Exact symmetries of the student at d = V: GL(chi) on the state bond (chi^2), the softmax shift B -> B + b 1^T (chi), the affine leaf
gauge (d(d-1) = 12). Untied: (n+1) chi^2 ... counted numerically from the Hessian only.
"""
import json
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
if os.environ.get("RZ_CORE"):
    os.sched_setaffinity(0, {int(os.environ["RZ_CORE"])})
if os.environ.get("RZ_GPU") != "1":
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

ENUM = os.path.join(HERE, "data", "_dyn", "ladder", "enum")
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "data", "realiz")
V, N, D = 4, 8, 4
KEYS = ("A", "B", "emb", "h0")
LN2 = np.log(2)


# ------------------------------------------------------------------------------------------------------------ exact window laws
def leaves(emb):
    return np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)


def cond_logp(p, n=N):
    """log p(x_{t+1} | x_0..x_t) for all V^n prefixes x_0..x_{n-1}: [V^n, n, V] (oldest symbol most significant), f64, tied or untied."""
    untied = p["A"].ndim == 4
    h = np.asarray(p["h0"], np.float64)[None]
    lg = np.zeros(1)
    out = []
    for t in range(n):
        A, B, E = (p["A"][t], p["B"][t], p["emb"][t]) if untied else (p["A"], p["B"], p["emb"])
        Mx = np.einsum("xj,ijk->xik", leaves(np.asarray(E, np.float64)), np.asarray(A, np.float64))  # [V, chi, chi]
        v = np.einsum("pi,xik->pxk", h, Mx).reshape(-1, h.shape[1])
        nv = np.linalg.norm(v, axis=1) + 1e-300
        h, lg = v / nv[:, None], np.repeat(lg, V) + np.log(nv)
        z = (h @ np.asarray(B, np.float64)) * np.exp(np.clip(lg, -60, 60))[:, None]
        z = z - z.max(1, keepdims=True)
        out.append(z - np.log(np.exp(z).sum(1, keepdims=True)))  # [V^(t+1), V]
    # expand every position to the full V^n prefixes
    full = np.empty((V ** n, n, V))
    for t in range(n):
        full[:, t] = np.repeat(out[t], V ** (n - 1 - t), axis=0)
    return full


def window_law(p, n=N):
    lp = cond_logp(p, n)  # [V^n, n, V]
    X = np.array(np.unravel_index(np.arange(V ** n), (V,) * n)).T
    lpre = np.log(1.0 / V) + sum(lp[np.arange(V ** n), t, X[:, t + 1]] for t in range(n - 1))
    logP = lpre[:, None] + lp[:, n - 1]
    return np.exp(logP).reshape(-1)  # [V^(n+1)]


def law_stats(P, n=N):
    """entropy of x_{t+1} | x_<=t per position, and the value of context beyond the last k symbols at the last position (bits)."""
    Pw = P.reshape((V,) * (n + 1))
    H = []
    for t in range(n):
        m = Pw.sum(axis=tuple(range(t + 2, n + 1))).reshape(-1, V)  # law of (x_0..x_t, x_{t+1})
        pc = m / m.sum(1, keepdims=True)
        H.append(float(-(m * np.log2(np.where(pc > 0, pc, 1))).sum()))
    beyond = []
    for k in range(1, n + 1):
        m = Pw.sum(axis=tuple(range(0, n - k))).reshape(-1, V)  # law of (x_{n-k}..x_{n-1}, x_n)
        pc = m / m.sum(1, keepdims=True)
        Hk = float(-(m * np.log2(np.where(pc > 0, pc, 1))).sum())
        beyond.append(Hk - H[-1])
    m = Pw.sum(axis=tuple(range(0, n))).reshape(-1)
    Hm = float(-(m * np.log2(np.where(m > 0, m, 1))).sum())
    return dict(H_pos=H, H_mean=float(np.mean(H)), beyond=beyond, ctx=Hm - H[-1])


# ------------------------------------------------------------------------------------------------------------ teachers
def from_transfers(Mx, B, h0, emb):
    """Solve the core A[i, j, k] from per-symbol transfers M_x = sum_j leaf_j(x) A[:, j, :] (d = V: leaves invertible)."""
    Li = np.linalg.inv(leaves(emb))  # [d, V]
    A = np.einsum("jx,xik->ijk", Li, Mx)
    return dict(A=A, B=B, emb=emb, h0=h0)


def simplex_emb():
    E = np.eye(V) - 1.0 / V
    U, S, Vt = np.linalg.svd(E)
    e = U[:, :V - 1] * S[:V - 1]
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def tune_scale(make, target, lo=1e-3, hi=1e3, it=50, key="H_mean"):
    """bisection (log scale) on a readout scale s so that law_stats(window_law(make(s)))[key] hits target (decreasing in s)."""
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        st = law_stats(window_law(make(mid)))
        if st[key] > target:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def teacher_G(chi, seed):
    rng = np.random.default_rng(1000 + chi + seed)
    Mx = rng.standard_normal((V, chi, chi)) / np.sqrt(chi)
    h0 = rng.standard_normal(chi)
    h0 /= np.linalg.norm(h0)
    # zero mean log-growth of the state under uniform inputs
    h, g = np.tile(h0, (4096, 1)), 0.0
    for t in range(200):
        x = rng.integers(V, size=4096)
        h = np.einsum("pi,pik->pk", h, Mx[x])
        nv = np.linalg.norm(h, axis=1)
        if t >= 20:
            g += np.mean(np.log(nv))
        h /= nv[:, None]
    Mx = Mx * np.exp(-g / 180)
    B0 = rng.standard_normal((chi, V))
    emb = simplex_emb()
    s = tune_scale(lambda s: from_transfers(Mx, B0 * s, h0, emb), 1.5)
    return from_transfers(Mx, B0 * s, h0, emb)


def teacher_W(chi, seed, ctx_bits=0.3):
    rng = np.random.default_rng(2000 + chi + seed)
    K = chi - 1
    r = np.geomspace(0.9, 0.3, K) if K > 1 else np.array([0.6])
    c = rng.standard_normal((V, K))
    c -= c.mean(0)
    c /= np.linalg.norm(c, axis=0, keepdims=True) / np.sqrt(V)
    Mx = np.zeros((V, chi, chi))
    Mx[:, 0, 0] = 1.0
    Mx[:, 0, 1:] = c
    Mx[:, np.arange(1, chi), np.arange(1, chi)] = r
    u = rng.standard_normal((K, V))
    u -= u.mean(1, keepdims=True)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    b0 = rng.standard_normal(V) * 0.8
    h0 = np.zeros(chi)
    h0[0] = 1.0
    emb = simplex_emb()

    def make(w):
        B = np.concatenate([b0[None], w * u], 0)
        return from_transfers(Mx, B, h0, emb)

    # w such that the whole context is worth ctx_bits at the last position: H(x_8) - H(x_8 | x_0..x_7)
    lo, hi = 1e-3, 1e2
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        if law_stats(window_law(make(mid)))["ctx"] < ctx_bits:
            lo = mid
        else:
            hi = mid
    return make(np.sqrt(lo * hi))


def build():
    os.makedirs(ENUM, exist_ok=True)
    rows = {}
    for fam, f in (("G", teacher_G), ("W", teacher_W)):
        for chi in ((4, 8, 16) if fam == "G" else (4, 8, 16, 32)):
            p = f(chi, 0)
            P = window_law(p)
            st = law_stats(P)
            name = f"RZ{fam}{chi}"
            np.savez(os.path.join(ENUM, name + ".npz"), P=P, V=V, space=-1, src=f"realiz:{name}", **{"T_" + k: p[k] for k in KEYS})
            rows[name] = st
            print(name, "ctx %.3f" % st["ctx"], "H_pos", " ".join("%.3f" % h for h in st["H_pos"]), "| beyond-k", " ".join("%.3f" % b for b in st["beyond"]),
                  flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "teachers.json"), "w"), indent=1)


def teacher_params(law):
    z = np.load(os.path.join(ENUM, law + ".npz"))
    return {k: np.asarray(z["T_" + k], np.float64) for k in KEYS}


def warm(law, sigma, untied=False, seed=0):
    import jax
    jax.config.update("jax_enable_x64", True)
    import gauge
    p = teacher_params(law)
    q, info = gauge.min_norm_chain({k: jax.numpy.asarray(v) for k, v in p.items()}, affine=True)
    print(law, "gauge norm %.3f -> %.3f" % (info["norm_trained"], info["norm_min"]), flush=True)
    q = {k: np.asarray(v, np.float64) for k, v in q.items()}
    assert np.allclose(window_law(q), window_law(p), atol=1e-10), "gauge fix changed the law"
    if untied:
        q = {"A": np.repeat(q["A"][None], N, 0), "B": np.repeat(q["B"][None], N, 0), "emb": np.repeat(q["emb"][None], N, 0), "h0": q["h0"]}
    rng = np.random.default_rng(seed)
    q = {k: v + float(sigma) * np.linalg.norm(v) / np.sqrt(v.size) * rng.standard_normal(v.shape) for k, v in q.items()}
    fn = os.path.join(ENUM, f"{law}_warm{sigma}{'_U' if untied else ''}_s{seed}.npz")
    np.savez(fn, **{str(i): q[k].astype(np.float32) for i, k in enumerate(KEYS)})
    print(fn, "KL0 %.3e bits" % kl_bits(q, window_law(p)), flush=True)


# ------------------------------------------------------------------------------------------------------------ analysis
def kl_bits(p, P):
    """mean over positions of KL(law || model) per position, bits (exact)."""
    lp = cond_logp(p)
    Pw = P.reshape((V,) * (N + 1))
    tot = 0.0
    for t in range(N):
        m = Pw.sum(axis=tuple(range(t + 2, N + 1))).reshape(-1, V)
        pc = m / m.sum(1, keepdims=True)
        q = lp[:: V ** (N - 1 - t), t]  # [V^(t+1), V]
        tot += float((m * (np.log(np.where(pc > 0, pc, 1)) - q)).sum())
    return tot / N / LN2


def jax_pop_loss(P, untied):
    import jax
    import jax.numpy as jnp
    Pw = P.reshape((V,) * (N + 1))
    Pm = [jnp.asarray(Pw.sum(axis=tuple(range(t + 2, N + 1))).reshape(-1, V)) for t in range(N)]

    def f(p):
        h, lg, tot = p["h0"][None], jnp.zeros(1), 0.0
        for t in range(N):
            A, B, E = (p["A"][t], p["B"][t], p["emb"][t]) if untied else (p["A"], p["B"], p["emb"])
            L = jnp.concatenate([jnp.ones((V, 1)), E], 1)
            v = jnp.einsum("pi,xj,ijk->pxk", h, L, A).reshape(-1, h.shape[-1])
            nv = jnp.linalg.norm(v, axis=-1) + 1e-300
            h, lg = v / nv[:, None], jnp.repeat(lg, V) + jnp.log(nv)
            z = (h @ B) * jnp.exp(lg)[:, None]
            tot = tot - jnp.sum(Pm[t] * jax.nn.log_softmax(z, -1))
        return tot / N
    return f


def gauge_act(q, X, untied):
    """apply the exact symmetries to params q: bond maps G_b (tied: one; untied: h0 bond + one per position), affine leaf maps
    L_t = [[1, b_t], [0, W_t]] (leaf' = leaf L), softmax shifts B_t + beta_t 1^T. X = dict(G [nb, chi, chi], W [nt, d-1, d-1],
    b [nt, d-1], beta [nt, chi]) as offsets from the identity."""
    import jax.numpy as jnp
    chi = q["h0"].shape[0]
    G = jnp.eye(chi) + X["G"]
    Gi = jnp.linalg.inv(G)
    Wm = jnp.eye(D - 1) + X["W"]
    nt = X["W"].shape[0]
    L = jnp.zeros((nt, D, D)).at[:, 0, 0].set(1.0).at[:, 0, 1:].set(X["b"]).at[:, 1:, 1:].set(Wm)
    Li = jnp.linalg.inv(L)
    if not untied:
        A = jnp.einsum("ab,bjc,cd->ajd", Gi[0], jnp.einsum("jk,akc->ajc", Li[0], q["A"]), G[0])
        emb = X["b"][0] + q["emb"] @ Wm[0]
        return dict(A=A, B=Gi[0] @ q["B"] + X["beta"][0][:, None], emb=emb, h0=q["h0"] @ G[0])
    A = jnp.einsum("tab,tbjc,tcd->tajd", Gi[:-1], jnp.einsum("tjk,takc->tajc", Li, q["A"]), G[1:])
    emb = X["b"][:, None, :] + jnp.einsum("txj,tjk->txk", q["emb"], Wm)
    return dict(A=A, B=jnp.einsum("tab,tbv->tav", Gi[1:], q["B"]) + X["beta"][:, :, None], emb=emb, h0=q["h0"] @ G[0])


def raw_states(q, untied, bmax=5):
    """unnormalised states h_b = h0 M_{x_1} ... M_{x_b} for all prefixes, per bond b = 0..bmax: list of [V^b, chi]."""
    h, out = np.asarray(q["h0"], np.float64)[None], [np.asarray(q["h0"], np.float64)[None]]
    for t in range(bmax):
        A, E = (q["A"][t], q["emb"][t]) if untied else (q["A"], q["emb"])
        Mx = np.einsum("xj,ijk->xik", leaves(np.asarray(E, np.float64)), np.asarray(A, np.float64))
        h = np.einsum("pi,xik->pxk", h, Mx).reshape(-1, h.shape[1])
        out.append(h)
    return out


def nearest_on_orbit(qstar, q, untied):
    """symmetry transform g minimising |g.qstar - q|^2 -> g.qstar. Initialised by regressing the student's raw states on the
    teacher's (equivalent realizations: h_S = h_T G per bond), the affine leaf map solved exactly, the softmax shift from the readout
    residual; then refined by L-BFGS."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    from scipy.optimize import minimize
    chi = q["h0"].shape[0]
    nt = N if untied else 1
    ST, SS = raw_states(qstar, untied), raw_states(q, untied)
    if untied:
        G = np.stack([np.linalg.lstsq(ST[b], SS[b], rcond=None)[0] if b <= 5 else np.eye(chi) for b in range(N + 1)])
    else:
        G = np.linalg.lstsq(np.concatenate(ST), np.concatenate(SS), rcond=None)[0][None]
    W, b, beta = np.zeros((nt, D - 1, D - 1)), np.zeros((nt, D - 1)), np.zeros((nt, chi))
    for t in range(nt):
        eT, eS = (qstar["emb"][t], q["emb"][t]) if untied else (qstar["emb"], q["emb"])
        sol = np.linalg.solve(leaves(np.asarray(eT, np.float64)), np.asarray(eS, np.float64))  # [1, e_T] [b; W] = e_S
        b[t], W[t] = sol[0], sol[1:] - np.eye(D - 1)
        Gt = G[t + 1] if untied else G[0]
        BT, BS = (qstar["B"][t], q["B"][t]) if untied else (qstar["B"], q["B"])
        try:
            beta[t] = (BS - np.linalg.solve(Gt, BT)).mean(1)
        except np.linalg.LinAlgError:
            pass
    X0 = dict(G=jnp.asarray(G - np.eye(chi)), W=jnp.asarray(W), b=jnp.asarray(b), beta=jnp.asarray(beta))
    v0, unr = ravel_pytree(X0)
    qa = {k: jnp.asarray(v) for k, v in q.items()}
    f = jax.jit(jax.value_and_grad(lambda v: sum(jnp.sum((a - qa[k]) ** 2) for k, a in gauge_act(qstar, unr(v), untied).items())))
    r = minimize(lambda v: tuple(np.asarray(t, np.float64) for t in f(jnp.asarray(v))), np.asarray(v0), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=5000, gtol=1e-12, ftol=1e-15))
    return {k: np.asarray(v) for k, v in gauge_act(qstar, unr(jnp.asarray(r.x)), untied).items()}, float(r.fun)


def hessian(fv, x, chunk=256):
    import jax
    import jax.numpy as jnp
    g = jax.grad(fv)
    hvp = jax.jit(jax.vmap(lambda u: jax.jvp(g, (x,), (u,))[1]))
    I = jnp.eye(x.size)
    H = np.concatenate([np.asarray(hvp(I[i:i + chunk])) for i in range(0, x.size, chunk)])
    return 0.5 * (H + H.T)


def analyse(run):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    cfg = json.load(open(os.path.join(RESULTS, run, "result.json")))["cfg"]
    law = os.path.basename(cfg["enum_dist"])[:-4]
    P = np.load(cfg["enum_dist"])["P"].astype(np.float64)
    P /= P.sum()
    untied = cfg["model"] == "mpslm_untied"
    st = sorted(int(f[5:-4]) for f in os.listdir(os.path.join(RESULTS, run)) if f.startswith("ckpt_"))
    load = lambda s: (lambda z: {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)})(
        np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz")))
    kl = [kl_bits(load(s), P) for s in st]
    res = dict(run=run, law=law, untied=untied, chi=cfg["chi"], steps=st, kl=kl, lr=cfg["lr"])
    print(run, "KL bits:", " ".join("%d:%.2e" % (s, k) for s, k in zip(st, kl) if s in st[::max(1, len(st) // 10)] + [st[-1]]), flush=True)
    chiT = teacher_params(law)["A"].shape[0]
    if cfg["chi"] == chiT:
        f = jax_pop_loss(P, untied)
        x0, unr = ravel_pytree({k: jnp.asarray(v) for k, v in load(st[-1]).items()})
        fv = lambda x: f(unr(x))
        g = jax.jit(jax.grad(fv))
        # the optimum set = the symmetry orbit of the teacher (exact optimum; isolated iff the null count equals the symmetry count)
        qT = teacher_params(law)
        if untied:
            qT = {"A": np.repeat(qT["A"][None], N, 0), "B": np.repeat(qT["B"][None], N, 0), "emb": np.repeat(qT["emb"][None], N, 0),
                  "h0": qT["h0"]}
        qstar = qT
        x = ravel_pytree({k: jnp.asarray(v) for k, v in qstar.items()})[0]
        w, U = np.linalg.eigh(hessian(fv, x))
        thr = 1e-7 * w.max()
        null = int((np.abs(w) < thr).sum())
        chi = chiT
        sym = (N + 1) * chi ** 2 + N * chi + N * D * (D - 1) if untied else chi ** 2 + chi + D * (D - 1)
        aw = np.sort(np.abs(w))
        res["abs_eig_low"] = aw[:sym + 60].tolist()
        print("   |eig| sorted around the symmetry count:", " ".join("%.1e" % v for v in aw[max(0, sym - 3):sym + 40:3]), flush=True)
        res.update(kl_star=kl_bits(qstar, P), grad_star=float(np.linalg.norm(np.asarray(g(x)))), n_params=int(x.size), null=null,
                   sym_count=sym, n_neg=int((w < -thr).sum()), lam=w[w > thr].tolist())
        print("   optimum KL %.2e |g| %.1e  P %d  null %d (symmetries %d)  neg %d  lam+ min %.3e max %.3e  (2/eta %.0f)" % (
            res["kl_star"], res["grad_star"], x.size, null, sym, res["n_neg"], w[w > thr].min(), w.max(), 2 / cfg["lr"]), flush=True)
        # zero-fit quadratic forecast from checkpoints t0: nearest optimum on the symmetry orbit of qstar, Hessian there
        eta = cfg["lr"]
        fc = {}
        t0s = [s for s in st if s >= 2000]
        t0s = sorted({t0s[int(i)] for i in np.linspace(0, len(t0s) - 1, 8)})
        for t0 in t0s:
            q0 = load(t0)
            qn, dist2 = nearest_on_orbit(qstar, q0, untied)
            xn = ravel_pytree({k: jnp.asarray(v) for k, v in qn.items()})[0]
            wn, Un = np.linalg.eigh(hessian(fv, xn))
            pos = wn > 1e-7 * wn.max()
            dlt = Un[:, pos].T @ (np.asarray(ravel_pytree({k: jnp.asarray(v) for k, v in q0.items()})[0]) - np.asarray(xn))
            ks = np.array([s - t0 for s in st if s >= t0])
            fac = np.abs(1 - eta * wn[pos])
            pred = np.array([0.5 * np.sum(wn[pos] * dlt ** 2 * fac ** (2 * k)) for k in ks]) / LN2
            act = np.array([kl[st.index(s)] for s in st if s >= t0])
            fc[t0] = dict(k=ks.tolist(), pred=pred.tolist(), act=act.tolist(), dist=float(np.sqrt(dist2)),
                          lam_min=float(wn[pos].min()))
            sel = [i for i in range(len(ks)) if ks[i] in (0,) or i in (len(ks) // 4, len(ks) // 2, len(ks) - 1)]
            print("   t0 %d |d| %.2e  pred/actual:" % (t0, np.sqrt(dist2)), " ".join("+%d %.1e/%.1e" % (ks[i], pred[i], act[i]) for i in sel),
                  flush=True)
        res["forecast"] = fc
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, run + ".json"), "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build()
    elif a[0] == "warm":
        warm(a[1], a[2], untied=len(a) > 3 and a[3] == "U")
    elif a[0] == "analyse":
        analyse(a[1])


# ------------------------------------------------------------------------------------------------------------ per-mode acquisition (W teachers)
def modes(run, npts=40):
    """W teachers are sums of leaky modes: centred logits = c(b0) + sum_k phi_k, phi_k(prefix) = centred(s_k(prefix) B_T[k]). Regress the
    student's centred log-probs (every prefix and position, weighted by the prefix law) on {phi_k} -> acquisition a_k(t) (1 = learned).
    Also each mode's value: KL increase (bits) when it is removed from the teacher."""
    cfg = json.load(open(os.path.join(RESULTS, run, "result.json")))["cfg"]
    law = os.path.basename(cfg["enum_dist"])[:-4]
    P = np.load(cfg["enum_dist"])["P"].astype(np.float64)
    P /= P.sum()
    qT = teacher_params(law)
    chi = qT["A"].shape[0]
    K = chi - 1
    Pw = P.reshape((V,) * (N + 1))
    S = raw_states(qT, False, bmax=N)[1:]  # bond t+1 after x_0..x_t: [V^(t+1), chi]
    rows_phi, rows_w, rows_idx = [], [], []
    for t in range(N):
        m = Pw.sum(axis=tuple(range(t + 2, N + 1))).reshape(-1, V).sum(1)  # prefix law of x_0..x_t
        ph = S[t][:, 1:, None] * qT["B"][None, 1:, :]  # [V^(t+1), K, V]
        ph = ph - ph.mean(-1, keepdims=True)
        rows_phi.append(ph)
        rows_w.append(m)
    Phi = np.concatenate([np.transpose(p, (0, 2, 1)).reshape(-1, K) for p in rows_phi])  # [(prefix, v), K]
    Wt = np.concatenate([np.repeat(m, V) for m in rows_w])
    sw = np.sqrt(Wt)[:, None]
    base = []
    for t in range(N):
        z = np.repeat(qT["B"][0][None], V ** (t + 1), 0)
        base.append(z - z.mean(-1, keepdims=True))
    Base = np.concatenate([b.reshape(-1) for b in base])
    # each mode's value in the teacher
    def kl_of(q):
        return kl_bits(q, P)
    val = []
    for k in range(1, chi):
        q = {kk: v.copy() for kk, v in qT.items()}
        q["B"][k] = 0.0
        val.append(kl_of(q))
    st = sorted(int(f[5:-4]) for f in os.listdir(os.path.join(RESULTS, run)) if f.startswith("ckpt_"))
    st = [s for s in st if s >= 500]
    st = sorted({st[int(i)] for i in np.linspace(0, len(st) - 1, npts)})
    acq = []
    for s in st:
        z = np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz"))
        q = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}
        lp = cond_logp(q)
        y = np.concatenate([(lp[:: V ** (N - 1 - t), t] - lp[:: V ** (N - 1 - t), t].mean(-1, keepdims=True)).reshape(-1) for t in range(N)])
        a = np.linalg.lstsq(Phi * sw, (y - Base) * sw[:, 0], rcond=None)[0]
        acq.append(a.tolist())
    r = np.geomspace(0.9, 0.3, K) if K > 1 else np.array([0.6])
    res = dict(run=run, steps=st, acq=acq, value_bits=val, r=r.tolist())
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, run + "_modes.json"), "w"))
    A = np.array(acq)
    print(run, "mode values (bits):", " ".join("%.1e" % v for v in val))
    print("   r_k:", " ".join("%.2f" % v for v in r))
    for i in range(0, len(st), max(1, len(st) // 12)):
        print("   %7d" % st[i], " ".join("%5.2f" % v for v in A[i]))
    print("   %7d" % st[-1], " ".join("%5.2f" % v for v in A[-1]))


if __name__ == "__main__" and sys.argv[1] == "modes":
    modes(sys.argv[2])


def localfc(run, t0s=(30000, 100000, 200000)):
    """quadratic at the student's own point (gradient + full Hessian at theta(t0)): predicted KL(t0 + k) = KL(t0) - sum_{lam>0}
    g_i^2 / (2 lam_i) [1 - (1 - eta lam_i)^(2k)] (the TinyStories test 2, with the asymptote known: KL -> 0)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    cfg = json.load(open(os.path.join(RESULTS, run, "result.json")))["cfg"]
    P = np.load(cfg["enum_dist"])["P"].astype(np.float64)
    P /= P.sum()
    untied = cfg["model"] == "mpslm_untied"
    st = sorted(int(f[5:-4]) for f in os.listdir(os.path.join(RESULTS, run)) if f.startswith("ckpt_"))
    load = lambda s: (lambda z: {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)})(
        np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz")))
    f = jax_pop_loss(P, untied)
    eta = cfg["lr"]
    out = {}
    for t in t0s:
        t0 = min(st, key=lambda s: abs(s - t))
        x, unr = ravel_pytree({k: jnp.asarray(v) for k, v in load(t0).items()})
        fv = lambda x: f(unr(x))
        gr = np.asarray(jax.grad(fv)(x))
        w, U = np.linalg.eigh(hessian(fv, x))
        gi = U.T @ gr
        pos = w > 1e-12 * w.max()
        kl0 = kl_bits(load(t0), P)
        later = [s for s in st if s > t0]
        rows = []
        for s in later[:: max(1, len(later) // 6)] + [later[-1]]:
            k = s - t0
            drop = np.sum(gi[pos] ** 2 / (2 * w[pos]) * (1 - (1 - eta * w[pos]) ** (2 * k))) / LN2
            rows.append((s, kl0 - drop, kl_bits(load(s), P)))
        asym = np.sum(gi[pos] ** 2 / (2 * w[pos])) / LN2
        neg = w < -1e-12 * w.max()
        out[t0] = dict(kl0=kl0, asym_drop=asym, rows=rows, n_neg=int(neg.sum()), gneg=float(np.sum(gi[neg] ** 2) / np.sum(gi ** 2)),
                       lam_min=float(w.min()), lam_max=float(w.max()))
        print("%s t0 %d KL %.2e | quadratic asymptotic drop %.2e (%.0f%% of KL) | neg eig %d (grad weight %.1e, min %.1e)" % (
            run, t0, kl0, asym, 100 * asym / kl0, neg.sum(), out[t0]["gneg"], w.min()), flush=True)
        print("     pred/actual:", " ".join("%dk %.2e/%.2e" % (s // 1000, a, b) for s, a, b in rows), flush=True)
    json.dump({str(k): v for k, v in out.items()}, open(os.path.join(OUT, run + "_localfc.json"), "w"))


if __name__ == "__main__" and sys.argv[1] == "localfc":
    localfc(sys.argv[2])
