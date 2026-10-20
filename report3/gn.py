"""Gauss-Newton / natural-gradient training of the minimal tied MPS (report3/minimal.py), exact population Fisher.
MINIMAL_CORE=<24-29> python report3/gn.py run <start: init|20k> <eta> <lam_rel> <steps> [cg_iters]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal import *  # noqa: F401,F403  (pins to one core, f64)

REF = os.environ.get("GN_REF", "s2_v4n8_chi16")


def setup(start):
    r = load(REF)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    if start == "init":
        v0 = jnp.asarray(r["theta"][0])
    else:
        v0 = jnp.asarray(r["theta"][int(np.argmin(np.abs(r["steps"] - int(start))))])
    return r, cfg, Pm, like, v0


def make_ops(Pm, like, n):
    def logits(v):
        return prefix_logits(unflat_j(v, like), n)  # list of [V^t, V]
    W = [jnp.asarray(Pm[t + 1].sum(1)) for t in range(n)]  # P(prefix)
    L = lambda v: jnp.mean(jnp.stack([-jnp.sum(Pm[t + 1] * jax.nn.log_softmax(f, -1)) for t, f in enumerate(logits(v))]))

    def gnvp(v, x):
        fs, jv = jax.jvp(logits, (v,), (x,))
        u = []
        for t, (f, j) in enumerate(zip(fs, jv)):
            p = jax.nn.softmax(f, -1)
            u.append(W[t][:, None] * (p * j - p * jnp.sum(p * j, 1, keepdims=True)) / n)
        _, vjp = jax.vjp(logits, v)
        return vjp(u)[0]
    return jax.jit(L), jax.jit(jax.grad(L)), jax.jit(gnvp)


def cg(Av, b, x0, iters, lam):
    x = x0
    r = b - (Av(x) + lam * x)
    pdir = r
    rs = jnp.vdot(r, r)
    for _ in range(iters):
        Ap = Av(pdir) + lam * pdir
        a = rs / jnp.vdot(pdir, Ap)
        x = x + a * pdir
        r = r - a * Ap
        rs2 = jnp.vdot(r, r)
        pdir = r + (rs2 / rs) * pdir
        rs = rs2
    return x, float(jnp.sqrt(rs) / jnp.linalg.norm(b))


def usage_last(v, like, Pm, n, V, uB):
    f = np.asarray(prefix_logits(unflat_j(v, like), n)[-1])
    lp = f - f.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    J = Pm[n]; shape = (V,) * n + (V,)
    Jr = J.reshape(shape); lpr = lp.reshape(shape)
    b0 = -np.sum(Jr * lpr)
    u = np.array([-np.sum(Jr * np.broadcast_to(lpr.mean(axis=n - d, keepdims=True), shape)) - b0 for d in range(1, n + 1)])
    return u / uB, b0


def run(start, eta, lam_rel, steps, cg_iters=60, tag=None):
    tag = tag or (f"gn_{start}_eta{eta}_lam{lam_rel}" + ("" if REF == "s2_v4n8_chi16" else "_" + REF))
    fn = os.path.join(CACHE, tag + ".npz")
    r, cfg, Pm, like, v = setup(start)
    V, n = cfg["V"], cfg["n"]
    L, gL, gnvp = make_ops(Pm, like, n)
    m = load_meas(REF); uB = m["usage_bayes"]
    bay_n = bayes_loss(Pm, n)[-1]; bay = bayes_loss(Pm, n).mean()
    # damping scale: lam = lam_rel * (mean diagonal of G) estimated by Hutchinson
    rng = np.random.default_rng(0)
    z = jnp.asarray(rng.choice([-1.0, 1.0], size=v.shape[0]))
    trG = float(jnp.vdot(z, gnvp(v, z)))
    lam = lam_rel * max(trG / v.shape[0], 1e-12)
    lam_floor = lam
    log(tag, "trace(G)/P", trG / v.shape[0], "lambda", lam)
    rec = dict(step=[], loss_gap=[], last_gap=[], usage=[], cg_res=[], theta=[])
    x = jnp.zeros_like(v)
    t0 = time.time()
    for s in range(steps + 1):
        if s % max(1, steps // 200) == 0 or s < 20:
            U, b0 = usage_last(v, like, Pm, n, V, uB)
            rec["step"].append(s); rec["loss_gap"].append(float(L(v)) - bay); rec["last_gap"].append(b0 - bay_n)
            rec["usage"].append(U); rec["theta"].append(np.asarray(v))
        if s == steps:
            break
        g = gL(v)
        L0 = float(L(v))
        # Levenberg-Marquardt safeguard: accept if the loss decreases, else raise damping x10 and retry (<= 6 tries)
        for attempt in range(6):
            x, res = cg(lambda y: gnvp(v, y), g, jnp.zeros_like(v), cg_iters, lam)
            vn = v - eta * x
            Ln = float(L(vn))
            if np.isfinite(Ln) and Ln <= L0:
                break
            lam *= 10.0
        v = vn if (np.isfinite(Ln) and Ln <= L0) else v
        lam = max(lam / 2.0, lam_floor)
        rec["cg_res"].append(res); rec.setdefault("lam", []).append(lam)
        if s % 20 == 0:
            log(tag, s, "gap %.3e last %.3e" % (rec["loss_gap"][-1], rec["last_gap"][-1]), "cg res %.2e lam %.2e" % (res, lam), "U", np.round(rec["usage"][-1][3:], 2), f"{time.time() - t0:.0f}s")
        if not np.isfinite(float(L(v))):
            log(tag, "diverged at", s); break
    np.savez(fn, **{k: np.array(v_) for k, v_ in rec.items()}, lam_final=lam, lam_floor=lam_floor, eta=eta, start=start)
    log(tag, "done")
    return fn


def bench():
    r, cfg, Pm, like, v = setup("20000")
    L, gL, gnvp = make_ops(Pm, like, cfg["n"])
    x = jnp.ones_like(v)
    jax.block_until_ready(gnvp(v, x)); jax.block_until_ready(gL(v))
    t0 = time.time()
    for _ in range(5):
        y = gnvp(v, x)
    jax.block_until_ready(y)
    t1 = time.time()
    for _ in range(5):
        y = gL(v)
    jax.block_until_ready(y)
    log("GN-vector product %.1f ms, gradient %.1f ms" % (200 * (t1 - t0), 200 * (time.time() - t1)))


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench()
    elif sys.argv[1] == "run":
        run(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 60)


def frac_half(steps, U, s0=0, target=1.0, min_err=0.05):
    """per lag: steps (after s0) until the remaining usage error |target - U_d| has halved from its value at s0."""
    steps = np.asarray(steps, float); i0 = int(np.argmin(np.abs(steps - s0)))
    out = {}
    for d in range(U.shape[1]):
        e = np.abs(target - U[:, d])
        e0 = e[i0]
        if e0 < min_err:
            out[d + 1] = None
            continue
        w = np.where((steps >= steps[i0]) & (e <= 0.5 * e0))[0]
        out[d + 1] = float(steps[w[0]] - steps[i0]) if len(w) else float("nan")
    return out


def analyse():
    m = load_meas(REF)
    res = {}
    gd_from20 = frac_half(m["steps"], m["usage"] / m["usage_bayes"], s0=19900)
    gd_init = frac_half(m["steps"], m["usage"] / m["usage_bayes"], s0=0)
    res["GD_lr0.1_from_20k_steps"] = gd_from20
    res["GD_lr0.1_from_init_steps"] = gd_init
    for tag in ("gn_20000_eta0.3_lam0.0001", "gn_20000_eta0.3_lam1e-06", "gn_init_eta0.3_lam0.0001"):
        fn = os.path.join(CACHE, tag + ".npz")
        if not os.path.exists(fn):
            continue
        z = np.load(fn)
        h = frac_half(z["step"], z["usage"], s0=0)
        res[tag] = dict(half_steps_by_lag=h, final_gap=float(z["loss_gap"][-1]), final_last_gap=float(z["last_gap"][-1]),
                        gap_at_step={str(s): float(z["loss_gap"][np.argmin(np.abs(z["step"] - s))]) for s in (5, 10, 20, 40, 100)},
                        final_usage=z["usage"][-1].round(3).tolist(), median_cg_res=float(np.median(z["cg_res"])),
                        lam_saved=float(z["lam"]) if "lam" in z.files and np.ndim(z["lam"]) == 0 else float(np.asarray(z["lam"])[-1]))
    for k, v in res.items():
        print(k, v if not isinstance(v, dict) or "half_steps_by_lag" not in v else {kk: vv for kk, vv in v.items()})
    save("gauss_newton_results", res)
    return res


if __name__ == "__main__" and sys.argv[1] == "analyse":
    analyse()


def spectrum(start="20000", batch=48):
    """Full GN matrix G = J^T F J at a checkpoint (exact, by GN-vector products on basis blocks): spectrum, the gradient's
    energy by eigenvalue band, and the share of the natural-gradient step lying in directions with eigenvalue < lambda."""
    r, cfg, Pm, like, v = setup(start)
    L, gL, gnvp = make_ops(Pm, like, cfg["n"])
    P = v.shape[0]
    cols = []
    gb = jax.jit(jax.vmap(lambda e: gnvp(v, e)))
    I = jnp.eye(P)
    for i in range(0, P, batch):
        cols.append(np.asarray(gb(I[i:i + batch])))
    G = np.concatenate(cols, 0)
    G = 0.5 * (G + G.T)
    w, U = np.linalg.eigh(G)
    g = np.asarray(gL(v))
    gc = U.T @ g
    lam = 1e-4 * np.trace(G) / P
    nat = gc / (w + lam)
    bands = [(-np.inf, 1e-12), (1e-12, lam), (lam, 1e-4), (1e-4, 1e-2), (1e-2, np.inf)]
    out = dict(start=start, P=int(P), lam=float(lam), eig_q=np.quantile(w, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
               n_eig_below_lam=int(np.sum(w < lam)), n_eig_below_1e12=int(np.sum(w < 1e-12)),
               grad_energy_by_band={f"[{a:.0e},{b:.0e})": float(np.sum(gc[(w >= a) & (w < b)] ** 2) / np.sum(gc ** 2)) for a, b in bands},
               natural_step_energy_by_band={f"[{a:.0e},{b:.0e})": float(np.sum(nat[(w >= a) & (w < b)] ** 2) / np.sum(nat ** 2)) for a, b in bands})
    log(out)
    save(f"gauss_newton_spectrum_{start}", out)
    return out


if __name__ == "__main__" and sys.argv[1] == "spectrum":
    spectrum(sys.argv[2] if len(sys.argv) > 2 else "20000")


def run_sampled(start, batch, steps=100, eta=0.3, cg_iters=40, lam_rel=1.0, seed=0, tag=None, fixed=False):
    """GN on FINITE batches of windows sampled from the exact process (fresh batch each step; LM ratio measured on an
    independent fresh batch, bounded damping as in report3/gn_ts.py). Progress evaluated on the exact population."""
    tag = tag or f"gnS_{start}_b{batch}"
    fn = os.path.join(CACHE, tag + ".npz")
    r, cfg, Pm, like, v = setup(start)
    V, n = cfg["V"], cfg["n"]
    modes = [tuple(x) for x in cfg["modes"]]
    Pw = window_probs(V, max(x[0] for x in modes), modes, n + 1)
    Xall = jnp.asarray(np.array(np.unravel_index(np.arange(V ** (n + 1)), (V,) * (n + 1))).T)
    cdf = jnp.asarray(np.cumsum(Pw) / np.sum(Pw))
    Lpop, _, _ = make_ops(Pm, like, n)

    def bl(w, X):
        return batch_loss(unflat_j(w, like), X)
    gB = jax.jit(jax.grad(bl))
    lB = jax.jit(bl)

    @jax.jit
    def gnvpB(w, X, x):
        f = lambda u: window_logits(unflat_j(u, like), X[:, :-1])
        z, jv = jax.jvp(f, (w,), (x,))
        p = jax.nn.softmax(z, -1)
        uu = (p * jv - p * jnp.sum(p * jv, -1, keepdims=True)) / (z.shape[0] * z.shape[1])
        _, vjp = jax.vjp(f, w)
        return vjp(uu)[0]
    key = jax.random.PRNGKey(seed)
    draw = jax.jit(lambda k: Xall[jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(k, (batch,))), cdf.shape[0] - 1)])  # inverse-CDF sampling
    m = load_meas(REF); uB = m["usage_bayes"]
    bay_n = bayes_loss(Pm, n)[-1]; bay = bayes_loss(Pm, n).mean()
    key, k1 = jax.random.split(key)
    X = draw(k1)
    z = jnp.asarray(np.random.default_rng(0).choice([-1.0, 1.0], size=v.shape[0]))
    tr = float(jnp.vdot(z, gnvpB(v, X, z))) / v.shape[0]
    lam, lam_floor, lam_cap = lam_rel * tr, 1e-3 * tr, 1e3 * tr
    rec = dict(step=[], loss_gap=[], last_gap=[], usage=[], rho=[], lam=[])
    t0 = time.time()
    for s in range(steps + 1):
        if s % 5 == 0 or s < 10:
            U, b0 = usage_last(v, like, Pm, n, V, uB)
            rec["step"].append(s); rec["loss_gap"].append(float(Lpop(v)) - bay); rec["last_gap"].append(b0 - bay_n); rec["usage"].append(U)
        if s == steps:
            break
        key, k1, k2 = jax.random.split(key, 3)
        X, Xc = draw(k1), draw(k2)
        g = gB(v, X)
        x, res = cg(lambda y: gnvpB(v, X, y), g, jnp.zeros_like(v), cg_iters, lam)
        dx = -eta * x
        pred = -(float(jnp.vdot(g, dx)) + 0.5 * float(jnp.vdot(dx, gnvpB(v, X, dx))))
        actual = float(lB(v, Xc) - lB(v + dx, Xc))
        rho = actual / pred if pred > 0 else -1.0
        if fixed:  # fixed damping, every step taken (no accept/reject): isolates estimation noise from the LM rule
            v = v + dx
        else:
            if np.isfinite(rho) and rho > 0:
                v = v + dx
            lam = min(lam * 2.0, lam_cap) if rho < 0.25 else (max(lam / 1.5, lam_floor) if rho > 0.75 else lam)
        rec["rho"].append(rho); rec["lam"].append(lam / tr)
        if s % 20 == 0:
            log(tag, s, "gap %.3e last %.3e rho %.3f lam/tr %.1e" % (rec["loss_gap"][-1], rec["last_gap"][-1], rho, lam / tr), "U", np.round(rec["usage"][-1][3:], 2), f"{time.time() - t0:.0f}s")
    np.savez(fn, **{k: np.array(v_) for k, v_ in rec.items()}, batch=batch)
    log(tag, "done")
    return fn


if __name__ == "__main__" and sys.argv[1] == "sampled":
    run_sampled(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 100)
if __name__ == "__main__" and sys.argv[1] == "sampled_fixed":
    b, lr_ = int(sys.argv[3]), float(sys.argv[5])
    run_sampled(sys.argv[2], b, int(sys.argv[4]), lam_rel=lr_, fixed=True, tag=f"gnSF_{sys.argv[2]}_b{b}_lam{lr_}")
