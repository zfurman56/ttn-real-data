"""Slow regime: merged real-data tests (report3/SLOW_PLAN.md, 'Merged experiment list').

python report3/slow_e.py e7                  CPU: eps shift of the non-local gain vs the shift of the cascade end; shared power-law exponent
python report3/slow_e.py e8 RUN [--workers K] CPU: lag-d residual correlation C_d(t) = E[r_t (x) z_{t-d}] per checkpoint; kappa_res(t), g_c
python report3/slow_e.py tcurv RUN [STEP...]  GPU: directional curvature along the 1k-step-averaged velocity (gauge projected out)
python report3/slow_e.py tpoly RUN STEP       GPU: local loss polynomial in a write/read amplitude pair; predicted vs released continuation
python report3/slow_e.py write                CPU -> new keys in report3/data/slow.json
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
CACHE = os.path.join(HERE, "data", "_dyn", "slow", "merged")
SLOWJ = os.path.join(HERE, "data", "slow.json")
LN2 = np.log(2.0)
TIED = {e: f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")}
UNT = {e: f"r3_u_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


# ============================================================================ E7
def _dyn(run):
    return json.load(open(os.path.join(HERE, "data", "dyn", f"{run}.json")))


def cascade_end(run, untied, ref_run=None):
    """out-leg rank = number of A_out singular values above a threshold common to all eps runs of a family (the eps 0.1 run's
    bulk threshold, per position for the untied chain), so that rank counts are comparable across init scales."""
    d = _dyn(run)
    st = np.array(d["steps"], float)
    R = d["spec"]["ranks"]
    ref = _dyn(ref_run or run)["spec"]["ranks"]
    legs = [k for k in R if k.startswith("A_out@")] if untied else ["A_out"]
    r = np.sum([(np.array(d["spec"]["sv"][k]) > ref[k]["thr_bulk"]).sum(1) for k in legs], 0).astype(float)
    r0, r1 = r[0], r[-1]
    out = {}
    for q in (0.5, 0.9):
        i = int(np.argmax(r >= r0 + q * (r1 - r0)))
        out[f"t_outleg_rank{int(q * 100)}"] = float(st[i])
    # alternative: the loss-drop rate -d bpb / d log t falls below 25% of its peak after the peak
    bpb = np.array(d["bpb_t8"], float)
    lt = np.log(np.maximum(st, 1))
    m = st >= 500
    rate = -np.gradient(bpb[m], lt[m])
    k = np.convolve(rate, np.ones(5) / 5, "same")
    ip = int(np.argmax(k))
    j = ip + int(np.argmax(k[ip:] < 0.25 * k[ip]))
    out["t_lossrate_peak"] = float(st[m][ip])
    out["t_lossrate_25pct"] = float(st[m][j])
    out["t_escape_bpb_lt_6"] = float(st[int(np.argmax(bpb < 6.0))])
    return out


def _shift_fit(t_ref, y_ref, t, y, lo, hi, shifts):
    m = (t >= lo) & (t <= hi)
    f = lambda tt: np.interp(np.log(np.maximum(tt, 100)), np.log(t_ref), y_ref)
    rms = np.array([np.sqrt(np.mean((y[m] - f(t[m] - D_)) ** 2)) for D_ in shifts])
    i = int(np.argmin(rms))
    facs = np.exp(np.linspace(np.log(0.5), np.log(4), 200))
    rf = np.array([np.sqrt(np.mean((y[m] - f(t[m] / k_)) ** 2)) for k_ in facs])
    return dict(best_shift=float(shifts[i]), rms_shift=float(rms[i]), rms_noshift=float(rms[np.argmin(np.abs(shifts))]),
                best_factor=float(facs[int(np.argmin(rf))]), rms_factor=float(rf.min()))


def _powfit(t, y, sign, t0=0.0):
    """y = y_inf + sign * a (t - t0)^-alpha, least squares over (y_inf, a, alpha) via a grid on alpha."""
    best = None
    x = t - t0
    for al in np.linspace(0.02, 1.5, 300):
        Xm = np.stack([np.ones_like(x), sign * x ** (-al)], 1)
        c, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        r = np.sum((Xm @ c - y) ** 2)
        if c[1] > 0 and (best is None or r < best[0]):
            best = (r, al, c)
    if best is None:
        return None
    r, al, c = best
    return dict(alpha=float(al), y_inf=float(c[0]), amp=float(c[1]), r2=float(1 - r / np.sum((y - y.mean()) ** 2)))


def e7():
    U = json.load(open(os.path.join(HERE, "data", "untied.json")))["nonlocal"]
    out = dict(cascade={}, gain_shift={}, powerlaw={})
    series = {}
    for fam, runs in (("tied", TIED), ("untied", UNT)):
        for e, run in runs.items():
            rows = U[run]["rows"]
            st = np.array([r["step"] for r in rows], float)
            series[(fam, e)] = dict(st=st, gain=np.array([r["gain_4"] for r in rows]), gain_w=np.array([r["gain_w"] for r in rows]))
            out["cascade"][f"{fam} {e}"] = cascade_end(run, fam == "untied", runs["0.1"])
            d = _dyn(run)
            series[(fam, e)]["bst"] = np.array(d["steps"], float)
            series[(fam, e)]["bpb"] = np.array(d["bpb_t8"], float)
    shifts = np.arange(-20000, 120001, 250)
    for fam in ("tied", "untied"):
        ref = series[(fam, "0.1")]
        for e in ("0.03", "0.01"):
            s_ = series[(fam, e)]
            o = {}
            for nm in ("gain", "gain_w"):
                lo = s_["st"][int(np.argmax(s_[nm] > 0.05))]
                o[nm] = _shift_fit(ref["st"], ref[nm], s_["st"], s_[nm], lo, 400000, shifts)
            c0, c1 = out["cascade"][f"{fam} 0.1"], out["cascade"][f"{fam} {e}"]
            o["cascade_shift"] = {k: c1[k] - c0[k] for k in c0}
            o["escape_shift"] = c1["t_escape_bpb_lt_6"] - c0["t_escape_bpb_lt_6"]
            out["gain_shift"][f"{fam} {e} vs 0.1"] = o
        for e in ("0.1", "0.03", "0.01"):
            s_ = series[(fam, e)]
            c = out["cascade"][f"{fam} {e}"]
            res = {}
            for t0name, t0 in (("t0=0", 0.0), ("t0=cascade_end90", c["t_outleg_rank90"]), ("t0=escape", c["t_escape_bpb_lt_6"])):
                lo = max(30000.0, t0 + 10000)
                m = s_["bst"] >= lo
                pL = _powfit(s_["bst"][m], s_["bpb"][m], +1, t0)
                m2 = s_["st"] >= lo
                pG = _powfit(s_["st"][m2], s_["gain"][m2], -1, t0)
                res[t0name] = dict(loss=pL, gain=pG, window_lo=lo)
            out["powerlaw"][f"{fam} {e}"] = res
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(os.path.join(CACHE, "e7.json"), "w"))
    return out


# ============================================================================ E8
def _np_forward(p, X, untied):
    """numpy f64 forward: normalised states h_t [N, T, chi] (state after consuming x_t), normalised leaves [N, T, d],
    logits [N, T, V] (identical to models.mpslm_apply / mpslm_untied_apply)."""
    N, T = X.shape
    A, B, E, h0 = p["A"], p["B"], p["emb"], p["h0"]
    if untied:
        leafE = np.stack([E[t][X[:, t]] for t in range(T)], 1)
    else:
        leafE = E[X]
    leaf = np.concatenate([np.ones((N, T, 1)), leafE], -1)
    ln = np.linalg.norm(leaf, axis=-1)
    leafn = leaf / ln[..., None]
    h = np.broadcast_to(h0, (N, h0.size)).copy()
    lg = np.zeros(N)
    H, Z = np.zeros((N, T, h0.size)), np.zeros((N, T, B.shape[-1]))
    for t in range(T):
        At = A[t] if untied else A
        Bt = B[t] if untied else B
        v = np.einsum("bi,bij->bj", h, np.einsum("bk,ikj->bij", leafn[:, t], At))
        vn = np.linalg.norm(v, axis=-1) + 1e-30
        h = v / vn[:, None]
        lg = lg + np.log(vn)
        H[:, t] = h
        Z[:, t] = (h @ Bt) * np.exp(np.clip(lg, -60, 60))[:, None]
    Z = Z * np.exp(np.cumsum(np.log(ln), 1))[..., None]
    return H, leafn, Z


def _e8_one(args):
    run, st, untied = args
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
    p = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}
    S = np.load(os.path.join(HERE, "data", "_dyn", "slow", "sets.npz"))
    X, Y = S["VX"].astype(np.int64), S["VY"].astype(np.int64)
    H, Ln, Z = _np_forward(p, X, untied)
    N, T = X.shape
    tgt = np.concatenate([X[:, 1:], Y[:, None]], 1)
    Zc = Z - Z.max(-1, keepdims=True)
    P = np.exp(Zc)
    P /= P.sum(-1, keepdims=True)
    R = -P
    R[np.arange(N)[:, None], np.arange(T)[None, :], tgt] += 1.0  # r_t = e_y - p_t (minus the logit gradient)
    h0n = p["h0"] / np.linalg.norm(p["h0"])
    Hprev = np.concatenate([np.broadcast_to(h0n, (N, 1, h0n.size)), H[:, :-1]], 1)  # state entering step t
    out = dict(step=st, d={})
    for d in range(0, 13):
        ts = np.arange(d, T)
        r = R[:, ts].reshape(-1, R.shape[-1])  # [M, V]
        zh = Hprev[:, ts - d].reshape(-1, Hprev.shape[-1])
        zl = Ln[:, ts - d].reshape(-1, Ln.shape[-1])
        # C_d = E[r (x) (h (x) leaf)] -> [V, chi*dleaf]
        Zw = (zh[:, :, None] * zl[:, None, :]).reshape(zh.shape[0], -1)
        C = r.T @ Zw / r.shape[0]
        sv = np.linalg.svd(C, compute_uv=False)
        # noise floor: residuals paired with the write pattern of a different window (same position)
        perm = np.random.default_rng(d).permutation(N)
        rn = R[perm][:, ts].reshape(-1, R.shape[-1])
        Cn = rn.T @ Zw / r.shape[0]
        svn = np.linalg.svd(Cn, compute_uv=False)
        out["d"][d] = dict(sv=sv[:8].tolist(), fro=float(np.linalg.norm(C)), sv_null=svn[:8].tolist(), fro_null=float(np.linalg.norm(Cn)),
                           M=int(r.shape[0]))
    return out


def e8(run, untied, workers=8, n=16):
    from multiprocessing import Pool
    os.makedirs(CACHE, exist_ok=True)
    st = [s for s in ckpt_steps(run) if s >= 8000]
    lt = np.log(st)
    sts = sorted({st[int(np.argmin(np.abs(lt - v)))] for v in np.linspace(lt[0], lt[-1], n)})
    with Pool(workers) as pool:
        rows = pool.map(_e8_one, [(run, s_, untied) for s_ in sts])
    for r in rows:
        ds = np.arange(1, 13)
        sig = np.array([np.sqrt(max(r["d"][d]["sv"][0] ** 2 - r["d"][d]["sv_null"][0] ** 2, 0)) for d in ds])
        frs = np.array([np.sqrt(max(r["d"][d]["fro"] ** 2 - r["d"][d]["fro_null"] ** 2, 0)) for d in ds])
        r["sv1_signal"] = sig.tolist()
        r["fro_signal"] = frs.tolist()
        r["snr_sv1"] = [float(r["d"][d]["sv"][0] / r["d"][d]["sv_null"][0]) for d in ds]
        ok = (sig > 0) & (np.array(r["snr_sv1"]) > 1.2)
        r["n_d_above_noise"] = int(ok.sum())
        r["kappa_res_sv1"] = float(-np.polyfit(ds[ok], np.log(sig[ok]), 1)[0]) if ok.sum() >= 3 else None
        okf = frs > 0
        r["kappa_res_fro"] = float(-np.polyfit(ds[okf], np.log(frs[okf]), 1)[0]) if okf.sum() >= 3 else None
    json.dump(rows, open(os.path.join(CACHE, f"e8_{run}.json"), "w"))
    log(run, "e8 done", [(r["step"], r["kappa_res_sv1"]) for r in rows][::4])


# ============================================================================ T-curv (GPU)
def tcurv(run, steps, W=1000, nwin=8192, n_lanczos=300):
    """Directional curvature v^T H v / |v|^2 of the training loss along the W-step-averaged velocity v = theta(t+W) - theta(t)
    (exact SGD replay from checkpoint t), with the exact symmetry tangent (full GL(64) state gauge + input-leg GL + softmax shift;
    tied model only) projected out. H = full Hessian (HVP by forward-over-reverse) on nwin fixed train windows (all 16 positions);
    also the Gauss-Newton part v^T G v and the 'slow' component of v outside the converged top Lanczos (GN) modes at t."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import data as D
    import slow_p0 as P0
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    untied = cfg["model"] == "mpslm_untied"
    lr, Bsz = cfg["lr"], cfg["batch"]
    fn = os.path.join(CACHE, f"tcurv_{run}.json")
    os.makedirs(CACHE, exist_ok=True)
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    arrs, _ = D.load_text()
    tr = jnp.asarray(arrs["train"])
    rng = np.random.default_rng(7)
    tp = rng.integers(16, len(arrs["train"]), nwin)
    FX = jnp.asarray(arrs["train"][tp[:, None] + np.arange(-16, 0)].astype(np.int32))
    FT = jnp.asarray(np.concatenate([np.asarray(FX[:, 1:]), arrs["train"][tp][:, None].astype(np.int32)], 1))
    offs = jnp.arange(-16, 0)

    def logits(p, X):
        As = p["A"] if untied else jnp.broadcast_to(p["A"], (16,) + p["A"].shape)
        return P0._occ_forward(As, p["B"], p["emb"], p["h0"], X, untied)

    def L_of(p, X, T):
        Z = logits(p, X)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), T[..., None], -1))

    def sample(key):
        pos = jax.random.randint(key, (Bsz,), 16, tr.shape[0])
        x = tr[pos[:, None] + offs].astype(jnp.int32)
        return x, jnp.concatenate([x[:, 1:], tr[pos].astype(jnp.int32)[:, None]], 1)

    sgd = jax.jit(lambda p, key: jax.tree_util.tree_map(lambda a, g: a - lr * g, p, jax.grad(lambda q: L_of(q, *sample(key)))(p)))
    CB = 2048
    for st in steps:
        if str(st) in res:
            continue
        t0 = time.time()
        p0 = {k: jnp.asarray(v, jnp.float32) for k, v in P0.load_np(run, st).items()}
        flat, unrav = ravel_pytree(p0)

        @jax.jit
        def hvp(v):
            tot = jnp.zeros_like(v)
            for a in range(0, nwin, CB):
                g = lambda q: jax.grad(lambda r: L_of(unrav(r), FX[a:a + CB], FT[a:a + CB]))(q)
                tot = tot + jax.jvp(g, (flat,), (v,))[1]
            return tot / (nwin // CB)

        @jax.jit
        def gnvp(v):
            tot = jnp.zeros_like(v)
            for a in range(0, nwin, CB):
                f = lambda q: logits(unrav(q), FX[a:a + CB])
                Z, jv = jax.jvp(f, (flat,), (v,))
                Pm = jax.nn.softmax(Z, -1)
                hjv = Pm * jv - Pm * jnp.sum(Pm * jv, -1, keepdims=True)
                tot = tot + jax.vjp(f, flat)[1](hjv)[0]
            return tot / (nwin * 16)

        # replay W steps
        _, kd = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
        for _ in range(st // 50):
            kd, _ = jax.random.split(kd)
        p = p0
        s_ = 0
        while s_ < W:
            kd, kk = jax.random.split(kd)
            for k in jax.random.split(kk, 50):
                if s_ >= W:
                    break
                p = sgd(p, k)
                s_ += 1
        v = np.asarray(ravel_pytree(p)[0] - flat, np.float64)
        row = dict(step=st, W=W, v_norm=float(np.linalg.norm(v)))
        if not untied:
            pm = {k: 0.5 * (np.asarray(p0[k], np.float64) + np.asarray(p[k], np.float64)) for k in P0.KEYS}
            vg = P0.Gauge(pm).project(v)
            row["gauge_share"] = float(vg @ vg / (v @ v))
            v = v - vg
        vj = jnp.asarray(v, jnp.float32)
        n2 = float(vj @ vj)
        row["curv_hess"] = float(vj @ hvp(vj)) / n2
        row["curv_gn"] = float(vj @ gnvp(vj)) / n2
        row["eta_curv_hess"] = lr * row["curv_hess"]
        # Lanczos on GN for the top modes at t (full reorthogonalisation)
        Vs = jnp.zeros((n_lanczos + 1, flat.shape[0]), jnp.float32)
        r0 = jax.random.normal(jax.random.PRNGKey(3), flat.shape)
        Vs = Vs.at[0].set(r0 / jnp.linalg.norm(r0))
        al, be = [], []
        reorth = jax.jit(lambda w, Vs, k: w - Vs.T @ ((Vs @ w) * (jnp.arange(Vs.shape[0]) <= k)))
        for k in range(n_lanczos):
            w = gnvp(Vs[k])
            al.append(float(w @ Vs[k]))
            w = reorth(reorth(w, Vs, k), Vs, k)
            b = float(jnp.linalg.norm(w))
            be.append(b)
            Vs = Vs.at[k + 1].set(w / b)
        Tm = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
        lam, Sv = np.linalg.eigh(Tm)
        o = np.argsort(-lam)
        lam, Sv = lam[o], Sv[:, o]
        conv = np.abs(be[-1] * Sv[-1, :]) < 1e-2 * np.abs(lam)
        Rz = jnp.asarray(Sv[:, conv].T, jnp.float32) @ Vs[:n_lanczos]
        c = Rz @ vj
        vs = vj - Rz.T @ c
        row["n_ritz_converged"] = int(conv.sum())
        row["lam_top"] = float(lam[0])
        row["lam_last_converged"] = float(lam[conv][-1])
        row["v_share_in_top_ritz"] = float(c @ c / n2)
        ns = float(vs @ vs)
        row["slow_share"] = ns / n2
        row["curv_hess_slow"] = float(vs @ hvp(vs)) / ns
        row["curv_gn_slow"] = float(vs @ gnvp(vs)) / ns
        row["curv_hess_top"] = float(sum(ci ** 2 * li for ci, li in zip(np.asarray(c), lam[conv])) / max(float(c @ c), 1e-30))  # GN-weighted
        # gradient along v (direction of descent) for reference
        g = np.zeros(flat.shape[0])
        for a in range(0, nwin, CB):
            g += np.asarray(ravel_pytree(jax.grad(L_of)(p0, FX[a:a + CB], FT[a:a + CB]))[0]) / (nwin // CB)
        row["cos_v_minus_grad"] = float(-(g @ v) / (np.linalg.norm(g) * np.linalg.norm(v)))
        res[str(st)] = row
        json.dump(res, open(fn, "w"))
        log(run, st, f"{time.time() - t0:.0f}s", {k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in row.items()})


# ============================================================================ T-poly (GPU)
TERMS = ["1", "a", "b", "a2", "ab", "b2", "a2b", "ab2", "a3", "b3", "a2b2", "a4", "b4"]


def _design(a, b):
    return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b, a * a * b, a * b * b, a ** 3, b ** 3, a * a * b * b, a ** 4, b ** 4], 1)


def tpoly(run, st, past=20000, future=20000, nwin=8192, ngrid=9):
    """Local loss polynomial in a write/read amplitude pair at checkpoint st (tied eps 0.1).
    Directions (no future information): the past displacement dtheta = theta(st) - theta(st - past) (gauge projected out);
    write w = top singular pair of its A part in the out-state unfolding [64 x (64*32)] (rank-1 direction in A),
    read r = top singular pair of its B part [64 x 73]. Unit-norm directions; amplitudes a, b. L(a, b) on a ngrid^2 grid
    (nwin fixed train windows, all positions) -> least-squares fit of 13 monomials up to 4th order; regime-A form
    L0 - s c a b + 1/2 F c^2 a^2 b^2 has only the 'ab' and 'a2b2' terms. Prediction: gradient flow of the fitted polynomial
    for eta*future from (0, 0) (all other coordinates frozen), compared with the projections of the real displacement
    theta(st + future) - theta(st) on w and r, and with the real loss change on the same windows."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    import jax
    import jax.numpy as jnp
    import data as D
    import slow_p0 as P0
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    lr = cfg["lr"]
    fn = os.path.join(CACHE, f"tpoly_{run}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    allst = np.array(ckpt_steps(run))
    sp = int(allst[np.argmin(np.abs(allst - (st - past)))])
    sf = int(allst[np.argmin(np.abs(allst - (st + future)))])
    p0, pp, pf = (P0.load_np(run, s_) for s_ in (st, sp, sf))
    d = {k: p0[k] - pp[k] for k in P0.KEYS}
    dv = P0.flat(p0) - P0.flat(pp)
    g = P0.Gauge({k: 0.5 * (p0[k] + pp[k]) for k in P0.KEYS})
    dv = dv - g.project(dv)
    sz = np.cumsum([0] + [p0[k].size for k in P0.KEYS])
    dA = dv[sz[0]:sz[1]].reshape(p0["A"].shape)
    dB = dv[sz[1]:sz[2]].reshape(p0["B"].shape)
    Uo, so, Vo = np.linalg.svd(dA.transpose(2, 0, 1).reshape(64, -1), full_matrices=False)
    wA = (np.outer(Uo[:, 0], Vo[0]).reshape(64, 64, 32)).transpose(1, 2, 0)  # back to [in, leg, out]
    Ub, sb, Vb = np.linalg.svd(dB - dB.mean(1, keepdims=True), full_matrices=False)
    rB = np.outer(Ub[:, 0], Vb[0])
    # signs: positive amplitude = along the past displacement
    sa, sb_ = np.sign(np.sum(wA * dA)), np.sign(np.sum(rB * dB))
    wA, rB = wA * sa, rB * sb_
    arrs, _ = D.load_text()
    rng = np.random.default_rng(11)
    tp = rng.integers(16, len(arrs["train"]), nwin)
    FX = jnp.asarray(arrs["train"][tp[:, None] + np.arange(-16, 0)].astype(np.int32))
    FT = jnp.asarray(np.concatenate([np.asarray(FX[:, 1:]), arrs["train"][tp][:, None].astype(np.int32)], 1))
    import models as M
    Lf = jax.jit(lambda p: -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(M.mpslm_apply(p, FX), -1), FT[..., None], -1)))
    P = {k: jnp.asarray(v, jnp.float32) for k, v in p0.items()}
    wAj, rBj = jnp.asarray(wA, jnp.float32), jnp.asarray(rB, jnp.float32)
    pa, pb = float(np.sum(wA * dA)), float(np.sum(rB * dB))  # past amplitudes along the directions
    Lab = lambda a, b: float(Lf({**P, "A": P["A"] + a * wAj, "B": P["B"] + b * rBj}))
    # grid range: comparable to the past amplitude (and at least the curvature scale)
    ra, rb = max(abs(pa), 0.05), max(abs(pb), 0.05)
    ag, bg = np.linspace(-ra, ra, ngrid), np.linspace(-rb, rb, ngrid)
    AA, BB = np.meshgrid(ag, bg, indexing="ij")
    Lg = np.array([[Lab(a, b) for b in bg] for a in ag])
    a_, b_ = AA.ravel() / ra, BB.ravel() / rb  # scaled for conditioning
    X = _design(a_, b_)
    y = Lg.ravel()
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ c
    sig2 = resid @ resid / max(len(y) - X.shape[1], 1)
    cov = sig2 * np.linalg.inv(X.T @ X)
    tstat = c / np.sqrt(np.diag(cov) + 1e-300)
    # unscale coefficients: term a^i b^j -> coefficient / (ra^i rb^j)
    pw = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (3, 0), (0, 3), (2, 2), (4, 0), (0, 4)]
    coef = {t: float(ci / (ra ** i * rb ** j)) for t, ci, (i, j) in zip(TERMS, c, pw)}
    # gradient flow of the polynomial (all else frozen)
    def grad(a, b):
        ga = sum(coef[t] * i * a ** (i - 1) * b ** j for t, (i, j) in zip(TERMS, pw) if i > 0)
        gb = sum(coef[t] * j * a ** i * b ** (j - 1) for t, (i, j) in zip(TERMS, pw) if j > 0)
        return ga, gb
    a, b = 0.0, 0.0
    nsteps = sf - st
    traj = []
    for k in range(nsteps):
        ga, gb = grad(a, b)
        a, b = a - lr * ga, b - lr * gb
        if (k + 1) % max(nsteps // 10, 1) == 0:
            traj.append((k + 1, a, b))
    poly = lambda a, b: float(_design(np.array([a / ra]), np.array([b / rb]))[0] @ c)
    dfv = P0.flat(pf) - P0.flat(p0)
    dAf = dfv[sz[0]:sz[1]].reshape(p0["A"].shape)
    dBf = dfv[sz[1]:sz[2]].reshape(p0["B"].shape)
    af, bf = float(np.sum(wA * dAf)), float(np.sum(rB * dBf))
    Pf = {k: jnp.asarray(v, jnp.float32) for k, v in pf.items()}
    row = dict(step=st, past_step=sp, future_step=sf, past_amp=[pa, pb], sv_write=float(so[0] / np.linalg.norm(so)),
               sv_read=float(sb[0] / np.linalg.norm(sb)), grid_range=[ra, rb], L0=Lab(0, 0), coef=coef,
               tstat=dict(zip(TERMS, tstat.tolist())), fit_rms=float(np.sqrt(sig2)), L_range=float(Lg.max() - Lg.min()),
               mixed_d2L_dadb_at0=coef["ab"], complementary_grad={"dL_da_at_b=+rb": grad(0, rb)[0], "dL_da_at_b=-rb": grad(0, -rb)[0],
                                                                 "dL_db_at_a=+ra": grad(ra, 0)[1], "dL_db_at_a=-ra": grad(-ra, 0)[1]},
               predicted=dict(a=a, b=b, dL_poly=poly(a, b) - poly(0, 0), traj=traj),
               real=dict(a=af, b=bf, dL=float(Lf(Pf)) - Lab(0, 0), L_poly_at_real_ab=poly(af, bf) - poly(0, 0),
                         L_along_real_ab=Lab(af, bf) - Lab(0, 0)))
    res[str(st)] = row
    os.makedirs(CACHE, exist_ok=True)
    json.dump(res, open(fn, "w"))
    log(run, st, "tpoly", {k: round(v, 5) for k, v in coef.items()}, "pred", (round(a, 4), round(b, 4)), "real", (round(af, 4), round(bf, 4)))


def _e8b_one(args):
    """E8 with more data and reduced dimensions: 32768 train windows; write pattern z = h (x) leaf projected on its top-64 PCs
    (at this checkpoint), residual r on its top-24 PCs; noise floor from a window-permuted pairing (3 permutations)."""
    run, st, untied, nwin = args
    import data as D
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
    p = {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}
    arrs, _ = D.load_text()
    rng = np.random.default_rng(5)
    tp = rng.integers(16, len(arrs["train"]), nwin)
    X = arrs["train"][tp[:, None] + np.arange(-16, 0)].astype(np.int64)
    Y = arrs["train"][tp].astype(np.int64)
    out = dict(step=st, d={})
    Hs, Ls, Rs = [], [], []
    for a in range(0, nwin, 4096):
        H, Ln, Zl = _np_forward(p, X[a:a + 4096], untied)
        tgt = np.concatenate([X[a:a + 4096, 1:], Y[a:a + 4096, None]], 1)
        Zc = Zl - Zl.max(-1, keepdims=True)
        P = np.exp(Zc)
        P /= P.sum(-1, keepdims=True)
        R = -P
        n_ = len(tgt)
        R[np.arange(n_)[:, None], np.arange(16)[None, :], tgt] += 1.0
        Hs.append(H.astype(np.float32)), Ls.append(Ln.astype(np.float32)), Rs.append(R.astype(np.float32))
    H, Ln, R = np.concatenate(Hs), np.concatenate(Ls), np.concatenate(Rs)
    N = len(H)
    h0n = p["h0"] / np.linalg.norm(p["h0"])
    Hprev = np.concatenate([np.broadcast_to(h0n, (N, 1, h0n.size)).astype(np.float32), H[:, :-1]], 1)
    # PCA bases (pooled over positions)
    Zall = (Hprev[:, ::3, :, None] * Ln[:, ::3, None, :]).reshape(-1, Hprev.shape[-1] * Ln.shape[-1])
    _, _, Vz = np.linalg.svd(Zall[:20000] - Zall[:20000].mean(0), full_matrices=False)
    Vz = Vz[:64]
    Rall = R[:, ::3].reshape(-1, R.shape[-1])
    _, _, Vr = np.linalg.svd(Rall[:20000] - Rall[:20000].mean(0), full_matrices=False)
    Vr = Vr[:24]
    for d in range(0, 13):
        ts = np.arange(d, 16)
        r = R[:, ts].reshape(-1, R.shape[-1]) @ Vr.T
        zw = (Hprev[:, ts - d, :, None] * Ln[:, ts - d, None, :]).reshape(-1, Vz.shape[1]) @ Vz.T
        r = r - r.mean(0)
        zw = zw - zw.mean(0)
        C = r.T @ zw / len(r)
        sv = np.linalg.svd(C, compute_uv=False)
        svn = []
        for k in range(3):
            perm = np.random.default_rng(100 * d + k).permutation(N)
            rn = R[perm][:, ts].reshape(-1, R.shape[-1]) @ Vr.T
            rn = rn - rn.mean(0)
            svn.append(np.linalg.svd(rn.T @ zw / len(r), compute_uv=False))
        svn = np.mean(svn, 0)
        out["d"][d] = dict(sv=sv[:6].tolist(), sv_null=svn[:6].tolist(), fro=float(np.linalg.norm(C)), fro_null=float(np.sqrt(np.sum(svn ** 2))))
    ds = np.arange(1, 13)
    sig = np.array([np.sqrt(max(out["d"][d]["sv"][0] ** 2 - out["d"][d]["sv_null"][0] ** 2, 0)) for d in ds])
    snr = np.array([out["d"][d]["sv"][0] / out["d"][d]["sv_null"][0] for d in ds])
    ok = (sig > 0) & (snr > 1.3)
    out["snr_sv1"] = snr.tolist()
    out["sv1_signal"] = sig.tolist()
    out["kappa_res_sv1"] = float(-np.polyfit(ds[ok], np.log(sig[ok]), 1)[0]) if ok.sum() >= 3 else None
    out["d_used"] = ds[ok].tolist()
    return out


def e8b(run, untied, steps, workers=4, nwin=32768):
    from multiprocessing import Pool
    with Pool(workers) as pool:
        rows = pool.map(_e8b_one, [(run, s_, untied, nwin) for s_ in steps])
    json.dump(rows, open(os.path.join(CACHE, f"e8b_{run}.json"), "w"))
    for r in rows:
        log(run, r["step"], "kappa", r["kappa_res_sv1"], "snr", [round(x, 2) for x in r["snr_sv1"]])


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = sys.argv[2:]
    if cmd == "e7":
        o = e7()
        print(json.dumps(o["gain_shift"], indent=0))
        print(json.dumps(o["cascade"], indent=0))
        for k, v in o["powerlaw"].items():
            print(k, {t: (round(x["loss"]["alpha"], 3) if x["loss"] else None, round(x["gain"]["alpha"], 3) if x["gain"] else None,
                          round(x["loss"]["r2"], 3) if x["loss"] else None, round(x["gain"]["r2"], 3) if x["gain"] else None) for t, x in v.items()})
    elif cmd == "tcurv":
        tcurv(a[0], [int(x) for x in a[1:]])
    elif cmd == "tpoly":
        for x in a[1:]:
            tpoly(a[0], int(x))
    elif cmd == "e8b":
        e8b(a[0], "r3_u_" in a[0], [int(x) for x in a[1:]])
    elif cmd == "e8":
        wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
        e8(a[0], "r3_u_" in a[0], wk)
    else:
        raise SystemExit(__doc__)
