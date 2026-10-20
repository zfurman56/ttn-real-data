"""Round-4 measurements on the minimal model (report3/minimal.py): additive floors at full context (item 0), response-space
bottleneck Q = F^1/2 K F^1/2 and conditional mobility (item 1), the white-input conditioning rung (item 2).
Run single-core: MINIMAL_CORE=<24-29> python report3/round4.py <item>"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal import *  # noqa: F401,F403  (sets the single-core env and pins the process)
import minimal as MN


def crossing(tau, y, level):
    y = np.asarray(y)
    idx = np.where(y >= level)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(tau[0])
    return float(tau[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (tau[i] - tau[i - 1]))


def last_pos_gap(tag):
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    var = cfg.get("variant", "mult")
    modes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in modes), modes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    bay_n = bayes_loss(Pm, n)[-1]
    lf = jax.jit(lambda q: -jnp.sum(Pm[n] * jax.nn.log_softmax(prefix_logits(q, n, False, var)[-1], -1)))
    return r["steps"], np.array([float(lf(unflat(t, like))) - bay_n for t in r["theta"]]), (Pm, n, V, var, like, r, bay_n)


def floor_adam(tag, steps=30000, lr=3e-3, fresh=False):
    st, gap, (Pm, n, V, var, like, r, bay_n) = last_pos_gap(tag)
    import optax
    p = unflat(r["theta"][-1], like) if not fresh else init_params(jax.random.PRNGKey(5), V, like["A"].shape[0], 0.3)
    L = lambda q: -jnp.sum(Pm[n] * jax.nn.log_softmax(prefix_logits(q, n, False, var)[-1], -1))
    opt = optax.adam(lr)
    s = opt.init(p)

    @jax.jit
    def step(q, s):
        l, g = jax.value_and_grad(L)(q)
        u, s = opt.update(g, s)
        return optax.apply_updates(q, u), s, l
    hist = []
    for i in range(steps):
        p, s, l = step(p, s)
        if i % 2000 == 0 or i == steps - 1:
            hist.append((i, float(l) - bay_n))
    return hist


def item0():
    out = {}
    for tag in ("s2_v4n8_chi16", "s2_v4n8_chi16_additive"):
        st, gap, _ = last_pos_gap(tag)
        sel = [np.argmin(np.abs(st - t)) for t in (3000, 10000, 30000, 100000, 200000)]
        late = st >= 20000
        sl = float(np.polyfit(np.log(st[late]), np.log(np.maximum(gap[late], 1e-12)), 1)[0])
        h_last = floor_adam(tag, steps=30000)
        h_fresh = floor_adam(tag, steps=30000, fresh=True)
        out[tag] = dict(last_pos_gap={str(int(st[i])): float(gap[i]) for i in sel}, loglog_slope_late=sl,
                        floor_adam_from_final=h_last[-1][1], floor_adam_trace=h_last, floor_adam_fresh=h_fresh[-1][1],
                        gap_end_over_floor=float(gap[-1] / max(h_last[-1][1], 1e-12)))
        log("item0", tag, out[tag]["last_pos_gap"], "slope", sl, "floor", h_last[-1][1], "fresh", h_fresh[-1][1])
    save("round4_item0_additive_floor", out)


if __name__ == "__main__" and sys.argv[1] == "item0":
    item0()


def all_pairs_cfg(cfg):
    V, n = cfg["V"], cfg["n"]
    modes = [(d, 0.0, a, b) for d in range(1, n + 1) for a in range(1, V) for b in range(1, V)]
    return dict(cfg, modes=modes), modes


def bottleneck(tag, steps_at=(10000, 30000, 60000, 120000), E_lags=(1, 2, 3, 4), L_lags=(6, 7, 8)):
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n = cfg["V"], cfg["n"]
    var = cfg.get("variant", "mult")
    pmodes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in pmodes), pmodes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    cfa, amodes = all_pairs_cfg(cfg)
    afn = a_lin_fn(cfa)
    hfn = lambda v: afn(unflat_j(v, like))[:, -1]  # last-position impulse-response coefficients, [72]
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    Fm = jnp.asarray(np.stack([walsh(a, V)[idx[n - d]][:, None] * walsh(b, V)[None, :] for d, _, a, b in amodes]))  # [72, V^n, V]
    lags = np.array([d for d, *_ in amodes])
    out = {}
    for s_ in steps_at:
        i = int(np.argmin(np.abs(r["steps"] - s_)))
        v0 = jnp.asarray(r["theta"][i])
        q = unflat_j(v0, like)
        f = prefix_logits(q, n, False, var)[-1]
        Ln = lambda c: -jnp.sum(Pm[n] * jax.nn.log_softmax(f + jnp.einsum("m,mcy->cy", c, Fm), -1))
        c0 = jnp.zeros(len(amodes))
        G = np.asarray(jax.grad(Ln)(c0))
        F = np.asarray(jax.hessian(Ln)(c0))
        J = np.asarray(jax.jacrev(hfn)(v0))  # [72, P]
        K = J @ J.T
        wF, UF = np.linalg.eigh(F)
        Fh = UF @ np.diag(np.sqrt(np.maximum(wF, 0))) @ UF.T
        Q = Fh @ K @ Fh
        wQ, UQ = np.linalg.eigh(Q)
        # residual in Q coordinates: the linearised relaxation of the loss is d(F^-1/2 G)/dt = -Q (F^-1/2 G)
        Fih = UF @ np.diag(1 / np.sqrt(np.maximum(wF, 1e-14))) @ UF.T
        z = UQ.T @ (Fih @ G)
        share = z ** 2 / np.sum(z ** 2)
        order = np.argsort(wQ)
        cum_small = np.cumsum(share[order])
        E = np.isin(lags, E_lags); Lm = np.isin(lags, L_lags)
        KLL, KLE, KEE = K[np.ix_(Lm, Lm)], K[np.ix_(Lm, E)], K[np.ix_(E, E)]
        Kc = KLL - KLE @ np.linalg.pinv(KEE, rcond=1e-10) @ KLE.T
        Dg = np.sqrt(np.diag(K))
        C = K / np.outer(Dg, Dg)
        out[str(int(r["steps"][i]))] = dict(
            Q_eigs_q=np.quantile(wQ, [0, 0.1, 0.5, 0.9, 1]).tolist(),
            residual_share_in_smallest_10pct_Q=float(np.sum(share[order][: len(order) // 10])),
            residual_share_in_smallest_half_Q=float(np.sum(share[order][: len(order) // 2])),
            residual_weighted_Q_rate=float(np.sum(share * wQ)), median_Q=float(np.median(wQ)),
            late_residual_norm2_share=float(np.sum(G[Lm] ** 2) / np.sum(G ** 2)),
            K_diag_mean_by_lag={str(d): float(np.mean(np.diag(K)[lags == d])) for d in range(1, n + 1)},
            K_LL_trace=float(np.trace(KLL)), K_conditional_trace=float(np.trace(Kc)),
            conditional_over_raw=float(np.trace(Kc) / np.trace(KLL)),
            K_conditional_eigs=np.sort(np.linalg.eigvalsh(0.5 * (Kc + Kc.T))).tolist()[-5:],
            mean_abs_corr_late_vs_established=float(np.mean(np.abs(C[np.ix_(Lm, E)]))),
            mean_abs_corr_within_late=float((np.sum(np.abs(C[np.ix_(Lm, Lm)])) - Lm.sum()) / (Lm.sum() * (Lm.sum() - 1))),
            gram_min_eig=float(np.linalg.eigvalsh(C)[0]), gram_cond=float(np.linalg.cond(C)))
        log("bottleneck", r["steps"][i], {k: v for k, v in out[str(int(r["steps"][i]))].items() if k in ("residual_share_in_smallest_10pct_Q", "conditional_over_raw", "mean_abs_corr_late_vs_established", "gram_cond")})
    save("round4_item1_bottleneck_" + tag, out)
    return out


if __name__ == "__main__" and sys.argv[1] == "item1":
    bottleneck(sys.argv[2] if len(sys.argv) > 2 else "s2_v4n8_chi16")


# ============================================================================ item 2: conditioning rung (white inputs, squared loss)
def item2(chi=16, m=3, p=3, D=8, Dtail=24, decay=0.3, eps=0.3, lr=0.05, tau_max=2000.0, seed=0, gn_damp=1e-4):
    """Target impulse response H_d (d = 1..8, ||H_d|| ~ e^{-0.3 d}), white inputs => exact population squared loss
    L = 1/2 sum_d ||h_d - H_d||^2 (tail d > 8 targets 0). (a) linear RNN h_d = W A^{d-1} B trained by GD; (b) direct
    coefficients h_d trained by GD; (c) Gauss-Newton on the RNN parameters (damped least squares in response space).
    All three start from the same RNN initial response. Fractional half-time of the lag-d error per lag."""
    rng = np.random.default_rng(seed)
    H = np.zeros((Dtail, m, p))
    for d in range(D):
        H[d] = rng.standard_normal((m, p)) / np.sqrt(m * p) * np.exp(-decay * d)
    Hj = jnp.asarray(H)
    th0 = jnp.concatenate([jnp.asarray(rng.standard_normal(chi * chi) * eps / np.sqrt(chi)),
                           jnp.asarray(rng.standard_normal(m * chi) * eps), jnp.asarray(rng.standard_normal(chi * p) * eps)])

    def resp(v):
        A = v[:chi * chi].reshape(chi, chi); W = v[chi * chi:chi * chi + m * chi].reshape(m, chi); B = v[chi * chi + m * chi:].reshape(chi, p)
        out, M_ = [], jnp.eye(chi)
        for d in range(Dtail):
            out.append(W @ M_ @ B)
            M_ = M_ @ A
        return jnp.stack(out)
    L = lambda v: 0.5 * jnp.sum((resp(v) - Hj) ** 2)
    gL = jax.grad(L)
    jac = jax.jacrev(lambda v: resp(v).reshape(-1))
    h0 = np.asarray(resp(th0))
    e0 = np.array([np.sum((h0[d] - H[d]) ** 2) for d in range(D)])
    steps = int(tau_max / lr)
    nrec = 400
    K = max(1, steps // nrec)

    @jax.jit
    def rnn_chunk(v):
        return jax.lax.fori_loop(0, K, lambda i, x: x - lr * gL(x), v)

    @jax.jit
    def gn_chunk(v):
        def body(i, x):
            Jm = jac(x)
            r = resp(x).reshape(-1) - Hj.reshape(-1)
            dv = Jm.T @ jnp.linalg.solve(Jm @ Jm.T + gn_damp * jnp.eye(Jm.shape[0]), r)
            return x - lr * dv
        return jax.lax.fori_loop(0, K, body, v)

    @jax.jit
    def direct_chunk(h):
        return jax.lax.fori_loop(0, K, lambda i, x: x - lr * (x - Hj), h)

    def run(kind):
        x = th0 if kind != "direct" else jnp.asarray(h0)
        T, E = [], []
        for c in range(nrec + 1):
            hh = np.asarray(x if kind == "direct" else resp(x))
            T.append(c * K * lr); E.append([float(np.sum((hh[d] - H[d]) ** 2)) for d in range(D)])
            x = {"rnn": rnn_chunk, "gn": gn_chunk, "direct": direct_chunk}[kind](x)
        T, E = np.array(T), np.array(E)
        half = [crossing(T, 1 - E[:, d] / e0[d], 0.5) for d in range(D)]
        out_ = dict(half_times=half, final_frac_err=(E[-1] / e0).tolist())
        h = np.array(half, float)
        out_["half_time_ratio_to_lag1"] = (h / h[0]).tolist()
        log("item2", kind, np.round(h, 3), "final frac err", np.round(out_["final_frac_err"], 3))
        return out_
    out = {k: run(k) for k in ("direct", "rnn", "gn")}
    out["setup"] = dict(chi=chi, m=m, p=p, D=D, decay=decay, eps=eps, lr=lr, tau_max=tau_max, ln2=float(np.log(2)), gn_damp=gn_damp)
    save("round4_item2_conditioning_rung", out)
    return out


if __name__ == "__main__" and sys.argv[1] == "item2":
    item2()


def closure(tag="s2_v4n8_chi16", steps_at=(10000, 30000, 60000, 120000), horizon_steps=4000):
    """Does the response-space quadratic model close? (i) instantaneous: hdot_pred = -K G (last-position loss in feature
    space) vs hdot_true = -J grad_theta L_train (exact); (ii) released: integrate hdot = -K (G + F (h - h0)) with K, F frozen
    at theta* over `horizon_steps` and compare with h along the exact GD run (both from the same checkpoint)."""
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    var = cfg.get("variant", "mult")
    pmodes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in pmodes), pmodes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    cfa, amodes = all_pairs_cfg(cfg)
    afn = a_lin_fn(cfa)
    hfn = jax.jit(lambda v: afn(unflat_j(v, like))[:, -1])
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    Fm = jnp.asarray(np.stack([walsh(a, V)[idx[n - d]][:, None] * walsh(b, V)[None, :] for d, _, a, b in amodes]))
    lags = np.array([d for d, *_ in amodes])
    Lfull = lambda v: pop_loss(unflat_j(v, like), Pm, n, False, var)
    gfull = jax.jit(jax.grad(Lfull))
    out = {}
    for s_ in steps_at:
        i = int(np.argmin(np.abs(r["steps"] - s_)))
        v0 = jnp.asarray(r["theta"][i])
        f = prefix_logits(unflat_j(v0, like), n, False, var)[-1]
        Ln = lambda c: -jnp.sum(Pm[n] * jax.nn.log_softmax(f + jnp.einsum("m,mcy->cy", c, Fm), -1))
        c0 = jnp.zeros(len(amodes))
        G = np.asarray(jax.grad(Ln)(c0)); F = np.asarray(jax.hessian(Ln)(c0))
        J = np.asarray(jax.jacrev(hfn)(v0)); K = J @ J.T
        hd_true = -J @ np.asarray(gfull(v0))
        hd_pred = -K @ G
        cosv = float(hd_true @ hd_pred / (np.linalg.norm(hd_true) * np.linalg.norm(hd_pred)))
        late = lags >= 6
        cos_late = float(hd_true[late] @ hd_pred[late] / (np.linalg.norm(hd_true[late]) * np.linalg.norm(hd_pred[late])))
        # released trajectory: exact GD from theta* for horizon_steps (fresh run), vs the frozen quadratic response model
        g = jax.jit(lambda v: v - lr * gfull(v))
        v = v0
        h0 = np.asarray(hfn(v0)); H_true = [h0]
        for k in range(horizon_steps):
            v = g(v)
            if (k + 1) % (horizon_steps // 8) == 0:
                H_true.append(np.asarray(hfn(v)))
        h = h0.copy(); H_pred = [h0]
        for k in range(horizon_steps):
            h = h - lr * (K @ (G + F @ (h - h0)))
            if (k + 1) % (horizon_steps // 8) == 0:
                H_pred.append(h.copy())
        dT = np.array(H_true) - h0; dP = np.array(H_pred) - h0
        rel = float(np.linalg.norm(dP[-1] - dT[-1]) / np.linalg.norm(dT[-1]))
        rel_late = float(np.linalg.norm((dP[-1] - dT[-1])[late]) / np.linalg.norm(dT[-1][late]))
        out[str(int(r["steps"][i]))] = dict(cos_instant=cosv, cos_instant_late_lags=cos_late,
                                            norm_ratio_pred_over_true=float(np.linalg.norm(hd_pred) / np.linalg.norm(hd_true)),
                                            released_rel_err=rel, released_rel_err_late_lags=rel_late,
                                            released_cos=float(np.sum(dP[-1] * dT[-1]) / (np.linalg.norm(dP[-1]) * np.linalg.norm(dT[-1]))))
        log("closure", r["steps"][i], out[str(int(r["steps"][i]))])
    save("round4_item1_closure_" + tag, out)
    return out


if __name__ == "__main__" and sys.argv[1] == "closure":
    closure()


def kernel_halftimes(tag="s2_v4n8_chi16", s0=19900):
    """Item 4 (zero-fit, given the measured kernel): per-lag rate lambda_d(t) = lr * mean eig of F_LL^1/2 K_x F_LL^1/2 for the
    9 coefficients of lag d (K_x = raw K_LL or the conditional K_LL - K_LE K_EE^+ K_EL with E = all shorter lags), from the
    exact last-position response Jacobian and Fisher at every checkpoint after s0; predicted half-time: int lambda_d dt = ln 2.
    Also the Krylov structure: K_dd vs the Prony factor sum_k |u Mbar^k|^2 |Mbar^(d-2-k) r|^2 scale e^{-2g(d-1)}."""
    r = load(tag)
    cfg = json.loads(str(r["cfg"]))
    V, n, lr = cfg["V"], cfg["n"], cfg["lr"]
    pmodes = [tuple(x) for x in cfg["modes"]]
    Pm = prefix_marginals(window_probs(V, max(x[0] for x in pmodes), pmodes, n + 1), V, n)
    like = init_params(jax.random.PRNGKey(0), V, cfg["chi"], 0.1)
    cfa, amodes = all_pairs_cfg(cfg)
    afn = a_lin_fn(cfa)
    hfn = jax.jit(lambda v: afn(unflat_j(v, like))[:, -1])
    jfn = jax.jit(jax.jacrev(hfn))
    idx = np.array(np.unravel_index(np.arange(V ** n), (V,) * n))
    Fm = jnp.asarray(np.stack([walsh(a, V)[idx[n - d]][:, None] * walsh(b, V)[None, :] for d, _, a, b in amodes]))
    lags = np.array([d for d, *_ in amodes])
    st = r["steps"]
    sel = [i for i in range(len(st)) if st[i] >= s0]
    rates = {"raw": [], "cond": []}
    T = []
    for i in sel:
        v0 = jnp.asarray(r["theta"][i])
        f = prefix_logits(unflat_j(v0, like), n)[-1]
        Ln = lambda c: -jnp.sum(Pm[n] * jax.nn.log_softmax(f + jnp.einsum("m,mcy->cy", c, Fm), -1)) / n
        F = np.asarray(jax.hessian(Ln)(jnp.zeros(len(amodes))))
        J = np.asarray(jfn(v0)); K = J @ J.T
        rr, rc = [], []
        for d in range(1, n + 1):
            Lm = lags == d; E = lags < d
            KLL = K[np.ix_(Lm, Lm)]
            Kc = KLL - (K[np.ix_(Lm, E)] @ np.linalg.pinv(K[np.ix_(E, E)], rcond=1e-10) @ K[np.ix_(E, Lm)] if E.any() else 0)
            wF, UF = np.linalg.eigh(F[np.ix_(Lm, Lm)]); Fh = UF @ np.diag(np.sqrt(np.maximum(wF, 0))) @ UF.T
            rr.append(lr * float(np.mean(np.linalg.eigvalsh(Fh @ KLL @ Fh))))
            rc.append(lr * float(np.mean(np.linalg.eigvalsh(Fh @ (0.5 * (Kc + Kc.T)) @ Fh))))
        rates["raw"].append(rr); rates["cond"].append(rc); T.append(float(st[i]))
    T = np.array(T)
    m = load_meas(tag)
    import gn as GN
    meas = GN.frac_half(m["steps"], m["usage"] / m["usage_bayes"], s0=s0)
    out = dict(measured_half_steps=meas, steps=T.tolist())
    for k, R in rates.items():
        R = np.array(R)  # [T, n]
        cum = np.concatenate([np.zeros((1, n)), np.cumsum(0.5 * (R[1:] + R[:-1]) * np.diff(T)[:, None], 0)])
        pred = {}
        for d in range(n):
            j = np.where(cum[:, d] >= np.log(2))[0]
            pred[d + 1] = float(np.interp(np.log(2), cum[:, d], T) - T[0]) if len(j) else float("nan")
        out[f"pred_half_steps_{k}"] = pred
        out[f"rate_per_step_{k}_start"] = R[0].tolist()
        out[f"rate_per_step_{k}_end"] = R[-1].tolist()
    log("kernel_halftimes", {k: v for k, v in out.items() if k.startswith(("pred", "measured"))})
    save("item4_kernel_halftimes", out)
    return out


if __name__ == "__main__" and sys.argv[1] == "item4":
    kernel_halftimes()
