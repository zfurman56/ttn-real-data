"""H-many tests (report3/SLOW_PLAN.md, 'Hypothesis ladder'): is the slow regime a superposition of many individually LOCALISED
transitions (narrow in log t compared with the spread of their onsets), or genuinely gradual coordinates?

python report3/slow_hmany.py ctx RUN               CPU: log-probs of the 5,000 nonlocal.py contexts at every checkpoint >= 8k
python report3/slow_hmany.py units                 CPU: (1) per-unit sharpness vs a smooth-plus-noise null; (2) seed jitter
python report3/slow_hmany.py decomp                CPU: (3) label-free decomposition of the late prediction matrix, growing K
python report3/slow_hmany.py tucker RUN            CPU: (4) continuously tracked Tucker directions of A (out-state / in-state legs, B)
python report3/slow_hmany.py write                 -> new keys in report3/data/slow.json

Runs: r3_a2_chi64_eps0.1_lr0.02 (seed 0, the reference), r3_d_base_rerun (same config and seed, rerun: the GPU's non-associative
float sums make the trajectory diverge chaotically, i.e. a 'same law, different noise realisation' control), r3_d_base_s1
(same config, seed 1: different init AND batch order). All plain SGD lr 0.02, eps 0.1, batch 512, 400k steps.

LOCALISED: a unit's late trajectory y(t) (t in [LATE0, 400k]) is fitted by y0 + D sigmoid((log10 t - mu) / w); the 10-90% width is
W = 4.394 w dex. A unit is 'localised' when W is small compared with the spread of onsets mu across units (IQR) AND the
sigmoid beats a smooth null (quadratic in log10 t) by more than the null distribution of that improvement obtained by fitting
the same sigmoid family to (smooth quadratic fit + the unit's own residuals, permuted in time).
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
CACHE = os.path.join(HERE, "data", "_dyn", "slow", "hmany")
NLC = os.path.join(HERE, "data", "_dyn", "nonlocal")
SLOWJ = os.path.join(HERE, "data", "slow.json")
LN2 = np.log(2.0)
REF = "r3_a2_chi64_eps0.1_lr0.02"
RUNS = [REF, "r3_d_base_rerun", "r3_d_base_s1"]
LATE0 = 20000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def lsm(Z):
    Z = Z - Z.max(-1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(-1, keepdims=True))


# ============================================================================ data
def ctx(run):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax.numpy as jnp
    import models as M
    os.makedirs(CACHE, exist_ok=True)
    S = np.load(os.path.join(NLC, "sets.npz"))
    X = jnp.asarray(S["X"])
    st = [s for s in ckpt_steps(run) if s >= 8000]
    out = np.zeros((len(st), len(S["X"]), 73), np.float16)
    for i, s in enumerate(st):
        z = np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz"))
        p = {k: jnp.asarray(z[str(j)], jnp.float32) for j, k in enumerate(("A", "B", "emb", "h0"))}
        out[i] = lsm(np.asarray(M.mpslm_apply(p, X, all_positions=False), np.float64)).astype(np.float16)
    np.savez(os.path.join(CACHE, f"lp_{run}.npz"), steps=np.array(st), lp=out)
    log(run, "ctx", out.shape)


def load_lp(run):
    if run == REF:
        f = np.load(os.path.join(NLC, run, "f.npy"), mmap_mode="r")
        st = np.array(json.load(open(os.path.join(NLC, run, "progress.json")))["steps"])
        m = st >= 8000
        return st[m], lsm(np.asarray(f[m], np.float64)).astype(np.float32)
    z = np.load(os.path.join(CACHE, f"lp_{run}.npz"))
    return z["steps"], z["lp"].astype(np.float32)


# ============================================================================ fits
SIG_W = np.exp(np.linspace(np.log(0.01), np.log(1.5), 40))  # sigmoid scale w in dex (10-90% width = 4.394 w)


def sigfit(x, Y, mus):
    """Y [n, T] curves on x = log10 t. Best y0 + D sigmoid((x - mu) / w) over the (mu, w) grid, per curve.
    Returns mu, w, D, sse, and the sse of the quadratic-in-x fit."""
    n, T = Y.shape
    best = np.full(n, np.inf)
    bmu, bw, bD = np.zeros(n), np.zeros(n), np.zeros(n)
    Yc = Y - Y.mean(1, keepdims=True)
    for w in SIG_W:
        S = 1 / (1 + np.exp(-(x[None, :] - mus[:, None]) / w))  # [n_mu, T]
        Sc = S - S.mean(1, keepdims=True)
        ss = (Sc ** 2).sum(1)  # [n_mu]
        cov = Yc @ Sc.T  # [n, n_mu]
        sse = (Yc ** 2).sum(1)[:, None] - cov ** 2 / ss[None, :]
        j = np.argmin(sse, 1)
        v = sse[np.arange(n), j]
        upd = v < best
        best[upd] = v[upd]
        bmu[upd] = mus[j[upd]]
        bw[upd] = w
        bD[upd] = (cov[np.arange(n), j] / ss[j])[upd]
    Q = np.stack([np.ones_like(x), x, x ** 2], 1)
    c, *_ = np.linalg.lstsq(Q, Y.T, rcond=None)
    sse_q = ((Y.T - Q @ c) ** 2).sum(0)
    return bmu, bw, bD, best, sse_q, (Q @ c).T


def unit_curves(run, units="ctx"):
    st, lp = load_lp(run)
    S = np.load(os.path.join(NLC, "sets.npz"))
    Y = S["Y"]
    m = st >= LATE0
    st, lp = st[m], lp[m]
    bits = -lp[:, np.arange(len(Y)), Y] / LN2  # [T, N]
    return st, bits.T, lp


def groups_of(S, min_n=5):
    """small groups of contexts sharing a next-byte change: same (last byte, next byte) transition."""
    key = S["X"][:, -1].astype(np.int64) * 100 + S["Y"]
    g = {}
    for i, k in enumerate(key):
        g.setdefault(int(k), []).append(i)
    return [np.array(v) for v in g.values() if len(v) >= min_n]


def units():
    S = np.load(os.path.join(NLC, "sets.npz"))
    G = groups_of(S)
    res = dict(n_groups=len(G), runs={})
    curves = {}
    for run in RUNS:
        if run != REF and not os.path.exists(os.path.join(CACHE, f"lp_{run}.npz")):
            continue
        st, B, _ = unit_curves(run)
        curves[run] = (st, B)
    # common step grid (the runs' checkpoint steps differ slightly): interpolate in log t onto the reference late steps
    stR = curves[REF][0]
    x = np.log10(stR)
    mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 120)
    for run, (st, B) in curves.items():
        Bi = np.array([np.interp(x, np.log10(st), b) for b in B])
        o = {}
        for level, Yu in (("context", Bi), ("group", np.array([Bi[g].mean(0) for g in G]))):
            mu, w, D, sse, sse_q, Qfit = sigfit(x, Yu, mus)
            # null: smooth (quadratic) curve + the unit's own residuals permuted in time
            rng = np.random.default_rng(0)
            resid = Yu - Qfit
            Yn = Qfit + np.array([r_[rng.permutation(len(r_))] for r_ in resid])
            mun, wn, Dn, ssen, sse_qn, _ = sigfit(x, Yn, mus)
            # second null: phase-randomised residuals (keeps the residual power spectrum, i.e. temporally correlated noise)
            F_ = np.fft.rfft(resid, axis=1)
            ph = np.exp(2j * np.pi * rng.uniform(size=F_.shape))
            ph[:, 0] = 1
            Yp = Qfit + np.fft.irfft(np.abs(F_) * ph, n=resid.shape[1], axis=1)
            mup, wp, Dp, ssep, sse_qp, _ = sigfit(x, Yp, mus)
            gain_p = 1 - ssep / sse_qp
            gain = 1 - sse / sse_q  # fraction of the quadratic residual removed by the sigmoid
            gain_n = 1 - ssen / sse_qn
            thr = max(np.quantile(gain_n, 0.95), np.quantile(gain_p, 0.95))
            tot = np.abs(Yu[:, -1] - Yu[:, 0])
            noise = np.std(np.diff(resid, axis=1), 1) / np.sqrt(2)
            big = np.abs(D) > 3 * noise  # a step clearly above the checkpoint-to-checkpoint noise
            inside = (mu > x[0]) & (mu < x[-1])
            loc = (gain > thr) & big & inside
            W = 4.394 * w
            onset_iqr = float(np.subtract(*np.quantile(mu[big & inside], [0.75, 0.25]))) if (big & inside).sum() > 5 else None
            o[level] = dict(n=int(len(Yu)), n_big_inside=int((big & inside).sum()), n_localised=int(loc.sum()),
                            frac_localised_of_big=float(loc.sum() / max((big & inside).sum(), 1)),
                            width_dex_quantiles_big=np.quantile(W[big & inside], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if (big & inside).any() else None,
                            width_dex_quantiles_localised=np.quantile(W[loc], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if loc.any() else None,
                            null_width_dex_quantiles=np.quantile(4.394 * wn[np.abs(Dn) > 3 * noise], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()
                            if (np.abs(Dn) > 3 * noise).any() else None,
                            null_phase_width_dex_quantiles=np.quantile(4.394 * wp[np.abs(Dp) > 3 * noise], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()
                            if (np.abs(Dp) > 3 * noise).any() else None,
                            null_perm_gain_q95=float(np.quantile(gain_n, 0.95)), null_phase_gain_q95=float(np.quantile(gain_p, 0.95)),
                            onset_spread_iqr_dex=onset_iqr, onset_quantiles_dex=np.quantile(mu[big & inside], [0.1, 0.5, 0.9]).round(3).tolist()
                            if (big & inside).any() else None,
                            gain_quantiles=np.quantile(gain[big & inside], [0.25, 0.5, 0.75]).round(3).tolist() if (big & inside).any() else None,
                            null_gain_q95=float(thr),
                            width_hist_dex=np.histogram(W[big & inside], bins=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2, 7])[0].tolist(),
                            width_hist_bins=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2, 7])
            o[level]["_arrays"] = dict(mu=mu, W=W, D=D, gain=gain, loc=loc, big=big & inside)
        res["runs"][run] = o
    # (2) seed jitter: unit-level onsets across runs, for units that are 'big' in both runs
    jit = {}
    for run in RUNS[1:]:
        if run not in res["runs"]:
            continue
        for level in ("context", "group"):
            a, b = res["runs"][REF][level]["_arrays"], res["runs"][run][level]["_arrays"]
            m = a["big"] & b["big"]
            ml = a["loc"] & b["loc"]
            dmu = (b["mu"] - a["mu"])[m]
            jit[f"{run}:{level}"] = dict(n_both_big=int(m.sum()), n_both_localised=int(ml.sum()),
                                        corr_mu=float(np.corrcoef(a["mu"][m], b["mu"][m])[0, 1]) if m.sum() > 5 else None,
                                        median_abs_dmu_dex=float(np.median(np.abs(dmu))) if m.any() else None,
                                        median_abs_dmu_localised_dex=float(np.median(np.abs((b["mu"] - a["mu"])[ml]))) if ml.any() else None,
                                        median_width_dex=float(np.median(a["W"][m])) if m.any() else None,
                                        onset_iqr_dex=res["runs"][REF][level]["onset_spread_iqr_dex"],
                                        corr_D=float(np.corrcoef(a["D"][m], b["D"][m])[0, 1]) if m.sum() > 5 else None)
            # curve-level agreement: rms difference between the runs' unit curves vs their own late change
    res["seed_jitter"] = jit
    # curve agreement (no fit): per unit rms(run - ref) / rms(ref - ref_mean) on the late window
    agree = {}
    stR, BR = curves[REF]
    for run in RUNS[1:]:
        if run not in curves:
            continue
        st, B = curves[run]
        Bi = np.array([np.interp(x, np.log10(st), b) for b in B])
        BRi = BR
        for level, (U1, U2) in (("context", (BRi, Bi)), ("group", (np.array([BRi[g].mean(0) for g in G]), np.array([Bi[g].mean(0) for g in G])))):
            d = np.sqrt(np.mean((U2 - U1) ** 2, 1))
            v = np.sqrt(np.mean((U1 - U1.mean(1, keepdims=True)) ** 2, 1))
            agg = float(np.sqrt(np.mean((U2.mean(0) - U1.mean(0)) ** 2)) / np.sqrt(np.mean((U1.mean(0) - U1.mean(0).mean()) ** 2)))
            agree[f"{run}:{level}"] = dict(median_rel_rms_diff=float(np.median(d / np.maximum(v, 1e-9))), aggregate_rel_rms_diff=agg)
    res["curve_agreement"] = agree
    for run in res["runs"]:
        for level in res["runs"][run]:
            arr = res["runs"][run][level].pop("_arrays")
            np.savez(os.path.join(CACHE, f"units_{run}_{level}.npz"), **arr)
    json.dump(res, open(os.path.join(CACHE, "units.json"), "w"))
    return res


# ============================================================================ (3) label-free decomposition with growing K
def _fit_sum(x, Y, K, mus, init=None, passes=3):
    """Y [P, T] ~ c + sum_k a_k sigmoid((x - mu_k) / w_k); greedy addition then coordinate refinement. Returns comps, residual frac."""
    comps = list(init or [])
    def basis(cs):
        return np.stack([np.ones_like(x)] + [1 / (1 + np.exp(-(x - m) / w)) for m, w in cs], 1)
    def rss(cs):
        Bm = basis(cs)
        c, *_ = np.linalg.lstsq(Bm, Y.T, rcond=None)
        return float(((Y.T - Bm @ c) ** 2).sum())
    while len(comps) < K:
        best = None
        for w in SIG_W[::2]:
            for m in mus[::2]:
                r = rss(comps + [(m, w)])
                if best is None or r < best[0]:
                    best = (r, (m, w))
        comps.append(best[1])
    for _ in range(passes):
        for k in range(len(comps)):
            best = (rss(comps), comps[k])
            for w in SIG_W:
                for m in mus:
                    cs = comps[:k] + [(m, w)] + comps[k + 1:]
                    r = rss(cs)
                    if r < best[0]:
                        best = (r, (m, w))
            comps[k] = best[1]
    tot = float(((Y - Y.mean(1, keepdims=True)) ** 2).sum())
    return comps, rss(comps) / tot


def decomp(run=REF, Kmax=14, npc=60):
    st, lp = load_lp(run)
    m = st >= LATE0
    st, lp = st[m], lp[m].astype(np.float64)
    x = np.log10(st)
    P = np.exp(lp).mean(0)  # [N, V]
    D = (lp - lp[0][None]) * np.sqrt(P)[None]  # Fisher-weighted change from the start of the late window
    M_ = D.reshape(len(st), -1).T  # [N*V, T]
    U, S, Vt = np.linalg.svd(M_ - M_.mean(1, keepdims=True), full_matrices=False)
    Y = S[:npc, None] * Vt[:npc]
    var_pc = float((S[:npc] ** 2).sum() / (S ** 2).sum())
    # noise floor from the checkpoint-to-checkpoint jitter of the PC time courses (second differences)
    dd = np.diff(Y, 2, axis=1)
    noise_var = float((dd ** 2).sum() / 6 / dd.shape[1] * Y.shape[1])
    tot = float(((Y - Y.mean(1, keepdims=True)) ** 2).sum())
    mus = np.linspace(x[0] - 0.2, x[-1] + 0.2, 60)
    out = dict(run=run, T=len(st), var_in_top_pcs=var_pc, noise_floor_frac=noise_var / tot, K={})
    comps = []
    for K in range(1, Kmax + 1):
        comps, rf = _fit_sum(x, Y, K, mus, init=comps, passes=2)
        # smooth basis with the same number of functions: Chebyshev polynomials of degree 1..K in x
        xs = (x - x.mean()) / (x.max() - x.min()) * 2
        Bp = np.polynomial.chebyshev.chebvander(xs, K)
        c, *_ = np.linalg.lstsq(Bp, Y.T, rcond=None)
        rp = float(((Y.T - Bp @ c) ** 2).sum()) / tot
        W = sorted(4.394 * w for _, w in comps)
        out["K"][K] = dict(resid_frac_sigmoids=rf, resid_frac_poly=rp, widths_dex=[round(v, 3) for v in W],
                           median_width_dex=float(np.median(W)), onsets_dex=sorted(round(m_, 3) for m_, _ in comps))
        log("decomp K", K, round(rf, 4), round(rp, 4), "median width", round(float(np.median(W)), 3))
    json.dump(out, open(os.path.join(CACHE, f"decomp_{run}.json"), "w"))
    return out


# ============================================================================ (4) tracked Tucker directions
def _unfold(p, leg):
    A = p["A"]
    if leg == "out":
        return A.transpose(2, 0, 1).reshape(A.shape[2], -1)
    if leg == "in":
        return A.reshape(A.shape[0], -1)
    if leg == "B":
        B = p["B"]
        return B - B.mean(1, keepdims=True)


def tucker(run=REF, legs=("out", "in", "B")):
    from scipy.optimize import linear_sum_assignment
    st = [s for s in ckpt_steps(run) if s >= 8000]
    out = dict(run=run, legs={})
    for leg in legs:
        prevU = None
        S_tr, OV, U_all = [], [], []
        for s_ in st:
            z = np.load(os.path.join(RESULTS, run, f"ckpt_{s_}.npz"))
            p = {k: np.asarray(z[str(j)], np.float64) for j, k in enumerate(("A", "B", "emb", "h0"))}
            U, S, _ = np.linalg.svd(_unfold(p, leg), full_matrices=False)
            if prevU is None:
                order = np.arange(U.shape[1])
            else:
                O = np.abs(prevU.T @ U)  # [prev k, new j]
                r, c = linear_sum_assignment(-O)
                order = c[np.argsort(r)]
                OV.append(O[np.arange(len(order)), order])
            U, S = U[:, order], S[order]
            if prevU is not None:
                sg = np.sign(np.sum(prevU * U, 0))
                U = U * sg
            prevU = U
            S_tr.append(S)
            U_all.append(U)
        S_tr = np.array(S_tr)  # [T, k] tracked singular values
        np.savez(os.path.join(CACHE, f"tucker_tr_{run}_{leg}.npz"), steps=np.array(st), S=S_tr, OV=np.array(OV), U_last=prevU,
                 U_all=np.array(U_all, np.float32))
        OV = np.array(OV)  # [T-1, k] overlap of each tracked direction with itself at the previous checkpoint
        stA = np.array(st, float)
        m = stA >= LATE0
        x = np.log10(stA[m])
        Y = S_tr[m].T  # [k, T_late]
        mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 120)
        mu, w, D, sse, sse_q, Qfit = sigfit(x, Y, mus)
        rng = np.random.default_rng(1)
        resid = Y - Qfit
        Yn = Qfit + np.array([r_[rng.permutation(len(r_))] for r_ in resid])
        mun, wn, Dn, ssen, sse_qn, _ = sigfit(x, Yn, mus)
        gain, gain_n = 1 - sse / sse_q, 1 - ssen / sse_qn
        thr = np.quantile(gain_n, 0.95)
        noise = np.std(np.diff(resid, axis=1), 1) / np.sqrt(2)
        big = (np.abs(D) > 3 * noise) & (mu > x[0]) & (mu < x[-1])
        loc = big & (gain > thr)
        late_change = Y[:, -1] - Y[:, 0]
        cumrot = 1 - np.prod(OV[m[1:]] ** 2, 0)  # tracked direction's cumulative rotation over the late window
        out["legs"][leg] = dict(
            n=int(len(Y)), n_big=int(big.sum()), n_localised=int(loc.sum()),
            width_dex_quantiles_big=np.quantile(4.394 * w[big], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if big.any() else None,
            null_width_dex_quantiles=np.quantile(4.394 * wn, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
            onset_quantiles_dex=np.quantile(mu[big], [0.1, 0.5, 0.9]).round(3).tolist() if big.any() else None,
            onset_iqr_dex=float(np.subtract(*np.quantile(mu[big], [0.75, 0.25]))) if big.sum() > 4 else None,
            frac_rel_change_late=float(np.mean(np.abs(late_change) / np.maximum(Y[:, 0], 1e-9))),
            median_tracking_overlap=float(np.median(OV[m[1:]])), min_tracking_overlap=float(np.min(OV[m[1:]])),
            cum_rotation_late_quantiles=np.quantile(cumrot, [0.1, 0.5, 0.9]).round(3).tolist(),
            per_direction=dict(mu=mu.tolist(), width_dex=(4.394 * w).tolist(), D=D.tolist(), gain=gain.tolist(), big=big.tolist(),
                               loc=loc.tolist(), s_start=Y[:, 0].tolist(), s_end=Y[:, -1].tolist(), cum_rotation=cumrot.tolist()))
        log(run, leg, {k: v for k, v in out["legs"][leg].items() if k != "per_direction"})
    json.dump(out, open(os.path.join(CACHE, f"tucker_{run}.json"), "w"))
    return out


# ============================================================================ H-tucker (i): time coincidence with localised units
def htucker_time(run=REF, level="context", n_null=200):
    """For each localised unit (window [mu - W/2, mu + W/2] in log10 t), the activity of every tracked Tucker direction inside the
    window: growth |d log sigma| and rotation 1 - overlap^2 per checkpoint interval, summed over the window and divided by that
    direction's late-window mean rate x window width (ratio 1 = no excess). Statistic per unit: the max over directions (each leg)
    of the excess. Null: the same units with their window centres moved to random times in the late window (same widths)."""
    U = np.load(os.path.join(CACHE, f"units_{run}_{level}.npz"))
    loc = U["loc"]
    mu, W = U["mu"][loc], U["W"][loc]
    out = dict(run=run, level=level, n_units=int(loc.sum()), legs={})
    rng = np.random.default_rng(0)
    for leg in ("out", "in", "B"):
        z = np.load(os.path.join(CACHE, f"tucker_tr_{run}_{leg}.npz"))
        st, S, OV = z["steps"].astype(float), z["S"], z["OV"]
        x = np.log10(st)
        xm = 0.5 * (x[1:] + x[:-1])
        late = xm >= np.log10(LATE0)
        grow = np.abs(np.diff(np.log(np.maximum(S, 1e-9)), axis=0))  # [T-1, k]
        rot = 1 - OV ** 2
        res = {}
        for nm, act in (("growth", grow), ("rotation", rot)):
            a_ = act[late]
            xx = xm[late]
            dx = np.gradient(xx)
            rate = a_.sum(0) / (xx[-1] - xx[0])  # mean activity per dex, per direction
            def excess(c, w):
                m = (xx >= c - w / 2) & (xx <= c + w / 2)
                if m.sum() == 0:
                    return np.nan, -1
                e = a_[m].sum(0) / np.maximum(rate * max(w, dx[m].sum()), 1e-12)
                return float(e.max()), int(e.argmax())
            real = np.array([excess(c, w)[0] for c, w in zip(mu, W)])
            nulls = np.array([[excess(rng.uniform(xx[0] + w / 2, xx[-1] - w / 2) if xx[-1] - xx[0] > w else c, w)[0]
                               for c, w in zip(mu, W)] for _ in range(20)])
            res[nm] = dict(median_max_excess=float(np.nanmedian(real)), null_median_max_excess=float(np.nanmedian(nulls)),
                           frac_units_above_null95=float(np.nanmean(real > np.nanquantile(nulls, 0.95, axis=0))),
                           quantiles=np.nanquantile(real, [0.25, 0.5, 0.75]).round(3).tolist(),
                           null_quantiles=np.nanquantile(nulls, [0.25, 0.5, 0.75]).round(3).tolist())
        # aggregate: correlation over time between the density of unit onsets and total Tucker activity
        hist, edges = np.histogram(mu, bins=24, range=(np.log10(LATE0), x[-1]))
        cen = 0.5 * (edges[1:] + edges[:-1])
        tot_g = np.interp(cen, xm[late], np.convolve(grow[late].sum(1), np.ones(5) / 5, "same"))
        tot_r = np.interp(cen, xm[late], np.convolve(rot[late].sum(1), np.ones(5) / 5, "same"))
        res["corr_onset_density_vs_growth"] = float(np.corrcoef(hist, tot_g)[0, 1])
        res["corr_onset_density_vs_rotation"] = float(np.corrcoef(hist, tot_r)[0, 1])
        out["legs"][leg] = res
        log(leg, res)
    json.dump(out, open(os.path.join(CACHE, f"htucker_time_{run}_{level}.json"), "w"))
    return out


def htucker_content(run=REF, level="group", leg="out", n_rand=5):
    """(ii)+(iv) for each localised unit: the tracked out-leg direction k* with the largest activity excess in the unit's window;
    its change over the window, Delta_k = sigma_k(t1) u_k(t1) v_k(t1)^T - sigma_k(t0) u_k(t0) v_k(t0)^T (A unfolded on the
    out-state leg), applied alone to A(t0): cosine of the resulting change in centred log-probs on the unit's contexts with the
    unit's actual change between t0 and t1; vs the same for random other tracked directions and for the full A change.
    Classification: (a) growth if |d log sigma| dominates the change of the rank-1 term, (b) steal/rotation otherwise."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax.numpy as jnp
    import models as M
    U = np.load(os.path.join(CACHE, f"units_{run}_{level}.npz"))
    S_ = np.load(os.path.join(NLC, "sets.npz"))
    G = groups_of(S_) if level == "group" else [np.array([i]) for i in range(len(S_["X"]))]
    loc = np.where(U["loc"])[0]
    z = np.load(os.path.join(CACHE, f"tucker_tr_{run}_{leg}.npz"))
    st, Sg, OV, Ua = z["steps"].astype(float), z["S"], z["OV"], z["U_all"].astype(np.float64)
    x = np.log10(st)
    st_lp, lp = load_lp(run)
    rng = np.random.default_rng(0)
    xm = 0.5 * (x[1:] + x[:-1])
    grow = np.abs(np.diff(np.log(np.maximum(Sg, 1e-9)), axis=0))
    rot = 1 - OV ** 2
    late = xm >= np.log10(LATE0)
    rate = (grow + rot)[late].sum(0) / (xm[late][-1] - xm[late][0])

    def params(s_):
        zz = np.load(os.path.join(RESULTS, run, f"ckpt_{int(s_)}.npz"))
        return {k: np.asarray(zz[str(j)], np.float64) for j, k in enumerate(("A", "B", "emb", "h0"))}

    def rank1(p, i, k):
        Af = p["A"].transpose(2, 0, 1).reshape(64, -1) if leg == "out" else p["A"].reshape(64, -1)
        u = Ua[i, :, k]
        v = u @ Af  # = sigma_k v_k^T
        return np.outer(u, v)

    def fold(Mo):
        return Mo.reshape(64, 64, 32).transpose(1, 2, 0) if leg == "out" else Mo.reshape(64, 32, 64)

    def dlp(p, dA, X):
        q = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
        q2 = dict(q, A=q["A"] + jnp.asarray(dA, jnp.float32))
        a0 = lsm(np.asarray(M.mpslm_apply(q, X, all_positions=False), np.float64))
        a1 = lsm(np.asarray(M.mpslm_apply(q2, X, all_positions=False), np.float64))
        return a1 - a0

    def cosc(a, b):
        a = a - a.mean(-1, keepdims=True)
        b = b - b.mean(-1, keepdims=True)
        return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    rows = []
    for u in loc[:80]:
        c, w = U["mu"][u], U["W"][u]
        i0 = int(np.argmin(np.abs(x - (c - w / 2))))
        i1 = int(np.argmin(np.abs(x - (c + w / 2))))
        if i1 <= i0:
            i1 = min(i0 + 1, len(x) - 1)
        m = np.zeros(len(xm), bool)
        m[i0:i1] = True
        exc = (grow + rot)[m].sum(0) / np.maximum(rate * max(x[i1] - x[i0], 1e-3), 1e-12)
        ks = np.argsort(-exc)
        k = int(ks[0])
        p0, p1 = params(st[i0]), params(st[i1])
        D_k = rank1(p1, i1, k) - rank1(p0, i0, k)
        ctxs = G[u]
        X = jnp.asarray(S_["X"][ctxs])
        j0, j1 = int(np.argmin(np.abs(st_lp - st[i0]))), int(np.argmin(np.abs(st_lp - st[i1])))
        actual = lp[j1][ctxs].astype(np.float64) - lp[j0][ctxs].astype(np.float64)
        eff_k = dlp(p0, fold(D_k), X)
        eff_full = dlp(p0, p1["A"] - p0["A"], X)
        rnd = []
        for kk in rng.choice([q for q in range(64) if q != k], n_rand, replace=False):
            D_r = rank1(p1, i1, int(kk)) - rank1(p0, i0, int(kk))
            rnd.append(cosc(dlp(p0, fold(D_r), X), actual))
        g_part = abs(np.log(Sg[i1, k] / Sg[i0, k]))
        r_part = 1 - abs(float(Ua[i0, :, k] @ Ua[i1, :, k])) ** 2
        rows.append(dict(unit=int(u), mu=float(c), width=float(w), k=k, excess=float(exc[k]), excess_2nd=float(exc[ks[1]]),
                         cos_dir=cosc(eff_k, actual), cos_rand_median=float(np.median(rnd)), cos_full_A=cosc(eff_full, actual),
                         dlogsigma=float(g_part), rotation=float(r_part), cls="a_growth" if g_part ** 2 > r_part else "b_rotation"))
    cd = np.array([r["cos_dir"] for r in rows])
    cr = np.array([r["cos_rand_median"] for r in rows])
    cf = np.array([r["cos_full_A"] for r in rows])
    out = dict(run=run, level=level, leg=leg, n=len(rows), median_cos_dir=float(np.median(cd)), median_cos_random=float(np.median(cr)),
               median_cos_full_A=float(np.median(cf)), frac_dir_beats_random=float(np.mean(cd > cr)),
               frac_growth=float(np.mean([r["cls"] == "a_growth" for r in rows])), rows=rows)
    json.dump(out, open(os.path.join(CACHE, f"htucker_content_{run}_{level}_{leg}.json"), "w"))
    log({k: v for k, v in out.items() if k != "rows"})
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = sys.argv[2:]
    if cmd == "ctx":
        ctx(a[0])
    elif cmd == "units":
        r = units()
        print(json.dumps({k: v for k, v in r.items() if k != "runs"}, indent=0))
        for run, o in r["runs"].items():
            for lev, v in o.items():
                print(run, lev, json.dumps(v))
    elif cmd == "decomp":
        decomp(a[0] if a else REF)
    elif cmd == "hcontent":
        htucker_content(REF, a[0] if a else "group", a[1] if len(a) > 1 else "out")
    elif cmd == "htime":
        htucker_time(REF, a[0] if a else "context")
    elif cmd == "tucker":
        tucker(a[0] if a else REF)
    else:
        raise SystemExit(__doc__)
