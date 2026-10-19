"""H-dmft: real-size SGD chi ladder (report3/SLOW_PLAN.md). Runs r3_x_chi{16,32,128}_s{0,1} (exact r3_a2 recipe) + chi 64
(r3_a2_chi64_eps0.1_lr0.02 = s0, r3_d_base_s1 = s1). Predictions pre-registered in slow.json['DMFT_prereg'].

python report3/slow_dmft.py agg RUN          CPU: aggregate metrics (bpb, gain4, reset, priming; slow.Evaluator) + Lyapunov l per checkpoint
python report3/slow_dmft.py spec RUN         CPU: A out-leg singular values and |eig| of M_x (4 frequent bytes) per checkpoint
python report3/slow_dmft.py ctx RUN          CPU: log-probs of the 5,000 contexts (slow_hmany.ctx)
python report3/slow_dmft.py analyse          CPU -> slow.json['DMFT'] (+ notes)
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
CACHE = os.path.join(HERE, "data", "_dyn", "slow", "dmft")
SLOWJ = os.path.join(HERE, "data", "slow.json")
CHIS = (16, 32, 64, 128)


def run_name(chi, seed):
    if chi == 64:
        return "r3_a2_chi64_eps0.1_lr0.02" if seed == 0 else "r3_d_base_s1"
    return f"r3_x_chi{chi}_s{seed}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def pick(st, n, lo):
    st = [s for s in st if s >= lo]
    lt = np.log(st)
    return sorted({st[int(np.argmin(np.abs(lt - v)))] for v in np.linspace(lt[0], lt[-1], n)})


def load_np(run, st):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
    return {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}


# ============================================================================ per-run measurements
def agg(run, n=60):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax.numpy as jnp
    import models as M
    import slow as SL
    os.makedirs(CACHE, exist_ok=True)
    S = SL.sets()
    ev = SL.Evaluator(S)
    import jax
    zj = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    rows = []
    for st in pick(ckpt_steps(run), n, 2000):
        p = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, st).items()}
        m = ev.metrics(lambda X: zj(p, jnp.asarray(X)))
        ly = SL._lyap_one((run, st, 8200))
        rows.append(dict(step=st, bpb=m["bpb"], gain4=m["gain4"], reset=m["reset"], prime=m["prime"], ell=1 / ly["g"], g=ly["g"],
                         lyap=ly["lyap"]))
    json.dump(rows, open(os.path.join(CACHE, f"agg_{run}.json"), "w"))
    log(run, "agg", len(rows))


FREQ_BYTES = (" ", "e", "t", "a")


def spec(run):
    voc = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
    ids = [voc.index(c) for c in FREQ_BYTES]
    out = []
    for st in [s for s in ckpt_steps(run)]:
        p = load_np(run, st)
        A = p["A"]
        chi = A.shape[0]
        so = np.linalg.svd(A.transpose(2, 0, 1).reshape(chi, -1), compute_uv=False)
        si = np.linalg.svd(A.reshape(chi, -1), compute_uv=False)
        L = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
        L = L / np.linalg.norm(L, axis=1, keepdims=True)
        ev = {c: np.sort(np.abs(np.linalg.eigvals(np.einsum("j,ijk->ik", L[i], A))))[::-1].tolist() for c, i in zip(FREQ_BYTES, ids)}
        out.append(dict(step=st, sv_out=so.tolist(), sv_in=si.tolist(), eig=ev))
    json.dump(out, open(os.path.join(CACHE, f"spec_{run}.json"), "w"))
    log(run, "spec", len(out))


def ctx(run):
    import slow_hmany as H
    H.CACHE = os.path.join(CACHE)
    H.ctx(run)


# ============================================================================ analysis
def _interp(st, y, grid):
    return np.interp(np.log(grid), np.log(st), y)


def seed_spread():
    out = {}
    grid = np.exp(np.linspace(np.log(30000), np.log(400000), 40))
    for chi in CHIS:
        r0, r1 = run_name(chi, 0), run_name(chi, 1)
        f0, f1 = os.path.join(CACHE, f"agg_{r0}.json"), os.path.join(CACHE, f"agg_{r1}.json")
        if not (os.path.exists(f0) and os.path.exists(f1)):
            continue
        A0, A1 = json.load(open(f0)), json.load(open(f1))
        o = {}
        for k in ("bpb", "gain4", "reset", "prime", "ell"):
            y0 = _interp(np.array([r["step"] for r in A0], float), np.array([r[k] for r in A0]), grid)
            y1 = _interp(np.array([r["step"] for r in A1], float), np.array([r[k] for r in A1]), grid)
            o[k] = dict(var=float(np.mean((y0 - y1) ** 2) / 2), mean_final=float((y0[-1] + y1[-1]) / 2),
                        mean_curve_s0=y0.round(4).tolist(), mean_curve_s1=y1.round(4).tolist())
        out[chi] = o
    fit = {}
    chis = sorted(out)
    if len(chis) >= 3:
        for k in ("bpb", "gain4", "reset", "prime", "ell"):
            v = np.array([out[c][k]["var"] for c in chis])
            fit[k] = float(np.polyfit(np.log(chis), np.log(np.maximum(v, 1e-30)), 1)[0])
    return dict(per_chi=out, var_exponent=fit, grid=grid.tolist())


def units_pair():
    import slow_hmany as H
    out = {}
    S_ = np.load(os.path.join(H.NLC, "sets.npz"))
    G = H.groups_of(S_)
    for chi in CHIS:
        curves = {}
        for sd in (0, 1):
            run = run_name(chi, sd)
            if run == H.REF:
                st, B, _ = H.unit_curves(run)
            else:
                fn = os.path.join(CACHE, f"lp_{run}.npz") if chi != 64 else os.path.join(H.CACHE, f"lp_{run}.npz")
                if not os.path.exists(fn):
                    break
                z = np.load(fn)
                st, lp = z["steps"], z["lp"].astype(np.float32)
                m = st >= H.LATE0
                st, lp = st[m], lp[m]
                B = (-lp[:, np.arange(len(S_["Y"])), S_["Y"]] / np.log(2)).T
            curves[sd] = (st, B)
        if len(curves) < 2:
            continue
        stR = curves[0][0]
        x = np.log10(stR)
        mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 120)
        rng = np.random.default_rng(0)
        o = {}
        for level in ("context", "group"):
            res = {}
            for sd in (0, 1):
                st, B = curves[sd]
                Bi = np.array([np.interp(x, np.log10(st), b) for b in B])
                Yu = Bi if level == "context" else np.array([Bi[g].mean(0) for g in G])
                mu, w, D, sse, sse_q, Qfit = H.sigfit(x, Yu, mus)
                resid = Yu - Qfit
                Yn = Qfit + np.array([r_[rng.permutation(len(r_))] for r_ in resid])
                F_ = np.fft.rfft(resid, axis=1)
                ph = np.exp(2j * np.pi * rng.uniform(size=F_.shape))
                ph[:, 0] = 1
                Yp = Qfit + np.fft.irfft(np.abs(F_) * ph, n=resid.shape[1], axis=1)
                gn, gp = H.sigfit(x, Yn, mus), H.sigfit(x, Yp, mus)
                thr = max(np.quantile(1 - gn[3] / np.maximum(gn[4], 1e-30), 0.95), np.quantile(1 - gp[3] / np.maximum(gp[4], 1e-30), 0.95))
                noise = np.std(np.diff(resid, axis=1), 1) / np.sqrt(2)
                big = (np.abs(D) > 3 * noise) & (mu > x[0]) & (mu < x[-1])
                loc = big & (1 - sse / np.maximum(sse_q, 1e-30) > thr)
                res[sd] = dict(mu=mu, W=4.394 * w, D=D, big=big, loc=loc)
            a, b = res[0], res[1]
            mb = a["big"] & b["big"]
            ml = a["loc"] & b["loc"]
            o[level] = dict(frac_big=float(a["big"].mean()), frac_loc_of_big=float(a["loc"].sum() / max(a["big"].sum(), 1)),
                            width_med_loc=float(np.median(a["W"][a["loc"]])) if a["loc"].any() else None,
                            width_q=np.quantile(a["W"][a["loc"]], [0.1, 0.5, 0.9]).round(3).tolist() if a["loc"].any() else None,
                            onset_iqr=float(np.subtract(*np.quantile(a["mu"][a["big"]], [0.75, 0.25]))) if a["big"].sum() > 4 else None,
                            corr_mu_seeds=float(np.corrcoef(a["mu"][mb], b["mu"][mb])[0, 1]) if mb.sum() > 5 else None,
                            corr_D_seeds=float(np.corrcoef(a["D"][mb], b["D"][mb])[0, 1]) if mb.sum() > 5 else None,
                            median_abs_dmu=float(np.median(np.abs(a["mu"][mb] - b["mu"][mb]))) if mb.any() else None,
                            n_both_loc=int(ml.sum()),
                            median_abs_dmu_loc=float(np.median(np.abs(a["mu"][ml] - b["mu"][ml]))) if ml.any() else None)
        out[chi] = o
    return out


def spectra_analysis():
    out = {}
    Q = np.linspace(0.02, 0.98, 25)
    data = {}
    for chi in CHIS:
        fn = os.path.join(CACHE, f"spec_{run_name(chi, 0)}.json")
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))
        st = np.array([r["step"] for r in R], float)
        qo = np.array([np.quantile(r["sv_out"], Q) for r in R])
        qe = np.array([np.quantile(r["eig"][" "], Q) for r in R])
        data[chi] = (st, qo, qe)
        # smoothness of the bulk: localisation of quantile trajectories (sigmoid vs quadratic, late window)
        import slow_hmany as H
        m = st >= 30000
        x = np.log10(st[m])
        mus = np.linspace(x[0] - 0.3, x[-1] + 0.3, 80)
        mu, w, D, sse, sse_q, _ = H.sigfit(x, qo[m].T, mus)
        out[chi] = dict(sv_out_quantiles_end=qo[-1].round(3).tolist(), median_width_dex_sv_quantiles=float(np.median(4.394 * w)),
                        frac_quantiles_sigmoid_gain_gt_0p5=float(np.mean(1 - sse / np.maximum(sse_q, 1e-30) > 0.5)),
                        bulk_rel_change_late=float(np.median(np.abs(qo[-1] - qo[m][0]) / qo[m][0])))
    # collapse onto chi = 64 under t -> t chi^a_t, amplitude -> amp chi^a_amp
    if 64 in data:
        st0, q0, e0 = data[64]
        best = {}
        for chi, (st, q, e) in data.items():
            if chi == 64:
                continue
            res = []
            for at in np.linspace(-1, 1, 41):
                for aa in np.linspace(-1, 1, 41):
                    ts = st * (chi / 64) ** at
                    m = (ts >= 30000) & (ts <= st0[-1]) & (st >= 30000)
                    if m.sum() < 5:
                        continue
                    qr = np.stack([np.interp(np.log(ts[m]), np.log(st0), q0[:, k]) for k in range(len(Q))], 1)
                    qs = q[m] * (chi / 64) ** aa
                    res.append((float(np.sqrt(np.mean((np.log(qs) - np.log(qr)) ** 2))), at, aa))
            res.sort()
            best[chi] = dict(rms_log=res[0][0], a_time=res[0][1], a_amp=res[0][2],
                             rms_log_no_rescale=float(min(r_[0] for r_ in res if abs(r_[1]) < 1e-9 and abs(r_[2]) < 1e-9)) if any(abs(r_[1]) < 1e-9 and abs(r_[2]) < 1e-9 for r_ in res) else None)
        out["collapse_vs_chi64"] = best
    return out


def early_cascade():
    out = {}
    for chi in CHIS:
        fn = os.path.join(CACHE, f"spec_{run_name(chi, 0)}.json")
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))
        st = np.array([r["step"] for r in R], float)
        S = np.array([r["sv_out"] for r in R])
        e0 = S[0].max()
        t125, t15 = [], []
        for k in range(S.shape[1]):
            a = np.where(S[:, k] > 1.25 * e0)[0]
            b = np.where(S[:, k] > 1.5 * e0)[0]
            t125.append(st[a[0]] if len(a) else np.nan)
            t15.append(st[b[0]] if len(b) else np.nan)
        t125, t15 = np.array(t125), np.array(t15)
        ok = np.isfinite(t15) & np.isfinite(t125)
        rise = np.log10(t15[ok]) - np.log10(np.maximum(t125[ok], 1))
        order = np.argsort(t15[ok])
        ts = np.log10(t15[ok][order])
        gaps = np.diff(ts)
        sep = rise[order][:-1] < gaps
        early = ts < np.log10(30000)
        out[chi] = dict(n_increments=int(ok.sum()), n_early=int(early.sum()), n_separable_early=int(sep[early[:-1]].sum()),
                        frac_separable_first10=float(sep[:10].mean()) if len(sep) >= 10 else None,
                        median_rise_dex_first10=float(np.median(rise[order][:10])) if ok.sum() >= 10 else None,
                        first_increment=float(t15[ok].min()))
    return out


def analyse():
    S = json.load(open(SLOWJ))
    res = dict(seed_spread=seed_spread(), units=units_pair(), spectra=spectra_analysis(), early=early_cascade())
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    S["DMFT"] = conv(res)
    json.dump(S, open(SLOWJ, "w"))
    print(json.dumps({k: v for k, v in conv(res).items() if k != "seed_spread"}, indent=0)[:6000])
    print(json.dumps({c: {k: round(v["var"], 6) for k, v in o.items()} for c, o in conv(res)["seed_spread"]["per_chi"].items()}))
    print("var exponents", res["seed_spread"]["var_exponent"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = sys.argv[2:]
    if cmd == "agg":
        agg(a[0])
    elif cmd == "spec":
        spec(a[0])
    elif cmd == "ctx":
        ctx(a[0])
    elif cmd == "analyse":
        analyse()
    else:
        raise SystemExit(__doc__)
