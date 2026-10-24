"""Extract the figure data for the slow-regime evidence page from the cached run metrics (no training, no JAX).
Sources: report3/data/_dyn/ladder/rung_<run>.json (_series), report3/data/_dyn/ladder/m/<run>/s*.npz (twin runs),
report3/data/_dyn/ladder/c3_intervention.json, report3/data/toy.json.  -> page/data.json (+ page/data_check.txt)
Run: taskset -c 20 python3 extract.py"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.dirname(HERE)
LAD = os.path.join(R3, "data", "_dyn", "ladder")
CHK = []


def note(*a):
    CHK.append(" ".join(str(x) for x in a))


def rung(run):
    return json.load(open(os.path.join(LAD, f"rung_{run}.json")))


def series_npz(run, exact):
    """steps, ell, gain matrix (exact gain_x at every checkpoint, or the sampled gain at the gain-grid checkpoints)."""
    od = os.path.join(LAD, "m", run)
    fs = sorted((int(f[1:-4]), f) for f in os.listdir(od) if f.startswith("s") and f.endswith(".npz") and ".tmp" not in f)
    st, ell, gst, G = [], [], [], []
    for s, f in fs:
        z = np.load(os.path.join(od, f))
        lam = z["lyap_s"] if "lyap_s" in z.files else z["lyap_w"]
        g = lam[0] - lam[1]
        st.append(s)
        ell.append(1 / g if g > 1e-6 else np.nan)
        key = "gain_x" if exact else "gain"
        if key in z.files:
            gst.append(s)
            G.append(np.asarray(z[key], float))
    return np.array(st, float), np.array(ell), np.array(gst, float), np.array(G)


def thin(st, *ys, n=90, lo=500):
    """log-spaced subsample for plotting."""
    st = np.asarray(st, float)
    m = st >= lo
    idx = np.where(m)[0]
    if len(idx) > n:
        want = np.exp(np.linspace(np.log(st[idx[0]]), np.log(st[idx[-1]]), n))
        idx = np.unique([idx[np.argmin(np.abs(st[idx] - w))] for w in want])
    out = [st[idx].tolist()]
    for y in ys:
        y = np.asarray(y)
        out.append([None if not np.isfinite(v) else round(float(v), 6) for v in y[idx]])
    return out


def smooth_med(y):
    return np.array([np.median(y[max(0, i - 1):i + 2]) for i in range(len(y))])


def t_at(st, y, level):
    """first time the (3-pt median smoothed) curve reaches level (log-interpolated)."""
    ys = smooth_med(np.asarray(y, float))
    i = np.where(ys >= level)[0]
    if not len(i):
        return None
    i = i[0]
    if i == 0:
        return float(st[0])
    x0, x1, y0, y1 = np.log(st[i - 1]), np.log(st[i]), ys[i - 1], ys[i]
    f = (level - y0) / (y1 - y0) if y1 != y0 else 1.0
    return float(np.exp(x0 + f * (x1 - x0)))


D = {}

# ---------------------------------------------------------------- 1. phenomenon: TinyStories (L1) chi 64, eps 0.1
r = rung("r3_a2_chi64_eps0.1_lr0.02")
s = r["_series"]
st, ce, ell = np.array(s["steps"]), np.array(s["ce"]), np.array(s["ell"], dtype=float)
gst, G, KS = np.array(s["gain_steps"]), np.array(s["gain"], dtype=float), s["KS"]
fin = {k: float(np.mean(G[-3:, j])) for j, k in enumerate(KS)}
D["ts"] = dict(
    run=r["run"], KS=KS,
    loss=thin(st, ce, n=80, lo=200), ell=thin(st, ell, n=80, lo=2000),
    gain=[gst.tolist()] + [[round(float(v), 6) for v in G[:, j]] for j in range(len(KS))],
    gain_final=fin, t50=r["C2"]["t50_by_k"], t90=r["C2"]["t90_by_k"],
    escape_step=r["C0"].get("escape_step_10pct"), plateau_bits=r["C0"]["plateau_bits"], final_bits=r["C0"]["final_bits"],
    ell_at=r["C1"]["ell_at"], ell_slope=r["C1"].get("ell_slope_per_decade_40k_end"), ell_r2=r["C1"].get("ell_r2_log_linear"),
)
note("TS run", r["run"], "escape", r["C0"]["escape_step_10pct"], "plateau", round(r["C0"]["plateau_bits"], 3), "final", round(r["C0"]["final_bits"], 3))
note("TS ell_at", {k: round(v, 2) for k, v in r["C1"]["ell_at"].items()}, "slope/decade", round(r["C1"]["ell_slope_per_decade_40k_end"], 2), "r2", round(r["C1"]["ell_r2_log_linear"], 3))
note("TS t50", r["C2"]["t50_by_k"], "t90", r["C2"]["t90_by_k"], "final gain bits", {k: round(v, 3) for k, v in fin.items()})
# ratio of rank-growth (grown directions) : context
note("TS C0", {k: v for k, v in r["C0"].items() if k != "ce_at"})

# ---------------------------------------------------------------- 2. exact GD vs SGD at the bottom (L7)
out = {}
for tag, run in (("gd", "r3_L7_T2K4w8_c32_gd_eps0.1"), ("sgd", "r3_L7_T2K4w8_c32_sgd_eps0.1")):
    r = rung(run)
    s = r["_series"]
    st, G = np.array(s["gain_steps"]), np.array(s["gain"], dtype=float)
    av = {int(k): v for k, v in r["C1"]["data_gain_beyond_k_exact"].items()}
    frac = np.stack([G[:, j] / av[k] for j, k in enumerate(s["KS"])], 1)
    th = thin(st, *[frac[:, j] for j in range(frac.shape[1])], n=110, lo=1000)
    out[tag] = dict(run=run, KS=s["KS"], frac=th, t50=r["C2"]["t50_by_k"], t90=r["C2"]["t90_by_k"],
                    frac_final=r["C1"]["gain_frac_of_teacher_by_k"], gain4_frac=r["C1"]["gain4_end_over_available"],
                    ell400=r["C1"]["ell_at"]["400k"], ce=thin(np.array(s["steps"]), np.array(s["ce"]), n=80, lo=200),
                    escape=r["C0"]["escape_step_10pct"], final_bits=r["C0"]["final_bits"], avail=av)
    note(tag, run, "t50", r["C2"]["t50_by_k"], "frac gain4", round(r["C1"]["gain4_end_over_available"], 4),
         "ell400", round(r["C1"]["ell_at"]["400k"], 2), "escape", r["C0"]["escape_step_10pct"], "final bits", round(r["C0"]["final_bits"], 5))
g, sg = out["gd"], out["sgd"]
rel = {k: (sg["t50"][k] / g["t50"][k] - 1) for k in g["t50"]}
note("SGD/GD t50 - 1 per k", {k: round(v, 3) for k, v in rel.items()}, "max abs", round(max(abs(v) for v in rel.values()), 3))
note("available info beyond k (bits, exact law)", {k: round(v, 4) for k, v in g["avail"].items()})
D["gdsgd"] = out

# ---------------------------------------------------------------- 3. isolated long-lag dependency (L9 one) vs flat law (L9 flat)
o = {}
for tag, run in (("one", "r3_L9_P9one_c32_gd_eps0.1_T1600"), ("flat", "r3_L9_P9flat_c32_gd_eps0.1"), ("few", "r3_L9_P9few_c32_gd_eps0.1")):
    r = rung(run)
    s = r["_series"]
    st, G = np.array(s["gain_steps"]), np.array(s["gain"], dtype=float)
    av = {int(k): v for k, v in r["C1"]["data_gain_beyond_k_exact"].items()}
    KS = s["KS"]
    fr = {}
    for j, k in enumerate(KS):
        fr[k] = G[:, j] / av[k] if av[k] > 1e-4 else np.full(len(st), np.nan)
    o[tag] = dict(run=run, KS=KS, avail=av, t50=r["C2"]["t50_by_k"], t90=r["C2"]["t90_by_k"],
                  frac=thin(st, *[fr[k] for k in KS], n=110, lo=1000),
                  ce=thin(np.array(s["steps"]), np.array(s["ce"]), n=110, lo=200))
    note(tag, run, "avail", {k: round(v, 4) for k, v in av.items()}, "t50", r["C2"]["t50_by_k"])
st1 = np.array(rung("r3_L9_P9one_c32_gd_eps0.1_T1600")["_series"]["steps"])
ce1 = np.array(rung("r3_L9_P9one_c32_gd_eps0.1_T1600")["_series"]["ce"])
G1 = np.array(rung("r3_L9_P9one_c32_gd_eps0.1_T1600")["_series"]["gain"], dtype=float)
m = st1 >= 11000
note("P9one ce at 11k", ce1[np.argmin(abs(st1 - 11000))], "at 1.6M", ce1[-1], "max-min over [11k,1.6M]", float(ce1[m].max() - ce1[m].min()),
     "max |gain| over [11k,1.6M] (bits)", float(np.abs(G1[m]).max()), "gain5 final", G1[-1, 4], "final step", st1[-1])
note("P9one ce range [20k,1.6M]", float(ce1[st1 >= 20000].max() - ce1[st1 >= 20000].min()), "max |gain| [20k,1.6M]", float(np.abs(G1[st1 >= 20000]).max()))
D["iso"] = o

# ---------------------------------------------------------------- 4. exact toy: lag-2 alone vs with lag 1, across eps
T = json.load(open(os.path.join(R3, "data", "toy.json")))["escape"]
rows = []
for a, b in zip(T["v4_lag2_uniform"]["rows"], T["v4_lag12_uniform"]["rows"]):
    assert a["eps"] == b["eps"]
    t2a = a["t_half"][0]
    rows.append(dict(eps=a["eps"], lag2_alone=(None if not np.isfinite(t2a) else t2a), lag2_alone_tau_end=a["tau_end"],
                     lag2_alone_m_final=a["m_final"][0], lag1=b["t_half"][0], lag2_with=b["t_half"][1],
                     delay=b["t_half"][1] - b["t_half"][0]))
chi4 = [dict(eps=x["eps"], lag1=x["t_half"][0], lag2_with=x["t_half"][1], delay=x["t_half"][1] - x["t_half"][0]) for x in T["v4_lag12_chi4_uniform"]["rows"]]
D["toy"] = dict(rows=rows, chi4=chi4, slope_ln_delay=T["v4_lag12_uniform"]["slope_ln_delay"],
                slope_lag2_alone=T["v4_lag2_uniform"]["slope_mode0"], local_slopes_alone=T["v4_lag2_uniform"]["local_slopes_mode0"])
for x in rows:
    sp = (x["lag2_alone"] / x["lag2_with"]) if x["lag2_alone"] else None
    note("toy eps", x["eps"], "lag2 alone", x["lag2_alone"], "(tau_end", x["lag2_alone_tau_end"], ") lag1", round(x["lag1"], 1),
         "lag2 with", round(x["lag2_with"], 1), "delay", round(x["delay"], 1), "speedup", None if sp is None else round(sp, 1))
note("toy chi4 delays", [(x["eps"], round(x["delay"], 1)) for x in chi4], "slope ln delay chi3", round(T["v4_lag12_uniform"]["slope_ln_delay"], 3))

# ---------------------------------------------------------------- 5. strength intervention at L7
c3 = json.load(open(os.path.join(LAD, "c3_intervention.json")))
runs = []
for run, x in c3["runs"].items():
    ser = np.array(x["_series"])
    y = ser[:, 1] / x["beta"]
    runs.append(dict(beta=x["beta"], t25=x["t25"], t50=x["t50"], t90=x["t90"], final_over_beta=x["final_over_beta"],
                     curve=thin(ser[:, 0], y, n=90, lo=1000)))
runs.sort(key=lambda z: z["beta"])
D["beta"] = dict(runs=runs, exp_t50=c3["exponent_t50"], exp_t90=c3["exponent_t90"], exp_t25=c3["exponent_t25"],
                 base_natural_t50=c3["base_natural_t50"], base_law_amplitude=c3["base_law_amplitude"])
note("beta runs", [(z["beta"], z["t50"], z["t90"], round(z["final_over_beta"], 3)) for z in runs], "exp t50", round(c3["exponent_t50"], 3),
     "exp t90", round(c3["exponent_t90"], 3))
b = [z["beta"] for z in runs if z["t50"]]
t5 = [z["t50"] for z in runs if z["t50"]]
note("t50 ratio beta 0.05->0.1, 0.1->0.2, 0.2->0.4:", [round(t5[i] / t5[i + 1], 2) for i in range(len(t5) - 1)])
t9 = [z["t90"] for z in runs if z["t90"]]
note("t90 ratio per doubling:", [round(t9[i] / t9[i + 1], 2) for i in range(len(t9) - 1)])

# ---------------------------------------------------------------- 6. eps signature: TinyStories vs bottom rung, gain4 twins
def twin_curves(run_a, run_b, exact):
    sa, _, ga_st, Ga = series_npz(run_a, exact)
    sb, _, gb_st, Gb = series_npz(run_b, exact)
    j = 3  # k = 4 (KS start at 1 for exact; sampled KS [1,2,3,4,6,8] -> index 3 too)
    return ga_st, Ga[:, j], gb_st, Gb[:, j]


def ratio_curve(ta, ya, tb, yb, lo=30e3, hi=400e3, n=24):
    """at matched gain level y: ratio t_b(y) / t_a(y) and difference t_b(y) - t_a(y), for levels reached by both within [lo, hi] of a."""
    ya_s, yb_s = smooth_med(ya), smooth_med(yb)
    ylo = np.interp(np.log(lo), np.log(ta), ya_s)
    yhi = min(np.interp(np.log(hi), np.log(ta), ya_s), yb_s.max(), ya_s.max())
    out = []
    for lev in np.linspace(ylo, yhi * 0.995, n):
        t1, t2 = t_at(ta, ya, lev), t_at(tb, yb, lev)
        if t1 and t2:
            out.append(dict(level=float(lev), ta=t1, tb=t2, ratio=t2 / t1, diff=t2 - t1))
    return out


E = {}
for tag, a, b2, exact in (("ts", "r3_a2_chi64_eps0.1_lr0.02", "r3_a2_chi64_eps0.03_lr0.02", False),
                          ("bot", "r3_L7_T2K4w8_c32_gd_eps0.1", "r3_L7_T2K4w8_c32_gd_eps0.03", True),
                          ("bot_s1", "r3_L7_T2K4w8_c32_gd_eps0.1_s1", "r3_L7_T2K4w8_c32_gd_eps0.03_s1", True)):
    ta, ya, tb, yb = twin_curves(a, b2, exact)
    rc = ratio_curve(ta, ya, tb, yb)
    c5 = rung(a).get("C5", {}).get("gain4", {})
    E[tag] = dict(a=a, b=b2, curve_a=thin(ta, ya, n=60, lo=1000), curve_b=thin(tb, yb, n=60, lo=1000), ratio=rc, c5=c5)
    note("eps", tag, "C5 gain4", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c5.items()})
    note("   matched-level ratio t(0.03)/t(0.1):", [(round(x["ta"] / 1000, 1), round(x["ratio"], 2), round(x["diff"] / 1000, 1)) for x in rc[::3]])
D["eps"] = E

json.dump(D, open(os.path.join(HERE, "data.json"), "w"), separators=(",", ":"))
open(os.path.join(HERE, "data_check.txt"), "w").write("\n".join(CHK) + "\n")
print("\n".join(CHK))
print("data.json", os.path.getsize(os.path.join(HERE, "data.json")), "bytes")


# ---------------------------------------------------------------- 7. TinyStories memory length (contiguous val text, QR Lyapunov) for 3 init scales + 1.2M base
L = json.load(open(os.path.join(R3, "data", "slow.json")))["T2_lyapunov"]
TL = {}
for tag, run in (("e0.1", "r3_a2_chi64_eps0.1_lr0.02"), ("e0.03", "r3_a2_chi64_eps0.03_lr0.02"), ("e0.01", "r3_a2_chi64_eps0.01_lr0.02"),
                 ("base", "r3_c_base")):
    x = L["runs"][run]
    st, el = np.array(x["steps"], float), np.array(x["ell"], float)
    m = st >= x.get("t_escape_minell", 0)
    TL[tag] = dict(run=run, ell=thin(st[m], el[m], n=120, lo=1000), t_escape_minell=x.get("t_escape_minell"), ell_at=x["ell_at"],
                   slope=x["growth_fits_t_ge_40k"]["log_slope_bytes_per_decade"], r2=x["growth_fits_t_ge_40k"]["log_R2"])
    note("TS ell", tag, run, "escape(min ell)", x.get("t_escape_minell"), "ell_at", {k: round(v, 2) for k, v in x["ell_at"].items()},
         "slope/decade", round(x["growth_fits_t_ge_40k"]["log_slope_bytes_per_decade"], 3), "R2", round(x["growth_fits_t_ge_40k"]["log_R2"], 3))
TL["eps_collapse"] = L["eps_collapse"]
note("TS ell eps collapse", json.dumps(L["eps_collapse"]))


def mono(y, w=7):
    """running median then running max: a monotone version for level-crossing times."""
    y = np.asarray(y, float)
    s = np.array([np.nanmedian(y[max(0, i - w // 2):i + w // 2 + 1]) for i in range(len(y))])
    return np.maximum.accumulate(np.nan_to_num(s, nan=-np.inf))


def ratio_mono(ta, ya, tb, yb, lo, hi, n=28):
    A, B = mono(ya), mono(yb)
    ylo = np.interp(np.log(lo), np.log(ta), A)
    yhi = min(np.interp(np.log(hi), np.log(ta), A), B.max())
    out = []
    for lev in np.linspace(ylo, yhi, n):
        i, j = np.where(A >= lev)[0], np.where(B >= lev)[0]
        if len(i) and len(j):
            out.append(dict(level=float(lev), ta=float(ta[i[0]]), tb=float(tb[j[0]]), ratio=float(tb[j[0]] / ta[i[0]])))
    return out


RT = {}
a = L["runs"]["r3_a2_chi64_eps0.1_lr0.02"]
for e in ("0.03", "0.01"):
    b_ = L["runs"][f"r3_a2_chi64_eps{e}_lr0.02"]
    ta, ya = np.array(a["steps"], float), np.array(a["ell"], float)
    tb, yb = np.array(b_["steps"], float), np.array(b_["ell"], float)
    ma, mb = ta >= 20000, tb >= 20000
    RT[f"ts_ell_{e}"] = ratio_mono(ta[ma], ya[ma], tb[mb], yb[mb], 25e3, 400e3)
for tag, a_, b_ in (("bot_gain4_0.03_s0", "r3_L7_T2K4w8_c32_gd_eps0.1", "r3_L7_T2K4w8_c32_gd_eps0.03"),
                    ("bot_gain4_0.03_s1", "r3_L7_T2K4w8_c32_gd_eps0.1_s1", "r3_L7_T2K4w8_c32_gd_eps0.03_s1"),
                    ("ts_gain4_0.03", "r3_a2_chi64_eps0.1_lr0.02", "r3_a2_chi64_eps0.03_lr0.02")):
    ta, ya, tb, yb = twin_curves(a_, b_, tag.startswith("bot"))
    ma, mb = ta >= 10000, tb >= 10000
    RT[tag] = ratio_mono(ta[ma], ya[ma], tb[mb], yb[mb], 25e3, 400e3)
for k, v in RT.items():
    note("ratio", k, [(round(x["ta"] / 1e3, 1), round(x["ratio"], 2)) for x in v[::3]])
# escape times (early cascade) for comparison: TS (bpb plateau end) and bottom (10% drop)
note("log(1/eps) ratios", round(np.log(1 / 0.03) / np.log(10), 3), round(np.log(100) / np.log(10), 3))
note("TS escape (min ell) times", {k: TL[k]["t_escape_minell"] for k in ("e0.1", "e0.03", "e0.01")})
note("bottom C5 escape ratio s0", rung("r3_L7_T2K4w8_c32_gd_eps0.1")["C5"]["escape_ratio"], "s1", rung("r3_L7_T2K4w8_c32_gd_eps0.1_s1")["C5"]["escape_ratio"])
D["ts_ell"] = TL
D["ratios"] = RT

# P9flat: when is every lag > 99% learned?
r = rung("r3_L9_P9flat_c32_gd_eps0.1")
s = r["_series"]
st, G = np.array(s["gain_steps"]), np.array(s["gain"], dtype=float)
av = {int(k): v for k, v in r["C1"]["data_gain_beyond_k_exact"].items()}
fr = np.stack([G[:, j] / av[k] for j, k in enumerate(s["KS"])], 1)
for q in (0.9, 0.95, 0.99):
    ok = np.where((fr >= q).all(1))[0]
    note("P9flat all k >= ", q, "at step", st[ok[0]] if len(ok) else None)
note("P9flat final frac", np.round(fr[-1], 4).tolist())
r = rung("r3_L9_P9few_c32_gd_eps0.1")
note("P9few C4", r.get("C4"))
note("P9few s1 C4", rung("r3_L9_P9few_c32_gd_eps0.1_s1").get("C4"))

json.dump(D, open(os.path.join(HERE, "data.json"), "w"), separators=(",", ":"))
open(os.path.join(HERE, "data_check.txt"), "w").write("\n".join(CHK) + "\n")
print("\n".join(CHK[-30:]))
print("data.json", os.path.getsize(os.path.join(HERE, "data.json")), "bytes")
