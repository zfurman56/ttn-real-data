"""Figure data for the fidelity brief (does the simplified ladder reflect the TinyStories slow regime?).
Sources: report3/data/stuteach.json (students vs same-init TinyStories twins), report3/data/ladder.json (rung checklist rows),
report3/data/_dyn/ladder/rung_<run>.json (_series of the T2 student and its TinyStories twin, same estimators).
-> data.json + data_check.txt.  Run: taskset -c 20 python3 extract.py"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.dirname(HERE)
DATA = os.path.join(R3, "data")
LAD = os.path.join(DATA, "_dyn", "ladder")
CHK = []


def note(*a):
    CHK.append(" ".join(str(x) for x in a))


def kstep(s):
    return float(s.rstrip("k")) * 1e3


D = {}
ST = json.load(open(os.path.join(DATA, "stuteach.json")))
stu = ST["students"]
pt = {r["item"][:2]: r for r in ST["proxy_table"]}

# --- 1. function distance KL(TS twin || student), both T2 seeds, and the TinyStories seed-to-seed reference
fd = {}
for tag, run in (("s0", "r3_st_T2_eps0.1"), ("s1", "r3_st_T2_eps0.1_s1")):
    kl = stu[run]["function_distance_to_ts_twin"]["kl_bits"]
    pts = sorted((kstep(k), v) for k, v in kl.items() if v is not None and kstep(k) >= 10e3)
    fd[tag] = dict(run=run, twin=stu[run]["ts_twin"], steps=[p[0] for p in pts], kl=[p[1] for p in pts])
    note("function distance", tag, run, "twin", stu[run]["ts_twin"], [(int(p[0]), round(p[1], 4)) for p in pts])
row = pt["1d"]
seed = [float(x) for x in row["TS_s0"].split("/")]
fd["ts_seed"] = dict(steps=[20e3, 100e3, 400e3], kl=seed)
note("TS seed-to-seed KL (proxy_table 1d, 20k/100k/400k):", seed, "| T2:", row["T2"], "| T2_s1:", row["T2_s1"])
D["fd"] = fd

# early cascade + per-byte learning order
note("3b cascade vs twin:", pt["3b"]["T2"], "|", pt["3b"]["T2_s1"], "| TS seeds:", pt["3b"]["TS_s0"])
note("1c per-byte t50:", pt["1c"]["T2"], "|", pt["1c"]["T2_s1"])
for it in ("4a", "4c", "4e", "4f", "1e"):
    note(it, pt[it]["item"], "| T2:", pt[it]["T2"], "| T2_s1:", pt[it]["T2_s1"], "| TS_s0:", pt[it]["TS_s0"], "| TS_s1:", pt[it]["TS_s1"],
         "| verdicts:", pt[it]["verdict"].get("T2"), "/", pt[it]["verdict"].get("T2_s1"))

# --- 2. dense student-vs-twin curves (seed 0; identical ladder estimators): memory length and gain beyond 4 bytes
cur = {}
for tag, run in (("student", "r3_st_T2_eps0.1"), ("twin", "r3_a2_chi64_eps0.1_lr0.02")):
    r = json.load(open(os.path.join(LAD, f"rung_{run}.json")))
    s = r["_series"]
    st, ell = np.array(s["steps"], float), np.array(s["ell"], dtype=float)
    gst, G = np.array(s["gain_steps"], float), np.array(s["gain"], dtype=float)
    j4 = list(s["KS"]).index(4)
    m = (st >= 9000) & np.isfinite(ell)
    # thin ell to ~70 log-spaced points
    idx = np.where(m)[0]
    want = np.exp(np.linspace(np.log(st[idx[0]]), np.log(st[idx[-1]]), 70))
    idx = np.unique([idx[np.argmin(np.abs(st[idx] - w))] for w in want])
    mg = gst >= 9000
    cur[tag] = dict(run=run, ell=[st[idx].tolist(), [round(float(v), 4) for v in ell[idx]]],
                    gain4=[gst[mg].tolist(), [round(float(v), 5) for v in G[mg, j4]]])
    note("curves", tag, run, "ell@400k", round(float(ell[-1]), 3), "gain4@400k", round(float(G[-1, j4]), 4))
D["curves"] = cur

# --- 3. ladder strip: main path rungs
rows = {r["rung"]: r for r in json.load(open(os.path.join(DATA, "ladder.json")))["rungs"]}
PATH = [("L1", "TinyStories"), ("L2", "χ-128 teacher"), ("L3", "χ-64 teacher"), ("L5a", "32 classes"), ("L5b", "16 classes"),
        ("L5c", "4 classes"), ("L6", "window 8"), ("L6-c32", "χ 32"), ("L7-gd", "exact GD")]
lad = []
for rid, lab in PATH:
    r = rows[rid]
    c1, c2, c5 = r["C1"], r["C2"], r.get("C5") or {}
    g = c5.get("gain4") or {}
    pref = float(np.log10(g["rms_factor"] / g["rms_shift"])) if g.get("rms_shift") else None
    lad.append(dict(rung=rid, label=lab, V=r["V"], n=r["n"], chi=r["chi"], clock=c2.get("dln_t50_dk"),
                    ell_slope=c1.get("ell_slope_per_decade"), gain4_frac=c1.get("gain4_frac_of_teacher"),
                    eps_verdict=g.get("verdict"), eps_pref=pref, rms_shift=g.get("rms_shift"), rms_factor=g.get("rms_factor")))
    note("rung", rid, lab, "V", r["V"], "n", r["n"], "chi", r["chi"], "clock", round(c2.get("dln_t50_dk"), 3),
         "ell/dec", round(c1.get("ell_slope_per_decade") or 0, 2), "gain4frac", c1.get("gain4_frac_of_teacher"),
         "eps", g.get("verdict"), "log10(rms_rescale/rms_shift)", None if pref is None else round(pref, 3))
r = rows["L7-gd-s1"]
g = r["C5"]["gain4"]
D["bottom_s1"] = dict(eps_pref=float(np.log10(g["rms_factor"] / g["rms_shift"])), eps_verdict=g["verdict"], clock=r["C2"]["dln_t50_dk"])
note("L7-gd-s1 eps", g["verdict"], round(D["bottom_s1"]["eps_pref"], 4), "clock", round(r["C2"]["dln_t50_dk"], 3))
D["ladder"] = lad

json.dump(D, open(os.path.join(HERE, "data.json"), "w"), separators=(",", ":"))
open(os.path.join(HERE, "data_check.txt"), "w").write("\n".join(CHK) + "\n")
print("\n".join(CHK))
