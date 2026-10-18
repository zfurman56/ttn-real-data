"""Quanta of the regime runs (report 3, A2): Tucker-rank increments of the chain core, their signatures, feature placement.

python report3/quanta.py [run ...]          (default: every report3/data/dyn/r3_a2_chi64_eps*_lr0.02.json present)
  -> report3/data/quanta.json

Reads only dyn_measure.py output (report3/data/dyn/<run>.json) plus, for the Gramian checks, the checkpoints
results/<run>/ckpt_<step>.npz (read-only; skipped if absent). CPU, numpy only.

1. increments: Tucker rank per leg (A_in, A_leg, A_out, emb_c, B) per checkpoint under several rules
     max<c>   s > c * max s(step 0)                (dyn_measure's rule; sensitive to step-0 outliers such as the h0 direction of A_in)
     edge<c>  s > c * e0, e0 = s(step 0)[n // 10]  (robust bulk edge: 90th-percentile step-0 SV)
     bulkfit  moving-bulk elbow: SVs > 1.5 x the current bulk edge, the edge being the log-linear fit of the bottom half of the
              spectrum at that checkpoint extrapolated to index n // 10 (counts only separation from the drifting bulk; valid < n/2)
     depart   SV index i has left the bulk (s_i > 1.2 e0), grows over the next 3 checkpoints and later exceeds 1.5 e0
     abs      s > 1.5 e0 of the eps = 0.1 run (an absolute level, for cross-eps timing)
   rank k is "reached" at the first checkpoint from which the count stays >= k for 2 more checkpoints.
   The same rules on the min-norm-gauge spectra (spec_min) as a gauge check.
2. signatures: increments of the primary rule (edge1.5) at the same checkpoint form a cluster; its window runs from the midpoint
   to the previous cluster to the midpoint to the next one. Signature = change across the window of per-target-byte bits
   (as a fraction of each byte's total drop), lag info j = 0..4, reset_space, quote probe, output-spectrum log SVs.
   Windows are clustered (cosine, average linkage) on the byte-fraction profile minus its mean; labels from the top bytes.
   Per byte: t10 / t50 / t90 of its loss drop, log-width, share of the drop in its top-3 windows.
3. features: t10 / t50 / t90 of lag-j memory, reset_space, quote probe; increments in the same window; reset_space vs rank changes,
   and an eigenvalue-vs-eigenvector decomposition of the bond Gramians' change (from checkpoints).
4. chi-ladder: run loss when rank k is first reached vs the chi = k ladder loss (r3_a1_chain_chi*).
5. across eps: increment order (leg labels, signature labels) and times vs log(1/eps).
6. A_out vs A_in asymmetry: thresholds, Gramian identity P = G_out + h0 h0^T = G_in + B B^T + D (train.chain_charges).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import kendalltau, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DYN = os.path.join(HERE, "data", "dyn")
OUT = os.path.join(HERE, "data", "quanta.json")
RESULTS = os.path.join(ROOT, "results")
LEGS = ("A_in", "A_leg", "A_out", "emb_c", "B")
SHORT = {"A_in": "I", "A_leg": "L", "A_out": "O", "emb_c": "E", "B": "B"}
RULES = ("max1.25", "max1.5", "max2", "edge1.25", "edge1.5", "edge2", "bulkfit", "depart", "abs")
PRIMARY = "edge1.5"
LADDER_CHI = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
VOCAB = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
DISP = {"<eos>": "¶", "<unk>": "¿", "\n": "↵", " ": "␣", "\x80": "˙", "\x93": "–", "\x99": "’", "\x9c": "“", "\x9d": "”"}
NAMES = [DISP.get(c, c) for c in VOCAB]


def r3(x):
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r3(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.4g}")
    if isinstance(x, np.ndarray):
        return r3(x.tolist())
    return x


def byte_class(c):
    if c.isalpha() and c.isascii():
        return "vowel" if c.lower() in "aeiou" else ("capital" if c.isupper() else "consonant")
    return {" ": "space", "\n": "newline", "<eos>": "newline", ".": "sentence", "!": "sentence", "?": "sentence",
            '"': "quote", "\x9c": "quote", "\x9d": "quote", ",": "comma", ";": "comma", ":": "comma"}.get(c, "other")


# ============================================================================================ load
def load(run):
    d = json.load(open(os.path.join(DYN, f"{run}.json")))
    t = dict(run=run, d=d, steps=np.asarray(d["steps"], float), eps=d["cfg"]["init_scale"])
    for key in ("spec", "spec_min"):
        if key in d:
            idx = np.asarray(d[key]["idx"])
            assert len(idx) == len(t["steps"]), f"{run}: {key} not on every checkpoint"
            t[key] = {l: np.array([np.asarray(s, float) for s in d[key]["sv"][l]]) for l in LEGS + ("h0",)}
    t["bpb"] = np.asarray(d["bpb_t8"], float)
    bb = d["byte_bits"]
    keep = [i for i in range(len(bb[0])) if all(o is not None and o[i] is not None for o in bb)]
    t["bytes"] = keep
    t["byte_bits"] = np.array([[o[i] for i in keep] for o in bb], float)
    t["byte_n"] = np.asarray(d["byte_n"])[keep]
    t["lag"] = np.array(d["lag_info"], float)
    for k in ("reset_space", "reset_newline", "quote_bacc", "quote_info"):
        t[k] = np.array([np.nan if v is None else v for v in d[k]], float)
    t["out1"] = np.array(d["out1"], float)
    t["charge"] = np.array(d["charge_rel"], float)
    t["excess_norm"] = np.asarray(d.get("excess_norm", [np.nan] * len(t["steps"])), float)
    return t


# ============================================================================================ 1. rank rules
def edge0(S0):
    return float(S0[len(S0) // 10])


def bulkfit_count(s):
    n = len(s)
    i = np.arange(n // 2, n - 2)
    y = np.log(np.maximum(s[i], 1e-12))
    b, a = np.polyfit(i, y, 1)
    e_t = np.exp(a + b * (n // 10))
    return int(min((s > 1.5 * e_t).sum(), n // 2))


def counts(S, rule, abs_thr=None):
    """Per-checkpoint rank count of a spectrum series S [T, n] under a rule."""
    S0 = S[0]
    e0 = edge0(S0)
    if rule.startswith("max"):
        return (S > float(rule[3:]) * S0.max()).sum(1)
    if rule.startswith("edge"):
        return (S > float(rule[4:]) * e0).sum(1)
    if rule == "abs":
        return (S > abs_thr).sum(1)
    if rule == "bulkfit":
        return np.array([bulkfit_count(s) for s in S])
    if rule == "depart":
        T, n = S.shape
        out = np.zeros(T, int)
        later_max = np.maximum.accumulate(S[::-1], 0)[::-1]
        for i in range(n):
            for k in range(T):
                if S[k, i] > 1.2 * e0 and later_max[k, i] > 1.5 * e0 and all(S[min(k + m, T - 1), i] >= S[k, i] * (1 - 1e-3) for m in (1, 2, 3)):
                    out[k:] += 1
                    break
        return out
    raise ValueError(rule)


def first_reach(c):
    """k -> first checkpoint index from which count >= k for the next 2 checkpoints (or to the end)."""
    T = len(c)
    res = {}
    for k in range(1, int(c.max()) + 1):
        for i in range(T):
            if all(c[j] >= k for j in range(i, min(i + 3, T))):
                res[k] = i
                break
    return res


def increments(t, key="spec", rule=PRIMARY, abs_thr=None):
    ev = []
    for leg in LEGS:
        S = t[key][leg]
        c = counts(S, rule, None if abs_thr is None else abs_thr[leg])
        for k, i in first_reach(c).items():
            ev.append(dict(leg=leg, k=k, i=i, step=float(t["steps"][i])))
    ev.sort(key=lambda e: (e["i"], LEGS.index(e["leg"]), e["k"]))
    return ev


def ev_map(ev):
    return {(e["leg"], e["k"]): e["i"] for e in ev}


def compare_events(t, ea, eb):
    """Agreement of two increment lists on common (leg, k): |delta| in checkpoints and in log10 steps, order agreement."""
    ma, mb = ev_map(ea), ev_map(eb)
    common = sorted(set(ma) & set(mb))
    if len(common) < 3:
        return dict(n_common=len(common))
    st = np.maximum(t["steps"], 1.0)
    di = np.array([ma[c] - mb[c] for c in common])
    dl = np.array([np.log10(st[ma[c]] / st[mb[c]]) for c in common])
    tau = kendalltau([ma[c] for c in common], [mb[c] for c in common])[0]
    return dict(n_common=len(common), n_a=len(ma), n_b=len(mb), med_abs_dckpt=float(np.median(np.abs(di))),
                frac_within1=float(np.mean(np.abs(di) <= 1)), med_abs_dlog10=float(np.median(np.abs(dl))),
                mean_dlog10=float(np.mean(dl)), kendall_tau=float(tau), cross_leg_concordance=cross_leg_concordance(ma, mb, common))


def cross_leg_concordance(ma, mb, common):
    """Fraction of pairs of events on DIFFERENT legs (untied in both lists) that are in the same order in both lists. Within a
    leg, order is fixed by the sorting of singular values, so only the cross-leg interleaving is informative."""
    legs = np.array([c[0] for c in common])
    a = np.array([ma[c] for c in common], float)
    b = np.array([mb[c] for c in common], float)
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    m = (legs[:, None] != legs[None, :]) & (da != 0) & (db != 0)
    m = np.triu(m, 1)
    return float(np.mean((da == db)[m])) if m.any() else None


def transit(t, key="spec"):
    """Are increments individually separable? Per leg: rise duration of the k-th SV from 1.25 e0 to 1.5 e0 (dex) vs the spacing
    between successive increments at 1.5 e0 (dex); and the number of SVs simultaneously in transit (between 1.25 e0 and 1.5 e0)."""
    st = np.maximum(t["steps"], 1.0)
    out = {}
    for leg in LEGS:
        S = t[key][leg]
        f = {c: first_reach(counts(S, f"edge{c}")) for c in (1.25, 1.5, 2)}
        ks = sorted(set(f[1.25]) & set(f[1.5]))
        rise = np.array([np.log10(st[f[1.5][k]] / st[f[1.25][k]]) for k in ks])
        k15 = sorted(f[1.5])
        sp = np.array([np.log10(st[f[1.5][k + 1]] / st[f[1.5][k]]) for k in k15[:-1] if k + 1 in f[1.5]])
        c1, c2 = counts(S, "edge1.25"), counts(S, "edge1.5")
        tr = c1 - c2
        i_end = int(np.argmax(c2 == c2.max()))
        act = (c1 > 0) & (np.arange(len(c1)) <= i_end)  # growth period: first increment .. final edge1.5 rank reached
        # how many of the first increments are separable (rise time shorter than the gap to the next increment)
        sep = 0
        for r_, s_ in zip(rise, sp):
            if r_ <= s_:
                sep += 1
            else:
                break
        out[leg] = dict(n=len(ks), median_rise_dex=float(np.median(rise)) if len(rise) else None,
                        median_spacing_dex=float(np.median(sp)) if len(sp) else None,
                        overlap_factor=float(np.median(rise) / max(np.median(sp), 1e-3)) if len(rise) and len(sp) else None,
                        first5_rise_dex=rise[:5].tolist(), first5_spacing_dex=sp[:5].tolist(),
                        in_transit_median=float(np.median(tr[act])) if act.any() else None, in_transit_max=int(tr.max()),
                        n_leading_separable=sep, growth_period=[float(st[np.argmax(c1 > 0)]), float(st[i_end])])
    return out


def rank_table(t, key, rule, abs_thr=None, at_steps=(8000, 11000, 14250, 17500, 22500, 39750, 100700, 206550, 400000)):
    out = {}
    for leg in LEGS:
        c = counts(t[key][leg], rule, None if abs_thr is None else abs_thr[leg])
        out[leg] = [int(c[np.argmin(np.abs(t["steps"] - s))]) for s in at_steps]
    return out


def leg_sequence(ev, n=40):
    return "".join(SHORT[e["leg"]] for e in ev[:n])


# ============================================================================================ 2. signatures
def smooth(X):
    """Robust smoothing along checkpoints (axis 0): running median over 5 checkpoints, then a 3-point mean. Removes the
    checkpoint-to-checkpoint SGD jitter (rare-byte bits move by several bits between neighbouring checkpoints) while keeping
    step edges (the first escape)."""
    X = np.asarray(X, float)
    T = len(X)
    M = np.array([np.nanmedian(X[max(0, i - 2):i + 3], 0) for i in range(T)])
    S = M.copy()
    S[1:-1] = (M[:-2] + M[1:-1] + M[2:]) / 3
    return S


def smoothed(t):
    if "sm" not in t:
        t["sm"] = dict(B=smooth(t["byte_bits"]), bpb=smooth(t["bpb"]), lag=smooth(t["lag"]), reset=smooth(t["reset_space"]),
                       quote=smooth(t["quote_bacc"]), quote_info=smooth(t["quote_info"]),
                       out1=smooth(np.log(np.maximum(t["out1"], 1e-6))))
        Bs = t["sm"]["B"]
        imp = np.clip(-np.diff(Bs, axis=0), 0, None)
        t["sm"]["imp_tot"] = imp.sum(0)  # total improvement (sum of smoothed decreases) per byte
        t["sm"]["harm_tot"] = np.clip(np.diff(Bs, axis=0), 0, None).sum(0)
        first = int(np.argmax(t["bpb"] < t["bpb"][0] - 0.05))
        t["sm"]["noise"] = np.sqrt(np.nanmean((t["byte_bits"][first:] - Bs[first:]) ** 2, 0))
        t["sm"]["bpb_noise"] = float(np.sqrt(np.mean((t["bpb"][first:] - t["sm"]["bpb"][first:]) ** 2)))
    return t["sm"]


def window_clusters(t, ev):
    """Increments at the same checkpoint = one cluster; windows tile time between midpoints of neighbouring clusters."""
    by = {}
    for e in ev:
        by.setdefault(e["i"], []).append(e)
    ks = sorted(by)
    T = len(t["steps"])
    cl = []
    for j, k in enumerate(ks):
        lo = 0 if j == 0 else (ks[j - 1] + k) // 2
        hi = T - 1 if j == len(ks) - 1 else (k + ks[j + 1]) // 2
        if j == 0:
            lo = max(0, k - max(hi - k, 1))
        cl.append(dict(i=k, lo=lo, hi=max(hi, lo + 1), members=[f"{e['leg']}:{e['k']}" for e in by[k]]))
    return cl


def seg_stats(t, lo, hi):
    """Change of the smoothed traces over checkpoint indices [lo, hi]."""
    sm = smoothed(t)
    imp = sm["imp_tot"]
    dB = sm["B"][hi] - sm["B"][lo]
    frac = -dB / np.maximum(imp, 1e-9)  # fraction of the byte's total (smoothed) improvement; negative = got worse
    bpb_tot = sm["bpb"][0] - sm["bpb"].min()
    lag0, lagmax = sm["lag"][0], sm["lag"].max(0)
    dO = sm["out1"][hi] - sm["out1"][lo]
    return dict(frac=frac, dbpb=float(sm["bpb"][hi] - sm["bpb"][lo]), frac_bpb=float(-(sm["bpb"][hi] - sm["bpb"][lo]) / bpb_tot),
                dlag=(sm["lag"][hi] - sm["lag"][lo]), dlag_frac=(sm["lag"][hi] - sm["lag"][lo]) / np.maximum(lagmax - lag0, 1e-9),
                dreset=float(sm["reset"][hi] - sm["reset"][lo]), dquote=float(sm["quote"][hi] - sm["quote"][lo]),
                n_out1_grow=int((dO > np.log(1.5)).sum()), dout1_top4=dO[:4])


def big_bytes(t):
    return smoothed(t)["imp_tot"] > 0.3


def profile(frac, t):
    ok = big_bytes(t)
    x = frac[ok] - frac[ok].mean()
    return x


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def top_bytes(frac, t, k=4, sign=1):
    ok = big_bytes(t)
    med = np.median(frac[ok])
    ex = np.where(ok, sign * (frac - med), -np.inf)
    top = np.argsort(-ex)[:k]
    return "".join(NAMES[t["bytes"][j]] for j in top if np.isfinite(ex[j]) and ex[j] > 0)


def class_profile(frac, t):
    ok = big_bytes(t)
    cls = np.array([byte_class(VOCAB[b]) for b in t["bytes"]])
    return {c: float(np.mean(frac[(cls == c) & ok])) for c in sorted(set(cls[ok]))}


def describe(s):
    """Short label: classes improving most (relative to the mean fraction), classes made worse, feature tags."""
    prof = s["class_frac"]
    mu = float(np.mean(list(prof.values())))
    top = sorted(prof, key=lambda c: -prof[c])
    lead = [c for c in top[:2] if prof[c] > mu + 0.25 * abs(mu) + 0.02]
    worse = [c for c in prof if prof[c] < -0.05]
    lab = ("+".join(lead) if lead else "broad") + f" [{s['top_bytes']}]"
    if worse:
        lab += " / worse: " + "+".join(sorted(worse, key=lambda c: prof[c])[:2])
    tags = []
    dl = s["dlag"]
    for j in range(1, 4):
        if dl[j] > 0.3:
            tags.append(f"lag{j}+{dl[j]:.1f}")
        elif dl[j] < -0.3:
            tags.append(f"lag{j}{dl[j]:.1f}")
    if s["dreset_space"] > 0.08:
        tags.append(f"reset+{s['dreset_space']:.2f}")
    elif s["dreset_space"] < -0.08:
        tags.append(f"reset{s['dreset_space']:.2f}")
    return lab + (" {" + ", ".join(tags) + "}" if tags else "")


def segment(t, cl, min_size=0.01, min_sim=0.5):
    """Bottom-up merging of time-adjacent windows into segments ('quanta'): tiny segments (mean |fraction| of the bytes' learning
    < min_size and < 1% of the bpb drop) merge into their more similar neighbour; then the most similar adjacent pair (cosine of
    the mean-removed byte-fraction profiles) merges while its similarity exceeds min_sim."""
    segs = [dict(lo=c["lo"], hi=c["hi"], w=[j]) for j, c in enumerate(cl)]
    for s in segs:
        s["st"] = seg_stats(t, s["lo"], s["hi"])

    def size(s):
        return max(float(np.mean(np.abs(s["st"]["frac"][big_bytes(t)]))), abs(s["st"]["frac_bpb"]))

    def merge(a):
        A, B = segs[a], segs[a + 1]
        m = dict(lo=A["lo"], hi=B["hi"], w=A["w"] + B["w"])
        m["st"] = seg_stats(t, m["lo"], m["hi"])
        segs[a:a + 2] = [m]

    while len(segs) > 1:
        sims = [cos(profile(segs[a]["st"]["frac"], t), profile(segs[a + 1]["st"]["frac"], t)) for a in range(len(segs) - 1)]
        sizes = [size(s) for s in segs]
        small = [i for i in range(len(segs)) if sizes[i] < min_size]
        if small:
            i = min(small, key=lambda i: sizes[i])
            cands = [a for a in (i - 1, i) if 0 <= a < len(segs) - 1]
            merge(max(cands, key=lambda a: sims[a]))
            continue
        a = int(np.argmax(sims))
        if sims[a] < min_sim:
            break
        merge(a)
    st = t["steps"]
    out = []
    for s in segs:
        x = s["st"]
        mem = sum((cl[j]["members"] for j in s["w"]), [])
        legs = {}
        for m in mem:
            l, k = m.split(":")
            legs.setdefault(l, []).append(int(k))
        d = dict(step_lo=float(st[s["lo"]]), step_hi=float(st[s["hi"]]), lo=s["lo"], hi=s["hi"], n_incr=len(mem),
                 ranks={l: [min(v), max(v)] for l, v in legs.items()}, frac_bpb=x["frac_bpb"], dbpb=x["dbpb"],
                 top_bytes=top_bytes(x["frac"], t), worse_bytes=top_bytes(x["frac"], t, sign=-1) if (x["frac"][big_bytes(t)] < -0.05).any() else "",
                 class_frac=class_profile(x["frac"], t), dlag=x["dlag"].tolist(), dlag_frac=x["dlag_frac"].tolist(),
                 dreset_space=x["dreset"], dquote_bacc=x["dquote"], n_out1_grow=x["n_out1_grow"], frac=x["frac"])
        d["label"] = describe(d)
        out.append(d)
    return out


def cluster_segments(t, segs, max_k=6):
    """Recurring signature types across (non-adjacent) segments: average-linkage cosine clustering of the profiles."""
    X = np.array([profile(s["frac"], t) for s in segs])
    if len(segs) < 4:
        return {}
    Z = linkage(X, "average", metric="cosine")
    from sklearn.metrics import silhouette_score
    best = None
    for k in range(2, min(max_k, len(segs) - 1) + 1):
        lab = fcluster(Z, k, "maxclust")
        if len(set(lab)) < 2:
            continue
        sc = silhouette_score(X, lab, metric="cosine")
        if best is None or sc > best[0]:
            best = (sc, lab)
    sc, lab = best
    first = {}
    for i, g in enumerate(lab):
        first.setdefault(g, i)
    ren = {g: n + 1 for n, g in enumerate(sorted(first, key=first.get))}
    for s, g in zip(segs, lab):
        s["type"] = ren[g]
    return dict(silhouette=float(sc), k=len(ren), sequence=[s["type"] for s in segs])


def onset(series, steps, lo_val=None, hi_val=None, start=0, qs=(0.1, 0.5, 0.9)):
    """First steps (from index start) at which series crosses lo + q (hi - lo); interpolated linearly in log step."""
    v = np.asarray(series, float)
    lo = v[start] if lo_val is None else lo_val
    hi = np.nanmax(v[start:]) if hi_val is None else hi_val
    res = {}
    for q in qs:
        thr = lo + q * (hi - lo)
        up = hi >= lo
        hit = None
        for i in range(max(start, 1), len(v)):
            if (v[i] >= thr) if up else (v[i] <= thr):
                hit = i
                break
        if hit is None:
            res[f"t{int(q * 100)}"] = None
            continue
        a, b = v[hit - 1], v[hit]
        sa, sb = np.log(max(steps[hit - 1], 1.0)), np.log(max(steps[hit], 1.0))
        f = 0.0 if b == a else np.clip((thr - a) / (b - a), 0, 1)
        res[f"t{int(q * 100)}"] = float(np.exp(sa + f * (sb - sa)))
        res[f"i{int(q * 100)}"] = int(hit)
    return res


def byte_localisation(t, cl, segs):
    """Per byte: learning window of its smoothed loss (t10/t50/t90 of the cumulative improvement), and how concentrated the
    improvement is in increment windows and in segments."""
    sm = smoothed(t)
    Bs, st = sm["B"], t["steps"]
    imp = np.clip(-np.diff(Bs, axis=0), 0, None)
    freq = t["byte_n"] / t["byte_n"].sum()
    rows = []
    for j, b in enumerate(t["bytes"]):
        tot = sm["imp_tot"][j]
        if tot < 0.3:
            continue
        cum = np.concatenate([[0.0], np.cumsum(imp[:, j])]) / tot
        o = onset(cum, st, lo_val=0.0, hi_val=1.0)
        cw = np.array([imp[c["lo"]:c["hi"], j].sum() for c in cl]) / tot
        cs = np.array([imp[s["lo"]:s["hi"], j].sum() for s in segs]) / tot
        srt = np.sort(cw)[::-1]
        ss = np.sort(cs)[::-1]
        rows.append(dict(byte=NAMES[b], cls=byte_class(VOCAB[b]), freq=float(freq[j]), bits0=float(Bs[0, j]),
                         peak=float(Bs[:, j].max()), final=float(Bs[-1, j]), improvement=float(tot),
                         harm_ratio=float(sm["harm_tot"][j] / tot), noise=float(sm["noise"][j]),
                         t10=o.get("t10"), t50=o.get("t50"), t90=o.get("t90"),
                         log10_width=None if o.get("t90") is None or o.get("t10") is None else float(np.log10(o["t90"] / o["t10"])),
                         top3_window_share=float(srt[:3].sum()), n_windows_80=int(np.searchsorted(np.cumsum(srt), 0.8) + 1),
                         best_segment=int(np.argmax(cs)), best_segment_share=float(ss[0]),
                         n_segments_80=int(np.searchsorted(np.cumsum(ss), 0.8) + 1)))
    return rows


# ============================================================================================ 3. features
def features(t, ev):
    st = t["steps"]
    sm = smoothed(t)
    out = {}
    T = len(st)
    for j in range(5):
        v = sm["lag"][:, j]
        o = onset(v, st)
        pk = int(np.argmax(v))
        o.update(peak_step=float(st[pk]), peak=float(v[pk]), final=float(v[-1]), v0=float(v[0]))
        # the first escape transiently destroys part of the (pre-escape, linearly decodable) memory; later quanta rebuild it
        i_esc = int(np.argmax(sm["bpb"] < sm["bpb"][0] - 1.0))
        lp = i_esc + int(np.argmax(v[i_esc:]))
        pm = i_esc + int(np.argmin(v[i_esc:lp + 1])) if lp > i_esc else i_esc
        o.update(escape_step=float(st[i_esc]), post_escape_min=float(v[pm]), post_escape_min_step=float(st[pm]),
                 late_peak=float(v[lp]), late_peak_step=float(st[lp]))
        if v[lp] - v[pm] > 0.2:
            rb = onset(v, st, lo_val=v[pm], hi_val=v[lp], start=pm)
            o.update(rebuild_t10=rb.get("t10"), rebuild_t50=rb.get("t50"), rebuild_t90=rb.get("t90"), rebuild_i50=rb.get("i50"))
        if v[lp] - v[-1] > 0.1:
            dec = onset(v, st, lo_val=v[lp], hi_val=v[-1], start=lp, qs=(0.5,))
            o["decline_t50"] = dec.get("t50")
        out[f"lag{j}"] = o
    rs = sm["reset"]
    imin = int(np.nanargmin(rs))
    o = onset(rs, st, lo_val=rs[imin], hi_val=rs[-1], start=imin)
    od = onset(rs, st, lo_val=rs[0], hi_val=rs[imin])
    o.update(min_step=float(st[imin]), min=float(rs[imin]), final=float(rs[-1]), v0=float(rs[0]), dip_t50=od.get("t50"),
             zero_cross=next((float(st[i]) for i in range(imin, T) if rs[i] > 0), None))
    out["reset_space"] = o
    for k, v in (("quote_bacc", sm["quote"]), ("quote_info", sm["quote_info"])):
        o = onset(v, st, lo_val=v[0], hi_val=np.nanmax(v))
        o.update(final=float(v[-1]), max=float(np.nanmax(v)), v0=float(v[0]))
        out[k] = o
    n_per = np.zeros(T)
    n_per_leg = {l: np.zeros(T) for l in LEGS}
    for e in ev:
        n_per[e["i"]] += 1
        n_per_leg[e["leg"]][e["i"]] += 1
    for name, o in out.items():
        i50 = o.get("i50")
        if i50 is None:
            continue
        o["incr_within1"] = [f"{e['leg']}:{e['k']}" for e in ev if abs(e["i"] - i50) <= 1]
        lo, hi = max(0, i50 - 5), min(T, i50 + 6)
        o["local_rate_per_ckpt"] = float(n_per[lo:hi].mean())
        o["ranks_at_t50"] = {l: int(sum(1 for e in ev if e["leg"] == l and e["i"] <= i50)) for l in LEGS}
    return out, n_per, n_per_leg


def reset_vs_ranks(t, n_per, n_per_leg):
    """How much of the (smoothed) reset_space rise happens in intervals (i-1, i] with / without rank increments."""
    rs, st = smoothed(t)["reset"], t["steps"]
    imin = int(np.nanargmin(rs))
    rows = np.arange(imin + 1, len(rs))
    d = rs[rows] - rs[rows - 1]
    nA = n_per_leg["A_in"][rows] + n_per_leg["A_out"][rows] + n_per_leg["A_leg"][rows]
    nall = n_per[rows]
    tot = rs[-1] - rs[imin]
    res = dict(rise_total=float(tot), n_intervals=int(len(d)),
               frac_intervals_with_A_incr=float(np.mean(nA > 0)), frac_rise_in_A_incr_intervals=float(d[nA > 0].sum() / tot),
               frac_intervals_with_any_incr=float(np.mean(nall > 0)), frac_rise_in_any_incr_intervals=float(d[nall > 0].sum() / tot),
               spearman_drise_vs_nA=float(spearmanr(d, nA)[0]) if nA.std() > 0 else None)
    last_out = max([i for i in range(len(rs)) if n_per_leg["A_out"][i] > 0], default=imin)
    i_ao = max(last_out, imin)
    res["A_out_final_rank_step"] = float(st[last_out])
    res["frac_rise_after_A_out_saturates"] = float((rs[-1] - rs[i_ao]) / tot)
    for leg in ("A_in", "A_leg", "B", "emb_c"):
        res[f"n_{leg}_incr_after_A_out_saturates"] = int(n_per_leg[leg][i_ao + 1:].sum())
    # time-stratified: within 6 equal-count bins of intervals, mean rise in intervals with vs without A-leg increments
    bins = np.array_split(np.arange(len(d)), 6)
    strat = []
    for b in bins:
        w, wo = d[b][nA[b] > 0], d[b][nA[b] == 0]
        strat.append(dict(steps=[float(st[rows[b[0]]]), float(st[rows[b[-1]]])], n_with=int(len(w)), n_without=int(len(wo)),
                          mean_with=float(w.mean()) if len(w) else None, mean_without=float(wo.mean()) if len(wo) else None))
    res["stratified"] = strat
    # by phase: share of the rise vs share of A-leg increments
    for name, (a, b) in {"to_25k": (0, 25000), "25k_100k": (25000, 100700), "100k_end": (100700, 1e12)}.items():
        m = (st[rows] > a) & (st[rows] <= b)
        res[f"rise_share_{name}"] = float(d[m].sum() / tot)
        res[f"A_incr_{name}"] = int(nA[m].sum())
    return res


def gram_parts(p):
    A, B, h0 = p["A"], p["B"], p["h0"]
    B = B - B.mean(1, keepdims=True)
    Go = np.einsum("ijk,ijl->kl", A, A)
    Gi = np.einsum("ijk,ljk->il", A, A)
    GB = B @ B.T
    H = np.outer(h0, h0)
    return Go, Gi, GB, H


def load_ckpt(run, step):
    fn = os.path.join(RESULTS, run, f"ckpt_{int(step)}.npz")
    if not os.path.exists(fn):
        return None
    z = np.load(fn)
    L = [np.asarray(z[str(i)], np.float64) for i in range(len(z.files))]
    return dict(zip(("A", "B", "emb", "h0"), L))


def gram_motion(t, every=1):
    """Per checkpoint interval: |dG|_F^2 split into eigenvalue change and eigenbasis rotation (rot = 1 - |d lambda|^2 / |dG|^2)
    for G_out, G_in, B B^T. Gauge-covariant (orthogonal gauge rotations would count as rotation, but gradient flow has no velocity
    along gauge orbits)."""
    st = t["steps"]
    prev = None
    rows = []
    for i in range(0, len(st), every):
        p = load_ckpt(t["run"], st[i])
        if p is None:
            return None
        G = gram_parts(p)[:3]
        if prev is not None:
            r = [float(st[i])]
            for g1, g2 in zip(prev, G):
                dG = np.linalg.norm(g2 - g1) ** 2
                dl = np.linalg.norm(np.linalg.eigvalsh(g2) - np.linalg.eigvalsh(g1)) ** 2
                r += [dG / max(np.linalg.norm(g1) ** 2, 1e-30), 1 - dl / max(dG, 1e-30)]
            rows.append(r)
        prev = G
    return np.array(rows)  # step, rel|dGo|^2, rot_o, rel|dGi|^2, rot_i, rel|dGB|^2, rot_B


def motion_summary(t, M, feat):
    if M is None:
        return None
    st = M[:, 0]
    rs = smoothed(t)["reset"]
    stp = t["steps"]
    o = feat["reset_space"]
    out = {}
    for name, (a, b) in {"growth_8k_25k": (8000, 25000), "mid_25k_100k": (25000, 100700),
                         "late_100k_end": (100700, stp[-1] + 1),
                         "reset_rise_t10_t90": (o.get("t10") or 0, o.get("t90") or 0)}.items():
        m = (st > a) & (st <= b)
        if not m.any():
            continue
        out[name] = {}
        for j, g in enumerate(("G_out", "G_in", "BBt")):
            dG, rot = M[m, 1 + 2 * j], M[m, 2 + 2 * j]
            out[name][g] = dict(sum_rel_dG2=float(dG.sum()), rot_frac_weighted=float((dG * rot).sum() / max(dG.sum(), 1e-30)))
    # correlation across late intervals of |d reset| with Gram motion
    m = st > 25000
    dres = np.array([abs(rs[np.searchsorted(stp, s)] - rs[np.searchsorted(stp, s) - 1]) for s in st[m]])
    out["late_spearman_dreset_vs_dGin_rot"] = float(spearmanr(dres, M[m, 3] * M[m, 4])[0])
    out["late_spearman_dreset_vs_dGin_eig"] = float(spearmanr(dres, M[m, 3] * (1 - M[m, 4]))[0])
    return out


# ============================================================================================ 4. ladder
def ladder():
    res = {}
    for chi in LADDER_CHI:
        v = []
        for fn in glob.glob(os.path.join(DYN, f"r3_a1_chain_chi{chi}.json")) + glob.glob(os.path.join(DYN, f"r3_a1_chain_chi{chi}_s*.json")):
            d = json.load(open(fn))
            v.append(d["bpb_t8"][-1])
        if v:
            res[chi] = float(np.mean(v))
    return res


def ladder_compare(t, lad, abs_thr, rules=("edge1.25", "edge1.5", "edge2", "max1.5", "abs")):
    st, bpb = t["steps"], t["bpb"]
    out = {}
    for rule in rules:
        out[rule] = {}
        for leg in ("A_out", "A_in", "B"):
            c = counts(t["spec"][leg], rule, abs_thr[leg])
            fr = first_reach(c)
            row = {}
            for chi, L in lad.items():
                if chi in fr:
                    i = fr[chi]
                    row[chi] = dict(step=float(st[i]), bpb=float(bpb[i]), minus_ladder=float(bpb[i] - L))
            out[rule][leg] = row
    # inverse: first time the run's loss is <= the chi-ladder loss, and its ranks then
    inv = {}
    for chi, L in lad.items():
        hit = np.where(bpb <= L)[0]
        if len(hit):
            i = int(hit[0])
            inv[chi] = dict(step=float(st[i]), ranks={leg: int(counts(t["spec"][leg], PRIMARY)[i]) for leg in ("A_out", "A_in", "B")},
                            ranks_abs={leg: int(counts(t["spec"][leg], "abs", abs_thr[leg])[i]) for leg in ("A_out", "A_in", "B")},
                            ranks_edge1_25={leg: int(counts(t["spec"][leg], "edge1.25")[i]) for leg in ("A_out", "A_in", "B")})
    out["first_reach_ladder_loss"] = inv
    out["ladder_bpb"] = lad
    return out


# ============================================================================================ 6. asymmetry
def asymmetry(t, at=(11000, 14250, 17500, 22500, 39750, 100700, 400000)):
    st = t["steps"]
    S0o, S0i = t["spec"]["A_out"][0], t["spec"]["A_in"][0]
    res = dict(step0_max=dict(A_in=float(S0i.max()), A_out=float(S0o.max())),
               step0_edge=dict(A_in=edge0(S0i), A_out=edge0(S0o)),
               thr_max1_5=dict(A_in=1.5 * float(S0i.max()), A_out=1.5 * float(S0o.max())))
    rows = {}
    thr = 1.5 * edge0(S0o)
    for s in at:
        i = int(np.argmin(np.abs(st - s)))
        r = {}
        for rule in ("max1.5", "edge1.5", "edge1.25", "bulkfit", "depart"):
            r[rule] = {leg: int(counts(t["spec"][leg], rule)[i]) for leg in ("A_in", "A_out", "B")}
        So, Si = t["spec"]["A_out"][i], t["spec"]["A_in"][i]
        r["common_abs_thr"] = dict(A_in=int((Si > thr).sum()), A_out=int((So > thr).sum()),
                                   A_in_excl_top=int((Si[1:] > thr).sum()))
        pr = lambda s: float((s ** 2).sum() ** 2 / (s ** 4).sum())
        r["participation"] = dict(A_in=pr(Si), A_out=pr(So), A_in_excl_top=pr(Si[1:]))
        p = load_ckpt(t["run"], st[i])
        if p is not None:
            Go, Gi, GB, H = gram_parts(p)
            P, N = Go + H, Gi + GB
            lam = lambda G: np.sort(np.linalg.eigvalsh(G))[::-1]
            th2 = thr ** 2
            r["gram_counts_lambda_gt_thr2"] = dict(G_out=int((lam(Go) > th2).sum()), G_in=int((lam(Gi) > th2).sum()),
                                                   BBt=int((lam(GB) > th2).sum()), G_in_plus_BBt=int((lam(N) > th2).sum()),
                                                   G_out_plus_h0=int((lam(P) > th2).sum()))
            r["D_rel"] = float(np.linalg.norm(P - N) / np.linalg.norm(P))
            hh = p["h0"] / np.linalg.norm(p["h0"])
            Pi = np.eye(len(hh)) - np.outer(hh, hh)
            r["D_rel_perp_h0"] = float(np.linalg.norm(Pi @ (P - N) @ Pi) / np.linalg.norm(Pi @ P @ Pi))
            r["h0_norm"] = float(np.linalg.norm(p["h0"]))
            ev_D = np.sort(np.abs(np.linalg.eigvalsh(P - N)))[::-1]
            r["D_top3_energy_frac"] = float((ev_D[:3] ** 2).sum() / (ev_D ** 2).sum())
            r["D_top_eig_over_P_top"] = float(ev_D[0] / np.linalg.eigvalsh(P)[-1])
            r["A_in_top_sv"] = float(t["spec"]["A_in"][i][0])
            r["A_in_top_dir_overlap_h0"] = float(np.linalg.eigh(Gi)[1][:, -1] @ hh) ** 2
            # how much of G_out's top-r subspace lies in span(G_in top-r_in) vs needs B
            w, V = np.linalg.eigh(Go)
            V = V[:, ::-1]
            ro = int((w[::-1] > th2).sum())
            wi, Vi = np.linalg.eigh(Gi)
            Vi = Vi[:, ::-1][:, :max(int((wi[::-1] > th2).sum()), 1)]
            wb, Vb = np.linalg.eigh(GB)
            Vb = Vb[:, ::-1][:, :max(int((wb[::-1] > th2).sum()), 1)]
            if ro:
                Q = V[:, :ro]
                r["Gout_top_in_Gin_span"] = float(np.linalg.norm(Vi.T @ Q) ** 2 / ro)
                r["Gout_top_in_BBt_span"] = float(np.linalg.norm(Vb.T @ Q) ** 2 / ro)
                U, _ = np.linalg.qr(np.concatenate([Vi, Vb], 1))
                r["Gout_top_in_Gin+BBt_span"] = float(np.linalg.norm(U.T @ Q) ** 2 / ro)
        rows[int(st[i])] = r
    res["at"] = rows
    return res


# ============================================================================================ per run
def analyse(run, abs_thr=None):
    t = load(run)
    st = t["steps"]
    R = dict(run=run, eps=t["eps"], n_ckpt=len(st), final_step=float(st[-1]), final_bpb=float(t["bpb"][-1]),
             charge_rel_final=t["charge"][-1].tolist(), charge_rel_at_25k=t["charge"][int(np.argmin(np.abs(st - 25000)))].tolist(),
             excess_norm_final=float(t["excess_norm"][-1]),
             charge_rel_when_bpb_le4=t["charge"][int(np.argmax(t["bpb"] <= 4.0))].tolist(),
             step_bpb_le4=float(st[int(np.argmax(t["bpb"] <= 4.0))]))
    if abs_thr is None:
        abs_thr = {l: 1.5 * edge0(t["spec"][l][0]) for l in LEGS}
    # 1. increments per rule, stability
    evs = {r: increments(t, "spec", r, abs_thr if r == "abs" else None) for r in RULES}
    evs_min = {r: increments(t, "spec_min", r, abs_thr if r == "abs" else None) for r in ("edge1.5", "max1.5", "edge1.25")} if "spec_min" in t else {}
    R["n_increments"] = {r: len(e) for r, e in evs.items()}
    R["increments"] = {r: [[e["step"], SHORT[e["leg"]], e["k"]] for e in evs[r]] for r in (PRIMARY, "abs")}
    R["increment_steps_by_rule"] = {l: {r: [e["step"] for e in evs[r] if e["leg"] == l] for r in RULES} for l in LEGS}
    R["final_ranks"] = {r: {l: max([e["k"] for e in evs[r] if e["leg"] == l], default=0) for l in LEGS} for r in RULES}
    R["rank_table_steps"] = [8000, 11000, 14250, 17500, 22500, 39750, 100700, 206550, 400000]
    R["rank_table"] = {r: rank_table(t, "spec", r, abs_thr if r == "abs" else None) for r in RULES}
    R["rule_agreement_vs_primary"] = {r: compare_events(t, evs[PRIMARY], evs[r]) for r in RULES if r != PRIMARY}
    R["leg_sequence_first40"] = {r: leg_sequence(evs[r]) for r in RULES}
    R["first_increment_per_leg"] = {r: {l: next((e["step"] for e in evs[r] if e["leg"] == l), None) for l in LEGS} for r in RULES}
    # leg-wise agreement and per-rule first steps for the first 8 ranks of each leg
    R["first8_steps"] = {r: {l: [e["step"] for e in evs[r] if e["leg"] == l][:8] for l in LEGS} for r in ("max1.5", "edge1.25", "edge1.5", "edge2", "bulkfit", "depart")}
    # min-norm gauge check
    gm = {}
    for r, e in evs_min.items():
        cmp = compare_events(t, evs[r], e)
        ma, mb = ev_map(evs[r]), ev_map(e)
        bad = sorted([(k, ma[k], mb[k]) for k in set(ma) & set(mb) if abs(ma[k] - mb[k]) > 2], key=lambda x: x[1])
        only_tr = sorted(set(ma) - set(mb))
        only_mn = sorted(set(mb) - set(ma))
        perleg = {}
        for leg in LEGS:
            ks = [k for k in set(ma) & set(mb) if k[0] == leg]
            if ks:
                dd = np.array([np.log10(max(st[mb[k]], 1) / max(st[ma[k]], 1)) for k in ks])
                perleg[leg] = dict(n=len(ks), frac_within2=float(np.mean([abs(ma[k] - mb[k]) <= 2 for k in ks])),
                                   mean_dlog10_min_minus_trained=float(dd.mean()))
        cmp.update(per_leg=perleg, final_rank_trained={l: max([k for (lg, k) in ma if lg == l], default=0) for l in LEGS},
                   final_rank_minnorm={l: max([k for (lg, k) in mb if lg == l], default=0) for l in LEGS},
                   n_disagree_gt2=len(bad), first_disagreements=[dict(leg=k[0], k=k[1], step_trained=float(st[a]), step_minnorm=float(st[b])) for k, a, b in bad[:12]],
                   n_only_trained=len(only_tr), n_only_minnorm=len(only_mn),
                   disagree_by_leg={l: sum(1 for k_, _, _ in bad if k_[0] == l) for l in LEGS},
                   disagree_step_range=[float(st[min(a for _, a, _ in bad)]), float(st[max(a for _, a, _ in bad)])] if bad else None)
        # charge drift at the disagreements vs overall
        if bad:
            cmp["charge_state_at_disagreements_median"] = float(np.median([t["charge"][a][0] for _, a, _ in bad]))
        gm[r] = cmp
    R["minnorm_check"] = gm
    R["transit"] = transit(t)
    R["charge_state_rel_median"] = float(np.median(t["charge"][:, 0]))
    # 2. signatures
    ev = evs[PRIMARY]
    cl = window_clusters(t, ev)
    sm = smoothed(t)
    for c in cl:
        x = seg_stats(t, c["lo"], c["hi"])
        c.update(frac_bpb=x["frac_bpb"], top=top_bytes(x["frac"], t, 3), dlag=x["dlag"].tolist(), dreset=x["dreset"])
    R["noise"] = dict(bpb_ckpt_rms=sm["bpb_noise"], byte_ckpt_rms_median=float(np.median(sm["noise"][big_bytes(t)])),
                      note="rms of raw - smoothed after the first escape (SGD jitter between checkpoints)")
    R["windows"] = [dict(step=float(st[c["i"]]), lo=float(st[c["lo"]]), hi=float(st[c["hi"]]), members=c["members"],
                         frac_bpb=c["frac_bpb"], top=c["top"], dlag=c["dlag"][:4], dreset=c["dreset"]) for c in cl]
    segs = segment(t, cl)
    rob = {}
    for ms in (0.3, 0.5, 0.7):
        for mz in (0.005, 0.01, 0.02):
            sg = segment(t, window_clusters(t, ev), min_size=mz, min_sim=ms)
            rob[f"sim{ms}_size{mz}"] = dict(n=len(sg), first5=[f"{x['step_lo']:.0f}-{x['step_hi']:.0f} {x['label'].split(' {')[0]}" for x in sg[:5]])
    R["segment_robustness"] = rob
    typ = cluster_segments(t, segs)
    R["segments"] = [{k: v for k, v in s.items() if k not in ("frac", "lo", "hi")} for s in segs]
    R["segment_types"] = typ
    R["segment_labels"] = [f"{s['step_lo']:.0f}-{s['step_hi']:.0f}: {s['label']}" for s in segs]
    loc = byte_localisation(t, cl, segs)
    R["bytes"] = loc
    w = np.array([r["log10_width"] for r in loc if r["log10_width"] is not None])
    bo = onset(np.concatenate([[0.0], np.cumsum(np.clip(-np.diff(sm["bpb"]), 0, None))]) / np.clip(-np.diff(sm["bpb"]), 0, None).sum(),
               st, lo_val=0.0, hi_val=1.0)
    t50 = np.array([r["t50"] for r in loc])
    lf = np.log([r["freq"] for r in loc])
    R["byte_summary"] = dict(n=len(loc), median_log10_width=float(np.median(w)), q10_q90_log10_width=[float(np.quantile(w, 0.1)), float(np.quantile(w, 0.9))],
                             bpb_t10_t50_t90=[bo["t10"], bo["t50"], bo["t90"]], bpb_log10_width=float(np.log10(bo["t90"] / bo["t10"])),
                             t50_q10_q90=[float(np.quantile(t50, 0.1)), float(np.quantile(t50, 0.9))],
                             median_top3_window_share=float(np.median([r["top3_window_share"] for r in loc])),
                             median_n_windows_80=float(np.median([r["n_windows_80"] for r in loc])), n_windows=len(cl),
                             median_best_segment_share=float(np.median([r["best_segment_share"] for r in loc])),
                             median_n_segments_80=float(np.median([r["n_segments_80"] for r in loc])), n_segments=len(segs),
                             median_harm_ratio=float(np.median([r["harm_ratio"] for r in loc])),
                             spearman_t50_vs_logfreq=float(spearmanr(t50, lf)[0]),
                             spearman_width_vs_logfreq=float(spearmanr([r["log10_width"] or 0 for r in loc], lf)[0]))
    cls_sum = {}
    for c in sorted(set(r["cls"] for r in loc)):
        rr = [r for r in loc if r["cls"] == c]
        bs = [r["best_segment"] for r in rr]
        cls_sum[c] = dict(n=len(rr), median_t50=float(np.median([r["t50"] for r in rr])),
                          median_best_segment_share=float(np.median([r["best_segment_share"] for r in rr])),
                          modal_best_segment=int(max(set(bs), key=bs.count)), median_harm_ratio=float(np.median([r["harm_ratio"] for r in rr])))
    R["byte_summary"]["by_class"] = cls_sum
    # 3. features
    feat, n_per, n_per_leg = features(t, ev)
    for o in feat.values():
        for key in ("i50", "rebuild_i50"):
            i50 = o.get(key)
            if i50 is not None:
                o["segment" if key == "i50" else "rebuild_segment"] = next((n for n, s in enumerate(segs) if s["lo"] <= i50 <= s["hi"]), None)
        if o.get("rebuild_i50") is not None:
            o["rebuild_incr_within1"] = [f"{e['leg']}:{e['k']}" for e in ev if abs(e["i"] - o["rebuild_i50"]) <= 1]
    R["features"] = feat
    R["reset_vs_ranks"] = reset_vs_ranks(t, n_per, n_per_leg)
    M = gram_motion(t)
    R["gram_motion"] = motion_summary(t, M, feat)
    # 6. asymmetry
    R["asymmetry"] = asymmetry(t)
    return R, t, evs, segs


def cross_eps(results, traces, evs_all, segs_all):
    """Order and timing across eps (abs rule = fixed SV level, for timing; edge rules for order); segment signatures of the other
    runs matched to the reference (largest eps) run's segments by profile cosine."""
    runs = sorted(results, key=lambda r: -results[r]["eps"])
    if len(runs) < 2:
        return {"note": "only one eps available"}
    ref = runs[0]
    out = dict(runs=runs, eps=[results[r]["eps"] for r in runs])
    for rule in ("abs", PRIMARY, "edge1.25"):
        o = {}
        for r in runs[1:]:
            ta, tb = traces[ref], traces[r]
            ma, mb = ev_map(evs_all[ref][rule]), ev_map(evs_all[r][rule])
            common = sorted(set(ma) & set(mb), key=lambda k: ma[k])
            sa = np.array([ta["steps"][ma[k]] for k in common])
            sb = np.array([tb["steps"][mb[k]] for k in common])
            ratio = sb / np.maximum(sa, 1)
            lr = np.log(results[ref]["eps"] / results[r]["eps"])
            pred = np.log(1 / results[r]["eps"]) / np.log(1 / results[ref]["eps"])
            perleg = {}
            for leg in LEGS:
                m = np.array([k[0] == leg for k in common])
                if m.sum() >= 2:
                    perleg[leg] = dict(n=int(m.sum()), median_ratio=float(np.median(ratio[m])), first_ratio=float(ratio[m][0]),
                                       first_shift=float((sb - sa)[m][0]))
            e20 = slice(0, min(20, len(common)))
            o[r] = dict(n_common=len(common), kendall_tau=float(kendalltau(sa, sb)[0]),
                        kendall_tau_first40=float(kendalltau(sa[:40], sb[:40])[0]),
                        median_ratio=float(np.median(ratio)), ratio_q10_q90=[float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))],
                        median_ratio_first20=float(np.median(ratio[e20])), median_shift_first20=float(np.median((sb - sa)[e20])),
                        ratio_pred_log1_over_eps=float(pred), shift_per_unit_log_eps_first20=float(np.median((sb - sa)[e20]) / lr),
                        per_leg=perleg, leg_seq_ref=leg_sequence(evs_all[ref][rule]), leg_seq=leg_sequence(evs_all[r][rule]))
        out[rule] = o
    # bpb-matched comparison: steps at which each run reaches given losses
    lv = [6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.8, 1.6, 1.5, 1.4, 1.35, 1.3]
    out["steps_to_bpb"] = {r: {str(v): next((float(traces[r]["steps"][i]) for i in range(len(traces[r]["steps"]))
                                             if traces[r]["bpb"][i] <= v), None) for v in lv} for r in runs}
    # signatures: each segment of run r -> most similar reference segment
    tref = traces[ref]
    seg_match = {}
    for r in runs[1:]:
        tr = traces[r]
        common = [b for b in tr["bytes"] if b in tref["bytes"]]
        ia = np.array([tref["bytes"].index(b) for b in common])
        ib = np.array([tr["bytes"].index(b) for b in common])
        oka = big_bytes(tref)[ia] & big_bytes(tr)[ib]
        seq = []
        for s in segs_all[r]:
            x = s["frac"][ib][oka]
            x = x - x.mean()
            sims = []
            for s0 in segs_all[ref]:
                y = s0["frac"][ia][oka]
                sims.append(cos(x, y - y.mean()))
            j = int(np.argmax(sims))
            seq.append(dict(step_lo=s["step_lo"], step_hi=s["step_hi"], label=s["label"], ref_segment=j, sim=float(sims[j])))
        rs = [q["ref_segment"] for q in seq]
        seg_match[r] = dict(match=seq, kendall_tau_vs_own_order=float(kendalltau(np.arange(len(rs)), rs)[0]) if len(rs) > 2 else None)
    out["segment_match_to_ref"] = seg_match
    # per-byte learning order and feature onsets across eps
    bo, fo = {}, {}
    R0 = results[ref]
    b0 = {r["byte"]: r["t50"] for r in R0["bytes"]}
    for r in runs[1:]:
        b1 = {x["byte"]: x["t50"] for x in results[r]["bytes"]}
        com = [b for b in b0 if b in b1]
        ra = np.array([b1[b] / b0[b] for b in com])
        bo[r] = dict(n=len(com), spearman_t50=float(spearmanr([b0[b] for b in com], [b1[b] for b in com])[0]),
                     median_t50_ratio=float(np.median(ra)), t50_ratio_q10_q90=[float(np.quantile(ra, 0.1)), float(np.quantile(ra, 0.9))])
        fo[r] = {k: {q: (None if results[r]["features"][k].get(q) is None or R0["features"][k].get(q) is None
                         else float(results[r]["features"][k][q] / R0["features"][k][q])) for q in ("t10", "t50", "t90")}
                 for k in ("lag0", "lag1", "lag2", "lag3", "reset_space", "quote_bacc")}
    out["byte_t50_across_eps"] = bo
    out["feature_onset_ratio"] = fo
    out["segment_labels"] = {r: results[r]["segment_labels"] for r in runs}
    return out


def main():
    runs = sys.argv[1:] or sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(DYN, "r3_a2_chi64_eps*_lr0.02.json")))
    runs = sorted(runs, key=lambda r: -json.load(open(os.path.join(DYN, f"{r}.json")))["cfg"]["init_scale"])
    lad = ladder()
    results, traces, evs_all, segs_all = {}, {}, {}, {}
    abs_thr = None
    for run in runs:
        if abs_thr is None:  # absolute levels from the largest-eps run
            abs_thr = {l: 1.5 * edge0(load(run)["spec"][l][0]) for l in LEGS}
        R, t, evs, segs = analyse(run, abs_thr)
        R["ladder"] = ladder_compare(t, lad, abs_thr)
        results[run], traces[run], evs_all[run], segs_all[run] = R, t, evs, segs
        print(run, "done:", R["n_increments"][PRIMARY], "increments,", len(segs), "segments", flush=True)
    out = dict(primary_rule=PRIMARY, rules=RULES, abs_thr=abs_thr)
    out["cross_eps"] = cross_eps(results, traces, evs_all, segs_all)
    out["runs"] = results
    out = dict(_notes=notes(out), **out)
    json.dump(r3(out), open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


def notes(out):
    """One-line findings with numbers (generated from the results, reference = largest eps)."""
    runs = out["cross_eps"].get("runs") or list(out["runs"])
    N = []
    f = lambda x, d=2: "NA" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    k = lambda x: "NA" if x is None else f"{x / 1000:.1f}k"
    for run in runs:
        R = out["runs"][run]
        e = R["eps"]
        ag = R["rule_agreement_vs_primary"]
        conc = [ag[r]["cross_leg_concordance"] for r in ("max1.25", "max1.5", "edge1.25", "edge2", "depart")]
        tr = R["transit"]
        mn = R["minnorm_check"]["edge1.5"]
        rt = R["rank_table"]["edge1.5"]
        N.append(f"[eps={e}] {R['n_increments'][PRIMARY]} edge1.5 increments over {R['n_ckpt']} ckpts; final ranks "
                 f"{R['final_ranks'][PRIMARY]}; bpb {f(R['final_bpb'], 3)}; first increments B {k(R['first_increment_per_leg'][PRIMARY]['B'])}, "
                 f"A_in/A_out {k(R['first_increment_per_leg'][PRIMARY]['A_in'])}/{k(R['first_increment_per_leg'][PRIMARY]['A_out'])}, "
                 f"A_leg {k(R['first_increment_per_leg'][PRIMARY]['A_leg'])}, emb_c {k(R['first_increment_per_leg'][PRIMARY]['emb_c'])}.")
        N.append(f"[eps={e}] rule robustness: cross-leg order concordance vs edge1.5 = {min(conc):.2f}-{max(conc):.2f} over max1.25/1.5, "
                 f"edge1.25/2, depart (within-leg order is fixed by SV sorting); times shift with the threshold (median |dlog10| "
                 f"{f(ag['edge1.25']['med_abs_dlog10'])} for edge1.25, {f(ag['edge2']['med_abs_dlog10'])} for edge2).")
        N.append(f"[eps={e}] separability: leading increments with rise(1.25->1.5 e0) < gap to next: A_out {tr['A_out']['n_leading_separable']}, "
                 f"A_in {tr['A_in']['n_leading_separable']}, B {tr['B']['n_leading_separable']}, A_leg {tr['A_leg']['n_leading_separable']}; "
                 f"afterwards rise {f(tr['A_out']['median_rise_dex'])} dex vs spacing {f(tr['A_out']['median_spacing_dex'], 3)} dex on A_out "
                 f"(overlap x{f(tr['A_out']['overlap_factor'], 0)}; {f(tr['A_in']['in_transit_median'], 0)} A_in SVs in transit at once, B {f(tr['B']['in_transit_median'], 0)}).")
        bf = R["rank_table"]["bulkfit"]
        N.append(f"[eps={e}] moving-bulk elbow (SVs > 1.5x the extrapolated current bulk) never exceeds {max(max(v) for v in bf.values())}: "
                 f"the spectra fan out continuously (whole bulk lifts) rather than spikes over a frozen bulk; A_out/A_in edge1.5 ranks at "
                 f"22.5k {rt['A_out'][4]}/{rt['A_in'][4]}.")
        N.append(f"[eps={e}] min-norm gauge check: order tau {f(mn['kendall_tau'])} (cross-leg {f(mn['cross_leg_concordance'])}), median "
                 f"|dlog10 t| {f(mn['med_abs_dlog10'], 3)}, {mn['n_disagree_gt2']}/{mn['n_common']} increments differ by >2 ckpts (by leg "
                 f"{ {l: v for l, v in mn['disagree_by_leg'].items() if v} }, steps {[k(x) for x in (mn['disagree_step_range'] or [])]}); "
                 f"state-bond charge drift is {f(R['charge_rel_when_bpb_le4'][0])} already at bpb<=4 ({k(R['step_bpb_le4'])}), {f(R['charge_rel_final'][0])} at the end "
                 f"(a kick in the first escape); the charge D is rank~3 "
                 f"(top-3 eigen-energy {f(R['asymmetry']['at'][min(R['asymmetry']['at'], key=lambda s: abs(int(s) - 22500))].get('D_top3_energy_frac'), 3)}).")
        segs = R["segments"]
        lab = "; ".join(f"{k(s['step_lo'])}-{k(s['step_hi'])} {s['label']} ({100 * s['frac_bpb']:.0f}% of bpb drop)" for s in segs[:4])
        N.append(f"[eps={e}] first quanta (segments of increment windows with distinct byte signatures): {lab}.")
        s0 = segs[0]
        nb = sum(1 for s in segs[4:] if s["label"].startswith("broad"))
        rb = R["segment_robustness"]
        N.append(f"[eps={e}] segmentation robustness: over min_sim 0.3-0.7 x min_size 0.005-0.02 the number of segments is "
                 f"{min(v['n'] for v in rb.values())}-{max(v['n'] for v in rb.values())}, but the first four quanta and their labels recur "
                 f"(see segment_robustness).")
        N.append(f"[eps={e}] quantum 1 contains ranks {s0['ranks']}; the remaining {len(segs) - 4} segments ({nb} of them 'broad': no byte class "
                 f"stands out) carry {100 * sum(s['frac_bpb'] for s in segs[4:]):.0f}% of the drop.")
        bs = R["byte_summary"]
        N.append(f"[eps={e}] per-byte learning is NOT localised to single increments: median byte width log10(t90/t10) = "
                 f"{f(bs['median_log10_width'])} vs {f(bs['bpb_log10_width'])} for bpb; best segment holds a median {100 * bs['median_best_segment_share']:.0f}% "
                 f"of a byte's improvement ({f(bs['median_n_segments_80'], 0)}/{bs['n_segments']} segments for 80%); byte t50 spans "
                 f"{k(bs['t50_q10_q90'][0])}-{k(bs['t50_q10_q90'][1])} (q10-q90), frequent first (Spearman t50 vs log freq {f(bs['spearman_t50_vs_logfreq'])}).")
        bc = bs["by_class"]
        N.append(f"[eps={e}] rare bytes are first made worse then recover: harm/improvement ratio capital {f(bc['capital']['median_harm_ratio'])}, "
                 f"sentence {f(bc['sentence']['median_harm_ratio'])}, newline {f(bc['newline']['median_harm_ratio'])} vs vowel "
                 f"{f(bc['vowel']['median_harm_ratio'])}; space learned in segment 0 ({100 * bc['space']['median_best_segment_share']:.0f}% of its improvement).")
        ft = R["features"]
        N.append(f"[eps={e}] lag memory 1: linear decodability of lag0-2 appears at t50 {k(ft['lag0']['t50'])}/{k(ft['lag1']['t50'])}/{k(ft['lag2']['t50'])} "
                 f"(to {f(ft['lag0']['peak'])}/{f(ft['lag1']['peak'])} bits) BEFORE the first A increment at 1.5 e0 ({k(R['first_increment_per_leg'][PRIMARY]['A_out'])}) "
                 f"and while bpb is flat (leading edge of the first mode's growth); the first escape ({k(ft['lag2']['escape_step'])}) then cuts lag2/lag3 to "
                 f"{f(ft['lag2']['post_escape_min'])}/{f(ft['lag3']['post_escape_min'])} bits.")
        N.append(f"[eps={e}] lag memory 2: lag2/lag3 are rebuilt by later quanta: rebuild t50 {k(ft['lag2'].get('rebuild_t50'))}/{k(ft['lag3'].get('rebuild_t50'))} "
                 f"(segments {ft['lag2'].get('rebuild_segment')}/{ft['lag3'].get('rebuild_segment')}; increments within 1 ckpt: {ft['lag2'].get('rebuild_incr_within1', [])[:6]}), "
                 f"late peaks {f(ft['lag2']['late_peak'])}/{f(ft['lag3']['late_peak'])} @{k(ft['lag2']['late_peak_step'])}/{k(ft['lag3']['late_peak_step'])}; "
                 f"then lag1-3 decline (t50 {k(ft['lag1'].get('decline_t50'))}/{k(ft['lag2'].get('decline_t50'))}/{k(ft['lag3'].get('decline_t50'))}) to "
                 f"{f(ft['lag1']['final'])}/{f(ft['lag2']['final'])}/{f(ft['lag3']['final'])}, together with the reset rise.")
        rs = ft["reset_space"]
        rv = R["reset_vs_ranks"]
        gm = R["gram_motion"] or {}
        late = gm.get("late_100k_end", {})
        N.append(f"[eps={e}] reset_space dips to {f(rs['min'])} @{k(rs['min_step'])} (more carry across spaces during quanta 2-4), crosses 0 at "
                 f"{k(rs['zero_cross'])}, t10/t50/t90 {k(rs['t10'])}/{k(rs['t50'])}/{k(rs['t90'])} -> {f(rs['final'])}: a late change; "
                 f"{100 * rv['frac_rise_after_A_out_saturates']:.0f}% of the rise after A_out stops growing ({k(rv['A_out_final_rank_step'])}), "
                 f"{100 * rv['rise_share_100k_end']:.0f}% after 100k with {rv['A_incr_100k_end']} A-leg increments.")
        strat = [x for x in rv["stratified"] if x["n_with"] >= 3 and x["n_without"] >= 3 and x["mean_without"]]
        if strat:
            N.append(f"[eps={e}] reset rise vs increments, time-stratified (bins with >=3 intervals each way): mean rise in intervals with an A-leg "
                     f"increment / without = " + ", ".join(f"{k(x['steps'][0])}-{k(x['steps'][1])}: {x['mean_with'] / x['mean_without']:.2f}" for x in strat) +
                     f"; overall {100 * rv['frac_rise_in_A_incr_intervals']:.0f}% of the rise in {100 * rv['frac_intervals_with_A_incr']:.0f}% of intervals "
                     f"(weak coupling, no single increment carries it).")
        if late:
            N.append(f"[eps={e}] late (100k-end) bond-Gramian change is {100 * late['G_in']['rot_frac_weighted']:.0f}% (G_in) / "
                     f"{100 * late['G_out']['rot_frac_weighted']:.0f}% (G_out) / {100 * late['BBt']['rot_frac_weighted']:.0f}% (BB^T) eigenbasis rotation vs "
                     f"{100 * gm['growth_8k_25k']['G_in']['rot_frac_weighted']:.0f}/{100 * gm['growth_8k_25k']['G_out']['rot_frac_weighted']:.0f}/"
                     f"{100 * gm['growth_8k_25k']['BBt']['rot_frac_weighted']:.0f}% during 8-25k: reset is completed by reorganisation inside fixed ranks.")
        q = ft["quote_bacc"]
        qs = [n for n, s_ in enumerate(segs) if '"' in s_["top_bytes"] or "quote" in s_["label"].split("[")[0]]
        N.append(f"[eps={e}] quote probe stays weak (balanced acc max {f(q['max'], 3)}, t50 {k(q['t50'])}); no quote-state quantum is resolvable "
                 f"from it; quote/eos bytes' own bits improve mainly in segments {qs[:4]}.")
        L = R["ladder"]
        la = L["abs"]["A_out"]
        N.append(f"[eps={e}] chi-ladder: bpb when A_out first reaches k (abs level) minus ladder(chi=k): " +
                 ", ".join(f"k={c}: {la[c]['minus_ladder']:+.2f}" for c in sorted(la, key=int) if int(c) >= 2) +
                 "; inverse: A_out abs rank when the run first matches ladder(chi): " +
                 ", ".join(f"{c}->{v['ranks_abs']['A_out']}" for c, v in L["first_reach_ladder_loss"].items()))
        a = R["asymmetry"]
        at = a["at"][min(a["at"], key=lambda s: abs(int(s) - 22500))]
        N.append(f"[eps={e}] A_out>A_in asymmetry at ~22.5k: max1.5 {at['max1.5']['A_out']} vs {at['max1.5']['A_in']} (A_in threshold inflated: "
                 f"step-0 top SV {f(a['step0_max']['A_in'], 3)} = h0 direction vs edge {f(a['step0_edge']['A_in'], 3)}); same absolute threshold "
                 f"{at['common_abs_thr']['A_out']} vs {at['common_abs_thr']['A_in']}; participation A_out {f(at['participation']['A_out'], 1)} vs A_in "
                 f"{f(at['participation']['A_in'], 1)} ({f(at['participation']['A_in_excl_top'], 1)} without its h0-aligned top SV, overlap "
                 f"{f(at.get('A_in_top_dir_overlap_h0'))}).")
        g = at.get("gram_counts_lambda_gt_thr2", {})
        if g:
            N.append(f"[eps={e}] residual asymmetry = readout directions: charge identity G_out + h0h0' = G_in + BB' + D gives counts G_out {g['G_out']}, "
                     f"G_in {g['G_in']}, BB' {g['BBt']}, G_in+BB' {g['G_in_plus_BBt']}; G_out's top subspace lies {100 * at['Gout_top_in_Gin_span']:.0f}% in "
                     f"span(G_in) but {100 * at['Gout_top_in_Gin+BBt_span']:.0f}% in span(G_in, BB'): directions written for immediate readout need A_out, not A_in.")
    ce = out["cross_eps"]
    if "abs" in ce:
        for r, v in ce["abs"].items():
            e = out["runs"][r]["eps"]
            N.append(f"[eps {out['runs'][runs[0]]['eps']} -> {e}] increment ORDER preserved at a fixed absolute SV level: Kendall tau "
                     f"{f(v['kendall_tau'])} over {v['n_common']} common (leg, k) (first 40: {f(v['kendall_tau_first40'])}); leg sequences "
                     f"{v['leg_seq_ref'][:24]} vs {v['leg_seq'][:24]}.")
            N.append(f"[eps {out['runs'][runs[0]]['eps']} -> {e}] times scale by log(1/eps): increment time ratio median {f(v['median_ratio'])} "
                     f"(q10-q90 {f(v['ratio_q10_q90'][0])}-{f(v['ratio_q10_q90'][1])}) vs predicted {f(v['ratio_pred_log1_over_eps'])}; byte t50 ratio "
                     f"{f(ce['byte_t50_across_eps'][r]['median_t50_ratio'])} (Spearman of byte order {f(ce['byte_t50_across_eps'][r]['spearman_t50'], 3)}); "
                     f"lag1 t50 ratio {f(ce['feature_onset_ratio'][r]['lag1']['t50'])}, reset t50 {f(ce['feature_onset_ratio'][r]['reset_space']['t50'])}, "
                     f"reset t90 {f(ce['feature_onset_ratio'][r]['reset_space']['t90'])} (late reorganisation does not scale).")
            mt = ce["segment_match_to_ref"][r]["match"]
            pairs = []
            for j in range(4):
                mm = [m for m in mt if m["ref_segment"] == j]
                if mm:
                    pairs.append((out["runs"][runs[0]]["segments"][j]["step_hi"], mm[-1]["step_hi"]))
            N.append(f"[eps {out['runs'][runs[0]]['eps']} -> {e}] end of reference quanta 0-3 vs end of the matched segments: "
                     + ", ".join(f"{a / 1000:.1f}k->{b / 1000:.1f}k (x{b / a:.2f})" for a, b in pairs) + ".")
            sm = ce["segment_match_to_ref"][r]
            N.append(f"[eps {out['runs'][runs[0]]['eps']} -> {e}] signature order: the first segments map to reference segments "
                     f"{[m['ref_segment'] for m in sm['match'][:8]]} (cosine {[round(m['sim'], 2) for m in sm['match'][:8]]}); Kendall tau "
                     f"{f(sm['kendall_tau_vs_own_order'])}. Relative (edge) rules scramble the order (tau {f(ce['edge1.5'][r]['kendall_tau_first40'])} "
                     f"on the first 40) because the smaller bulk lowers their thresholds.")
    return N


if __name__ == "__main__":
    main()
