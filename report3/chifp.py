"""Same-mechanism fingerprints of the space reset across chi (TinyStories, SGD r3_a2 recipe). python report3/chifp.py -> data/chifp.json

Per run (cached ladder metrics + checkpoints):
  - timing: escape (loss 10% of the way down from the plateau), reset minimum after the escape, reset t50/t90 from that minimum;
    loss dropped after 30k and after 3x the escape step;
  - eps clock: per chi, seed 0, eps 0.1 / 0.03 / 0.01 -> shifts of escape and reset t50/t90, and a shift-vs-rescale fit of the
    reset curve (stuteach.fit_shift_rescale, from the eps-0.1 reset minimum to the end);
  - implementation (gauge-free): per checkpoint, the eigenvalues of the space / newline / letter transfer matrices M_x (normalised
    leaf; M_x -> S^-1 M_x S under the state gauge, so eigenvalues are invariant): |lambda_2| / |lambda_1| (0 = rank-one-like: every
    state sent to one direction) and the mean |lambda_k| / |lambda_1| over k >= 2, for space, newline and the median lowercase letter.
"""
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", JAX_PLATFORMS="cpu",
                  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false")
if os.environ.get("CHIFP_CORE"):
    os.sched_setaffinity(0, {int(os.environ["CHIFP_CORE"])})
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import json

import numpy as np

import ladder as L
import stuteach as STT

RUNS = {64: dict(s0={0.1: "r3_a2_chi64_eps0.1_lr0.02", 0.03: "r3_a2_chi64_eps0.03_lr0.02", 0.01: "r3_a2_chi64_eps0.01_lr0.02"},
                 s1="r3_d_base_s1")}
for c in (32, 16, 8, 4):
    RUNS[c] = dict(s0={0.1: f"r3_TS_chi{c}_s0", 0.03: f"r3_TS_chi{c}_s0_eps0.03", 0.01: f"r3_TS_chi{c}_s0_eps0.01"}, s1=f"r3_TS_chi{c}_s1")


def ready(run):
    return os.path.exists(os.path.join(L.RESULTS, run, "result.json")) and os.path.isdir(os.path.join(L.CACHE, "m", run))


def timing(run):
    s = L.load_series(run)
    st, ce = s["steps"], s["ce_pos"][:, -1]
    sp = L.space_symbol(L.parse_src(L.src_of_cfg(L.run_cfg(run))))
    rs = -(s["reset_sum"][:, sp] / np.maximum(s["reset_cnt"][:, sp], 1))
    fin = float(np.mean(ce[-3:]))
    esc = float(st[np.argmax(ce < ce[0] - 0.1 * (ce[0] - fin))])
    m = st >= esc
    i0 = int(np.flatnonzero(m)[np.argmin(rs[m])])
    rmin, rfin = float(rs[i0]), float(np.mean(rs[-3:]))
    tq = {}
    for q in (0.25, 0.5, 0.9):
        k = np.flatnonzero((st > st[i0]) & (rs >= rmin + q * (rfin - rmin)))
        tq[str(q)] = float(st[k[0]]) if len(k) else None
    at = lambda t: float(np.interp(np.log(t), np.log(np.maximum(st, 1)), ce))
    atr = lambda t: float(np.interp(np.log(t), np.log(np.maximum(st, 1)), rs))
    return dict(run=run, escape=esc, final_bits=fin, reset_min=rmin, t_reset_min=float(st[i0]), reset_final=rfin, reset_t=tq,
                loss_after_30k=at(30e3) - fin, loss_after_3esc=at(3 * esc) - fin, reset_at_30k=atr(30e3), reset_at_3esc=atr(3 * esc),
                _st=st, _rs=rs, _ce=ce)


def eps_clock(T):
    """T: {eps: timing}. Shifts relative to eps 0.1, and shift-vs-rescale for the reset curve and the loss curve."""
    a = T[0.1]
    out = {}
    for e, b in T.items():
        if e == 0.1:
            continue
        o = dict(d_escape=b["escape"] - a["escape"], escape_ratio=b["escape"] / a["escape"],
                 log_eps_ratio=float(np.log(1 / e) / np.log(10)))
        for q in ("0.5", "0.9"):
            if a["reset_t"][q] and b["reset_t"][q]:
                o[f"d_reset_t{q}"] = b["reset_t"][q] - a["reset_t"][q]
                o[f"reset_t{q}_ratio"] = b["reset_t"][q] / a["reset_t"][q]
        lo, hi = a["t_reset_min"], min(a["_st"][-1], b["_st"][-1])
        for nm, ya, yb in (("reset", a["_rs"], b["_rs"]), ("loss", a["_ce"], b["_ce"])):
            f = STT.fit_shift_rescale(a["_st"], ya, b["_st"], yb, lo, hi)
            best = min(f["rms_shift"], f["rms_factor"])
            f["verdict"] = ("no eps offset" if f["rms_none"] <= 1.1 * best else "shift" if f["rms_shift"] < 0.75 * f["rms_factor"]
                            else "rescale" if f["rms_factor"] < 0.75 * f["rms_shift"] else "ambiguous")
            o[f"fit_{nm}"] = f
        out[str(e)] = o
    return out


def implementation(run, n=36):
    _, meta, _ = L.ts_meta()
    voc = meta["vocab"]
    sp, nl = voc.index(" "), voc.index("\n")
    lets = [voc.index(ch) for ch in "abcdefghijklmnopqrstuvwxyz" if ch in voc]
    st = np.array(sorted(L.ckpt_steps(run)), float)
    pick = np.unique(np.searchsorted(st, np.exp(np.linspace(np.log(1000), np.log(st[-1]), n))).clip(0, len(st) - 1))
    rows = []
    for s in st[pick]:
        Ms = L.transfer(L.load_params(run, int(s)))
        ev = -np.sort(-np.abs(np.linalg.eigvals(Ms)), axis=1)  # [V, chi], |lambda| descending
        r2 = ev[:, 1] / ev[:, 0]
        rm = ev[:, 1:].mean(1) / ev[:, 0]
        rows.append(dict(step=float(s), space_l2=float(r2[sp]), newline_l2=float(r2[nl]), letter_l2_med=float(np.median(r2[lets])),
                         space_lmean=float(rm[sp]), newline_lmean=float(rm[nl]), letter_lmean_med=float(np.median(rm[lets]))))
    return rows


def main():
    out = {}
    for c, R in RUNS.items():
        o = {}
        T = {e: timing(r) for e, r in R["s0"].items() if ready(r)}
        if R["s1"] and ready(R["s1"]):
            T1 = timing(R["s1"])
            o["seed1"] = {k: v for k, v in T1.items() if not k.startswith("_")}
        o["timing"] = {str(e): {k: v for k, v in t.items() if not k.startswith("_")} for e, t in T.items()}
        if 0.1 in T and len(T) > 1:
            o["eps_clock"] = eps_clock(T)
        if 0.1 in T:
            o["implementation"] = implementation(R["s0"][0.1])
        out[str(c)] = o
        L.log("chi", c, "runs", list(T))
    L.jdump(out, os.path.join(HERE, "data", "chifp.json"))


if __name__ == "__main__":
    main()
