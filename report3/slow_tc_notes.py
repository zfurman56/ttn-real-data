"""T-curv and T-poly results -> report3/data/slow.json (T_curv, T_curv_untied, T_poly; notes appended to _notes_hmany)."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "data", "_dyn", "slow", "merged")
SLOWJ = os.path.join(HERE, "data", "slow.json")


def J(f):
    p = os.path.join(C, f)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    S = json.load(open(SLOWJ))
    notes = [n for n in S.get("_notes_hmany", []) if not n.startswith(("[T-curv", "[T-poly"))]
    for key, fn, lab in (("T_curv", "tcurv_r3_a2_chi64_eps0.1_lr0.02.json", "tied eps 0.1"),
                         ("T_curv_untied", "tcurv_r3_u_chi64_eps0.1_lr0.02.json", "untied eps 0.1 (no gauge projection)")):
        d = J(fn)
        if not d:
            continue
        S[key] = d
        rows = sorted(d.values(), key=lambda r: r["step"])
        ch = [r["curv_hess"] for r in rows]
        cs = [r["curv_hess_slow"] for r in rows]
        lam = [r["lam_top"] for r in rows]
        txt = ("[T-curv, %s, %d checkpoints %dk-%dk] Directional curvature of the full training loss along the 1k-step "
               "velocity (gauge projected out for the tied model): v^T H v/|v|^2 = %s; along the slow component (outside the "
               "converged top GN Lanczos modes; slow share of |v|^2 %.3f-%.4f): %s; lambda_max %.0f-%.0f. Negative at %d/%d "
               "(full) and %d/%d (slow) checkpoints. Minimum full %.4f, minimum slow %.4f." % (
                   lab, len(rows), rows[0]["step"] // 1000, rows[-1]["step"] // 1000,
                   ", ".join("%.3g" % v for v in ch), min(r["slow_share"] for r in rows), max(r["slow_share"] for r in rows),
                   ", ".join("%.3g" % v for v in cs), min(lam), max(lam), sum(v < 0 for v in ch), len(ch), sum(v < 0 for v in cs), len(cs),
                   min(ch), min(cs)))
        notes.append(txt)
    tp = J("tpoly_r3_a2_chi64_eps0.1_lr0.02.json")
    if tp:
        S["T_poly"] = tp
        for st, r in sorted(tp.items(), key=lambda x: int(x[0])):
            sig = [k for k, v in r["tstat"].items() if k != "1" and abs(v) > 5]
            notes.append(
                "[T-poly %sk] write = top out-leg singular pair, read = top readout singular pair of the PAST 20k-step "
                "displacement (gauge projected out). L(a, b) on a 9x9 grid (range = past amplitudes, loss span %.4f nats): "
                "fitted coefficients %s; |t| > 5 for %s. Mixed d2L/dadb at 0 = %.3g; dL/da at b = +-r_b: %.3g / %.3g. Regime-A form "
                "(only ab and a^2 b^2) %s. Prediction of the next ~20k steps from the polynomial (gradient flow in (a, b), rest "
                "frozen): (a, b) -> (%.3g, %.3g), dL %.3g; real (%.3g, %.3g), real dL %.3g (the loss along the real (a, b) alone "
                "changes by %.3g)." % (
                    int(st) // 1000, r["L_range"], {k: float("%.3g" % v) for k, v in r["coef"].items() if k != "1"}, sig,
                    r["mixed_d2L_dadb_at0"], r["complementary_grad"]["dL_da_at_b=+rb"], r["complementary_grad"]["dL_da_at_b=-rb"],
                    "is NOT the dominant structure: diagonal curvature a2/b2 and linear terms dominate" if
                    abs(r["coef"]["a2"]) + abs(r["coef"]["b2"]) > abs(r["coef"]["ab"]) else "holds",
                    r["predicted"]["a"], r["predicted"]["b"], r["predicted"]["dL_poly"], r["real"]["a"], r["real"]["b"],
                    r["real"]["dL"], r["real"]["L_along_real_ab"]))
    S["_notes_hmany"] = notes
    json.dump(S, open(SLOWJ, "w"))
    print("\n".join(n for n in notes if n.startswith(("[T-curv", "[T-poly"))))


if __name__ == "__main__":
    main()
