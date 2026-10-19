"""H-many / H-tucker / E7 / E8 results -> report3/data/slow.json (keys HM_*, E7_*, E8_*, notes in _notes_hmany)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "data", "_dyn", "slow")
SLOWJ = os.path.join(HERE, "data", "slow.json")
REF = "r3_a2_chi64_eps0.1_lr0.02"


def J(*p):
    f = os.path.join(C, *p)
    return json.load(open(f)) if os.path.exists(f) else None


NOTES = [
    "[H-many 1, per-unit sharpness] Units: the 5,000 nonlocal.py val contexts (bits on the true next byte), and 225 groups of >= 5 "
    "contexts sharing a (last byte -> next byte) transition. Late window 20k-400k (tied eps 0.1). Each unit is fitted with "
    "y0 + D sigmoid((log10 t - mu)/w); width W = 10-90% in dex. 'Big': |D| > 3x the unit's checkpoint-to-checkpoint noise and mu "
    "inside the window. That holds for 2343 contexts (47%) and 104 groups. 'Localised': the sigmoid beats a quadratic-in-log-t fit "
    "by more than the 95% quantile of BOTH nulls (smooth fit + time-permuted residuals; smooth fit + phase-randomised residuals, "
    "which keep the noise's temporal correlation). 1194 contexts (51% of big, 24% of all) and 49 groups (47% of big) are localised. "
    "Widths of localised units (q10/q25/q50/q75/q90): contexts 0.07/0.12/0.21/0.34/0.51 dex, groups 0.12/0.18/0.30/0.44/0.59 dex. "
    "All big contexts: median 0.27. Null widths: median 0.74 (permuted) / 0.65 (phase-randomised) dex. Onsets of big units: q10/q50/q90 "
    "= 23k / 39k / 183k; IQR 0.50 dex (contexts) / 0.44 (groups). Width/onset-IQR is ~0.4 (contexts) to ~0.7 (groups); the median "
    "width is ~1/4 of the 10-90% onset span (0.9 dex). The finest units are moderately localised: sharper than smooth+noise, "
    "staggered over ~1 dex, but not << the onset spread. Seed 1 and the rerun give the same distributions (units.json).",
    "[H-many 2, seed jitter] r3_d_base_rerun (same config, same seed) reproduces the reference unit by unit (median relative rms "
    "difference 0.05, corr(mu) 0.98). The GPU replay is deterministic enough that it is not an independent noise draw. r3_d_base_s1 "
    "(same config, seed 1: other init AND batch order) differs. Unit step amplitudes agree (corr(D) 0.69 contexts / 0.65 groups) but "
    "onsets barely (corr(mu) 0.30 / 0.23). Median |d mu| is 0.21 dex (contexts) / 0.18 (groups), and 0.18 / 0.08 for units localised "
    "in both runs, against a median width of 0.27 / 0.39 and an onset IQR of 0.50 / 0.44. Per-unit curves differ by a relative rms "
    "of 1.31 (contexts) / 1.01 (groups) while the aggregate differs by 0.13 / 0.21. Same content, seed-dependent unit timing, "
    "agreeing aggregate: the H-many signature, not a common smooth drift.",
    "[H-many 3, label-free decomposition] Fisher-weighted late change of the log-probs (5000 contexts x 73 bytes x 187 checkpoints; "
    "60 PCs = 97.5% of the variance), fitted with K sigmoids in log t (greedy + refinement) vs a Chebyshev basis of degree K. Residual "
    "fraction (sigmoids / polynomials): K=1 0.279/0.319, 2 0.138/0.148, 4 0.075/0.079, 8 0.056/0.059, 14 0.050/0.052. The noise floor "
    "from second differences is 0.053. Component widths shrink as K grows (median 1.6 dex at K=1 -> 0.31 at K=14), but the sigmoid "
    "basis is never better than the smooth basis by more than 0.04 of the variance, and both reach the noise floor at K~8-10. At the "
    "level of aggregate function components the late trajectory is indistinguishable from smooth. The localisation seen in units "
    "averages out in the PCs.",
    "[H-many 4, tracked Tucker directions] Singular vectors of A's out-state and in-state unfoldings and of the centred readout B, "
    "matched between consecutive checkpoints (Hungarian on |overlap|, sign-fixed; median overlap 0.998, minimum 0.57-0.69 at "
    "near-degenerate crossings). Absolute singular values in the trained gauge. Late amplitudes grow smoothly: out-leg 13/64 big, "
    "sigmoid widths >= 2.2 dex (~linear in log t), 1 localised; in-leg 19 big, widths >= 5.5 dex, 2 localised; B 24 big, widths "
    "0.7-3.6 dex (median 2.2), 18 pass the gain test but are broad. Individual directions rotate almost completely over the late "
    "window (cumulative rotation median 0.97 out / 0.98 in / 0.86 B). No step-like amplitudes at the Tucker level.",
    "[H-tucker (i) time] For each localised unit, the maximal activity excess (growth |d log sigma| or rotation 1 - overlap^2 per "
    "interval, relative to the direction's late mean rate) of any tracked direction inside the unit's window, vs the same units at "
    "random times. Contexts: out-leg growth: 21% of units above the null's 95% (5% expected), median 1.53 vs 1.16; out-leg rotation "
    "31% (3.59 vs 3.31); in-leg 6% / 7% (null); B growth 24%, rotation 6%. Groups are similar (out 20% / 24%, in 4% / 0%, B 24% / 2%). "
    "There is a weak time coincidence for the out-state leg and the readout, none for the in-state leg.",
    "[H-tucker (ii) content, (iv) class] For each localised group, the time-matched out-leg (or in-leg) direction's change over the "
    "unit's window, applied alone to A at the window start. The median cosine of the resulting change in centred log-probs with the "
    "unit's actual change is -0.013 (out) / -0.033 (in), vs -0.005 / +0.029 for random tracked directions and 0.41 for the full A "
    "change; it beats random in 41-43% of units (chance 50%). The transitions' content is NOT carried by a single tracked Tucker "
    "direction. (iv) By |d log sigma|^2 vs rotation, 0-4% would be (a) growth and the rest (b) rotation, but with (ii) negative the "
    "label is moot. (iii) Causal surgery was not run: there is no candidate direction. H-tucker in its single-direction form is not "
    "supported. A distributed (subspace-level) carrier is left open.",
    "[E7 eps shift] Absolute eps shift of the non-local gain (gain_4; best shift onto eps 0.1): tied 10.0k (0.03) / 15.0k (0.01), "
    "untied 44k / 81k (rms 0.004-0.012 vs 0.02-0.05 unshifted). Shifts of candidate cascade ends: out-leg rank 50% (absolute threshold "
    "common to the eps runs of a family) tied 21.8k / 31.9k, untied 67k / 112k; rank 90% tied 34k / 50k, untied 100k / 186k; loss-drop "
    "rate below 25% of its peak tied 13.4k / 7.9k, untied 7.5k / 15k; escape (bpb < 6) tied 4.5k / 7.7k, untied 5k / 10.8k. No "
    "definition equals the gain shift. Gain shift / rank-50 shift = 0.46-0.47 (tied), 0.66-0.73 (untied); the gain shift lies between "
    "the escape shift and the out-leg-rank shift. The out-leg rank keeps rising through the slow regime (untied to ~500k), so 'end of "
    "the early cascade' is not sharply defined.",
    "[E7 power laws] L(t) - L_inf and G_inf - G(t), each with free (y_inf, amplitude, alpha), window t >= max(30k, t0 + 10k). With "
    "t0 = escape: tied alpha_L 0.78 / 1.05 / 1.20 vs alpha_G 0.47 / 0.71 / 0.69 (eps 0.1 / 0.03 / 0.01; R^2 >= 0.997). With t0 = 0: "
    "alpha_L 0.98-1.50, alpha_G 0.63-1.16. Untied: alpha_L 0.32-0.60, while the gain fit runs to the alpha -> 0 bound (log-like). The "
    "exponents are not shared and not ~0.26. The power-law fits are poorly constrained (alpha trades off against y_inf), and a log-t "
    "law fits the gain equally well.",
    "[E8 residual correlation] C_d(t) = E[r_t (x) z_{t-d}], with r = e_y - p (minus the logit gradient) and z = h_{t-d-1} (x) leaf_{t-d} "
    "(normalised state entering step t-d, normalised leaf). In the full 73 x 2048 space with 8000 val windows it is at the noise floor "
    "(window-permuted null; SNR 1.0-1.6 even at d = 1-3): the model's own residual has almost no linear lag-d correlation left with "
    "its write patterns. With 32,768 train windows, z on its top-64 PCs and r on its top-24 PCs (3 permutation nulls), the signal is "
    "SNR 1.3-3.8 out to d ~ 8-12 and decays slowly: kappa_res = 0.05 / 0.04 / 0.10 / 0.15 / 0.12 nats/byte at 20k / 50k / 100k / 200k "
    "/ 400k. Carrier exponents at the same steps: gap g = lambda1 - lambda2 0.49 / 0.36 / 0.32 / 0.29 / 0.26; lambda1 - lambda6 0.61 / "
    "0.44 / 0.39 / 0.36 / 0.33; annealed g_ann 0.45 / 0.32 / 0.26 / 0.23 / 0.22; |lambda1| 0.61 / 0.78 / 0.81 / 0.81 / 0.77 "
    "(|lambda2| 1.1). kappa_res + g_c = 0.3-0.6 (gap/band/annealed) or 0.9-1.3 (absolute exponents): not 1.9 under any reading of g_c.",
]


def main():
    S = json.load(open(SLOWJ))
    S["HM_units"] = J("hmany", "units.json")
    S["HM_decomp"] = J("hmany", f"decomp_{REF}.json")
    t = J("hmany", f"tucker_{REF}.json")
    if t:
        for leg in t["legs"].values():
            leg.pop("per_direction", None)
    S["HM_tucker_tracked"] = t
    S["HT_time"] = {lv: J("hmany", f"htucker_time_{REF}_{lv}.json") for lv in ("context", "group")}
    S["HT_content"] = {leg: J("hmany", f"htucker_content_{REF}_group_{leg}.json") for leg in ("out", "in")}
    S["E7"] = J("merged", "e7.json")
    S["E8_full"] = {r: J("merged", f"e8_{r}.json") for r in (REF, "r3_u_chi64_eps0.1_lr0.02")}
    S["E8_reduced"] = J("merged", f"e8b_{REF}.json")
    S["_notes_hmany"] = NOTES
    json.dump(S, open(SLOWJ, "w"))
    print("wrote", [k for k in S if k.startswith(("HM_", "HT_", "E7", "E8"))])


if __name__ == "__main__":
    main()
