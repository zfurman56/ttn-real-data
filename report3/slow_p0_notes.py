"""Phase-0 notes for report3/data/slow.json (written by `python report3/slow_p0_notes.py`)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slow_p0 as P0  # noqa: E402

NOTES = [
    "[P0 gauge, exact symmetry] Because the forward pass restores the accumulated norms, the output is the unnormalised product "
    "h0 M_x1..M_xt B. So the full GL(64) similarity A_j -> S^-1 A_j S, B -> S^-1 B, h0 -> h0 S is exact: logits change by 4.7e-15 "
    "(relative) under a random finite S at 100.7k. The earlier T4 used only O(64). The tangent used here is gl(64) [A_j, X], -X B, h0 X "
    "+ input-leg GL(32) fixing the constant channel + softmax B-shift (5152 dims). The projection is LSQR on the explicit map (adjoint "
    "error 9e-13).",
    "[P0 gauge share, re-done] Gauge component of the motion, integrated along the trajectory (sum over 278 successive checkpoint "
    "pairs, tangent at each midpoint), as a share of sum |dtheta|^2: 8-25k 4.6% (orthogonal only: 0.24%), 25-100k 0.56% (0.16%), "
    "100k-400k 0.60% (0.33%); as a share of path length 15% / 7.4% / 7.5%. Long chords (the old T4 style): 100.7k->400k 5.8% "
    "(tangent at 100.7k) / 13.2% (at 400k), vs 3.0% / 10.8% orthogonal only. Gradient flow has no velocity along orbits, so the "
    "per-interval gauge motion is a finite-step (EoS) effect. Long chords overstate it through curvature. Conclusion unchanged: "
    "under 1% of the late motion energy is gauge.",
    "[P0 Gramian rotation, GL-invariant re-check] Invariant observable: R[c, (f, v)] = centred logits after context c (1000 val "
    "12-byte contexts) followed by future f (24 four-byte data strings, prefixes 0..4), rows normalised (the function itself, hence "
    "GL-invariant). Eigen-rotation share of the history Gram R R^T (the same 1 - |dlambda|^2/|dG|^2 statistic as quanta.py's "
    "Gramian rotation): 8-25k 40%, 25-100k 47%, 100k-400k 52% (Gramian G_in/G_out: 14/35%, 23/28%, 48/57%). Principal-subspace "
    "rotation of the top-32 future-side singular subspace: 93% (8-25k), 64% (25-100k), 51% (100k-400k). The late re-organisation at "
    "nearly fixed spectrum is confirmed by an invariant measure (~50%). The early-vs-late contrast in the Gramian numbers is weaker "
    "in invariant terms (40% vs 52%).",
    "[P0 kernel drift in its own metric, re-done] The own-metric comparison was made in each checkpoint's own per-context Fisher "
    "eigenbasis, where 42-49% of matched axes flip sign. Lifting both operators into common logit coordinates (K_lift = U K_own U^T, "
    "compared exactly via the per-context basis change W_c = U0_c^T U1_c) gives a relative Frobenius change per doubling of t of "
    "1.01 / 0.65 / 0.48 / 0.38 (eps 0.1: 15-29k / 29-61k / 61-119k / 119-241k), 1.81 / 0.81 / 0.50 / 0.45 (eps 0.03) and "
    "0.98 / 0.55 / 0.43 (eps 0.01, from 31.6k). Alignment is 0.39 / 0.78 / 0.88 / 0.92; top-1000 eigenspace overlap 0.50 / 0.70 / "
    "0.80 / 0.84. The ~100% per doubling was a basis artefact. The operator that drives the dynamics changes 38-65% per doubling "
    "late, somewhat more than the fixed-metric Jacobian kernel (27-57%), because the predictions' Fisher metric also moves (the "
    "top-10 per-context Fisher directions rotate ~13% per doubling late).",
    "[P0 drive: the instantaneous gradient does not give the drift] C_d = bits(y | x) - bits(y | x with one letter changed d bytes "
    "back), on cross-space (previous-word) pairs by d and on within-word pairs. At 100.7k the instantaneous full-batch drive "
    "-<grad C_d, grad L> (65k windows; chunk SE 7%) is -0.38 /tau for pw_all and +3.7 /tau for in_all (cos(grad C, -grad L) = "
    "-0.49 / +0.44), while the measured dC/dtau is +1.4e-4 / +9e-4: off by 1000x, sometimes in sign. Averaging the full-batch "
    "gradient over 512 replayed iterates does not converge either (|g_avg| / |g_inst| = 0.49). Reason: at eta lambda_max ~ 1.8-2 "
    "(edge of stability) the gradient is dominated by oscillating, cancelling components. The mean velocity over 2650 steps is "
    "only 1.6% of the instantaneous gradient norm.",
    "[P0 drive along the actual path] Exact first-order bookkeeping on the replayed SGD path (32,768 steps from each checkpoint; "
    "per-step minibatch gradient = the update; grad C refreshed every 2048 steps). Per-step drives cancel over steps to 1e-4 (tied; "
    "|sum| / sum|.| = 4e-5 to 1.5e-4) and 2-7e-3 (untied). The path velocity is nearly orthogonal to grad C (cos 1e-3 to 6e-3). The "
    "path-integrated first-order prediction reproduces the measured dC: tied pw_all 0.187 vs 0.199 (20k), 0.037 vs 0.055 (50k), "
    "0.026 vs 0.030 (100k). It is worse for within-word (0.27 vs 0.44 at 100k, 0.07 vs 0.27 at 200k) and for the small far-distance "
    "group (pw_9to14). The residual is second order in the oscillating displacement (curvature of C along the EoS oscillation, a "
    "rectification term). Replay-measured rates agree with the checkpoint trends (e.g. pw_all 3.0e-4 vs 3.2e-4 /tau at 20k; "
    "4.6e-5 vs 6.0e-5 at 100k). The A share of the cross-word path drive is 60-73% untied. Tied it is erratic (25-350%; the "
    "B/emb/h0 parts partly cancel it).",
    "[P0 per-occurrence decomposition] Each occurrence (position) j treated as an independent copy of the core, at identical "
    "weights; exact per-step stacked backward over the whole 32k-step path. TIED: per-occurrence contributions are large and "
    "antisymmetric in position (early occurrences negative, late positive; e.g. 100k pw_all: -2.07 at j=3 ... +1.87 at j=11). They "
    "cancel to |sum| / sum|a_j| = 3e-4 to 4e-3, and the (distance, crosses-a-space) groups cancel to 4.5e-4 (16k-step every-step "
    "JVP decomposition at 100k: cross total +7.82 vs within -7.81, net 0.009). UNTIED (separate cores): no such cancellation. "
    "pw_all ratio 0.69-0.98, with contributions of one sign concentrated in the last 4-5 cores (positions 11-15, next to the "
    "supervised outputs). Within-word drive does cancel across cores late (ratio 0.30 / 0.02 / 0.08 at 100k / 200k / 360k; early "
    "cores negative, late positive). Reading: the tied per-occurrence split is dominated by a telescoping, gauge-like component. "
    "Per-occurrence local similarity insertions are not symmetries, but their sum over positions is. So it is not evidence of "
    "competing demands. In the untied model the cross-word drive is not small because occurrences cancel. It is small because the "
    "velocity is almost orthogonal to grad C and the per-step drives cancel in TIME (SGD noise plus the EoS oscillation; 99.7-99.99% "
    "cancellation). Within-word memory does show cross-position conflict late in the untied chain.",
    "[P0 gate law vs drive] The old T1 'gate' |grad C_d|^2 is a susceptibility. Its d-dependence is not the drive's: at 100k "
    "|grad C_d| falls only from 17 (d=3) to 2.3 (d=14), while the realised cross-word rates fall from 1-2e-4 (d=3-5) to ~1e-5 or below "
    "(d >= 9, within noise). The instantaneous drive changes sign with d, cos(grad C_d, -grad L) going from +0.48 (d=3) to -0.55 "
    "(d >= 7). So the T1 'gate law' says nothing about the rate at which far features grow. That is set by the time-averaged "
    "(path) drive, and the far-distance (d >= 9) rate is at the noise level over 32k steps late.",
]

SUPERSEDED = {
    "[T4 gauge]": "the orthogonal-only tangent understated the gauge share; the full GL(64) tangent gives chords 5.8%/13.2% and a "
                  "path-integrated energy share of 0.6% late; see P0_gauge_GL and the P0 notes",
    "[kernel drift] the NTK keeps changing": "the own-metric numbers (~1.0 per doubling) were a sign-flip/basis artefact; lifted into "
                  "common logit coordinates the drift is 1.01/0.65/0.48/0.38 per doubling; the fixed-metric numbers stand",
    "[T1 gate law]": "|grad C_d|^2 is a susceptibility, not the drive; see the P0 drive notes",
    "[M2b scale channel]": "built on the T1 susceptibility G_d; the channel split is still valid as a statement about |grad C_d|^2 only",
}

if __name__ == "__main__":
    extra = sys.argv[1:]
    P0.write_p0(NOTES + extra, SUPERSEDED)
