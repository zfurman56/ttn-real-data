# Open-ended consult: what actually explains the "slow regime"? (2026-10-21)

## System
- **Model:** a tied MPS byte language model (uniform chain: one core A, leaf [1, emb], readout B; every-position next-byte cross-entropy).
- **Training:** plain SGD/GD from a small balanced init.
- **Two regimes.**
  - Early: quantised saddle-to-saddle escapes. Ordered Tucker-rank increments on a log(1/ε) clock, interpretable quanta.
  - Then a long "slow regime" (30k–400k steps on TinyStories, χ=64). Memory length grows ~log t; older-context use, priming and the space reset keep growing; there are no sharp parameter events; it is gradient flow (collapses in lr·t).

## Key evidence collected
1. **Exact minimal model.** Tied MPS, V=4, window 8, χ=16/32, exact population GD, data = a log-linear Markov chain with 48 weak dependencies at lags 1–8 plus a strong lag-1 skeleton. It reproduces the slow regime: long-lag gain linear in log t, a frontier at ~1 lag per e-fold.
   - **Prony / linear-response reduction:** H_d ≈ Rᵀ M̄^{d−1} W holds (corr 0.9992).
   - **Exact Gauss–Newton removes the slow regime:** every lag is learned in 2–8 GN steps vs 9k–73k GD steps.
   - **GN also removes the INITIAL plateau:** from init every lag is learned in 3–14 GN steps.
   - **A function-preserving similarity transform A' = SAS⁻¹** raises GD's late-lag speed ×4.6 (forecast 4×); GN is nearly invariant.
   - **Zero-fit given the measured GD kernel along the run:** the CONDITIONAL kernel (late-lag mobility with shorter lags held fixed) predicts lag 5–8 half-times to 0.5–1.2×. The raw kernel is 3–12× too fast. Gram condition number 3e5 → 9e3 over the late window.
   - **Raw mobility** falls ~2.5–3× per lag and grows over time as the transfer spectrum lengthens.
   - **The transfer spectrum is slaved:** perturbed, it is restored within ~6.6k steps. Onsets move only 3–7%.
   - **No events.** Displacement PCs are Legendre artefacts of smooth curves; eigenvalue collisions carry random-level velocity. Curvature along the velocity is ≥ 0 (valley-like) in 89% of late intervals.
   - **Few vs many modes.** With few planted modes (1 per lag), margins accelerate into the steps (an escape signature); with many they decelerate.
   - **Strength dependence.** Doubling one mode's strength moves its onset only 1.22× and delays a neighbour 2× (competition).
   - **Falsified mechanisms:** interference-limited transport (reweighting, slaving and additive-architecture tests all failed); positional conflict between prefix lengths; a 1/χ mean-field law.
2. **White-input conditioning rung.** An 8-lag target fit by a linear RNN shows a ×12 lag disparity; direct per-lag coefficients or response-space GN show none.
3. **TinyStories (χ=64).** Damped GN with fixed damping at batch 65k–131k: ~60 GN steps reproduce 50k–135k GD steps, including the long-context features (from 100k, priming jumps to GD's 236k level). At batch 16k GN fails; the minimal-model calibration shows the slow directions are low-SNR per batch ("conditioning × estimation"). GN uses ~9× fewer samples than GD over the same stretch.
4. **Planted single dependencies (real size).**
   - Each is a damped two-factor (write × read) channel: re-escape delay after a read shrink saturates in α; with the read frozen, linear growth; the switch-off decay is additive in read and carrier relaxation.
   - Seeds set the clock: injected seeds give lasting advances.
   - Growth ∝ ρ² late.
   - Modes compete: the weaker one loses amplitude while the stronger escapes.
   - Long lags need a carrier built before the background contracts it. In pure planted data, lags 4–5 escape while 8–12 do not; the per-lag penalty matches the background's transport (0.63 per step), not a uniform exponential.
   - Inside TinyStories a ready carrier exists: escapes are ~5× faster than the pure benchmark, with rate ∝ ρ·p^0.73.
5. **Blind control.** Real planted ~0.5-dex functional quanta inside the TinyStories slow regime are invisible to single-run parameter detectors (they need twin contrasts). So late quantisation is NOT excluded.
6. **Across all runs** (TinyStories seeds, student–teacher proxies), the time to learn the gain from lag ≥ k grows ×1.3–1.45 per byte while the gain halves per byte, i.e. t ∝ strength^(−0.3…−0.55). Not Saxe (−1).
7. **Student–teacher.** A student of an unrealisable χ=128 teacher reproduces the TinyStories early cascade AND slow regime; a T1m4 teacher (no dependence beyond 4 bytes) kills log-t memory growth, older-context gain and priming, but keeps per-context steps and the space reset.

## The user's objection
"Just saying 'it's the parametrisation' feels thin. If you applied natural gradient to a deep linear network you would also remove the quantised saddle-to-saddle dynamics. So 'it's the parametrisation' doesn't explain the slow regime as separate from the quantised stuff."

## Our tentative response (critique it)
- **Two different sources of low curvature.**
  - Early: small factors near saddles (DLN-like); the clock is the seed.
  - Late: O(1) parameters, but long-lag responses pass through d−1 powers of a contracting shared transfer (Krylov/Vandermonde attenuation and collinearity); the clock is the conditional mobility.
- **Evidence:** curvature along the velocity ≥ 0; the conditional kernel predicts late clocks; lag-ordered rather than strength-ordered; the disparity needs shared powers (white-input rung).
- **But** per-mode, late planted modes still behave two-factor and saddle-like (seed injection, saturating re-escape delay). So the honest picture may be "small two-factor escapes whose rates are throttled by attenuation/collinearity plus competition".
- **Proposed separating tests:**
  1. a DLN-style control: independent per-lag two-factor products h_d = r_d w_d from small init (saddles, no shared powers);
  2. selective preconditioning in the minimal model: remove only the small-factor degeneracy (per-factor/balanced rescaling) vs only the cross-lag Krylov collinearity;
  3. a per-mode time budget: the seed term log(1/seed)/rate vs the carrier/conditional-mobility term.

## Your task
Open-ended. What do you think actually explains the slow regime, and how does it relate to the quantised saddle-to-saddle regime? Is the "two sources of low curvature" distinction real and well-posed, or is it one phenomenon (saddle-to-saddle in a Krylov-structured model, smeared by many weak overlapping modes)? Is there a natural theoretical object we're missing, e.g.:
- a known result on gradient flow for linear dynamical systems / Prony / Hankel fitting;
- degenerate saddle manifolds;
- non-normal transient growth;
- incremental learning in shared-parameter models.

What would make an explanation genuinely "complete" here, and what are the 2–3 most decisive tests? Be candid about what our evidence does and doesn't show. ≤1200 words. You may read /home/ubuntu/work/ttn-real-data/report3/ (FINDINGS3.md, SLOW_PLAN.md, theory/, data/*.json `_notes`) and /lambda/nfs/general-experiments/refs/saddle_to_saddle.pdf (the user's note on TTN saddle-to-saddle dynamics).
