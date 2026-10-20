# Report 3 — findings digest (all analyses so far)

Question (user): link interpretable structure in TTNs trained on real data to the training dynamics the theory describes
(small-init gradient flow ⇒ saddle-to-saddle escapes that raise Tucker ranks of parameter tensors; possible sequential dependencies;
escape times ∝ log(1/ε)). Model: uniform MPS byte LM ("chain": one shared core A[64,32,64], byte embedding, readout B; TinyStories
16-byte windows). Theory-facing regime (user): plain SGD from small balanced init (constant lr 0.02, no clipping), ε = init scale ∈
{0.1, 0.03, 0.01}, ~300 dense checkpoints, 400k steps; Adam/copy-init = descriptive. Primary measurement: Tucker spectra of the
parameter tensors per checkpoint. Final loss 1.25 bits/byte (= Adam). Charge drift 25–31% at the first escape (not gradient-flow-like there).

## Solid (replicated across ε; controls passed)
1. **Escape cascade with ordered rank increments.** Loss sits at uniform (6.19 bits/byte) until ~8k steps (ε=0.1), then leaves the
   plateau exactly when the readout and both state legs of A go from rank 0 to 1 together (coincident with the peak loss-drop rate).
   After that ranks climb in many small steps (~230 increments; ~10 singular values rising at once), not separable one by one, but the
   interleaving ORDER across legs is robust to the rank rule (agreement 0.92–0.98) and identical across ε (Kendall τ 0.97 over 232
   increments). Times scale with log(1/ε): increment-time ratio 1.61 (0.1→0.03) and per-byte learning ratio 1.53, vs 1.52 predicted;
   ε=0.01 ratio 1.93 vs 2.0.
2. **Early quanta (function side).** Merging increment windows gives four early quanta with stable byte signatures: Q1 spaces+vowels
   (37% of the loss drop; rare bytes get worse first), Q2 capitals+commas, Q3 newline/end-of-text + memory of 2–3 bytes back rebuilt
   (with A_out rank 4), Q4 punctuation/rare letters; then "broad". A label-free decomposition of predictions on 20k contexts finds the
   same early sequence (after "." → space; after "." → newline/eos/quote; word starts / bigram completions; longer-word completions),
   aligned in time and content with specific rank increments (content corr 0.5–0.9), replicating across ε (cosines 0.97/0.93/0.85;
   timing ×1.53/×1.93 vs ×1.52/×2.0). Six switch-on components explain 98% of the prediction trajectory (one alone 82–87%).
   When a context is learned is best predicted by its (last byte → next byte) transition: bigram transitions learned as units.
   23–28% of contexts get worse before better.
3. **Parameter cards.** New singular directions read cleanly (e.g. A_out:1 space vs comma; A_in:1 "after sentence end + space →
   capital"; readout increments = bigram completions h→e, t→h). Individual vectors rotate within the growing subspace after ~2× in time.
4. **Late structure is not escapes.** The space reset (forgetting at spaces) rises late (t50 43k, t90 198k), a third of it after
   A_out rank stops growing, barely ε-dependent (t90 ratio 1.07); bond-Gramian eigenvectors rotate a lot then (48–57%). Non-local
   computation (previous word → current word; 0.29 bits/byte from context older than 4 bytes at the end; data offers ≥ 0.39) grows
   slowly (t50 32k, t90 154k), tracks the reset (corr 0.82–0.88), no bounded component, no alignment with new directions. Early on,
   older context HURTS (−0.19 bits at ~9k).
5. **Forgetting is caused by the data's lack of cross-space information (word-pair causal test, 4 conditions × 3 seeds).** Space
   reset +0.41 / +0.44 / +0.21 / −0.45 for cross-space MI 0 / 0.17 / 0.35 / 0.84 bits; the space map becomes near-rank-1 (like a
   newline) when nothing crosses it and stays full-rank (like a letter) when the next word repeats; the information each model uses from
   the first word ≈ the data's ceiling (0.02/2.42/4.14/8.30 vs 0/2.44/4.52/8.31 bits per line). Forgetting forms gradually, not as a
   quantum. (Older SGD recipe with warmup/cosine/clip; log-spaced checkpoints.) A sharp step does appear in the zero-information
   condition: a 1-bit "am I in word 1 or word 2" state (from 0 to 1 bit between adjacent checkpoints, 2-bit loss step) — implemented as
   space and newline resetting to different start states.
6. **"Name copying" on natural text is name-specific priming, not binding.** Breaking an earlier word-initial capital costs 0.3–0.8 bits
   at distance 4–6, ~0 beyond 7 (data offers as much at 7). Writing an arbitrary 2nd letter into the earlier name lowers that letter's
   probability (no binding); swapping familiar names transfers (Tim→Tom +1.1 bits on "o"); a mismatched final capital suppresses it. The
   imprint is distributed (~11 dims; top PC patch restores 54%), memory ~4 bytes. Over training, writing and survival grow; memory
   lengthens (Lyapunov gap 0.54→0.26 nats/byte) identically in all corpora; the copy-specific part is a name-by-name read-out. Random
   per-story names → weaker copying (not faster); one fixed name → none. Rank-constrained training (A's state legs frozen at rank 32
   from 22.5k, fixed or rotating) still forms ~2/3 of the copy effect (the missing third is longer-distance, lost with a shorter memory).
   Copy onset (first 0.02 bits) is linear in log(1/ε) (16k/25k/34k); growth beyond ~0.05 bits is ε-independent and still rising at 1.2M.
   Similarly in the word-pair "always repeat" condition, copying is a vocabulary lookup learned in word-frequency order (typos 4%,
   random strings 3%), not letter-by-letter copying.
7. **True copying can form, abruptly, within the memory span.** Synthetic task with a fresh random name per line (only real copying
   helps): nothing at distances 7–14 in 200k steps; at distance 5 copying switches on after a long plateau (onset ~19.5k at ε=0.1,
   ~36.5k at ε=0.01: ratio 1.9 vs 2.0 predicted), and at ε=0.01 reaches near-perfect prediction (0.005 bits) — but runs diverge
   without clipping, so the step's size/sharpness isn't clean yet.

## Tentative / negative
8. **Dependency.** "Each name's memory starts after its capital's local quantum" — 0 of 38 violations, but no power (all capitals'
   local quanta switch on within 0.12 dex of each other). Init steering of one capital's embedding row (S ×0.1 / ×3) does NOT move S's
   local quantum (≤0.07 dex) but selectively delays / advances S-name memories (Sue 27k→73k / 16k; Spot 45k→77k / 31k; other names
   within noise; controls clean). So: a selective causal handle on when a particular name memory forms (the row feeds both the write and
   the gate), but no demonstrated prerequisite → dependent chain. One seed per arm; seeds move late memories 0.6–0.9 dex.
9. **Quotes.** No quote STATE in any model (SGD or Adam): deleting the opening quote costs ~0.05 bits (fading memory of the quote byte,
   0.10 at 4–7 bytes, ~0 beyond 12); Adam 1.5–2× more; no model raises p(closing quote) appropriately. Data: quote state worth ~0.05 bits.
10. **χ-ladder.** Loss falls smoothly with χ (1: 4.38 … 32: 1.50 bits/byte; seeds within 0.02). The run's loss when A_out first
    reaches rank k matches the χ=k ladder within 0.2 bits for k ≥ 8 (worse by 0.4–0.6 for small k; threshold-dependent; ladder used Adam).
11. **Tied-core strata.** For the shared core, a fixed-rank stratum is invariant (to round-off) only if the in- and out-state subspaces
    coincide (an invariant subspace of every byte's transfer matrix); otherwise it leaks at first order. Untied tree: invariant.
12. Asymmetry: out-state rank grows faster than in-state (mostly a rule artefact from the h0 direction; a real part: some out-state
    directions are written for the immediate readout only).

## Slow regime (report3/slow.py, data/slow.json; eps 0.1 unless noted)
13. **Gradient-flow phenomenon, not an lr artefact.** Same init and batches at lr 0.02/0.01/0.005: escape at ηt 160/162/162; memory
    length l collapses in ηt (rms 0.05–0.06 bytes), loss within 0.01–0.05 bits. Lower lr runs slightly AHEAD on cross-word gain (+0.03)
    and priming (0.273 vs 0.187 at ηt 4000). Full-objective Hessian: ηλ_max 1.97/1.78/1.56 at 29k/101k/400k (lr 0.02): at the edge
    early, below it late; the first escape itself overshoots (ηλ ≈ 3.2, tied and untied alike).
14. **Quasi-static tracking of a drifting kernel.** 91–95% of the function change lies in modes faster than 1k steps; modes slower
    than 30k carry <1%. The kernel drifts 78→27% (Frobenius) per doubling of t, never freezes. A frozen kernel (exact batch replay)
    gets 45–87% of one doubling, reliable for ~5k steps. Late on, reset and priming become kernel-like (71–107%); the cross-word gain
    never does (12–36%). Rates form a continuum (3 exponentials and a quadratic in log t fit equally). Top 205 curvature modes hold
    97% of the gradient but ~0.03% of the parameter displacement. Gauge motion is only 3–11% of late change.
15. **Memory length l is slaved, not the clock.** l grows like log t (1.15–1.25 bytes/decade), collapses across eps by an absolute
    time shift, is capped by rank (2.6 at rank 32). Nudging l from 3.16 to 3.50 at 100.7k changed nothing else, and training erased
    the extra memory within ~4k steps. Clamping A + embedding: the loss flattens within 250 steps (the readout is fast); all slow
    change is in A/embedding. Refuted: l^3 ∝ t; the gate slope -2g as a driver (matches only late, opposite time trend); the
    log-norm scale channel; the averaged exponent explaining the early flat gate; κa = 2 from measured parts (0.7–0.8 vs 2.0–2.7
    needed, though log(dl/dt) is linear in l). Slow coordinate unidentified; lead: the cross-word read/write directions inside A
    (the slowest contexts are word starts after a subject or name).

## Untied chain (report3/untied.py, data/untied.json): same topology/objective/init/SGD, per-position A_t, B_t, emb_t
16. **Tying adds little qualitatively.** Same early quanta (space+vowel Q1 cos 0.93; byte learning order Spearman 0.81), same direction-card
    themes, same few-component switch-on (softer: first switch-on 3x wider). Late features are slower, not absent: at the tied checkpoint
    with matched loss (58k), reset 0.24 / priming 0.08 / non-local 0.22–0.24 = untied final. Differences: (a) positions escape as a wave
    (first A_out increment 1.75k at position 0 … 22.5k at position 15) vs all at once; (b) positions partly specialise (byte→byte map corr
    with position 15: 0.71–0.93 vs ≥0.96 tied at matched loss), readout rank grows with position (9→32); (c) the tied-only "anti-copy"
    effect (writing an arbitrary 2nd letter lowers that letter: -1.03 tied, -0.06 untied) survives at matched loss. Final loss worse
    untied (positions 8–15: 1.37 vs 1.25 bits/byte). Seed 1 reproduces.
17. **Dynamics.** Untied keeps exact per-bond charge (≤3e-5) and invariant strata (leak at precision floor vs 0.06–0.19 tied). Still a
    log(1/eps) clock, 1.6x steeper (5.9k vs 3.6k steps per unit ln(1/eps); R² 0.995); cascade order robust across eps (τ 0.94/0.91).
    Late eps dependence: memory rate and reset collapse by RESCALE in untied (by shift in tied); non-local gain collapses by SHIFT in both,
    so the absolute shift is not purely a tied-core fingerprint. Both models are past the edge of stability at the first escape (lr·λ ≈ 3.2);
    charge drift at bpb 4: tied 0.29, untied ≤0.09 per bond.

## Slow regime: mechanism program, status 2026-10-20 (details: SLOW_PLAN.md, theory/, data/{minimal,planted,stuteach,paramquanta,toy}.json)
18. **Exact minimal model reproduces the slow regime.** Tied MPS V=4, window 8, χ=16/32, exact GD, a log-linear Markov chain with a broad weak spectrum: log-t long-lag gain, a frontier at ~1 lag per e-fold, gradient flow (lr collapse <0.1%). It needs a weak broad spectrum and χ ≥ 16 (capacity).
19. **Mechanism: parametrisation conditioning × estimation.**
    - **Exact Gauss–Newton removes the slow regime and the lag clock.** Per-lag half-times are 2–8 GN steps vs 9k–73k GD steps; the gap reaches 1e-5 in 40 steps. The initial plateau vanishes too.
    - **The same in a white-input linear RNN:** lag disparity ×12, which disappears for direct coefficients or GN.
    - **A function-preserving similarity transform changes GD's late-lag speed** ×4.6 (forecast 4×), and barely changes GN's.
    - **Zero-fit clock prediction:** the conditional kernel (late lags with shorter lags held fixed, i.e. Krylov/Vandermonde collinearity) predicts lag 5–8 half-times to 0.5–1.2×. The raw kernel is 3–12× too fast.
    - **The slow directions are low-curvature AND low-SNR per batch.** Finite-batch GN collapses below ~4k windows per step and is worth ~900 GD steps per GN step at 16k (fresh-batch ratio 0.025, the same as TinyStories at 16k), more at 65k.
    - **TinyStories, the BRIDGE:** with fixed damping (λ = 1e-2·tr/P) at batch 65k, 60 GN steps from 31.8k reproduce GD at 100.7k (~69k steps) in bpb, gain4 and ℓ; reset and priming overshoot. It uses ~9× fewer training windows than GD over that stretch. The earlier batch-16k failure was the Levenberg–Marquardt accept rule pinning the damping at its cap (calibrated in the minimal model). So the TinyStories slow regime, long-context gains included, is largely parametrisation conditioning.
    - **SGD noise does not change the clock** in the minimal model.
20. **Falsified along the way:**
    - per-channel Saxe laws (v2/v3);
    - exceptional-point events;
    - interference-limited transport (reweighting, slaving, additive tests);
    - positional conflict as the cause;
    - a frozen-kernel regime;
    - l as the slow variable;
    - a 1/χ mean-field law.
    
    The transfer spectrum is slaved: perturbations are restored within ~6.6k steps.
21. **Events.** No sharp (≤0.1–0.3 dex) parameter events of natural size exist in the TinyStories slow regime. But the blind planted-in-TinyStories control shows that real ~0.5-dex functional quanta, carried by about one unit of parameter change spread over the readout, are INVISIBLE to single-run detectors (only twin contrasts reveal them). So late quantisation is not excluded.
    - Planted-in-TinyStories modes follow the rate law λ ∝ ρ·p^0.73 (pre-registered, 6–25%). Their timing is set by the post-cascade seed, and later events are narrower (0.76 → 0.33 dex).
22. **Student–teacher proxy.**
    - **Realisable teacher:** the seed-1 student shows a TS-like slow regime ~1.2× slower; the seed-0 student re-converges to its own run's endpoint (basin confound).
    - **Unrealisable χ=128 teacher:** loss tail, l(t), gain4 and priming match TS closely; the early cascade matches (τ 0.99). The space reset is lower (the teacher carries more cross-space information).

## Open threads
- Stable synthetic copy run (clipping or lower lr) to measure the copy step's size/sharpness.
- Clean dependency test (a corpus edit that moves a capital's local quantum).
- Charge drift at the first escape (lr 0.02 too large there?); whether results hold at smaller lr.
- MNIST/untied trees (theory-facing) not studied in report 3.
