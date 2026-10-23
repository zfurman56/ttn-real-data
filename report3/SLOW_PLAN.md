# Slow regime: research program (goal = near-complete, theory-backed understanding)

User bar (2026-10-19): "comprehensive and near-complete understanding of the system", not descriptive interp.
**Success:** a reduced model, derived from the gradient flow of the MPS, that
- quantitatively predicts the late trajectories of loss, cross-word gain, name priming, space reset and memory length from statistics of the data;
- is confirmed on planted data, where the answer is known;
- is confirmed by causal interventions on real data: change a feature's strength in the corpus and its learning time moves as predicted.
"Quasi-static tracking" and "a continuum of rates" are descriptions to be explained, not explanations.

## What is established (report3/FINDINGS3.md 13–17)
- **It's gradient flow:** the curves collapse in ηt across lr 0.02 / 0.01 / 0.005.
- **The readout and memory length l are fast, slaved variables:** l nudge, clamp.
- **The slow change lives in the core A and the embedding.**
- **The cross-word gain is never kernel-like;** reset and priming become kernel-like late.
- **Untying makes the regime slower but not qualitatively different:** at matched loss the features match.
- **ε dependence:** non-local gain collapses by an absolute shift in both models; memory and reset rescale when untied.
- **l ∝ log t,** about 0.52 bytes per e-fold of t.

## Working hypothesis to test (H-tucker): the slow regime is the weakly driven tail of the Tucker cascade
CORRECTION (user, 2026-10-19). The earlier "function-space modes / word-boundary distinctions" framing was wrong on two counts:
- it was specific to this setting;
- it rested on "rank is saturated", which is an artefact of the rank-count rule.

The Tucker spectra (min-norm gauge, eps 0.1, values relative to the top singular value) keep moving through the whole slow regime:
- A_out: singular values 4–56 rise from 0.24–0.62 at 15k to 0.54–0.81 at 400k;
- input leg: the 28th rises from 0.32 to 0.67;
- readout B: the weak tail (index 40–48) grows 2–3x (0.03→0.086, 0.02→0.05).

So the slow regime is visible in the theory's own object. The general statement to test:
- **Mode:** each Tucker direction (singular direction of a parameter-tensor unfolding) is a mode.
- **Growth law:** it grows at a rate set by the data correlation its gradient couples to (its strength s_k, the analogue of a singular value of the input–output correlation in deep linear nets), giving a Saxe-like law t_k ~ (1/s_k)·log(1/seed_k).
- **Late = weak and overlapping:** late directions are weakly driven and overlap, so they don't separate into distinct increments.
- **What a broad spectrum of s_k would give:** the continuum of rates, log-t growth of memory, and smooth aggregates.
- **Interpretation comes after:** which data correlations the late directions carry (e.g. cross-word structure in TinyStories) is read off afterwards; it is not part of the definition.

Open: the right data operator that defines s_k for a multilinear tied/untied chain. That is phase 1 theory.

Alternatives to keep alive:
- **H-conflict (Astra):** the summed gradient is small because different positions or contexts cancel each other. This is less likely now that the untied chain behaves the same.
- **H-leak-chain (Fable):** escapes seeded by the leak from tying. This is partly refuted, because the non-local gain shifts in the untied chain too.
- **H-valley:** a weakly driven curved valley with no mode structure. This is the null hypothesis.


## Hypothesis ladder (user, 2026-10-19: separate the broad claim from the specific mechanism)
- **H-many (phenomenological).** The slow regime is a superposition of many individually LOCALISED transitions: each is narrow in log t compared with the spread of onsets, and their staggered times make the aggregate smooth.
  - Null: genuinely gradual coordinates, where whatever the slow variables are, each moves slowly (H-valley).
  - It says nothing about the mechanism.
- **H-saddle.** Those transitions are escapes: negative curvature along the motion, and clocks set by the seed.
- **H-tucker (user's addition).** Each transition is carried by Tucker singular structure of a parameter tensor (balanced gauge): a localised change in the Tucker spectrum, or in a tracked singular subspace, coincides with it in time, matches it in content, and is causally necessary for it.
  - Two sub-cases, both "Tucker", to be told apart:
    - (a) singular-value growth: a direction switches on;
    - (b) a steal or exchange: singular vectors rotate between channels at roughly fixed spectrum (the order-2 hyperbolic saddles of refs/saddle_to_saddle.pdf; not second-class).
  - Alternative: the transitions live in the function, or in parameter directions that are not singular directions of any unfolding (e.g. distributed across many SVs with no spectral signature).
- **H-2factor.** The specific Saxe-like form with rate 2ηñcs (fable_derivation_v2).

Note: H-2factor does NOT imply H-many. A logistic in t with seed ratio a0/a* has width 4.4/λ ≈ t½·4.4/ln(1/seed). Endogenous O(1)-ish seeds therefore give transitions about as wide as their onset time (~0.5 dex), which are broad and overlapping. ε-sized seeds give the sharp early escapes (0.01–0.10 dex).

**H-many tests, with no mechanism assumed:**
1. **Per-unit sharpness.** Take the finest functional units available (single contexts, or small groups of contexts sharing a next-byte change).
   - Is each unit's late trajectory step-like in log t, with a width ≪ the spread of onsets?
   - Compare the widths with a null: smooth curves plus the measured noise.
2. **Seed jitter.** Compare per-unit trajectories across seeds (or batch orders).
   - Discrete transitions with seed-dependent timing ⇒ unit-level step locations jitter between seeds while the aggregate agrees.
   - Smooth drift ⇒ unit-level curves agree.
3. **Label-free decomposition.** Decompose the late (contexts × checkpoints) prediction matrix (unsup_quanta-style) with a GROWING number of components K.
   - H-many ⇒ the component widths stay narrow as K grows, and the residual falls with no smooth floor.
   - Smooth ⇒ the components broaden or need a smooth basis.
4. **Tracked Tucker directions.** Follow the parameter-side directions continuously (subspace tracking). Are individual directions' amplitudes step-like?
**H-tucker tests,** for each localised transition found by the H-many tests:
- (i) **time:** does a tracked Tucker direction or subspace (A legs, B, embedding) change at the same time, with the timing matched within the transition width, compared against random-time pairing?
- (ii) **content:** does that direction's logit "card" (its effect on predictions) match the transition's functional content?
- (iii) **cause:** does shrinking or rotating back that direction undo that transition specifically and leave the others alone?
- (iv) **SV growth vs steal:** classify each case as (a) or (b).

5. **Planted.** Many planted modes of graded strength should reproduce "sharp parts, smooth aggregate". This shows possibility, not that TinyStories works this way.

## Phases
0. **Fix the measurement problems Astra found:**
   - gauge = full GL similarity, not only orthogonal;
   - compare kernel drift in a common basis, not sign-ambiguous eigenbases;
   - gate law → actual drive ⟨∇C, ∇L⟩, not the norm of ∇C.

   Then redo the claims that depend on these: the 3–11% gauge share, the Gramian rotation, the 100% own-metric drift.
1. **Theory:** derive the growth law of a weakly driven Tucker direction in a tied or untied MPS once the dominant directions are in place. What data operator defines s_k? How does the time scale with s_k, with the dependency lag, and with the existing transfer contraction?
2. **Planted spectrum:** a generic synthetic process with planted correlations of chosen strengths s_k at chosen lags (no word structure needed). Train SGD from small init, tied and untied. Do the corresponding Tucker directions grow at the predicted times? Do the aggregates look like the TinyStories slow regime?
3. **TinyStories:**
   - estimate the strengths s_k from data (operator from phase 1);
   - per Tucker direction, test the law from phase 1 against the measured spectra over checkpoints;
   - measure the drive and cancellation (Astra) and run the truncation restart (Fable).
4. **Interventions:**
   - corpus edits that strengthen or weaken specific cross-word dependencies (e.g. duplicated name/verb pairs) should shift their learning times as predicted;
   - add or remove a mode's seed in parameter space.

## Intervention battery (each has a quantitative prediction from fable_derivation_v2; run on planted data first, then TinyStories)
Notation: λ_k = 2ηñc_d s_k is the predicted rate of direction k; seed_k is its current amplitude relative to target.

I1. **Singular-value surgery: re-escape.** Shrink one grown Tucker direction (σ_k → α σ_k, both the write and read factors, keeping balance) mid-training.
- Prediction: logistic regrowth with delay ln(1/α)/λ_k.
- This measures each direction's rate directly, as a per-direction test of λ = 2ηñc_d s with no fit.
- Vary α (0.3, 0.1, 0.01): the delay must be linear in ln(1/α) (2 small factors), or a power law (≥3).

I2. **Targeted seed injection.** Add a small component along the predicted top singular pair of the drive G^out (a still-dormant direction), vs along a random direction of the same norm.
- Prediction: the targeted mode advances by ln(new/old seed)/λ_k, and nothing else moves.
- With the random direction, nothing moves.
- This is the causal test of "seed sets the clock".

I3. **Global noise injection** at a fixed step, isotropic in parameters, at a few magnitudes σ.
- Endogenously seeded modes (seed ≫ σ overlap): no change.
- Dormant ε- or noise-seeded modes: advance by ln(σ/seed)/λ_k, so the slowest modes advance most in absolute time.
- Regime-B modes: a large, power-law advance.
- A dose-response in σ separates the seed sources. The mirror experiment is truncation: kill the sub-dominant spectrum.

I4. **Zero a direction exactly.** If symmetry or charge pins it, it never regrows (untied rank-raising directions). If the tied-core leak reseeds it, it regrows at first order. Tied vs untied.

I5. **Switch a data correlation on or off, or change its strength, mid-training (planted).**
- The rate changes immediately by the strength ratio.
- Turned off: the mode decays algebraically (ḟ = −2ηñc_d F f², i.e. f ~ 1/t), not exponentially. This is a distinctive signature of the multiplicative 2-factor flow.

I6. **Parent removal (dependency).** After the shorter-lag "carrier" modes are learned, remove those correlations from the data (or shrink their directions).
- Does the long-lag mode survive, collapse, or stop growing?
- If it is still growing, regime B predicts it stalls.

I7. **Batch size at fixed ηt** (SGD-noise seeding): if seeds come from SGD noise, the slow-mode times depend on batch size.

I8. **Close look at the spectra.**
- Track frames continuously and fit each direction's σ_k(t) to a logistic.
- Check that the width matches the rate (4.4/λ), that write (A_out) and read (B) partners switch on together, and that the per-pair conserved charge holds.
- Regress the measured rate on w_kᵀG^out u_k at onset (prediction: slope 1).

## Merged experiment list after the Fable/Astra brainstorm (2026-10-19)
Files: theory/astra_experiments.md; the Fable E1–E8 list is summarised here.

### Tier 1: does the two-factor reduction close at all?
- **T-toy (Fable E1).** An exactly solvable tied/untied MPS: χ 2–4, V 2–4, window 6–8, the same normalisation and log-norm.
  - Population loss by exact enumeration, so full-batch GD is noise-free and the Hessian is exact.
  - Integrate the reduced ODE with s, F, c_d, ñ extracted beforehand, and overlay it on the GD trajectory point by point.
  - Lag-2 alone vs lag 2 with lag 1 (regime B vs A); SGD on sampled windows vs GD gives the whole noise contribution.
  - Settles whether tying and normalisation keep the two-factor form, charge conservation under tying, and the one power of c_d.
- **T-poly (Astra 1).** The local loss polynomial on real checkpoints.
  - Vary candidate write/read amplitudes independently; measure the 2-D loss surface, the mixed derivatives and the complementary gradients.
  - Regime A predicts L = L0 − s c a b + ½F c² a²b², with off-diagonal Hessian −sc at the origin.
  - Estimate the coefficients, then PREDICT 20–50k released steps without fitting. Validate first on the toy by enumeration.
- **T-curv (Fable E2).** The directional curvature vᵀHv along the 1k-step-averaged velocity, with the gauge projected out, at ~20 TinyStories checkpoints.
  - Saddle escape: negative at onset, crossing zero at the midpoint.
  - Valley: ≥ 0.
  - Nearly free, and the strongest single kill test of the null.

### Tier 2: quantitative laws (planted; each with a prediction written down first)
- **Balance change at fixed function (Astra 2).** a→qa, b→b/q. Prediction: ḟ = ηc·sqrt(c²Q² + 4f²)(s − Ff), so identical functions train at different speeds.
- **Readout mobility (Astra 3).** Multiply the readout lr by q ∈ {1/4, 1, 4, 16}. Prediction: λ ∝ sqrt(q). If instead the readout is adiabatically eliminated, the gain saturates.
- **Carrier transmission (Astra 4).** Change c at fixed s, F and f0. Prediction: λ ∝ c (one power); readout-only relaxation would give c².
- **Collisions (Fable E5 / Astra 5).** Two modes, orthogonal vs overlapping, alone vs together. Prediction: ḟ_i = 2ηñ_i c_i f_i(s_i − Σ_j F_ij f_j), with F_ij measured beforehand.
- **Cancellation mixture (Astra 6).** Two context populations with opposing drives in proportion p. Prediction: λ ∝ |2p−1|, with algebraic decay at p = 1/2.
- **Optimiser surgery (Fable E3).** sign-SGD or normalised GD. Prediction: the multiplicative seed clock disappears (times independent of ε and s). If a log-t memory law survives, the seed-clock account is falsified.
- **Variance decomposition (Fable E4):** 3 init seeds × 3 batch orders. Replaces I7, which is confounded.
- **History-forgetting (Astra 7):** matched reduced state reached by different curricula ⇒ the same future.

### Tier 2 on real data / existing runs (CPU)
- **E7.** The non-local gain's ε shift must equal the shift in the end of the early cascade (tied and untied). The loss deficit and the gain must share the exponent α ≈ 0.26.
- **E8.** κ_res(t) from each checkpoint's own residual C_d(t) = E[r_t ⊗ z_{t−d}]. Need κ_res + g_c ≈ 1.9.
- **E6:** continuous truncation to the top-r Tucker subspaces from 30k, tied and untied (GPU, ~80 min).

### Corrections to the earlier items
- **Gradient:** includes the log-norm scale paths (logits = Bh·e^{logn}).
- **I1:** shrinking BOTH factors by α gives a delay of 2 ln(1/α)/λ. Avoid the top-2 carrier band, and check c_d of the other modes before and after.
- **I8:** fit the product f, not the factors (balanced factors follow square roots of a logistic). w^T G u is an amplitude derivative, not λ. On TinyStories use band-level quantities.
- **Planted generator:** needs a JOINT specification (an explicit normalised transition kernel, with stationary correlations computed); distinguish joint covariance, conditional deviation and whitened strength.
- **I2–I4:** random perturbations overlap the target, and exact zero is absorbing only if every update preserves the subspace.
- **The ε shift/rescale mapping is post hoc, not a test.** Its predictive content is the regime-B rescale factor (and n_eff).
- **n_eff:** the coherence ratio is not automatically the tied/untied rate ratio. Use the gauge-projected whole gradient for overlapping late directions.
- **Untested link:** frontier lag ↔ l = 1/g needs its own derivation.

## Phase S: simplify until the slow regime is solvable (user, 2026-10-19)
"If you're struggling to establish the answer in the original model, simplify it to one that can be studied theoretically and/or isolate the phenomena. That is the standard physics move."

**Phenomena checklist** (what a simplified system must reproduce to count as "the slow regime"):
- **P1.** After the early escapes, prolonged improvement in which long-lag use / memory grows ~log t.
- **P2.** Per-unit (per-context) steps of moderate width (~0.2–0.3 dex), staggered over ~1 dex.
- **P3.** Seed-dependent unit timing with the same aggregate.
- **P4.** An ε dependence that is a shift (not a rescale) for the long-lag gain.
- **P5.** No localised parameter events; curvature along the velocity ≥ 0.
- **P6.** Weak modes thresholded by a background contraction.
- **P7.** Collapse in ηt (or not, which would itself be a finding).

**Ladder:**
- **Data:** TinyStories → a synthetic process with a CONTROLLED spectrum of dependencies (many planted modes; strengths Zipf-distributed; lags spread so that strength decays with lag, like the measured MI decay), sized so the exact population loss or large-batch GD is affordable.
- **Model:** χ 64 → 8–16; V 73 → 4–16; tied → untied; per-step normalisation and log-norm → the pure multilinear chain; SGD lr 0.02 (EoS) → full-batch GD at small lr.
- **Goal:** the SIMPLEST setting that still shows P1–P6. For each ingredient, an ablation table says whether the phenomenon needs it.
- **Then:** derive the theory in that setting (possibly analytically, e.g. via a linear-state-space / linear-RNN reduction for memory learning), and carry it back up the ladder one rung at a time.

## H-dmft: large-χ mean field (2026-10-19)
**Hypothesis.** The bond index plays the role of a mean-field population, like neurons in the DMFT of wide nets; the transfer matrices M_x play the recurrent weights.
- **Early training is a few-body regime:** few active directions, escapes, log(1/ε) clocks.
- **Late training is a bulk regime:** all χ directions are in use, the dynamics are collective, self-averaging, smooth and deterministic as χ grows.
- **Per-context steps** are the nonlinear readout of a smoothly evolving bulk.

**Predictions:**
- (i) seed-to-seed variance of the late aggregate curves ∝ 1/χ;
- (ii) a crossover with χ: at small χ the late regime breaks into resolvable events;
- (iii) late trajectories collapse across χ under a suitable scaling (to be derived; we use standard parameterisation, not μP);
- (iv) the spectral densities of the unfoldings and the transfer matrices evolve deterministically; memory length is a Lyapunov exponent of a random-matrix product (free probability).

**Tests:**
- a χ ladder in the minimal model (4–32);
- a real-size SGD χ ladder {16, 32, 64, 128} × 2 seeds (lr 0.02, ε 0.1; the same recipe as r3_a2), after the planted chain.

Alternative mean field: a continuum of v3 channels. It is ranked lower because it still predicts per-channel escapes, which the margin test argues against.

## Phase L: incremental simplification ladder (user-approved 2026-10-22; critiqued by Fable and Astra)
**Principle.** Start from systems that HAVE the phenomenon and remove ONE ingredient per rung, re-checking a fixed checklist with the same code. Theory is attempted only at the bottom rung.

**Checklist (identical code at every rung):**
- C0: an early cascade (control).
- C1: long-lag gain / memory length l(t) growing ~log t. Check that it has not saturated within the available lag range.
- C2: lag-ordered late learning (per-lag t50).
- C3: weak strength dependence, tested by intervention.
- C4: no localised parameter events, with the detector calibrated on that rung's own trajectory by injection.
- C5: the ε signature of the late regime: shift vs rescale, from a small ε sweep (0.1 / 0.03), using a consistent normalisation.
- Side items: the space reset; per-context steps.

**Teacher precondition at every rung:** measure the teacher's dependency-vs-lag profile (MI or conditional gain by lag). If the long-lag structure is gone, C1–C2 failing is uninformative.

**Ladder:**
- L1 (done): TinyStories χ=64.
- L2 (done): student of the χ=128 teacher.
- L3 (done): student of the realisable χ=64 teacher.
- L4: shrink teacher and student IN LOCKSTEP, keeping the teacher larger than the student (unrealisable, as L2): teacher/student χ = 64/32, 32/16, 16/8. Teachers are Adam-trained TinyStories MPS models at that χ (existing or newly trained), not truncations.
- L5: coarsen the alphabet by marginalising the teacher over byte clusters, 73 → 32 / 16 / 4 classes. This needs the correct hidden-history marginalisation, so sample from the teacher and map bytes to classes. Check that the class-level lag profile survives.
- L6: window 16 → 8.
- L7: at V=4, window 8, compare sampled SGD with exact population GD (enumeration) on the same teacher, architecture, init and update convention. This is the sampling-noise rung, and it meets the hand-built minimal model.
- L8: one-at-a-time architecture and loss switches: tied → untied; softmax → squared; small init → other init.
- L9: simplify the teacher's structure (fewer dependencies, flat strength in lag, single long-lag dependencies).

**Side branch, cheap and early:** at L3 scale, run tied → untied and softmax → squared once each, to learn early whether either kills the phenomenon.

**Replication:** 2 seeds at the rungs where a difference is claimed.

**Reading the results:**
- Survival means the removed ingredient is unnecessary FOR THESE SIGNATURES ON THIS PATH.
- Disappearance marks a boundary on this path. It may be an interaction or a shifted timescale; a shorter window can make C1 unmeasurable rather than absent.
- At the bottom rung, add each removed ingredient back individually.

## Mechanism admission rule (applies to all agents from now on)
1. Define the phenomenon and its measurement first.
2. A reduced state must predict the instantaneous velocity (cos > 0.9, right magnitude), then a released trajectory, from ONE checkpoint's quantities.
3. Retrospective descriptions are not forecasts: kernels measured along the run don't count.
4. Each mechanism needs one intervention where the rival accounts predict different outcomes, with tolerances fixed beforehand.
5. Keep a ledger of what each dead mechanism got right; a new one must explain why they matched.
6. The proposer doesn't grade the test.

5. **Synthesis:** one reduced model that predicts the measured slow-regime curves, with residuals reported.
