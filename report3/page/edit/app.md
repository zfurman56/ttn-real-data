# The appendix (collapsed at the bottom of the page): six short parts

Each part is a collapsed block with a one-line summary. Keep each part short (60–180 words, or a compact table). These are reference
material for a reader who wants to check something; no figures.

## a1. Mechanisms that were proposed and then falsified
Each was proposed and killed by its first targeted intervention. Give the name and the killing fact; do not add reasons not listed.
| Mechanism | What killed it |
|---|---|
| Independent per-channel Saxe laws (each dependency learned as its own mode, time ∝ 1/strength) | Interventions on one planted strength change onsets with exponents of magnitude 0.29–0.41 (not 1), and doubling one mode delays another by 2×. |
| A background-contraction clock (late modes switch on when a shared background contraction relaxes) | Pre-registered test failed: the background carrier contracts 4–25× slower than the switch-off decay requires; the decay is mostly the read vector dealigning (55–75%). |
| Exceptional-point events (eigenvalue collisions of the transfer matrix driving late learning) | A near-exceptional point exists (~84k), but only 0.5% of the parameter velocity lies in its rotation generators (random: ~1.6%), and learning onsets avoid it. |
| Interference-limited transport | Reweighting the interference energy by +20% changes transport and loss by under 1%. |
| Positional conflict (gradients from different window positions cancel) | Training on the last position only is slower, not faster. |
| 1/χ mean-field self-averaging | Seed-to-seed variance does not fall from χ 16 to χ 32. |
| "Displacement principal-component events" | PCA artefacts: the turning point of the second component sits at a fixed fraction of the analysis window and moves with it; a smooth (quintic) trajectory gives the same component energies. |
| A frozen kernel | The kernel drifts by 27–78% per doubling of time and never freezes. |
| Memory length as the slow variable | Nudging ℓ from 3.16 to 3.50 at 100.7k changed nothing else, and training erased it within ~4k steps. |

## a2. Planted single dependencies at full size: per-mode mechanics
- Setting: one planted dependency inside TinyStories or inside an MPS teacher's samples, at full model size; interventions on that mode.
- Growth is two-factor (write × read): freezing the read makes growth linear; shrinking the read gives a re-escape delay that saturates in
  the shrink factor; switch-off decay is additive (read relaxation + carrier relaxation).
- Seed injection gives lasting time advances (the seed sets the clock).
- Modes compete: a weaker mode loses amplitude ×6.6 while a stronger one escapes.
- Long lags need a "carrier" (state directions that transport the information) to be built before the background contracts it.
- A pre-registered rate law inside TinyStories (rate ∝ strength × density<sup>0.73</sup>) held to 6–25% on new combinations. Onset times
  were not predicted, and the density exponent is a fit.
- Limit: these are mechanics of planted modes; they need not explain the broad background slow regime.

## a3. Student–teacher proxy
- Students (χ 64, the same recipe) trained on fresh samples from a fixed MPS teacher reproduce TinyStories: the same plateau (6.19 bits)
  and escape (6.65k–7.75k steps vs 8.0k); the same early cascade (the order of rank increments matches the TinyStories run that started
  from the same init: Kendall τ 0.98–0.99); per-context step shapes.
- With the χ-128 teacher the late regime matches closely: ℓ = 2.89 / 3.37 / 3.82 at 100k / 200k / 400k (1.28 bytes per decade) vs
  TinyStories 3.14 / 3.45 / 3.83 (1.18); I<sub>&gt;4</sub> = 0.255 / 0.280 / 0.304 vs 0.251 / 0.278 / 0.312 bits.
- Exception: the space reset is weaker (0.36 vs 0.59).

## a4. The blind positive control, in detail
- 5 TinyStories runs: 3 with a planted lag-4 dependency (inserted episodes at densities 0.01–0.03 with dependency strengths 0.5–0.875),
  2 unplanted twins. The analyst did not know which was which.
- Functional learning times of the planted dependency: t<sub>50</sub> 38.5k–90k; spread over ~0.5–1 decade.
- Per-run detectors: no event in any run. Cross-run comparisons: 3 of 4 identity calls correct, 1 abstention; the planted structure was
  located correctly (readout columns of the target letters, embedding rows of the marker symbols).
- The planted change was spread over many singular directions (at most 23% in any one), not a new direction.
- Detector power with a strict rule (an injected event must raise the detector score by at least 1.2×): growth events caught 12/12, 5/12,
  0/12 at widths 0.1 / 0.3 / 0.5 decades.

## a5. Gauss–Newton and reparametrisation, in detail
- Minimal model (tied MPS, 4 symbols, window 8, χ 16; exact population Fisher, damped, conjugate gradient): from 20k, per-lag half-times
  for lags 4–8 = 8 / 2 / 5 / 8 / 7 Gauss–Newton steps vs 57k / 9.3k / 37k / 64k / 73k GD steps; from init, 3–14 steps with no lag order.
  The same at χ 32.
- TinyStories (χ 64): 60 Gauss–Newton steps with fixed damping and 65,536 fresh windows per step, from 31.8k, reach what GD reaches at
  87k–143k; from 100.7k, what GD reaches at 151k–236k. With a bounded accept rule at 16k windows per step it bought only 1k–10k GD steps
  (the damping got pinned at its cap).
- Finite batches: the slow directions are both low-curvature and low signal-to-noise per batch; at small batches the long lags lag behind.
- Similarity transform: an exact change of the state basis (logits unchanged to 7e-15) raises GD's late-lag speed ×4.6 at first, ×2.8
  after 200 steps, ×1.7 after 3,000; Gauss–Newton runs differ by 25%.
- Why these do not discriminate: natural gradient also removes saddle plateaus in deep linear networks, and reparametrisation changes GD's
  speed there too.

## a6. Measurement caveats
- On the byte and class steps of the ladder, I<sub>&gt;k</sub> uses a sampled estimator (16 matched windows, 3,000 contexts); at window 8
  it is exact.
- ℓ on the ladder is measured on concatenated windows; on contiguous text it is slightly lower (TinyStories at 400k: 4.09 vs 3.83).
- The event detector's power is modest: 0.1-decade injected events caught 1/8 to 7/8 depending on the step.
- The init-scale signature rests on one ε pair per ladder step and two seeds at the bottom.
- The checklist verdict thresholds are heuristics.

## a0 (new). Setup and definitions — see the review notes for the content.
## a7 (new). The shift-register benchmark — see the review notes.
