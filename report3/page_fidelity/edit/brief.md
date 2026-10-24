# Fact sheet: how well do the simplified models reflect the TinyStories slow regime?

(Every number below was checked against report3/data/stuteach.json and report3/data/ladder.json.)

## Context the reader already has (do not explain at length)
- The reader is the student's advisor, a theorist who knows saddle-to-saddle / deep-linear-network learning theory. They know the
  project: a tied MPS language model (one shared core at every position, state size χ) trained by plain SGD from a small init of scale ε
  on TinyStories bytes; after the early saddle-to-saddle escapes comes a long "slow regime" (≈30k → beyond 1.2M steps) in which memory
  length ℓ grows like log t and information from further back is learned later ("lag order").
- To study it, we built a ladder of simplified systems, one ingredient removed per step, ending in a small exactly computable "bottom
  system" (4 symbol classes, window 8, χ 32, exact population gradient descent). This brief answers one question: what evidence is there
  that the simplified models reflect the original TinyStories slow regime?
- Terms you may use with a short gloss: I<sub>&gt;4</sub> = bits per symbol the model gains from context more than 4 symbols back;
  ℓ = memory length (decay length of past input in the state); t<sub>50</sub>(k) = step at which the information from more than k
  symbols back reaches half its final value; "per-lag clock" = how much later each extra symbol of lag is learned (d ln t<sub>50</sub>/dk).

## 1. Strongest evidence, at the top of the ladder: students of an MPS teacher (source: stuteach.json)
- Setup: a χ-64 student, same recipe as the TinyStories run (same init, same SGD), trained on fresh samples from a fixed χ-128 MPS
  teacher that was itself trained on TinyStories. Its "twin" is the TinyStories run started from the same init. Two seeds (two
  student/twin pairs).
- Function distance KL(twin ‖ student) on TinyStories windows: seed 0: 0.024 / 0.027 / 0.026 / 0.042 / 0.053 / 0.065 bits at 10k / 20k /
  50k / 100k / 200k / 400k; seed 1: 0.007 / 0.010 / 0.040 / 0.043 / 0.058 / 0.068 bits. Reference: two TinyStories runs from different
  seeds differ by 0.134 / 0.122 / 0.112 bits at 20k / 100k / 400k. So each student stays closer to its TinyStories twin than TinyStories
  is to itself across seeds (it slowly drifts, 0.01–0.07 bits, but stays below the 0.11–0.13 seed-noise level through 400k).
- Early cascade: the order of rank increments matches the twin (Kendall τ 0.992 / 0.991 for the two seeds; between two TinyStories seeds
  0.98); per-byte learning order Spearman 0.99 (between TinyStories seeds 0.85).
- Late regime (seed 0 / seed 1 vs their twins):
  - I<sub>&gt;4</sub> at 30k / 100k / 200k / 400k: 0.153 / 0.255 / 0.280 / 0.304 vs twin 0.157 / 0.251 / 0.278 / 0.312 (seed 0);
    0.164 / 0.278 / 0.297 / 0.314 vs 0.166 / 0.288 / 0.304 / 0.303 (seed 1).
  - ℓ at 30k / 100k / 400k: 2.40 / 2.89 / 3.82 vs 2.53 / 3.14 / 3.83 (seed 0; growth 1.28 vs 1.18 bytes per decade); 2.65 / 3.00 / 3.69 vs
    2.51 / 3.25 / 3.86 (seed 1; slope 0.90 vs 1.10, i.e. about 0.8×).
  - Name priming at 100k / 200k / 400k: 0.08 / 0.19 / 0.30 vs 0.13 / 0.19 / 0.31 (seed 0); seed 1 rises later (0.07 / 0.13 / 0.22 vs
    0.11 / 0.15 / 0.19).
  - Excess loss over the teacher follows a slow power-law tail, t<sup>−0.21</sup> / t<sup>−0.22</sup> over 100k–400k.
- The exception: the space reset (how strongly reading a space shrinks the influence of earlier input) is weaker and saturates:
  0.36 / 0.43 at 400k vs 0.59 / 0.61 for the twins. Likely reason: the χ-128 teacher carries more information across spaces (its memory
  length is 9.4 bytes).
- With a realisable χ-64 teacher and a fresh seed, the student shows the same TinyStories-like slow regime about 1.2× slower. (With the
  seed that shares its init direction with the teacher's own run, the student instead re-converges onto the teacher; that case is a basin
  confound, not a test.)

## 2. Moderate evidence: continuity down the ladder (source: ladder.json)
- One ingredient removed per step, the same checklist code at every step: TinyStories bytes → χ-128-teacher student → realisable χ-64
  teacher → alphabet 73 bytes → 32 → 16 → 4 symbol classes → window 16 → 8 (the data law becomes enumerable, so all information measures
  are exact) → χ 64 → 32 → exact population gradient descent (no sampling).
- What persists at every step (apart from capacity boundaries when teacher and student are shrunk together): plateau then escape; ℓ still
  growing late; I<sub>&gt;4</sub> still growing late (at window 8 it approaches the available information, ~87–94% by 400k, and flattens);
  lag-ordered learning; no sharp parameter events detected (the detector can miss broad events).
- Caveat: these signatures are partly generic. A fixed, decaying shift register with only its per-lag output weights trained (an
  analytical benchmark) also produces a log-t frontier, lag ordering, smooth motion and strength-independent learning times. So passing
  the checklist is necessary, not sufficient, for being the same regime.
- Where the numbers drift (main path; values per step):
  | step | per-lag clock d ln t50/dk | ℓ growth (symbols per decade) | init-scale signature of I>4 |
  |---|---|---|---|
  | TinyStories | 0.22 | 1.32 | shift |
  | χ-128 teacher student | 0.26 | 1.34 | ambiguous |
  | χ-64 teacher student (seed 1) | 0.31 | 1.00 | shift |
  | 32 classes | 0.22 | 0.95 | shift |
  | 16 classes | 0.14 | 0.79 | shift |
  | 4 classes | 0.47 | 3.53 | ambiguous |
  | window 8 | 0.64 | 2.99 | rescale |
  | χ 32 | 0.63 | 4.55 | rescale |
  | exact GD (bottom), seed 0 / seed 1 | 0.63 / 0.61 | 4.20 / 4.35 | rescale / ambiguous |
  - The init-scale signature: for runs at ε = 0.1 and 0.03, do the late I<sub>&gt;4</sub>(t) curves line up after an absolute time shift
    (the init only delays the start) or after a rescale of time (times ∝ log 1/ε, i.e. the init still sets the late clock)? The figure
    plots log10(rms of the best rescale fit / rms of the best shift fit): above 0 the shift fits better, below 0 the rescale does.
  - ℓ values on the ladder come from one estimator (concatenated windows); TinyStories reads 4.09 at 400k with it vs 3.83 on contiguous
    text.
  - The "information learned as a fraction of what is available" is not comparable across steps (the reference changes), so it is not
    plotted.

## 3. Weak evidence: the 4-class exact bottom system vs TinyStories
- The per-lag clock is about 2× steeper (0.47–0.64 at 4 classes vs 0.22–0.31 on bytes): each extra symbol of lag delays learning by
  ~60–90% instead of ~25–35%.
- ℓ grows about 3× faster per decade (3–4.5 vs 1.0–1.3 symbols per decade).
- The init-scale signature mostly flips from a shift to a rescale at 4 classes (one of the two bottom seeds is ambiguous).
- The space reset is gone, by construction (spaces share a class with other separators).
- No mechanism-level comparison between the bottom system and TinyStories exists.

## 4. Bottom line
- Fidelity is well supported at the top of the ladder (students of a TinyStories-trained teacher match their TinyStories twins better
  than TinyStories matches itself across seeds, early and late, except for the space reset).
- It is plausible but unconfirmed at the 4-class bottom: the generic signatures survive, but the clock steepens, ℓ speeds up and the
  init-scale signature flips at the 16 → 4-class step.

## 5. Next (in progress)
- Running/queued: locate where the init-scale flip happens (16 / 8 / 4 classes, 2 seeds each).
- Then: run the same interventions at both ends: the strength tilt (add a known amount of strength to one lag-6 dependency) and
  stepping-stone removal (take out intermediate-lag dependencies), on a TinyStories-scale student and on the bottom system, and compare.

## Figures available (already built; you choose which to use, max 3, and write title / look-for / caption)
- `twin` (two panels): left = function distance KL(twin ‖ student) vs steps (log axis) for seeds 0 and 1, with the TinyStories
  seed-to-seed distance as a reference (3 points, 20k / 100k / 400k); right = seed-0 student vs its TinyStories twin: ℓ(t) and
  I<sub>&gt;4</sub>(t) overlaid (two small stacked panels; same estimators for both).
- `rungs` (three small strips sharing the step axis, TinyStories at the left, bottom system at the right): per-lag clock; ℓ growth per
  decade; init-scale preference log10(rms rescale / rms shift) with a zero line ("shift fits better" above, "rescale fits better" below);
  the bottom step shows both seeds.
- `eps` (optional, can go in a collapsible): step ratio t(ε = 0.03)/t(ε = 0.1) at matched progress vs steps, TinyStories (memory length)
  vs the bottom system (two seeds), with reference lines at 1.52 (init sets the clock) and 1 (init forgotten).
