You are the editor of a single web page that presents research evidence to one reader. You own the writing and presentation
decisions: the outline, what goes in the mainline, what goes into collapsibles, footnotes or the appendix, and the form of each
figure. I (the analyst) supply the facts and build the figures and the page to your specification.

## The reader
A theoretical ML researcher who knows deep-linear-network (DLN) and saddle-to-saddle learning theory very well. They want
near-complete, theory-backed understanding and dislike descriptive "interpretability slop". They are skeptical, because several
explanations of this phenomenon have been proposed and then switched. They correctly pointed out that natural-gradient results
do not discriminate between mechanisms. They prefer incremental, controlled simplification. They want evidence that is both
important and quick to be convinced by. They read on a laptop, skim first, then open the details they care about.

## The reader's own instructions for this page (follow them)
- "Be selective. Maximise information value per unit of reading time (importance × how quickly it can be conveyed). Everything
  below the bar goes in an appendix."
- "Inline details go in collapsibles and footnotes, not in the mainline."
- "No references to previous versions, other documents or internal codenames (e.g. no claim letters, no 'rung L7' without a plain
  definition)."
- "Don't overclaim. No mechanism is established. The page presents what we know, the evidence and its strength, and what's open."
- Their past feedback on earlier pages, verbatim: "it feels totally uncurated or without much thought put into what should be paid
  attention to, what these plots are trying to show"; "hard to separate whats important from what's not, lots of references to
  previous versions or other documents ..., confusing phrasing"; on a previous draft's prose style ("short sentences, one idea per
  sentence"): "quite terribly, really passive and stilted"; "literally copying what I said verbatim would have been better".

## Their suggested outline (a starting point; you decide the final one)
1. Top summary: what the slow regime is; the honest state of knowledge; the most promising lead (stepping stones); the key open
   question (is the simplified model the same regime?); the one experiment that would most change the picture.
2. The phenomenon, one figure: TinyStories, the early cascade then the slow regime. Memory length vs log t, and per-lag learning
   times ("lag" = distance back in the sequence).
3. How we simplified it: a compact ladder figure or table: each step removes one ingredient; what survived; the bottom exact system.
4. The evidence worth your time, about 4 items, each with one plot: (a) exact population GD vs sampled SGD at the bottom;
   (b) stepping stones: the isolated lag-6 dependency flat for 1.6M steps, plus the exact toy's lag 2 with/without lag 1 across init
   scales; (c) equal-strength dependencies still learned in lag order, plus the strength intervention (learning time vs β, log-log,
   with a Saxe −1 reference line); (d) the init-scale signature.
5. "Looks strong but isn't", short: natural gradient / reparametrisation; "no sharp events"; per-context steps.
6. The next experiment: the stepping-stone cascade with an init-scale sweep, and what each outcome would mean.
7. Appendix (collapsed), short: falsified mechanisms; Gauss–Newton; blind positive control; student–teacher proxy; planted per-mode
   mechanics; sparse-spectrum events; caveats.

## Two outside reviewers ranked the evidence (summary)
- Both: exact GD = SGD at the bottom is the most quickly convincing; stepping stones (the toy's lag 2 with/without lag 1) is the most
  important lead; equal-strength lag ordering cleanly rules out strength as the ordering cause; the blind control blocks the "no
  events" inference; the bottom system is not confirmed to be the same regime as TinyStories; the single most valuable missing result
  is a stepping-stone intervention whose delays are predicted before the runs.
- Reviewer 1 also ranks the real-size planted write × read channel mechanics as the most important (but slowest to be convinced by);
  reviewer 2 ranks the init-scale signature as the most theory-discriminating single fact.
- Both: natural gradient, reparametrisation, the conditional kernel, "no sharp events", per-context steps and the early-regime saddle
  results look stronger than they are for the question of what causes the slow regime.

## Figures I can build (inline SVG, both light and dark themes; you choose which to use and their form)
- F-phen: TinyStories. (i) memory length ℓ vs steps (log axis), 2k → 1.2M steps, one run, with the plateau/escape marked; optionally
  three init scales overlaid; (ii) the normalised long-range information curves I_{>k}(t)/final for k = 1, 2, 3, 4, 6, 8 vs log steps,
  with their halfway times marked (shows lag order); (iii) the loss curve (plateau at 6.19 bits until ~8k, then the drop).
- F-ladder: a compact table or a vertical "ladder" diagram: each step, what it removes, what survives / disappears.
- F-gdsgd: bottom system: I_{>k}(t)/available for k = 1..7, exact GD solid vs SGD dashed, overlaid (they are on top of each other).
- F-iso: bottom system: fraction of the available long-range information learned vs steps to 1.6M, for the lone lag-6 law (flat at 0)
  versus the flat law (all lags, weaker dependencies, fully learned).
- F-toy: exact toy: halfway time of lag 2 vs 1/ε (log-log), lag 2 alone (steep power law, one point "not escaped by 4×10^5") vs
  lag 2 with lag 1 present (parallel to lag 1, a constant small delay above it), with lag 1 shown too.
- F-flat: bottom system, equal-strength law: I_{>k}(t)/available for k = 1..7 vs log steps, halfway times marked.
- F-beta: strength intervention: t50 and t90 vs β (log-log) with a slope −1 reference line through the β = 0.1 point; optionally the
  learning curves Δa(t)/β for the four β.
- F-eps: the init-scale signature: the step ratio t(ε = 0.03)/t(ε = 0.1) at matched progress vs steps (log), for TinyStories (memory
  length) and the bottom system (two seeds), with reference lines at 1.52 (an init-set clock, times ∝ log 1/ε) and 1 (init scale
  forgotten). Alternative: raw curves for two/three ε, which merge on TinyStories but stay apart at the bottom.

## The facts
(Everything below has been checked against the data. The letters A–D and the section names are for you only; never show them.)

# Master fact sheet: the "slow regime" of a tied MPS language model (numbers checked against the data files, 2026-10-24)

## The model and the two regimes
- Model: a tied matrix product state (MPS) language model. One shared 3-index core is applied at every position (bond dimension
  χ = 64 on TinyStories), the state after reading a symbol is a vector of size χ, and the next-symbol prediction is a linear readout
  plus softmax. Trained by plain gradient descent (SGD, lr 0.02, batch 512) on cross-entropy, from a small balanced initialisation
  of scale ε (ε = 0.1 unless stated). Data: TinyStories bytes (73 distinct symbols), windows of 16 bytes.
- Early regime: saddle-to-saddle. The loss sits on a plateau (6.19 bits/byte = log2 73, the uniform prediction) until about 8,000 steps (ε = 0.1),
  then drops in discrete escapes, each adding a direction (a Tucker-rank increment) to the core. The escape times scale with
  log(1/ε): 8.0k / 12.5k / 15.75k steps at ε = 0.1 / 0.03 / 0.01 (ratios 1.56 and 1.97 vs log(1/ε) ratios 1.52 and 2.0). The order
  of the increments is the same across ε. This regime matches the saddle-to-saddle theory for tensor networks; it is not the topic
  of this page.
- The slow regime: after the early cascade, a long phase (roughly 30k to at least 1.2M steps) in which the model gradually learns to
  use context further back. Three signatures:
  1. Memory length ℓ grows like log t. ℓ = 1/(λ1 − λ2), the decay length (in bytes) of the influence of past input on the state,
     from the Lyapunov spectrum of the products of the per-byte transfer matrices on 8k contiguous validation bytes. ℓ = 2.53 (30k),
     3.14 (100k), 3.45 (200k), 3.83 (400k), 4.29 (1.2M steps): +1.14 to +1.22 bytes per decade of steps, R² 0.97–0.98 for a log-t fit
     from 40k on (better than any power law tested, e.g. ℓ³ ∝ t gives R² 0.88–0.95).
  2. Lag-ordered learning. Define I_{>k}(t) = bits per symbol the model gains from context more than k symbols back (the model's
     loss under a mixture of contexts that share only the last k symbols, minus its own loss). Its halfway time t50(k) (time to
     reach half of its final value) grows with k: on TinyStories t50 = 16.5k / 18.8k / 24.3k / 31.8k / 66.3k / 127k steps for
     k = 1 / 2 / 3 / 4 / 6 / 8; 90% times 66k → 241k. Final I_{>k} = 2.58 / 1.43 / 0.68 / 0.35 / 0.12 / 0.027 bits.
  3. No sharp events. A calibrated parameter-event detector (a coherent-step matched filter on the raw parameter blocks, threshold
     from phase-randomised surrogates, calibrated by injecting natural-size events) finds no localised event in the slow regime.
     See the caveat about the blind control below: broad events can hide.
- Final loss at 400k steps: 1.26 bits/byte (positions 8–16).

## How we simplified it (an incremental ladder, the same checklist code at every step)
Each step removes one ingredient and re-measures the same checklist (plateau then escape; ℓ and I_{>4} still growing late;
lag-ordered t50(k); no sharp parameter events; strength dependence; the init-scale signature):
1. TinyStories (bytes, χ 64).
2. A student χ-64 model trained on fresh samples from a fixed MPS teacher (χ 128, trained on TinyStories with Adam): removes
   "real data"; the law is now an MPS.
3. A realisable teacher (χ 64): removes the mismatch between teacher and student capacity.
4. Shrinking teacher and student together (64/32, 32/16, 16/8): ℓ growth goes with student capacity (χ 32 saturates at ℓ 2.65, χ 8
   learns nothing beyond 3 bytes). A capacity boundary; the ladder continued from step 2's setting.
5. Coarsening the alphabet: 73 bytes → 32 → 16 → 4 symbol classes (clustering of byte transfer matrices; 4 classes =
   consonant / vowel / separator (space, newline, end) / punctuation). Everything survives; the "space reset" (a separator wipes
   memory) survives to 16 classes and is gone at 4 (expected: there is no separate space symbol any more).
6. Window 16 → 8 symbols: the law over 9-symbol windows can be enumerated (4^9 = 262,144 windows), so all information measures
   become exact. The slow regime now finishes within the budget: by 400k the model has 94% / 86% of the information available
   beyond 4 / 7 symbols.
7. χ 64 → 32 (χ 16 is a capacity boundary).
8. Exact population gradient descent (the full expected loss over all windows, no sampling) instead of SGD.
9. Side switches at the bottom: untied cores (survives, ~3.5× slower), squared loss (survives, slower), default unbalanced init
   (same late regime). None is needed.
**The bottom system:** tied MPS, 4 symbol classes, window 8, χ 32, exact population loss on the enumerated class law, small balanced
init, lr 0.02.
- Caveat on what "survives" means: the checklist signatures are partly generic. A fixed, decaying shift register (memory weights ρ^d
  imposed, only the per-lag output weights trained) gives a log-t frontier, lag ordering, smooth motion and strength-independent
  fractional learning times exactly (a worked analytical benchmark, not a run). So "the checklist survives" is necessary but not
  sufficient for "the same regime".
- Also along the ladder: learning-rate branches from identical checkpoints (lr 0.02 → 0.0025) collapse in lr × steps (gradient-flow
  like).

## Evidence item A: exact population GD reproduces sampled SGD at the bottom
- Same system, same init: SGD (batch 512) vs exact population GD.
- Halfway times t50(k) identical for k = 1..6 (5.85k, 12.0k, 26.5k, 37.1k, 47.7k, 61.0k steps); k = 7: 87.5k (GD) vs 90.1k (SGD),
  3% apart.
- Fraction of the available information beyond 4 symbols learned by 400k: 0.875 (GD) vs 0.868 (SGD), i.e. within 0.001 bits
  (available: 0.088 bits). ℓ at 400k: 7.0 (GD) vs 7.4 (SGD) symbols. Both show no sharp parameter events.
- Available information beyond k symbols (exact, bits): 0.341 / 0.189 / 0.110 / 0.088 / 0.067 / 0.047 / 0.021 for k = 1..7.
- So at the bottom the slow regime is a deterministic gradient flow: sampling noise is not needed. Limit: it says nothing about
  TinyStories unless the bottom system is the same regime (open).
- Also: in the exact toy (below) SGD adds nothing either (escape times within 0.3%).

## Evidence item B: stepping stones (the most promising lead)
- B1, bottom system with a planted law: a single lag-6 dependency (strength 0.25) plus a strong lag-1 "skeleton" dependency, nothing at
  lags 2–5. Exact GD. The lag-1 skeleton is learned early (loss 2.0 → 1.524 bits by 11k steps). After that the loss changes by less
  than 1e-4 bits between 11k and 1.6M steps (3e-5 after 20k), while 0.044 bits per symbol are available from the lag-6 dependency.
  The information learned from more than 1 symbol back stays below 7e-5 bits throughout (about 1e-7 at 1.6M), i.e. essentially
  0% of the 0.044 available.
  - Contrast: the "flat" planted law (one dependency at every lag 1–8, all strength 0.15, i.e. WEAKER than the lone 0.25, plus the
    same lag-1 skeleton) is fully learned: every lag reaches 95% by ~193k and 99% by ~300k steps.
  - Caveat: "never learned" is a finite-horizon bound. A lone long-range mode may have a high effective order in ε (more small factors
    on its path), so it may be astronomically slow rather than impossible.
- B2, exact toy (tied MPS, 4 symbols, χ 3, window 5, exact population loss, GD; time τ = lr × steps): a lag-2 dependency (strength 0.1)
  alone, versus the same lag-2 dependency with a lag-1 dependency (strength 0.5) present, across init scales ε:
  | ε | lag 2 alone: halfway τ | with lag 1: lag-1 τ | with lag 1: lag-2 τ | delay lag2 − lag1 | speed-up |
  |---|---|---|---|---|---|
  | 0.5 | 1,860 | 65 | 218 | 153 | 8.5× |
  | 0.3 | 6,106 | 215 | 298 | 83 | 20× |
  | 0.2 | 17,622 | 558 | 630 | 72 | 28× |
  | 0.1 | 113,211 | 2,446 | 2,534 | 88 | 45× |
  | 0.05 | not escaped by τ = 402,000 | 9,952 | 10,069 | 116 | > 40× |
  - Alone, lag 2 escapes on a steep power law in 1/ε (local slope of ln τ vs ln 1/ε 2.3 → 2.7). With lag 1 present it follows lag 1
    after a delay that does not depend on ε (fitted slope of ln delay vs ln ε −0.06). The delay scales like 1/strength (strength 0.05
    vs 0.2: ratio 3.7). Reading: the earlier escape provides the seed for the later mode (an endogenous seed), instead of the init.
  - Caveat: with one spare bond dimension (χ 4) the delay grows with log(1/ε) (49 / 65 / 93 τ at ε 0.3 / 0.2 / 0.1): the extra state
    direction carries an init-scaled seed. So whether seeds are endogenous depends on spare capacity.
- Not yet done: the direct tests at the bottom system (add the stepping stones back one at a time and predict each delay; remove one
  stone and check that the later lags are delayed).

## Evidence item C: strength does not set the order, and matters weakly
- C1, equal strengths still learned in lag order (bottom system, "flat" planted law: lags 1–8 all strength 0.15 + lag-1 skeleton):
  t50 of I_{>k} = 45.1k / 71.6k / 76.9k / 79.5k / 81.9k / 92.8k / 119k steps for k = 1..7 (strictly increasing). Every lag is
  eventually learned (final 99.5–99.8% of the available information).
- C2, strength intervention (bottom system, exact GD, same init): multiply the law by exp(β Σ_t φ(x_t) ψ(x_{t+6})) (φ = ψ = vowel-class
  minus consonant-class), which adds exactly β to one lag-6 log-odds feature. Track the learned amplitude of that feature (tilted run
  minus base run), Δa(t), which converges to 0.89–0.97 β.
  | β | 0.05 | 0.1 | 0.2 | 0.4 |
  |---|---|---|---|---|
  | t50 (steps) | 28.5k | 23.8k | 18.5k | 13.3k |
  | t90 (steps) | not reached | 47.7k | 31.8k | 18.5k |
  - d ln t / d ln β = −0.37 (t50) and −0.68 (t90). Independent Saxe-like modes (learning time ∝ 1/strength) predict −1. Doubling β
    speeds t50 by only 1.20× / 1.28× / 1.40×.
  - Same direction elsewhere: in a hand-built minimal model, interventional exponents 0.29–0.41 (in magnitude).
  - Caveats: the exponent drifts between t50 and t90. The planted feature is learned (t50 13–28k) earlier than the base law's own
    long-range information (t50 of I_{>5} 47.7k), so it may probe a different object. A −1 exponent is the prediction of independent
    channels; coupled saddle dynamics are not excluded by this.

## Evidence item D: the init-scale signature differs between TinyStories and the bottom system
- Question: late in training, does the init scale still set the clock? If late learning were seeded by the init (like the early
  cascade), times would scale with log(1/ε): the ε = 0.03 run would need 1.52× the steps of the ε = 0.1 run to reach the same point
  (ε = 0.01: 2.0×). If seeds come from earlier escapes, the init-scale dependence fades and the ratio drops to 1.
- Measure: at matched values of a slow-regime quantity, the step ratio t(ε = 0.03) / t(ε = 0.1).
- TinyStories (memory length ℓ): the ratio is 1.34 at 25k and about 1.0–1.16 from ~40k on (ε = 0.01: 1.67 at 25k, ~1.0 from ~90k).
  The late ℓ curves at three init scales coincide in absolute time: ℓ at 400k = 3.83 / 3.84 / 3.74. Fit over 30–400k: absolute shift
  of 7k / 15.5k steps (rms 0.062 / 0.075 bytes); a log(1/ε) rescale of time fails (rms 0.21 / 0.34 bytes). The long-range gain
  I_{>4} (noisier, sampled estimator, 48 checkpoints) agrees: ratio 1.3 at 30k, ~1.0 from ~60k.
- Bottom system (I_{>4}, exact): the ratio starts at 1.59 at 25k (≈ log(1/ε) ratio 1.52; early escape ratio 1.53) and fades slowly:
  seed 0: 1.43 (60k), 1.37 (100k), 1.28 (150k), 1.22 (330k); seed 1: 1.45 (58k), 1.31 (103k), 1.18 (164k), 1.06 (380k). Fits over
  30–400k: seed 0 a rescale ×1.45 fits better than a shift (rms 0.0013 vs 0.0025 bits); seed 1 ambiguous (0.0021 vs 0.0021).
- Reading: on TinyStories the late clock forgets the init scale within ~50–90k steps; at the bottom the init-scale dependence persists
  much longer (×1.3–1.4 at 100k). Where the change happens along the ladder: the absolute-shift signature holds at TinyStories, the
  χ-128 teacher student (ambiguous), the realisable teacher, 32 and 16 classes; it becomes mostly a rescale at 4 classes. Only one ε
  pair per step, two seeds at the bottom. Also the per-lag clock slopes differ: d ln t50 / dk = 0.22–0.31 on the byte-level steps vs
  0.47–0.64 at 4 classes.
- So: the bottom system is a plausible stand-in for TinyStories, not a confirmed one. No mechanism-level comparison across steps
  exists.

## Looks strong but isn't
- Natural gradient removes the slow regime. Exact Gauss–Newton (natural-gradient) steps learn every lag in 2–8 steps in the
  hand-built minimal model (GD: 9k–73k steps per lag); on TinyStories 60 Gauss–Newton steps (65k windows per step) reach what GD
  reaches only after 50k–135k more steps, long-range quantities most of all. A function-preserving similarity transform of the state
  basis changes GD's late-lag speed ×4.6 at first (decaying to ×2.8 after 200 steps and ×1.7 after 3,000 as the kernel evolves), while Gauss–Newton branches differ by only 25%. BUT natural gradient also removes saddle-to-saddle dynamics in a deep linear network, and
  reparametrisation changes GD speed there too. So these show that GD's geometry matters; they do not separate the slow regime from
  saddle dynamics. "Conditioning" and "saddle cascade" can be the same statement in different coordinates.
- A "conditional kernel" (the mobility of late lags with shorter lags held fixed, measured along the run) predicts late per-lag
  half-times within 0.5–1.2×. Descriptive: it uses the kernel measured along the realised trajectory. A direct prediction of the
  velocity from the same response model was 700–19,000× too large.
- "No sharp events". Blind positive control: we planted real learning events (dependencies with known timing, learned over ~0.5–1 dex
  in time) inside TinyStories runs, and an analyst ran the per-run detectors blind. They found no event in any of 5 runs, i.e. missed
  all 3 planted runs; the planted runs were identified only from cross-run differences. With a strict injection rule the detectors
  catch narrow (≤ 0.1–0.3 dex) natural-size events but not 0.5–1-dex ones. So "no sharp events" in broad-spectrum training does not
  exclude broad quanta.
- Per-context "steps": per-context losses look like steps (median width 0.23 dex), but they persist with zero sampling noise (exact GD),
  are reproduced by cubic-smoothed parameter trajectories, and a step detector applied to smooth polynomial curves labels as many
  "steps". Not evidence of discrete events.

## The next experiment (both reviewers' pick)
- The stepping-stone cascade at the bottom system, with an init-scale sweep: keep the planted lag-6 dependency, add the stones at
  lags 1–5 back one at a time, ε ∈ {0.1, 0.03, 0.01}; predict each delay before running (from the toy: delay ∝ 1/strength,
  ε-independent).
- If each later lag follows its predecessor after an ε-independent delay and the late curves collapse by a shift, as on TinyStories:
  the slow regime is a saddle cascade with endogenous seeds, the log-t growth of memory is a sum of delays, and the bottom system is
  the right stand-in.
- If the delays grow with log(1/ε): the bottom system's late modes are still init-seeded, it is a different regime from TinyStories,
  and the comparison has to be redone at 16 classes (where the TinyStories signature still holds).
- One reviewer adds: the prediction should be made before the runs, and reproduced on more than one step of the ladder, to settle
  whether the bottom system is the same regime.

## Appendix material (short)
- Falsified mechanisms, each proposed then killed by its first intervention: independent per-channel Saxe laws; a
  background-contraction clock; exceptional-point events; interference-limited transport; positional conflict; 1/χ mean-field
  self-averaging; "displacement principal-component events" (PCA artefacts).
- Gauss–Newton details (see above).
- Blind positive control details: 5 runs (3 planted, 2 twins), planted dependency at lag 4 inside TinyStories with episode densities
  0.01–0.03; functional learning times t50 38.5k–90k; planted mode spread over many directions (≤ 23% in any single singular direction).
- Student–teacher proxy: students of MPS teachers reproduce the TinyStories plateau and escape (6.19 bits; escape 6.65k–7.75k steps),
  the early cascade (229 of 233 rank increments shared with the TinyStories twin, Kendall τ 0.99), per-context steps, and, for the
  χ-128 teacher, the late regime (ℓ 2.89 / 3.37 / 3.82 at 100k / 200k / 400k, 1.28 bytes per decade, vs TinyStories 3.14 / 3.45 / 3.83,
  1.18; I_{>4} 0.255 / 0.280 / 0.304 vs 0.251 / 0.278 / 0.312). Exception: the space reset is weaker (0.36 vs 0.59).
- Planted per-mode mechanics at real size (planted dependencies inside TinyStories or a teacher): growth is two-factor (write × read);
  the re-escape delay after shrinking the read saturates in the shrink factor; growth is linear with the read frozen; switch-off decay
  is additive (read relaxation + carrier relaxation). Seed injection gives lasting advances (seeds set the clock). Modes compete (a
  weaker mode loses amplitude ×6.6 while a stronger one escapes). Long lags need a carrier built before the background contracts it.
  A pre-registered rate law inside TinyStories (rate ∝ strength × density^0.73) held to 6–25% on new combinations; onset times were
  not predicted, and the density exponent is a fit.
- Sparse spectra give events: with one weak dependency per lag (strengths 0.25 e^{−0.3(d−1)}), lags 4–6 are learned late (t50 215k–315k)
  and a localised coherent parameter event appears at the late escape (205k–300k) in both seeds: above threshold (1.31×) in seed 0,
  at threshold in seed 1. Broad laws show no such event.
- Caveats: gains on byte and class steps use a sampled estimator (16 matched windows, 3,000 contexts); ℓ from concatenated windows on the
  ladder differs slightly from contiguous text (4.09 vs 3.83 at 400k on TinyStories); the event detector's power is modest (0.1-dex
  injected events caught 1/8 to 7/8 depending on the step); the init-scale signature rests on one ε pair per step (two seeds at the
  bottom).


## What I need from you
Return a single JSON object (no preamble, no code fences):
{"title": "<page title, 2-5 words>",
 "deck": "<one-sentence subtitle>",
 "summary_plan": "<what the top summary must say, in order, as bullet-like sentences; you will write it later>",
 "sections": [ {"id": "s1", "heading": "<draft heading>", "purpose": "<what the reader should take away, 1-2 sentences>",
                "mainline": ["<point>", ...], "figures": [{"id": "<F-...>", "form": "<exact form: panels, axes, what is drawn,
                on-chart labels>", "must_say": "<the one thing it must convey>"}],
                "collapsibles": ["<summary line: contents>", ...], "footnotes": ["<caveat attached to which claim>", ...]} , ...],
 "appendix": [ {"id": "a1", "summary": "<one line>", "contents": "<what goes in>"} , ...],
 "drop": ["<facts you would leave out entirely, and why>"],
 "reader_risks": ["<what this reader will misread, skip or object to, and how the page should pre-empt it>"],
 "style_notes": "<how the prose should sound for this reader; an example sentence in the target voice>"}
Be decisive. Keep the mainline lean: a skimming reader should get the state of knowledge from the summary plus the figures and
their lead-ins in under 10 minutes.
