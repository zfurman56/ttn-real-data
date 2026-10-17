# Report 3 — linking interpretable structure to TTN training dynamics: plan

Question (user): do interpretable structures (forgetting at spaces, quote tracking, byte-class distinctions, stroke/part detectors)
form at saddle-to-saddle transitions? Can we isolate their causes, prevent them by editing the training data, and find sequential
(dependency) structure among the "quanta"?

Advisors (Fable, Astra, Gemini; report3/BRAINSTORM_BRIEF.md) agree on three cautions, which shape the plan:
1. **Theory-facing regime = plain SGD from a small balanced init** (user: the dynamics may only be saddle-to-saddle there; non-balanced
   optimiser behaviour is an open problem, so don't set the bar too high). The earlier SGD run used lr 0.1 + warmup/cosine/clipping
   and log-spaced checkpoints (its "ordered" output-spectrum onsets sit on the grid), so use constant lr, no clipping, dense uniform
   checkpoints. Minibatch SGD is fine; full-batch GD only as an optional check. Charge drift, plateau sharpness and log(1/ε) scaling
   are REPORTED as evidence of how theory-like a run is — not pass/fail gates. Adam / copy-init runs are descriptive comparisons only.
2. **Acquisition ≠ escape ≠ compression.** In the existing SGD run the space identity appears ~3k, output modes grow ~3.5–6.6k, but
   the space reset arrives ~44k — late reorganisation, not an escape. Don't call every feature onset a saddle.
3. **Order ≠ dependency; frequency explains order.** Rare bytes being learned late is DLN-like singular-value ordering. Dependency
   needs interventions (corpus edits, init steering, block/release), with frequency-matched controls.
Also (user correction): the theory's objects are **Tucker ranks of the parameter tensors**, not Hankel spectra. In the gradient-flow
regime from a balanced init the charge stays ~0, so the trained gauge stays balanced (up to orthogonal rotations) and the parameters'
own Tucker spectra are well-defined — they are the primary measurement (all legs of A, embedding, centred readout, h0). Function
spectra (the one-step "output spectrum": prefix × next-byte centred log-probs) are only a gauge-free cross-check: low parameter rank
implies low output rank, but not conversely (unreachable/unread directions). Open question: the theory is for untied trees; whether
fixed-Tucker-rank strata of the TIED chain core are invariant under gradient flow must be tested early (tied chain vs untied tree).

## Phase A — coordinates (now, in parallel)
- **A1 χ-ladder** (CPU): chains with χ = 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 (and 64 reuse) trained to convergence with one recipe;
  per χ: loss, lag-memory curve, space/letter shrink factors, quote probe, per-byte loss. Gives the "low-rank approximation ladder"
  of the target (the outline's predictor of saddles) and the order in which features become affordable.
- **A2 regime pilot** (GPU): add a gradient-flow-like optimiser mode (constant lr, no clip/warmup, fixed subset, big batch); small
  balanced init at ε ∈ {0.1, 0.03, 0.01}; dense uniform checkpoints; gauge-free spectra + charge drift + feature traces. Verify the
  three regime signatures; compare plateau losses with the χ-ladder.
- **A3 dead-simple causal test** (corpora + GPU when free): independent-word vs repeated-word streams (cross-space utility 0 / 0.5 /
  1, matched word statistics), 3 seeds, small-balanced SGD; does making old information useful prevent learned forgetting?
  Also build (no training yet) the intervention corpora: quote strip / quote-as-one-symbol / quote-position randomised, random-space
  insertion, byte-frequency swap, all byte-unigram matched.

## Phase B — attribution and interventions (after A2 gives a recipe)
- Escape catalogue under the regime recipe: events = Tucker-rank increments (which leg of which tensor) aligned with peaks of
  −dloss/dlog t; track each new singular direction to the end; output spectra as cross-check.
- Corpus interventions (quotes, spaces, frequency swap) under the regime recipe: which escapes vanish, which move, which stay.
- Direction ablation in the final model; init steering of one escape direction (rescale its init component ×0.1) → which later
  events delay with it (dependencies).
- Theory-facing check on an untied tree (MNIST or text tree): per-level escapes vs stroke/part/half-digit features.

## Report
Same playbook as report 2 (fact sheets → Gemini per section → cold readers → fact-check). Lead with whatever is cleanest; nulls
(e.g. "no separated saddles on real text") are reportable.
