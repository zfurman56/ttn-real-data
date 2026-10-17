# Brainstorm brief — linking interpretable structure to TTN training dynamics (next report)

## The user's request (verbatim)
"The natural next step here is to bring in what we know about TTN training dynamics (e.g. refs/draft-paper-outline.md) and try to
link interpretable structures to the training dynamics. Stuff like, "does the model learn to forget spaces / handle quotation marks
at some saddle-to-saddle transition?" Can you isolate the cause of these interpretable structures, intervene on the training data to
prevent them from forming, etc? Is there sequential structure to the quanta here? And a thousand ideas like this."

## Theory we have (from the draft paper outline, /lambda/nfs/general-experiments/refs/draft-paper-outline.md)
- TTNs generalise deep linear networks and Tucker decomposition but compute nonlinear functions (e.g. read-once Boolean formulas).
- Small-init gradient flow is saddle-to-saddle: fixed-Tucker-rank strata are invariant manifolds; learning = a sequence of escapes,
  each raising some core's Tucker rank. Bond Gramian differences (the "imbalance charge") are conserved under gradient flow.
- Sequential dependencies (unlike DLNs): raising the rank of tensor A may require raising tensor B first (A is exponentially slower
  until B is learned) — "edge detectors before shape detectors".
- Learning time depends exponentially on how many tensors must move simultaneously to escape a saddle; tasks with good low-rank
  approximations (in the same architecture with smaller bonds) are learned incrementally; parity is hard.
- Goal: unify optimisation dynamics and mechanistic interpretability; predict saddles and their dependency structure from the target.
- A sibling project (nn-quanta) defines a "quantum" as a function-space component that switches on in a bounded time window;
  quanta may be simultaneous and may depend on one another. Its pilot found sharp, ordered switch-ons in the small-init (saddle)
  regime and few clean episodes at standard init.

## What we already know about the trained real-data models (structure report; data in ttn-real-data/report2/data/*.json)
- Models: uniform MPS language model ("chain"; one core A[χ,32,χ], byte embedding 73→31 with leaf [1,e(x)], readout B; χ=64,
  TinyStories bytes, 16-byte windows, 1.24 bits/byte); tree TNs over MNIST/Fashion 4×4 patches (χ=16–32, 98.7% MNIST) and over 16
  text bytes.
- Interpretable structure found:
  - chain = short memory (linear-probe bits about byte j back ×0.6 per step; ~0 beyond 10); untrained copy-init chain keeps the whole
    window, so forgetting is learned;
  - boundary reset: a one-letter change's effect on predictions shrinks ×0.97 per further letter, ×0.53 per space, ×0.50 per newline;
  - readable state directions: "just read a space vs end of word" (PCA0; clamping costs 1.58 bits/byte, z=58), "word-initial
    consonant → vowel next", "sentence boundary → capital next";
  - "inside quotation marks" is the one feature decodable beyond the last 3 bytes (balanced acc 0.65 χ=64, 0.80 χ=128 vs 0.56);
  - MNIST tree nodes: strokes (height 2) → digit parts (height 4) → class-specific half-digits (height 5); text-tree nodes are suffix
    detectors (94% of one direction's top spans end in "d␣").
- Emergence (31 log-spaced checkpoints; 4 chain runs: Adam/SGD × copy-init/small balanced init; plus MNIST tree Adam/SGD):
  - memory first (state already holds 4.2 bits about the last byte before the loss moves, Adam small init), overshoots (lag-1 info
    peaks 3.4–4.2 bits, settles 2.8–3.3), then the space reset arrives late (when 85–90% (Adam) / 98–99% (SGD) of the loss drop is
    done); optimiser recipe (not init) sets the route;
  - SGD from small balanced init: Hankel (prefix × next-byte) singular values switch on one after another between steps 3,500 and
    8,100 (ordered ramp, not separated plateaus); per-target-byte loss halves in staggered waves (frequent bytes by 3,200; comma, v,
    newline by 15,350); output rank collapses then regrows from copy init;
  - SGD's drift of the conserved charge equals its η² term; Adam's is 13–40× larger;
  - MNIST tree under SGD: init scale 0.8 needed to escape, so not deep in the small-init regime; per-class accuracy in 3 waves.
- Corrections we learned the hard way (controls matter): an apparent MNIST "two-block structure" was just top-vs-bottom Tucker
  halves; "the state holds the current word" was spelling regularity (last-3-bytes+position control); "input-leg vectors sort bytes
  into classes" barely beat random directions.

## Compute and code
- One A10 GPU (one process), ~26 single-threaded CPU workers (shared with another project). JAX 0.6.
- Chain χ=64, 160k SGD steps: ~7 min on the GPU; Adam 40k steps: ~2 min; MNIST tree SGD 80k steps: ~2 min. Data interventions
  (edited corpora) are cheap: re-tokenise TinyStories bytes and retrain. Gradient flow can be approximated by small-lr SGD/GD on large
  batches; the dynamics project has an ODE solver (diffrax) for small TTNs.
- Code: ttn-real-data/train.py (configs: task, model, chi, opt adam/sgd, init default/small_balanced, ckpt_steps…), models.py,
  analysis.py, structure_*.py / interp_*.py (probes, memory/reset, Hankel, Tucker, gauge.py min-norm).

## What we want from you
Babble (lots of ideas, 25+, one line each, wild ones welcome) then prune hard: the 6–8 best experiments for a third report, ranked by
(scientific value for linking interpretable structure to saddle-to-saddle dynamics) × (feasibility on this compute) × (how cleanly
the result could be shown). For each pruned idea: the exact manipulation, the measurement, the control that would make it convincing,
the result that would be exciting vs. the boring alternative, and rough cost. Also: the 3 biggest ways this programme could fool
itself, and what a "dead simple" first experiment should be.
