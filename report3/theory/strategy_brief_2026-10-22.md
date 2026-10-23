# Open-ended strategy consult: how do we actually explain the slow regime? (2026-10-22)

## The track record, honestly
We have been trying to explain the "slow regime" of a tied MPS language model trained by plain GD from a small init. Early training is clean saddle-to-saddle (rank-increment escapes on a log(1/ε) clock). Then comes a long, smooth slow regime: memory length grows ~log t, long lags are learned roughly in lag order, there are no sharp parameter events, and it is gradient flow.

Explanations proposed and then falsified or abandoned, in order:
1. Per-channel Saxe two-factor laws (rate 2ηñcs; then v3: a damped two-factor channel with read contraction). The rates were off by 13×; the strength scaling was wrong; the escape-acceleration signature was absent on TinyStories.
2. A background-contraction clock, "drive − μ(t)". Seed injection gave lasting advances; μ was neither the carrier contraction nor the read curvature.
3. Exceptional-point (eigenvalue-collision) events in the transfer spectrum. They carry random-level velocity, and the "localised PCs" were Legendre artefacts of PCA on smooth curves.
4. Interference-limited transport (reward − interference). Reweighting the interference by ±20% did nothing; slaving and the additive architecture failed.
5. Positional conflict between prefix lengths. Last-position-only training was slower.
6. A large-χ mean-field self-averaging law. No 1/χ scaling; the crossover is capacity.
7. "Parametrisation conditioning", supported by natural gradient removing the slow regime. The user correctly objected that natural gradient also removes DLN saddle-to-saddle dynamics, so this does not separate the slow regime from saddle dynamics. The similarity-transform evidence has the same flaw.

## What remains solid
- **Prony / linear-response reduction:** H_d ≈ Rᵀ M̄^{d−1} W, corr 0.9992.
- **The exact minimal model** (tied MPS, V=4, window 8, χ=16/32, exact population GD; data = a log-linear Markov chain with 48 weak dependencies at lags 1–8, strength decaying with lag, plus a strong lag-1 skeleton) reproduces the slow regime.
- **The transport spectrum is slaved:** perturbed, it is restored and onsets barely move.
- **A conditional-kernel measure** (late-lag mobility with shorter lags fixed), measured ALONG the run, matches the late half-times 0.5–1.2×. A direct velocity prediction failed (700–19000× off, orthogonal).
- **Late timing scales weakly with strength** (t ∝ s^−0.3…−0.55) and strongly with lag (×1.3–1.45 per byte) across all TinyStories and student runs.
- **Planted single dependencies late in training behave like two-factor escapes:** seed injection gives lasting advances; the re-escape delay saturates; competition; a carrier must be built before the background contracts it.
- **Few modes per lag → margins ACCELERATE into steps** (escape signature); many modes → decelerate.
- **Blind control:** real ~0.5-dex quanta inside the TinyStories slow regime are invisible to single-run parameter detectors.
- **Student–teacher:** a χ=64 student of an unrealisable χ=128 MPS teacher (fresh samples, sampled population) reproduces the TinyStories early cascade AND slow regime, except the space reset. A teacher truncated to 4 bytes of memory kills log-t memory growth but keeps per-context steps and the reset.

## Two ways forward under discussion
**(A) Discriminating experiments in the minimal model**, between H-same (the slow regime = smeared saddle-to-saddle, many weak overlapping two-factor channels) and H-different (an ill-conditioned valley: O(1) parameters, new long-lag structure expressed through powers of an already-used shared transfer matrix):
1. a deconfounded DLN control (independent per-lag two-factor products, strength flat in lag);
2. an occupancy ladder (1/2/3/6 dependencies per lag);
3. per-mode tests: mobility vs own amplitude; exact Hessian index; shrink-and-watch (log(1/α) delay vs α-independent recovery).

Caveat we already see: attenuation through d−1 powers of a matrix with |μ|≈0.6 is itself a deep product of O(1) factors, so the two hypotheses may blur.

**(B) Simplify further until the phenomenon is analytically tractable**, as the user suggests. For example:
- student–teacher with EXACT population loss (e.g. squared loss vs one-hot under an HMM/MPS teacher, computable by transfer-operator contraction for any V and window, with no V^T enumeration);
- simpler teacher targets (a single pole / a few poles / one long-lag dependency; tiny teacher χ);
- linear state-space students;
- find the minimal setting that still has a slow regime with the same signatures, then solve it.

## Your task (open-ended)
1. **Is this time different?** Given the track record, would (A) actually resolve anything, or is the H-same / H-different dichotomy likely to blur into "both"? Is the question even well-posed?
2. **Path (B):** what is the SIMPLEST setting you'd bet still shows the slow-regime phenomena (log-t frontier, lag-ordered late learning, weak strength dependence, smooth parameter motion) and is analytically tractable? Be concrete: model, teacher/data, loss, what you'd hope to solve, and which phenomena it must reproduce to count. What known theory (curse of memory in linear RNNs, LTI system identification, Prony/Vandermonde conditioning, DLN/Saxe) would apply, and what would you expect it to predict?
3. **What process change** would stop us generating and discarding mechanisms? E.g. what should be established before any mechanism is proposed?
4. **Your overall recommendation:** A, B, both or something else; and in what order.

Be candid and concrete. ≤1200 words. You may read /home/ubuntu/work/ttn-real-data/report3/ (FINDINGS3.md, SLOW_PLAN.md, theory/, data/*.json `_notes`) and /lambda/nfs/general-experiments/refs/saddle_to_saddle.pdf (the user's note).
