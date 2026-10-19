# Slow regime theory, round 4: the latest theory is falsified. What now? (2026-10-19)

## Exact minimal model reproducing the slow regime
- **Model:** tied MPS, V=4, window 8, χ=16, exact full-batch GD on the exact population loss.
- **Data:** an order-8 log-linear Markov chain with 48 weak Walsh modes at lags 1–8 (Zipf within a lag, decaying e^{−0.3·lag}, s 0.25→0.005), plus a strong lag-1 skeleton.
- **What it reproduces (TinyStories-like):**
  - long-lag gain linear in log t;
  - lag frontier at ~1.0 lags per e-fold;
  - memory length growing;
  - collapse in lr·t (gradient flow);
  - ε rescale.

## Established
1. **Prony / linear-system reduction.** Linearised around the leading eigenvector of the byte-averaged transfer M̄, the lag-d response is H_d = Rᵀ(M̄_sub)^{d−1}W. The predicted mode amplitudes match the measured ones: corr 0.9992, slope 1.0007; changes: corr 0.93.
2. **Frontier slope ≈ 1/(2g)** with g the sub-leading decay rate of M̄ (≈0.5): 1.0 predicted vs 1.01 measured.
3. **Mobility of a lag-d mode K_d = |∇a_d|²:**
   - it grows ~t^{p_d}, with p_d rising roughly linearly in lag: 0.06 / 0.10 / 0.19 / 0.32 / 0.50 / 0.54 / 0.64 / 0.69 for lags 1–8 (fit slope 0.10 per lag);
   - the forecast was 2α(d−1) with α ≈ 0.07, i.e. p_4 0.4, p_6 0.7, p_8 1.0;
   - shape right, ~25% low.
4. **Onsets.** The fit ln t_on = c + 0.24·lag − 0.6·ln s, but doubling ONE mode's s moves its onset only 1.22× earlier; strengthening one mode delays a neighbour 2×.
5. **No isolated channels.** With the background frozen, a mode does not grow. Freezing the readout B/h0 changes nothing: all slow change is in A and the embedding.
6. **No events.** PCs of the displacement are Legendre artefacts of a smooth curve. Eigenvalue collisions (near-exceptional points) exist but carry ~1% of the velocity (random level). Per-context "steps" are reproduced by smooth curves.
7. **Few vs many modes.** With few planted modes (one per lag), margins accelerate into the steps (an escape signature). With many, they don't.
8. **χ.** χ 4 and 8 lose the slow regime (capacity). The seed spread of the aggregate falls much faster than 1/χ.

## Falsified theories
- **v2/v3 per-channel Saxe laws:** the rates, t ∝ 1/s, and the escape signatures all fail.
- **Exceptional-point quantisation:** fails.
- **Interference-limited transport.** Its premise: the transport drive is the planted reward P minus the interference I from spurious product features. Measured: P ≈ 7× net, ~85% cancelled for one pair, 99.5% for the other. Its tests:
  - (f)3, reweighting the interference by +20%, should stall the frontier. Transport and loss are unchanged to 0.1–0.7%: FAIL. So the cancellation is not a balance of forces the transport responds to.
  - (f)4, slaving: training only A_0 (the byte-independent transfer) from 20k should relax to an optimum g* and stop. Instead the transport drifts FASTER than in the free run (|μ| 0.58→0.73 vs 0.67), and the loss improves more slowly: FAIL.
  - (f)1, the additive architecture v_t = v_{t−1}A_0 + e(x_t)W (no product features): predicted 5–7× faster transport. It is SLOWER: gap 1.4e-3 vs 3.8e-5 at 200k; lags 7–8 usage 0.37/0.54 vs 0.75/0.75; |μ| 0.63→0.68 vs 0.62→0.72. FAIL.
  - (f)2, the planted-only gradient: transport is 2–3× faster (forecast 5–7×), interference rises, and the true loss rises. Direction only.

## Real-size facts that a theory must eventually meet (TinyStories, χ=64, plain SGD)
- **Slow regime:** memory length ∝ log t (1.15 bytes/decade). Tied runs shift across ε; untied runs rescale. Gradient flow (local lr branches collapse).
- **Parameter motion:** smooth; per-context steps come from smooth motion.
- **Planted single modes:** the decay of an unread mode equals the read factor's curvature along the carried signal; growth ∝ s² once established.
- **Student–teacher (realizable MPS teacher):** the slow regime reproduces, ~1.2× slower.
