# Transport-front theory of the slow regime (Fable, 2026-10-19; minimal model)

## 0. Reduction: the model is a Prony / linear-system realisation
- **Linearisation.** Take v_t = v_{t−1}M_{x_t} with M_x = A_0 + Σ_j e_x^j A_j. Let ℓ_1, r_1 be the leading eigenvectors of M̄ = Σ π_x M_x (μ_1 is pinned at 1). With v = ℓ_1 + δv:
  - δv_t = δv_{t−1} M̄_sub + Σ_j e^j_{x_t} w_j, with write-in w_j = ℓ_1A_j;
  - logits = δv R, with R = P_sub B.
- **The lag-d response** is H_d = Rᵀ (M̄_sub)^{d−1} W, a degree-(d−1) polynomial in A. Learning = fitting a 3-in/3-out impulse response of length 8 with a 15-state linear system (Prony/Hankel). The bilinear leftovers act as an interference penalty.
- **Eigenbasis.** With μ_i = e^{−g_i + iθ_i}: a_k = Σ_i ω_{S'i} ω'_{Si} μ_i^{d_k−1}, where ω is the read alignment R·r_i and ω' the write alignment ℓ_i·w.
- **Nothing is mode-specific.** A mode is a (row, column, power) of ONE shared Prony system. That is why no isolated channel exists, why read norms stay constant, and why the carried contrast grows and rotates (complex μ).
- **Measured M̄_sub spectrum** (g, ±θ):
  - 5k: (0.55, ±2.32), reals 0.93 / 1.28 / 1.79;
  - 9k: two real→complex collisions;
  - 22k: (0.53, ±2.34), (0.60, ±0.50), (0.89, ±1.70);
  - 69k: order swap of the top two pairs, (0.44, ±0.07), (0.47, ±2.38);
  - 165k: (0.37, ±0.16), (0.38, ±0.78), (0.46, ±2.48).

  The band compresses toward a common modulus (capacity floor: 5 Prony terms per pattern < 8 lags, so usage at lags 7–8 saturates at 0.75).

## (a) Transport evolution
**Eq. (A):** d ln μ_i/dτ = μ_i^{−2} Σ_k (d_k − 1) ρ_k a_{k,i}.
- The drive is collective: every underfit mode pushes transport longer, weighted by lag. Tying shows up as the multiplicity (d−1).
- The alignments follow two-factor equations, with one transport factor in each mobility.
- g drifts slowly, dominated by the front d*: α ≡ −dg_2/d ln τ ≈ 0.07, and 0.15–0.3 for the deeper pairs.

## (b) Mobility
- K_kk ≈ (d−1)|ω|²|ω'|² e^{−2g(d−1)}, so K ∝ τ^{p_d} with p_d = 2α(d−1): 0.7 / 0.84 / 1.0 at lags 6 / 7 / 8 (measured 0.7–1).
- |c_k| grows ~5× (measured 3–10×).
- The residual stays flat because the amplitude follows the transport by linear response.

## (c) Onset law and frontier
- **Frontier:** F·K_d(τ)·τ ≈ 1 gives d* − 1 = ln(τFK_0)/(2g), so the slope is 1/(2g) = 1.0 lag per e-fold (measured 1.01).
- **Per-mode onset:** ln τ_on = [c + 2g_0(d−1) − ln s]/(1 + p_d).
- **Lag coefficient:** ≈ 0.3–0.4, matching the cross-sectional 0.42 once the s–lag collinearity is undone.
- **γ (strength exponent):** 1/(1 + p) ≈ 0.5–0.6 for an absolute amplitude threshold, ≈ 0 for a fractional one. The causal 0.29 measures the share of the mode arriving through a freshly born two-factor eigen-direction.

## (d) ε: rescale vs shift
- **Rescale:** every slow variable is O(1) at the late start, so ε survives only in τ_0 ∝ ln(1/ε). The flow is autonomous in τ/τ_0, which gives a rescale.
- **Shift:** this needs a factor that is still ε-sized at τ_0, i.e. new write/read pairs. That fits tied TinyStories' cross-word gain (new embedding/readout directions).
- **The minimal model has no new pairs,** since its 3 patterns are all built at lags 1–3. Hence a rescale.

## (e) Competition
Three channels:
1. shared alignments (a shared read R_3);
2. eigenvalue steering (the strongest unsaturated mode sets g, θ);
3. capacity (15 dims for 24 demands).

Cooperation also exists: every underfit mode pushes g the same way.

## (f) The time-localised collective components are spectral EVENTS of the transport, not loss saddles
- **Where they sit.** PC2's bump (centred 10^4.5–4.6, ~0.4 dex wide) coincides with the modulus crossing and phase collapse of the top two pairs; the earlier collisions (5–9k) create the oscillators.
- **What they are: exceptional-point events.** These are eigenvalue collisions or near-collisions of the non-normal M̄_sub. Near an exceptional point (EP) the eigenvectors rotate at a rate ∝ |δ|^{−1/2} while the drift δ(τ) stays smooth. That localises the displacement in ln t with a square-root profile: decelerating, with curvature ≥ 0. It is not an exponential escape.
- **The quantum is "one Prony term".** Each event adds a distinct phase, i.e. one more resolvable lag.
- **Exception: the few-modes run.** There each strong mode is fit by a new direction starting from small alignments, which is a genuine two-factor escape (acceleration ratio 0.11).

## Tests (minimal model, zero-fit forecasts)
1. **Eq. (A):** Σ_k (d_k−1)ρ_k a_{k,i} vs d ln|μ_i|/dτ. Forecast: slope 1, R² > 0.8 on the top two pairs.
2. **Mobility exponent:** forecast p_d = 2α_i(d−1), i.e. p_4 ≈ 0.4, p_6 ≈ 0.7, p_8 ≈ 1.0, and 0 at lag 1.
3. **Transport surgery:** at 20k, rescale M̄_sub by e^{±0.1}, with ℓ_1 and μ_1 fixed.
   - Lag-8 K jumps ×≈4.
   - Lag-8 onset advances ≈2× (delays for the opposite sign).
   - Lags ≤3 are unchanged.
4. **EP test:**
   - PC2 has ≥50% of its norm in the eigenframe-rotation generators of the colliding pairs.
   - The velocity along PC2 goes as |δ|^{−1/2}δ̇.
   - Margin ratio ≈ 0.5–1, vs ≈ e^{−L/2} in the few-modes run.
5. **ε shift by construction:** V=8, with late-lag modes on Walsh patterns unused by lags 1–3. Those modes should shift; the old-pattern modes should rescale. At χ=32, usage at lags 7–8 → 1.0.
6. **Competition:** V=8 with disjoint patterns per lag. Doubling s_44 should delay the other lag-7/8 modes by ≤15% (vs 2× at V=4).
