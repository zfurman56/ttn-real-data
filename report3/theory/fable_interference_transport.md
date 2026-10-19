# Interference-limited transport (Fable, 2026-10-19). Revises fable_transport_front.md.
**Kept:** the Prony reduction (a^lin vs β: corr 0.9992, slope 1.0007).
**Dropped:** Eq. (A) as the drive of the transport, and section (f), the exceptional-point events.

## (a) Corrected transport equation
- **Expansion.** Write M_x = M̄ + D_x. Expanding v_t gives:
  - the linear term → a_k^lin;
  - second-order terms → coefficients c_m on PRODUCT features Φ_m = φ_k(x_s)φ_k'(x_s')ψ(y), with s ≠ s'.

  The Bayes logit is linear in single-position features, so every c_m is pure error.
- **Loss.** L − L* ≈ ½Σ_k w_k(a_k − s_k)² + ½Σ_m w_m c_m².
- **Transport factors.** a_k ∝ μ^{d_k−1} and c_m ∝ μ^{d_m−1}.
- **(B):** d ln|μ_i|/dτ = Re μ_i^{−2}[Σ_k (d_k−1)ρ_k a_{k,i} − Σ_m (d_m−1) w_m c_{m,i}²] = P_i − I_i, with I_i ≥ 0.
- **In measurable terms:** I ≈ w̄⟨d_m−1⟩ S/|μ|², where S = E_π[(f − f^lin)²] is the spurious-logit energy.
- **Measured:** P ≈ 7× net and I ≈ 6× net (pair 3/4). Pair 1/2 is fully cancelled.

## (b) Adiabatic slaving to a constrained optimum
- **The optimum.** With the alignments ω fixed, the transport g has a stationary point g*(ω) where reward = interference: Σ_k (d_k−1)w_k(s_k−a_k)a_k = Σ_m (d_m−1)w_m c_m².
- **Two very different mobilities.**
  - The transport mobility is O(1), so τ_g ~ 1–10.
  - A long-lag alignment's mobility is ∝ e^{−2g(d−1)} ≪ 1, so the alignments move on scale τ.
- **So the transport is slaved:** g = g*(ω(τ)) + O(τ_g/τ), and the net drive is P − I = ġ*/K_g ∝ 1/τ.
- **Forecast:** 1 − net/P rises to ≈ 0.95 by 10⁵ steps.
- **Not derived:** the direction of g*'s drift is observed; its rate α ≈ 0.07–0.3 is fitted.
- **What it explains:** why a frozen background gives no growth, and why freezing B/h0 changes nothing.

## (c) Frontier and mobility
- **Same form:** K ∝ e^{−2g(d−1)}, frontier slope 1/(2g*(τ)), p_d = 2α(d−1).
- **Changes:**
  - the frontier slope should RISE as |μ| grows: at 10⁵ it should be 1.5–2× its value at 10⁴;
  - the 0.75 usage floor is the interference floor, not a count of Prony terms;
  - no exceptional points are needed.

## (d) Onset law and strength dependence
- **Kept:** ln τ_on = [c + 2g_0(d−1) − ln s]/(1+p_d).
- **The weak causal γ** (doubling s → 1.22×): τ_on is mostly set by the shared g*, and one mode shifts g* only by its share (~1/N_d).
- **Forecast:** with few modes, γ_causal → 0.5–0.6.

## (e) ε
Every slow variable is O(1) at the late start, so the flow is autonomous in τ/τ_0, which gives a rescale. A shift needs an ε-sized new read/write pair.

## (f) Zero-fit tests
1. **Additive architecture** (v_t = v_{t−1}A_0 + emb_{x_t}W; c_m ≡ 0).
   - Eq. (A) holds (slope 1, R² > 0.8).
   - The transport grows 5–7× faster.
   - Usage at lags 7–8 → 1.0.
   - The frontier slope is still 1/(2g).
2. **Freeze the interference channel:** from 20k, continue with the planted-only gradient Σ G_kt ∇a_k^lin.
   - |μ_3,4| growth ×5–7.
   - S grows; lags 7–8 are fully used in about 1/7 of the remaining τ.
   - The true loss RISES.
3. **Reweight the interference by (1+λ'):**
   - λ' = +0.2 stalls the frontier;
   - λ' = −0.2 doubles the transport rate.
   - This is the sharpest test of "a difference of two large terms".
4. **Slaving:** at 20k, train A_0 only. g relaxes to g* within τ ≈ 10–100, then stops (< 5% of the natural drift per decade). Also, 1 − net/P ∝ τ^{−1} over 10⁴–10⁵.

## Honest accounting
- **Derived:** the sign and lag weighting of the interference, the near-cancellation as τ_g/τ, the γ_causal mechanism, and the 0.75 floor.
- **Fitted:** α, c, FK_0 and w̄.
- **Unexplained:** the direction and rate of g*'s drift from first principles, and the 13–22% residual in the gradient identity.
