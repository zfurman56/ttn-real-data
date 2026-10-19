# Fable derivation v2 (2026-10-19): growth law of a weakly driven Tucker direction in a tied/untied MPS
(H-tucker framing: a mode is a singular direction of a parameter-tensor unfolding. This assumes neither word structure nor saturated rank.)

## 1. The data operator that defines s_k
- **Chain and residual.** h_t = N(A(h_{t−1}, ℓ_t)), ℓ_t = [1, e(x_t)], f_t = B h_t·e^{logn_t}, L = (1/T) Σ CE_t, r_t = y_t − softmax(f_t).
- **Transport.** J_{t←τ} = ∂h_t/∂h_τ, the product of normalised, h-projected transfers. Along a sub-leading carried direction j, ||J w_j|| ≈ e^{−g_j d}.
- **Negative gradients:**
  - readout: G^B = E[r_t h_tᵀ];
  - out leg: G^out = E_τ[δ_τ z_τᵀ], with write pattern z_τ = h_{τ−1} ⊗ ℓ_τ and δ_τ = Σ_{d≥0} J_{τ+d←τ}ᵀ Bᵀ r_{τ+d};
  - in and input legs: the same object with the legs permuted.

  This is the MPS analogue of Σ_yx − WΣ_xx. Tied: summed over all occurrences τ. Untied: each A_τ sees its own term with weight 1/T.
- **Lag decomposition.** G^out = Σ_d G_d, with G_d = E[Jᵀ Bᵀ r_{τ+d} z_τᵀ]. The lag-d residual correlation is C_d = E[r_{τ+d} ⊗ z_τ].
- **Strength of a mode.** For a mode with write u (in⊗input), out-leg w, read v = Jw/||Jw||, contraction c_d = ||J w||, and residual direction ρ:
  - s_k = ρᵀ C_d u / sqrt(n_u), with n_u = E[(u·z)²];
  - the drive on the pair is c_d·s_k;
  - s_k is a *partial* correlation: the lag-d structure not predictable from shorter lags or from directions already in place.

## 2. Regime A: the carrier is already established, so two small factors (Saxe, effective depth 2)
**Assumptions:**
- the dominant directions are stationary;
- w is already carried with contraction c_d;
- the mode is small, so its loss is quadratic, ΔL = −s f + (F/2) f²;
- the start is balanced.

**Dynamics.** With f = c_d a b, where a is the out-leg σ along w⊗u and b is the B coefficient along ρ⊗v:
- ȧ = η n_A c_d b (s − F f) and ḃ = η n_B c_d a (s − F f);
- the conserved charge is a²/n_A − b²/n_B;
- with ñ = sqrt(n_A n_B): ḟ = 2 η ñ c_d f (s − F f), so f(t) is a logistic with
  - t_k = ln(s/(F f_0)) / (2 η ñ c_d s), f_0 = c_d a_0 b_0;
  - ONE power of c_d.

**Occurrence weights.** Tied: n is the fraction of positions carrying the pattern. Untied: n/T per tensor.

**Order of magnitude.** A mode finishing at ~1e5 steps needs ñ c_d s ≈ 2.5e-3. That is a rare (~1%) pattern at lag 4, or a 10% pattern with s ≈ 0.1.

## 2b. Regime B: the carrier must be grown
If w is not carried, the d steps need their own new direction(s). Tied: a near-eigenvector of the byte-independent transfer M_0. Then L_eff = 2 + (number of missing factors), and for L > 2:
- t = ε^{−(L−2)} / ((L−2) η ñ s), a power law in the seed;
- the lag enters through the exponent;
- this is the TTN theory's SEQUENTIAL DEPENDENCY: a lag-d mode is exponentially faster once shorter-lag modes have built the carrier.

## 3. Seeds: ε shift versus rescale
1. **Init seed** f_0 ∝ ε²: t_k = t_k^0 + ln(1/ε)/(η ñ c_d s_k). The offset is mode-specific, so aggregates RESCALE (as in the early cascade).
2. **Endogenous reorientation of already O(1) directions:** the seed is O(1) and independent of ε. The clock starts when the parent finishes, with the SAME delay Δ(ε) for all children, so there is an ABSOLUTE SHIFT, tied and untied alike.
3. **Tied-core leak:** rank-raising directions get ε-independent seeds when tied (shift), but keep ε seeds when untied (rescale).
4. **SGD-noise seed:** ε-independent, giving a shift in both chains. Distinguished by a batch-size dependence at fixed ηt.

Mapping: non-local gain = reorientation, so a shift in both chains. Memory and reset = rank-raising transfer structure, so a shift when tied and a rescale when untied.

## 4. Spectrum falling with lag
- **Memory slope.** With s(d) = s_0 e^{−κ_res d} and carrier contraction e^{−g_c d}, regime A gives dl/d ln t = 1/(κ_res + g_c).
- **The gap.** The measured 0.52 bytes per e-fold implies κ_res + g_c ≈ 1.9. The naive raw values give 0.8.
- **What must be true instead:**
  - (i) κ_res ≈ 1.6: the partial lag correlation decays faster than the raw MI, which is measurable from data; or
  - (ii) regime B: power-law ε-seeded escapes, with the untied memory curve rescaling by (ε1/ε2)^{L−2} (0.1→0.03: ×3.3 for L = 3, ×11 for L = 4). A rescale of ≤ 2 favours regime A.
- **Aggregate.** G_∞ − G(t) ∝ t^{−α}, with α = κ·dl/dln t ≈ 0.26. That implies 84% at 154k given 50% at 32k (measured: 90%), and G_∞ ≈ 0.45 bits/byte. The loss deficit should be L_∞ + C t^{−α} with the same α.
- **Tied/untied.** n_eff = ñ_tied/ñ_untied, i.e. the coherent fraction of the per-position drives. The ln(1/ε) slope ratio of 1.6 implies n_eff ≈ 1.6, which would mean H-conflict as a number. Measure it directly: n_eff = ||Σ_τ P_k g_τ||² / Σ_τ ||P_k g_τ||².
  - NOTE: v1 estimated N_eff ≈ 7 from the matched-loss comparison (untied 400k ≈ tied 58k). The two estimates disagree; the direct measurement decides.

## 5. Why the readout and l are fast
- **Readout.** Given an established write, the readout relaxes at rate η n_B F c_d² a² = ηλ_B. λ_B ≈ 0.2 gives the 250-step relaxation seen in the clamp.
- **Memory length.** g belongs to the top-2 singular directions of M, which are high-curvature, so a nudge decays in ~4k steps. Memory with no write/read pair is useless and only adds variance.
- **Kernel-invisibility.** For a reorientation mode, a and b co-grow, so the function change is second order and a frozen kernel cannot see it. Reset and priming become kernel-like late because their write side is done.

## 6. What to measure
**Planted process (generic):**
- **Generator.** iid uniform bytes over V (16–32) with planted rank-1 lag correlations P(x_t = j | x_{t−d_k} = i) = (1/V)(1 + s_k φ_k(i) ψ_k(j)). The patterns are ±1, balanced and orthogonal, with Σ s_k ≤ 1 and distinct lags.
- **Exact data operator.** C_d = (s_k/V) ψ_k φ_kᵀ at d_k, and MI_k ≈ s_k²/2.

Predictions:
- (a) At fixed d, t_k is linear in 1/s_k, with slope ln(1/seed)/(2ηñc_d).
- (b) At fixed s, ln t_k vs d has slope g_c (regime A), or t_k ∝ ε^{−(d+const)} (regime B).
- (c) **Dependency control:** lag 4 alone vs lag 4 plus lags 1–3 planted. Regime B predicts an exponential-in-ln(1/ε) speed-up when the carrier is present.
- (d) The mode's direction on A_(3) and the B tail switch on together, logistically, at t_k.
- (e) The tied/untied ratio of ln(1/ε) slopes = n_eff. Reorientation modes have zero ln(1/ε) slope; test by planting a second mode that shares φ after the first is learned.

**TinyStories:**
- **Data side.** s(d) = the top singular value of E[(e_{y_{τ+d}} − p^{(<d)}) ⊗ onehot(x_τ)], where p^{(<d)} is a model using only lags < d. κ_res + g_c (the carrier's Lyapunov exponent, not the gap) must ≈ 1.9.
- **Model side.** For each Tucker direction, fit the logistic growth of σ_k(t) in the min-norm gauge and regress its rate on w_kᵀ G^out u_k at onset. The prediction is a slope of 1, i.e. rate = 2ηñc_d s_k.

## 7. Where it most likely breaks
1. If κ_res ≈ κ and the untied memory rescales by ≤ 2×, neither regime works, which points to Fisher-term or interference effects (H-valley). Test: the alignment of the top singular directions of G^out across a doubling must be > 0.9.
2. If the direct n_eff is ≫ 1.6, the untied slowness is a seed effect, not conflict.
3. If planted modes learn at ε-independent times with no parent, the seeds are SGD noise (batch-size test).
4. If amplitudes drift linearly rather than logistically while the Gramian rotates, it is a valley. Rewrite the model in the rotating frame of the drive's singular vectors.
