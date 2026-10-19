# Fable derivation v1 (2026-10-19): reduced dynamics of one weak mode at saturated rank
(Written before the "Tucker, not word-boundary" framing correction; the math is generic: write at position s, transport d = t − s steps, read at t. A revised v2 follows.)

## 0. Exact reduction
- **Logits.** f_t = B T_{x_t} ⋯ T_{x_1} h_0, with T_x = A ×_2 [1, e(x)] (χ×χ). The normalisation cancels against the carried log-norm, so this is exactly multilinear.
- **Core gradient.** With residual ρ_t = p_t − y_t:

  ∂L/∂A = (1/T) Σ_t Σ_{s≤t} v_{s−1} ⊗ ℓ_{x_s} ⊗ (T_{x_{s+1}}⋯T_{x_t})ᵀ Bᵀ ρ_t,

  i.e. forward state at s ⊗ leaf ⊗ residual back-propagated d = t − s steps.
- **A mode k:**
  - write direction u with amplitude w_k·φ_k(source);
  - carried with relative gain γ_k ≈ e^{−g d} (g = Lyapunov gap);
  - read with amplitude r_k into the logit pattern ψ_k;
  - logit amplitude a_k = r_k γ_k w_k.
- **Loss along the mode.** Second order in δf: L_k(a) = −s_k a + ½ F_k a², with
  - s_k = E[φ_k ψ_kᵀ(y − p)];
  - F_k = E[φ_k² ψ_kᵀ(diag p − ppᵀ)ψ_k].
- **Choice of φ_k, ψ_k.** Take the singular vectors of the residual correlation C = E[(y−p) ⊗ φ] in the Fisher-whitened metric. Then F = 1, the target is a* = s, and the loss available is s²/2 nats per byte.
- **Zipf from frequency.** s_k ∝ sqrt(p(context)) × correlation, so rare source types are weak modes. This matches "learned in word-frequency order".

## 1. Flow on the factors (a = Π z_m, ż_m = η (a/z_m)(s − a))
(a) **One small factor** (the others O(1), product c): exponential relaxation at rate ηc², independent of s and of the seed. This is kernel-fast. The readout B and the memory length l are of this type. 250 steps at η 0.02 gives c² ≈ 0.2.

(b) **Two small factors** (write w and read r; γ slaved). w² − r² is conserved (the per-bond charge). Balanced, a = γz²:
- a(t) = a* / (1 + (a*/a(0) − 1) e^{−λ t}), with λ_k = 2 η N_eff γ_k s_k (× O(1) norms of the factors already present);
- t_½ = log(1/seed)/λ, seed = a(0)/a*;
- width t_90 − t_10 = 4.4/λ ≈ t_½.

N_eff is the number of window positions whose occurrences add coherently: tied ≈ the number of occurrences per window; untied = 1.

(c) **D ≥ 3 small factors:** t ≈ a0^{−(D−2)/D} / (η s (D−2)). This is a power law in the seed, not a log. The observed log(1/ε) clocks imply 2-factor escapes.

**Why the amplitudes are slow but invisible to the kernel.** At seed size the NTK eigenvalue of a 2-factor mode is ≈ η(r² + w²)γ², i.e. tiny. Its growth comes from the coupling term, which no linearisation captures. That fits "the cross-word gain is never kernel-like", while reset and priming become case-(a) relaxations once established.

## 2. Seed: ε shift versus rescale
- **Endogenous seed (shift).** At saturated rank a(0) is a product of generic overlaps of existing O(1) structure, each ~χ^{−1/2}. So seed ~ 1e-2 and log(1/seed) ≈ 4, independent of ε. Then t_k(ε) = T_sat(ε) + log(1/seed)/λ_k, an absolute shift.
- **ε-seeded (rescale).** If seed ∝ ε^p, the offset is ∝ t_k, which is a rescale.
- **Non-local gain:** endogenous seed, so a shift in both chains.
- **Untied memory and reset:** the exact per-bond charge pins unused bond directions at ε, giving rescale. In the tied chain the leak lifts them endogenously, giving shift.
- **Prediction:** the shift collapsing the non-local gain equals ΔT_sat = 3.6k·ln(ε0/ε) ≈ 4.3k steps tied (0.1→0.03), 7.1k untied.
- **Tied/untied time ratio = N_eff(mode).** About 1.6 at the first escape and ≈ 7–11 for late modes; observed: untied at 400k ≈ tied at 58k, a ratio of ≈ 7. On planted data this ratio should equal the number of occurrences per window and be independent of ε.

## 3. Lag spectrum → l vs log t
- **Learned range.** With s(d) ∝ e^{−κ_s d} and γ(d) = e^{−g d}: log t(d) = β d + const, with β = κ_s + g. So d_max(t) = log(t/t0)/β.
- **Memory is slaved.** A mode is realisable only if γ(d) ≥ a*/(w_max r_max), which gives l = d_max/Λ with Λ = log(w r/a*). Hence dl/d log t = 1/(Λβ).
- **Fit to the data.** The measured 0.52 bytes per e-fold gives Λβ = 1.9. Priming reaches d ≈ 7 at l ≈ 3.8, so Λ ≈ 2, β ≈ 0.95 and κ_s ≈ 0.5.
- **Prediction:** l vs log t steepens by ≈ 30% over the run.
- **Aggregate.** G_∞ − G(t) ∝ t^{−κ/β}. Each mode is a sigmoid of width ≈ t_k. A t50/t90 of 32k/154k means the spectrum spans ≥ a decade.
- **Size of the modes.** λ ~ 1e-4 to 1e-5 per step gives s ~ 1e-3 to 1e-2 and ΔL_k ~ 1e-6 to 1e-4 nats, so the late gain is thousands of individually invisible modes.

## 4. Nudge and clamp
- **Nudge:** raising l raises γ for directions nobody writes or reads, so a stays seed-sized. Those carried, unread directions add noise and are contracted at the kernel rate, so they are erased.
- **Clamp:** removes both small factors. B relaxes quickly; after release, growth resumes from where it stopped, so the gap persists as a time shift.

## 5. Tests
**Planted language:**
- **Generator.** Blocks of key k ∈ K_d, then d−1 iid filler bytes, then target y with P(y|k) = |Y|⁻¹(1 + Σ_j s_j φ_j(k) ψ_j(y)), using Walsh patterns and disjoint alphabets per d.
- **Grid.** s ∈ {0.3, 0.1, 0.03, 0.01}; d ∈ {2, 4, 6, 8}; ε ∈ {0.1, 0.03, 0.01}; tied and untied.
- **Measurement.** a_dj(t) by projecting the model's log-odds on ψ_jφ_j; γ_d(t) from the state.
- **Predictions:**
  1. d log a/dt = 2ηN_eff γ_d(t) s_j at small a, with no free parameter;
  2. t_½ ratios = s ratios;
  3. ε shifts are equal for all modes (endogenous) or ∝ 1/s (ε-seeded);
  4. the tied/untied rate ratio = blocks per window;
  5. l = d_max/Λ.

**TinyStories:**
- **Strengths from data.** M_c[y,w1] = sqrt(P(w1|c))(p_t(y|c,w1) − p_t(y|c))/sqrt(p_t(y|c)); its singular values are s_k, and Σ s_k²/2 should ≈ 0.27 nats.
- **Switch-on.** Order should follow γ_k s_k, and t_k ∝ p(w1)^{−1/2} across names.
- **Intervention.** Duplicating a pair gives s × √2, so (t_k − T_sat) × 0.71.

## 6. Where it breaks
- **Λ:** if a*/(wr) measured on the model doesn't give Λβ ≈ 1.9, the account fails.
- **Competition:** the unit-norm state is shared, so modes compete in a zero-sum way. The flow is then replicator-like, and the signature is modes losing amplitude when others switch on.
- **N_eff < 1:** a sign of H-conflict.
- **Exact zero seeds** from symmetry would cap modes forever.
- **Alternative:** a competitive valley in which the slow coordinate is the allocation of state norm. It would show no log(1/seed) dependence and no mode-specific response to duplication.
