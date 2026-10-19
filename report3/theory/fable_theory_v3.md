# Theory v3 (Fable, 2026-10-19): damped two-factor channels on a slaved background
**Stance.** The quantised objects of the toy and the planted run (a write/read pair escaping through a carrier) are the same objects on TinyStories, only ~1000× more numerous, weaker and damped. Each channel is quantised; the parameters are not. The sum of ~1000 staggered logistics with seed-set widths is smooth to ~1/sqrt(n·w) ≈ 6% per dex.

## (a) State and equations (τ = ηt, balanced gauge)
**Per channel k:**
- write direction u_k in the bulk of A, carried d_k steps to v_k, and read along ρ_k⊗v_k in B;
- amplitudes a_k and b_k, with f_k = c_k a_k b_k;
- conserved charge Q_k = a_k²/n_A − b_k²/n_B.

**Shared, slaved background:**
- **Carrier:** c_k(t) = ‖J_{d_k} u_k‖.
- **Read contraction:** μ_r = the read-direction Fisher curvature E_c[(v_k·h_c)² ρ_kᵀF_cρ_k]. The measured μ_off splits into 55–75% read dealignment and 25–45% transport relaxation.
- **Write contraction:** μ_w ≈ 0 (3e-6 measured).
- **Drive:** s_k^res = ρ_kᵀ C_{d_k}(t) u_k / sqrt(n_u), taken from the CURRENT residual.
- **Coherent positions:** n_eff = T+1−d tied, 1 untied.

**Equations:**

    ȧ_k = n_A [ g_k b_k − μ_w a_k − Φ_k c_k² a_k b_k² ]
    ḃ_k = n_B [ g_k a_k − μ_r b_k − Φ_k c_k² a_k² b_k ],   g_k = n_eff,k c_k(t) s_k^res(t)
    m_c(t) = m_c(t0) + Σ_k R_ck f_k(t)        (per-context margin)

**Closures:**
- the charges co-move: c_m² = c_m(t0)² + κ_m Σ(a_k² − a_k(t0)²);
- the annealed gap is measured;
- s^res falls as overlapping channels saturate;
- μ_r(t) is the current read Fisher curvature (2.5e-4 → 1.0e-4 over 12k → 80k, ~t^-0.46).

**Growth rate:** λ_+ = −(μ_r+μ_w)/2 + sqrt((μ_r−μ_w)²/4 + g²).
- Overdamped read: λ ≈ g²/μ_r − μ_w.
- Escape threshold: g² > μ_r μ_w.

## (b) Quantisation
Quantised at the channel level. Escapes are invisible in parameters because each is a rank-one perturbation (~1/30 of the bulk singular values) spread over the bond space, and ~1000 of them overlap per dex.

The alternative is a smooth valley: one slow coordinate, with per-context steps being softmax crossings of a margin that moves linearly in log t.

**Discriminator: the margin test.**
- Escape: |ṁ(t_c/2)|/|ṁ(t_c)| ≈ e^{−L/2} ≈ 1/50 (L ≈ 8), with d ln|ṁ|/dt constant before onset.
- Smooth crossing: ratio ≥ 1/2.
- If the result is smooth, v3 collapses to its linearisation: critically damped channels drifting, with one valley coordinate plus the background.

## (c) Consequences
1. **Widths.** The 10–90% width is log10[(1+2.2/L)/(1−2.2/L)] dex, independent of the drive: 0.33/0.245/0.16 dex for L = 6/8/12. The measured 0.21–0.27 dex gives L ≈ 7.5–9.5.
   - Widths should be independent of seed and ε (seed 1: ✓).
   - Seed jitter of 0.21 dex means seeds differ ~50× between inits while the amplitudes agree (✓).
2. **Memory.** The overdamped rate is λ_d ∝ g_d² ∝ e^{−2(g_c+κ_res)d}, so dl/d ln t = 1/(2(g_c+κ_res)).
   - The measured 0.52 bytes per e-fold needs g_c+κ_res ≈ 1.0; E8's absolute-exponent reading gives 0.9–1.3 (✓).
   - The doubled exponent is the new ingredient to check.
3. **ε shift vs rescale.**
   - Cross-word channels switch on when c_4(t) crosses the threshold, so their clock shifts with c_4(t).
   - Memory and reset need new carriers. Tied: built once, giving a shift. Untied: ε-scale factors (regime B), giving a rescale.
   - The untied cross-word gain lives in the last 4–5 cores, whose carriers are already built, so it shifts.
4. **Tied/untied ratio** = T+1−d (13 at lag 4, 9 at lag 8).
5. **Threshold.** ρ_c = sqrt(μ_rμ_w)/(n_eff c·0.9025) ≈ 0.037 at 60k, and ∝ t^−0.23.
   - The apparent 0.09 is a transient: the read seed decays before the slow eigenvector takes over.
   - λ ∝ ρ² − μ_w: from λ(0.25), this predicts λ(0.125) = 5.0e-5 (measured 4.4–5.6e-5).
6. **Curvature along the velocity** is a sum over channels; it is not a saddle test. The per-channel direction is.

## (d) Decisive experiments, each with a zero-fit forecast and its falsifier
1. **Margin acceleration.**
   - Forecast: ratio < 1/10 for > 70% of localised units, with a constant log-slope before onset.
   - Falsifier: ratio > 1/5 in the majority.
2. **Planted lr branch.**
   - Forecast: collapse in ηt for lr 0.02 → 0.0025.
   - Falsifier: the shrink weakens monotonically with smaller lr (EoS damping).
3. **μ_r as Fisher curvature** on ρ=0 checkpoints.
   - Forecast: 1.8e-4 → 4e-5, ~t^-0.5, with the same value for channels sharing a read.
   - Falsifier: a > 3× mismatch, or channel-specific values.
4. **ρ ladder at lr 0.005,** with coefficients measured once at ηt 1200.
   - Forecast: ρ = 1/32 stays below 1e-4 through ηt 8000; ρ = 0.0625 turns at ηt ≈ 1000–1200.
   - Falsifier: λ ∝ ρ.
5. **Lags 4 and 8, tied and untied, lr 0.005.**
   - Forecast: tied/untied ratios 13 and 9; λ_8/λ_4 = (c_8/c_4)².
   - Falsifier: a single power of c.
6. **TinyStories channel curvature** along ∇m_c at a unit's onset.
   - Forecast: ≈ −(1–5)e-3 at onset, positive after saturation.
   - Falsifier: ≥ 0 at onset in > 80% of units.
7. **Zero-fit ε shift** from c_4(t).
   - Forecast: ≈ 10k (ε 0.03) and 15k (ε 0.01), tied.
   - Falsifier: a > 2× error.
8. **Prospective channels at t0 = 50k:** rank contexts by λ_c and forecast t_c = t0 + 8/λ_c.
   - Falsifier: Spearman < 0.3.

## Still a guess
- μ_r(t)'s evolution law is measured, not derived.
- The overdamped read on TinyStories.
- Channel ≠ context.
- n_eff on real text.
- EoS renormalisation of μ.
- The ~1000-channel count.
