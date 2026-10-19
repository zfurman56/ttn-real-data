I would prioritize tests of **whether the two-factor reduction actually closes**. Logistic-looking spectra alone cannot establish that. The Saxe solution requires conditions on alignment, balance, and mode coupling; those conditions are substantive hypotheses here. [Saxe et al.](https://www.saxelab.org/assets/papers/Saxe2014.pdf)

The alternatives also overlap: cancellation can make a Tucker mode weakly driven, and SGD noise can seed a subsequently deterministic logistic. H-valley is presently a flexible null, not a quantitative theory. Below, “alternative prediction” therefore means a distinguishing signature, not necessarily an exclusive explanation.

Costs are rough **total A10 minutes**, excluding compilation and checkpoint generation: 100k ordinary steps ≈ 4.8 minutes. Derivative-heavy measurements need benchmarking.

1. **Audit the local loss polynomial, then predict a released trajectory.**

   **Do:** Around several late checkpoints, identify candidate write/read pairs and vary their signed amplitudes independently. Evaluate a two-dimensional loss surface, mixed derivatives, and gradients into the complementary parameters. Include embedding perturbations. First validate the calculation by exact enumeration on a tiny model.

   **Prediction:** An isolated regime-A pair has
   \[
   L(a,b)=L_0-scab+\tfrac12Fc^2a^2b^2.
   \]
   At \(a=b=0\), its Hessian has off-diagonal entries \(-sc\), and the unstable amplitude growth rate is \(\eta\tilde ncs=\lambda/2\). Estimate coefficients from these measurements, then predict 20–50k steps without trajectory fitting.

   **Alternatives:** Linear terms indicate existing read/write paths; third-order leading terms support extra missing factors. Large complementary gradients or rotating couplings favor valley/competition dynamics. Context-resolved coefficients expose conflict. Exact expectation removes noise from this test.

   **Cost:** CPU-only tiny version; approximately 5–15 GPU-min for checkpoint audits and releases.

2. **Change balance while preserving the represented function.**

   **Do:** In an isolated planted channel, apply \(a\mapsto qa,\ b\mapsto b/q\), including strongly unbalanced cases. Preserve \(f=cab\), the carrier, and other channels.

   **Prediction:** With equal mobilities absorbed into \(\eta\), \(Q=a^2-b^2\) is conserved and
   \[
   \dot f=\eta c\sqrt{c^2Q^2+4f^2}(s-Ff).
   \]
   Thus identical initial functions have quantitatively different speeds. Zeroing just one factor gives immediate deterministic regrowth when its partner remains nonzero.

   **Alternatives:** A function-only valley model misses this dependence; parameter-space valley models must reproduce the equation to survive. Competition produces departures tied to other channels. Regrowth without stochastic gradients rules out noise being necessary for that intervention; conflict enters through measured \(s\).

   **Cost:** Six 50k-step branches ≈ 14 GPU-min.

3. **Vary readout mobility independently of core mobility.**

   **Do:** Multiply only the readout learning rate by \(q\in\{1/4,1,4,16\}\). Measure relaxation in the candidate mode specifically. Use sufficiently small steps and rebalance planted pairs for each mobility ratio.

   **Prediction:** Regime A gives \(\lambda(q)=\sqrt q\,\lambda(1)\). For unrebalanced real checkpoints, integrate the unequal-mobility two-factor equations instead.

   **Alternatives:** An adiabatically eliminated readout predicts that increasing its speed eventually stops accelerating the slow core trajectory. Competition may redistribute learning across modes. Full-gradient branches separate mobility effects from changed SGD noise; context cancellation alone does not imply the square-root law.

   **Cost:** Four 100k-step branches ≈ 19 GPU-min.

   This directly probes the tension between “readout is fast” and “two small factors co-grow”; aggregate readout relaxation does not resolve it.

4. **Manipulate carrier transmission independently of lag and data.**

   **Do:** Build an isolated planted channel with a fixed intervening transfer. Change its total transmission \(c\), keeping the data correlation, Fisher curvature, and initial functional amplitude fixed through balanced compensation of write/read amplitudes.

   **Prediction:** \(\lambda\propto c\), so matched-fraction learning times scale as \(c^{-1}\). This tests the claimed **one power of contraction** directly.

   **Alternatives:** A fixed-write, readout-only relaxation scales as \(c^2\). Carrier learning introduces additional seed dependence. Competition/conflict should disappear in the isolated channel; persistent discrepancies then implicate the reduction or transport definition rather than those explanations.

   **Cost:** Six 50k-step branches ≈ 14 GPU-min.

5. **Create controlled collisions between two modes.**

   **Do:** Hold marginal strengths and seeds fixed while varying feature overlap and shared carrier usage. Compare orthogonal channels, overlapping channels, and a capacity bottleneck. Measure the cross-Fisher coefficient \(F_{12}\).

   **Prediction:** Independent logistic growth requires negligible coupling. A minimal coupled extension predicts
   \[
   \dot f_i=2\eta\tilde n_i c_i f_i
   \left(s_i-\sum_jF_{ij}f_j\right).
   \]
   All coefficients must be measured before observing the trajectories.

   **Alternatives:** Competition predicts suppression, replacement, or learning-order dependence. Conflict predicts effects associated with signed context drives. Valley dynamics requires additional coordinates if this coupled equation fails. Noise should primarily broaden onset distributions, tested with deterministic controls.

   **Cost:** Six 100k-step branches ≈ 29 GPU-min.

6. **Separate weak signal, cancellation, and noise experimentally.**

   **Do:** Construct two context populations with equal-magnitude opposing drives into one channel. Sweep their mixture \(p\). Compare exact expected gradients with stochastic updates, then independently add controlled zero-mean gradient noise.

   **Prediction:** The deterministic effective strength is \(s_{\rm eff}=(2p-1)s\), giving \(\lambda\propto|2p-1|\) for the correctly oriented mode. At \(p=1/2\), positive \(f\) decays algebraically under the two-factor model.

   **Alternatives:** H-conflict predicts the slowdown from cancellation despite large individual drives. Noise seeding predicts onset distributions sensitive to noise covariance at fixed mean gradient. Competition predicts dependence on other occupied modes. Unexplained deterministic drift points toward missing valley coordinates.

   This establishes whether conflict is a source of small \(s\), rather than treating it as automatically incompatible with Tucker dynamics.

   **Cost:** CPU-only exact toy; approximately 30 GPU-min for replicated native-size branches.

7. **Test whether the proposed reduced state forgets its history.**

   **Do:** Produce checkpoints through different curricula, then match the proposed sufficient statistics: amplitudes, balance charges, carriers, strengths, mobilities, and Fisher matrix. Preserve differences in embedding/complementary geometry. Switch both to the same fixed corpus and deterministic updates.

   **Prediction:** A closed reduced model predicts the same subsequent modal trajectories within matching uncertainty.

   **Alternatives:** Reproducible divergence identifies omitted state. Dependence on competitor occupancy supports competition; dependence on unrecorded context gradients supports conflict; geometry-dependent divergence supports H-valley. Deterministic continuation excludes fresh SGD noise as the cause.

   **Cost:** Approximately 20–40 GPU-min, plus matching diagnostics.

**Corrections and confounds in the existing plan:**

- **The displayed gradient needs repair first.** With logits \(Bh\,e^{\log n}\), the readout gradient includes the scale factor, and core derivatives include scale-path derivatives. Transport through normalized \(h\) alone is insufficient.
- **I1’s delay is off by two:** shrinking *both* factors by \(\alpha\) shrinks \(f_0\) by \(\alpha^2\), giving \(2\ln(1/\alpha)/\lambda\). Shrinking the product by \(\alpha\) gives the stated delay.
- **I8 should fit the product:** balanced factor amplitudes follow square roots of a logistic. Moreover, \(w^\top G^{out}u\) measures an amplitude derivative, not \(\lambda\); regressing against it is not the claimed independent rate test.
- **I2–I4:** random perturbations generally have nonzero target overlap. Exact zero is absorbing only if *every relevant update* preserves the subspace; one zero factor with a nonzero partner usually regrows.
- **The planted generator needs a joint specification.** Multiple conditional statements do not define independent lag correlations. Use an explicit normalized transition kernel and compute its stationary correlations; distinguish joint covariance, conditional deviation, and whitened strength.
- **Gauge surgery changes optimization geometry.** Euclidean SGD is not invariant under general GL reparameterization. Transform the optimizer metric when testing coordinate invariance; retain ordinary SGD when deliberately testing balance dependence.
- The proposed \(n_{\rm eff}\) coherence ratio is not automatically a tied/untied learning-rate ratio.

Still untested are effective factor count, occurrence-weight normalization, stationarity of \(s,c,F\), and whether instantaneous Tucker directions form persistent dynamical coordinates. Most importantly, identifying a learned dependency frontier with \(l=1/g\) needs a separate derivation. Neither logarithmic frontier growth nor independent logistic modes alone predicts reset, priming, memory, or a shared aggregate exponent.

**My strongest choice is experiment 1:** independently measure the local polynomial and predict released native-model trajectories. Success would supply the missing mechanistic link; systematic extra terms or coupling would show precisely why the current reduction fails.
