**My best bet is an evolving, poorly conditioned system-identification problem:** GD struggles to change late-lag responses without disturbing responses already learned. Shared Krylov directions both attenuate signals and couple different lags. Learning gradually improves those directions.

That is a hypothesis, not an established mechanism. The evidence supports it more strongly than isolated escapes or interference-limited transport, but does not yet distinguish simple attenuation from near-linear dependence between response gradients.

One qualification matters: [the additive implementation](/home/ubuntu/work/ttn-real-data/report3/minimal.py:186) trains on **all prefix lengths**. Although the full-history Bayes logits are additive, marginalising missing history generally produces nonadditive shorter-prefix logits. Its larger loss gap can therefore include approximation error. Repeat the comparison using only full eight-token contexts and measure each architecture’s attainable floor before interpreting the gap as optimization speed.

The literature supplies useful precedents, not a ready-made answer. [Li et al.](https://arxiv.org/abs/2009.07799) establish memory-related optimization plateaus in linear RNNs. [Hardt–Ma–Recht](https://jmlr.org/papers/v19/16-465.html) obtain guarantees under specific parametrization and system assumptions, not for arbitrary matrix GD. [Bordelon et al.](https://arxiv.org/abs/2503.18754) demonstrate successful low-dimensional dynamical closures for simple temporal targets; their single-integrator mechanism does not establish your many-mode logarithmic regime.

**The reduced theory I would pursue**

Retain the shared realization
\[
H_d=R^\top A^{d-1}W,
\]
but retain its **optimizer metric**, too. Accurate amplitudes do not imply accurate gradients or learning dynamics.

Stack the impulse-response coefficients into \(h\). Locally,
\[
L-L_*\simeq\tfrac12(h-h_*)^\top F(h-h_*),\qquad
\dot h=-K F(h-h_*),\quad K=J_\theta J_\theta^\top .
\]
Here \(F\) is the actual population softmax curvature, including correlations between features. For the multiplicative model, omitted features must be included until the gradient prediction closes.

The crucial quantities are the eigenvalues and residual projections of
\[
Q=F^{1/2}KF^{1/2},
\]
not \(K_{dd}\) or \(|\mu|\) alone. Large individual gradients can provide almost no ability to change one response independently.

A particularly useful diagnostic is
\[
K_{\rm conditional}
=K_{LL}-K_{LE}K_{EE}^{+}K_{EL},
\]
where \(E\) denotes established responses and \(L\) late responses. This measures mobility while preserving established outputs. It governs an eliminated fast subsystem only **if that timescale separation is demonstrated**.

The proposed closure evolves \(A,W,R\), with the metric induced by the original parameters. Replaying measured \(K(t)\) is a diagnostic, not a predictive theory.

**Quantitative implications—and existing tensions**

- With an effective rate \(\lambda_d=C e^{-\beta(d-1)}\), fractional learning occurs at \(\lambda_dt\sim1\), giving frontier speed \(1/\beta\). Setting \(\beta=2g=1\) gives **1 lag/e-fold**, and an adjacent-lag clock ratio **\(e\simeq2.72\)**. Across seven lag increments, the ratio is **\(e^7\simeq1100\)**. These are conditional predictions, not consequences of the Prony fit alone.

- Your growing mobility makes the old frontier agreement less secure. If \(\lambda_d\propto t^{p_d}\), onset depends on \(\int\lambda_d\,dt\), not instantaneous mobility. With spatial decay \(2g\simeq1\), the leading frontier estimate becomes approximately \((1+p_d)/(2g)\): **about 1.7 at lag 8**, before prefactor corrections, versus 1.01 measured. Therefore raw \(K_{dd}\) cannot simply be identified with the learning rate. This is a sharp reason to measure coupled, conditional rates.

- The mobility slope \(0.10\) implies an effective attenuation drift \(\alpha_{\rm eff}\simeq0.05\), versus measured \(0.07\). That is a fitted discrepancy for the geometry to explain, not a successful numerical prediction.

- Fixed linear response predicts **strength-independent fractional onset**. The causal exponent \(\ln1.22/\ln2=0.287\), and the neighbour’s twofold delay, require changing geometry or coupling. The cross-sectional exponent 0.6 is not a causal law.

- Linear gain in \(\log t\) additionally requires roughly constant *gain weight per logarithmic interval of effective rates*. Exponentially separated rates alone do not guarantee it.

- TinyStories’ 1.15 bytes/decade corresponds to **0.50 bytes/e-fold**, requiring \(\beta_{\rm eff}\simeq2.0\) under this mapping. The minimal model’s coefficient does not transfer automatically. Realizable-teacher slowness supports an optimization explanation, but does not predict the 1.2 factor.

- I cannot yet predict the ε transformation or width-dependent seed spread. Autonomous dynamics alone do not imply ε rescaling. The planted \(s^2\) law can coexist with this account through elimination of a damped read factor, giving growth \(g(s)^2/\mu_r-\mu_w\); it need not organize the many-mode regime.

**The three decisive tests**

1. **Measure the actual bottleneck.** At several checkpoints, compute Fisher-weighted response Jacobians, their singular directions, and conditional mobilities. Separate gradient-norm attenuation from near-collinearity by also examining the normalized Gram matrix. Predict short released trajectories from the local quadratic model, including a small strength perturbation. Require closure before interpreting spectra. My bet: late residuals substantially occupy small-rate collective directions. If they do not, this mechanism loses its central premise.

2. **Remove the conditioning in a controlled rung.** Fit an eight-lag target with independent white inputs and squared loss, comparing a sufficiently expressive linear RNN, direct impulse-response coefficients, and response-space Gauss–Newton updates. Match initial responses and normalize the early-lag clock. Direct coefficients predict
   \[
   e_d(t)=e_d(0)e^{-t},
   \]
   hence identical fractional half-times **\(\ln2\)** at every lag. A full-row-rank, undamped Gauss–Newton flow has the same prediction. The hypothesized roughly 1100-fold lag disparity should disappear. Persistent separation after verified whitening rejects conditioning as sufficient.

3. **Change geometry without changing memory.** Apply exact similarity transforms
   \[
   A'=SAS^{-1},\quad W'=SW,\quad R'=S^{-T}R.
   \]
   Predictions, eigenvalues, and Hankel rank remain identical; Euclidean-GD mobility changes. Choose transforms prospectively using the computed kernel, then forecast branch velocities with no fitted clocks. For an isolated probe whose effective rate increases fourfold, predict **fourfold initial relaxation**, and quarter half-time while the kernel remains stable. Natural-gradient branches should be invariant. This directly distinguishes functional memory from parametrization-dependent learning difficulty.

Stop searching for events, rescuing scalar force balances, and treating spectral radius as a sufficient state. Stop declaring a mechanism from another logarithmic fit. The next milestone should be a reduced model that predicts changed trajectories from changed conditions.
