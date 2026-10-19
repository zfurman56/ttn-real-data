H-tucker is a useful hypothesis, but currently too permissive: growing Tucker spectra do not establish independently driven modes. The decisive target should be **a reduced gradient-flow equation whose coefficients predict interventions**, with Tucker directions tested as candidate coordinates.

1. **Define the instability before defining its strength.**

   Your [local theory note](/lambda/nfs/general-experiments/refs/saddle_to_saddle.pdf), §§5.3–5.4, already qualifies the proposed law: logarithmic escape occurs when **two dormant factors** must grow; higher-order escapes have power-law seed dependence. The classical [Saxe reduction](https://www.saxelab.org/assets/papers/Saxe2014.pdf) likewise requires particular data geometry and aligned channels.

   Schematically, if the first loss-decreasing term requires \(m\) small factors with comparable amplitude \(a\),
   \[
   \dot a\simeq c\,s\,a^{m-1}.
   \]
   Thus \(m=2\) gives \(t\sim(cs)^{-1}\log(a_*/a_0)\); \(m>2\) gives \(t\sim[cs(m-2)]^{-1}a_0^{-(m-2)}\). An already accessible direction can instead have additive drive, without logarithmic seed dependence. Derive \(m\), orientation dynamics and background factor \(c\); do not assume them.

   Moreover, singular values at 0.54–0.81 of the maximum are not automatically small perturbations. Identify the parameter controlling the approximation and measure its error.

   **Gauge:** minimum norm is a sensible reporting convention, conditional on a well-conditioned minimum and uniqueness up to residual orthogonal symmetry. It is not a license to treat rebalanced checkpoints as following Euclidean gradient flow: general GL transformations preserve the function but change the optimizer metric. Carry that metric through the reduction. Zero conserved charges support balance for the corresponding symmetries; they do not establish every additional canonicalization condition.

   Include state GL, the constant-preserving affine embedding gauge, and softmax shifts. Gauge-invariant anchors include parameter unfolding ranks and singular spectra of the **contracted, centered-logit function**, matricized across a context cut under a fixed sampling measure. Canonicalized Tucker spectra can be orbit-invariant summaries if canonicalization is unique; individual vectors remain ambiguous.

   **Operator:** write logits \(z_\theta\), residual \(r=p_{\rm data}-p_\theta\), and \(F=\operatorname{diag}p-pp^\top\). In the actual training coordinates,
   \[
   H=\mathbb E\!\left[J^\top FJ-\sum_y r_y\nabla_\theta^2z_y\right].
   \]
   For dormant coordinates \(w\), eliminate established fast coordinates \(f\), where justified:
   \[
   H_{\rm eff}=H_{ww}-H_{wf}H_{ff}^{\dagger}H_{fw}.
   \]
   Negative eigenvalues give local exponential growth rates near a stationary background. For a genuinely bilinear dormant channel \(z-z_0=\mathcal B[u,v]+\cdots\), the residual contraction
   \[
   u^\top Cv=\mathbb E\langle r,\mathcal B[u,v]\rangle
   \]
   supplies a candidate \(s_k=\sigma_k(C)\), with the optimizer metric included. Beyond this special case, use the full effective operator or higher-order tensor.

   Residualize against **what established parameters can adaptively fit**, not merely the top Tucker vectors or short-context correlations. Transfer products, lag, event frequency and tied occurrence sums enter the operator. There need not be a fixed data-only spectrum. The theoretical achievement would be predicting its evolution from data and a small background state.

2. **Use a benchmark ladder with analytically known correlations.**

   Start with independent episodes containing a reset marker, source symbol \(X\), \(d-1\) fillers, and target symbol \(Y\). Use separate 16-symbol source/target alphabets plus filler/reset: 34 single-token symbols, no tokenizer.

   Let \(X\) be uniform, and choose orthonormal, zero-mean Walsh functions \(\phi_k,\psi_k\):
   \[
   P(Y=y\mid X=x)=\frac1{16}
   \left[1+\sum_{k=1}^{K}\rho_k\phi_k(x)\psi_k(y)\right].
   \]
   With \(\sum_k|\rho_k|<1\), probabilities are positive; both marginals remain uniform and the cross-correlation matrix has known coefficients \(\rho_k\). **Call these planted correlations, not planted learning rates.**

   Begin with \(K=1\), then \(K=4\), strengths \((.25,.125,.0625,.03125)\), and separate runs at lags \(d=1,4,8,12\). Keep eligible target frequency fixed and randomize episode offsets within windows. Score every position as in the real objective; include its averaging factors in predicted rates.

   Use two initializations: a solved dominant background with controlled dormant seeds, then ordinary small initialization. The former isolates the proposed late mechanism; the latter tests whether training reaches that mechanism. First fix orthogonal token features, then learn embeddings; run tied and untied throughout.

   Controls:
   - Zero correlations; equal strengths; permuted strength–direction assignments.
   - Seed amplitude and orientation varied independently.
   - Frequency varied at fixed conditional strength, and vice versa.
   - Transport contraction varied at fixed lag/correlation in the controlled-background experiment.
   - Population-gradient reference, followed by SGD and several seeds.

   Then mix episode types with different lags and eight geometrically spaced correlations. Type frequencies become explicit operator weights. Add random distractors only after the clean benchmark works.

   Reset and priming require extra structure: distinguish a marker that invalidates a stored source from an equally frequent neutral marker; introduce two source identities and a query selecting one. Plain delayed correlation cannot by itself test selective reset or name-like priming.

   Reproduction means jointly predicting excess loss, long-context gain, query priming, reset and memory curves—including seed dependence and capacity effects. A broad spectrum alone does **not** imply \(\ell\propto\log t\): derive the lag–rate relation and observable weights that yield its slope.

3. **Track channels or subspaces, not sorted singular-value indices.**

   At each checkpoint retain absolute singular values, total norms, canonicalization residuals and gauge condition numbers. Relative-to-top spectra alone can obscure scale changes.

   For isolated singular values, align consecutive frames continuously. For clusters, track spectral projectors, principal angles and block energy; rotations within a nearly degenerate cluster are not separately identifiable modes. One dynamical channel may involve several unfoldings and tensors, so avoid counting each leg as an independent mechanism.

   On planted data, use fixed source–target contrasts to measure acquired function amplitudes. They anchor identity independently of parameter rotations. On real data, choose candidate channels from one checkpoint/operator estimate and evaluate their subsequent evolution on held-out contexts.

   Compare **instantaneous projected velocity** and finite-horizon forecasts, not just fitted acquisition times. Measure off-diagonal coupling and frame rotation relative to growth rates. If those terms are comparable, retain a coupled block equation.

   For a rotating linearized system \(\dot w=M(t)w\), the prediction uses its time-ordered propagator; integrating instantaneous eigenvalues is insufficient unless slow rotation/commutation is demonstrated.

4. **Specify what would falsify the explanation.**

   H-tucker fails as a separable-mode account if channels cannot be tracked, coupling dominates, seed interventions contradict the derived order, or independently estimated coefficients fail to predict strength/lag interventions.

   It also fails to deliver understanding if “strength” is fitted from each observed learning time, or every checkpoint supplies a newly measured rate without an equation predicting that rate. That is a diagnostic reconstruction.

   The fallback is a **coupled reduced gradient system**, possibly for low-dimensional subspaces or covariance matrices, with explicit mobility, drive and observable maps. Aggregate-only laws remain valuable if their spectral measure and observation weights are independently estimated and predict unseen interventions. A fitted mixture of timescales is insufficient.

   Require held-out forecasts across strengths, lags, seeds, capacities and tied/untied models. Report trajectory residuals and uncertainty, alongside acquisition-time errors.

5. **Tighten the program around the causal tests.**

   Move selective seed removal/addition immediately after the one-mode benchmark. Compare several seed magnitudes and signs, control collateral loss/function changes, and preserve balance where feasible. A broad truncation restart changes too many quantities to identify seed dependence by itself.

   Keep H-conflict alive: untying removes parameter sharing across positions, but not cancellation across examples or downstream losses. Measure signed projected contributions by occurrence/context, their mean and dispersion.

   Real-data duplication changes frequency, marginals and other dependencies simultaneously. Prefer matched substitutions or conditional shuffles, verify the intended operator change, and predict its effect before training.

   Finally, reconcile memory definitions: [untied.py](/home/ubuntu/work/ttn-real-data/report3/untied.py:176) uses a finite-window perturbation-survival proxy, whereas the tied claim uses a Lyapunov gap. Establish their relationship before demanding one quantitative memory law. Cut further descriptive spectral surveys until the controlled benchmark distinguishes bilinear escape, higher-order escape and additive slow drift.
