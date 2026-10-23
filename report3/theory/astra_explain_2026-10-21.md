**My best interpretation is a crossover within one nonlinear realization-learning problem:** early progress is dominated by isolated dormant channels; late progress is dominated by collective changes to overlapping responses, with some dormant-channel escapes still occurring. Your evidence supports that crossover more strongly than either a clean two-mechanism split or “everything is the same saddle cascade, blurred.”

The user’s objection is correct. GN acceleration establishes that Euclidean optimization geometry matters; it does not identify the geometry responsible. The similarity intervention makes that conclusion causal, but still does not distinguish factor degeneracy from shared-response conditioning.

The stronger finding is that **changing a late response while preserving established responses is substantially harder than changing it freely**. That gives “parametrisation” concrete content: GD must coordinate changes across a shared realization to acquire additional temporal distinctions.

The “two sources” distinction is mathematically meaningful, but your proposed wording needs revision:

- **Small-factor degeneracy:** the response Jacobian loses rank as a dormant channel vanishes.
- **Attenuation and collinearity:** the Jacobian can retain rank while having small singular values because response derivatives are weak or nearly dependent.

These can coexist and multiply. “Parameters are O(1)” does not separate them: large dense tensors can contain tiny functional channels. Nor are seed and mobility separate clocks. For a balanced scalar channel \(h=cab\), with fixed \(c>0\), squared loss and \(a=b\),
\[
K_h=\|\nabla_{a,b}h\|^2=2ch,\qquad
\dot h=2ch(s-h).
\]
The seed dependence and carrier dependence are already parts of one mobility law.

Your [saddle note](/lambda/nfs/general-experiments/refs/saddle_to_saddle.pdf) explicitly introduces a clock set by shared cores. Thus a carrier-modulated escape would extend that picture. The substantive question is whether late motion still spends most of its time near identifiable unstable channel configurations.

**Several observations constrain that claim, without settling it.**

Positive curvature along velocity is weak evidence against hidden escapes: it is one weighted direction, and relaxation of established features can dominate it. Likewise, smooth parameter motion cannot exclude the planted events your blind control misses. Conversely, planted escapes prove that such channels *can* occur inside TinyStories; they do not establish that these channels account for most natural late improvement.

The few-versus-many transition and neighbour competition are stronger evidence against independent Saxe channels. They favour collective dynamics, but do not exclude interacting escapes. The cross-run strength exponent is also not decisive: strength covaries with lag and geometry. The controlled strength intervention is more informative.

There is an important qualification in [minimal.json](/home/ubuntu/work/ttn-real-data/report3/data/minimal.json): the recorded response-model velocity prediction was approximately orthogonal to the true velocity and 700–19,000 times too large. The later conditional-kernel calculation predicts four half-times using kernels measured throughout the trajectory and averaged rates. That is substantial evidence for the relevant scale of difficulty, **but it has not repaired dynamical closure**. In particular, it does not predict how the kernel changes after an intervention.

The natural theoretical object is the **differential geometry of the finite impulse-response map**, including its rank-deficient strata and the metric induced by the actual optimizer. Hankel rank provides a functional notion of realization complexity; the response Jacobian measures the difficulty of changing that realization.

For established responses \(E\) and late responses \(L\), your Schur complement
\[
K_{L\mid E}=J_L(I-P_E)J_L^\top
\]
measures the available response motion after projecting away parameter directions that disturb \(E\). This is a constrained controllability measure. It becomes an effective relaxation operator only after establishing the appropriate fast-variable elimination and loss curvature.

To distinguish relaxation from instability, retain the other half of the geometry:
\[
\nabla_\theta^2 L
=J^\top FJ+\sum_i(\partial_{h_i}L)\,\nabla_\theta^2h_i .
\]
The second term can create saddle instabilities; the first measures tangent conditioning. A kernel replay sees the resulting trajectory without establishing which term organized it.

Two literature connections seem particularly useful. Li–Han–E–Li prove memory-related optimization slowdowns in linear continuous-time RNNs, including exponentially long plateaus under specified target assumptions; this is a concrete precedent, not a theorem for your regime. [Their analysis](https://jmlr.org/papers/v23/21-0368.html) merits comparison at the level of assumptions. Batenkov–Yomdin’s [Prony conditioning analysis](https://arxiv.org/abs/1106.1137) supplies tools for local sensitivity of exponential representations, but does not supply your learning dynamics.

I would not prioritize non-normal transient growth without additional evidence. Non-normality can affect finite-horizon transmission and Jacobian conditioning, but its Euclidean magnitude changes under similarity transforms. Spectral-radius restoration alone neither establishes nor excludes it.

My three decisive tests would be:

1. **Measure instability and seed dependence in the natural many-mode regime.** Select weak functional directions prospectively. Construct small amplitude changes while compensating established outputs; measure the restricted full Hessian and released dynamics. Test whether mobility vanishes with channel amplitude and whether reducing the seed produces the predicted logarithmic delay. Track several directions jointly to expose rotation and reseeding. Persistent finite mobility and seed-insensitive fractional relaxation favour a collective valley; reproducible unstable growth accounting for substantial late gain favours overlapping escapes.

2. **Cross factor degeneracy with shared temporal geometry.** Your independent \(r_dw_d\) control is useful, but add an affine per-lag control and a shared-Prony model with trainable, unfactorized residues. Match targets and initial responses; separately vary seeds and temporal conditioning. Measure derivative norms and normalized Gram angles. This tests whether logarithmic frontiers survive removal of dormant-factor degeneracy. Balanced rescaling alone is insufficient: balancing does not remove bilinear degeneracy, and factor rescaling also changes the optimizer metric.

3. **Demand prospective closure.** From one checkpoint, predict released trajectories and a held-out strength, similarity, or target-memory intervention without supplying future kernels. First fix the velocity-closure failure, including omitted prefix responses and features. Then predict half-times, competition and kernel evolution. This would advance the explanation more than another optimizer acceleration result.

A complete explanation need not reproduce every parameter. It should identify sufficient evolving variables and derive both the acquisition rates and their distribution. Exponentially separated rates can produce a logarithmic frontier; logarithmic *gain* additionally requires the appropriate gain weight across those rates. Seed effects should enter an integrated growth budget, not an assumed additive “seed time + carrier time.”

Finally, the truncated teacher shows that memory growth, per-context steps and space reset can dissociate. A complete account should predict that dissociation. The strongest current claim is therefore specific: **shared-response geometry sets much of the late acquisition difficulty; whether most remaining acquisition is unstable channel growth or stable collective adjustment remains open.**
