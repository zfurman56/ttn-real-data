**I recommend B first, with a narrower version of A embedded in it.** The important change would be to make prediction of dynamics—not resemblance between curves—the criterion for an explanation.

The strongest unresolved issue is the velocity failure. A representation matching responses at correlation 0.9992 need not approximate their derivatives or their training dynamics. Likewise, conditional mobilities measured throughout the trajectory can explain the scale of observed half-times without supplying a predictive clock.

**A will not resolve the current dichotomy as stated.** “Smeared saddles” and “ill-conditioned valley” are not mutually exclusive model classes. Small dormant factors, attenuation through shared factors, and nearly dependent response derivatives can coexist. Your saddle note already allows clocks controlled by shared cores. Calling the answer “both” would explain nothing unless their contributions were quantified.

A sharper question is: **what controls most of the elapsed time needed to acquire a specified late response?** Is it growth away from a nearly invariant dormant configuration, or adjustment of already active coordinates with small but finite mobility?

For an isolated balanced two-factor response \(q\), squared-loss flow has mobility proportional to \(q\):
\[
\dot q\propto q(s-q).
\]
Stable linear relaxation instead has
\[
\dot q=k(s-q).
\]
These give different seed dependence. But identifying a physical \(q\), its coupling to other responses, and whether either equation closes is the work—not a preliminary formality.

Consequently:

- **The independent DLN control is useful calibration.** Flat strengths should remove lag ordering unless lag enters somewhere else. It cannot identify the MPS mechanism.
- **The occupancy ladder tests overlap, not saddlehood.** Control per-mode strength and total residual energy separately; increasing occupancy changes both otherwise.
- **Shrink-and-watch is the strongest proposed intervention**, provided it selectively changes the candidate channel while preserving established responses. Distinguish logarithmic delay from bounded recovery, and explicitly measure reseeding.
- **Hessian index is supporting evidence.** Negative directions need not carry the observed acquisition; higher-order saddles need not have negative Hessian eigenvalues. The index alone cannot classify the regime.

**My concrete bet is a white-input linear state-space student learning a finite impulse response.** You already have a promising version in [minimal.json](/home/ubuntu/work/ttn-real-data/report3/data/minimal.json); extend that before building another teacher framework.

Take independent, mean-zero, unit-variance scalar inputs and
\[
y_t^*=\sum_{d=1}^{T}a_d x_{t-d},\qquad
\hat y_t=\sum_{d=1}^{T}h_d x_{t-d},\qquad
h_d=c^\top A^{d-1}b.
\]
Train \(A,b,c\) by Euclidean gradient flow. With windows reset to zero state, the exact population objective is simply
\[
L=\tfrac12\sum_{d=1}^{T}(h_d-a_d)^2.
\]
No sampling or sequence enumeration is required.

Start with \(T=16\), state dimension 16, \(a_1=1\), and \(a_{2:16}=s\xi_d\), where \(\xi_d\) are fixed random signs and \(s=0.05\). This teacher is a finite delay line; realizability is explicit. Then reduce dimension and horizon to find the smallest surviving example. Use small random initialization for the complete trajectory; separately use checkpoints after the lag-1 acquisition to study late dynamics.

The signs discourage a single coherent extrapolation from solving every lag. Cross lag and strength independently. A single delayed dependency is a useful probe but cannot exhibit a frontier; a single pole may be inferred from short lags and thereby solve long lags together. Neither is my first candidate for the complete phenomenon.

I would also solve one deliberately elementary baseline:
\[
h_d=\rho^{d-1}w_d,
\]
implemented by a **fixed contractive shift register**, training only \(w\). From zero,
\[
h_d(t)=a_d[1-e^{-\rho^{2(d-1)}t}],\qquad
t_{50,d}=(\log2)\rho^{-2(d-1)}.
\]
This gives a logarithmic learning frontier, lag ordering, smooth parameter motion, and strength-independent fractional learning times exactly. It demonstrates how little those four qualitative signatures identify. It is a benchmark, not an explanation of your MPS; its attenuation is imposed.

The real question is whether the trainable state-space model generates and maintains a comparable hierarchy **without imposing it**, and why its strength exponent departs from zero.

For that model,
\[
\dot h=-J J^\top(h-a)
\]
is exact. I would seek a controlled elimination of already learned responses, derive the remaining mobility and its evolution, and predict acquisition times from one checkpoint. If effective rates satisfy \(k_d\sim e^{-\gamma d}\), then \(d_{\rm frontier}\sim\gamma^{-1}\log t\). The difficult result is deriving those rates and their persistence. Also, a learning frontier and the model’s intrinsic memory length are different observables; their relationship needs testing.

The relevant theory has specific jobs:

- [Curse-of-memory theory](https://jmlr.org/papers/v23/21-0368.html) establishes potentially exponential optimization delays for particular linear-RNN targets and initializations. It motivates the experiment; it does not establish your frontier or strength exponent.
- [Vandermonde conditioning](https://arxiv.org/abs/1701.02538) supplies bounds for response sensitivity in pole representations. Those bounds must be connected to the evolving Jacobian and residual.
- [LTI identification](https://jmlr.csail.mit.edu/papers/v19/16-465.html) supplies realization and identifiability tools; efficient-learning results under special assumptions show that slow learning is not universal.
- [Saxe dynamics](https://arxiv.org/abs/1312.6120) supplies the controlled dormant-factor comparison.

To count as an explanation of the **memory component**, require sustained logarithmic frontier growth, lag ordering at matched strength, weak *interventional* strength dependence, smooth motion, and continuation from small initialization. Matching the measured \(-0.3\ldots-0.55\) exponent is a subsequent quantitative hurdle, not something to assume.

Do not initially require space resets or per-context steps: the four-byte teacher already dissociates them from memory growth.

I would postpone exact HMM/MPS population machinery. Tensor contractions compute polynomial moments efficiently, but context-dependent normalization in a probabilistic student can obstruct a simple finite contraction. Squared loss alone does not remove that obstruction.

**The process change should be a mechanism admission rule.**

1. Define the phenomenon and measurement before interpreting it: fractional response recovery, intrinsic memory, and excess-loss decay are separate.
2. Require candidate reduced variables to reproduce instantaneous velocity in both direction and magnitude. Then test whether their state predicts subsequent evolution.
3. Separate retrospective descriptions from forecasts. Future measured kernels cannot enter a claimed prospective timing prediction.
4. Require one intervention where competing accounts predict different outcomes, with tolerances fixed beforehand.
5. Record falsified equations separately from surviving broad possibilities. “Geometry matters” can survive almost anything and therefore cannot be the endpoint.

My order would be: **solve the fixed-shift benchmark; establish the trainable linear model’s signatures; derive and test its reduced dynamics; then transfer the successful interventions to the minimal MPS.** Use A within that sequence. This makes each experiment either validate a predictive equation or identify exactly which omitted ingredient is necessary.
