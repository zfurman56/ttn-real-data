- **Keep the output-parametrisation finding:** it is the clearest result with theoretical potential.
- **Treat “full state usage” and staged rank growth as hypotheses:** the diagnostics establish sensitivity, not necessary dimension or a learning mechanism.
- **Pursue a controlled study of predictive rank and its acquisition.** Deprioritise image benchmarks and the contest with small transformers.

### What deserves attention

My assessment: this is a useful exploratory study that has identified a promising theoretical question, but has not yet answered it. Its value is in choosing that question, rather than accumulating more capability numbers.

The strongest finding is the **raw-output versus softmax parametrisation contrast**. The follow-up Brier experiment matters: softmax+Brier nearly matches softmax+cross-entropy on Brier and accuracy, substantially outperforming raw-output squared loss. This improves considerably on Fable’s original, still speculative interpretation.

However, cross-entropy retains a meaningful log-loss advantage: 1.10 versus 1.22 bits/byte. Thus parametrisation explains much of the Brier gap; the training objective still affects probability quality. “Text conditionals admit simpler low-rank representations through logits” is an attractive conjecture, not yet an established explanation.

The second interesting observation is that **width continues buying predictive performance in the shared chain**, whereas the image classifiers saturate. Combined with the truncation results, this makes language prediction a potentially useful setting for studying how factorised models acquire predictive complexity.

Skim the image accuracy, central-patch importance, memorisation, cheap weight sharing and joint-density failure. They are useful sanity checks. The chain’s competitiveness is also useful reassurance that the model learns something substantial. I would not make beating these transformers a research objective.

### What I would not yet believe

**“The model needs its whole width.”** What you have established is that a particular simultaneous projection damages the trained computation. Errors can accumulate across recurrent steps; the chosen directions need not minimise predictive loss; compression may require adaptation. Indeed, the compressed 128-dimensional model performing worse than a model trained at 64 is a reason to investigate the compression procedure before interpreting it as intrinsic complexity.

Check single-cut interventions, learned projectors and fine-tuned compressed models. Ordinary state PCA also depends on the internal basis, so its effective dimension cannot independently establish necessary predictive dimension.

**“Sharing is the decisive mechanism.”** Sharing, supervision at every position, achievable width and training exposure change together. The report acknowledges much of this but still makes causal claims stronger than the design supports. A shared/unshared × final-position/all-position experiment at matched width is needed. Equal step counts do not equalise these comparisons.

**“The recurrence exhibits its theoretical exponential-memory limitation.”** Replacing a byte embedding by its mean is an intervention on the model, not a measurement of conditional information in the data. Marginal mutual information supplies neither the relevant denominator nor an upper bound on useful information after conditioning on intervening bytes. Consequently, “uses less than a quarter of what marginal dependence would allow” has no justified interpretation.

Moreover, transferring [Shen’s correlation-decay results](https://arxiv.org/abs/1905.04271) to this input-dependent multiplicative recurrence with softmax conditionals requires checking assumptions. The observed recency curve alone cannot establish the claimed mechanism.

**“Rank growth confirms learning theory.”** A few effective-rank snapshots under Adam and copy initialisation are suggestive. They do not test mode-by-mode acquisition under the conditions of [hierarchical-factorisation theory](https://proceedings.mlr.press/v162/razin22a.html). Matching qualitative curve shapes is particularly weak evidence here.

Finally, four-byte ALS agreeing with SGD does not establish that optimisation is unimportant for the larger models.

### The project I would pursue

I would pursue **when predictive modes become learnable, and whether their acquisition is controlled by target rank or optimisation dynamics**.

Start with a teacher–student experiment using the existing architecture. Construct conditional distributions with known, adjustable interaction structure and controlled strengths of predictive modes. Include targets simple in probability space and targets simple in logit space. Train overparameterised students with raw+Brier, softmax+Brier and softmax+cross-entropy.

Use dense checkpoints, several initialisation scales, and gradient descent alongside Adam. Track recovery of known functional modes and held-out predictive error, rather than only entropy summaries of internal spectra. Measure compressibility with learned projections and subsequent fine-tuning.

The decisive questions are concrete: Does a weaker target mode appear later? How does its acquisition time depend on initialisation, depth and loss? Does the apparent rank-growth story survive changing optimiser? Can a broad trained representation implement a low-rank target?

Then use TinyStories as the natural-data test of whichever mechanism survives. More compute should buy repeated, well-controlled learning trajectories and longer-context validation.

This is more valuable than immediately stacking chains, trying complex tensors or adding Born-rule readouts. I would also drop further MNIST tuning and broad architecture sweeps.

### What everyone seems to be missing

The central missing distinction is **rank of what function, under what distribution, for what prediction task?**

A low-rank logit tensor need not yield a low-rank probability tensor. Softmax also ignores context-dependent shifts shared by all logits, so raw-logit sensitivity can count directions irrelevant to prediction. Diagnostics should respect that invariance and weight errors by their predictive consequences.

Likewise, image classification and next-byte prediction differ in supervision and required output information, not merely in “image versus text structure.” Their width contrast cannot isolate modality.

The strongest eventual contribution would define a task-relevant notion of approximate predictive rank, show how learning acquires it, and explain when it differs from internal state dimension. The current study provides a good experimental foothold for that project.