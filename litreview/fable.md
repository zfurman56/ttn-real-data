# Fable's read on the TTN / MPS-LM study

Written after reading `STUDY.md`, `models.py`, `train.py`, `analysis.py`, `baselines.py`, `run_sweeps.py`, the
narrative in `report/narrative.py`, and every `results/*/result.json` (final metrics, validation curves, final
training loss). I also re-ran the bond-spectrum analysis on `txt_mps_chi64_lr0.003_ce` to check one claim
(section 2.5). Where I cite a paper I checked that it exists; where I say "I believe" I did not.

## 0. The one-paragraph version

The strongest, most defensible result is not "TTNs work on natural data" (that has been known since 2016) but a
pair of contrasts that the literature has not made cleanly: (a) the *same* multilinear model is a poor next-byte
predictor when its output is read as a probability (squared loss) and a competitive one when its output is read
as a logit (log-loss), even measured by Brier score, which is the squared-loss objective; and (b) the thing that
turns a tree tensor network into a competitive byte-level language model is not the tree, the bond dimension, or
the data, but weight sharing plus a prediction at every position, i.e. turning it into a uniform MPS / weighted
finite automaton with a softmax readout. Both contrasts are interpretable in ML terms (log-polynomial models,
product-of-experts, linear 2-RNNs) and that is how I would frame the report. The transformer comparison is
real but weaker than the study summary makes it sound, and the "effective rank ~1" spectrum claim is an artefact
of measuring the wrong operator; both are fixable before writing up.

## 1. Where this sits in the literature

### 1.1 Tensor networks as supervised / generative ML models (the "capability" axis)

- **Stoudenmire & Schwab, "Supervised learning with tensor networks" (NeurIPS 2016)** is the origin of the
  image setup you use: local feature maps per pixel, an MPS over the pixels, a label leg, DMRG-style training,
  99.03% on (downsampled) MNIST. Your MNIST number (98.7%) and the observation that accuracy saturates at a
  small bond dimension are consistent with that paper and with everything that followed it. **Efthymiou,
  Hidary & Leichenauer, "TensorNetwork for machine learning" (arXiv:1906.06329, 2019)** trained MPS classifiers
  with autodiff instead of DMRG and report ~98% MNIST / ~88% Fashion-MNIST. **Stoudenmire, "Learning relevant
  features of data with multi-scale tensor networks" (Quantum Sci. Technol. 2018)** is the TTN/MERA-style
  coarse-graining version on MNIST. Your image results are, as far as I can tell, a replication of this body of
  work with a cleaner baseline comparison (same loss, same optimiser, same step budget), not a new finding.
  The honest statement is "a 2-D-tree TTN with shared cores sits between an MLP and a small CNN on both
  datasets, as MPS classifiers have since 2016."
- **Cohen, Sharir & Shashua, "On the expressive power of deep learning: a tensor analysis" (COLT 2016)** and
  **Levine, Yakira, Cohen & Shashua, "Deep learning and quantum entanglement" (ICLR 2018)** are the theory
  papers to cite for "a TTN over patches is a convolutional arithmetic circuit / hierarchical Tucker model; the
  tree decides which input partitions can be correlated cheaply". Your Z-order vs raster vs random-permutation
  ablation is a direct empirical test of their partition argument. Under squared loss the effect you measure is
  small for images (which is itself worth saying: at chi >= 16 the tree can afford to route information
  through a bad partition).
- Generative TN models on images: **Han, Wang, Fan, Wang & Zhang, "Unsupervised generative modeling using
  matrix product states" (PRX 2018)** and **Cheng, Wang, Xiang & Zhang, "Tree tensor networks for generative
  modeling" (PRB 99, 155131, 2019)**. The latter is the closest precedent for a 2-D-structured TTN on MNIST
  and makes the same argument you do for the Z-order tree. **Glasser, Sweke, Pancotti, Eisert & Cirac,
  "Expressive power of tensor-network factorizations for probabilistic modeling" (NeurIPS 2019)** is the
  reference for why a "least-squares density" (non-negative or Born-squared TN) can be exponentially less
  expressive than a locally-normalised/HMM-style model; it is relevant to your T3 (joint ISE) failure.
- Sequence / language modeling with MPS: **Miller, Rabusseau & Terilla, "Tensor networks for probabilistic
  sequence modeling" (AISTATS 2021)** introduces the uniform MPS (u-MPS) you call the shared-core chain, with
  Born-rule probabilities, and evaluates it on synthetic grammars and small real text. **Bradley, Stoudenmire &
  Terilla, "Modeling sequences with quantum states: a look under the hood" (MLST 2020)** and **Pestun &
  Vlassopoulos, "Tensor network language model" (arXiv:1710.10248)** are earlier conceptual proposals.
  **Gallego & Orús, "Language design as information renormalization" (arXiv:1708.01525)** argue TTN/MPS for
  text from a linguistics angle. There is also a 2024 paper, **Su, Zhou, Mo & Simonsen, "Language modeling
  using tensor trains" (arXiv:2405.04590)**, which trains a tensor-train LM with a softmax readout and compares
  it with small vanilla RNNs; I only read its abstract, but it is the closest precedent for "TT/MPS language
  model with log-loss on real text" and you should read it and position against it. None of these, to my
  knowledge, reports a byte-level MPS trained with cross-entropy on 10^8 bytes and compared at matched
  parameter count with n-gram, MLP and transformer baselines. That comparison is new in its specifics; the
  model class is not.
- The model class has three other names your ML readers will know and you should use:
  1. **Weighted finite automaton / linear second-order RNN.** Rabusseau, Li & Precup, "Connecting weighted
     automata and recurrent neural networks through spectral learning" (AISTATS 2019) prove that WFAs and
     linear 2-RNNs are the same thing; your `mpslm_apply` is exactly a linear 2-RNN (`h_t = A(h_{t-1}, e(x_t))`)
     with a linear readout, and with softmax it is a WFA-with-softmax. The required bond dimension is then the
     rank of the Hankel matrix of the function being modelled (Balle, Carreras, Luque & Quattoni, "Spectral
     learning of weighted automata", Machine Learning 2014), which gives you a principled reading of the
     truncation test (section 2.5).
  2. **Multiplicative RNN.** Sutskever, Martens & Hinton, "Generating text with recurrent neural networks"
     (ICML 2011) trained a character-level multiplicative RNN (with tanh). Yours is the nonlinearity-free
     version.
  3. **Exponential machines / polynomial logits.** Novikov, Trofimov & Oseledets, "Exponential machines"
     (ICLR 2017 workshop, arXiv:1605.03795) parametrise a logit that is multilinear in `[1, x_i]` features with
     a tensor-train weight tensor. Your TTN-with-constant-channel under log-loss is an exponential machine with
     a tree instead of a train. This is the cleanest ML description of the model: a log-linear model whose
     feature set is "all products of per-position features", with low-rank interaction tensor.

### 1.2 Tensor networks as a lens on the structure of natural data (the "structure" axis)

- **Lu, Kanász-Nagy, Kukuljan & Cirac, "Tensor networks and efficient descriptions of classical data"
  (arXiv:2103.06872)** measure the mutual information between a subregion and its complement for images and
  text. They find close-to-area-law scaling for images (so 2-D TNs should be efficient) and close-to-volume-law
  scaling for text (so 1-D TNs should not be). **Convy, Huggins, Liao & Whaley, "Mutual information scaling for
  tensor network machine learning" (MLST 2022, arXiv:2103.00105)** do the same with a logistic-regression MI
  estimator and relate it to the bond dimension a probabilistic TN classifier needs. These two are your most
  important comparison points for the structure analysis. Your plug-in MI-vs-lag curves and the "needs nearly
  all of its bond dimension" finding for text are the empirical, trained-model side of their argument; the
  image side (saturation at chi ~ 16) is the trained-model side of their area-law claim.
- **Lin & Tegmark, "Critical behavior in physics and probabilistic formal languages" (Entropy 2017)** show MI
  in text decays as a power law in lag, while Markov/HMM-type models give exponential decay. **Shen, "Mutual
  information scaling and expressive power of sequence models" (arXiv:1905.04271)** makes the same point for
  linear RNNs specifically and argues transformers carry long-range MI better. Your chain *is* a linear RNN, so
  these papers predict exactly what you see: it is competitive at 16 bytes of context and would need chi to
  grow fast with context length. That prediction is cheap to test and is the most interesting missing
  experiment (section 4).
- Gauge-invariant bond analysis: "balanced truncation" (`G^{1/2} E^{1/2}` singular values, projector
  `G^{1/2} U_k U_k^T G^{-1/2}`) is Moore's 1981 balanced realisation from control theory applied to a tree, and
  the same idea appears in the spectral-learning literature as Hankel SVD. I am not aware of it being applied
  to trained TTN classifiers; the usual practice in the TN-ML papers is the canonical-form Schmidt spectrum,
  which (as your docstring says) assumes the two sides of a cut are independent. Making that distinction
  explicit, and showing that the product-of-marginals spectrum is misleading on dependent data, is a
  contribution if you state it as one (section 2.5).

### 1.3 What is known vs plausibly new, in one table

| Finding | Status |
|---|---|
| TTN/MPS reach ~98-99% MNIST, ~88-90% Fashion; small chi suffices | Known (2016-2019) |
| TTNs on images memorise the training set | Known in spirit (Stoudenmire & Schwab report ~99.95% train); worth stating but not a finding |
| Log-loss makes interpolating classifiers overconfident; squared loss has a bounded optimum and is better calibrated at the end of training | Known for neural nets (Guo et al. 2017 on calibration; Hui & Belkin ICLR 2021 on square loss). Your baselines show it too (see 2.3). The TTN-specific amplification is a small new observation |
| Shared-core chain (u-MPS / WFA with softmax) at 1.03 bpb vs 8-gram 1.17, MLP 1.22, 2-layer transformer 1.19 at 16-byte context | New in its specifics; caveats in 2.1 |
| Squared loss is much worse than log-loss for text TTNs, *even on Brier* | Plausibly new and, I think, the most interesting result (2.2) |
| Unshared trees behave like smoothed n-grams; recency-to-root helps; sharing + per-position loss is the lever | New as a controlled comparison |
| Joint least-squares density works at 4 bytes, fails at 8 | Expected from the objective (2.4); Glasser et al. give the expressivity side |
| Text needs almost all of its bond dimension; images saturate | Consistent with Lu et al. and Convy et al.; the trained-model version is new |

## 2. The results themselves

### 2.1 Shared-core chain vs transformer: true but over-sold

What the data show: `txt_mps_chi128_ce` 1.102 bpb (536k params, three seeds within 0.002) vs
`tb_tf_d128_L2_lr0.003_ce` 1.187 (417k). `txt_mps_chi256` 1.025 (2.1M). MLP h=4096 1.218 (2.4M). 8-gram
1.169. So at this context length and budget the chain wins by 0.08-0.1 bpb. Things that weaken the claim:

1. **The transformer baseline is weak and under-trained.** It is 2 layers, d=128, 4 heads, no dropout, no
   weight decay, a learning-rate grid of two values, 40k steps of batch 256, and its validation bpb was still
   falling steeply at the end (1.273 at step 15.9k, 1.187 at 40k, under a cosine schedule). The chain was also
   still improving (1.18 -> 1.10) but less steeply. The 4-layer transformer was dropped from the CE sweep. A
   d=256, 4-layer transformer, or the same transformer for 160k steps, might well cross 1.10. I would not write
   "beats a transformer"; I would write "matches or beats the small transformers and MLPs we trained at this
   context length, at equal parameter count and step budget", and I would run the one extra transformer
   (section 4).
2. **16 bytes of context is the regime where a linear recurrence is least disadvantaged.** Lin & Tegmark and
   Shen (section 1.2) say the chain's advantage should shrink or reverse as context grows. The report should
   either show the context-length scaling or say explicitly that the comparison is at short context.
3. **Parameter count is not the right axis for the n-gram comparison.** The 8-gram "parameters" are 7.6M
   stored counts; it uses all 147M bytes once and no gradient steps. The chain and transformer each see ~164M
   targets (40k x 256 x 16). Fine, but say it. Also Witten-Bell is not the strongest smoothing; interpolated
   Kneser-Ney typically gains a few hundredths of a bit at this order. Cheap to add (section 4).
4. **TinyStories has known train/validation duplication.** A secondary source (appendix of arXiv:2406.03947)
   reports ~30% of the original TinyStories validation set appears in the training set. You use V2 and split
   the official validation file by story; I do not know whether V2 is clean. For 16-byte windows and bpb this
   matters little (any 16-byte string of English recurs anyway), and it affects all models equally, so it does
   not change the ranking, but it should be checked and stated (section 4).
5. The chain is 16x cheaper per step than the balanced tree in supervised signal terms: it gets a target at
   every position. The balanced tree gets one target per window. Your "more data / more steps is null" for the
   balanced tree (160k steps, 4x) argues this is not the whole story, but it is a confound for the "sharing is
   the lever" claim. The clean ablation is a *shared* balanced tree with per-position targets (a re-rooted or
   causal tree), or an unshared chain with per-position readouts; `txt_chain_chi64_ce` (unshared chain, one
   target) at 1.196 vs `txt_mps_chi64_ce` (shared, 16 targets) at 1.244 actually says the unshared chain is
   *better* at chi=64, and only at chi=128+ does the shared chain pull ahead (and the unshared chain at chi=128
   was not run). So "sharing one core with a prediction at every position" is the lever only in combination
   with width. Be careful how this is phrased.

### 2.2 Squared loss vs log-loss for text: this is the real finding, and I think the explanation is representational

Numbers: `txt_chain_chi32` MSE 1.70 bpb / Brier 0.415 vs `txt_chain_chi32_ce` 1.27 bpb / Brier 0.361.
`txt_mps_chi128` MSE Brier 0.372 vs CE Brier 0.323. The CE-trained model beats the MSE-trained model *on the
MSE objective*. That rules out "the loss just measures different things" and leaves two hypotheses:

- **Optimisation.** The MSE model is stuck. Against this: your ALS-vs-SGD comparison at n=4 one-hot found SGD
  reaches the ALS solution. For this: that comparison is at n=4 and MSE only; it says nothing about whether the
  MSE optimum of the class is as good as the CE optimum's Brier. And the lr grid for MSE was two values with
  gradient clipping at 1.0 on a loss of scale 0.2, where gradients are tiny. Not excluded.
- **Representation.** With a softmax readout and the constant channel, the copy-init TTN at tiny chi *is* a
  log-linear model: logits = sum over positions of per-position tables, i.e. a product of experts
  `p(y|x) ∝ Π_i g_i(y, x_i)`. Raising chi adds low-rank interaction terms in log-space. Under squared loss the
  same architecture represents `p(y|x) = Σ_i g_i(y, x_i) + interactions`: an additive mixture of per-position
  predictors. For text, a product of per-position experts is a far better low-order model than a sum of them
  (this is why MaxEnt n-gram models, Rosenfeld 1996, and interpolated n-grams work the way they do). Evidence
  already in your results: `tb_linear`, which is literally "sum of per-position tables", goes from 3.11 bpb
  under MSE to 2.47 under CE, same direction and roughly the same ratio as the TTNs. So the conjecture is: the
  conditional next-byte distribution has much lower multilinear rank in log-probability space than in
  probability space.

The cheap experiment that separates these (section 4): train the chain with **Brier loss on softmax outputs**
(a proper scoring rule, same optimum as CE, but log-space parametrisation). If softmax+Brier ≈ softmax+CE
>> raw+Brier, it is the parametrisation; if softmax+Brier ≈ raw+Brier, it is the objective/optimisation. I
would bet on the former, and that is the headline-grade result: "multilinear models of text should be
log-polynomial, not polynomial".

Note this is the opposite of Hui & Belkin's conclusion that square loss is competitive with CE for NLP. They
used neural nets whose last layer can shape the output freely; your model cannot, and the contrast is exactly
what makes it interesting. Cite them and say so.

### 2.3 Images: memorisation and calibration are not TTN-specific; the magnitude is

All CE-trained image models, baselines included, drive training CE to ~0 and then their held-out CE rises:
`ib_fashion_cnn_c32_lr0.001_ce` has min val CE 0.34 bits at step 2000 and 1.05 at the end; `ib_fashion_mlp_h2048`
0.46 -> 0.81. The TTNs are far worse: `img_fashion_sh_chi16_ce` 0.51 -> 7.9 bits. So the right statement is
"every unregularised interpolating classifier here overfits log-loss; the TTN overfits it an order of magnitude
harder". A plausible TTN-specific reason worth one sentence: the logit scale of a depth-6 multilinear model is a
product of six core norms, so a 20% growth in each core is a 3x logit scale for free, and nothing in the loss
or architecture (no LayerNorm, no weight decay) stops it. The squared loss has a finite minimiser, so it cannot
do this. Known in general (Guo et al., "On calibration of modern neural networks", ICML 2017), new in
magnitude.

Two presentation fixes: (i) report held-out CE at the best checkpoint (early stopping) for *every* image model,
not only the TTN 4k runs, so the comparison is like for like; your 4k-step TTN runs land at 0.54-0.61 bits on
Fashion, i.e. in the same band as the MLPs; (ii) report a clipped or median log-loss, or temperature-scaled
log-loss (fit one scalar on val), because the mean is dominated by a handful of confidently wrong test points at
the 1e-30 floor. If temperature scaling brings the TTN to ~0.6 bits, the honest summary is "overconfident, not
wrong", which is a much smaller claim than "log-loss blows up".

Also: `img_mnist_pixel_chi8_ce` diverged (training loss 2e24, 10% accuracy). With 1024 leaves the ±60 clip on
the carried log-scale is exceeded. Drop it or fix the clip; do not let it into a table.

"Accuracy saturates at chi ~ 16" and "shared vs unshared makes no difference" are both solid and consistent
with the literature. "Models memorise the training set" is true of the MLP and CNN too, so do not present it as
a property of TTNs.

### 2.4 Joint least-squares density failing at 8 bytes: expected

ISE `||q||^2 - 2 E_data[q]` weights errors by `p(x)`. The collision probability `Σ_x p(x)^2` of 8-byte windows is
tiny, so the objective is dominated by the few frequent windows and the gradient signal from everything else
vanishes relative to the `||q||^2` term, which penalises mass everywhere. This is the standard reason L2 density
estimation is not used for high-entropy discrete distributions; Born-machine / log-likelihood training (Han et
al. 2018; Miller et al. 2021) exists precisely to avoid it. I would keep T3 as a short negative result with this
explanation and not spend more compute on it.

### 2.5 Bond spectra: "effective rank ~1 but truncation to 48/64 hurts" is not a paradox, it is the wrong operator

Two separate issues:

1. **The uncentred spectrum is dominated by the mean state.** Every leaf state is `[1, e(x)]` and the copy
   init passes the constant up, so `G = E[h h^T]` has a large `μ μ^T` component and `exp(entropy(s^2))` is
   ~1 regardless of what the model does. Your `spectra_c` (centred) is the number to report; see the numbers
   below.
2. **`G^{1/2} E^{1/2}` assumes the two sides of the cut are independent.** The quantity that actually controls
   the loss after projecting bond u onto `P` is `E_x ||J_u(x) (I-P) h_u(x)||^2`, where the same `x` appears on
   both sides. When prefix and suffix are strongly dependent (text), the product-of-marginals spectrum can be
   nearly rank-1 while this quantity is full-rank. Your truncation test measures the right thing; the spectrum
   does not. Say this explicitly, and then either drop the spectrum from the text analysis or replace it with a
   data-coupled version: solve `min_P E_x ||J_u(x)(I-P)h_u(x)||^2` over rank-k `P` (a few hundred Adam steps on a
   chi x k factor per bond, on 20k held-out windows). If a *learned* rank-48 projector recovers the full loss,
   the bond is not really used and the balanced truncation was just a bad basis; if it does not, the state
   genuinely needs 64 dimensions on the data, which is the Hankel-rank statement from spectral learning.

In WFA language: the chain's bond-t state must linearly separate every context whose next-byte distribution
differs, because the readout is linear. Needing all 64 (or 128, 256) dimensions is then not surprising at all:
it is the rank of the data's Hankel matrix restricted to what the model has learned, and natural-language
Hankel spectra decay slowly. That is also why chi keeps paying off (1.50 -> 1.24 -> 1.10 -> 1.03 for 32 ->
256) with no sign of saturation, whereas the image TTN saturates at 16. This contrast *is* the structure
result, and it matches Lu et al. / Convy et al. Put the chi-scaling curves of text and images side by side.

**I checked point 1 by re-running `mps_analyze` on `txt_mps_chi64_lr0.003_ce` (5k windows for the Grams, 10k for
evaluation).** Uncentred effective rank per bond: 1.03 at bond 0 rising to ~4 at bonds 14-15, with
`s_2/s_1 ≈ 0.03-0.35`: the mean state is 3-30x everything else. Centred effective rank: 15, 25, 27, 27, 27,
26, 26, 27, 29, 32, 35, 38, 41, 43, 38, 13 (bonds 0..15 of 64), and the 48th centred singular value is still
13-23% of the first on bonds 1-14. Truncation on this run: k=32 2.31 bpb, k=48 1.71, k=56 1.46, full 1.28.
So "effective rank ~1" is the constant channel, full stop; the centred spectrum is broad and agrees with the
truncation test. Report `spectra_c`/`eff_rank_c`, say why, and keep the truncation curve as the primary
measure. (Leaf ablation on the same run, bits lost when byte t is replaced by its mean, t = 16 back .. 1 back:
0.001, 0.003, 0.007, 0.009, 0.018, 0.029, 0.044, 0.06, 0.11, 0.19, 0.29, 0.47, 0.74, 1.48, 2.60, 3.51. That is a
clean, roughly geometric recency profile, halving every ~1.3 bytes, which is the exponential-decay signature
Lin & Tegmark and Shen predict for a linear recurrence. It is a nice figure.)

### 2.6 Smaller things

- The STUDY numbers quote the chi=64 chain at 1.20 bpb; `result.json` has 1.244 test / 1.237 val on 100k
  windows. The 1.20 is presumably a 20k-window subset. Use one evaluation set everywhere.
- "Longer context, more data, larger batch: null" was established under squared loss on the balanced tree.
  Under log-loss on the chain none of these has been tested, and for the chain (a recurrence) context length
  is the interesting one. Do not carry the "null" over.
- `txt_chi64_long` (100k steps) is listed in the narrative but the CE scan ran only 40k steps for everything;
  all CE text models were still improving at the end. State that all numbers are at a fixed 40k-step budget.
- The report narrative still says "Squared loss throughout" and "Apple M4 laptop". It needs rewriting for the
  log-loss results, not patching.

## 3. Framing and headline

For a reader who knows ML but not tensor networks, do not lead with "tensor networks". Lead with the model
class in their language and let the TN vocabulary be the second paragraph:

> A tree tensor network is a network with no nonlinearities: every node multiplies its two inputs with a
> trilinear map, so the whole model is a polynomial in the input features whose monomials are organised by a
> tree. With a softmax on top it is a log-linear model over all products of per-position features, with a
> low-rank interaction tensor (an "exponential machine"). The chain version with one shared core is a linear
> second-order RNN, equivalently a weighted finite automaton, with a softmax readout.

Candidate headline (pick one, the first is my preference):

1. **"Polynomial models of text should be polynomial in log-probability."** The same architecture is a weak
   next-byte predictor as a probability model and a competitive one as a logit model, even by Brier score; the
   constant channel plus softmax makes it a product of per-position experts at init, and bond dimension buys
   low-rank interactions on top. (Needs the softmax+Brier control in section 4 to be safe.)
2. **"A nonlinearity-free recurrent model matches small transformers on byte-level TinyStories at 16 bytes of
   context, and it does so by using every dimension of its state."** True, interpretable, and ties the
   capability result to the structure result. Needs the stronger transformer baseline and a context-length
   scan to be safe.
3. For the image half, one subsection, not a headline: "on MNIST/Fashion a 2-D-tree polynomial classifier sits
   between an MLP and a small CNN, saturates at bond dimension 16, memorises like everything else, and is
   extremely overconfident under log-loss because its logit scale is a product of six core norms."

Honesty items that belong in the first screen of the report: fixed 40k-step budget with models still improving;
transformer baseline is 2 layers; comparison is at 16-byte context; n-gram is Witten-Bell on all data; possible
TinyStories train/val overlap; all image CE numbers are end-of-training unless marked.

## 4. Cheap things to run or check before writing up

Ordered by information per GPU-minute. All are hours, not days, on the A10.

1. **Softmax + Brier loss on the chain (chi=128, one lr, one seed).** The single most informative run; decides
   whether 2.2 is representational or optimisational. ~1 hour.
2. **Context-length scan for the CE chain**: n = 8, 16, 32, 64 at chi=128, same budget. Tests the Lin-Tegmark /
   Shen prediction that a linear recurrence stops paying for context, and makes the transformer comparison
   honest (run the transformer at the same n). ~4 runs.
3. **One stronger transformer under CE**: d=256, 4 layers, lr 1e-3 and 3e-4, 40k steps; and the existing
   d=128 L2 for 160k steps. If either crosses 1.10, soften the claim; if not, the claim is safe. ~3 runs.
4. **Interpolated Kneser-Ney 8- and 10-gram** instead of (or next to) Witten-Bell. Pure CPU, under an hour.
5. **Dedup check**: fraction of validation stories (or of 64-byte validation windows) that occur verbatim in the
   147M training bytes. A hash set over the training file; minutes. Report the number.
6. **Early-stopped and temperature-scaled held-out CE for all image models**, from the curves you already have
   (best-checkpoint val CE is already in `result.json`; temperature scaling needs the saved params, which you
   have). No training.
7. **Centred spectra and a learned rank-k projector for the chi=64 chain** (section 2.5). One script, ~20
   minutes.
8. **Unshared chain at chi=128 under CE** (`txt_chain_chi128_ce`) so the "sharing is the lever" claim has the
   matched comparison at the width where it is made. One run.
9. Drop or fix `img_mnist_pixel_chi8_ce`.

Things I would *not* spend more time on: T3 joint density; more squared-loss text runs; more image seeds; the
MI-vs-lag plug-in estimates beyond what you have (they will say what Lu et al. and Lin & Tegmark already say).

## Sources checked

- Stoudenmire & Schwab 2016, arXiv:1605.05775. Efthymiou, Hidary, Leichenauer 2019, arXiv:1906.06329.
- Cohen, Sharir, Shashua 2016 (COLT); Levine, Yakira, Cohen, Shashua 2018 (ICLR).
- Han et al. 2018 (PRX 8, 031012); Cheng, Wang, Xiang, Zhang 2019 (PRB 99, 155131); Glasser et al. 2019 (NeurIPS).
- Miller, Rabusseau, Terilla 2021 (AISTATS, PMLR 130); Bradley, Stoudenmire, Terilla 2020 (MLST 1, 035008);
  Pestun & Vlassopoulos 2017, arXiv:1710.10248; Gallego & Orús, arXiv:1708.01525; Su, Zhou, Mo, Simonsen 2024,
  arXiv:2405.04590.
- Rabusseau, Li, Precup 2019 (AISTATS, PMLR 89); Balle, Carreras, Luque, Quattoni 2014 (Machine Learning);
  Sutskever, Martens, Hinton 2011 (ICML); Novikov, Trofimov, Oseledets, arXiv:1605.03795.
- Lu, Kanász-Nagy, Kukuljan, Cirac, arXiv:2103.06872; Convy, Huggins, Liao, Whaley, arXiv:2103.00105 (MLST 2022);
  Lin & Tegmark 2017 (Entropy 19, 299); Shen 2019, arXiv:1905.04271.
- Hui & Belkin 2021 (ICLR), arXiv:2006.07322; Guo, Pleiss, Sun, Weinberger 2017 (ICML).
- TinyStories overlap: appendix of arXiv:2406.03947 (secondary source; not verified for V2).
