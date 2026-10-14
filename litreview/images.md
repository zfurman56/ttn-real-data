# Literature review: tensor networks for supervised learning and image classification

Scope: MPS / TTN / PEPS / MERA-style classifiers on MNIST, Fashion-MNIST (F-MNIST) and CIFAR; weight sharing, orderings and leaf design; expressive power and inductive bias; training pathologies (memorisation, calibration, initialisation, loss choice). Every entry below was checked against its arXiv or proceedings page. Numbers marked "(paper)" were read from the paper's own text. Numbers taken from a secondary table say so.

## 1. Overview

The field began with Stoudenmire & Schwab (2016). They trained an MPS on cos/sin pixel features of 14x14 MNIST with DMRG-style sweeps and squared loss, and reached 0.97% test error at χ=120. Later work changed the training (SGD/Adam with autodiff and softmax cross-entropy; Efthymiou et al. 2019), the geometry (2-D hierarchical TTNs, MERA-inspired isometric trees, PEPS, entangled-plaquette and string-bond states) and the leaves (patches and "squeezed" blocks instead of single pixels). On MNIST and F-MNIST the results have stayed in a narrow band. Pure tensor-network classifiers reach about 98-99% on MNIST and 88-91% on F-MNIST. Beating that takes a CNN front end (CNN-PEPS 91.2%, CNN-snake-SBS 92.3% on F-MNIST) or extra machinery such as residual or polynomial-network blocks, dropout and normalisation (ResMPS 91.5%, DTTN 92.4% on F-MNIST). CIFAR-10 is still weak for classical TN classifiers. DCTN reports at most 54.8%, and Liu et al. use only binary CIFAR tasks. The one exception is the multilinear "deep tree TN" DTTN (2025): its LayerNorm variant reports 95% on CIFAR-10, but it looks much more like a modern polynomial network than a classical TTN. Three findings recur:
- Every expressive TN classifier memorises the training set: near 100% training accuracy at modest χ, with test accuracy that saturates early.
- 2-D-aware geometries beat 1-D snakes at equal bond dimension.
- Training needs care with norms and initialisation. Gradients explode or vanish over many sites, and the fixes are copy/identity-style initialisation and norm regularisation.

On the theory side, the Cohen–Shashua line shows that a convolutional arithmetic circuit (linear maps plus product pooling) is exactly a hierarchical Tucker / tree tensor network. Pooling geometry sets which input partitions can carry high separation rank (bond dimension). Data suit such models exactly when they have low "entanglement" across the tree's canonical partitions.

Our shared-weight, patch-leaf, Z-order TTN is in effect a weight-shared ConvAC. Its accuracy (98.7 / 89.7) sits at the top of the pure-TN range, not above it. Our observations of memorisation, of χ saturating at ~16, and of sharing making no difference all agree with prior reports. The calibration contrast between log-loss and squared loss, and the gauge-invariant bond-spectrum and balanced-truncation analysis, have little direct precedent that we could find.

## 2. Works

### 2.1 Tensor-network classifiers (empirical)

1. **Stoudenmire, E. M. & Schwab, D. J. (2016). "Supervised Learning with Tensor Networks."** NeurIPS 29. arXiv:1605.05775 (arXiv title: "Supervised Learning with Quantum-Inspired Tensor Networks"). https://arxiv.org/abs/1605.05775
   One MPS with a label index, applied to the product feature map φ(x)=[cos(πx/2), sin(πx/2)] over 14x14 downsampled MNIST pixels in a zig-zag 1-D order. It was trained with DMRG-like two-site sweeps on a quadratic cost. Test error was about 5% at χ=10, 2% at χ=20 and 0.97% at χ=120, with training error 0.05% (paper).
   *Relation:* This is the baseline for our image setup. They show the same memorisation (training error almost zero) and fast saturation in χ. We use SGD, a 2-D tree, learned patch embeddings with a constant channel, and shared weights rather than pixel cos/sin leaves on a snake.

2. **Novikov, A., Trofimov, M. & Oseledets, I. (2016/2017). "Exponential Machines."** ICLR 2017 workshop. arXiv:1605.03795. https://arxiv.org/abs/1605.03795
   A predictor with every multiplicative feature interaction, ∏_k x_k^{i_k} with i_k∈{0,1}. In other words the leaves are [1, x_k] and the weight tensor is stored as a tensor train. It is trained with stochastic Riemannian optimisation, which beat SGD on the cores in their experiments. Random Gaussian initialisation of the cores slowed or froze training, which they attribute to vanishing/exploding gradients and to high-order terms dominating. Initialising the TT as a linear model, so that low-order terms dominate, fixed it (paper).
   *Relation:* This is the direct ancestor of our leaf = [1, embedding] and our near-identity init. Our null result for extra constant channels on internal bonds, and our observation that plain SGD is not optimiser-limited (exact ALS gives no gain), add to their SGD vs Riemannian comparison.

3. **Efthymiou, S., Hidary, J. & Leichenauer, S. (2019). "TensorNetwork for Machine Learning."** arXiv:1906.06329. https://arxiv.org/abs/1906.06329
   An MPS on full 28x28 images with cos/sin features, trained by autodiff with Adam (lr 1e-4, batch 50) on softmax cross-entropy. Results were ~98% on MNIST and ~88% on F-MNIST, with essentially no dependence on χ and training accuracy near 100%. On MNIST, cross-entropy and the original squared loss gave "no significant difference in terms of final accuracies" (paper).
   *Relation:* This agrees with our accuracy saturation in χ and with loss choice mattering little for image accuracy. It reports nothing on calibration or held-out log-loss, which is where we find that the losses differ sharply.

4. **Glasser, I., Pancotti, N. & Cirac, J. I. (2018/2020). "From probabilistic graphical models to generalized tensor networks for supervised learning."** IEEE Access 8 (2020). arXiv:1806.05964. https://arxiv.org/abs/1806.05964
   Introduces "generalized" TNs that can copy inputs: string-bond states (snake-SBS, 2D-SBS), entangled plaquette states (EPS) with translation-invariant 2x2 plaquettes, EPS-SBS, and CNN-snake-SBS. Training uses SGD on cross-entropy. All networks reach near 100% training accuracy for bond dimension >6. F-MNIST test accuracy: EPS-SBS 88.6%, snake-SBS 89.2%, CNN-snake-SBS 92.3% (paper). EPS-SBS reaches about 98.9% on MNIST (as tabulated by Meng et al., below). The authors write that "better regularization techniques or network architectures have to be developed".
   *Relation:* This agrees with our memorisation finding. It is an early instance of weight sharing (translation-invariant plaquettes) in image TNs. The 89% F-MNIST ceiling without a CNN matches our 89.7%.

5. **Liu, D., Ran, S.-J., Wittek, P., Peng, C., Blázquez García, R., Su, G. & Lewenstein, M. (2019). "Machine learning by unitary tensor network of hierarchical tree structure."** New J. Phys. 21, 073059. arXiv:1710.04833 (earlier title: "Machine Learning by Two-Dimensional Hierarchical Tensor Networks: A Quantum Information Theoretic Perspective on Deep Architectures"). https://arxiv.org/abs/1710.04833
   A 2-D hierarchical TTN of isometric ("unitary") tensors on 16x16 MNIST, built as one-vs-all classifiers and trained with a MERA-inspired environment/SVD update. Bond dimension was about 8-10. Results: 98% train, 95% test for 10 classes; binary CIFAR-10 (horses vs planes) on grayscale. Test accuracy fell for χ>4 with 1000 samples per class, an overfitting effect that more data removed (paper).
   *Relation:* This is the closest precursor to our 2-D Z-order binary TTN for images. Ours is unconstrained (non-isometric), trained end-to-end on 10 classes, shares weights and reaches higher accuracy (98.7%).

6. **Stoudenmire, E. M. (2018). "Learning relevant features of data with multi-scale tensor networks."** Quantum Sci. Technol. 3, 034003. arXiv:1801.00315. https://arxiv.org/abs/1801.00315
   Builds a layered tree of isometries without supervision. Each layer keeps the top eigenvectors of a reduced covariance ("density") matrix of the data features, chosen by a truncation-error cutoff ε. Only the top tensor is then trained for classification. Pixels are grouped in raster (row-by-row) order, and the author suggests 2-D grouping might work better. Results: MNIST 97.44% at ε=1e-3; 98.08% at ε=6e-4, with top bonds 328/444; 98.11% when supervised weights are mixed in. F-MNIST 88.97% test, 95.38% train (paper).
   *Relation:* Choosing bond dimensions from a data-Gram eigenspectrum is a close conceptual relative of our bond-spectrum / truncation analysis. The difference is that our spectrum uses both the state Gram and the environment Gram of a trained supervised model (balanced truncation), not the data covariance alone.

7. **Martyn, J., Vidal, G., Roberts, C. & Leichenauer, S. (2020). "Entanglement and Tensor Networks for Supervised Image Classification."** arXiv:2007.06082. https://arxiv.org/abs/2007.06082
   Asks what state the Stoudenmire–Schwab MPS has learned. The natural candidate, the sum of the class's training images, has a flat or slowly decaying Schmidt spectrum across the top/bottom half cut. That state would need χ≈N_train, so the χ=120 MPS cannot represent it. They then use "block product states" (a small PEPS or MPS inside each n×n block, product across blocks) trained with Adam on NLL plus a log-norm regulariser. With 2x2 blocks these reach 99.97% training accuracy. Test accuracy is only 94.7-95.5% on MNIST and 86.5-87.3% on F-MNIST (paper). The conclusion is that long-range entanglement may not be needed, but these models overfit badly.
   *Relation:* Their Schmidt-spectrum analysis of a data-defined state is the nearest precedent for our bond spectra. Ours applies a gauge-invariant spectrum to the trained model. Their result supports our memorisation finding and shows that patch/block leaves alone (with no cross-block bonds) are not enough.

8. **Cheng, S., Wang, L. & Zhang, P. (2021). "Supervised learning with projected entangled pair states."** Phys. Rev. B 103, 125117. arXiv:2009.09932. https://arxiv.org/abs/2009.09932
   A PEPS over the pixel grid with the label on the central tensor, trained with Adam on softmax cross-entropy. Tensors are initialised uniformly in [0, 0.01]. MNIST: PEPS best test 97.02% at D=5, training already 99.68% at D=2 and 99.99% at D=3. CNN-PEPS: 99.31%. PEPS clearly beats an MPS at equal D. F-MNIST: PEPS 88.3%, CNN-PEPS 91.2%, MLP 88.3% (paper).
   *Relation:* It supports 2-D geometry over 1-D at fixed bond dimension, and very fast memorisation at tiny D. Our TTN without a CNN (89.7% F-MNIST) is slightly above their pure PEPS.

9. **Cheng, S., Wang, L., Xiang, T. & Zhang, P. (2019). "Tree tensor networks for generative modeling."** Phys. Rev. B 99, 155131. arXiv:1901.02217. https://arxiv.org/abs/1901.02217
   A Born-machine TTN for (binarised) MNIST, with a 2-D tree layout. It gives better log-likelihood than an MPS because correlations decay polynomially in the tree rather than exponentially along a chain.
   *Relation:* This is the generative counterpart. It supports the 2-D tree over the snake MPS, and it connects to our "least-squares density" experiments (which are on text, not images).

10. **Sun, Z.-Z., Peng, C., Liu, D., Ran, S.-J. & Su, G. (2020). "Generative tensor network classification model for supervised machine learning."** Phys. Rev. B 101, 075135. arXiv:1903.10742. https://arxiv.org/abs/1903.10742
    One generative MPS per class, with classification by Hilbert-space fidelity. MNIST reaches 97.6% at χ=32 and F-MNIST about 88.2%. Training is reported to be much faster than a discriminative MPS (paper).
    *Relation:* A generative-classifier alternative. Its accuracy is comparable to discriminative TNs and below ours.

11. **Selvan, R. & Dam, E. B. (2020). "Tensor Networks for Medical Image Classification."** MIDL 2020, PMLR 121:721-732. arXiv:2004.10076. https://arxiv.org/abs/2004.10076. Follow-up: **Selvan, R., Ørting, S. & Dam, E. B. (2021). "Locally orderless tensor networks for classifying two- and three-dimensional medical images."** MELBA 2021:5. arXiv:2009.12280. https://arxiv.org/abs/2009.12280
    LoTeNet "squeezes" k×k patches into the feature dimension, summarises each patch with a small MPS into a vector, and stacks these layers hierarchically. Cross-entropy, Adam, χ=5. It is close to CNN AUCs on PCam (0.943 vs 0.96) and better on LIDC, with roughly 10x less GPU memory (paper).
    *Relation:* This is the closest precedent for patch leaves plus hierarchical aggregation, essentially a patch-leaf tree of MPS blocks. Our learned linear patch embedding with a constant channel, feeding a strictly multilinear tree, is a variation on it.

12. **Blagoveschensky, P. & Phan, A. H. (2020). "Deep convolutional tensor network."** NeurIPS 2020 workshop on Quantum Tensor Networks in ML. arXiv:2005.14506. https://arxiv.org/abs/2005.14506
    Stacks EPS layers with weight sharing (convolution-like) and locality. One EPS layer reaches 98.75% on MNIST and 89.38% on F-MNIST. Adding depth increases overfitting: F-MNIST drops to 87.65% with two layers and 75.94% with three. CIFAR-10 stays at 38.6-54.8%. All models reach about 100% training accuracy unless stopped early (paper).
    *Relation:* It matches our accuracies almost exactly with shared weights, and it documents the memorisation regime. It suggests that depth and sharing do not by themselves close the gap to CNNs, which agrees with our "shared vs unshared makes no difference".

13. **Meng, Y.-M., Zhang, J., Zhang, P., Gao, C. & Ran, S.-J. (2023). "Residual Matrix Product State for Machine Learning."** SciPost Phys. 14, 142. arXiv:2012.11841. https://arxiv.org/abs/2012.11841
    Uses the feature map φ(x)=(1, x). The "simple ResMPS" is exactly an MPS whose tensors have an identity slice, T[1]=I, plus a learned slice, so each site is "identity + update". With dropout, sResMPS reaches 98.98% on MNIST and 90.76% on F-MNIST; with ReLU, aResMPS reaches 99.00% / 91.46% (paper). The paper also tabulates earlier TN results: MPS 98.55/88, unitary tree TN 95, EPS-SBS 98.85/88.6, PEPS 88.3, CNN-PEPS 91.2.
    *Relation:* Its [1, x] leaves with an identity-plus-residual structure are essentially our copy-style near-identity init with a constant channel, so that part of our design is not new. Their linear sResMPS with dropout slightly beats our F-MNIST number, which suggests regularisation is the remaining lever.

14. **Chen, H. & Barthel, T. (2024). "Machine learning with tree tensor networks, CP rank constraints, and tensor dropout."** IEEE TPAMI 46, 7825. arXiv:2305.19440. https://arxiv.org/abs/2305.19440
    A 2-D TTN with branching ratio b=4 on 16x16 cos/sin pixel features, Born-rule class probabilities, NLL loss, and Adam with Gaussian init (σ=0.4). A full (unconstrained) TTN overfits: MNIST validation is stuck at 92-93% for m>4, and F-MNIST validation reaches only ~84% while training is ~100%. CP-rank-constrained tensors with tensor dropout reach 98.3% on MNIST and 90.3% on F-MNIST (paper).
    *Relation:* This is the most directly comparable modern TTN classifier. Our unconstrained, shared-weight patch-leaf TTN reaches 98.7 / 89.7 without CP constraints. The difference is likely the patch embedding and weight sharing, which counter the overfitting they see in full TTNs. We have not tested CP-rank or tensor-dropout regularisation.

15. **Kodama, N. X., Bocharov, A. & da Silva, M. P. (2022/2025). "Image Classification by Throwing Quantum Kitchen Sinks at Tensor Networks."** Phys. Rev. A 111, 012630 (2025). arXiv:2208.13895. https://arxiv.org/abs/2208.13895
    A TTN over random non-local ("quantum kitchen sink") features, trained with Adam. It imposes layer-wise weight sharing ("translational symmetry") on the TTN. Sharing hurt at χ=2. At χ=4 it was neutral to slightly better on 3-vs-5 MNIST (0.44% → 0.35% error), with large parameter savings (paper).
    *Relation:* This is a direct precedent for per-level weight sharing in a TTN classifier. Its "neutral at adequate χ" result agrees with our finding that sharing makes no difference.

16. **Nie, C., Chen, J. & Chen, Y. (2025). "Deep Tree Tensor Networks for Image Recognition."** arXiv:2502.09928, also a NeurIPS 2025 poster ("Deep Tree Tensor Networks"). https://arxiv.org/abs/2502.09928
    A tree-shaped multilinear network of "antisymmetric interacting modules" (two linear branches combined by a Hadamard product, no activations). It models feature interactions of order 2^L. Reported results: 99.30% MNIST, 92.36% F-MNIST, 95.0% CIFAR-10 (LayerNorm variant), and up to 82.4% ImageNet top-1. The base model uses BatchNorm during training (folded at inference); LayerNorm is optional (read from the arXiv HTML; not independently checked).
    *Relation:* This qualifies any claim that multilinear tree models are inherently capped near MLP accuracy. With wide channels, overlapping or mixing linear layers, normalisation and modern training, a polynomial tree reaches CNN-level accuracy. Our gap to the CNN (98.7 vs 99.3; 89.7 vs 92.6) is therefore probably architectural (one tree, narrow bonds, non-overlapping patches), not a consequence of multilinearity itself.

17. **Grant, E., Benedetti, M., Cao, S., Hallam, A., Lockhart, J., Stojevic, V., Green, A. G. & Severini, S. (2018). "Hierarchical quantum classifiers."** npj Quantum Inf. 4, 65. arXiv:1804.03680. https://arxiv.org/abs/1804.03680. Related: **Huggins, W., Patil, P., Mitchell, B., Whaley, K. B. & Stoudenmire, E. M. (2019). "Towards quantum machine learning with tensor networks."** arXiv:1803.11537 (journal version, believed Quantum Sci. Technol. 2019, not verified). https://arxiv.org/abs/1803.11537
    TTN- and MERA-shaped unitary circuits as classifiers (Iris, MNIST binary tasks), and tree/MPS circuits for discriminative and generative learning.
    *Relation:* These are the MERA/TTN "quantum" lineage. Their models are unitary and low-χ, and they are not competitive with our classical, unconstrained TTN. They are background only.

18. **Wall, M. L. & D'Aguanno, G. (2021). "Tree-tensor-network classifiers for machine learning: From quantum-inspired to quantum-assisted."** Phys. Rev. A 104 (2021). arXiv:2104.02249. https://arxiv.org/abs/2104.02249. Also **Reyes, J. & Stoudenmire, E. M. (2021). "Multi-scale tensor network architecture for machine learning."** Mach. Learn.: Sci. Technol. 2(3) (2021). arXiv:2001.08286. https://arxiv.org/abs/2001.08286
    The first uses unsupervised TTN isometries as a feature extractor followed by a linear classifier (MNIST, human activity recognition). The second coarse-grains with wavelets (MERA-like layers) and then trains an MPS by DMRG.
    *Relation:* More hierarchical/MERA-style variants. Neither changes the accuracy picture.

### 2.2 Expressive power and inductive bias

19. **Cohen, N., Sharir, O. & Shashua, A. (2016). "On the Expressive Power of Deep Learning: A Tensor Analysis."** COLT 2016, PMLR 49:698-728. arXiv:1509.05009. https://arxiv.org/abs/1509.05009
    Convolutional arithmetic circuits (ConvACs: locally applied linear maps, multiplicative pooling, weight sharing) are equivalent to hierarchical Tucker decompositions, i.e. TTNs, while shallow ones correspond to CP. Almost all functions realised by a polynomial-size deep ConvAC need exponential size when shallow.
    *Relation:* Our image model (patch embedding, then a binary product-pooling tree with per-level shared linear maps) is a ConvAC/HT model. The theory therefore applies directly, and our model is not a new architecture class.

20. **Cohen, N. & Shashua, A. (2016). "Convolutional Rectifier Networks as Generalized Tensor Decompositions."** ICML 2016, PMLR 48:955-963. arXiv:1603.00162. https://arxiv.org/abs/1603.00162
    Replacing products with ReLU/max-pooling gives "generalized" tensor decompositions. Depth efficiency is weaker for rectifier networks than for ConvACs.
    *Relation:* This is the formal link between our multilinear TTN and the CNN baseline. Greater depth efficiency does not imply better learnability, and our CNN still wins.

21. **Cohen, N. & Shashua, A. (2017). "Inductive Bias of Deep Convolutional Networks through Pooling Geometry."** ICLR 2017. arXiv:1605.06743. https://arxiv.org/abs/1605.06743
    Separation rank across a partition measures the correlations a network can model. Pooling geometry decides which partitions can get exponential separation rank. Contiguous pooling favours interleaved partitions over coarse ones (left/right, top/bottom), which suits natural images.
    *Relation:* Our Z-order tree is a contiguous pooling geometry. Our per-bond spectra are empirical measurements of exactly these separation ranks (bond usage) for the canonical tree partitions.

22. **Levine, Y., Yakira, D., Cohen, N. & Shashua, A. (2018). "Deep Learning and Quantum Entanglement: Fundamental Connections with Implications to Network Design."** ICLR 2018. arXiv:1704.01552. https://arxiv.org/abs/1704.01552
    Maps ConvACs to TNs. The entanglement (correlation) a network can support across a partition is bounded by a min-cut over its channel widths, so per-layer widths control the inductive bias. The authors confirm this empirically on ReLU ConvNets.
    *Relation:* This is the theoretical basis for reading bond dimension as correlation capacity across a cut. It agrees with our finding that width χ is a main lever for text. For images, accuracy saturates at χ~16, which suggests the required cut ranks are small.

23. **Levine, Y., Sharir, O., Cohen, N. & Shashua, A. (2019). "Quantum Entanglement in Deep Learning Architectures."** Phys. Rev. Lett. 122, 065301. arXiv:1803.09780. https://arxiv.org/abs/1803.09780
    Deep convolutional and recurrent networks reuse information (overlapping/copying), which lets them support volume-law entanglement, beyond what a TTN or MPS of polynomial χ can.
    *Relation:* It explains a structural limit of strict trees like ours (no input reuse or overlap) relative to CNNs, and why generalized TNs with copying (Glasser; DCTN) and overlapping models can do better.

24. **Khrulkov, V., Novikov, A. & Oseledets, I. (2018). "Expressive power of recurrent neural networks."** ICLR 2018. arXiv:1711.00811. https://arxiv.org/abs/1711.00811
    Tensor-train ("recurrent TT") networks correspond to multiplicative RNNs. Emulating them with a shallow CP network needs exponentially larger width, the RNN analogue of Cohen et al.
    *Relation:* Our shared-core chain is exactly a recurrent TT network with shared cores. This is its expressivity theory (more relevant to the text half of the study).

25. **Khrulkov, V., Hrinchuk, O. & Oseledets, I. (2019). "Generalized Tensor Models for Recurrent Neural Networks."** ICLR 2019. arXiv:1901.10801. https://arxiv.org/abs/1901.10801
    Extends the result to RNNs with ReLU-style nonlinearities, which keep universality and depth efficiency.
    *Relation:* Background for comparing the multilinear chain against nonlinear sequence models.

26. **Levine, Y., Sharir, O., Ziv, A. & Shashua, A. (2017). "Benefits of Depth for Long-Term Memory of Recurrent Networks"** (arXiv v1 title: "On the Long-Term Memory of Deep Recurrent Networks"). arXiv:1710.09431. https://arxiv.org/abs/1710.09431
    Defines the Start-End separation rank of recurrent arithmetic circuits. A shallow RAC's rank is bounded by its width (independent of length); deep RACs reach combinatorially higher rank. The deep case was posed as a conjecture, later proved in arXiv:2003.10163.
    *Relation:* Our chain's bond χ caps exactly this Start-End rank. Our finding that the χ=64 chain uses nearly its whole bond dimension is consistent with long-range memory being rank-limited.

27. **Glasser, I., Sweke, R., Pancotti, N., Eisert, J. & Cirac, J. I. (2019). "Expressive power of tensor-network factorizations for probabilistic modeling."** NeurIPS 2019. arXiv:1907.03741 (subtitle: "with applications from hidden Markov models to quantum machine learning"). https://arxiv.org/abs/1907.03741
    Proves unbounded separations in required bond dimension between non-negative MPS (≈HMMs), real/complex Born machines and locally purified states.
    *Relation:* Relevant to our density formulation, where q is a signed multilinear "least-squares density" rather than a Born or non-negative model. That parameterisation is not covered by these separations.

28. **Convy, I., Huggins, W., Liao, H. & Whaley, K. B. (2022). "Mutual information scaling for tensor network machine learning."** Mach. Learn.: Sci. Technol. (2022), doi:10.1088/2632-2153/ac44a9. arXiv:2103.00105. https://arxiv.org/abs/2103.00105
    Data mutual information across a bipartition lower-bounds the entanglement a probabilistic TN classifier needs. MI is estimated by logistic regression. Tiny Images shows clear boundary-law MI scaling. MNIST looks more like a strongly correlated (volume-law-ish) Gaussian model that bends over, so the evidence there is less clear (paper).
    *Relation:* This is the closest precedent for our "bond spectra vs plug-in MI of the data" comparison. They measure MI only, while we compare it against what the trained model's bonds actually use. Their MNIST result is a caution against assuming a low-entanglement area law for MNIST.

29. **Alexander, Y., De La Vega, N., Razin, N. & Cohen, N. (2023). "What Makes Data Suitable for a Locally Connected Neural Network? A Necessary and Sufficient Condition Based on Quantum Entanglement."** NeurIPS 2023. arXiv:2303.11249. https://arxiv.org/abs/2303.11249
    A locally connected network (and its TN equivalent) can fit a distribution accurately iff the data have low entanglement under the canonical partitions of the tree. The paper also proposes a feature-reordering preprocessing that lowers this entanglement.
    *Relation:* This gives a formal rationale for our leaf-placement results: on text, putting the most recent byte next to the root helps, and leaf ablation by position is informative. It also suggests reordering leaves to minimise cut entanglement as a principled follow-up.

30. **Razin, N., Maman, A. & Cohen, N. (2022). "Implicit Regularization in Hierarchical Tensor Factorization and Deep Convolutional Neural Networks."** ICML 2022, PMLR 162:18422-18462. arXiv:2201.11729. https://arxiv.org/abs/2201.11729
    Gradient descent on hierarchical tensor factorizations (TTNs) is implicitly biased toward low hierarchical tensor rank, which for ConvACs means a bias toward locality.
    *Relation:* It predicts what our bond spectra should show under SGD (low effective rank). For the text chain it is somewhat at odds with our observation that the χ=64 chain fills its bond dimension, which may reflect data that is genuinely high-rank across cuts.

31. **Khavari, B. & Rabusseau, G. (2021). "Lower and Upper Bounds on the VC-Dimension of Tensor Network Models"** (NeurIPS 2021 title: "Lower and Upper Bounds on the Pseudo-Dimension of Tensor Network Models"). arXiv:2106.11827. https://arxiv.org/abs/2106.11827
    VC/pseudo-dimension of any linear TN model is O(N_params · log #nodes), with a bound for MPS classifiers as a function of bond dimension.
    *Relation:* Parameter-count capacity bounds are consistent with weight sharing reducing capacity, but our "sharing makes no difference" result shows these bounds are loose in practice.

### 2.3 Training issues: memorisation, initialisation, loss, calibration

32. **Barratt, F., Dborin, J. & Wright, L. (2021/2022). "Improvements to Gradient Descent Methods for Quantum Tensor Network Machine Learning."** NeurIPS 2021 workshop on Quantum Tensor Networks in ML. arXiv:2203.03366. https://arxiv.org/abs/2203.03366
    Gradient-trained TNs suffer exploding or vanishing gradients from naive initialisation. The paper proposes "copy node" initialisation, which replaces a fraction of nodes with copy (generalised identity) tensors to get a well-scaled effective linear map, plus a gradient-based bond-dimension regulariser.
    *Relation:* Our copy-style near-identity init is essentially this idea, so it is not new. Our log-domain, normalised contraction addresses the same exploding/vanishing-product problem at the forward-pass level.

33. **Strashko, A. & Stoudenmire, E. M. (2022). "Generalization and Overfitting in Matrix Product State Machine Learning Architectures."** arXiv:2208.04372. https://arxiv.org/abs/2208.04372
    On synthetic data that an MPS can represent exactly, test error has a minimum at an optimal χ* and overfitting appears at larger χ. On more complex data overfitting is weaker, and on MNIST they "do not find any signatures of overfitting" in test accuracy as χ grows (paper).
    *Relation:* This agrees with our finding that accuracy saturates and does not degrade. Our held-out log-loss blowing up under cross-entropy shows that memorisation is still there and hurts probabilistic quality even when accuracy is flat.

34. **Hui, L. & Belkin, M. (2021). "Evaluation of Neural Architectures Trained with Square Loss vs Cross-Entropy in Classification Tasks."** ICLR 2021. arXiv:2006.07322. https://arxiv.org/abs/2006.07322
    Across NLP, speech and vision benchmarks, square loss matches or beats cross-entropy on accuracy. Cross-entropy has a slight edge in vision, and square loss is less sensitive to initialisation.
    *Relation:* Our image results (similar accuracy, better calibration with squared loss) agree. Our text results (log-loss far better in bits per byte) are not a contradiction, because there the metric is log-loss itself and the output space is 73-way next-symbol prediction. Squared loss does not optimise that metric.

35. **Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). "On Calibration of Modern Neural Networks."** ICML 2017. arXiv:1706.04599. https://arxiv.org/abs/1706.04599
    High-capacity networks trained with NLL become overconfident: NLL overfits while accuracy does not. Temperature scaling fixes much of this.
    *Relation:* Our TN finding (log-loss TTNs memorise, held-out log-loss blows up, squared loss is better calibrated) is the same phenomenon in a multilinear model. Temperature scaling is an obvious missing baseline for us.

### 2.4 Surveys and cross-references

36. **Sengupta, R., Adhikary, S., Oseledets, I. & Biamonte, J. (2022). "Tensor networks in machine learning."** European Mathematical Society Magazine 126, 4-12. arXiv:2207.02851. https://arxiv.org/abs/2207.02851
    A short survey of TN models as learners and of TN factorisation of data.

37. **Miller, J., Rabusseau, G. & Terilla, J. (2021). "Tensor Networks for Probabilistic Sequence Modeling."** AISTATS 2021, PMLR 130:3079-3087. arXiv:2003.01039. https://arxiv.org/abs/2003.01039
    The uniform MPS (one shared core) as a sequence model, with O(log n)-depth parallel evaluation and regex-conditioned sampling.
    *Relation:* This is the text-side precedent for our shared-core chain (it belongs to the text review, listed here for cross-reference).

38. **Chrysos, G. G., Moschoglou, S., Bouritsas, G., Panagakis, Y., Deng, J. & Zafeiriou, S. (2020). "Π-nets: Deep Polynomial Neural Networks."** CVPR 2020, pp. 7325-7335. arXiv:2003.03828. https://arxiv.org/abs/2003.03828
    The output is a high-order polynomial of the input, built from Hadamard products and skip connections. It gives good results without activation functions on images, audio and graphs.
    *Relation:* Like DTTN, it shows that multilinear/polynomial models can be competitive on images once given CNN-style width and structure. That is the comparison class our "TTN vs CNN" gap should be read against.

Also verified but only peripherally relevant: Ran, S.-J. (2019), "Bayesian Tensor Network with Polynomial Complexity for Probabilistic Machine Learning," arXiv:1912.12923 (tree-structured BTN for image recognition; ~86.9% F-MNIST per Meng et al.'s table). Wright, L. et al. (2022), "Deterministic Tensor Network Classifiers," arXiv:2205.09768 (MNIST/F-MNIST without variational training).

## 3. Gaps / what seems new in our study

The following have clearly been done before, and we should not claim them:
- **Accuracy.** Pure-TN classifiers at ~98-99% MNIST and ~88-91% F-MNIST are well established: Stoudenmire & Schwab; Efthymiou; Glasser; Cheng (PEPS); DCTN; ResMPS; Chen & Barthel. Our 98.7 / 89.7 sits at the top of that range but does not exceed it. Linear sResMPS with dropout (99.0 / 90.8) and low-rank TTN with dropout (98.3 / 90.3) are equal or better. CNN-hybrid TNs and DTTN do much better.
- **Memorisation.** Near-100% training accuracy at small χ, with test accuracy saturating early, is reported in Glasser, Cheng (PEPS), Martyn, DCTN, Chen & Barthel and Liu. Accuracy not degrading with χ on MNIST matches Efthymiou and Strashko & Stoudenmire.
- **2-D trees, patch leaves and weight sharing.** 2-D hierarchical trees (Liu; Chen & Barthel; Cheng 2019), patch/block leaves (LoTeNet; Martyn's block product states; EPS/DCTN) and weight sharing (EPS translation-invariant plaquettes; DCTN; Kodama's layer-wise TTN sharing, neutral at χ=4) all exist. The architecture as a whole is a weight-shared ConvAC (Cohen, Sharir & Shashua 2016).
- **Leaves and initialisation.** Leaves with a constant channel [1, x] and identity/copy-style initialisation are in Novikov et al. (Exponential Machines), ResMPS and Barratt et al.
- **Loss and accuracy.** Efthymiou found that squared loss vs cross-entropy makes little difference to TN image accuracy.

The following seem new, or at least under-explored. We found no prior TN paper on each, but our search was not exhaustive:
- **Calibration of TN classifiers.** We found no paper that measures calibration or held-out log-loss of TN image classifiers, or that contrasts squared loss with log-loss on that axis. The literature reports accuracy only. Our result is that log-loss TTNs are badly overconfident while squared loss is better calibrated. It matches the general picture for neural nets (Guo et al. 2017; Hui & Belkin 2021) but appears undocumented for TNs. A temperature-scaling baseline would strengthen it.
- **Gauge-invariant bond analysis of a trained supervised model.** Prior analyses use the Schmidt spectrum of a data-defined state (Martyn et al.), data-covariance eigenvalues for unsupervised truncation (Stoudenmire 2018), data MI scaling (Convy et al.) or theoretical min-cut bounds (Levine et al.). We found none that computes, for a trained model, the singular values of G^{1/2}E^{1/2} (state Gram × environment Gram, i.e. the Schmidt spectrum under the product of marginals) and checks it with a balanced-truncation test of held-out loss. Putting that next to the data's MI is a natural empirical test of the Levine / Alexander et al. theory.
- **Images vs text in the same framework.** A controlled comparison where images saturate at χ~16 and are insensitive to sharing, while text needs χ≥128, needs weight sharing with per-position readout and needs the most recent byte near the root. That contrast directly illustrates the "low cut entanglement" vs "high cut entanglement" distinction of Alexander et al. and Convy et al., and we have not seen it drawn empirically.
- **SGD vs exact ALS.** Our finding that SGD is not optimiser-limited relative to exact ALS adds to the scattered evidence (Novikov et al.: Riemannian beats SGD; Efthymiou: autodiff matches DMRG accuracy) without contradicting it.

Open threats to novelty and interpretation:
- **The CNN gap.** DTTN (2025) and Π-nets show multilinear/polynomial models can match CNNs on images. Our gap should be attributed to the strict single-tree, non-overlapping, narrow-bond architecture, not to multilinearity.
- **Untested regularisers.** Our χ-saturation and memorisation results could change under the CP-rank constraints and tensor dropout of Chen & Barthel, or the dropout of ResMPS. We have not tested either.
