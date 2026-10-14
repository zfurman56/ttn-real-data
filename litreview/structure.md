# Literature review: tensor networks as probes of data structure, and what trained TNs learn

## 1. Overview

There is a well-established line of work that uses many-body ideas (entanglement entropy, area and volume laws, mutual-information (MI) scaling) to ask which tensor network (TN) geometry suits a dataset. Its main empirical claims fit our results. Simple image datasets (MNIST, Fashion-MNIST) are close to boundary/area-law scaling and need little bond dimension (Lu et al.; Convy et al.; Martyn et al.). Natural-language text has power-law two-point MI (Ebeling & Pöschel; Lin & Tegmark) and near-volume-law bipartite MI (Lu et al.; Chen et al. 2025), so 1-D area-law TNs should be bond-dimension hungry on text.

On the theory side, the Cohen/Shashua/Levine group showed that the topology of a tree/hierarchical network fixes which partitions it can entangle. This is the "pooling geometry" argument, and it predicts that the choice of tree matters. Razin, Maman and Cohen showed that gradient descent on (hierarchical) tensor factorisations from small init greedily grows (hierarchical) rank, which is the closest theory to a "rank over training" study.

Interpretability work on *trained* TNs mostly reads entanglement spectra of canonical-form (Born-machine / normalised) states, mostly on MNIST-type classifiers and sentiment text. It reports that entanglement rises during training and that small bond dimension usually suffices for classification. Our gauge-invariant bond spectrum (singular values of G^{1/2}E^{1/2}, i.e. state Gram times environment Gram) is in substance the Hankel singular value / balanced-truncation construction from control theory and weighted-automata minimisation (Moore 1981; Balle, Panangaden & Precup 2019). Applying it to trained TN language models, weighted by the data, and reporting held-out loss against kept rank seems to be rare in the TN-ML literature, though not a new idea in itself.

## 2. Works (most relevant first)

All entries below were checked against their arXiv abstract page or publisher listing (title, authors, year, venue).

### A. Correlation / entanglement structure of classical data measured for TNs

1. **Lu, Kanász-Nagy, Kukuljan, Cirac. "Tensor networks and efficient descriptions of classical data."** arXiv:2103.06872 (2021); Phys. Rev. A 111, 032409 (2025). https://arxiv.org/abs/2103.06872
   They estimate how the MI between a subregion and its complement scales with subregion size, using neural MI estimators. Simple image datasets come out close to area law (complex ones such as CIFAR-10 exceed it). Wikipedia text shows power-law growth with an exponent near volume law (~0.82), so 1-D TNs are unlikely to describe text efficiently.
   *Relation:* This is the most direct prior work. It predicts what we see: text TNs keep gaining from larger chi (chi=256 still improving, and the chi=64 chain uses almost all of its bonds), while image TNs saturate at chi~16. Our analysis adds evidence from *trained* models (truncation curves) rather than data-side MI estimates.

2. **Convy, Huggins, Liao, Whaley. "Mutual information scaling for tensor network machine learning."** Mach. Learn.: Sci. Technol. 3, 015017 (2022); arXiv:2103.00105. https://arxiv.org/abs/2103.00105
   They show that the MI across a cut lower-bounds the entanglement a probabilistic TN classifier needs. They estimate MI with a logistic-regression method (validated on Gaussians) and find boundary-law scaling in Tiny Images; MNIST is also analysed.
   *Relation:* This supplies the formal link (data MI bounds the required bond dimension) that justifies comparing our plug-in MI vs lag with bond usage. They did not study text or trained-model truncation.

3. **Martyn, Vidal, Roberts, Leichenauer. "Entanglement and tensor networks for supervised image classification."** arXiv:2007.06082 (2020). https://arxiv.org/abs/2007.06082
   For MNIST MPS classifiers they show that a natural "candidate state" built from the training set is far too entangled to be approximated by the networks used in prior work. Block-structured, low-entanglement TNs still fit the training data very well but overfit.
   *Relation:* Agrees with our image findings: accuracy saturates at small chi, the models memorise the training set, and held-out generalisation, not capacity, is the bottleneck.

4. **Lin & Tegmark. "Critical behavior in physics and probabilistic formal languages."** Entropy 19, 299 (2017); arXiv:1606.06737 (arXiv title "Criticality in Formal Languages and Statistical Physics"). https://arxiv.org/abs/1606.06737
   Two-symbol MI decays exponentially for probabilistic regular grammars / Markov processes and can decay as a power law for context-free (hierarchical) grammars. Natural-language corpora show power-law MI.
   *Relation:* Our "plug-in MI vs lag" measurement repeats their analysis on TinyStories bytes. Their result implies that a uniform MPS (= weighted finite automaton, a regular-language model) has exponentially decaying correlations asymptotically. With a 16-byte context this is not the binding constraint, which fits our "longer context = null" result.

5. **Ebeling & Pöschel. "Entropy and long-range correlations in literary English."** Europhys. Lett. 26(4), 241–246 (1994); arXiv:cond-mat/0204108 (preprint chao-dyn/9309005). https://arxiv.org/abs/cond-mat/0204108
   This is the classic measurement of letter-pair MI and block entropies in Moby Dick and Grimm's tales. It finds power-law scaling and correlations reaching a few hundred letters.
   *Relation:* This is the original source for character-level MI decay in text. Our MI-vs-lag curve is a re-measurement, not a new finding.

6. **Chen, Mayné i Comas, Jin, Luo, Soljačić. "L²M: Mutual information scaling law for long-context language modeling."** arXiv:2503.04725 (2025). https://arxiv.org/abs/2503.04725
   They measure *bipartite* MI (past block vs future block) in natural language and find power-law growth distinct from two-point MI decay. From this they derive a lower bound on how a model's history state must grow with context length, checked on transformers and SSMs.
   *Relation:* This gives the modern version of the "state size must grow" argument. A uniform MPS has a fixed chi-dimensional state, so the bound gives one explanation of why chi is our main lever on text. We have not tested whether the needed chi grows with context length.

7. **Shen. "Mutual information scaling and expressive power of sequence models."** arXiv:1905.04271 (2019). https://arxiv.org/abs/1905.04271
   Shows that MI in RNNs (including LSTMs) decays exponentially with distance while Transformers can capture power-law MI more efficiently.
   *Relation:* This is the same argument applied to our shared-core chain (a linear second-order RNN). With a short (16-byte) context, our transformer baseline (1.19 bpb) is *not* better than the chi>=128 chain, consistent with long-range MI not mattering at this context length.

8. **Zhang, Ya-Hui. "Entanglement entropy of target functions for image classification and convolutional neural network."** arXiv:1710.05520 (2017). https://arxiv.org/abs/1710.05520
   Argues that target functions of reasonable image-classification problems obey a sub-volume (boundary-type) entanglement bound and draws CNN-width implications.
   *Relation:* This is an early theoretical counterpart to our "images saturate at chi~16" observation.

9. **Dymarsky & Pavlenko. "Tensor network to learn the wavefunction of data."** arXiv:2111.08014 (2021); Phys. Rev. Research 4, 043111 (2022). https://arxiv.org/abs/2111.08014
   They train an MPS to classify and generate MNIST and treat it as the "wavefunction" of all plausible digit images. They then characterise it with entanglement entropy, Hamming distances and effective dimension.
   *Relation:* An example of using a trained TN as an instrument for dataset structure (the data's own entanglement), which is what our structure analysis aims at for text.

10. **Ruderman & Bialek. "Statistics of natural images: Scaling in the woods."** Phys. Rev. Lett. 73, 814 (1994). https://link.aps.org/doi/10.1103/PhysRevLett.73.814
    The classic result that natural images have scale-invariant statistics and power-law spectra.
    *Relation:* This is background for image correlation structure. MNIST and Fashion-MNIST are far simpler than natural images, which is consistent with the low chi our image models need.

### B. Network geometry vs. which correlations it can carry

11. **Cohen & Shashua. "Inductive bias of deep convolutional networks through pooling geometry."** ICLR 2017; arXiv:1605.06743. https://arxiv.org/abs/1605.06743
    For convolutional arithmetic circuits, which are hierarchical (tree) tensor decompositions, they show that separation rank across a partition is set by the pooling geometry. Contiguous pooling favours interleaved partitions, and other geometries favour other partitions.
    *Relation:* This is the theoretical basis for our finding that *where* leaves sit in the tree matters (most-recent byte next to the root helps). Our result is an empirical text-domain instance of this known principle.

12. **Levine, Yakira, Cohen, Shashua. "Deep learning and quantum entanglement: Fundamental connections with implications to network design."** ICLR 2018; arXiv:1704.01552. https://arxiv.org/abs/1704.01552
    Maps ConvACs to TNs and shows that the entanglement a network can express across a cut is bounded by a min-cut over its channel widths (bond dimensions).
    *Relation:* This gives the "bond dimension along the root path bounds the correlations" picture that underlies our chain vs balanced vs recency-tree comparison.

13. **Levine, Sharir, Cohen, Shashua. "Quantum entanglement in deep learning architectures."** Phys. Rev. Lett. 122, 065301 (2019); arXiv:1803.09780. https://arxiv.org/abs/1803.09780
    Shows that information reuse (overlapping, weight-shared recurrent/convolutional structure) raises entanglement capacity, up to volume law, relative to tree-like TNs.
    *Relation:* This is a plausible explanation for why the shared-core chain with a prediction at every position beats unshared trees on text. Information reuse across positions adds capacity a single tree lacks. Whether reuse or sharing is the mechanism is an open question for our study.

14. **Alexander, De La Vega, Razin, Cohen. "What makes data suitable for a locally connected neural network? A necessary and sufficient condition based on quantum entanglement."** NeurIPS 2023; arXiv:2303.11249. https://arxiv.org/abs/2303.11249
    Proves that locally connected networks can fit a distribution iff its "quantum entanglement" across canonical feature partitions is low. Proposes a feature re-ordering preprocessing that lowers that entanglement.
    *Relation:* Very close in spirit to our leaf-placement/recency-tree experiments. Their re-ordering is a principled way to choose leaf order that we could compare against our hand-designed "recency" tree.

15. **Silvi, Giovannetti, Montangero, Rizzi, Cirac, Fazio. "Homogeneous binary trees as ground states of quantum critical Hamiltonians."** Phys. Rev. A 81, 062335 (2010); arXiv:0912.0466. https://arxiv.org/abs/0912.0466
    Shows that uniform binary-tree tensor states have power-law two-point correlations. Tree distance grows like log(lag), whereas MPS correlations decay exponentially.
    *Relation:* This is the theory for "trees can carry power-law correlations, chains cannot". In our data, unshared balanced trees do *not* beat the shared chain on text. With a 16-byte context, asymptotic correlation decay is not what limits performance.

16. **Vidal. "Class of quantum many-body states that can be efficiently simulated" (MERA).** Phys. Rev. Lett. 101, 110501 (2008); arXiv:quant-ph/0610099. https://arxiv.org/abs/quant-ph/0610099
    Introduces MERA, a tree-plus-disentanglers network that captures critical (log-violated area law) correlations efficiently.
    *Relation:* This is the standard "next step beyond TTN" for critical/power-law data. We did not try disentanglers.

17. **Gallego & Orús. "Language design as information renormalization."** SN Computer Science 3, 140 (2022); arXiv:1708.01525. https://arxiv.org/abs/1708.01525
    Interprets syntactic MERGE as coarse-graining and argues that tree/MERA-like TN language models reproduce slowly decaying correlations in language.
    *Relation:* This is the linguistic motivation for tree TNs on text. Our evidence that unshared trees act like smoothed n-grams is a negative empirical data point for this picture at the byte level and with a short context.

### C. What trained TNs learn: spectra, entanglement, truncation, gauge

18. **Liu, Ran, Wittek, Peng, Blázquez García, Su, Lewenstein. "Machine learning by unitary tensor network of hierarchical tree structure."** New J. Phys. 21, 073059 (2019); arXiv:1710.04833. https://arxiv.org/abs/1710.04833
    They train 2-D hierarchical (tree) TNs on MNIST/CIFAR with a MERA-style algorithm. They read entanglement entropy and fidelity of the trained class states, and fix bond dimension at the smallest value reaching the target accuracy.
    *Relation:* This is the closest prior work to our 2-D Z-order image TTN, and it also finds that small bond dimension suffices. Their analysis uses unitary/isometric (canonical) gauge; ours uses a data-weighted gauge-invariant spectrum.

19. **Anagiannis & Cheng. "Entangled q-convolutional neural nets."** Mach. Learn.: Sci. Technol. 2, 045026 (2021); arXiv:2103.11785. https://arxiv.org/abs/2103.11785 (DOI 10.1088/2632-2153/ac2800)
    For a CNN-like model with a TN description, trained on MNIST/Fashion-MNIST, each label is a quantum state. Entanglement entropy across left/right and up/down cuts rises during training and is negatively correlated with the cost.
    *Relation:* This is the main precedent for tracking "entanglement over training" on the same image datasets. A rank-over-training curve for our TTNs would be a direct comparison.

20. **Tangpanitanon, Mangkang, Bhadola, Minato, Angelakis, Chotibut. "Explainable natural language processing with matrix product states."** New J. Phys. 24, 053032 (2022); arXiv:2112.08628. https://arxiv.org/abs/2112.08628
    They map recurrent arithmetic circuits (linear multiplicative RNNs, our shared-core-chain family) to MPS and use entanglement entropy to analyse sentiment models. Entanglement saturates, so beyond a small bond dimension accuracy stops improving.
    *Relation:* Same model class as our shared-core chain, but on a classification task. Our next-byte LM result (chi=64 needs nearly all its bonds, and performance still improves at chi=256) is the opposite regime, as the near-volume-law MI of text predicts.

21. **Bradley, Stoudenmire, Terilla. "Modeling sequences with quantum states: a look under the hood."** Mach. Learn.: Sci. Technol. 1, 035008 (2020); arXiv:1910.07425. https://arxiv.org/abs/1910.07425
    Explains how DMRG-style training of an MPS Born machine builds the model from reduced density matrices and their spectra (SVD truncation as the learning step). Gives generalisation estimates on the even-parity dataset.
    *Relation:* Here the truncated spectrum *is* the learning mechanism, which is a conceptual precursor to our truncation test. Our G^{1/2}E^{1/2} spectrum plays the role of their reduced-density spectra for a model that is not a normalised Born machine.

22. **Balle, Panangaden, Precup. "Singular value automata and approximate minimization."** Math. Struct. Comput. Sci. 29, 1444–1478 (2019); arXiv:1711.05994. https://arxiv.org/abs/1711.05994
    Defines an SVD of the (infinite) Hankel matrix of a weighted automaton via its forward/backward Gramians, a canonical form from it, and approximate minimisation by truncation with error bounds.
    *Relation:* Our shared-core chain is a WFA with a readout, and our "state Gram x environment Gram" spectrum is essentially this Hankel singular-value construction (data-weighted rather than l2 over all strings). This prior art should be cited for the method.

23. **Moore. "Principal component analysis in linear systems: Controllability, observability, and model reduction."** IEEE Trans. Automatic Control AC-26(1), 17–32 (1981). https://doi.org/10.1109/TAC.1981.1102568 (DOI recalled from memory, not confirmed by the check; bibliographic details confirmed through secondary listings)
    Introduces balanced truncation: the Hankel singular values are the square roots of the eigenvalues of the product of the controllability and observability Gramians, and the low ones are truncated.
    *Relation:* Our "balanced-truncation test" is this method applied per TN bond.

24. **Evenbly. "Gauge fixing, canonical forms and optimal truncations in tensor networks with closed loops."** Phys. Rev. B 98, 085155 (2018); arXiv:1801.05390. https://arxiv.org/abs/1801.05390
    Uses environment-based gauge fixing to define canonical forms and optimal single-bond truncations for general networks.
    *Relation:* This is the standard TN reference for "truncate a bond optimally using both sides' environments". On a tree our construction is the loop-free special case with data-weighted environments.

25. **Chahine, Nazari, Rus, Rusch. "The curious case of in-training compression of state space models."** arXiv:2510.02823 (2025). https://arxiv.org/abs/2510.02823
    Tracks Hankel singular values of linear SSMs *during training* and applies balanced truncation mid-training. Starting large and shrinking beats training small from the start.
    *Relation:* This is a very recent, closely analogous use of balanced truncation as a rank-over-training diagnostic and compression step, for a linear recurrent model similar to our shared-core chain. It is worth comparing against directly.

26. **Convy & Whaley. "Interaction decompositions for tensor network regression."** Mach. Learn.: Sci. Technol. 3, 045027 (2022); arXiv:2208.06029. https://arxiv.org/abs/2208.06029
    Decomposes trained tensor-ring/TTN regressors on (Fashion-)MNIST by polynomial interaction degree. They find standard models use their degrees inefficiently, and a model restricted to a small subset of degrees matches or beats the full model.
    *Relation:* This is a different "what did it learn" decomposition from bond spectra. Our leaf-ablation-by-position analysis is a coarse cousin; an interaction-degree breakdown on text would test the "smoothed n-gram" interpretation of unshared trees directly.

27. **Strashko & Stoudenmire. "Generalization and overfitting in matrix product state machine learning architectures."** arXiv:2208.04372 (2022). https://arxiv.org/abs/2208.04372
    On synthetic data an MPS models exactly, larger models overfit. On MNIST they see little or no overfitting.
    *Relation:* Partly in tension with our finding that image TTNs memorise the training set and that log-loss makes held-out loss blow up. The difference may come from loss, shared weights, or 4x4-patch leaves.

28. **Pozas-Kerstjens, Hernández-Santana, Pareja Monturiol, Castrillón López, Scarpa, González-Guillén, Pérez-García. "Privacy-preserving machine learning with tensor networks."** Quantum 8, 1425 (2024); arXiv:2202.12319. https://arxiv.org/abs/2202.12319
    They introduce a canonical form for MPS that also fixes the residual gauge left by SVD-based forms, and use it to argue that trained TN parameters leak nothing beyond the learned function.
    *Relation:* This supports our decision to analyse only gauge-invariant quantities. Raw trained cores carry arbitrary gauge (and our copy-style init picks a particular one).

29. **Stoudenmire. "Learning relevant features of data with multi-scale tensor networks."** Quantum Sci. Technol. 3, 034003 (2018); arXiv:1801.00315. https://arxiv.org/abs/1801.00315
    Builds a tree TN layer by layer, unsupervised, by keeping the leading eigenvectors of data-reduced density matrices (a covariance-style coarse-graining). Only the top layer is trained supervised; results on MNIST and Fashion-MNIST.
    *Relation:* This is a data-side truncation of a TTN, and the closest prior "which directions on each bond carry the data" analysis on our image datasets. Ours truncates a *trained* model using data and environment together.

### D. Training dynamics, implicit low-rank bias, staged learning

30. **Razin, Maman, Cohen. "Implicit regularization in hierarchical tensor factorization and deep convolutional neural networks."** ICML 2022; arXiv:2201.11729. https://arxiv.org/abs/2201.11729
    Gradient descent on hierarchical tensor factorisations, i.e. tree TNs, implicitly favours low *hierarchical* tensor rank (rank across tree bonds) and so a bias toward locality. They add a regulariser that counters it.
    *Relation:* This is the most directly relevant theory for "bond rank over training" in a TTN. It predicts incremental growth of bond rank from small init. Our copy-style near-identity init is *not* small, so the prediction may not apply as-is. That is worth testing and stating.

31. **Razin, Maman, Cohen. "Implicit regularization in tensor factorization."** ICML 2021; arXiv:2102.09972. https://arxiv.org/abs/2102.09972
    Shows gradient descent from near-zero init on CP factorisations acts like greedy low-tensor-rank search, with rank components learned one at a time.
    *Relation:* This is the CP precursor of the paper above, and the source of the "incremental rank learning" picture.

32. **Saxe, McClelland, Ganguli. "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks."** ICLR 2014; arXiv:1312.6120. https://arxiv.org/abs/1312.6120
    Gives exact solutions showing sigmoidal, stage-like learning of singular modes in deep linear networks from small, balanced init.
    *Relation:* This is the template for Saxe-style staged learning in multilinear models, the subject of the sibling tensor-network-dynamics project. Our TTNs are multilinear in leaf states, so an analogous mode-by-mode picture per bond is plausible but unshown on real data.

33. **Arora, Cohen, Hu, Luo. "Implicit regularization in deep matrix factorization."** NeurIPS 2019; arXiv:1905.13655. https://arxiv.org/abs/1905.13655
    Depth strengthens gradient descent's bias toward low rank, and the bias is not captured by norms.
    *Relation:* This is background for why deeper trees (more factors per path) might show sharper rank staging.

34. **Li, Luo, Lyu. "Towards resolving the implicit bias of gradient descent for matrix factorization: Greedy low-rank learning."** ICLR 2021; arXiv:2012.09839. https://arxiv.org/abs/2012.09839
    From infinitesimal init, gradient flow equals a greedy rank-by-rank algorithm.
    *Relation:* This motivates an "effective rank vs step" plot per bond.

35. **Gissin, Shalev-Shwartz, Daniely. "The implicit bias of depth: How incremental learning drives generalization."** ICLR 2020; arXiv:1909.12051. https://arxiv.org/abs/1909.12051
    Incremental (one-mode-at-a-time) learning needs exponentially small init in shallow models but only polynomially small init in deep ones.
    *Relation:* Relevant to whether staged rank growth should be visible at practical init scales in our deep (height ~4–5) trees.

36. **Ge, Ren, Wang, Zhou. "Understanding deflation process in over-parametrized tensor decomposition."** NeurIPS 2021; arXiv:2106.06573. https://arxiv.org/abs/2106.06573
    Gradient flow on over-parametrised tensor decomposition fits larger components first, like deflation.
    *Relation:* Another instance of "largest modes first" for tensor models.

37. **Du, Hu, Lee. "Algorithmic regularization in learning deep homogeneous models: Layers are automatically balanced."** NeurIPS 2018; arXiv:1806.00900. https://arxiv.org/abs/1806.00900
    Gradient flow conserves differences of squared layer norms, so layers stay balanced from small init.
    *Relation:* This is the matrix version of the conserved bond Gramians and balanced gauge used in the sibling theory project. Gradient flow conserves the *gauge* part, so gauge-invariant spectra are the right quantities to track over training.

### E. Model-class context (uniform MPS = WFA = linear second-order RNN)

38. **Miller, Rabusseau, Terilla. "Tensor networks for probabilistic sequence modeling."** AISTATS 2021; arXiv:2003.01039. https://arxiv.org/abs/2003.01039
    A uniform MPS for sequences, with parallel evaluation and regular-expression-constrained sampling.
    *Relation:* This is the same model class as our shared-core chain (Born-rule probabilities there, logits/scores here).

39. **Rabusseau, Li, Precup. "Connecting weighted automata and recurrent neural networks through spectral learning."** AISTATS 2019; arXiv:1807.01406. https://arxiv.org/abs/1807.01406
    Proves that WFAs and linear second-order RNNs are equivalent and learns them spectrally from low-rank Hankel sub-blocks.
    *Relation:* Gives the formal identity behind our "multiplicative RNN = WFA" description. It also suggests a spectral (Hankel-SVD) baseline that would show how much of the chain's bond spectrum is visible in the data's Hankel matrix alone.

40. **Pestun, Terilla, Vlassopoulos. "Language as a matrix product state."** arXiv:1711.01416 (2017). https://arxiv.org/abs/1711.01416
    Proposes a shift-invariant MPS (Born rule) as a statistical model of language.
    *Relation:* An early statement of the uniform-MPS-as-LM idea that our best text model realises.

Also checked and possibly useful: Cohen, Sharir & Shashua, "On the expressive power of deep learning: A tensor analysis," COLT 2016, arXiv:1509.05009 (depth efficiency of hierarchical (tree) vs CP decompositions). Takahashi & Tanaka-Ishii, "Evaluating computational language models with scaling properties of natural language," Computational Linguistics 45(3), 2019, arXiv:1906.09379 (whether LMs reproduce long-range correlation of text). Cagnetta & Wyart, "Towards a theory of how the structure of language is acquired by deep neural networks," NeurIPS 2024, arXiv:2406.00048 (finite data limits the range of correlations a model can use). Hikihara et al., "Automatic structural optimization of tree tensor networks," Phys. Rev. Research 5, 013031 (2023), arXiv:2209.03196 (re-wiring a TTN to minimise bond entanglement). Han et al., "Unsupervised generative modeling using matrix product states," PRX 8, 031012 (2018), arXiv:1709.01662. Cheng, Wang, Xiang, Zhang, "Tree tensor networks for generative modeling," PRB 99, 155131 (2019), arXiv:1901.02217 (TTN beats MPS on binary MNIST because of 2-D correlations). Ran & Su, "Tensor networks for interpretable and efficient quantum-inspired machine learning," Intelligent Computing 2, 0061 (2023), arXiv:2311.11258 (review). Balle, Carreras, Luque, Quattoni, "Spectral learning of weighted automata: A forward-backward perspective," Machine Learning 96, 33–63 (2014).

## 3. Gaps / what seems new in our study (honest assessment)

**Not new (prior work already covers it):**
- **MI vs lag of text, and the power-law decay.** Ebeling & Pöschel (1994) and Lin & Tegmark (2017) measured this. Lu et al. (2021/2025) and Chen et al. (2025) measured the bipartite, near-volume-law version and drew the explicit TN conclusion: 1-D area-law TNs are inefficient on text. Our MI curve is a replication on TinyStories bytes.
- **Images need little bond dimension.** Martyn et al., Liu et al. (2019), Convy et al., Lu et al. and Zhang (2017) all report or predict it. The same papers report overfitting/memorisation of MNIST by TN classifiers (Martyn et al.), though Strashko & Stoudenmire report the opposite.
- **Tree geometry / leaf placement decides which correlations are cheap.** Cohen & Shashua (2017), Levine et al. (2018) and Alexander et al. (2023) establish this in theory and give re-ordering methods. "Most recent byte next to the root helps" is an expected instance of it.
- **The gauge-invariant bond spectrum and balanced truncation.** As a method this is Hankel singular values / balanced truncation (Moore 1981), already worked out for weighted automata (Balle, Panangaden & Precup 2019) and for TN environments (Evenbly 2018). We should cite these rather than present the construction as new.
- **Entanglement increasing over training.** Anagiannis & Cheng report it on MNIST and Fashion-MNIST.

**Plausibly new or under-explored:**
- **A data-weighted truncation test on trained TN *language models*, measured in held-out bits per byte vs kept rank.** It shows the chi=64 shared chain uses almost all of its bond dimension (1.20 → 1.62 bpb at k=48). Prior trained-TN spectra are mostly entropies of canonical-form Born states on classifiers, or sentiment models where entanglement *saturates* (Tangpanitanon et al.). I found no prior bpb-vs-truncation study of TN LMs on natural text. Chahine et al. (2025) do the analogous thing for SSMs.
- **A controlled comparison on the same text task:** shared uniform MPS vs unshared balanced/chain/recency trees vs n-gram, transformer and MLP baselines. It finds that unshared trees act like smoothed n-grams while the shared chain beats an 8-gram and a small transformer. Information reuse (Levine et al. 2019) gives a theoretical hint, but I found no direct empirical precedent.
- **Linking data MI to *trained-model* bond usage on the same dataset.** Prior work does one side or the other: data MI (Lu, Convy) or trained-model entanglement (Liu, Anagiannis & Cheng). Putting the two on one plot would be a modest but real contribution.
- **Rank over training.** Razin et al. (2022) predict incremental hierarchical-rank growth for tree factorisations from *small* init, and Saxe-type staging is well understood in matrices. I found no measurement of bond-spectrum evolution over training for TTNs on real data. Caveat: our near-identity copy init is far from the small-init regime those theories assume. Any staging we see (or fail to see) should be read with that in mind, and a small-init control run would make the comparison clean.

**Searched for and not found:**
- Any prior TN (MPS/TTN) language model trained on TinyStories.
- A 2023–2026 paper that does a gauge-invariant bond-spectrum or truncation analysis of trained TN language models.

Coverage may still be incomplete, especially for venue-only (non-arXiv) papers and very recent preprints.
