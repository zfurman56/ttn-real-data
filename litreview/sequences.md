# Literature review: tensor networks for sequence and language modelling

Scope: MPS / tensor-train / TTN / Born-machine models of sequences and text, and the model families they are
equivalent to (weighted finite automata, linear second-order and multiplicative RNNs, HMMs, linear RNNs / SSMs).
It also covers loss and training choices and analyses of how much "entanglement" or bond dimension language
needs. Every entry below was checked against an arXiv, publisher or proceedings page, and numbers are quoted
only where a primary source gave them. Items marked *(abstract only)* were checked only at abstract level.

## 1. Overview

The physics-inspired line of work on tensor-network language models began in 2017. Pestun, Terilla and
Vlassopoulos framed language as a translation-invariant MPS with the Born rule, Pestun and Vlassopoulos proposed
tree/DAG networks, and Gallego and Orús argued for a renormalization-style tree. Most of these papers are
conceptual, and their experiments use synthetic grammars (parity, Tomita, Motzkin), tiny alphabets or small
real-text sets such as email addresses. Training is usually DMRG-style sweeps or Adam on a Born-rule NLL. A
second line, from automata theory, shows that uniform MPS, Born machines, HMMs, predictive state representations
and weighted finite automata are the same or nested model classes (Glasser et al. 2019; Adhikary/Srinivasan et
al. 2021). It also shows that a WFA is exactly a *linear second-order RNN* (Rabusseau et al. 2019) and gives
spectral (Hankel-SVD) learning algorithms with canonical forms and truncation theory. A third line, from
NLP and deep learning, built multiplicative and tensor-product RNNs (Giles 1992; Sutskever et al. 2011; Wu et
al. 2016) and, more recently, explicit tensor-train language models with softmax readouts on PTB and WikiText-2
(TSLM 2019; TTLM 2024). The closest prior art to our shared-core chain is TTLM: a uniform, purely multilinear
core with a softmax readout at each position. TTLM was tested only at the word level with ranks of 50 or less,
and it overfit beyond rank about 25. On the data side, two-point mutual information in text decays roughly as a
power law (Ebeling and Pöschel 1994; Lin and Tegmark 2017). Bipartite MI grows sub-volume but as a power law
(Hilberg; Chen et al. 2025, "L2M"), which implies that a recurrent or MPS state must grow with context length.
Analyses of trained TN language models' entanglement are rare. The one we found (Tangpanitanon et al. 2022) is
on sentiment classification, not language modelling. We found no prior tensor-network work on TinyStories or on
byte-level natural text at our scale, and no head-to-head of squared loss and log-loss for TN language models.

## 2. Works (most relevant first)

### A. Direct prior art: tensor-network language models with real text

1. **Su, Zhou, Mo, Simonsen (2024). "Language Modeling Using Tensor Trains."** arXiv:2405.04590.
   https://arxiv.org/abs/2405.04590
   TTLM is a uniform tensor-train language model with recurrence h_t = f(x_t)^T G h_{t-1}, no nonlinearity in
   the recurrence, and softmax(V h_t) readout, trained with cross-entropy, SGD and truncated BPTT. The authors
   show that second-order RNNs, recurrent arithmetic circuits and multiplicative-integration RNNs are special
   cases once a nonlinearity is added. At rank or hidden size 20, test perplexity on WikiText-2 / PTB was 82.3 /
   99.3 for TTLM-Large, 94.9 / 106.8 for TTLM-Tiny, 96.6 / 115.3 for a vanilla RNN and 96.0 / 108.2 for a
   second-order RNN. The *unfactored* base TTLM did very badly (546 / 560). TTLM-Large got worse beyond rank
   about 25 (overfitting), the vanilla RNN kept improving up to 40, and adding tanh slowed the best validation
   perplexity.
   *Relation:* this is essentially our shared-core chain (multilinear, uniform core, logit readout at every
   position), so the architecture is not new. What our study adds is byte level, chi up to 256 with clean,
   seed-stable gains (1.50 → 1.24 → 1.10 → 1.03 bpb), much more data (147M bytes), and baselines (WB 8-gram,
   transformer, MLP) that it beats. TTLM saw overfitting and a ceiling at small ranks.

2. **Miller, Rabusseau, Terilla (2021). "Tensor Networks for Probabilistic Sequence Modeling."** AISTATS 2021,
   PMLR 130:3079–3087. arXiv:2003.01039. https://arxiv.org/abs/2003.01039
   A uniform MPS (u-MPS) Born machine trained with Adam on NLL. Its evaluation can be parallelised to depth
   O(log n), and the paper gives regex-conditioned sampling. On Tomita grammars and a Motzkin (context-free)
   language at bond dimension 20–50, the u-MPS generalised to longer strings better than LSTM, HMM and
   transformer baselines. The only real text was about 4k email addresses (bond dimension 50, per-character test
   perplexity 7.3, about 2.9 bits/char), with no n-gram or neural baseline.
   *Relation:* the canonical u-MPS sequence model. We use a logit readout instead of the Born rule and test on
   natural text at much larger scale with strong baselines. Their real-text evidence is very thin.

3. **Zhang, Zhang, Ma, Gu, Su, Song (2019). "A Generalized Language Model in Tensor Space" (TSLM).** AAAI 2019,
   33:7450–7458. arXiv:1901.11167. https://arxiv.org/abs/1901.11167
   This models a sentence as a tensor-product space of word vectors, shows the representation generalises
   n-gram models, and decomposes it into a recursive (RNN-like) computation of conditional probabilities. It is
   evaluated on PTB and WikiText. *(abstract only)*
   *Relation:* an early "TN contains n-grams" argument. It matches our finding that unshared trees behave like
   smoothed n-grams and that sharing and recurrence are what move a model past them.

4. **Pestun, Terilla, Vlassopoulos (2017). "Language as a matrix product state."** arXiv:1711.01416.
   https://arxiv.org/abs/1711.01416
   Proposes modelling language as a translation-invariant MPS with Born-rule probabilities (a "trace-density"
   model), motivated by the fixed-range limits of n-grams and HMMs. It is conceptual, with no large-scale
   experiments.
   *Relation:* the original proposal behind our shared-core chain. We test it empirically, with a logit
   readout instead of the Born rule.

5. **Pestun, Vlassopoulos (2017). "Tensor network language model."** arXiv:1710.10248.
   https://arxiv.org/abs/1710.10248
   Defines a language model on a DAG (trees in particular) with multilinear maps at the vertices, gives an
   algebro-geometric analysis of the parameter space for trees, and discusses translation. Theory only.
   *Relation:* the conceptual ancestor of our unshared balanced and recency trees. We find that such trees,
   without sharing, plateau at n-gram-like 1.18–1.27 bpb.

6. **Gallego, Orús (2022). "Language Design as Information Renormalization."** SN Computer Science 3:140.
   arXiv:1708.01525. https://arxiv.org/abs/1708.01525
   Interprets Chomsky's MERGE as a coarse-graining tensor (PCFG-like), so a TTN/MERA-style network gives
   power-law-decaying correlations in language. Theoretical.
   *Relation:* motivates balanced trees for text. Our results run the other way: with the shared chain plus
   recency bias at a 16-byte context, balanced trees did *worse*. But a 16-byte window is far too short to test
   their long-range argument.

7. **Bradley, Stoudenmire, Terilla (2020). "Modeling sequences with quantum states: a look under the hood."**
   Machine Learning: Science and Technology 1(3). arXiv:1910.07425. https://arxiv.org/abs/1910.07425
   Uses a DMRG-like algorithm that builds an MPS from the reduced densities of the empirical distribution, with
   an analysis of generalisation error against training fraction on even-parity bitstrings.
   *Relation:* the exact or sweeping style of training. Our ALS-vs-SGD comparison found SGD is not
   optimiser-limited, and this was on real text rather than parity.

8. **Stokes, Terilla (2019). "Probabilistic Modeling with Matrix Product States."** Entropy 21(12):1236.
   arXiv:1902.06888. https://arxiv.org/abs/1902.06888
   A gradient-free, DMRG-adapted training procedure for MPS Born machines, demonstrated on parity learning.
   *Relation:* the same remark as for item 7. Their DMRG-style training is a sweep alternative, and we found
   exact ALS no better than SGD on our 4-byte setting.

9. **Bradley, Vlassopoulos (2021). "Language Modeling with Reduced Densities."** Compositionality (Nov 2021).
   arXiv:2007.03834. https://arxiv.org/abs/2007.03834
   A category-theoretic account in which text statistics map to reduced density operators, whose Loewner order
   models entailment. Theory only.
   *Relation:* the background for reading bond spectra as "meaning" subspaces. Our G^{1/2}E^{1/2} spectra are
   a concrete, gauge-invariant version of reduced-density spectra.

10. **Tangpanitanon, Mangkang, Bhadola, Minato, Angelakis, Chotibut (2022). "Explainable natural language
    processing with matrix product states."** New Journal of Physics 24:053032. arXiv:2112.08628.
    https://arxiv.org/abs/2112.08628
    Maps single-layer recurrent arithmetic circuits (RACs) to MPS for movie-review sentiment classification. The
    entanglement entropy saturates well below the area-law maximum log2(chi), and accuracy stops improving once
    it does (about 99% training accuracy at a small chi*).
    *Relation:* the closest prior "entanglement of a trained text TN" analysis. It *contrasts* with our
    next-byte finding: our chi=64 chain uses nearly all of its bond dimension (truncating to 48 raises loss from
    1.20 to 1.62 bpb). Classification can be served by a small chi, while language modelling apparently needs
    more.

11. **Harvey, Yeung, Meichanetzidis (2025). "Sequence processing with quantum-inspired tensor networks."**
    Scientific Reports, doi:10.1038/s41598-024-84295-2 (arXiv:2308.07865). https://arxiv.org/abs/2308.07865
    Unitary, log-treewidth tree and MPS-like networks for binary sequence classification (bioinformatics and
    NLP), also run on trapped-ion hardware. *(abstract only)*
    *Relation:* classification only, small scale. Not a language model.

12. **van der Poel, Zhao (2024). "Entangling Machine Learning with Quantum Tensor Networks."** arXiv:2403.12969.
    https://arxiv.org/abs/2403.12969
    Factored-core MPS models of Motzkin spin chains as a proxy for language-like long-range correlations,
    trained for valid-string classification. *(abstract only)*
    *Relation:* still synthetic. We found no evidence that this line has reached natural text.

13. **Hou, Li, You (2023/2025). "Sequential learning on a Tensor Network Born machine with Trainable Token
    Embedding."** arXiv:2311.05050. https://arxiv.org/abs/2311.05050
    An MPS Born machine with trainable POVM-based token embeddings in place of one-hot physical indices, applied
    to RNA sequences. It reports lower NLL than one-hot embeddings and says it beats GPT-2 on single-site
    statistics. *(abstract only)*
    *Relation:* learned embeddings beat one-hot leaves, which agrees with our null result for one-hot leaves.

### B. Equivalent model classes: WFAs, HMMs, Born machines, second-order and multiplicative RNNs

14. **Rabusseau, Li, Precup (2019). "Connecting Weighted Automata and Recurrent Neural Networks through
    Spectral Learning."** AISTATS 2019, PMLR 89:1630–1639. arXiv:1807.01406. https://arxiv.org/abs/1807.01406
    Proves that WFAs and *linear second-order RNNs* are equally expressive on discrete sequences, and gives a
    provable spectral (Hankel-tensor, low-rank) learning algorithm for linear 2-RNNs.
    *Relation:* our shared-core chain *is* a linear 2-RNN, so its hidden state is a WFA state. The softmax
    readout makes the output distribution log-linear in that state, so it is no longer a WFA probability. This
    is the formal equivalence our framing relies on.

15. **Li, Precup, Rabusseau (2024). "Connecting Weighted Automata, Tensor Networks and Recurrent Neural
    Networks through Spectral Learning."** Machine Learning (2024). arXiv:2010.10029.
    https://arxiv.org/abs/2010.10029
    The journal extension adds the WFA ↔ tensor-train (MPS) correspondence and scales spectral learning to very
    large Hankel matrices using TT structure.
    *Relation:* the same equivalence, stated directly in tensor-network language.

16. **Adhikary, Srinivasan, Miller, Rabusseau, Boots (2021). "Quantum Tensor Networks, Stochastic Processes,
    and Weighted Automata."** AISTATS 2021, PMLR 130:2080–2088. arXiv:2010.10653.
    https://arxiv.org/abs/2010.10653
    (The arXiv version lists Srinivasan first.) Shows that uniform MPS, Born machines and locally purified states
    have equivalent representations, for infinitely long sequences, as PSRs, HMMs, hidden quantum Markov models
    and stochastic or probabilistic WFAs.
    *Relation:* places our uniform chain in the WFA/PSR family.

17. **Glasser, Sweke, Pancotti, Eisert, Cirac (2019). "Expressive power of tensor-network factorizations for
    probabilistic modeling."** NeurIPS 2019. arXiv:1907.03741. https://arxiv.org/abs/1907.03741
    Non-negative MPS ≡ HMMs, Born machines and locally purified states. The paper proves *unbounded* separations
    in the bond dimension each needs for some distributions, shows complex tensors can be arbitrarily cheaper
    than real ones, and shows LPS dominate.
    *Relation:* explains why the parametrisation matters (unconstrained real cores with a logit readout, in our
    case). We did not try Born, complex or LPS readouts.

18. **Chiu, Rush (2020). "Scaling Hidden Markov Language Models."** EMNLP 2020, pp. 1341–1349.
    arXiv:2011.04640. https://arxiv.org/abs/2011.04640
    HMMs with up to 2^15–2^16 states (the non-negative MPS / WFA analogue). Test perplexity was PTB 116.0 and
    WikiText-2 158.2, against 141.2 / 234.3 for a Kneser-Ney 5-gram and 88.8 / 117.5 for a 2×256 LSTM.
    Perplexity kept improving with more states, with diminishing returns.
    *Relation:* the closest "large-state finite-automaton LM on real text" result. Like our chain, a large
    linear-state model clearly beats n-grams, but in their case it stays behind LSTMs. Our chain uses far
    fewer states (chi=256) without the non-negativity constraint.

19. **Giles, Miller, Chen, Chen, Sun, Lee (1992). "Learning and Extracting Finite State Automata with
    Second-Order Recurrent Neural Networks."** Neural Computation 4(3):393–405. doi:10.1162/neco.1992.4.3.393
    Second-order (input × state tensor) RNNs learn regular grammars, and finite automata can be extracted from
    them.
    *Relation:* the historical origin of the "core A (chi × d × chi)" recurrence. Theirs had a sigmoid. Ours is
    purely multilinear.

20. **Sutskever, Martens, Hinton (2011). "Generating Text with Recurrent Neural Networks."** ICML 2011,
    pp. 1017–1024. https://www.cs.utoronto.ca/~ilya/pubs/2011/LANG-RNN.pdf
    The multiplicative RNN, with an input-dependent factored transition tensor plus tanh, trained with
    Hessian-free optimisation on character-level text. It surpassed the sequence memoizer. The commonly cited
    figure is 1.60 bits/char on the Hutter Wikipedia data, quoted in later papers' tables (e.g. HyperNetworks,
    arXiv:1609.09106) on a slightly different split.
    *Relation:* the nearest character-level predecessor of our shared-core byte model. Our chain removes the
    tanh and keeps the multiplicative core. The bpb values are not comparable (different corpus; TinyStories is
    much easier).

21. **Wu, Zhang, Zhang, Bengio, Salakhutdinov (2016). "On Multiplicative Integration with Recurrent Neural
    Networks."** NeurIPS 2016, pp. 2856–2864. arXiv:1606.06630. https://arxiv.org/abs/1606.06630
    Replaces W x + U h with a Hadamard product (W x) ⊙ (U h). This adds almost no parameters and gives gains on
    character LM and other tasks.
    *Relation:* the Hadamard form is a rank-restricted (CP-like) version of our full core A. RACs (item 23) and
    TTLM build on it.

22. **Khrulkov, Novikov, Oseledets (2018). "Expressive power of recurrent neural networks."** ICLR 2018.
    arXiv:1711.00811. https://arxiv.org/abs/1711.00811
    Identifies multiplicative RNNs with TT decompositions and proves that a shallow (CP / canonical) network
    needs exponentially larger width to emulate a TT-RNN.
    *Relation:* theory for why the chain (TT) can do better than flat or low-depth factorisations. It agrees
    with the chain beating our unshared and MLP baselines.

23. **Levine, Sharir, Ziv, Shashua (2017/2018). "On the Long-Term Memory of Deep Recurrent Networks."**
    arXiv:1710.09431 (ICLR 2018 workshop track). https://arxiv.org/abs/1710.09431
    Defines the Start–End separation rank for recurrent arithmetic circuits (multiplicative-integration RNNs
    viewed as TNs) and proves that depth increases it combinatorially.
    *Relation:* separation rank is the TN bond rank across a cut, the quantity our bond-spectrum and truncation
    analysis measures. Their claim that depth matters suggests a two-layer chain as an untried lever.

24. **Levine, Sharir, Cohen, Shashua (2019). "Quantum Entanglement in Deep Learning Architectures."** Physical
    Review Letters 122:065301. arXiv:1803.09780. https://arxiv.org/abs/1803.09780
    TN equivalents of deep convolutional and recurrent networks. "Information reuse" lets them support
    volume-law entanglement, unlike single MPS or RBM.
    *Relation:* a single-layer chain is limited to entanglement of at most log chi across any cut. That fits our
    observation that bond dimension is saturated.

25. **Yu, Zheng, Anandkumar, Yue (2017/2019). "Long-term Forecasting using Higher Order Tensor RNNs"** (earlier
    title "Long-term Forecasting using Tensor-Train RNNs"). arXiv:1711.00073. https://arxiv.org/abs/1711.00073
    Higher-order state-transition tensors compressed in TT format, with approximation guarantees. They report
    5–12% better long-term prediction than RNN/LSTM on continuous time series.
    *Relation:* a "tensor-train RNN" in name, but for multivariate forecasting with nonlinearities, not
    discrete text.

26. **Hsu, Kakade, Zhang (2012). "A Spectral Algorithm for Learning Hidden Markov Models."** Journal of
    Computer and System Sciences (2012); COLT 2009. arXiv:0811.4413. https://arxiv.org/abs/0811.4413
    **Balle, Carreras, Luque, Quattoni (2014). "Spectral learning of weighted automata: a forward-backward
    perspective."** Machine Learning 96:33–63. doi:10.1007/s10994-013-5416-x
    Provable, SVD-based (Hankel-matrix) learning of HMMs and WFAs from substring statistics, applied to NLP.
    *Relation:* the non-gradient alternative for exactly our model class. We did not try spectral
    initialisation. Our ALS experiment is a related "exact" baseline.

27. **Balle, Panangaden, Precup (2015). "A Canonical Form for Weighted Automata and Applications to
    Approximate Minimization."** LICS 2015. arXiv:1501.06841 (extended: "Singular Value Automata and
    Approximate Minimization," arXiv:1711.05994). https://arxiv.org/abs/1501.06841
    An SVD canonical form of a WFA's (infinite) Hankel matrix, obtained by truncation for approximate
    minimisation, with error bounds.
    *Relation:* this is the automata-theory version of our "balanced truncation" analysis. Our G^{1/2}E^{1/2}
    singular values are Hankel singular values under a particular weighting (product of marginals over a finite
    context). The idea of reading bond usage this way is established. What our study adds is measuring it on a
    trained byte-level LM.

### C. Linear RNNs / state-space models (the modern relatives)

28. **Katharopoulos, Vyas, Pappas, Fleuret (2020). "Transformers are RNNs: Fast Autoregressive Transformers with
    Linear Attention."** ICML 2020. arXiv:2006.16236. https://arxiv.org/abs/2006.16236
    **Orvieto, Smith, Gu, Fernando, Gulcehre, Pascanu, De (2023). "Resurrecting Recurrent Neural Networks for
    Long Sequences" (LRU).** ICML 2023, PMLR 202:26670–26698. arXiv:2303.06349.
    https://arxiv.org/abs/2303.06349
    **Gu, Dao (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces."** arXiv:2312.00752.
    https://arxiv.org/abs/2312.00752
    Linear attention is a linear RNN with a matrix-valued state. LRU shows that a linear, diagonal recurrence
    with good initialisation and normalisation matches deep SSMs. Mamba makes the (diagonal) transition
    input-dependent, a structured special case of a second-order, input-dependent transition A(x_t), and
    reaches transformer-level LM quality.
    *Relation:* our chain is the dense, unstructured, single-layer extreme of "input-dependent linear
    recurrence". Mamba-style models restrict A(x) to diagonal or low-rank but stack layers with nonlinear mixing.
    Our copy-style near-identity init is analogous to LRU's near-unit-modulus init.

29. **Arora, Eyuboglu, Timalsina, Johnson, Poli, Zou, Rudra, Ré (2024). "Zoology: Measuring and Improving Recall
    in Efficient Language Models."** ICLR 2024. arXiv:2312.04927. https://arxiv.org/abs/2312.04927
    Attention-free (gated-convolution and recurrent) models trail attention by up to 2.1 perplexity on the
    Pile, with 82% of the gap due to associative recall. For recall, state dimension must grow with sequence
    length.
    *Relation:* an independent argument that fixed-state recurrent models are state-size-limited, which agrees
    with our finding that every unit of chi is used. At a 16-byte context, recall is a minor factor.

### D. Statistics of language relevant to bond dimension

30. **Lin, Tegmark (2017). "Critical Behavior in Physics and Probabilistic Formal Languages."** Entropy
    19(7):299. arXiv:1606.06737. https://arxiv.org/abs/1606.06737
    Proves that MI decays exponentially with distance under any probabilistic regular grammar (any finite-state
    HMM / Markov model) and can decay as a power law under context-free grammars. Plug-in MI on enwik8, French
    text and Slate articles decays roughly as a power law. An LSTM's generated text reproduces the slope but
    underestimates long-range MI. A bigram Markov model's MI dies off by distance of about 10.
    *Relation:* the standard reason to expect any finite-chi MPS/WFA to eventually fail at long range. Our
    data-MI-vs-lag analysis repeats theirs on TinyStories bytes. At a 16-byte context we are in the regime where
    finite chi is not yet the limit.

31. **Ebeling, Pöschel (1994). "Entropy and long-range correlations in literary English."** Europhysics
    Letters 26(4):241–246. arXiv:cond-mat/0204108. https://arxiv.org/abs/cond-mat/0204108
    Letter-level MI and block entropies of *Moby Dick* and Grimm's tales, with correlations out to a few hundred
    letters and power-law scaling.
    *Relation:* the original character-level measurement our plug-in MI-vs-lag curve should be compared with.

32. **Takahashi, Tanaka-Ishii (2019). "Evaluating Computational Language Models with Scaling Properties of
    Natural Language."** Computational Linguistics 45(3):481–513. doi:10.1162/coli_a_00355
    Tests n-grams, PCFGs, Pitman–Yor, neural LMs and GANs against Zipf, Heaps, Ebeling, Taylor and long-range
    correlation laws. Only gated RNNs (LSTM, GRU, QRNN) reproduce long memory.
    *Relation:* a ready-made battery for checking whether our chain's samples have long memory, which our study
    has not done.

33. **Shen (2019). "Mutual Information Scaling and Expressive Power of Sequence Models."** arXiv:1905.04271.
    https://arxiv.org/abs/1905.04271
    Shows MI in linear RNNs (and empirically in LSTMs) decays exponentially with time lag, while transformers
    capture power-law MI more efficiently.
    *Relation:* predicts that our multilinear chain (a linear RNN in the state) has exponentially decaying MI at
    fixed chi. That doesn't matter at 16 bytes, but it limits longer contexts. It may also explain the null
    result for "longer context".

34. **Chen, Mayné i Comas, Jin, Luo, Soljačić (2025). "L²M: Mutual Information Scaling Law for Long-Context
    Language Modeling."** NeurIPS 2025. arXiv:2503.04725. https://arxiv.org/abs/2503.04725
    Measures *bipartite* MI between adjacent text blocks, which grows as a sub-volume power law (relaxed
    Hilberg). They derive that a model's history state must grow at least that fast, and verify it on
    transformers and SSMs. The paper draws an explicit analogy to entanglement scaling.
    *Relation:* the most direct statement of "what bond dimension text needs". Our truncation result (nearly
    all chi used at 16 bytes) is consistent with it. A chi-vs-context-length sweep against their bound would be
    a natural and possibly new experiment for TNs.

35. **Dębowski (2020). *Information Theory Meets Power Laws: Stochastic Processes and Language Models.***
    Wiley, ISBN 9781119625384.
    A book-length treatment of Hilberg's conjecture (block mutual information grows as a sublinear power of
    length) and its consequences for language models.
    *Relation:* the theoretical background for items 30 and 34.

### E. Loss and training choices

36. **Han, Wang, Fan, Wang, Zhang (2018). "Unsupervised Generative Modeling Using Matrix Product States."**
    Physical Review X 8:031012. arXiv:1709.01662. https://arxiv.org/abs/1709.01662
    **Cheng, Wang, Xiang, Zhang (2019). "Tree tensor networks for generative modeling."** Physical Review B
    99:155131. arXiv:1901.02217. https://arxiv.org/abs/1901.02217
    Born-machine MPS and then TTN, trained by NLL with DMRG-like two-site sweeps that adapt bond dimension. The
    TTN beats the MPS on binary MNIST log-likelihood because it shortens correlation paths. These are images,
    not text.
    *Relation:* the reference TN generative-training recipe. We use SGD/Adam with a logit readout instead. Their
    TTN-beats-MPS result on images does not carry over to our text setting, where the shared chain wins.

37. **Novikov, Panov, Oseledets (2021). "Tensor-Train Density Estimation."** UAI 2021, PMLR 161:1321–1331.
    arXiv:2108.00089. https://arxiv.org/abs/2108.00089
    A (non-Born) TT expansion of a density trained with Riemannian optimisation. The paper explicitly notes that
    a *direct L2 loss between p and q_θ* is tractable for this model.
    *Relation:* prior art for our "least-squares density" formulation (||q||² − 2E[q]). That formulation
    exists. Our new information is that it works on 4-byte but fails on 8-byte text windows.

38. **Hur, Hoskins, Lindsey, Stoudenmire, Khoo (2023). "Generative modeling via tensor train sketching."**
    Applied and Computational Harmonic Analysis 67. arXiv:2202.11788. https://arxiv.org/abs/2202.11788
    Non-iterative estimation of TT densities from samples by solving small linear systems per core. Sample
    complexity is logarithmic in dimension for Markov-like models.
    *Relation:* another "exact / linear-algebra" alternative to SGD, akin to our ALS check.

39. **Ben-Dov, Chen (2025). "Regularized second-order optimization of tensor-network Born machines."**
    arXiv:2501.18691. https://arxiv.org/abs/2501.18691
    **Tang, Khoo, Ying (2025). "Initialization and training of matrix product state probabilistic models."**
    arXiv:2505.06419. https://arxiv.org/abs/2505.06419
    Recent work on optimisation difficulties of MPS Born machines. One paper uses a regularised Newton method
    because single-core NLL has no closed form. The other identifies a "causality trap", where trained MPS
    behave like causal models that miss non-local correlations. *(abstract only)*
    *Relation:* shows that Born-machine training is still considered hard. Our logit-readout chain trained
    cleanly (three seeds within 0.001 bpb), which may be an argument for logit readouts over the Born rule.

40. **Hui, Belkin (2021). "Evaluation of Neural Architectures Trained with Square Loss vs Cross-Entropy in
    Classification Tasks."** ICLR 2021. arXiv:2006.07322. https://arxiv.org/abs/2006.07322
    Finds square loss comparable to or better than cross-entropy across NLP, ASR and vision *classification*
    benchmarks. The abstract does not mention language modelling.
    *Relation:* our results split. For image TTNs, squared loss gives better calibration with similar accuracy,
    which agrees. For next-byte text, squared loss is much worse (1.51 vs 1.10 bpb), which contradicts any
    expectation that their result carries over to language modelling. We found no TN-LM paper that compares the
    two. TN language models use either Born NLL (u-MPS, Han et al.) or softmax CE (TTLM, TSLM).

### F. Dataset

41. **Eldan, Li (2023). "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"**
    arXiv:2305.07759. https://arxiv.org/abs/2305.07759
    A synthetic GPT-3.5/4-generated corpus of children's stories, on which models under 10M parameters (even a
    single transformer block) produce fluent text.
    *Relation:* our corpus. We found no prior tensor-network work on TinyStories.

## 3. Gaps / what seems new in our study (honest assessment)

**Already done before (we should not claim novelty):**
- *The shared-core multilinear chain with a softmax readout at every position.* It is a linear second-order
  RNN, equivalently a WFA state with a log-linear readout (Rabusseau et al. 2019), and it is essentially TTLM
  (Su et al. 2024). It is also a uniform MPS (Miller et al. 2021; Pestun et al. 2017), and the multiplicative
  RNN without tanh (Sutskever et al. 2011). TSLM (2019) already argued that TN language models generalise
  n-grams.
- *Tree-shaped TN language models* were proposed (Pestun and Vlassopoulos 2017; Gallego and Orús 2022). TTN
  generative models exist for images (Cheng et al. 2019).
- *Least-squares (L2) density fitting with tensor trains* exists (TTDE, Novikov et al. 2021).
- *Reading bond usage through Hankel / balanced singular values and truncation* is standard in WFA
  approximate minimisation (Balle, Panangaden and Precup 2015). Entanglement-entropy saturation versus chi was
  studied for MPS text classifiers (Tangpanitanon et al. 2022).
- *MI-vs-lag of text* (Ebeling and Pöschel 1994; Lin and Tegmark 2017) and *bipartite MI scaling implying
  state growth* (Chen et al. 2025).

**Apparently new or under-reported (we did not find prior work):**
- *A TN language model on byte-level natural text at this scale with strong baselines.* Prior real-text TN
  language models are word-level PTB/WikiText with rank ≤ 50 (TTLM, which overfit beyond rank about 25) or tiny
  email sets (u-MPS). We found no TN language model on TinyStories. Clean, seed-stable scaling with chi up to
  256, ending below a Witten-Bell 8-gram fit to all 147M bytes and a small transformer at matched 16-byte
  context, does not appear in the literature. *Caveat:* the transformer is small (417k params) and the context
  is short, so this is not evidence that TNs rival transformers in general. HMMs with about 2^15 states (Chiu
  and Rush 2020) also beat n-grams but stayed behind LSTMs.
- *A controlled ablation separating which levers matter.* Weight sharing with a prediction at every position,
  recency placement near the root, width chi and log-loss help. Extra bias / constant channels, one-hot leaves,
  more data and longer context did not. Unshared trees behaving like smoothed n-grams even at 4M params is a
  new empirical observation consistent with older theory.
- *Squared loss versus log-loss for TN language models.* Not found. Our sharp gap on text (1.51 vs 1.10 bpb),
  set against squared loss's better calibration on images, refines Hui and Belkin (2021) rather than
  contradicting them: their claim concerns classification.
- *Exact ALS versus SGD on real text for the same TN.* The physics literature mostly assumes sweeps, and the
  recent literature (Ben-Dov and Chen 2025; Tang et al. 2025) treats Born-machine optimisation as hard. Our
  null result for SGD with a logit readout is new but small (4-byte windows).
- *A gauge-invariant bond spectrum under the product of marginals, plus a truncation test, for a trained
  byte-level LM.* The finding that the chi=64 chain needs almost all of its bonds contrasts with the
  low-entanglement saturation seen for sentiment classification (Tangpanitanon et al. 2022). It is consistent
  with L2M and Zoology state-size arguments. The weighting by product of marginals is our own choice, and the
  balanced-truncation idea itself is not.

**Obvious follow-ups suggested by the literature:** a chi-vs-context-length sweep tested against the L2M
bipartite-MI bound; Born or complex readouts (Glasser et al.: complex cores can be far cheaper); spectral (Hankel)
initialisation of the chain; a two-layer or "deep" chain, since Levine et al. show depth multiplies
separation rank; and the Takahashi and Tanaka-Ishii long-memory tests on chain samples.
