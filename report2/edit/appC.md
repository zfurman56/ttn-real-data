# Appendix part C: C. More on the trees tree browser, image leaf maps, class structure, seeds, dead directions

## Current prose (facts to keep; rewrite and restructure freely — this text is dense; use short intros, collapsibles per topic, footnotes)

Trees: balance and reachability. Every tree ends far from balance (trained/min-norm norm² 14.5–29.7×, against 1.7–4.6× at initialisation), the leaf bond is the most unbalanced, and Adam breaks the conserved charge on every bond. In text trees, the cores nearest the most recent bytes carry the most norm. Image leaf states span only 18 of their 32 channels, so about a quarter of the first-level core's squared norm acts on inputs the data can never produce; the balanced gauge strips that part away. Classes and pairs. The image root is not block-diagonal by class. In the log-loss tree, class subspaces of the root overlap above chance (0.31 against 0.125); in the squared-loss and Fashion trees they overlap at or below chance. Class separation of node states rises with height in every model. In the text tree, height-1 (byte-pair) nodes encode their pair largely additively (49–86% of the variance of their top components is first byte + second byte, mostly the second), and their top components do not track the data's bigram PMI (|r| ≤ 0.10).

## Figures in this part (in order); write a caption for each id (1–2 plain sentences: what is plotted, what to look at)

- `tree`: current caption: Each core coloured by the chosen measure; click a node for its Tucker spectra (trained, min-norm, initialisation). Bond measures: log of the child-to-parent Gramian trace ratio (0 = balanced) and the drift of the conserved charge.
- `tpairs`: current caption: Text trees: a height-1 node's state as a function of its byte pair (top centred components) next to the data's bigram PMI for the same positions.
- `img`: current caption: Image trees: leaf-map singular vectors as 4×4 pixel templates, level-1 pair templates (left ⊗ right patch), and real test patches with the highest and lowest projection on a node's top Tucker directions.
- `classes`: current caption: Root core per class: overlap of the classes' top row spaces (random ≈ 0.125) and per-class effective rank; class separation (Fisher ratio, gauge-free) of node states by height.
- `tseeds`: current caption: Three MNIST seeds: distance between per-level Tucker spectra, and overlap of leaf-template subspaces vs a random baseline.
- `dead`: current caption: Directions of the first-level cores that no input can reach (leaf states span only part of the bond), and the norm they carry.

Panel headings that appear in this part (for orientation): 