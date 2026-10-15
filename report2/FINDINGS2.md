# Findings digest for the rewrite (round 2) — what survived controls

Data: report2/data/interp_{chain,trees,emergence}.json (new) + chain_params/chain_behaviour/trees/emergence.json (v1).

## Headline-grade (survived controls, easy to show)
T1. **Image-tree nodes form a part hierarchy** (MNIST log-loss tree `img_mnist_sh_chi32_lr0.003_ce`, parent-leg Tucker directions,
    trained gauge; real test receptive fields with highest/lowest projection). Height 2: strokes (diagonal, bar, curve); height 3:
    stroke ends, arcs; height 4: digit parts (patch 36: "bottom bar of a 2" vs "stem", "left arc of 0/6", "bowl of 3/5", "stem of
    4/7/9"); height 5: half-digits (patch 27 dir 0: 50/50 fours vs 48/50 nines; dir 2: 42/50 sixes vs 49/50 sevens). Class purity of
    top/bottom-50 sets by height 1–5: 0.44, 0.61, 0.57, 0.55, 0.83 (random 50 images: 0.17). Min-norm gauge: same kinds of pictures,
    different individual directions; height-5 purity 0.69. Fashion: silhouette edges, necklines, stripe textures, purity flat 0.45–0.55.
T2. **The chain is a short memory, and training teaches it to forget.** Linear-probe information about the byte j steps back
    (χ=64; byte entropy 4.4 bits): 4.21, 2.77, 1.55, 0.89, 0.55 bits for j=0..4, 0.09 at j=8, ≈0 beyond 10 (≈×0.6 per byte); χ=128
    same shape, a bit more. The untrained (copy-init) chain keeps ≥0.8 bits about every byte in the window; trained drops below it
    from j=3. Data's own I(x_{t−j}; x_{t+1}): 1.12, 0.65, 0.31, 0.18 bits (j=0..3), 0.03 at j=8 — the memory falls at the rate the
    data's usefulness falls. Beyond the last 3 bytes the state carries only one clearly extra feature: inside-quotes (balanced acc
    0.65 χ=64 / 0.80 χ=128 vs 0.56 from the last 3 bytes; 0.58 at step 0).
    Behavioural counterpart (gauge-free, observational): change one letter; the prediction difference shrinks ×0.97 per further
    letter, ×0.53 per space, ×0.50 per newline.
    RETRACTED sub-claim: "the state holds the current word" — the flat same-word lag curve is explained by spelling regularity +
    position in word (a last-3-bytes+position control decodes earlier same-word letters better than the state).
T3. **Remember first, forget later (emergence, χ=64 chain, 4 runs: Adam/SGD × copy/small-balanced init).** Byte identity is
    readable almost immediately (Adam step 35; SGD at its plateau escape, 2.8k). Memory of lags 1–3 then builds and overshoots
    (lag-1 peaks 3.4–4.2 bits vs 2.8–3.3 final; word-position probe 0.87–0.97 vs 0.80–0.85 final). The boundary reset
    (log f_letter/f_space) reaches half its final value 7–12× later than the loss reaches half its drop (Adam 828, Adam-bal 1.1k,
    SGD 44k, SGD-copy 48k steps), while the excess memory falls back. Optimiser, not init, sets the route: the reset appears at
    ≈1.85 bpb under Adam and ≈1.34–1.40 under SGD; at matched loss 1.5 bpb the space factor is 0.57/0.63 (Adam) vs 0.90/0.80 (SGD) —
    SGD reaches that loss by keeping more within-word memory. For Adam the reset coincides with the second loss drop and Hankel
    singular values 4–6 switching on; for SGD it comes after its Hankel staging (3.5–6.6k), in the slow loss tail.
    (v1, still valid: under SGD from small balanced init, Hankel singular values switch on in order: first at 4.2k, next three at
    5.4k, 5–8 at 7.05k, 9–12 at 9.15k — resolved to the checkpoint grid.)

## Supporting
S1. **Readable state directions (χ=64 chain, by fluctuation-only deletion cost, z vs 20 random directions).** #1 trained state PCA0,
    z=58, 1.58 bits: "just read a space" vs "end of word" (corr 0.80 with current byte = space); it is the same axis as the leading
    in-state Tucker direction (|r| 0.73–0.96). #2 PCA1 z=23, 0.68 bits: word-initial consonant read → vowel next. #4 PCA2 z=9.9:
    sentence boundary → capital/newline next. Beyond the top two, in-state Tucker directions matter no more than random ones; state
    PCA directions do better than Tucker ones. No single direction tracks in-quote (distributed).
S2. **Text-tree suffix detectors** (`txt_chi32_lr0.003_ce`, min-norm gauge cleaner): height-2 node 12–15 dir 0: 94% of top-500
    spans end in "d␣" ("ned ", "ked ") vs 19% base rate of a final space; height-3 node 8–15 dir 1: 83% end in "." (base 2.1%) vs
    95% ending in a space. Trained gauge height 2: "…d" 46% (base 4%) vs "…s" 48% (base 4%).
S3. **Singular values and the gauge (MNIST log-loss tree).** Truncating any single core to Tucker rank 16 (of 32) keeps 0.98 test
    accuracy in the min-norm gauge (rank 12 does not at heights 2–3: 0.64/0.72). All non-root cores at once to rank 16: 0.956 in
    the min-norm gauge, 0.105 (chance) in the trained gauge. In the trained gauge the leading Tucker directions of the low cores
    are not the ones that matter (0.758 of the height-1 core's weight acts on reachable inputs). Chain: Tucker spectra nearly flat
    (eff. ranks 58/26/60 of 64/32/64) — no low-rank structure to find.
    RETRACTED (v1): "the MNIST log-loss tree has a real two-block structure". The K=2 Tucker blocks were exactly top-16 vs bottom-16
    directions; the bottom block holds 0.01–3% of the energy, keeping only it gives chance; the 98% was rank-16 truncation, and the
    random-block control mixed strong and weak directions.

## Appendix-grade / nulls
- Input-leg byte classes: one trained direction exceeds a random-direction null (η² 0.60 vs single-random p95 0.38; min-norm 0.74 vs
  0.47); the embedding is class-organised as a whole (random directions: median η² 0.15). As a training trace it follows the null.
- Readout directions (continuation bytes vs lowercase; punctuation vs capitals); behavioural byte families; byte transfer-matrix
  eigenvalues (boundary bytes real leading eigenvalue; letters often complex pairs); commutator ≠ order sensitivity; Hankel
  effective dimension 19 (model) vs 18 (data); state atlas; per-byte loss; three seeds agree on gauge-free quantities.
- Text-tree byte-pair nodes vs bigram PMI: |r| ≤ 0.10 (v1's "align with bigram statistics" used subspace cosines; weak).
- Class root analysis, dead leaf directions (a quarter of level-1 norm acts on unreachable inputs), Fashion features.
- Balance: trained/min-norm norm² 4–23× chains, 14.5–29.7× trees; conserved charge D; Adam drives networks away from balance
  (chain from balanced init 1.01 → 13.7; tree 2.05), SGD stays near (1.22; tree 1.02); SGD's drift of D is exactly the η² term
  (Frobenius norm predicted within 2.5%); Adam's drift 13–40× larger.
