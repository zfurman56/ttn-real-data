## Shared definitions (re-introduce briefly whatever this section uses; the reader may land here first)
- The model: a tied matrix product state (MPS) language model: one shared 3-index core applied at every position; the state after
  each symbol is a vector of size χ (the bond dimension); the next-symbol prediction is a linear readout plus softmax. Trained by
  plain gradient descent on cross-entropy from a small balanced initialisation of scale ε (ε = 0.1 unless stated).
- TinyStories setting: bytes (73 distinct symbols), 16-byte windows, χ = 64, SGD with learning rate 0.02 and batch 512.
- The slow regime: the long phase after the early saddle-to-saddle escapes (from roughly 30k steps to beyond 1.2M) in which the model
  slowly learns to use context further back.
- Long-range information I<sub>&gt;k</sub>(t): the bits per symbol the model gains from context more than k symbols back (its loss when
  only the last k symbols are kept, by mixing over contexts that share them, minus its loss with the full context). "Lag" = distance
  back in the sequence. t<sub>50</sub>(k) = the step at which I<sub>&gt;k</sub> reaches half of its final value (t<sub>90</sub>: 90%).
- Memory length ℓ: the decay length (in symbols) of the influence of past input on the state, ℓ = 1/(λ<sub>1</sub> − λ<sub>2</sub>) from
  the top two Lyapunov exponents of the products of per-symbol transfer matrices.
- The bottom system (the end of a simplification ladder, each step removing one ingredient): tied MPS, 4 symbol classes
  (consonant / vowel / separator / punctuation, obtained by clustering the bytes), window 8, χ = 32, trained by exact population
  gradient descent (the full expected loss over all 4<sup>9</sup> windows of a fixed law, no sampling), lr 0.02, ε = 0.1. Because the
  law is enumerable, all information measures are exact there.
