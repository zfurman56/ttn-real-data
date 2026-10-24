- The page was restructured; the appendix gains two parts. Add, as the FIRST part, "a0: Setup and definitions" consolidating: the model
  (tied MPS: one shared 3-index core at every position, state of size χ, linear readout + softmax, plain gradient descent on cross-entropy
  from a small balanced init of scale ε, ε = 0.1 unless stated; each experiment is a single run unless two seeds are stated); the
  TinyStories setting (73 byte symbols, 16-byte windows, χ 64, SGD lr 0.02, batch 512); the bottom system (4 symbol classes consonant /
  vowel / separator / punctuation from clustering the bytes, window 8, χ 32, exact population GD over all 4<sup>9</sup> windows of a fixed
  law, lr 0.02); long-range information I<sub>&gt;k</sub> (bits per symbol the model gains from context more than k symbols back: its loss
  when only the last k symbols are kept, by mixing over contexts that share them, minus its full-context loss); t<sub>50</sub>/t<sub>90</sub>;
  memory length ℓ = 1/(λ<sub>1</sub> − λ<sub>2</sub>) from the top Lyapunov exponents of products of per-symbol transfer matrices; planted
  dependency strength (adds s·φ(x<sub>t+1−d</sub>)ψ(y) to the next-symbol log-odds, φ, ψ = ±1 patterns); the time unit τ = lr × steps in the
  toy.
- Add a part "a7: The shift-register benchmark": a fixed, decaying shift register (memory weights ρ<sup>d</sup> imposed, only per-lag output
  weights trained; analytical, not a run) gives a log-t frontier, lag ordering, smooth motion and strength-independent fractional learning
  times exactly, so these signatures surviving the simplification is necessary, not sufficient, for "the same regime".
- Keep the existing parts; they were fact-checked. Keep each part short.
