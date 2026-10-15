FACT-CHECK (by the author):
- The bond Gramians here are Gramians of the parameter tensors (the tensor contracted with itself over all legs but the bond), not
  data covariances. Fix the definition.
- "Training selects one arbitrary point on this gauge orbit": not arbitrary — the point is set by the training dynamics (gradient
  flow conserves the charge). Say "training ends at one point of the orbit, set by the training dynamics".
- "Discrete SGD tracks this continuous conservation closely. Adam breaks it entirely": SGD drifts by a small, exactly predictable
  amount (its η² term); Adam's drift is 13–40× larger on the chain bonds. Avoid "entirely", "perfectly", "immense", "massive".
- "SGD from a small balanced initialization exhibits perfectly ordered, staged learning": say the output (Hankel) singular values
  switch on one after another between steps 3,500 and 8,100 — an ordered ramp, not separated plateaus. Use 3,500–8,100 (not 9,150).
- Fix the "stages" caption accordingly ("SGD stages learning" → "output modes switch on one after another under SGD").
- Keep: relative to the bond Gramians, SGD's final state-bond imbalance (0.38) is not smaller than Adam's (0.32).

COLD READ (a fresh reader who saw only this part):
- "Gradient flow is theoretical continuous training" → "gradient flow (gradient descent with an infinitesimal step size)".
- "exactly predictable … within 2.5 percent" reads as a contradiction: say the drift equals the η² term of each step (η = learning
  rate) and integrating it predicts the drift's size to within 2.5%.
- Do not repeat "Look for" in prose and captions; put look-for content in captions only.
- Define briefly: Gramian, Hankel singular values, Tucker rank, Frobenius norm, D (the imbalance charge), copy init, balanced init,
  min-norm/balanced gauge (use "balanced gauge").
- Introduce the runs once: the chain retrained four times (Adam/SGD × copy/small balanced initialisation) plus image-tree runs
  (seven runs in total).
- The prose numbers 10,740 / 766 vs the figure's 1.07e+4 / 767 — use the figure's rounding (about 10,700 and 767).
