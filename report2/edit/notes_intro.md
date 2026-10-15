FACT-CHECK (by the author):
- Finding 2: "this forgetting is fully learned" overstates; say the untrained chain keeps its whole window decodable, so the
  forgetting comes from training. "spacing halves prediction impact" is unclear: say "after a space, an earlier change moves the
  predictions about half as much".
- Finding 4: "truncating cores" → "truncating every non-root core of the MNIST tree".

COLD READ (a fresh reader who saw only this part):
- "balance" is only glossed in a footnote; pick ONE name — use "balanced gauge" everywhere (say once that it is the gauge of
  minimum total parameter norm). Figure labels on the page will read "balanced gauge".
- Numbers must agree: use 95.6% (not 96% in one place and 95.6% in another).
- The separate top summary box will be removed; the intro's findings list is the summary. So make the findings list stand on its
  own, concrete, with the key numbers; and do not repeat the same list in prose.
- "Memory appears before the loss moves and overshoots while the loss falls" is cryptic: say what "memory" means (bits about recent
  bytes that a linear probe can read from the state) and what overshooting means (it rises above its final level, then settles).
- "spaces halve how much an earlier change moves the predictions" is hard to parse; e.g. "after a space, a change made earlier in the
  text has about half as much effect on the next prediction".
- "finding the real data examples that score highest or lowest on a Tucker singular direction of a core" is too dense; e.g. "showing
  which real examples most strongly activate each singular direction of a tensor".
- Undefined: core, height, uniform matrix product state, bond, probe, gauge-free, bits per byte, chance accuracy. Define briefly or
  avoid in the intro.
- "emergence runs" and "All details about balance itself" assume context. The appendix can be mentioned once as "the appendix
  (collapsed at the bottom)".
- Model training details (Adam, batch size, warmup) can stay in one collapsible; fold the gauge key into the first mention of
  "gauge" (short), not a separate block.

ROUND 2 FACT-CHECK (your latest draft is good; fix only these):
- Finding 2: "Untrained networks remain decodable; forgetting is learned" is garbled → e.g. "An untrained chain keeps every byte of
  its window decodable, so the forgetting is learned."
- Finding 4: "Singular values work only in the balanced gauge" overstates → "For truncation, singular values pick out the
  important directions only in the balanced gauge: …".
- The first text block runs two paragraphs together; keep them as two <p> elements.

ROUND 3 (second cold read by a fresh reader; your draft is much better — fix these, keep the rest):
- Gauge labels (pills reading "trained gauge", "balanced gauge", "gauge-free") appear on this section's figures. Define gauge in ONE
  plain main-text sentence before the first figure, e.g. "The same network can be written in many equivalent bases on its internal
  bonds (its gauge); 'trained gauge' means the tensors exactly as training left them, 'balanced gauge' the equivalent form with the
  smallest total squared weights, 'gauge-free' a measurement through the outputs that is the same in any gauge." (Only the labels this
  section uses.)
- Move the gauge definition from the footnote into the main text (short). Gloss "Tucker rank" in a phrase where used (the number of
  singular directions kept on each leg of a 3-index tensor). Gloss "singular direction of a tensor": a singular vector of the tensor
  reshaped into a matrix along one of its legs.
- Finding 3: say what it means in plain terms: "the network learns to forget at spaces only late in training, when 85–99% of the loss
  drop is done".

ROUND 4 (editor's note): keep the intro to ≤ 120 words of mainline before the findings; the gauge sentence can stay but shorter. Make
finding 1 match §1's claim: "Higher tree nodes respond to larger pieces of digits, and the top ones are class-specific".
