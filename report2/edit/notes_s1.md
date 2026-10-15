FACT-CHECK (by the author):
- "purity reaches 0.83 near the root" → at height 5 (the root is height 6).
- Ladder look-for "diagonal strokes in the second row" is ambiguous (each height has two rows): refer to "the height-2 rows" and
  "the height-5 rows".

COLD READ (a fresh reader who saw only this section):
- First paragraph is dense: split method and result. Say "other two indices merged as columns" when reshaping. Say which singular
  vectors (left singular vectors, in the node's output space) and that the projection is a signed number per image.
- "Class purity ... top or bottom 50": say each set (top 50, bottom 50) is scored separately and then averaged over the node's top
  directions; explain the 0.17 baseline (50 random test images) in the main text.
- The middle heights are flat (0.61, 0.57, 0.55) and then jump to 0.83 — say this plainly in the main text, not in a footnote.
- "Top nodes distinguish half-digits" → give the example: e.g. 9s vs 3s/5s/8s.
- The balanced-gauge caveat (purity 0.69 instead of 0.83 at height 5) affects the headline number: one sentence in the main text or a
  footnote right on the number.
- Fashion-MNIST: flat purity weakens a general claim; keep it visible (one main-text sentence), details in a collapsible.
- The text-tree suffix result is a different experiment: give it its own clearly separated sub-block with a short lead-in (a bold
  run-in heading), and cut its collapsible to the essentials (the figure shows the spans).
- Undefined: gauge / trained gauge (pill appears before any gloss), receptive field, height, state, log-loss, base rate, direction
  0/1. Define in a phrase each.
- Look-for line: refer to "the height-2 rows" and "the height-5 rows", not row numbers.
- In the text, write a space explicitly, e.g. “d” followed by a space (“d␣”), and explain the ␣ symbol once.

ROUND 3 (second cold read by a fresh reader; your draft is much better — fix these, keep the rest):
- Gauge labels (pills reading "trained gauge", "balanced gauge", "gauge-free") appear on this section's figures. Define gauge in ONE
  plain main-text sentence before the first figure, e.g. "The same network can be written in many equivalent bases on its internal
  bonds (its gauge); 'trained gauge' means the tensors exactly as training left them, 'balanced gauge' the equivalent form with the
  smallest total squared weights, 'gauge-free' a measurement through the outputs that is the same in any gauge." (Only the labels this
  section uses.)
- Heading/claim: "increasingly complex" is not what purity shows (flat in the middle, jump at height 5). Claim instead: higher nodes
  respond to larger pieces of digits, and the top ones are class-specific.
- Explain the 0.17 random baseline: with 10 roughly equally common classes, the most common class among 50 random images makes up
  about 17% of them by chance.
- Define height (1 = nodes just above the leaves, which see two 4×4 patches; the root is height 6), receptive field (the part of the
  image a node sees), and the projection (the dot product of the node's state with the singular vector; a signed score per image).
- Make the purity sentence simple: "for each direction we take its 50 top-scoring and 50 bottom-scoring test images, find the share
  belonging to the most common class in each set, and average".

ROUND 4 (editor's note — brevity): answering the cold readers made the opening paragraphs long. Restructure:
- First block: 2–4 short sentences: the question and the answer in plain words (no definitions beyond a few words).
- Immediately after it, ONE details block titled "How to read this section" (or similar) with the setup and every definition (model,
  height/lag, projection, probe, shrink factor, gauge labels, etc.). Figures' gauge labels now show their definition on hover, so the
  gauge sentence belongs in this block, not in the mainline.
- Then the figure(s), each preceded by at most 1–2 sentences.
- Keep each mainline text block ≤ 70 words. Do not repeat the same definition in several blocks.
- If this section has no gauge-labelled figures, drop the gauge definition entirely.
