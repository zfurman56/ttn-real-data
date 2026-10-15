FACT-CHECK (by the author):
- "Its singular values therefore correctly rank directions by data use" overstates: say they then track what the data uses, at
  least for truncation in this tree.

COLD READ (a fresh reader who saw only this section):
- Say the dataset (MNIST digits) and the model plainly: 64 image patches feed a binary tree; every internal bond has dimension 32.
- Tucker singular values: say which index is the rows (one leg) and that the other two are merged as columns; each leg has its own
  spectrum. Truncation = projecting that leg onto its top r singular vectors.
- Avoid "gauge orbit"; e.g. "the balanced gauge is the change of basis that minimises the sum of squared weights without changing
  the function". Use ONE name, "balanced gauge" (figure pills will say "balanced gauge").
- The mechanism (leaf states span only 18 of 32 channels; in the trained gauge ~a quarter of the first-level core's squared weight
  acts on directions no input reaches) belongs in the main text, briefly — it is the reason.
- Put 95.6% and 10.5% (chance = 10%) in the main text.
- The chain-language-model flat-spectra result is unrelated to the image claim: keep it as a short separate sub-block or a
  collapsible, clearly labelled.
- The correction about the earlier two-block claim: keep it as a footnote but make it self-explanatory; "readout" in a footnote
  needs a gloss (the root's final linear map to class scores).
- Undefined: Tucker rank, bond, core, height (1 = just above the leaves), root, effective rank, leaf states, channels.

ROUND 2 FACT-CHECK (your latest draft is good; fix only these):
- The unreachable-directions explanation is a likely reason, not a tested mechanism: we measured that leaf states span 18 of 32
  channels and that ~a quarter of the first-level core's squared weight acts on unreachable directions in the trained gauge, but we
  did not directly test that these directions are the ones inflating the leading singular values. Say "A likely reason: …" and drop
  "useless singular values" / "wastes".
- "Singular values then track what the data uses" → "…at least for truncation in this tree".

ROUND 3 (second cold read by a fresh reader; your draft is much better — fix these, keep the rest):
- Gauge labels (pills reading "trained gauge", "balanced gauge", "gauge-free") appear on this section's figures. Define gauge in ONE
  plain main-text sentence before the first figure, e.g. "The same network can be written in many equivalent bases on its internal
  bonds (its gauge); 'trained gauge' means the tensors exactly as training left them, 'balanced gauge' the equivalent form with the
  smallest total squared weights, 'gauge-free' a measurement through the outputs that is the same in any gauge." (Only the labels this
  section uses.)
- "all cores below the root (the final node)" → "every core except the root (the top node, which outputs the class scores)".
- "leaf states span only 18 of 32 channels" → "the leaf vectors use only 18 of their 32 dimensions".
- Height: say in the main text that height 1 = the cores just above the leaves.

ROUND 4 (editor's note — brevity): answering the cold readers made the opening paragraphs long. Restructure:
- First block: 2–4 short sentences: the question and the answer in plain words (no definitions beyond a few words).
- Immediately after it, ONE details block titled "How to read this section" (or similar) with the setup and every definition (model,
  height/lag, projection, probe, shrink factor, gauge labels, etc.). Figures' gauge labels now show their definition on hover, so the
  gauge sentence belongs in this block, not in the mainline.
- Then the figure(s), each preceded by at most 1–2 sentences.
- Keep each mainline text block ≤ 70 words. Do not repeat the same definition in several blocks.
- If this section has no gauge-labelled figures, drop the gauge definition entirely.
