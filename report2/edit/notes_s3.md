FACT-CHECK (by the author):
- Do not write "Figure emerge" / "Figure matched" (internal ids); refer to "the figure below".
- "This memory capacity overshoots its final level" → "the memory overshoots: it peaks above its final level, then settles".
- Remove "Notice how the vertical line aligns with the shedding of excess memory" — not supported (the excess memory drains over the
  same broad span, but not aligned with the line).
- Details: at step 50 (Adam, small start) the state holds 4.2 bits about the byte JUST READ and 4.0 about the one before (not
  "previous byte" and "the byte before that").
- Footnote on "optimizer": ALL runs use a single seed (not only SGD); the SGD runs differ in learning rate and number of steps.
- The emerge look-for line should point at the content: the memory jumping up and peaking, and the space shrink factor separating
  from the letter's only near the end.

COLD READ (a fresh reader who saw only this section):
- Introduce the four runs (Adam or SGD × copy or small initialisation) in the main text — the figure's run tabs need them.
- Move the meaning of "optimizer" (= the whole recipe: optimiser, learning rate, steps; one seed each) into the main text.
- Define in a phrase: linear probe, copy initialisation, small balanced initialisation, bits per byte, shrink factor (1 = nothing
  forgotten; below 1 = the earlier change's effect shrinks), "reset at spaces" (the space's shrink factor dropping well below the
  letter's), state of size 64.
- Use ONE name for the quantity: "shrink factor" (the figure's axis label will say "shrink factor").
- Numbers must agree with the figure: the figure says the reset is half-way at 99% of the loss drop for SGD from the small start;
  write "98–99% (SGD)".
- "A shared core updates a state vector at every byte" → e.g. "the same tensor is applied at every byte to update a hidden state".
- Cut the "Additional gradient-flow measurements" box: at most one short sentence pointing to the appendix.
- Captions should not repeat the panel list verbatim; say what to read off.

ROUND 3 (second cold read by a fresh reader; your draft is much better — fix these, keep the rest):
- Gauge labels (pills reading "trained gauge", "balanced gauge", "gauge-free") appear on this section's figures. Define gauge in ONE
  plain main-text sentence before the first figure, e.g. "The same network can be written in many equivalent bases on its internal
  bonds (its gauge); 'trained gauge' means the tensors exactly as training left them, 'balanced gauge' the equivalent form with the
  smallest total squared weights, 'gauge-free' a measurement through the outputs that is the same in any gauge." (Only the labels this
  section uses.)
- The first paragraph is a wall: split into (1) the model and the two measured quantities, (2) the four runs, (3) the finding.
- Define "plateau" (the initial stretch where the loss does not move) and "prediction difference" (how far the next-byte prediction
  moves after an earlier one-letter change). Explain the panel's label "here a space erases less than a letter": in mid-training under
  SGD the space's shrink factor is briefly above the letter's.
- Write "85–90% (Adam) and 98–99% (SGD)" consistently.

ROUND 4 (editor's note — brevity): answering the cold readers made the opening paragraphs long. Restructure:
- First block: 2–4 short sentences: the question and the answer in plain words (no definitions beyond a few words).
- Immediately after it, ONE details block titled "How to read this section" (or similar) with the setup and every definition (model,
  height/lag, projection, probe, shrink factor, gauge labels, etc.). Figures' gauge labels now show their definition on hover, so the
  gauge sentence belongs in this block, not in the mainline.
- Then the figure(s), each preceded by at most 1–2 sentences.
- Keep each mainline text block ≤ 70 words. Do not repeat the same definition in several blocks.
- If this section has no gauge-labelled figures, drop the gauge definition entirely.
