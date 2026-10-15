FACT-CHECK (by the author):
- "Recovered information drops 0.6 times per step" is wrong/ambiguous: it falls by a factor of about 0.6 per step (each step back
  keeps ~60% of the bits).
- "zero bits beyond ten steps" → "about zero".
- "The trained chain actively deletes information" — say "keeps less than the untrained chain from three steps back on".
- On-figure cards use the label "cost of deleting its fluctuations"; the text should use the same idea consistently (clamping the
  direction to its average = removing its fluctuations). Pick one phrase and use it.

COLD READ (a fresh reader who saw only this section):
- "Recovered information drops 0.6 times per step" → "shrinks by a factor of about 0.6 with each step back".
- "We clamp the state's principal directions to their averages and measure the prediction penalty" → e.g. "we freeze the state's
  component along one direction at its average value and measure how much worse the predictions get".
- "halves after a space" — it is a factor 0.53 per space crossed, not a one-off halving at a fixed point; phrase accordingly.
- Footnote "Groups are formed by what actually followed" is cryptic: say "we did not insert spaces; we grouped real text windows by
  whether a space or newline happened to follow the changed letter".
- Move the probe caveat (decodable ≠ used) into the main text (one short sentence).
- Undefined: gauge / gauge-free / trained gauge, copy initialisation ("near the identity map"), linear probe, bits recovered (what is
  measured, in which units), I(byte j back; next byte), principal directions, balanced accuracy, Tucker direction.
- Define "uniform" (the same core at every step).
- The feature-probe table (in-quote is the one feature needing longer memory) carries a claim; give it one main-text sentence.
- Shorten the "exact numbers" collapsibles; cut "Other readable directions" to two sentences.
- The card footer shows "cost … · Z 58" and a bar; the caption should explain: bits per byte lost when the direction is frozen;
  "58" = standard deviations above freezing a random direction; the grey band = 20 random directions.

ROUND 2 FACT-CHECK (your latest draft is good; fix only these):
- "the same core matrix at every step" → "the same core tensor (a 64 × 32 × 64 array; the byte picks a 64 × 64 matrix from it)".
- "Feature probes confirm that tracking quotation marks uses longer memory" → "…that whether the text is inside quotation marks is
  decodable beyond what the last three bytes give" (decodable, not "uses").

ROUND 3 (second cold read by a fresh reader; your draft is much better — fix these, keep the rest):
- Gauge labels (pills reading "trained gauge", "balanced gauge", "gauge-free") appear on this section's figures. Define gauge in ONE
  plain main-text sentence before the first figure, e.g. "The same network can be written in many equivalent bases on its internal
  bonds (its gauge); 'trained gauge' means the tensors exactly as training left them, 'balanced gauge' the equivalent form with the
  smallest total squared weights, 'gauge-free' a measurement through the outputs that is the same in any gauge." (Only the labels this
  section uses.)
- Define χ (the size of the state vector), lag j (how many steps back the byte was read), balanced accuracy (in the main text where
  the table is mentioned).
- The untrained curve rises again at large lags: the untrained chain keeps the first bytes of each 16-byte window best (they were
  read from a fixed start state). Say this in a short footnote on the untrained-chain sentence.
- In the feature table, bold marks probes that beat the last-three-bytes baseline. Position in word scores 0.83 vs 0.94 for the
  baseline: it is readable but not beyond the last three bytes. Avoid "confirm"; say "only whether the text is inside quotation marks
  is clearly decodable beyond the last three bytes".
- Shrink factor: say "per byte read: 0.97 when that byte is a letter, 0.53 when it is a space".

ROUND 4 (editor's note — brevity): answering the cold readers made the opening paragraphs long. Restructure:
- First block: 2–4 short sentences: the question and the answer in plain words (no definitions beyond a few words).
- Immediately after it, ONE details block titled "How to read this section" (or similar) with the setup and every definition (model,
  height/lag, projection, probe, shrink factor, gauge labels, etc.). Figures' gauge labels now show their definition on hover, so the
  gauge sentence belongs in this block, not in the mainline.
- Then the figure(s), each preceded by at most 1–2 sentences.
- Keep each mainline text block ≤ 70 words. Do not repeat the same definition in several blocks.
- If this section has no gauge-labelled figures, drop the gauge definition entirely.
