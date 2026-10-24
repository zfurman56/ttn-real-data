- Mainline bullets: one sentence each (the tempting inference and why it fails); move numbers (4.6×, 25%, 700–19,000×, 0.5–1.2×) into
  the collapsibles.
- "Gauss–Newton runs differ by 25%" is unclear: it means Gauss–Newton runs started from the original and from the basis-transformed
  parameters (same function) differ by only 25% in the late-lag probe, while GD runs differ 4.6×.
- Cut "or more generally one mechanism from another".
- Define "mobility" in a clause (how fast the late-lag outputs can move per step of gradient descent, from the kernel), or avoid the word.
- The "nearly orthogonal" and "700–19,000× too large" belong together in one sentence: the predicted velocity is both far too large and in
  the wrong direction.
- Sparse-law control: "at threshold" means the detector score equals the significance threshold set from surrogate runs; say so in a
  clause.
## Editor's guidance for this round (applies to every section)
- Cold readers now mostly complain that this section refers to things defined elsewhere on the page. That is expected; do not try to
  re-explain the whole page. Fix only: (a) terms this section's claim depends on (define in a clause), (b) phrases that read as
  contradictions, (c) any statement stronger than the facts.
- Do not add length. If you add a clarifying clause, cut something else. Numbers beyond the 1–3 that carry the claim belong in
  collapsibles.
- Each experiment here is a single run (one seed, one init) unless the facts say two seeds; say so once, briefly, in a collapsible or a
  footnote, not in every sentence.
