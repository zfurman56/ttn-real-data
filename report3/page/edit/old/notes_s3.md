- "identical to the checkpoint resolution": state it: checkpoints are 2–7% apart in step count at these times, and the k = 7 difference
  (87.5k vs 90.1k) is exactly one checkpoint apart. So the t<sub>50</sub>s agree to within one checkpoint at every k.
- "a deterministic gradient-flow analysis loses nothing" is too strong: say "so analysing the deterministic gradient flow is enough to study
  this system's slow regime".
- One seed, one init; batch 512 out of 262,144 windows. Say so in the numbers collapsible (a smaller batch was not tested).
- ℓ 7.0 vs 7.4 (6%) is reported without comment: add "(ℓ is a noisier measure)" or drop it from the mainline-adjacent text.
- Cut the TinyStories slow-regime numbers and the ℓ definition from the "How to read" collapsible (not used here).
## Editor's guidance for this round (applies to every section)
- Cold readers now mostly complain that this section refers to things defined elsewhere on the page. That is expected; do not try to
  re-explain the whole page. Fix only: (a) terms this section's claim depends on (define in a clause), (b) phrases that read as
  contradictions, (c) any statement stronger than the facts.
- Do not add length. If you add a clarifying clause, cut something else. Numbers beyond the 1–3 that carry the claim belong in
  collapsibles.
- Each experiment here is a single run (one seed, one init) unless the facts say two seeds; say so once, briefly, in a collapsible or a
  footnote, not in every sentence.
