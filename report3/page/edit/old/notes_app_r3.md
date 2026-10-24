- Positional conflict row: add the logic in a clause (if cancellation between positions caused the slowness, training on one position
  should be faster; it was slower).
- Exceptional-point row: say the velocity share (0.5%) is below the ~1.6% expected for a random direction, i.e. no enrichment.
- Blind test: explain the counts: 5 runs; the analyst made 4 calls (two runs planted, one run a twin, and one pair undecided).
- "Gauss–Newton runs differ by 25%": runs from the original and the basis-transformed (same-function) parameters differ by 25% under
  Gauss–Newton, vs 4.6× under GD.
- Put the Gauss–Newton per-lag half-times into a small table (lags 4–8: GD steps 57k / 9.3k / 37k / 64k / 73k vs GN steps 8 / 2 / 5 / 8 / 7).
- Define "space reset" (how much reading a space or other separator shrinks the influence of earlier input) where used.
- Footnote "bought just 1k–10k GD steps": say "were worth only 1k–10k GD steps".
- Use "contradicted" (fine) but say once that each row is a single targeted test, not an exhaustive refutation.
## Editor's guidance for this round (applies to every section)
- Cold readers now mostly complain that this section refers to things defined elsewhere on the page. That is expected; do not try to
  re-explain the whole page. Fix only: (a) terms this section's claim depends on (define in a clause), (b) phrases that read as
  contradictions, (c) any statement stronger than the facts.
- Do not add length. If you add a clarifying clause, cut something else. Numbers beyond the 1–3 that carry the claim belong in
  collapsibles.
- Each experiment here is a single run (one seed, one init) unless the facts say two seeds; say so once, briefly, in a collapsible or a
  footnote, not in every sentence.
