- Define "strength" once where planted dependencies first appear: a planted dependency of strength s at lag d adds s·φ(x<sub>t+1−d</sub>)ψ(y) to the log-odds of the next symbol y, where φ and ψ are ±1 patterns over the 4 symbols (so strength is a log-odds coefficient; 0.15–0.25 is weak, 1 is strong).
- The heading bundles two results; keep it short and make both halves plain, e.g. "Equal strengths are still learned in lag order, and strength matters weakly".
- Mainline says k = 2..7 while the figure shows k = 1..7: say the figure shows all k and that k = 1 includes the strong lag-1 dependency.
- Use the same numbers in the mainline as in the figure (−0.37 and −0.68), not "about −0.4 / −0.7".
- Lags 3, 4, 5 differ by only ~2.5k steps in one run: say "ordered, with k = 3–5 close together".
- Move the caveat that Δa(t) may probe a different object (learned earlier than the law's own long-range information) into the mainline
  sentence about the β result in a few words.
- The fitted-line labels in the β figure overlap a dashed line; I am moving them. No action needed beyond the caption.
## Editor's guidance for this round (applies to every section)
- Cold readers now mostly complain that this section refers to things defined elsewhere on the page. That is expected; do not try to
  re-explain the whole page. Fix only: (a) terms this section's claim depends on (define in a clause), (b) phrases that read as
  contradictions, (c) any statement stronger than the facts.
- Do not add length. If you add a clarifying clause, cut something else. Numbers beyond the 1–3 that carry the claim belong in
  collapsibles.
- Each experiment here is a single run (one seed, one init) unless the facts say two seeds; say so once, briefly, in a collapsible or a
  footnote, not in every sentence.
