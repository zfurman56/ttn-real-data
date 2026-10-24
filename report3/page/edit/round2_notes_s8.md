## Section-specific notes
- Factual error: the mainline said the lone lag-6 dependency "learns when weaker dependencies fill intermediate lags". That has NOT been
  tested; it is exactly what this experiment would test. What was measured: a different law with a dependency at every lag is fully
  learned. Fix.
- The heading says "single intervention" but the body lists several parts. Name the one experiment plainly (add the missing lags 2–5 back
  one at a time, at three init scales, with delays predicted beforehand); the reverse sweep and the second ladder step are additions.
- "log-t memory-length ℓ (state decay length) growth sums the delays" was unparseable: say "the log t growth of memory length would be the
  sum of these delays".
- "or smaller χ": say why in a clause (with less spare state capacity, as in the χ = 3 toy, the delays did not depend on ε), or drop.
- Footnote 2 ("the 16-class step preserves the TinyStories signature") seemed to contradict "open": say that at 16 classes the
  init-scale signature matches TinyStories, which is why the test would move there.
- The two footnotes duplicate the collapsibles: drop them or keep one short one.
- Cut the ℓ, t<sub>50</sub>/t<sub>90</sub> definitions from this section unless used; define "delay" (time between consecutive lags reaching
  half of their information) and "flat law" or say "a law with one dependency at every lag".
- Do not say the bottom system "is the right stand-in"; say "would be a good stand-in".

## Notes that apply to every section (from cold readers who saw only this section, and from the fact-checker)
- The mainline is too dense: cold readers called the opening "one 150-word sentence chain" stuffed with dash-parentheticals. Rewrite the
  opening as 2–4 normal sentences: the question, the answer, and the 1–2 numbers that carry it. Re-introduce the model in at most ten
  words ("our tied MPS language model"); do not restate its definition in the mainline. Keep the mainline before the first figure under
  ~110 words.
- Define a term in a short clause at its first mainline use only if the claim needs it (e.g. "the bottom system, our smallest exactly
  computable version (4 symbol classes, window 8, χ 32, exact population gradient descent)"). Put all other definitions in the first
  collapsible. Do not use undefined coinages in the mainline ("skeleton", "flat law", "seeding", "clock", "carrier", "checklist"): either
  define them in a clause or say it plainly ("a strong lag-1 dependency", "a law with one dependency at every lag").
- No duplication: a footnote must not repeat a collapsible; the sentence leading into a figure must not repeat its "Look for" line (one
  short sentence on why the figure matters is enough, or none).
- When a caveat undercuts the headline claim, put the hedge in the mainline sentence itself (a few words), and the detail in a footnote.
- Keep the active "we" voice. Avoid "demonstrates", "establishes", "retains", "stays", "never".
