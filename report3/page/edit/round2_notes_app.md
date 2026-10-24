## Section-specific notes
- Blind test: the cross-run calls were 3 of 4 correct (two planted runs and one twin identified) with 1 abstention (one planted run could
  not be told from its twin). "identified 3 of 4 planted runs" is wrong.
- Falsified table: say "each was contradicted by its first targeted intervention" rather than implying exhaustive refutation; the frozen-
  kernel and memory-length rows are single tests. Define in a few words: "carrier" (state directions that carry information across positions),
  "switch-off decay" (how a learned dependency decays after it is removed from the data). Where a mechanism's name cannot be explained
  from the facts given (e.g. "interference-limited transport"), keep the name and the killing fact but do not invent a definition.
- Student–teacher part: do not say "reproduces TinyStories dynamics"; say it matches closely, with ℓ 8% lower at 100k and a weaker space
  reset.
- Gauss–Newton part: keep it short; the cold reader suggested cutting the 7×10<sup>−15</sup> detail.
- "Checklist thresholds are heuristics" is content-free: either say "the verdict thresholds (e.g. lag-ordered = rank correlation ≥ 0.8) are
  heuristic" or drop.
- Define "re-escape delay saturates in the shrink factor" in plain words (after shrinking the read part by a factor, the time to regrow
  stops increasing beyond some shrink) or drop it.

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
