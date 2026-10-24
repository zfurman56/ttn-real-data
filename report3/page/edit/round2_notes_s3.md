## Section-specific notes
- The figure changed: it now shows k = 1, 3, 5, 7 only (darker = longer range), exact GD as thick lines and SGD as orange dashed lines.
  Update the caption.
- Explain in the caption that the sharp rise at ~5k is the early escape (before the slow regime), and that small negative values right
  after it are real (the model briefly does worse than the k-symbol mixture).
- "identical across the first six lags": say "identical to the checkpoint resolution for k = 1–6".
- "ODE-level analysis is legitimate there" was read as a leap: say "so a deterministic (gradient-flow) analysis of the bottom system
  loses nothing" or drop.
- One seed, one init: say so in the collapsible.
- Cut ℓ and t<sub>90</sub> from the definitions collapsible unless used; the ℓ numbers can stay in the numbers collapsible with a short gloss.
- Window 8 vs 4<sup>9</sup>: say once that a window of 8 context symbols plus the predicted symbol gives 9-symbol windows.
- The footnote that repeats the TinyStories setting is too long: one sentence ("This is about the bottom system only; whether it is the same
  regime as TinyStories is open").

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
