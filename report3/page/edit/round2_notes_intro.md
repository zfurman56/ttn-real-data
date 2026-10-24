## Section-specific notes
- "Decisive experiment" is an overclaim: call it the experiment that would most change the picture.
- The stepping-stone experiment adds lags 2–5 (lag 1 is already present as a strong dependency), not "lags 1–5".
- The ledger in the appendix lists nine falsified mechanisms, not seven.
- "With no sharp parameter events" in the first paragraph conflicts with footnote 1 and with the blind control (broad events would be
  invisible). Say "no sharp parameter events detected" or drop it from the summary.
- "leaves its initial plateau via discrete log(1/ε) saddle escapes" was misread as "log(1/ε) of them". Say the escape times scale with
  log(1/ε).
- "the phenomenon survives" the reduction should be hedged in the same sentence: the signatures survive, which is necessary but not
  sufficient (a shift register reproduces most of them).
- The cold reader found ~700 words with collapsibles too dense for a 2-minute summary. Make the summary shorter: five short paragraphs or
  a numbered list of five items, one or two plain sentences each, few numbers. Define "bottom system" in a clause where first used.
  Rename the definitions collapsible to "Definitions used on this page". The second collapsible (checkpoints) mostly repeats; cut it or
  fold the few numbers into the definitions collapsible.
- "TinyStories forgets ε" needs a plain gloss: "on TinyStories, runs started at different init scales line up after ~50–90k steps".
- "versus 1.52× for log(1/ε)" was hard to parse: say "a clock set by the init would give 1.52×".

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
