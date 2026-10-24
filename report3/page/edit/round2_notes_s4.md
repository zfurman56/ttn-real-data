## Section-specific notes
- Heading "need shorter lags as stepping stones" states the lead as fact. Hedge it (e.g. "A lone long-range dependency is not learned;
  with shorter lags present it is").
- The lone law is not "isolated": it contains a strong lag-1 dependency. Say "a lag-6 dependency with nothing at lags 2–5 (only a strong
  lag-1 dependency)". The flat law has the same strong lag-1 dependency plus 0.15 at every lag 1–8; do not say "weaker dependencies at
  every intermediate lag" without that.
- Explain why the plot uses I<sub>&gt;1</sub>: everything beyond the shared lag-1 dependency, so for the lone law it is exactly the lag-6
  information.
- The flat-law run is 400k steps long (why its curve ends there); the lone run was extended to 1.6M. Say so in the caption. The flat curve
  rises in two phases (plateau near 0.5 around 20k–60k); no need to explain, but do not call the rise smooth.
- The toy figure: the "Look for" line said "constant vertical offset", which is wrong on a log axis (the delay is constant in τ, so the
  log-gap shrinks). Say "lag 2 follows just above lag 1 at every ε (delay 72–153 τ)". Axis: the y-axis is "halfway time, in lr × steps".
- "ε-independent delay": the delays are 153, 83, 72, 88, 116 τ across ε = 0.5 … 0.05, versus lag-2-alone times that grow 60-fold; say
  "roughly constant (72–153 τ) while ..." rather than exactly independent.
- The χ = 4 caveat undercuts the lead: mention it in a few words in the mainline sentence about the toy.
- "Not learned" in the lead: hedge in place ("not learned within 1.6M steps").
- Define "seeding" in a clause or rephrase: "consistent with the earlier escape supplying the small initial component that the later
  mode grows from, instead of the init".
- Define Delay and Speed-up in the table (delay = lag-2 time minus lag-1 time; speed-up = lag-2-alone time / lag-2-with-lag-1 time).
- The footnote and caveat collapsible should not both carry the same text.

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
