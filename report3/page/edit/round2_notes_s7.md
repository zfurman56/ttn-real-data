## Section-specific notes
- Say in the opening which mechanisms are at stake: these diagnostics cannot tell a saddle-to-saddle cascade (a sequence of escapes from
  saddles) apart from smooth, conditioning-limited learning, or more generally one mechanism from another.
- Each bullet's bold lead should state the tempting conclusion, not a neutral fact (e.g. "Natural gradient removes the slow regime, so it
  must be a conditioning effect" → why that doesn't follow).
- "missed all 3 planted runs because parameter changes spread across many directions" is a causal claim the facts do not make. The facts
  say: detectors miss events spread over 0.5–1 decade of time; the planted change was also spread over many directions. Do not say
  "because".
- "Detectors find no sharp parameter events" as a heading reads like a finding; reword as the tempting inference ("No sharp events were
  detected, so learning is smooth").
- The conditional-kernel bullet: "within 0.5–1.2×" means predicted / measured half-times; say so. The velocity failure (700–19,000× too
  large) belongs in the mainline sentence, not only a footnote.
- The step-detector point: a detector that labels smooth polynomial curves as steps just as often is uninformative; say that plainly.
- The sparse-law event is a positive result about a different law; move it out of the detector footnote into the detector collapsible only.
- Cut ℓ and other unused definitions from the "How to read" collapsible. Define "twin runs" (identical runs without the planted dependency)
  and "decade" (a factor of 10 in training steps).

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
