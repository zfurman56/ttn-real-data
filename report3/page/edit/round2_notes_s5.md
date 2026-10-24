## Section-specific notes
- The flat law contains a strong lag-1 dependency (strength 1) besides 0.15 at every lag. Say so in the mainline in a few words, and
  note that the order among k = 2..7 (all equal strength 0.15) is the informative part.
- The figure changed: no end labels; a colour legend k = 1..7 (light → dark). k = 3, 4, 5 halfway times are only 2–5k steps apart
  (76.9k, 79.5k, 81.9k); say "ordered", not "strictly ordered", or give the numbers.
- k = 7 dips slightly below 0 near 80k before rising: real (transient), mention in the caption in a few words.
- Single run, single init for each experiment: say so in a collapsible.
- β figure: the two dashed lines are slope −1 references through the β = 0.1 point of t<sub>50</sub> and of t<sub>90</sub>; the solid
  thin lines are the fits. Say that in the caption.
- "−0.37" comes from 4 points and the exponent drifts to −0.68 at t<sub>90</sub>: say "about −0.4 at halfway, −0.7 at 90%" in the
  mainline rather than a single "scaling exponent".
- Define the tilt in a clause in the mainline ("we add β to one lag-6 feature of the true log-odds").
- Footnotes 1 and 3 repeat collapsible text; keep one copy.
- Drop the TinyStories byte-setting numbers from this section's definitions (not used here).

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
