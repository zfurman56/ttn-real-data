## Section-specific notes
- The table changed: main-path steps are now numbered 1–7 (1 TinyStories, 2 teacher samples, 3 realisable teacher, 4 alphabet, 5 window 8,
  6 χ 32, 7 exact GD) and the capacity branch and side switches are unnumbered rows marked "branch". Use these numbers if you refer to steps.
- "Every checklist signature ... survives" conflicts with the changes at 4 classes. Say what survives (plateau then escape, late growth,
  lag order, no detected sharp events, weak strength dependence) and what changes at 4 classes (space reset gone, steeper per-lag clock,
  init-scale signature) in the same breath.
- The shift-register caveat is the key caveat of this section: put it in the mainline as one sentence (not only a footnote).
- The "Step-by-step numbers" collapsible duplicates the table: keep only the numbers that are not in the table (ℓ and I<sub>&gt;4</sub> values,
  capacity numbers), and note that ladder ℓ values use a concatenated-window estimator (TinyStories 4.09 at 400k, vs 3.83 on contiguous
  text).
- "Step 6 finishes within the budget" vs "ℓ still growing": say the information beyond 4 symbols nearly saturates (94% by 400k) while ℓ
  keeps growing.
- "All seven checklist items survive quantitatively" for the χ-128 teacher is an overclaim: its init-scale signature was ambiguous.
- Define "space reset" in a clause; "0.1-dex" → "0.1-decade".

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
