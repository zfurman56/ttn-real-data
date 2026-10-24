## Section-specific notes
- Figure title "the bottom system retains it" overclaims: seed 1 reaches 1.06 by 380k. Say the bottom system keeps it much longer.
- Mainline "the ratio stays at 1.3–1.4× at 100k" → "is still 1.3–1.4× at 100k and fades slowly".
- New fact for the fits collapsible: on TinyStories the best free rescale (×1.09 / ×1.15, rms 0.079 / 0.114 bytes) is only modestly
  worse than the best shift (0.062 / 0.075); the strong statement is that the rescale an init-set clock requires (×1.52 / ×2.0) fails
  (0.21 / 0.34). The table previously put 0.21 in a "rescale fit" column next to the bottom system's best-fit rescale; that mixed two
  different things. Make the columns consistent (best shift, best free rescale, log(1/ε) rescale) and say rms values are in different
  units for the two systems (bytes of ℓ vs bits of I<sub>&gt;4</sub>), so compare within a row only.
- The TinyStories ratio curve is noisy (one run per ε, level crossings on a noisy curve) and has an uptick at the last levels (~380k,
  where the ε = 0.03 run approaches its end). Say so in the caption.
- Figure changed: seeds now have different colours (seed 0 orange, seed 1 aqua dashed); the right panel's y-axis is ℓ in bytes.
- "clock" is undefined: say "the time at which a given amount has been learned" or define once.
- Explain in one clause why log(1/ε) is the init-seeded prediction: a mode growing exponentially from a seed of size ∝ ε needs time ∝
  log(1/ε) to reach a fixed size.
- The paragraph after the first collapsible repeats the figure's caption and look-for line; cut it to one sentence or drop.
- Define "bottom system" in a clause at first mainline use.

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
