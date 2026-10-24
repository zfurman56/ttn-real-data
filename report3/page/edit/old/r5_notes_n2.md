- Fact: the ladder removes SIX ingredients (real text, teacher/student mismatch, alphabet size, window length, bond dimension, sampling
  noise), not seven.
- The opening sentence is too dense (one sentence holding the ladder, the bottom-system spec and the GD = SGD result). Split into two
  plain sentences; the bottom system's spec can be "4 symbol classes, window 8, χ 32, trained on the exact expected loss".
- "Δa(t) feature-amplitude times" was unreadable: say "the time to learn one lag-6 feature" and keep Δa for the collapsible.
- "turns steep 1/ε growth of lag-2 escape time τ (init scale ε) into a nearly ε-independent delay" → plain: "with lag 1 present, lag 2
  follows it after a roughly constant delay at every init scale, instead of slowing steeply as the init shrinks".
- Look-for lines: the right panel of the stepping-stone figure shows halfway times, not a "flat delay"; say "lag 2 tracking just above
  lag 1".
- The init-scale item: keep "leaving open whether ..." but say it plainly: "so the bottom system may not be the same regime".
## Editor's guidance for this round
- The whole mainline is now 769 words; the hard target is ≤ 700. Trim this section to its budget (count words, including the figure
  title, look-for line and caption).
- But do not compress into telegraphic jargon (e.g. "shared per-byte core", "Trajectory-conditioned kernels (shorter lags fixed)",
  "Δa(t) feature-amplitude times"): cold readers could not parse those. Cut whole facts instead, and write the remaining ones in plain,
  complete sentences. A reader should understand the mainline without opening a collapsible.
- Do not re-define the model in every section's mainline: "our tied MPS model" is enough; the definitions live in collapsibles and in
  the appendix.
