- "TinyStories loss drops (~8k–30k steps) into a smooth-looking slow regime": fine, but rewrite in plain words (e.g. "After its loss
  drops between ~8k and ~30k steps, ...").
- "(past-input decay length)" and "(bits/byte from >k bytes back)": write as short plain clauses ("how many bytes back the state still
  remembers", "the bits per byte the model gains from context more than k bytes back").
- Caption: one plain sentence.
## Editor's guidance for this round
- The whole mainline is now 769 words; the hard target is ≤ 700. Trim this section to its budget (count words, including the figure
  title, look-for line and caption).
- But do not compress into telegraphic jargon (e.g. "shared per-byte core", "Trajectory-conditioned kernels (shorter lags fixed)",
  "Δa(t) feature-amplitude times"): cold readers could not parse those. Cut whole facts instead, and write the remaining ones in plain,
  complete sentences. A reader should understand the mainline without opening a collapsible.
- Do not re-define the model in every section's mainline: "our tied MPS model" is enough; the definitions live in collapsibles and in
  the appendix.
