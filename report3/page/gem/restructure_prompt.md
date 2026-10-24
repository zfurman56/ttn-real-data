You are the editor of a single research web page (you made its earlier outline). The reader (a theoretical ML researcher who knows
deep-linear-network and saddle-to-saddle theory) has now said the page is too long: 8 sections is too many. New hard budget, from the
reader:

- The mainline (all visible text: headings, paragraphs, figure titles, "look for" lines and captions; EXCLUDING collapsibles,
  footnotes and the appendix) must be at most ~700 words and at most 5 figures, readable in about 5 minutes. It is currently 2,908
  words and 8 figures.
- Restructure under that budget: merge or demote sections. Everything else goes into collapsibles (inside a section) or the appendix
  (collapsed at the bottom). The reader's guess at a good shape, which you may change within the budget:
  - the top summary;
  - the phenomenon (1 figure);
  - the evidence that matters, 3–4 compact items each with one figure (the simplification path can be a single compact figure or a short
    paragraph inside this);
  - "looks strong but isn't" as 3 one-liners;
  - the next experiment, 2–3 sentences.

Figures available (a figure may combine two existing ones as side-by-side panels if that stays readable in 10 seconds; a combined
figure counts as one):
- phen: TinyStories: loss strip + memory length ℓ vs log steps (with a log-t fit) | long-range information I>k(t)/final for k = 1..8 with
  numbered halfway dots.
- ladder: a 9-row table of the simplification steps (TinyStories → teacher samples → realisable teacher → 4 classes → window 8 → χ 32 →
  exact population GD; plus a capacity branch and side switches).
- gdsgd: bottom system, exact population GD vs SGD, I>k(t)/available for k = 1, 3, 5, 7 overlaid.
- iso: bottom system, lone lag-6 law (flat at 0 to 1.6M steps) vs a law with a dependency at every lag (learned by ~300k).
- toy: exact χ-3 toy, halfway time vs 1/ε (log-log): lag 2 alone (steep) vs lag 2 with lag 1 (follows lag 1 by a ~constant delay).
- flat: bottom system, equal-strength law, I>k(t)/available for k = 1..7 with halfway dots (lag order).
- beta: strength intervention, t50 and t90 vs β (log-log) with slope −1 references.
- eps: step ratio t(ε=0.03)/t(ε=0.1) at matched progress vs steps, TinyStories vs bottom system (two seeds) | raw TinyStories ℓ(t) at three ε.

Budget arithmetic to keep in mind: figure text counts. Five figures with a 10-word title, a 15-word look-for line and a 25-word caption
already cost ~250 words, so captions must be one short sentence (put axis details in the caption only if not already on the chart), and
prose between figures must be one or two sentences.

Below is the current mainline, section by section (with the names of its collapsibles), so you can see what exists. All of the
collapsible material can be kept as collapsibles in the new sections or moved to the appendix.

CURRENT

Return a single JSON object (no preamble, no code fences):
{"sections": [ {"id": "<new id: intro, n1, n2, ...>", "heading": "<draft heading>", "word_budget": <mainline words incl. figure text>,
                "figures": ["<figure id or 'iso+toy' for a combined figure>", ...],
                "mainline": "<what the visible text must say, in 1–3 bullet-like sentences>",
                "from_old": ["<old section ids whose material this section absorbs>"],
                "collapsibles": ["<summary line: which old material goes here>", ...]} ...],
 "appendix_additions": ["<old material that moves to the appendix>", ...],
 "dropped_figures": ["<figure id: why>"],
 "total_words": <sum of budgets>, "total_figures": <n>}
The sum of word budgets must be ≤ 700 and the figure count ≤ 5. The top summary counts toward the 700.
