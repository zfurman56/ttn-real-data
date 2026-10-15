# Front-end spec for the rewrite (round 2)

Read BRIEF2.md (why the rewrite) and FINDINGS2.md (what survived) first. The page is reorganised by **what the networks compute**.
Criterion for the main body: information value per minute of reader time. Every main-body figure makes ONE claim, opens on the
most telling view with no clicking needed, carries 1–3 short on-figure annotations pointing at specific marks, and has a one-line
"Look for" under its title. Controls beyond that go behind an "Explore" toggle (`<details>` or a small button row that is
visually secondary). Gauge pills only where the answer depends on the gauge.

## Files
- You own: `report2/template.html` (rewrite), `report2/report2.js` (extend; keep existing view functions for the appendix),
  `report2/export_dirs.py` / `report2/data/live.json` if the live box needs more directions, `build_report2.py` (add the new
  data files: interp_chain, interp_trees, interp_emergence; strip what is not rendered, keep index.html ≤ 9 MB).
- I (Claude) own `report2/narrative.py`; Gemini's blurbs come from `report2/gemini_blurbs.py` (I will update its section keys).
  Use these placeholders (I fill them; leave them as `__NAME__` in the template):
  `__GEMINI_SUMMARY__` (top), `__INTRO__`, `__S1__`, `__S1B__`, `__S2__`, `__S2B__`, `__S2C__`, `__S3__`, `__S3B__`, `__S4__`,
  `__APP_INTRO__`, `__APP_A__` … `__APP_D__`, `__CHANGES__`, `__LIMITS__`, figure captions `__CAP_<FIG>__` and look-for lines
  `__LOOK_<FIG>__` for every main figure (FIG ids below), and Gemini blurbs `__GEM_S1__` … `__GEM_S4__`, `__GEM_APP__`.
- Keep the visual identity (tokens, fonts, dark mode, chart helpers, tooltips). Annotation text that lives *on* charts: put all
  of it in one `ANNOT` object at the top of the main-figure code in report2.js so I can edit wording without touching code.

## Page structure
Top: title "Inside trained tensor networks", one-line deck, Gemini summary box (`__GEMINI_SUMMARY__`, labelled as written
independently by Gemini 3.1 Pro), `__INTRO__`, a compact nav (§1–§4, Appendix). No "how to read" section; a small legend for
the three gauge pills sits in the intro.

### §1 Image-tree nodes form a part hierarchy (data: interp_trees.json `feats`, `text_spans`)
- FIG `LADDER` (headline figure of the page, give it width): rows = heights 1–5 of the MNIST log-loss tree at patch 36
  (lower-right) by default; per height show 2 directions by default ("show all 4"); each row: label at left (height, receptive
  field size in pixels, and the ANNOT label for that row if present), then the 8 highest-projection real crops, a thin divider,
  the 8 lowest. Crops are uint8 arrays of the given `shape`; render at a fixed display height per row (~44px desktop, scale
  nearest-neighbour), white strokes on dark like MNIST, with the class label tiny under each crop. A tiny 8×8 grid icon per row
  showing which part of the 32×32 image the receptive field (`box`) covers. Right-hand mini chart: class purity of top/bottom-50
  by height (trained 0.44…0.83) vs the random-50 line (0.17).
  Explore: dataset (MNIST log-loss / Fashion), position (36 / 27), gauge (trained / min-norm — min-norm has only mean images, not
  crops: show mean_top/mean_bottom instead and say so).
  ANNOT (row labels, MNIST patch 36, trained; key by height-dir): h2d0 "diagonal strokes", h2d1 "strokes leaning left vs right",
  h3d0 "horizontal bar vs right-hand arc", h3d3 "vertical stem vs stroke end", h4d0 "bottom bar of a 2 vs vertical stem",
  h4d2 "bowl of a 3/5 vs stem of a 7/9/4", h5d0 "9 vs 3/5/8", h5d1 "2/7 vs 3". (I will refine; keep the mechanism.)
- FIG `SPANS` (small, under §1b `__S1B__`): text tree suffix detectors: for 2–3 chosen (gauge, node, dir) entries from
  text_spans (default: min-norm height-2 node 12–15 dir 0 "ends in 'd␣'" and min-norm height-3 node 8–15 dir 1 "ends in '.'"),
  a two-column table of 10 top spans with the last bytes bold, and the enrichment line ("94% end in 'd␣'; base rate 19% for a final
  space"). Explore: other nodes/directions, trained gauge.

### §2 The language chain is a short memory that training taught to forget (data: interp_chain.json, chain_behaviour.json)
- FIG `LAG`: x = lag j (0–15), y = bits retained about byte x_{t−j} (linear probe). Lines: trained χ=64 (accent, thick), χ=128,
  untrained/copy init χ=64 (dashed grey), data's usefulness I(x_{t−j};x_{t+1}) (dotted). Byte entropy as a faint top line.
  ANNOT: at j=3 "trained falls below the untrained chain here"; near j=8–10 "≈ nothing left"; on the dotted line "how much this
  byte tells you about the next one". Explore: accuracy instead of bits; min-norm check.
- FIG `RESET` (`__S2B__`): the existing memory-survival chart, simplified by default to three lines (letter / space / newline)
  plus "all pairs", χ=64, L2 ratio. ANNOT: per-step factors "×0.97 per letter", "×0.53 per space", "×0.50 per newline". Explore:
  χ=128, other categories, the example pair viewer.
- FIG `CARDS` (`__S2C__`): three direction cards from interp_chain.json `directions` (ids of #1 PCA0 "just read a space vs end of
  word", #2 PCA1 "word-initial consonant → vowel next", #4 PCA2 "sentence boundary → capital next") in one row: label as title,
  6 top and 6 bottom contexts (last byte bold → next byte), raises/lowers bytes, and a deletion bar: fluctuation-only bits with
  the random-direction band. Under them, the live text box (existing) coloured by the selected card's direction (PCA comps are
  in live.json `pca`; check the gauge/mean conventions match) — default text as now, default direction = card 1.
  Explore: all 8 curated directions; the v1 Tucker cards and deletion-control chart (move the existing ones here).
- One-line table (not a figure) `FEATS`: probe balanced accuracy, state vs last-3-bytes control, for in-quote (headline row) and
  the others greyed.

### §3 How it is learned: remember first, forget at boundaries later (data: interp_emergence.json, emergence.json)
- FIG `EMERGE`: x = training step (log), y = normalised feature (0 = start, 1 = end; use `features`/`norm`), lines: byte identity
  (lag0), lag-1 memory, lag-3 memory, word-position probe, boundary reset (reset_space); loss progress as a filled grey band
  behind. Run toggle (chain_adam default; chain_sgd; the two controls in Explore). ANNOT on the default (Adam): "memory overshoots",
  "boundary reset arrives ~10× later than half the loss drop", mark the reset onset step.
- FIG `MATCHED`: x = bits/byte (reversed, training goes left→right), y = space shrink factor (step_factor.space), 4 runs (Adam
  copy, Adam balanced, SGD balanced, SGD copy; colour by optimiser, dash by init). ANNOT: "Adam: reset by 1.85 bpb", "SGD: reset
  only by ~1.4 bpb".
- FIG `STAGES` (small, `__S3B__`, for the theory reader): two small panels side by side — (a) SGD Hankel singular values vs step
  (existing staged view, simplified: top 12, log step), ANNOT "modes switch on in order"; (b) conserved charge drift Adam vs SGD
  (existing charge view simplified to the state bond, one line each + the η²-prediction marker). Explore links to Appendix A.

### §4 What singular values do and don't tell you (data: interp_trees.json `blocks`, chain_params.json spectra)
- FIG `TRUNC`: MNIST log-loss tree, test accuracy vs Tucker rank r (4…24) when ONE core is truncated (min-norm gauge), one line
  per height 1–6; plus two big markers at r=16 for "all non-root cores at once": min-norm 0.956 vs trained 0.105; dashed full-model
  line 0.987. ANNOT: "half the rank is enough (balanced gauge)", "same truncation in the trained gauge: chance". Explore: the chain's
  flat Tucker spectra (existing spectra view, chain χ=64 default).

### Appendix (collapsed `<details>` per part, each with its own short intro placeholder)
- A. Gauge and balance: the existing §1 norm figure, §2 charge + spectra, §3 emergence (ratio/charge/Tucker) views.
- B. More on the chain: byte operators (eigenvalue clouds, step factor scatter, fixed points), families, commutator, Hankel,
  atlas, per-byte loss, Δs vs entropy, input-leg byte scores (add the random-direction null band: single-random p95 0.38 trained /
  0.47 min-norm, as a horizontal reference), readout directions, the v1 direction cards, seeds.
- C. More on the trees: the existing tree browser, image leaf map/level-1, class root, seeds, dead directions, text pairs (PMI).
  REMOVE the v1 block-leakage figure (it is retracted); keep block heatmaps out.
- D. `__CHANGES__` (what changed since v1) and `__LIMITS__`.
Appendix views may stay as they are (they work); only fix what breaks from the reshuffle.

## Quality bar
- Every main figure: claim title, `__LOOK_<FIG>__` line right under the title (styled as a quiet "Look for:" lead-in), default view
  meaningful without interaction, ≤ 3 annotations, readable at 375 px (annotations may drop to a numbered key under the chart on
  narrow screens), dark mode correct.
- Headless check (desktop 1200, 375-px iframe, dark): no JS errors, no overflow; screenshot each main figure into the scratchpad
  dir I give you and look at them. `node report2/check_live.js` still passes.
- Final message ≤ 25 lines: what you built, any data you could not render, screenshot paths.
