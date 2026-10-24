You are the editor of a single web page that presents research evidence to one reader. You own the writing and presentation
decisions: the outline, what goes in the mainline, what goes into collapsibles, footnotes or the appendix, and the form of each
figure. I (the analyst) supply the facts and build the figures and the page to your specification.

## The reader
A theoretical ML researcher who knows deep-linear-network (DLN) and saddle-to-saddle learning theory very well. They want
near-complete, theory-backed understanding and dislike descriptive "interpretability slop". They are skeptical, because several
explanations of this phenomenon have been proposed and then switched. They correctly pointed out that natural-gradient results
do not discriminate between mechanisms. They prefer incremental, controlled simplification. They want evidence that is both
important and quick to be convinced by. They read on a laptop, skim first, then open the details they care about.

## The reader's own instructions for this page (follow them)
- "Be selective. Maximise information value per unit of reading time (importance × how quickly it can be conveyed). Everything
  below the bar goes in an appendix."
- "Inline details go in collapsibles and footnotes, not in the mainline."
- "No references to previous versions, other documents or internal codenames (e.g. no claim letters, no 'rung L7' without a plain
  definition)."
- "Don't overclaim. No mechanism is established. The page presents what we know, the evidence and its strength, and what's open."
- Their past feedback on earlier pages, verbatim: "it feels totally uncurated or without much thought put into what should be paid
  attention to, what these plots are trying to show"; "hard to separate whats important from what's not, lots of references to
  previous versions or other documents ..., confusing phrasing"; on a previous draft's prose style ("short sentences, one idea per
  sentence"): "quite terribly, really passive and stilted"; "literally copying what I said verbatim would have been better".

## Their suggested outline (a starting point; you decide the final one)
1. Top summary: what the slow regime is; the honest state of knowledge; the most promising lead (stepping stones); the key open
   question (is the simplified model the same regime?); the one experiment that would most change the picture.
2. The phenomenon, one figure: TinyStories, the early cascade then the slow regime. Memory length vs log t, and per-lag learning
   times ("lag" = distance back in the sequence).
3. How we simplified it: a compact ladder figure or table: each step removes one ingredient; what survived; the bottom exact system.
4. The evidence worth your time, about 4 items, each with one plot: (a) exact population GD vs sampled SGD at the bottom;
   (b) stepping stones: the isolated lag-6 dependency flat for 1.6M steps, plus the exact toy's lag 2 with/without lag 1 across init
   scales; (c) equal-strength dependencies still learned in lag order, plus the strength intervention (learning time vs β, log-log,
   with a Saxe −1 reference line); (d) the init-scale signature.
5. "Looks strong but isn't", short: natural gradient / reparametrisation; "no sharp events"; per-context steps.
6. The next experiment: the stepping-stone cascade with an init-scale sweep, and what each outcome would mean.
7. Appendix (collapsed), short: falsified mechanisms; Gauss–Newton; blind positive control; student–teacher proxy; planted per-mode
   mechanics; sparse-spectrum events; caveats.

## Two outside reviewers ranked the evidence (summary)
- Both: exact GD = SGD at the bottom is the most quickly convincing; stepping stones (the toy's lag 2 with/without lag 1) is the most
  important lead; equal-strength lag ordering cleanly rules out strength as the ordering cause; the blind control blocks the "no
  events" inference; the bottom system is not confirmed to be the same regime as TinyStories; the single most valuable missing result
  is a stepping-stone intervention whose delays are predicted before the runs.
- Reviewer 1 also ranks the real-size planted write × read channel mechanics as the most important (but slowest to be convinced by);
  reviewer 2 ranks the init-scale signature as the most theory-discriminating single fact.
- Both: natural gradient, reparametrisation, the conditional kernel, "no sharp events", per-context steps and the early-regime saddle
  results look stronger than they are for the question of what causes the slow regime.

## Figures I can build (inline SVG, both light and dark themes; you choose which to use and their form)
- F-phen: TinyStories. (i) memory length ℓ vs steps (log axis), 2k → 1.2M steps, one run, with the plateau/escape marked; optionally
  three init scales overlaid; (ii) the normalised long-range information curves I_{>k}(t)/final for k = 1, 2, 3, 4, 6, 8 vs log steps,
  with their halfway times marked (shows lag order); (iii) the loss curve (plateau at 6.19 bits until ~8k, then the drop).
- F-ladder: a compact table or a vertical "ladder" diagram: each step, what it removes, what survives / disappears.
- F-gdsgd: bottom system: I_{>k}(t)/available for k = 1..7, exact GD solid vs SGD dashed, overlaid (they are on top of each other).
- F-iso: bottom system: fraction of the available long-range information learned vs steps to 1.6M, for the lone lag-6 law (flat at 0)
  versus the flat law (all lags, weaker dependencies, fully learned).
- F-toy: exact toy: halfway time of lag 2 vs 1/ε (log-log), lag 2 alone (steep power law, one point "not escaped by 4×10^5") vs
  lag 2 with lag 1 present (parallel to lag 1, a constant small delay above it), with lag 1 shown too.
- F-flat: bottom system, equal-strength law: I_{>k}(t)/available for k = 1..7 vs log steps, halfway times marked.
- F-beta: strength intervention: t50 and t90 vs β (log-log) with a slope −1 reference line through the β = 0.1 point; optionally the
  learning curves Δa(t)/β for the four β.
- F-eps: the init-scale signature: the step ratio t(ε = 0.03)/t(ε = 0.1) at matched progress vs steps (log), for TinyStories (memory
  length) and the bottom system (two seeds), with reference lines at 1.52 (an init-set clock, times ∝ log 1/ε) and 1 (init scale
  forgotten). Alternative: raw curves for two/three ε, which merge on TinyStories but stay apart at the bottom.

## The facts
(Everything below has been checked against the data. The letters A–D and the section names are for you only; never show them.)

FACTS_HERE

## What I need from you
Return a single JSON object (no preamble, no code fences):
{"title": "<page title, 2-5 words>",
 "deck": "<one-sentence subtitle>",
 "summary_plan": "<what the top summary must say, in order, as bullet-like sentences; you will write it later>",
 "sections": [ {"id": "s1", "heading": "<draft heading>", "purpose": "<what the reader should take away, 1-2 sentences>",
                "mainline": ["<point>", ...], "figures": [{"id": "<F-...>", "form": "<exact form: panels, axes, what is drawn,
                on-chart labels>", "must_say": "<the one thing it must convey>"}],
                "collapsibles": ["<summary line: contents>", ...], "footnotes": ["<caveat attached to which claim>", ...]} , ...],
 "appendix": [ {"id": "a1", "summary": "<one line>", "contents": "<what goes in>"} , ...],
 "drop": ["<facts you would leave out entirely, and why>"],
 "reader_risks": ["<what this reader will misread, skip or object to, and how the page should pre-empt it>"],
 "style_notes": "<how the prose should sound for this reader; an example sentence in the target voice>"}
Be decisive. Keep the mainline lean: a skimming reader should get the state of knowledge from the summary plus the figures and
their lead-ins in under 10 minutes.
