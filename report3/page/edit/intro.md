# The top of the page: title, subtitle and the summary

## Your outline decisions (from your earlier editorial pass; you may refine wording)
- Page title: "The Slow Context-Learning Regime" (you may shorten; 2–5 words).
- The summary must say, in order: (1) what the slow regime is; (2) the honest state of knowledge; (3) the most promising lead
  (stepping stones); (4) the key open question (is the simplified bottom system the same regime as TinyStories?); (5) the one
  experiment that would most change the picture and what its two outcomes would mean.
- The summary is what a skimming reader takes away. Make it short: about 200–300 words of prose (a short paragraph per point, or a
  numbered list with one or two sentences per point). Keep only the numbers that carry each point. No section numbers, no figure ids.

## Facts for the summary
1. What it is. On TinyStories the loss first sits on a plateau (6.19 bits/byte, the uniform prediction) until ~8k steps, then drops in
   discrete saddle-to-saddle escapes whose times scale with log(1/ε), as the saddle-to-saddle theory predicts. Then comes the slow
   regime (from ~30k to beyond 1.2M steps): memory length ℓ grows like log t (about +1.2 bytes per decade of steps: 2.5 at 30k, 3.8 at
   400k, 4.3 at 1.2M), information from further back is learned later (t<sub>50</sub> of I<sub>&gt;k</sub> from 16.5k steps at k = 1 to
   127k at k = 8), and a calibrated detector finds no sharp parameter events. Note: the number of grown directions in the core keeps
   increasing through the slow regime (half of the final count is reached only at ~119k steps), so the early cascade does not cleanly
   "end" at 30k.
2. State of knowledge. No mechanism is established. Nine proposed mechanisms (listed in the appendix) were each killed by their first targeted intervention. What is
   solid: the phenomenon survives a controlled simplification, one ingredient removed per step, down to a small exactly computable
   system (4 symbol classes, window 8, χ = 32, exact population gradient descent), and at that bottom the slow regime is a
   deterministic gradient flow: exact population GD and sampled SGD give the same per-lag learning times (identical for k = 1–6, 3%
   apart at k = 7). Equal-strength dependencies are still learned in lag order, and a direct strength intervention gives learning time
   ∝ β<sup>−0.37</sup>, far from the β<sup>−1</sup> of independent Saxe-like channels. So strength does not set the order, and the lags do
   not behave like independent modes.
3. The most promising lead: stepping stones. In the bottom system a lone lag-6 dependency (with only a lag-1 skeleton, nothing at lags
   2–5) is not learned at all in 1.6M steps of exact GD, while a law with weaker dependencies at every lag is fully learned. In an
   exact toy (χ 3), a lag-2 dependency alone escapes on a steep power law in 1/ε; with a lag-1 dependency present it follows lag 1
   after a delay that does not depend on ε (20–45× faster). Reading, not yet proven: earlier escapes seed later ones, so the slow regime
   may be a saddle cascade with seeds supplied by the previous escape rather than by the init. Caveat: with one spare bond dimension
   (χ 4) the toy's delay grows with log(1/ε) again.
4. The key open question. Is the bottom system the same regime as TinyStories? The checklist signatures survive every simplification,
   but they are partly generic (a fixed decaying shift register reproduces most of them), and one signature differs: on TinyStories the
   late clock forgets the init scale within ~50–90k steps (the ε = 0.03 run needs the same number of steps as the ε = 0.1 run to reach
   the same memory length), whereas at the bottom the ε = 0.03 run still needs 1.3–1.4× more steps at 100k (a log(1/ε) clock would give
   1.52×). The change appears when the alphabet goes from 16 to 4 classes.
5. The experiment that would most change the picture: at the bottom system, keep the lone lag-6 dependency (and its lag-1 skeleton) and add the
   stepping stones (lags 2–5) back one at a time, at three init scales (ε = 0.1, 0.03, 0.01), predicting each delay before running. If each lag
   follows its predecessor after an ε-independent delay and the late curves stop depending on ε, as on TinyStories: the slow regime is a
   saddle cascade with endogenous seeds, log-t memory growth is a sum of delays, and the bottom system is the right stand-in. If the
   delays grow with log(1/ε): the bottom system's late modes are still seeded by the init, it is a different regime, and the test must be
   repeated at 16 classes.

## Do not
- Do not say the mechanism is established, "proves", "demonstrates the mechanism", "confirms", or "isolates the mechanism".
- Do not say the early cascade is finished at 30k.
- Do not use letters, codes or section numbers for claims.
