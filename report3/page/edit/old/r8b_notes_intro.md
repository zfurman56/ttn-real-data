- The summary bullets are still jargon-dense for a first read.
  - "unlike weaker all-lag dependencies": say plainly that the same weak strength spread across every lag IS learned, e.g. "a lone
    dependency six symbols back is never learned in 1.6M steps, yet a data distribution with equally weak dependencies at every distance
    is learned fully".
  - The last bullet ("Restoring lags 2–5 sequentially tests whether delays are ε-independent or log(1/ε)") must say in plain words what the
    next experiment is and what it would tell us: add the missing shorter-range dependencies back one at a time, at several initialisation
    scales, and check whether each one's delay depends on the initialisation scale.
  - Add one line on why this matters: it would tell us whether the slow regime is a chain of saddle escapes in which each escape seeds the
    next.
- Keep the summary around 100 words of visible text.
## Reviewer notes for this round (targeted; keep everything else as it is)
- Undefined symbols in the mainline (visible text outside collapsibles, including figure titles, look-for lines and captions): I>k,
  τ, β, "law", χ. In the mainline, either use plain words ("information from more than k symbols back", "training time",
  "strength of the planted dependency", "data distribution", "state size") or define the symbol in a few words the first time it
  appears in this section's mainline. Keep the symbols in figures' internal labels and in collapsibles.
- Keep the whole page's mainline ≤ 700 words (it is 664 now): do not grow this section by more than ~10 words.
