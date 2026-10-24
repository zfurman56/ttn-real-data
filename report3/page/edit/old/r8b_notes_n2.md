- Toy figure (right panel of the stepping-stone figure): with lag 1 present, lag 2's halfway time still grows with 1/ε, because both
  ride the early escape. What is ε-independent is the GAP between the lag-1 and lag-2 times (72–153 in units of training time, lr × steps).
  Rewrite the look-for line and the caption so they say "the gap between the lag-1 and lag-2 curves stays roughly constant (72–153 training-
  time units at every ε), while lag 2 alone climbs far above", so readers do not expect the blue line itself to be flat. Note: on the log
  axis the gap looks narrower at large 1/ε even though it is constant in absolute time; say "in absolute training time" once.
- The stepping-stone prose: say "the gap between lag-1 and lag-2 learning stays roughly constant across init scales", not "lag 2 follows
  after a nearly ε-independent delay (72–153 τ)" without defining τ.
- Mainline symbols to replace or define: τ ("training time, lr × steps"), β ("the strength we add to one lag-6 feature"), "law" ("data
  distribution"), χ ("state size χ"), I>k (define once).
## Reviewer notes for this round (targeted; keep everything else as it is)
- Undefined symbols in the mainline (visible text outside collapsibles, including figure titles, look-for lines and captions): I>k,
  τ, β, "law", χ. In the mainline, either use plain words ("information from more than k symbols back", "training time",
  "strength of the planted dependency", "data distribution", "state size") or define the symbol in a few words the first time it
  appears in this section's mainline. Keep the symbols in figures' internal labels and in collapsibles.
- Keep the whole page's mainline ≤ 700 words (it is 664 now): do not grow this section by more than ~10 words.
