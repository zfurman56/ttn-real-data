# Top of the page: title area, introduction, and how to read

## What the page is
- An interactive report that opens up small tensor networks trained on real data and asks what their parts compute, with simple
  tools: real data examples that score highest/lowest on each Tucker singular direction of a core, linear probes of the state,
  deletions/truncations compared against random controls.
- Models (describe once, briefly; sections re-introduce what they need):
  - a chain tensor network language model (uniform matrix product state) that reads children's stories (TinyStories) one byte at a
    time and predicts the next byte; state size χ = 64 (also 128); one 3-index core used at every step; 1.24 bits/byte (χ=128: 1.10);
  - tree tensor networks: over the 64 4×4 patches of an MNIST or Fashion-MNIST image (98.7% test accuracy on MNIST), and over 16
    bytes of text.
- All models trained with Adam (warmup + cosine decay, batch 256) in JAX; analyses on held-out validation text / test images; plus
  four extra training runs of the chain with 31 checkpoints each for the section on learning dynamics.

## The four findings (each a section)
1. Image-tree nodes form a part hierarchy: the leading singular directions of a node respond to strokes at height 2, digit parts at
   height 4, half-digits at height 5 (§1).
2. The language chain is a short memory: a linear probe recovers about ×0.6 less about each older byte, ~nothing beyond 10 bytes;
   a space halves how much an earlier change still moves the predictions; the untrained chain keeps its whole window decodable, so
   the forgetting is learned (§2).
3. It learns to remember before it learns to forget: memory of recent bytes is there before the loss moves and overshoots; the reset
   at spaces arrives only when 85–98% of the loss drop is done (§3).
4. Singular values pick out the important directions only in the balanced gauge, at least for truncation: truncating every non-root
   core of the MNIST tree to half its Tucker rank keeps 95.6% accuracy in the balanced gauge and gives chance in the trained gauge (§4).

## Gauge key (needed because a few results depend on it; keep short — maybe a collapsible or footnote)
- A tensor network can be rewritten with an invertible change of basis on any internal bond without changing what it computes (the
  "gauge"). Labels on figures: "trained gauge" = tensors exactly as training left them; "min-norm gauge" (balanced) = the same
  function rewritten at the point of least total parameter norm; "gauge-free" = measured through the outputs, the same in any gauge.
  Everything about balance itself is in the appendix.

## What §1–§3 vs §4 are about (one sentence, optional)
- §1–§3 use the networks as transparent models (the questions could be asked of any network); §4 and the appendix are where the
  tensor-network structure itself (Tucker ranks, gauge, balance) matters.

## Constraints
- No references to earlier versions of this page or to other reports/documents.
- The separate summary box at the very top is written by you independently (a different call); the introduction must not duplicate
  it word for word — keep the intro to what the page is, the models, how to read it, and the list of findings with section links.

## Motivation (new — the author's request; put it at the very start of the intro, briefly, in your own words)
- The author's own words, from an earlier write-up: "Historically, there's been a big gap between 'models we can treat
  theoretically' and 'models we can train on real data.' For example, we understand the training dynamics of deep linear networks
  very well, but training them on real data wouldn't tell you anything more than training on the covariance matrix of the data.
  Not anymore!"
- The point: tree tensor networks and matrix product states have training dynamics that theory can handle (e.g. conserved
  quantities under gradient flow, staged learning), yet — unlike deep linear networks — they are genuinely nonlinear in the input,
  so they can be trained on real data (text, images) and learn things a covariance matrix does not contain. That makes it worth
  asking what their trained parts actually compute.
- Link, in passing, to the companion page that describes how these models were trained and how well they do:
  <a href="https://claude.ai/artifact/7QfjQvWjYpX1xh3J4cxADt">Tensor networks on real data</a> (training setup, model families,
  and accuracy against baselines). This is the one allowed reference to another document; keep it to a short clause or sentence.
