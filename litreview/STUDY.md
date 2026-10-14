# Our study (context for the literature review)

We train tree tensor networks (TTNs) on natural data with SGD/Adam (JAX, float32) and analyse what they learn.

Models: binary-tree TTNs (balanced trees, chain/MPS-shaped trees, "recency" trees), purely multilinear in leaf
states (leaf = [1, embedding(x)] constant channel + learned embedding; copy-style near-identity init). Also a
"shared-core chain" = uniform MPS language model: one core A (chi x d x chi) applied left to right over the
context, linear readout at every position (a multiplicative / second-order RNN with no nonlinearity; equivalently
a weighted finite automaton with a linear readout). Outputs are scores (squared loss) or logits (softmax log-loss).

Tasks: (1) TinyStories next-byte prediction (73 symbols, 16-byte context, 147M training bytes);
(2) MNIST / Fashion-MNIST classification from 4x4-patch leaves on a 2-D (Z-order) tree, weights shared per level.

Main results so far:
- Text, log-loss (bits per byte, lower better): shared-core chain chi=256 1.03, chi=128 1.10 (3 seeds within
  0.001), chi=64 1.24, chi=32 1.50. Best Witten-Bell byte 8-gram on all 147M bytes 1.17. Small causal transformer
  (2 layers, d=128, 417k params) 1.19; MLP (2.4M params) 1.22. Unshared balanced/chain trees plateau around 1.18-1.27
  even at 4M params and behave like smoothed n-grams.
- Squared loss trains text TTNs much worse than log-loss (chi=128 chain: 1.51 vs 1.10 bpb; even worse on Brier).
- Levers that helped: putting the most recent byte next to the root, sharing one core with a prediction at every
  position, width chi, log-loss. Null: extra bias / constant channels on internal bonds, one-hot leaves, longer
  context, more data, larger batch, exact ALS vs SGD (SGD not optimiser-limited).
- A joint "least-squares density" formulation (TTN outputs q(x_1..x_n), loss ||q||^2 - 2E[q]) works at 4-byte
  windows but fails at 8 bytes.
- Images: shared-weight TTN ~98.7% MNIST test, ~89.7% Fashion-MNIST (MLP 98.5 / 90.4, small CNN 99.3 / 92.6).
  Accuracy saturates at chi~16; models memorise the training set; log-loss makes them badly overconfident
  (held-out log-loss blows up), squared loss is better calibrated; shared vs unshared weights makes no difference.
- Structure analysis: gauge-invariant bond spectra (singular values of G^{1/2} E^{1/2}: state Gram x environment
  Gram, i.e. Schmidt spectrum under the product of marginals), balanced-truncation test of held-out loss vs kept
  bond dimension k, leaf ablation by position, compared with plug-in mutual information of the data vs lag.
  First look: the chi=64 shared-core chain needs nearly all of its bond dimension (truncating every bond to 48
  of 64 raises 1.20 -> 1.62 bpb).
