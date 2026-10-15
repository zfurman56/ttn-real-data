"""Narrative fragments for report2 (structure report). Each upper-case attribute fills the template placeholder __NAME__;
callables are called with the data dict ({"chain_params", "chain_behaviour", "trees", "emergence"}). Numbers are read from the
data where practical; the rest come from the analysis notes (report2/data/*.json `_notes`) and are cross-checked before publishing.
"""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = "txt_mps_chi64_lr0.003_ce"


def _m(d, run=_MAIN):
    return d["chain_params"]["models"][run]


def _f0(x):
    return "–" if x is None else f"{x:,.0f}"


def _f1(x):
    return "–" if x is None else f"{x:.1f}"


def _f2(x):
    return "–" if x is None else f"{x:.2f}"


def _gem(name):
    p = os.path.join(_HERE, "gemini", f"{name}.html")
    return open(p).read() if os.path.exists(p) else ""


# ------------------------------------------------------------------ header
INTRO = ("<p>The first report asked what tensor networks can do on real data. This one opens them up: the shared-core chain that models "
         "TinyStories bytes, and the tree tensor networks over bytes and over image patches, read as trained — their Tucker singular values "
         "and vectors, where their parameter norm sits, which directions matter for the predictions, and how all of this forms during "
         "training.</p><ul>"
         "<li><b>Adam leaves every network far from balanced.</b> Re-expressing the same function at its minimum-norm gauge cuts the squared "
         "parameter norm 4–30×, and the gradient-flow-conserved imbalance charge grows by one to two orders of magnitude during training.</li>"
         "<li><b>Adam generates the imbalance, even from a balanced start</b> (13.7× on the chain, 2.05× on the tree; on the tree the "
         "initialisation adds to it). Plain SGD stays near balance (1.22 and 1.02) and moves toward balance from an unbalanced start; its "
         "charge drift is exactly its η² step-size term (the drift's size predicted to within 2.5%), and it learns its output modes in "
         "stages (§3).</li>"
         "<li><b>The trained cores are dense.</b> Tucker spectra are nearly flat and no block structure survives in the chain. Balancing "
         "removes gauge artefacts (hidden rank, directions no input reaches) and makes byte classes cleaner, but the clearest structure is "
         "in the function: bytes as operators, memory erased at word boundaries, an output spectrum matching the data's.</li></ul>")


def RUNINFO(d):
    return ("Same trained models as report 1 (JAX, float32, Adam with warmup and cosine decay, batch 256), plus new training runs with "
            "31 dense checkpoints each for §3. Analyses use held-out validation text and test images. Every chart carries a pill naming "
            "its view: <b>trained gauge</b> (the tensors exactly as training left them), <b>min-norm gauge</b> (the same function "
            "re-expressed at the smallest parameter norm), or <b>gauge-free</b> (measured through the network's outputs).")


def GEMINI_SUMMARY(d):
    return _gem("summary")


def S0(d):
    return """<p><b>Three views of one network.</b> Every bond of a tensor network can be re-expressed by an invertible matrix: the
tensor on one side absorbs S, the other S<sup>−1</sup>, and the function is unchanged. Training picks one point on this <i>gauge
orbit</i>. Which point is not arbitrary: at every bond, take the Gramian of the child tensor's outgoing leg minus the Gramian of the
parent's incoming leg. Call this difference the <b>imbalance charge D</b>. Gradient flow conserves D exactly, so the trained gauge is a
fingerprint of the training trajectory. (For the shared chain, the Gramians aggregate every position's use of the one core, plus the
start vector and the readout.)</p>
<p>We read the tensors <b>as trained</b> first. As a reference we use the <b>balanced, minimum-norm</b> point of the same orbit, where D = 0
at every bond. Quantities that cannot depend on the gauge, such as eigenvalues of per-byte transfer matrices or effects measured through the
outputs, serve as <b>gauge-free</b> cross-checks. For text models with leaves [1, e(x)] the gauge group also contains translations of the
embedding, absorbed by the constant channel; we include them in the minimisation. They come with a stationarity condition but no conserved
charge.</p>"""


def S1(d):
    n = _m(d)["norms"]
    raw = d["chain_behaviour"]["_meta"]["gauge"] if isinstance(d["chain_behaviour"]["_meta"].get("gauge"), dict) else None
    return f"""<p><b>Much more norm than the function needs.</b> The χ=64 chain starts with squared parameter norm
{_f0(n['step0']['total'])} and ends at {_f0(n['trained']['total'])} (readout centred over bytes, which removes the softmax-invariant
shift; {_f0(n['trained']['total'] - n['trained']['B'] + n['trained']['B_uncentred'])} without centring). Re-expressing the same function at
its minimum-norm gauge brings it down to {_f0(n['minnorm']['total'])}: balancing removes
{100 * (1 - n['minnorm']['total'] / n['trained']['total']):.0f}% of the squared norm while every prediction stays identical. Training grew the
squared norm {n['trained']['total'] / n['step0']['total']:.0f}-fold, nearly all of it in the core A ({_f0(n['trained']['A'])}), while the
embedding <i>shrank</i> from {_f0(n['step0']['emb'])} to {_f0(n['trained']['emb'])}: scale moved from the input vectors into the core. At the
balanced point the two sides of each bond carry matching norm (embedding {_f0(n['minnorm']['emb'])} against the core's input leg, start
vector equal to readout). Every model shows this, with trained/min-norm ratios of 4–23× for the chains and 15–30× for the trees.</p>"""


def S2(d):
    m = _m(d)
    ch, e = m["charge"], m["spectra"]
    return f"""<p><b>The conserved charge is not conserved.</b> At the copy initialisation the state-bond charge has norm
{_f1(ch['state']['fro_step0'])}; after Adam training it is {_f0(ch['state']['fro_trained'])}, with eigenvalues from about +214 to −515. On
the input leg it goes from {_f1(ch['leg']['fro_step0'])} to {_f0(ch['leg']['fro_trained'])}. Under gradient flow both would stay at their
initial values (gradient clipping only rescales time). Plain SGD drifts too, but by a small, exactly predictable amount (§3).</p>
<p><b>The trained cores' Tucker spectra (singular values of each unfolding) are nearly flat.</b> For the χ=64 chain the effective ranks of
the three unfoldings are {_f1(e['trained']['eff_rank']['in'])} / {_f1(e['trained']['eff_rank']['leg'])} / {_f1(e['trained']['eff_rank']['out'])}
of 64 / 32 / 64, up from {_f1(e['step0']['eff_rank']['in'])} / {_f1(e['step0']['eff_rank']['leg'])} / {_f1(e['step0']['eff_rank']['out'])} at
initialisation: training spreads the core over almost all of its modes. The internal cores of the text and image trees are also near full
Tucker rank (image cores lose a little rank relative to initialisation, 31.6 → 24–30 of 32). In the min-norm gauge the chain's spectra keep their
shape, except that one in-state direction stands out. The gauge can change the picture a lot elsewhere: the balanced text tree's root core
looks low-rank as trained (left/right effective rank 6.0 / 12.9) but is near full rank (28.5 / 29.6) at the balanced point (§4).</p>"""


def S3(d):
    m = _m(d)
    c0 = next(c for c in m["cards"] if c["gauge"] == "trained" and c["mode"] == "in" and c["k"] == 0)
    c0m = next(c for c in m["cards"] if c["gauge"] == "minnorm" and c["mode"] == "in" and c["k"] == 0)
    md = m["controls"]["trained"]["mean_dir"]
    return f"""<p><b>Which state directions matter? Mostly not the Tucker ones.</b> Deleting a direction from the chain's state at every step
and measuring the extra bits is the obvious test, but it has to be controlled. The leading in-state Tucker direction of the trained core
(high after a space, low inside a word) costs {_f2(c0['deletion']['full_all_t8'])} bits/byte when projected out, yet projecting out the
<i>mean-state</i> direction alone costs {_f2(md['full_all_t8'])}: the big number is about the mean. Removing only this direction's
fluctuations costs {_f2(c0['deletion']['fluct_all_t8'])} bits as trained, against about 0.1 for a random direction; in the min-norm gauge the
same test gives {_f2(c0m['deletion']['fluct_all_t8'])}, at the level of the random null. Beyond the top two, Tucker state directions matter no
more than random ones, and the top principal component of the states matters more (1.58 bits for its fluctuations) than any of them
(chart below).</p>
<p><b>The input leg reads more cleanly.</b> Its Tucker singular vectors give every byte a score, and several sort bytes into classes the model
was never told about — vowels against capitals and punctuation, digits, word boundaries. That structure is present as trained (class η² up to
0.60) and cleaner at the balanced point (up to 0.74); which direction carries which class depends on the gauge. The readout's top direction
separates lowercase letters from UTF-8 continuation bytes. The cards and the live box are for browsing: type text and watch the word-boundary
signal in the leading direction.</p>"""


def S4(d):
    return """<p><b>Bytes as operators.</b> Each byte acts on the state as a matrix M<sub>x</sub>, whose eigenvalues are gauge-free. Under
repeated application, a generic state lines up with the leading eigenvector at a rate set by the gap |λ₂/λ₁|. Boundary bytes (newline,
sentence ends, space) have a real leading eigenvalue and the clearest gaps (|λ₂/λ₁| ≈ 0.6 for newline). For 19 of the 45 most frequent bytes,
mostly letters, the leading eigenvalue is a complex pair, so repetition rotates the state instead of settling it. Over a few steps the
eigenvalues alone do not fix how much a byte contracts (the matrices are not normal), and the link to measured memory erasure in text (§6) is
modest: Spearman 0.38 for the gap and 0.56 for the spectral radius at χ=64 (0.15 and 0.50 at χ=128).</p>
<p><b>No hidden blocks in the chain.</b> Rotating the core into its Tucker basis and looking for groups of modes that only talk to each other
finds nothing: zeroing the entries between 2, 4 or 8 blocks wrecks the model, no better than random partitions of the same sizes, in either
gauge. Three seeds agree on gauge-free and balanced-gauge quantities (min-norm spectra within 0.5–2.7%; about 6 of the top 10 input-leg
directions shared above a random-subspace null), but not on individual state vectors.</p>"""


def S4B(d):
    return """<p><b>Memory through the outputs.</b> Change one letter of a context and follow how long the difference in predictions
(centred-logit distance) survives. Each further letter barely shrinks it (factor 0.97 per byte); a space roughly halves it (0.53), and so do
sentence ends and newlines (≈ 0.50). Four bytes after the change, 74% of the difference is left if only letters followed, 39% after a space
and 17% after a newline. These groups are formed by what actually followed in real text, so this is an observation, not an intervention.</p>
<p><b>Order and families.</b> Bytes cluster by their effect on predictions into linguistic families: vowels, a consonant group, and a
boundary group that includes sentence-initial capitals. Transfer-matrix similarity tracks this as trained (correlation 0.79) as well as
balanced (0.80). The algebraic commutator of two byte matrices barely predicts whether their order matters (correlation 0.09–0.19). The model's
order sensitivity does match the data's trigram statistics, beyond the bigram effect (correlation 0.62).</p>
<p><b>Dimensions.</b> For the prefix × next-byte matrix of centred log-probabilities (a sampled, centred Hankel matrix), the model needs 19
components for 90% of the energy and the data 18. This is an effective dimension, not a minimal realisation rank. The states are high-dimensional
(three principal components explain 19% of their variance in the trained gauge, 24% balanced), while the outputs are low-dimensional
(56% in three components).</p>"""


def S5(d):
    return """<p><b>Trees tell the same story, with two twists.</b> Every tree ends far from balance (trained/min-norm norm² 14.5–29.7×,
against 1.7–4.6× at initialisation), the leaf bond is the most unbalanced, and Adam breaks the conserved charge on every bond. In text
trees, the cores nearest the most recent bytes carry the most norm.</p>
<p><b>Unreachable directions.</b> Image leaf states span only 18 of their 32 channels, so about a quarter of the first-level core's squared norm
acts on inputs the data can never produce. The balanced gauge strips that part away.</p>
<p><b>A real block structure in one model.</b> In the MNIST log-loss tree, take one core at a time, split it into two Tucker blocks and zero
everything between them. Accuracy stays at about 98% for every core except the root, against 32–68% for random blocks of the same sizes. In
the trained gauge the same holds at the middle levels (98%), but the first two levels drop to 53% and 74%; balancing is what reveals the
split there. The squared-loss and Fashion-MNIST trees show no such split.</p>
<p><b>Classes and pairs.</b> The image root is not block-diagonal by class. In the log-loss tree, class subspaces overlap well above chance
(0.31 against 0.125); in the squared-loss and Fashion trees they overlap at or below chance, and only the gauge-free covariance measure shows
excess overlap. Class separation rises steadily up the tree in every model. In the text tree, byte-pair nodes align their first-byte subspace
with the data's bigram statistics far beyond initialisation (principal cosine 0.78–0.87 against 0.36–0.39), even though the pair statistics
are <i>less</i> linearly readable from the trained states than from the initial ones (R² 0.08–0.12 against 0.13–0.15). The statistics live in
the subspace, not in a linear readout.</p>"""


def S6(d):
    p = os.path.join(_HERE, "s6.html")
    return open(p).read() if os.path.exists(p) else ""


def LIMITS(d):
    return """<ul>
<li><b>Small models, one architecture family.</b> Chains up to χ = 256 and trees at χ = 32; whether full-rank, unbalanced cores persist
at scale is open.</li>
<li><b>Interventions are blunt.</b> Deleting a direction at every step compounds through the recurrence. We report fluctuation-only and
last-step-only controls with random-direction nulls, but none of these isolates a single mechanism.</li>
<li><b>Block search is heuristic.</b> We tested co-clustered blocks in the Tucker basis of each gauge; other bases could hide structure we
did not find.</li>
<li><b>Seeds and learning rates.</b> Three seeds for the χ=128 chain and the MNIST tree. Learning rates differ between model sizes, so the
imbalance ratios are not a trend in χ.</li>
<li><b>Observational behaviour.</b> The memory-survival split by boundary type conditions on what followed in real text.</li>
</ul>"""


# ------------------------------------------------------------------ captions
CAP_NORMS = "Squared parameter norm by tensor: trained model, the same function at its minimum-norm gauge, and the initialisation."
CAP_SPECTRA = ("Tucker singular values of one unfolding of the core (or of the embedding / centred readout). "
               "Effective rank = exp(entropy) of the normalised squared spectrum.")
CAP_IMBAL = ("Eigenvalues of the imbalance charge D, which gradient flow conserves exactly: at initialisation, after training, and at the "
             "balanced point (where it vanishes by construction; shown as a check).")
CAP_LEG = "Score of every byte on one input-leg Tucker direction (centred). Colours mark byte classes the model was never told about."
CAP_BDIRS = "Right singular vectors of the readout B (rows centred over bytes, which removes softmax-invariant shifts): next-byte patterns."
CAP_CARDS = ("One card per Tucker direction of the state: contexts with the highest and lowest projection (last byte highlighted → next "
             "byte), the next bytes it raises and lowers, and deletion costs with controls (fluctuation only, last step only) and their "
             "percentile among 20 random directions. ▯ marks part of a multi-byte character cut off by the context window.")
CAP_LIVE = "Type anything: the chain runs in your browser and colours each byte by its state's projection on the selected direction."
CAP_EIG = "Eigenvalues of the selected byte's transfer matrix M_x, divided by its spectral radius. Gauge-free."
CAP_FIXED = "Readout after feeding one byte 30 times (far outside the 16-byte training window; the softmax often saturates)."
CAP_BLOCKS = "Held-out loss after zeroing all entries between K Tucker blocks of the core, compared with random partitions of the same sizes."
CAP_SEEDS = "Three seeds of the χ=128 chain: eigenvalue clouds, and principal cosines between their input-leg subspaces with a random null."
CAP_MEMORY = ("Remaining prediction difference after a one-letter change, by lag and by the strongest boundary crossed since the change "
              "(observational grouping).")
CAP_FAMILIES = "Similarity between bytes by their effect on predictions (behaviour), by transfer matrix, or by embedding; clustered."
CAP_COMMUTATOR = "Jensen–Shannon divergence between predictions after ab and after ba, for frequent byte pairs; model vs data."
CAP_HANKEL = "Singular values of the prefix × next-byte matrix of centred log-probabilities, model vs smoothed data counts."
CAP_ATLAS = "4,000 real states projected on their top principal components (choose the basis); hover for the context."
CAP_DS = "Per-step change of the log logit scale against the prediction's entropy (gauge-dependent; minor)."
CAP_PERBYTE = "Bits spent on each target byte and its share of the total loss."
CAP_STEPFACTOR = "Per byte: how strongly it shrinks prediction differences in real text, against the gap |λ₂/λ₁| of its transfer matrix."


def GEM_S1(d):
    return _gem("s1")


def GEM_S2(d):
    return _gem("s2")


def GEM_S3(d):
    return _gem("s3")


def GEM_S4(d):
    return _gem("s4")


def GEM_S4B(d):
    return _gem("s4b")


def GEM_S5(d):
    return _gem("s5")


def GEM_S6(d):
    return _gem("s6")


CAP_EMRATIO = ("Trained/min-norm norm² ratio along training for every run (1 = perfectly balanced). Table: the same quantities at "
               "matched validation loss.")
CAP_EMCHARGE = ("Drift of the imbalance charge D from its initial value, per bond. Adam solid, SGD dashed. Table: the SGD drift predicted "
                "from the η² step-size term vs measured.")
CAP_EMSTAGED = ("Gauge-free views of learning: Hankel singular values of the model's predictions, per-target-byte loss, and the eigenvalues "
                "of one byte's transfer matrix at the slider's checkpoint.")
CAP_EMTUCKER = ("Effective Tucker ranks of each core along training, the spectrum at the slider's checkpoint, per-class accuracy, and the "
                "tree's core norms per level against the balanced profile (halving of norm² per level).")

CAP_BLOCKHEAT = "Core tensor in its Tucker basis, summed over the input leg, with modes reordered by the block clustering."
CAP_TREE = ("Each core coloured by the chosen measure; click a node for its Tucker spectra (trained, min-norm, initialisation). "
            "Bond measures: log of the child-to-parent Gramian trace ratio (0 = balanced) and the drift of the conserved charge.")
CAP_TPAIRS = ("Text trees: a height-1 node's state as a function of its byte pair (top centred components) next to the data's bigram PMI "
              "for the same positions.")
CAP_IMG = ("Image trees: leaf-map singular vectors as 4×4 pixel templates, level-1 pair templates (left ⊗ right patch), and real test "
           "patches with the highest and lowest projection on a node's top Tucker directions.")
CAP_CLASSES = ("Root core per class: overlap of the classes' top row spaces (random ≈ 0.125) and per-class effective rank; class "
               "separation (Fisher ratio, gauge-free) of node states by height.")
CAP_TBLOCKS = "Accuracy (or bits/byte) after zeroing the entries between 2 or 4 Tucker blocks of one core, vs random blocks of the same sizes."
CAP_TSEEDS = "Three MNIST seeds: distance between per-level Tucker spectra, and overlap of leaf-template subspaces vs a random baseline."
CAP_DEAD = "Directions of the first-level cores that no input can reach (leaf states span only part of the bond), and the norm they carry."
