"""Narrative fragments for report2 (structure report, rewrite v2). Each upper-case attribute fills the template placeholder __NAME__;
callables are called with the data dict ({"chain_params", "chain_behaviour", "trees", "emergence", "interp_chain", "interp_trees",
"interp_emergence"}). Main-body numbers are read from the data where practical; the rest come from the `_notes` of the analysis
JSONs (see report2/FINDINGS2.md). Appendix prose is the v1 text (narrative_v1.py) with retracted claims removed.
"""
import os

import narrative_v1 as V1

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN = "txt_mps_chi64_lr0.003_ce"
_MN = "img_mnist_sh_chi32_lr0.003_ce"


def _f2(x):
    return "–" if x is None else f"{x:.2f}"


def _gem(name):
    p = os.path.join(_HERE, "gemini", f"{name}.html")
    return open(p).read() if os.path.exists(p) else ""


def _lag(d, k="chi64"):
    return d["interp_chain"]["lag"][k]["info_bits"]


def _feat(d, name):
    return next(f for f in d["interp_chain"]["features"] if f["feature"] == name)


def _trunc_all(d, g, r="16"):
    return d["interp_trees"]["blocks"][_MN]["gauges"][g]["all_cores_trunc_rank"][r]["acc"]


# ------------------------------------------------------------------ top
def GEMINI_SUMMARY(d):
    return _gem("summary")


INTRO = """<p>We open up the tensor networks trained in the first report: a <b>shared-core chain</b> (a uniform matrix-product-state
language model that reads TinyStories one byte at a time, one core A of shape χ×32×χ used at every step) and <b>tree tensor
networks</b> over 16 bytes or over the 64 4×4 patches of an MNIST / Fashion-MNIST image. We ask what their parts compute, using
deliberately simple tools: the Tucker singular vectors of each core read on real data (top- and bottom-activating examples), linear
probes, and deletions with random-direction controls. §1–§3 use the networks as transparent models and could be asked of any
network; §4 and Appendix A are where the tensor-network structure itself (Tucker ranks, gauge, balance) matters. Four results:</p>
<ol class="findings">
<li><b>Image-tree nodes form a part hierarchy</b>: strokes at height 2, digit parts at height 4, half-digits at height 5 (§1).</li>
<li><b>The language chain is a short memory</b>, about the last 3–5 bytes, that resets at spaces — while the untrained chain keeps its
whole window decodable (§2).</li>
<li><b>It learns to remember before it learns to forget</b>: memory of recent bytes is there before the loss
moves and overshoots; resets at spaces arrive only when 85–98% of the loss drop is done, and the optimiser sets the route (§3).</li>
<li><b>Singular values pick out the directions that matter only at the balanced point</b>, at least for truncation: truncating every non-root core of the MNIST tree
to half its Tucker rank keeps 96% accuracy at the minimum-norm gauge and gives chance in the trained gauge (§4).</li>
</ol>
<p class="gauge-key">Pills mark the few results that depend on the gauge (the free choice of basis on every bond):
<b>trained</b> = the tensors exactly as training left them; <b>min-norm</b> = the same function re-expressed at the point of its gauge
orbit with the least parameter norm (the balanced gauge); <b>gauge-free</b> = measured through the outputs. Everything about balance
itself is in Appendix A.</p>"""

RUNINFO = ("Same trained models as report 1 (JAX, float32, Adam with warmup and cosine decay, batch 256), plus new training runs "
           "with 31 dense checkpoints each for §3. All analyses use held-out validation text and test images.")


# ------------------------------------------------------------------ §1 trees
def S1(d):
    return """<p>Take a node of the MNIST tree and one Tucker singular vector of its output leg (trained gauge). Project the node's
state on it for every test image, and look at the real image crops (the node's receptive field) that score highest and lowest. Read
up the tree, the pictures change kind: at height 2 (8×8 pixels) they are <b>strokes</b> — a diagonal, a left- or right-leaning
line; at height 3 <b>stroke ends and arcs</b>; at height 4 (16×16) <b>digit parts</b> such as the bottom bar of a 2 against a
vertical stem, or the bowl of a 3/5 against the stem of a 7/9/4; at height 5 (16×32, half the image) <b>half-digits</b>: in the default view one
direction's top images are all 9s and its bottom ones 3s, 5s and 8s, and at another position one direction puts 50 of its top 50
images in class 4 and 48 of its bottom 50 in class 9. The share of the most common class among a
direction's top or bottom 50 images rises from 0.44 at height 1 to 0.83 at height 5, against 0.17 for 50 random images.</p>
<p>These are the leading singular vectors, not hand-picked ones, and each row shows real test images, not optimised inputs. Three
caveats: larger receptive fields necessarily show larger pieces of digits, so the pictures are qualitative examples at two sampled
positions, not a measured hierarchy; purity is not monotone in between (0.61, 0.57, 0.55 at heights 2–4), and at the minimum-norm gauge the same kinds of
pictures appear but the individual directions differ (height-5 purity 0.69). The Fashion-MNIST tree shows silhouette edges,
necklines and stripe textures, with flat purity of these directions (0.45–0.55), although whole-state class
separation still rises with height there too.</p>"""


S1B = """<p><b>The text tree does the same with suffixes.</b> In the 16-byte text tree, a height-2 node sees 4 bytes and a height-3
node 8. Their leading directions are suffix detectors: at the minimum-norm gauge, 94% of the 500 top-scoring 4-byte spans of one
direction end in “d␣” (“ned ”, “ked ”), where only 19% of spans end in a space at all; one height-3 direction separates spans ending
in “.” (83% of its top 500, against 2.1% of all spans) from spans ending in a space (95% of its bottom 500). In the trained gauge one
height-2 direction splits “…d” from “…s” (46% and 48% of its top and bottom 500, against base rates near 4%).</p>"""


# ------------------------------------------------------------------ §2 chain memory
def S2(d):
    L, L128, L0 = _lag(d), _lag(d, "chi128"), _lag(d, "chi64_step0")
    mi = d["interp_chain"]["lag"]["mi_next_byte_bits"]
    return f"""<p>How much does the chain's state still know about the byte it read j steps ago? Fit a linear probe from the state to
that byte on held-out text and count the bits it recovers (out of about 4.4 bits of byte entropy). For the χ=64 chain: {_f2(L[0])}
bits about the byte just read, then {_f2(L[1])}, {_f2(L[2])}, {_f2(L[3])}, {_f2(L[4])} for j = 1…4, and {_f2(L[8])} at j = 8 — roughly
a factor 0.6 per byte, and the probe recovers almost nothing beyond about 10 bytes. The χ=128 chain keeps more ({_f2(L128[1])} bits at j = 1, {_f2(L128[8])}
at j = 8) with the same shape. The drop tracks how useful old bytes are: a byte j steps back tells you {_f2(mi[0])}, {_f2(mi[1])},
{_f2(mi[2])}, {_f2(mi[3])} bits about the next byte for j = 0…3 and {_f2(mi[8])} at j = 8.</p>
<p>The forgetting is learned. In the untrained chain (copy initialisation, close to the identity) every byte since the window started
stays linearly decodable: {_f2(L0[3])} bits at j = 3, {_f2(L0[8])} at j = 8, and most about the first byte of the window. The trained
chain falls below it from j = 3 on: training removes what the next byte does not need.</p>
<p>Two checks on what the probe finds. Inside a word, the earlier letters look well remembered (about a third of their entropy even 8
letters back), but a control explains it: the last three bytes plus the position in the word predict those letters better than the
state does, so this is spelling regularity rather than extra memory. And of the simple features we probed, two are decodable beyond what the last three bytes give: how many words
into the sentence we are (0.59 against 0.48; the untrained chain does better still) and, most clearly, whether we are inside quotation
marks (balanced accuracy {_f2(_feat(d, 'in_quote')['chi64']['bacc'])} for χ=64,
{_f2(_feat(d, 'in_quote')['chi128']['bacc'])} for χ=128, against {_f2(_feat(d, 'in_quote')['ctrl_last3']['bacc'])} from the last three
bytes).</p>"""


S2B = """<p><b>Spaces reset it.</b> The same picture through the outputs, with no probe: change one letter of a real context and
follow how long the change in the predictions survives (distance between the two prediction vectors, centred log-probabilities). Each further letter shrinks the difference by a factor of only 0.97, a space
by 0.53, a newline by 0.50. After a letter the earlier change still moves the predictions almost as much; after a space or a line break, about half as much. (The groups are formed by what actually followed in real text, so this is an observation, not an intervention.)</p>"""


S2C = """<p><b>A few directions of the state are readable.</b> The top principal direction of the χ=64 chain's states is one clear
axis: “just read a space, a word starts next” against “at the end of a word, a space or punctuation comes next”. To test whether the
model relies on it, we clamp the state's component along this direction to its average value at every step (removing the variation
along it while keeping the mean state): the loss rises by 1.58 bits per byte, 58 standard deviations above clamping a random direction.
That shows the model is unusually sensitive to this direction; it does not prove that the label we give it is the whole story. It is the same axis as the leading
Tucker direction of the core's input-state leg (correlation 0.73–0.96 across bases and gauges). The next two readable directions are
“a word-initial consonant was just read, a vowel comes next” (0.68 bits) and “sentence boundary, a capital or newline comes next”
(0.35 bits). Beyond these, Tucker directions of the state matter no more than random ones under deletion; principal directions of the
states do somewhat better. Type into the box to watch the first axis flip at every space.</p>"""


FEATS_NOTE = ""


# ------------------------------------------------------------------ §3 emergence
S3 = """<p>We retrained the χ=64 chain four times with 31 checkpoints each: Adam or plain SGD, each from the copy initialisation used
above and from a small, exactly balanced one. All four end at 1.24–1.30 bits/byte. Along the way we tracked the quantities from §2.
The order is the same in every run. <b>Memory comes first</b>, even before the loss moves: at Adam's first checkpoint from the small
start (step 50), the validation loss (measured at positions 8–15) is still exactly at its initial 6.19 bits/byte, yet the state already holds 4.2 bits about the
byte just read and 4.0 about the one before. The memory then <b>overshoots</b>: information about the previous byte peaks at
3.4–4.2 bits before settling at 2.8–3.3, and word position is readable at 0.87–0.97 accuracy before falling back to 0.80–0.85.
<b>Forgetting at spaces comes last</b>: the reset at spaces reaches half its final strength only once 85–90% (Adam) or 98% (SGD) of the total
loss drop is done (resets at newlines, measured on far fewer events, appear earlier in the small-start runs), and the excess memory drains away over the same span. (The order among the memory features themselves — the byte
just read, the one before, word position — is not resolved: they appear within one checkpoint interval.)</p>
<p><b>In these runs the optimiser, not the initialisation, sets the route.</b> At the same loss the two Adam runs already reset at spaces
and the two SGD runs barely do: at 1.5 bits/byte, a space shrinks the prediction difference by a factor 0.57–0.63 under Adam and 0.80–0.90 under
SGD, which gets to the same loss by holding more of the recent bytes. The reset appears at about 1.85 bits/byte under Adam and only at
1.34–1.40 under SGD. One seed per run, and the SGD runs also use larger learning rates (0.03–0.1 against 0.003) and 4× the steps.</p>
<p>The gradient-flow quantities measured on the same runs — staging of the output modes and the drift of the conserved bond
charge — are in Appendix A.</p>"""


S3B = ""


# ------------------------------------------------------------------ §4 singular values
def S4(d):
    mn, tr = _trunc_all(d, "minnorm"), _trunc_all(d, "trained")
    e = d["chain_params"]["models"][_MAIN]["spectra"]["trained"]["eff_rank"]
    return f"""<p>Are the large Tucker singular values the important directions? Truncate one core of the MNIST tree to its top r
Tucker directions on every leg and measure test accuracy. At the minimum-norm gauge, rank 16 of 32 suffices for every core (0.98
accuracy against 0.987 for the full model), and truncating all non-root cores to rank 16 at once still gives {mn:.3f}. In the gauge
training left the network in, the same all-core truncation gives {tr:.3f}, which is chance; on their own, the core at height 2 needs rank 20
and the one at height 1 more than 24. Part of the reason is visible directly: image leaf states span only 18 of their 32 channels, and in the trained gauge about a
quarter of the first-level core's squared norm acts on directions no input can reach. Balancing removes that part, and the singular
values then rank directions by what the data uses.</p>
<p><b>The chain has no low-rank or block structure to find.</b> Its core's Tucker spectra are nearly flat: the effective rank
(exp of the spectral entropy) is {e['in']:.0f} of 64 on the incoming state leg, {e['leg']:.0f} of 32 on the input leg and {e['out']:.0f} of 64
on the outgoing state leg, and zeroing the entries between groups of Tucker modes wrecks it no less
than random groups do.</p>
<p><b>Correction.</b> The first version of this page reported a two-block structure in the MNIST tree. It was this truncation in
disguise: the two “blocks” were the top 16 and bottom 16 Tucker directions of each core; the bottom one carries 0.01–3% of the energy
and alone gives chance accuracy.</p>"""


# ------------------------------------------------------------------ look-for lines (one per main figure)
LOOK_LADDER = ("Look for: the pictures changing kind from height to height — strokes, then parts, then half-digits — and the class labels "
               "under each row becoming uniform near the top.")
LOOK_SPANS = "Look for: the last one or two bytes of every span in a column — they repeat."
LOOK_LAG = ("Look for: the trained curve (solid) dropping below the untrained one (dashed) after three bytes, and falling about as fast as "
            "the dotted line — how much an old byte says about the next one. A linear probe shows what is decodable, not what the model uses.")
LOOK_RESET = "Look for: the gap between the letter line, which barely falls, and the space and newline lines."
LOOK_CARDS = "Look for: the last byte of each context (bold) — a space for the top contexts of the first card, a word ending for its bottom ones."
LOOK_EMERGE = ("Look for: the memory line jumping up as the loss escapes its plateau and peaking before it settles, while the space's "
               "shrink factor drops away from the letter's only near the end (SGD from the small start, shown first).")
LOOK_MATCHED = ("Look for: the solid (Adam) lines dropping well before the dashed (SGD) lines at the same loss. One seed per run; the SGD "
                "runs also use larger learning rates and 4× the steps.")
LOOK_STAGES = "Look for: under SGD, singular values switching on one after another; on the right, the SGD drift sitting on its η² prediction."
LOOK_TRUNC = ("Look for: every line reaching 98.1–98.7% by rank 16 (full model 98.7%) — and the two markers at rank 16: all cores "
              "truncated at once, 95.6% in the balanced gauge vs chance in the trained gauge.")

# ------------------------------------------------------------------ captions for the main figures
CAP_LADDER = ("MNIST log-loss tree (trained gauge). Each row: one Tucker direction of a node's output leg; the 8 test crops with the "
              "highest projection, a divider, the 8 with the lowest; digits under the crops are their classes. The small grid marks the "
              "node's receptive field in the 32×32 image. Right: class purity of the top/bottom 50 by height vs 50 random images.")
CAP_SPANS = ("Text tree: real 4- and 8-byte spans with the highest projection on one Tucker direction of a height-2 or height-3 node; "
             "the final bytes are in bold.")
CAP_LAG = ("Bits about the byte j steps back recovered by a held-out linear softmax probe from the χ=64 chain's state (16-byte windows, "
           "states at positions 8–15), for the trained chain, the χ=128 chain and the untrained copy-init chain; dotted: the data's "
           "mutual information between that byte and the next byte.")
CAP_RESET = ("Remaining prediction difference (centred logits) after a one-letter change, by lag and by the strongest boundary crossed "
             "since the change; 8,000 real windows. Gauge-free.")
CAP_CARDS = ("Three of the four most deletion-sensitive directions we tested in the χ=64 chain's state (ranked by the cost of clamping their "
             "fluctuations, against 20 random directions; the third, “t read → h next”, is under Explore): real contexts with the highest and lowest projection (last byte bold → next byte), the "
             "next bytes they raise and lower, and the deletion cost against the random band.")
CAP_LIVE = "Type anything: the chain runs in your browser and colours each byte by its state's projection on the selected direction."
CAP_EMERGE = ("χ=64 chain retrained with 31 log-spaced checkpoints. Top: validation loss. Middle: bits about the previous byte (and three "
              "bytes back) recovered by a linear probe from the state. Bottom: how much of a one-letter change survives one further letter "
              "or space (1 = nothing forgotten). The vertical line marks where the space's reset reaches half its final strength.")
CAP_MATCHED = ("How strongly a space shrinks prediction differences, against the loss reached so far (training runs left to right). Four "
               "runs: Adam or SGD, from the copy initialisation or a small balanced one.")
CAP_STAGES = ("Left: Hankel singular values (prefix × next-byte matrix of centred log-probabilities) along SGD training. Right: Frobenius "
              "norm of the drift of the conserved bond charge, Adam vs SGD, with the SGD drift predicted from the η² term.")
CAP_TRUNC = ("MNIST log-loss tree: test accuracy after truncating one core to Tucker rank r on every leg (minimum-norm gauge), one line per "
             "height; markers: all non-root cores truncated to rank 16 at once, minimum-norm vs trained gauge. Accuracy only; the "
             "log-loss of the all-core truncation needs the readout refitted.")

# ------------------------------------------------------------------ Gemini section blurbs
def GEM_S1(d):
    return _gem("s1")


def GEM_S2(d):
    return _gem("s2")


def GEM_S3(d):
    return _gem("s3")


def GEM_S4(d):
    return _gem("s4")


def GEM_APP(d):
    return _gem("app")


# ------------------------------------------------------------------ appendix
APP_INTRO = ("<p>Everything else we measured, for readers who want to check or dig further. Each part is collapsed; the figures are "
             "the interactive ones from the first version of this page, with retracted claims removed.</p>")


def _refs(t):  # v1 section references -> v2 locations
    for a, b in (("(§3)", "(below)"), ("(§4)", "(Appendix C)"), ("(§6)", "(§2)")):
        t = t.replace(a, b)
    return t


APP_GF = """<p><b>For the gradient-flow reader: §3's runs.</b> Under SGD from the small balanced start, the singular values of the model's
prefix × next-byte matrix (gauge-free) switch on one after another between steps 3,500 and 8,100 — an ordered ramp rather than separated
plateaus. SGD's drift of the conserved bond charge is exactly its second-order η² term (the drift's size predicted to within 2.5%), while
Adam's drift is 13–40× larger on the chain's bonds. Relative to the bond Gramians, though, the final SGD state-bond imbalance (0.38) is
not smaller than Adam's (0.32): SGD's charge stays small in absolute terms, not relative ones.</p>"""


def APP_A(d):
    return _refs("<p><b>Gauge and balance.</b> " + V1.S0(d)[len("<p><b>Three views of one network.</b> "):] + V1.S1(d) + V1.S2(d) + V1.S6(d))


def APP_B(d):
    leg = """<p><b>Input-leg and readout directions.</b> The Tucker singular vectors of the core's input leg give every byte a score.
One trained direction separates vowels from spaces, newlines and capitals (class η² 0.60), above what a random direction in the same
embedding gives (95th percentile 0.38); at the minimum-norm gauge the best direction reaches 0.74 (random 0.47). The embedding as a
whole is organised by byte class — even random directions in it score a median η² of 0.15 — so individual input-leg vectors are only
modestly special. The readout's top direction separates lowercase letters from UTF-8 continuation bytes.</p>"""
    return _refs(V1.S4(d) + V1.S4B(d)) + leg


def APP_C(d):
    return """<p><b>Trees: balance and reachability.</b> Every tree ends far from balance (trained/min-norm norm² 14.5–29.7×, against
1.7–4.6× at initialisation), the leaf bond is the most unbalanced, and Adam breaks the conserved charge on every bond. In text trees, the
cores nearest the most recent bytes carry the most norm. Image leaf states span only 18 of their 32 channels, so about a quarter of the
first-level core's squared norm acts on inputs the data can never produce; the balanced gauge strips that part away.</p>
<p><b>Classes and pairs.</b> The image root is not block-diagonal by class. In the log-loss tree, class subspaces of the root overlap above
chance (0.31 against 0.125); in the squared-loss and Fashion trees they overlap at or below chance. Class separation of node states rises
with height in every model. In the text tree, height-1 (byte-pair) nodes encode their pair largely additively (49–86% of the variance of
their top components is first byte + second byte, mostly the second), and their top components do not track the data's bigram PMI
(|r| ≤ 0.10).</p>"""


def CHANGES(d):
    return """<ul>
<li><b>Reorganised</b> around what the networks compute; the balance analysis moved to Appendix A.</li>
<li><b>Retracted:</b> the “two-block structure” of the MNIST log-loss tree. The blocks were the top and bottom halves of each core's
Tucker spectrum; the random-block control mixed strong and weak directions, which made the split look special (§4).</li>
<li><b>Weakened:</b> “several input-leg singular vectors sort bytes into classes” — one direction clearly beats a random-direction
null; the class structure belongs to the embedding as a whole (Appendix B). “Byte-pair nodes align with bigram statistics” — their
components do not track PMI (Appendix C).</li>
<li><b>New:</b> feature pictures by height (§1), probes of the chain's memory (§2), the order in which features emerge (§3), truncation
by Tucker rank in both gauges (§4).</li>
</ul>"""


def LIMITS(d):
    return """<ul>
<li><b>Small models, one architecture family.</b> Chains up to χ = 256, trees at χ = 32.</li>
<li><b>Probes decode; they do not show use.</b> A linear probe finding information in the state does not mean the model uses it, and a
probe failing does not mean it is absent (nonlinear codes). Deleting directions in a recurrence compounds; we report fluctuation-only
deletions against random-direction nulls.</li>
<li><b>Curated examples.</b> Feature pictures show the leading Tucker directions at fixed node positions; other nodes and directions are
in the explorer. Class purity summarises them without hand-picking.</li>
<li><b>Observational behaviour.</b> The memory-survival split by boundary type conditions on what followed in real text.</li>
<li><b>Seeds.</b> Three seeds for the χ=128 chain and the MNIST tree; the emergence runs are one seed each.</li>
</ul>"""


# ------------------------------------------------------------------ captions kept from v1 (appendix figures)
for _k in dir(V1):
    if _k.startswith("CAP_") and _k not in globals():
        globals()[_k] = getattr(V1, _k)
CAP_LEG = ("Score of every byte on one input-leg Tucker direction (centred). Colours mark byte classes; the dashed level is the 95th "
           "percentile of class η² for random directions in the same embedding.")
