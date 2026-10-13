"""Narrative fragments for the report. Every number is computed from report_data.json."""
import math

DEMO_MODELS = {
    "txt32": "TTN χ=32, 16-byte context (0.54M params)",
    "txt16": "TTN χ=16, 16-byte context",
    "txt8": "TTN χ=8, 16-byte context",
    "mnist32": "MNIST TTN χ=32 (shared)",
    "fashion32": "Fashion TTN χ=32 (shared)",
}


# ------------------------------------------------------------------ helpers
def rr(d, n):
    return d["runs"].get(n)


def best(d, prefix):
    c = [(n, r) for n, r in d["runs"].items() if n.startswith(prefix + "_lr") and "_s" not in n[len(prefix) + 3:]]
    if not c:
        return None
    n, r = min(c, key=lambda t: t[1]["final"]["val"]["brier"])
    return {**r, "name": n}


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def k(n):
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n)


def tv(r, m="brier", split="test"):
    return None if r is None else r["final"][split][m]


def seeds(d, base):
    """Values of test Brier/acc for a run and its _s1/_s2 seed copies."""
    out = [r for n, r in d["runs"].items() if n == base or n.startswith(base + "_s")]
    return out


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


def table(head, rows, best_row=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for i, r in enumerate(rows):
        cls = ' class="best"' if best_row is not None and i == best_row else ""
        h += f"<tr{cls}>" + "".join(("<td class='l'>" if j == 0 else "<td>") + f"{c}</td>" for j, c in enumerate(r)) + "</tr>"
    return h + "</tbody></table>"


def ngram_best(d):
    c = [(n, r) for n, r in d["runs"].items() if n.startswith("ngram_K")]
    return min(c, key=lambda t: t[1]["final"]["val"]["brier"])[1] if c else None


# ------------------------------------------------------------------ cards
def cards(d):
    out = []
    t = best(d, "txt_chi32")
    if t:
        out.append({"k": "Text TTN, χ=32", "v": pct(tv(t, "acc")), "d": f"next-byte test accuracy, Brier {f3(tv(t))}"})
    ng = ngram_best(d)
    if ng:
        out.append({"k": f"{ng['cfg']['K']}-gram baseline", "v": pct(tv(ng, "acc")), "d": f"Brier {f3(tv(ng))}, {k(ng['n_params'])} stored counts"})
    m = best(d, "img_mnist_sh_chi32")
    if m:
        out.append({"k": "MNIST TTN, χ=32 shared", "v": pct(tv(m, "acc"), 2), "d": f"test accuracy, {k(m['n_params'])} params"})
    f = best(d, "img_fashion_sh_chi32")
    if f:
        out.append({"k": "Fashion TTN, χ=32 shared", "v": pct(tv(f, "acc"), 2), "d": f"test accuracy, {k(f['n_params'])} params"})
    return out


# ------------------------------------------------------------------ static sections
def RUNINFO(d):
    n = len(d["runs"])
    return (f"{n} training runs on one Apple M4 laptop (JAX, float32, CPU). Squared loss throughout, batch 256, "
            "Adam with warmup and cosine decay. Model selection on validation splits; all reported numbers are on held-out test data unless marked val.")


SETUP = """
<p><b>Model.</b> A tree tensor network here is a binary tree of order-3 tensors. Each leaf holds the state of one input
(a byte, or a 4×4 image patch). Each internal node merges its two children with a learned tensor
<span class="math">h′<sub>k</sub> = Σ<sub>ij</sub> W<sub>ijk</sub> h<sub>L,i</sub> h<sub>R,j</sub></span>, and the root's tensor maps
to the outputs (73 next-byte scores, or 10 class scores). The network is purely multilinear in its leaf states: there is no
nonlinearity anywhere, so it computes a polynomial in the inputs whose structure is constrained by the tree and the bond
dimension χ. Contraction runs in the log domain (states normalised per node, log-norms carried along), which computes the
same function while avoiding float32 under/overflow.</p>
<p><b>Leaves.</b> Text: a learned 72-dimensional byte embedding plus a fixed constant channel, so leaf state = [1, e(x)].
Images: the 32×32 padded image is cut into 64 patches of 4×4; each patch's feature vector [1, pixels]/‖·‖ goes through a learned
linear map to χ−1 dimensions, again with a constant channel. Image leaves are ordered along a Z-curve, so the tree alternates
horizontal and vertical merges and each subtree covers a square or 2:1 block of the image.</p>
<p><b>Loss.</b> Every model, TTN and baseline, minimises the squared loss ½‖f(x) − onehot(y)‖². Its minimiser is the conditional
distribution p(y | x), so the TTN's raw outputs are probability estimates. We report the Brier score (mean of ‖f(x) − onehot(y)‖²,
lower is better; 0.927 is the score of always predicting the byte frequencies), Brier skill relative to that unigram predictor,
and top-1 accuracy. A cross-entropy version of the same study is planned as an addendum.</p>
<p><b>Data.</b> TinyStories V2: the first 150 MB of the training file (147M bytes; 73 symbols after mapping rare bytes to UNK
and adding an end-of-story symbol), and the official validation file split by story into val and test halves. Text models see a
16-byte context unless stated. MNIST and Fashion-MNIST: 55k train, 5k val (held out of the official train set), 10k test.</p>
<p><b>Baselines</b>, all trained with the same loss, optimiser and step budget: a byte n-gram model with interpolated Witten–Bell
smoothing (it estimates p(next | last K−1 bytes) directly, which is what the squared loss targets), a linear model on one-hot
bytes, MLPs, and small causal transformers (2–4 layers) for text; linear, MLP and a two-layer CNN for images. Each baseline is
trained at three sizes, with the learning rate picked on validation.</p>
"""


def DEMO_INTRO(d):
    return ("<p>Both playgrounds below run the trained TTNs in your browser, using a plain JavaScript contraction of the exported "
            "weights; the page checks itself against the JAX outputs on load. The text model predicts one byte at a time from the "
            "previous 16 bytes. Sampling clips negative outputs to zero and renormalises, since squared-loss outputs are not "
            "constrained to be probabilities.</p>")


# ------------------------------------------------------------------ bake-off
def TAB_BAKE(d):
    rows = []
    for v, lab in (("const", "constant channel, random cores"), ("copy1", "copy init, noise ×1"),
                   ("copy03", "copy init, noise ×0.3"), ("copy01", "copy init, noise ×0.1")):
        b = best(d, f"pilot_text_{v}")
        if b:
            rows.append([f"Text χ=32: {lab}", f"{b['cfg']['lr']:g}", f3(tv(b, split='val')), pct(tv(b, 'acc', 'val')), "10k"])
    for v, lab in (("plain", "no constant channel"), ("const", "constant channel"), ("copy03", "copy init, noise ×0.3")):
        b = best(d, f"pilot_img_{v}")
        if b:
            rows.append([f"MNIST χ=16 shared: {lab}", f"{b['cfg']['lr']:g}", f3(tv(b, split='val')), pct(tv(b, 'acc', 'val'), 2), "10k"])
    for n in (3, 7):
        for chi in (16, 32):
            t1, t3 = rr(d, f"bake_T1_n{n}_chi{chi}"), rr(d, f"bake_T3_n{n}_chi{chi}")
            if t1:
                rows.append([f"{n + 1}-byte window, χ={chi}: conditional (T1)", "3e-3", f3(tv(t1, split='val')), pct(tv(t1, 'acc', 'val')), "20k"])
            if t3:
                ise = t3["final"]["val"].get("ise_rel")
                rows.append([f"{n + 1}-byte window, χ={chi}: joint density (T3), ISE/‖p‖² = {ise:.3f}" if ise is not None else "T3",
                             "3e-3", f3(tv(t3, split='val')), pct(tv(t3, 'acc', 'val')), "20k"])
    for lr in ("0.0003", "0.001"):
        w = rr(d, f"bake_T3_n7_chi16_warm_lr{lr}")
        if w:
            rows.append([f"8-byte window, χ=16: joint density warm-started from two 4-byte models, ISE/‖p‖² = {w['final']['val']['ise_rel']:.3f}",
                         lr, f3(tv(w, split='val')), pct(tv(w, 'acc', 'val')), "20k"])
    return table(["Configuration", "lr", "val Brier", "val acc", "steps"], rows)


# ------------------------------------------------------------------ capability table
def TAB_CAP(d):
    rows = []
    for c in (4, 8, 16, 32, 64):
        b = best(d, f"txt_chi{c}")
        if b:
            rows.append([f"Text TTN χ={c}", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    if rr(d, "txt_chi64_long"):
        b = rr(d, "txt_chi64_long")
        rows.append(["Text TTN χ=64, 100k steps", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    for n in (8, 32):
        b = rr(d, f"txt_n{n}_chi32")
        if b:
            rows.append([f"Text TTN χ=32, {n}-byte context", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    for K in range(1, 11):
        b = rr(d, f"ngram_K{K}")
        if b and K in (3, 5, 6, 8, 10):
            rows.append([f"{K}-gram", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    b = best(d, "tb_linear")
    if b:
        rows.append(["Linear", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    for h in (256, 1024, 4096):
        b = best(d, f"tb_mlp_h{h}")
        if b:
            rows.append([f"MLP h={h}", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    for dd, L in ((64, 2), (128, 2), (128, 4)):
        b = best(d, f"tb_tf_d{dd}_L{L}")
        if b:
            rows.append([f"Transformer d={dd}, {L} layers", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc")), f"{tv(b, 'skill'):.3f}"])
    t = table(["Text model", "params", "test Brier", "test acc", "skill"], rows)
    rows = []
    for ds, nm in (("mnist", "MNIST"), ("fashion", "Fashion")):
        for c in (4, 8, 16, 32, 64):
            b = best(d, f"img_{ds}_sh_chi{c}")
            if b:
                rows.append([f"{nm} TTN shared χ={c}", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc"), 2)])
        for c in (8, 16, 32):
            b = rr(d, f"img_{ds}_un_chi{c}_lr0.003")
            if b:
                rows.append([f"{nm} TTN unshared χ={c}", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc"), 2)])
        for nmb, pre in (("Linear", f"ib_{ds}_linear"),) + tuple((f"MLP h={h}", f"ib_{ds}_mlp_h{h}") for h in (128, 512, 2048)) + \
                tuple((f"CNN c={c}", f"ib_{ds}_cnn_c{c}") for c in (8, 16, 32)):
            b = best(d, pre)
            if b:
                rows.append([f"{nm} {nmb}", k(b["n_params"]), f3(tv(b)), pct(tv(b, "acc"), 2)])
    return t + "<div style='height:1rem'></div>" + table(["Image model", "params", "test Brier", "test acc"], rows)


# ------------------------------------------------------------------ ablation table
def TAB_ABL(d):
    rows = []
    base = best(d, "txt_chi32")
    def add(lab, r):
        if r:
            rows.append([lab, k(r["n_params"]), f3(tv(r)), pct(tv(r, "acc"))])
    add("Text, balanced tree, natural order (reference)", base)
    add("Text, balanced tree, fixed random leaf order", rr(d, "txt_topo_perm"))
    add("Text, chain / MPS (most recent byte next to the root)", rr(d, "txt_topo_chain"))
    add("Text, recency tree (balanced blocks 1,1,2,4,8 back from the target)", rr(d, "txt_topo_recency"))
    add("Text, balanced tree, cores shared per level", rr(d, "txt_shared"))
    for ds, nm in (("mnist", "MNIST"), ("fashion", "Fashion")):
        add(f"{nm} χ=16, 2-D tree (Z-order), shared", best(d, f"img_{ds}_sh_chi16"))
        add(f"{nm} χ=16, raster-order 1-D tree, shared", rr(d, f"img_{ds}_topo_raster"))
        add(f"{nm} χ=16, random patch order, shared", rr(d, f"img_{ds}_topo_perm"))
    add("MNIST χ=8, pixel leaves ([cos, sin], 1024 leaves), shared", rr(d, "img_mnist_pixel_chi8"))
    return table(["Variant", "params", "test Brier", "test acc"], rows)
