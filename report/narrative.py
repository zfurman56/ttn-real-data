"""Narrative fragments for the report. Numbers are computed from report_data.json where possible."""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# key -> label; order = order in the demo dropdowns (first text model is the default)
DEMO_MODELS = {
    "txtce128": "Shared-core chain χ=128, log-loss (0.54M params)",
    "txtce256": "Shared-core chain χ=256, log-loss (2.1M params, slower)",
    "txtbal32": "Balanced tree χ=32, log-loss (0.54M params)",
    "mnist32": "MNIST: weight-shared tree χ=32, squared loss",
    "fashion16": "Fashion-MNIST: weight-shared tree χ=16, squared loss",
}
DEMO_GALLERY = {"mnist": "img_mnist_sh_chi32_lr0.003", "fashion": "img_fashion_sh_chi16_lr0.003"}
SAMPLE_LABELS = {"txt_mps_chi32_lr0.003_ce": "chain χ=32", "txt_mps_chi64_lr0.003_ce": "chain χ=64",
                 "txt_mps_chi128_ce_lr0.001": "chain χ=128", "txt_mps_chi256_lr0.001_ce": "chain χ=256",
                 "txt_chi32_lr0.003_ce": "balanced χ=32", "txt_chi32_lr0.003": "balanced χ=32, squared loss"}


# ------------------------------------------------------------------ helpers
def rr(d, n):
    return d["runs"].get(n)


def tv(r, m="bpb", split="test"):
    return None if r is None else r["final"][split].get(m)


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def k(n):
    return "–" if n is None else f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e3 else str(n)


def best_of(d, names, key="bpb", split="val"):
    rs = [d["runs"][n] for n in names if n in d["runs"]]
    if not rs:
        return None
    if key == "acc":
        return max(rs, key=lambda r: r["final"][split]["acc"])
    return min(rs, key=lambda r: r["final"][split].get(key, 9e9))


def table(head, rows, best_row=None, note=None):
    h = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    for i, r in enumerate(rows):
        if r is None:
            continue
        if isinstance(r, str):  # group header
            h += f"<tr class='grp'><td class='l' colspan='{len(head)}'>{r}</td></tr>"
            continue
        cls = ' class="best"' if best_row is not None and i == best_row else ""
        h += f"<tr{cls}>" + "".join(("<td class='l'>" if j == 0 else "<td>") + f"{c}</td>" for j, c in enumerate(r)) + "</tr>"
    return h + "</tbody></table>"


def struct(d, n):
    return (d.get("struct") or {}).get(n)


def trunc_at(st, kk, m="bpb"):
    if not st:
        return None
    for t in st["trunc_all"]:
        if t["k"] == kk:
            return t[m]
    return None


LRS = ("0.001", "0.003", "0.01")
MPS = {32: "txt_mps_chi32_lr0.003_ce", 64: "txt_mps_chi64_lr0.003_ce", 128: "txt_mps_chi128_ce_lr0.001",
       256: "txt_mps_chi256_lr0.001_ce"}


def key_runs(d):
    R = lambda n: rr(d, n)
    tf = best_of(d, [f"tb_tf_d128_L2_lr{lr}_ce" for lr in LRS])
    tf4 = best_of(d, [f"tb_tf_d256_L4_lr{lr}_ce" for lr in ("0.001", "0.0003")])
    return dict(m32=R(MPS[32]), m64=R(MPS[64]), m128=R(MPS[128]), m256=R(MPS[256]), m128mse=R("txt_mps_chi128"),
                m128bsm=best_of(d, [f"txt_mps_chi128_lr{lr}_brier_sm" for lr in ("0.001", "0.003")]),
                bal32=R("txt_chi32_lr0.003_ce"), bal64=R("txt_chi64_lr0.003_ce"), ch32=R("txt_chain_chi32_lr0.003_ce"),
                ch64=R("txt_chain_chi64_lr0.003_ce"), ng8=R("ngram_K8"), ng8m=R("ngram_T10240k_K8"),
                mlp=best_of(d, [f"tb_mlp_h4096_lr{lr}_ce" for lr in LRS]), tf=tf, tf4=tf4,
                tf160=R("tb_tf_d128_L2_lr0.003_160k_ce"), lin=best_of(d, [f"tb_linear_lr{lr}_ce" for lr in LRS]),
                mn=R("img_mnist_sh_chi32_lr0.003"), fa=R("img_fashion_sh_chi16_lr0.003"),
                mncnn=best_of(d, [f"ib_mnist_cnn_c32_lr{lr}_ce" for lr in LRS], "acc"),
                facnn=best_of(d, [f"ib_fashion_cnn_c32_lr{lr}_ce" for lr in LRS], "acc"),
                mnmlp=best_of(d, [f"ib_mnist_mlp_h2048_lr{lr}_ce" for lr in LRS], "acc"),
                famlp=best_of(d, [f"ib_fashion_mlp_h2048_lr{lr}_ce" for lr in LRS], "acc"))


# ------------------------------------------------------------------ cards
def cards(d):
    K = key_runs(d)
    out = []
    if K["m256"]:
        out.append({"k": "Best TTN on text", "v": f"{f2(tv(K['m256']))} bits/byte",
                    "d": f"shared-core chain χ=256, {pct(tv(K['m256'], 'acc'))} next-byte accuracy"})
    if K["ng8"]:
        out.append({"k": "Best n-gram (8-gram, 147M bytes)", "v": f"{f2(tv(K['ng8']))} bits/byte",
                    "d": f"{pct(tv(K['ng8'], 'acc'))} accuracy, {k(K['ng8']['n_params'])} stored counts"})
    if K["mn"]:
        out.append({"k": "MNIST, weight-shared tree", "v": pct(tv(K["mn"], "acc"), 2), "d": f"test accuracy (CNN {pct(tv(K['mncnn'], 'acc'), 2)})"})
    if K["fa"]:
        out.append({"k": "Fashion-MNIST, weight-shared tree", "v": pct(tv(K["fa"], "acc"), 2), "d": f"test accuracy (CNN {pct(tv(K['facnn'], 'acc'), 2)})"})
    return out


# ------------------------------------------------------------------ header + verdict
def RUNINFO(d):
    n = sum(1 for r in d["runs"].values() if r["cfg"].get("model") not in ("ngram", "als"))
    return (f"{n} training runs (plus n-gram baselines), JAX float32. Most ran on an Apple M4 laptop CPU; the last ~60 ran on one "
            "NVIDIA A10. Batch 256, Adam with warmup and cosine decay, fixed step budgets (usually 40k steps for text, 20k for images). "
            "All numbers are on held-out test data unless marked val; choices were made on validation splits.")


def GEMINI(d):
    p = os.path.join(HERE, "gemini_summary.html")
    if not os.path.exists(p):
        return ""
    return ("<aside class='gem'><div class='gem-h'>Independent summary by Gemini 3.1 Pro</div>" + open(p).read() +
            "<div class='gem-f'>Gemini read the finished report text (not the code or raw data) and wrote this unedited summary.</div></aside>")


def VERDICT(d):
    K = key_runs(d)
    st128 = struct(d, MPS[128])
    t96 = trunc_at(st128, 96)
    bal_best = min((tv(r) for r in (K["bal32"], K["bal64"], K["ch64"]) if r), default=None)
    mse_gap = (tv(K["m128mse"]), tv(K["m128"]))
    bsm = tv(K["m128bsm"])
    items = [
        f"<li><b>A tensor network can model natural text well, if it is shaped like a recurrent model.</b> The best model is a "
        f"<i>shared-core chain</i>: one small tensor applied byte by byte, left to right, with a prediction after every byte "
        f"(a uniform matrix product state; equivalently a linear second-order RNN). At χ=256 it reaches "
        f"<b>{f2(tv(K['m256']))} bits per byte</b> on TinyStories with a 16-byte context, against {f2(tv(K['ng8']))} for the best byte "
        f"8-gram built from all 147M training bytes. At about half a million parameters (χ=128, {f2(tv(K['m128']))} bits/byte, three seeds "
        f"within 0.002) it also beats the small MLPs ({f2(tv(K['mlp']))}) and two-layer transformers ({f2(tv(K['tf']))}) we trained "
        f"under the same budget{'; a larger 4-layer, width-256 transformer (' + k(K['tf4']['n_params']) + ' params) roughly ties the χ=256 chain at ' + f2(tv(K['tf4'])) if K['tf4'] else ''}. "
        "The architecture is not new (it is essentially the tensor-train language model of Su et al. 2024); the evidence at this scale is.</li>",
        f"<li><b>Plain trees behave like smoothed n-grams.</b> Balanced or chain-shaped trees with a separate tensor at every node "
        f"plateau around {f2(bal_best)} bits/byte even with 4M parameters. What made the difference, in order: sharing one tensor across "
        "positions with a prediction at every position, a wider bond (χ keeps paying up to 256), and training with log-loss. Putting the "
        "most recent byte next to the output helped under squared loss but not under log-loss. Extra bias channels, one-hot inputs, longer contexts, more data, bigger batches and exact "
        "least-squares fitting (instead of SGD) all did nothing for the trees. Longer context <i>does</i> help the shared chain.</li>",
        f"<li><b>For text, the output parametrisation matters more than the loss.</b> The same χ=128 chain trained with squared loss on "
        f"its raw outputs scores Brier {f3(tv(K['m128mse'], 'brier'))} ({f2(mse_gap[0])} bits/byte); with log-loss, Brier "
        f"{f3(tv(K['m128'], 'brier'))} ({f2(mse_gap[1])} bits/byte), better even on the squared-error score. "
        + (f"Squared loss on <i>softmax</i> outputs closes the gap on Brier ({f3(tv(K['m128bsm'], 'brier'))}) and accuracy, "
           "so the problem is not the squared loss: a multilinear model is a far better model of log-probabilities than of probabilities. "
           if bsm else "") +
        "For images the picture flips: log-loss gives the same accuracy as squared loss but badly overconfident classifiers.</li>",
        f"<li><b>On images, tree tensor networks are respectable but not competitive with a CNN.</b> A weight-shared tree over 4×4 patches "
        f"gets {pct(tv(K['mn'], 'acc'), 1)} on MNIST and {pct(tv(K['fa'], 'acc'), 1)} on Fashion-MNIST (MLP {pct(tv(K['mnmlp'], 'acc'), 1)} / "
        f"{pct(tv(K['famlp'], 'acc'), 1)}, small CNN {pct(tv(K['mncnn'], 'acc'), 1)} / {pct(tv(K['facnn'], 'acc'), 1)}), in line with the "
        "published tensor-network range. Accuracy stops improving around χ=16, the models memorise the training set, and sharing weights "
        "across the tree costs nothing.</li>",
        "<li><b>Structure: text models use their whole width; image models about half to three quarters.</b> " +
        (f"Truncating every bond of the χ=128 chain to its 96 most important directions raises the loss from {f2(st128['full']['bpb'])} "
         f"to {f2(t96)} bits/byte, and its states spread over about three quarters of their dimensions; the chain model's need for width is "
         "real, not wasted capacity. " if t96 else "") +
        "Inside text trees, the summary of the oldest bytes can be squeezed into a few directions but the most recent bytes cannot. "
        "Image trees can be cut to 16–24 of their 32 directions with little loss (Fashion-MNIST even improves). During training, effective rank first "
        "collapses and then grows step by step, as theory for gradient descent on tensor factorisations predicts.</li>",
    ]
    return "<ul class='verdict-list'>" + "".join(items) + "</ul>"


# ------------------------------------------------------------------ demo
def DEMO_INTRO(d):
    return ("<p>These run the trained networks in your browser: a plain JavaScript contraction of the exported weights, checked "
            "against the JAX outputs when the page loads. The text model predicts one byte at a time from the previous 16 bytes; the default "
            "is the χ=128 shared-core chain. Log-loss models turn outputs into probabilities with a softmax; the squared-loss image models "
            "clip negative outputs to zero and renormalise.</p>")


def CAP_SAMPLES(d):
    return ("Samples at temperature 1, no top-k, so they show the model's actual distribution. All models see only the last 16 bytes, "
            "which is why none of them keeps a story coherent for more than a sentence or two.")


def CAP_GALLERY(d):
    return "The test images the squared-loss tree gets wrong with the highest score for the wrong class."


# ------------------------------------------------------------------ setup
def SETUP(d):
    return _SETUP.replace("__DEDUP__", DEDUP(d))


_SETUP = """
<p><b>What a tree tensor network is, in ML terms.</b> Each input position gets a feature vector: for text a learned byte embedding
with a constant 1 prepended, [1, e(x)]; for images a learned linear map of a 4×4 patch, again with a constant channel. A binary tree
then merges pairs of vectors with learned order-3 tensors, <span class="math">h′<sub>k</sub> = Σ<sub>ij</sub> W<sub>ijk</sub>
h<sub>L,i</sub> h<sub>R,j</sub></span>, until the root produces the outputs. There is no nonlinearity anywhere: the output is a
polynomial in the input features, multilinear in each position, and the tree plus the bond dimension χ (the width of each h) restricts
which products of positions it can express. The constant channels let it include all lower-order terms, so a small model starts out
close to a sum of per-position tables. Contraction runs in the log domain (each state normalised, log-norms carried along), which is the
same function without float32 overflow.</p>
<p><b>Text models.</b> <i>Balanced tree</i>: 16 byte positions merged pairwise in four levels. <i>Chain tree</i>: a caterpillar with the
oldest byte at the bottom and the most recent byte merged last, next to the output. <i>Shared-core chain</i>: one tensor A of shape
χ×d×χ applied left to right, h<sub>t</sub> = A(h<sub>t−1</sub>, x<sub>t</sub>), with a linear readout after every byte; it is trained on
the prediction at every position of the window (like a causal language model) and evaluated on the last. This is a uniform matrix
product state, a linear second-order RNN, and a weighted finite automaton with a linear readout, which are all the same model.</p>
<p><b>Image models.</b> 64 patches ordered along a Z-curve, so subtrees cover squares of the image; one tensor per tree level, shared
across that level (unshared variants as a check).</p>
<p><b>Losses and metrics.</b> We trained everything with squared loss on raw outputs first (½‖f(x) − onehot(y)‖², whose minimiser is the
conditional probability), then repeated the main runs with softmax log-loss. For text we report <b>bits per byte</b> (lower is better;
squared-loss outputs are clipped at zero, renormalised and mixed with 0.1% uniform so the log is finite), the Brier score
(mean ‖p − onehot‖², 0.927 for always predicting byte frequencies) and next-byte accuracy. For images: test accuracy, plus held-out
log-loss after temperature scaling.</p>
<p><b>Data.</b> TinyStories V2: the first 150 MB of the training file (147M bytes; 73 symbols after mapping rare bytes to UNK and adding
an end-of-story symbol) and the official validation file, split by story into val and test. No test story appears verbatim in our
training bytes and only __DEDUP__ of 64-byte test windows do. MNIST and Fashion-MNIST: 55k train, 5k val, 10k test.</p>
<p><b>Baselines</b> (same optimiser and budget): byte n-grams with interpolated Witten–Bell smoothing; linear, MLP and causal transformer
models for text; linear, MLP and a two-layer CNN for images. Each at several sizes, learning rate picked on validation.</p>
"""


def DEDUP(d):
    dd = d.get("dedup")
    return pct(dd["test"]["frac_windows_in_train"]) if dd else "a small fraction"


# ------------------------------------------------------------------ §3 formulation
def BAKEOFF(d):
    j3, j7 = rr(d, "bake_T3_n3_chi32"), rr(d, "bake_T3_n7_chi16_warm_lr0.0003")
    return f"""
<p>Before scaling up we tried a range of set-ups on small runs. Three findings shaped everything after.</p>
<p><b>Initialisation decides whether text trees learn at all.</b> Without the constant channel, deep multilinear trees barely move. With it,
starting every node near a "copy" map (pass the constant through, plus small noise) makes training stable at high learning rates. Over a full
run the exact initialisation matters little.</p>
<p><b>Predicting conditionals beats modelling the joint.</b> The joint least-squares density formulation (the network outputs a score
q(x<sub>1</sub>…x<sub>n</sub>) for a whole string, trained to minimise ∫q² − 2E[q]) works on 4-byte windows (integrated squared error
{f3(j3['final']['val'].get('ise_rel')) if j3 else '–'} of ‖p‖²) but fails on 8-byte windows (≈{f2(j7['final']['val'].get('ise_rel')) if j7 else '–'}
even when warm-started). This is expected in hindsight: the loss weights each string by its probability, so for high-entropy data almost
all of the signal goes to a few very common strings. That is the usual reason density models are trained by likelihood instead.</p>
<p><b>Most ways of adding capacity to a tree did nothing.</b> We tried constant channels on internal bonds, one-hot leaves, wider low levels,
4× longer training, 4× bigger batches, shorter and longer contexts, and an exact alternating-least-squares fit (which matched SGD, so
SGD was not the bottleneck). The changes that worked were structural: the most recent byte next to the root (under squared loss),
sharing one core across positions with a prediction at every position, and more width. Then, when we switched to log-loss, every text model improved
substantially.</p>
"""


def TAB_BAKE(d):
    R = lambda n: rr(d, n)
    rows = ["Initialisation (balanced tree χ=32, 16 bytes, 10k steps; squared loss)"]
    for v, lab in (("const", "constant channel, random cores"), ("copy1", "copy init, noise ×1"), ("copy01", "copy init, noise ×0.1")):
        b = best_of(d, [f"pilot_text_{v}_lr{lr}" for lr in LRS], "brier")
        if b:
            rows.append([lab, "–", f3(tv(b, "brier", "val")), pct(tv(b, "acc", "val"))])
    rows.append("Joint density vs conditional (χ=16/32, 20k steps; squared loss)")
    for n in (3, 7):
        for chi in (16, 32):
            t1, t3 = R(f"bake_T1_n{n}_chi{chi}"), R(f"bake_T3_n{n}_chi{chi}")
            if t1:
                rows.append([f"{n + 1}-byte window, χ={chi}: conditional", "–", f3(tv(t1, "brier", "val")), pct(tv(t1, "acc", "val"))])
            if t3:
                rows.append([f"{n + 1}-byte window, χ={chi}: joint density", "–", f3(tv(t3, "brier", "val")), pct(tv(t3, "acc", "val"))])
    rows.append("Extra capacity for 8-byte trees (10k steps; squared loss)")
    for nm, lab in (("ex_n8_base", "embedding leaves (reference)"), ("ex_n8_ci", "+ constant channel on internal bonds"),
                    ("ex_n8_oh", "one-hot leaves"), ("ex_n8_oh_ci", "one-hot + internal constants"),
                    ("ex_n8_oh_ci_wide", "one-hot + internal constants, wider (48)")):
        b = best_of(d, [f"{nm}_lr{lr}" for lr in LRS], "brier")
        if b:
            rows.append([lab, k(b["n_params"]), f3(tv(b, "brier", "val")), pct(tv(b, "acc", "val"))])
    rows.append("Training budget and fitting method (8- and 4-byte trees; squared loss)")
    for nm, lab in (("ex_n8_base_lr0.003", "8 bytes χ=32, 10k steps"), ("ex2_n8_chi32_160k", "8 bytes χ=32, 160k steps"),
                    ("ex2_n8_chi32_B1024", "8 bytes χ=32, batch 1024"), ("ex2_n8_chi40", "8 bytes χ=40"),
                    ("sgd_n4_onehot_chi32_lr0.003", "4 bytes one-hot χ=32, SGD (10M bytes)"),
                    ("als_n4_onehot_chi32_T10240k_kappa1", "4 bytes one-hot χ=32, exact ALS (same data)")):
        b = R(nm)
        if b:
            rows.append([lab, k(b.get("n_params")), f3(tv(b, "brier", "val")), pct(tv(b, "acc", "val"))])
    return table(["Configuration", "params", "val Brier", "val acc"], rows)


def CAP_BAKE(d):
    return "Validation Brier score (lower is better; always predicting byte frequencies scores 0.927). Best learning rate per row."


# ------------------------------------------------------------------ §4 capability
def CAPABILITY(d):
    K = key_runs(d)
    ctx = [(n, rr(d, f"txt_mps_chi128_n{n}_lr0.001_ce"), rr(d, f"tb_tf_d128_L2_n{n}_lr0.003_ce")) for n in (8, 32, 64)]
    ctx_txt = ""
    if all(c[1] for c in ctx):
        ctx_txt = ("<p><b>Context length.</b> With 8, 16, 32 and 64 bytes of context the χ=128 chain scores " +
                   ", ".join(f2(tv(r)) for r in [ctx[0][1], K["m128"], ctx[1][1], ctx[2][1]]) +
                   " bits/byte" + (", and the two-layer transformer " + ", ".join(f2(tv(r)) for r in [ctx[0][2], K["tf"], ctx[1][2], ctx[2][2]] if r) if all(c[2] for c in ctx) else "") +
                   ". The chain stays ahead of the same-size transformer at every length we tried, but the gap narrows as the context "
                   "grows, as expected for a recurrence whose memory decays exponentially (Shen 2019).</p>")
    tf_txt = ""
    if K["tf4"] or K["tf160"]:
        tf_txt = ("<p><b>How strong is the transformer baseline?</b> Not very: our main transformer has 2 layers and width 128, and it was "
                  "still improving at 40k steps. " +
                  (f"Training it 4× longer gives {f2(tv(K['tf160']))} bits/byte; " if K["tf160"] else "") +
                  (f"a 4-layer, width-256 model ({k(K['tf4']['n_params'])} params) gives {f2(tv(K['tf4']))}. " if K["tf4"] else "") +
                  "So the fair statement is that the chain matches or beats the small neural baselines we trained at this context length "
                  "and budget, not that it rivals transformers in general.</p>")
    return f"""
<p><b>Text.</b> The chart compares every model family at its best learning rate. Toggle the loss to see the squared-loss version of
the same comparison. Under log-loss the shared-core chain improves steadily with width (χ=32 → 256: {f2(tv(K['m32']))}, {f2(tv(K['m64']))},
{f2(tv(K['m128']))}, {f2(tv(K['m256']))} bits/byte), crossing the 8-gram between χ=64 and χ=128. Trees with a separate tensor per node do
better at matched width (the χ=64 chain tree, {f2(tv(K['ch64']))}, beats the χ=64 shared chain) but cost 30× the parameters and stop improving. Balanced and chain-shaped trees end up close to each other
({f2(tv(K['bal64']))} and {f2(tv(K['ch64']))} at χ=64), both near the 8-gram.</p>
{tf_txt}{ctx_txt}
<p><b>Images.</b> The best tensor-network variants sit between the MLP and the CNN on MNIST, and slightly below the MLP on Fashion-MNIST.
Accuracy saturates at χ≈16; unshared trees with 10× the parameters do no better.</p>
"""


def CAP_CAP_TEXT(d):
    return ("Test set (100k byte positions). n-gram \"parameters\" are stored counts. FLOPs per prediction count multiply-adds of one "
            "forward pass for the last position. \"Targets seen\" counts every trained prediction: the chain and the transformer train on "
            "all 16 positions of a window, the trees on one.")


def CAP_CAP_IMG(d):
    return "Test error (10k images), log scale. Dashed hollow: the same log-loss trees trained for 4k instead of 20k steps."


def TAB_CAP(d):
    R = lambda n: rr(d, n)
    rows = ["Tensor networks, log-loss"]
    for c, n in MPS.items():
        r = R(n)
        if r:
            rows.append([f"Shared-core chain χ={c}", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    for c in (16, 32, 64):
        r = R(f"txt_chain_chi{c}_lr0.003_ce")
        if r:
            rows.append([f"Chain tree χ={c}", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    for c in (16, 32, 64):
        r = R(f"txt_chi{c}_lr0.003_ce")
        if r:
            rows.append([f"Balanced tree χ={c}", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    rows.append("Tensor networks, other losses")
    for n, lab in (("txt_mps_chi128", "Shared-core chain χ=128, squared loss on raw outputs"),
                   ("ex2_mps_chi256", "Shared-core chain χ=256, squared loss on raw outputs")):
        r = R(n)
        if r:
            rows.append([lab, k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    r = best_of(d, [f"txt_mps_chi128_lr{lr}_brier_sm" for lr in ("0.001", "0.003")])
    if r:
        rows.append(["Shared-core chain χ=128, squared loss on softmax outputs", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    rows.append("Baselines")
    for K_ in (4, 5, 6, 7, 8):
        r = R(f"ngram_K{K_}")
        if r:
            rows.append([f"{K_}-gram, all 147M bytes", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    r = R("ngram_T10240k_K8")
    if r:
        rows.append(["8-gram, first 10M bytes (≈ data seen by the chain)", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    for h in (1024, 4096):
        r = best_of(d, [f"tb_mlp_h{h}_lr{lr}_ce" for lr in LRS])
        if r:
            rows.append([f"MLP, hidden {h}", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    for dd in (64, 128):
        r = best_of(d, [f"tb_tf_d{dd}_L2_lr{lr}_ce" for lr in LRS])
        if r:
            rows.append([f"Transformer, 2 layers, width {dd}", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    r = R("tb_tf_d128_L2_lr0.003_160k_ce")
    if r:
        rows.append(["Transformer, 2 layers, width 128, 160k steps", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    r = best_of(d, [f"tb_tf_d256_L4_lr{lr}_ce" for lr in ("0.001", "0.0003")])
    if r:
        rows.append(["Transformer, 4 layers, width 256", k(r["n_params"]), f2(tv(r)), f3(tv(r, "brier")), pct(tv(r, "acc"))])
    t = table(["Text model (16-byte context)", "params", "bits/byte", "Brier", "accuracy"], rows)
    cal = d.get("calib") or {}
    rows = []
    for ds, nm in (("mnist", "MNIST"), ("fashion", "Fashion-MNIST")):
        rows.append(nm)
        def add(lab, r, cn=None):
            if r:
                c = cal.get(cn or r.get("name", ""), {})
                rows.append([lab, k(r["n_params"]), pct(tv(r, "acc"), 2), f2(c.get("test_bits_T")) if c else "–"])
        for c in (8, 16, 32):
            n = f"img_{ds}_sh_chi{c}_lr0.003"
            if R(n):
                add(f"Shared tree χ={c}, squared loss", R(n), "")
        for c in (8, 16, 32, 64):
            names = [f"img_{ds}_sh_chi{c}_lr{lr}_ce" for lr in LRS]
            r = best_of(d, names, "acc")
            if r:
                add(f"Shared tree χ={c}, log-loss", r, [n for n in names if R(n) is r][0])
        for c in (16, 32):
            n = f"img_{ds}_sh_chi{c}_lr0.003_4k_ce"
            add(f"Shared tree χ={c}, log-loss, 4k steps", R(n), n)
        n = f"img_{ds}_un_chi32_lr0.003_ce"
        add("Unshared tree χ=32, log-loss", R(n), n)
        for lab, pre in (("Linear", "linear"), ("MLP, hidden 2048", "mlp_h2048"), ("CNN, 32/64 channels", "cnn_c32")):
            names = [f"ib_{ds}_{pre}_lr{lr}_ce" for lr in LRS]
            r = best_of(d, names, "acc")
            if r:
                nm_ = [n for n in names if R(n) is r][0]
                add(lab, r, nm_)
    return t + "<div style='height:1rem'></div>" + table(["Image model", "params", "test accuracy", "test bits/image (temp.-scaled)"], rows)


def CAP_TAB_CAP(d):
    return ("Image log-loss is after fitting one temperature per model on validation; without it the long-trained log-loss trees score "
            "5–17 bits per image on Fashion-MNIST because of a few wildly overconfident mistakes.")


# ------------------------------------------------------------------ §5 structure
def STRUCTURE(d):
    K = key_runs(d)
    s128, s64 = struct(d, MPS[128]), struct(d, MPS[64])
    sb, sm = struct(d, "txt_chi32_lr0.003_ce"), struct(d, "img_mnist_sh_chi32_lr0.003")
    sf = struct(d, "img_fashion_sh_chi32_lr0.003")
    pieces = ["""<p><b>How we measure it.</b> For every bond (an edge of the tree, or the state between two bytes in the chain) we ask how many
directions of the χ-dimensional state the model actually needs. The test: project the state onto its k most important directions at
every bond at once and measure held-out loss. The directions come from the singular values of G<sup>1/2</sup>E<sup>1/2</sup>, where G is
the second moment of the state and E that of the derivative of the output with respect to the state. This is balanced truncation from
control theory (Moore 1981), also used for weighted automata (Balle et al.); it does not depend on the arbitrary choice of basis inside
the network. The spectra themselves treat the two sides of a bond as independent, so we use them only to choose directions and judge
the result by the truncated model's real loss.</p>"""]
    if s128:
        t64 = trunc_at(s128, 64)
        pe = s128.get("pca_eff_rank") or []
        pieces.append(f"<p><b>The shared chain uses nearly all of its width.</b> Cutting every state of the χ=128 chain to 96 directions "
                      f"costs {f2(trunc_at(s128, 96) - s128['full']['bpb'])} bits/byte, and cutting to 64 costs {f2(t64 - s128['full']['bpb'])}, "
                      f"leaving it far worse than a model trained at χ=64 from the start ({f2(tv(K['m64'], split='val'))}). The same pattern holds "
                      "at every width: each chain needs nearly all of its χ. Its states also spread out" +
                      (f": after a few bytes they occupy about {pe[-1]:.0f} of 128 dimensions (PCA effective rank)" if pe else "") +
                      ". So the information is distributed across the whole state rather than packed into a few important directions, and "
                      "that is why width keeps paying.</p>")
    if sb:
        lv = {int(L): v for L, v in (sb.get("trunc_level") or {}).items()}
        g = lambda L, kk: next((t["bpb"] for t in lv.get(L, []) if t["k"] == kk), None)
        pieces.append("<p><b>Text trees need width at every level.</b> In the balanced χ=32 tree, truncating any single level to 16 of 32 "
                      f"directions costs at least {f2(min(g(L, 16) for L in lv) - sb['full']['bpb'])} bits/byte, and the leaf bonds (the "
                      f"byte embeddings) are the most sensitive ({f2(g(0, 16) - sb['full']['bpb'])} bits). There is no cheap level to compress.</p>")
    sc = struct(d, "txt_chain_chi32_lr0.003_ce")
    if sc:
        lv = {int(L): v for L, v in (sc.get("trunc_level") or {}).items()}
        g = lambda L, kk: next((t["bpb"] for t in lv.get(L, []) if t["k"] == kk), None)
        old = max(g(L, 4) for L in range(1, 9)) - sc["full"]["bpb"]
        pieces.append("<p><b>But old context compresses well.</b> The chain tree makes the age of the information explicit: the bond at "
                      "height h carries a summary of the oldest h+1 bytes. Cutting any one of the bonds that summarise the 9 oldest bytes to just "
                      f"4 directions costs at most {f2(old)} bits/byte; cutting the bond just below the root, which carries 15 of the 16 bytes "
                      f"including all the recent ones, costs {f2(g(14, 4) - sc['full']['bpb'])}. What the model needs from distant bytes is "
                      "low-dimensional; what it needs from recent bytes is not.</p>")
    if sm and sf:
        pieces.append(f"<p><b>Image trees need about half to three quarters of their width.</b> Cutting every bond of the χ=32 MNIST tree to 16 directions moves "
                      f"val Brier from {f3(sm['full']['brier'])} to {f3(trunc_at(sm, 16, 'brier'))} (8 directions: {f3(trunc_at(sm, 8, 'brier'))}). "
                      f"For Fashion-MNIST, cutting to 16 even <i>improves</i> it ({f3(sf['full']['brier'])} → {f3(trunc_at(sf, 16, 'brier'))}): the "
                      "model has overfitted and truncation acts as a regulariser. Unlike text, the leaf bonds need the fewest directions (a patch "
                      "is described by a few numbers) and the effective rank grows toward the root. This matches the literature's finding that "
                      "these datasets have little long-range correlation, and our finding that accuracy saturates at χ≈16.</p>")
    rt = (d.get("rank_time") or {})
    if rt.get("txt_chi32_lr0.003_ce") and rt.get("txt_init_random_ce"):
        pieces.append("<p><b>Over training, rank first collapses and then grows.</b> From the copy initialisation the effective rank of every "
                      "bond drops to about 1.5 within 50 steps (the model first learns one dominant direction) and then grows steadily; from a "
                      "random initialisation it stays at its random value for about 150 steps, collapses, and then grows. This step-by-step growth "
                      "is what theory predicts for gradient descent on tree tensor factorisations (Razin, Maman &amp; Cohen 2022), though that "
                      "theory assumes small initialisation. We saved few intermediate checkpoints, so the middle of training is coarsely sampled.</p>")
    return "".join(pieces)


def CAP_TRUNC(d):
    return ("Held-out loss after projecting bonds onto their top-k directions (black: all bonds; coloured: only the bonds at one height of the "
            "tree). Hollow circles: separately trained models whose bond dimension equals k.")


def CAP_TREEVIEW(d):
    return ("Each edge's colour and width show its centred effective rank, exp(entropy) of the normalised squared spectrum after removing "
            "the mean state. Hover an edge for numbers. The red dot is the output.")


# ------------------------------------------------------------------ §6 where
def WHERE(d):
    s128 = struct(d, MPS[128])
    ab = (s128 or {}).get("ablation_bpb") or []
    mi = d.get("mi") or []
    back = lambda kk: ab[len(ab) - kk] if len(ab) >= kk else None
    return f"""
<p><b>Which context bytes matter?</b> We replace one context byte's leaf state with its average and measure the extra bits. For the
χ=128 chain the cost falls steeply with distance: {f2(back(1))} bits for the last byte, {f2(back(2))} for the one before, {f2(back(4))}
four back, {f3(back(8))} eight back and {f3(back(16))} sixteen back. For comparison, the data's mutual information between a byte and the byte
k positions earlier is {f2(mi[0]) if mi else '–'}, {f2(mi[1]) if len(mi) > 1 else '–'}, {f2(mi[3]) if len(mi) > 3 else '–'},
{f3(mi[7]) if len(mi) > 7 else '–'} and {f3(mi[15]) if len(mi) > 15 else '–'} bits at the same distances. The two are not the same quantity
(one is conditional on the rest of the context, the other is not), but the model's reliance falls about as fast as the data's dependence out to
roughly 12 bytes, and faster beyond: at 16 bytes back the model uses less than a quarter of what the marginal dependence would allow. That is
the signature of a recurrence whose memory decays exponentially while the data's correlations decay as a power law.</p>
<p><b>Images.</b> The patches that matter are central and follow the strokes and outlines; borders do not matter.</p>
"""


def CAP_POS(d):
    return ("Left: extra bits per byte when one context byte is replaced by its average leaf state (log scale). Middle: plug-in mutual "
            "information between bytes k apart in the training text. Right: how many directions each state occupies: PCA effective rank of "
            "the chain's state after each byte, and the centred effective rank of the balanced tree's leaf bonds.")


def CAP_HEAT(d):
    return "Increase in val Brier when one 4×4 patch is replaced by its average (squared-loss χ=32 trees)."


def CAP_EMB(d):
    return ("Each symbol's leaf state for the most recent byte, projected on the top two basis-free directions of that bond "
            "(balanced-truncation coordinates). Colours mark character classes the model was never told about.")


def CAP_RANKTIME(d):
    return ("Checkpoints at steps 0, 50, 100, 150, 250 and the end of training (step 0 plotted at 10). Right panel: val Brier score "
            "(computed from softmax probabilities for log-loss runs).")


# ------------------------------------------------------------------ §7 ablations
def ABLATIONS(d):
    return """
<p>Under log-loss, tree shape barely matters for text at χ=32: balanced, recency and chain trees all score 1.27 bits/byte (under squared
loss the chain had been best). Randomly permuting the byte positions costs a little. For images, a raster-order tree is as good as the 2-D
Z-order tree; only a random patch order hurts, and only on MNIST. Sharing one tensor per level is free for the image tree but costs a lot in
the text tree, because text trees need different tensors at different positions unless the model is turned into a recurrence that predicts
at every step.</p>
"""


def TAB_ABL(d):
    R = lambda n: rr(d, n)
    rows = ["Text, log-loss, χ=32 (bits/byte)"]
    for n, lab in (("txt_chi32_lr0.003_ce", "Balanced tree, natural order (reference)"), ("txt_topo_perm_ce", "Balanced tree, fixed random byte order"),
                   ("txt_topo_recency_ce", "Recency tree (blocks of 1, 1, 2, 4, 8 bytes back)"), ("txt_chain_chi32_lr0.003_ce", "Chain tree (most recent byte at the root)"),
                   ("txt_shared_ce", "Balanced tree, one tensor per level"), ("txt_init_random_ce", "Balanced tree, random init instead of copy init")):
        r = R(n)
        if r:
            rows.append([lab, k(r["n_params"]), f2(tv(r)), pct(tv(r, "acc"))])
    rows.append("Images, log-loss, χ=16 (test accuracy)")
    for ds, nm in (("mnist", "MNIST"), ("fashion", "Fashion")):
        for n, lab in ((f"img_{ds}_sh_chi16_lr0.003_ce", "2-D Z-order tree"), (f"img_{ds}_topo_raster_ce", "raster-order tree"),
                       (f"img_{ds}_topo_perm_ce", "random patch order")):
            r = R(n)
            if r:
                rows.append([f"{nm}: {lab}", k(r["n_params"]), "–", pct(tv(r, "acc"), 2)])
    return table(["Variant", "params", "bits/byte", "accuracy"], rows)


def CAP_ABL(d):
    return "Test set. The pixel-leaf MNIST variant (1024 leaves) diverged under log-loss and is omitted."


# ------------------------------------------------------------------ §8 literature
def LIT(d):
    p = os.path.join(HERE, "literature.html")
    return open(p).read() if os.path.exists(p) else "<p><i>(literature review pending)</i></p>"


# ------------------------------------------------------------------ §9 limitations
LIMITS = """
<ul>
<li><b>Fixed budgets.</b> Most runs stop at 40k steps (text) or 20k (images) and the larger text models were still improving. The rankings
might shift with longer training, though the gaps between families are large.</li>
<li><b>Short context.</b> Text models see 16 bytes, the regime where a linear recurrence is least disadvantaged. The context-length runs are a
first look, not a scaling study.</li>
<li><b>Baselines are small.</b> Two- and four-layer transformers without regularisation; Witten–Bell rather than Kneser–Ney n-grams
(typically a few hundredths of a bit better); no LSTM baseline.</li>
<li><b>Bond spectra assume independent sides.</b> They are used only to pick truncation directions; the conclusions rest on the truncated
models' held-out loss. A learned (data-fitted) projector could keep more information per direction than balanced truncation does.</li>
<li><b>One dataset per modality.</b> TinyStories is simple, repetitive English; MNIST and Fashion-MNIST are easy. The bias and capacity
conclusions may not carry over to harder data.</li>
<li><b>Next steps</b> suggested by the results and the literature: scan χ against context length; add depth (two stacked chains); try
complex-valued or Born-rule readouts; initialise the chain spectrally from data; regularise image trees (dropout, rank constraints).</li>
</ul>
"""
