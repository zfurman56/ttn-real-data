"""Train one configuration and write results/<name>/result.json (+ params).

Usage: python train.py '<json cfg>'   (see run_sweeps.py for configs)

Every model is trained with the squared loss 0.5*||f(x) - onehot(y)||^2
(T3 joint density: ||q||^2 - 2 E_data q), Adam + warmup/cosine, grad-norm clip 1.

Report-3 extensions (all opt-in; a cfg without these keys runs exactly as before, and they are NOT added to DEFAULTS so
saved cfgs of old-style runs are unchanged):
  opt="gd"            gradient-flow-like plain gradient descent: constant lr, no warmup, no cosine, no momentum, no clipping
                      (cfg "clip": c > 0 adds global-norm clipping at c).
  fixed_windows=N     draw N training windows (text) / images once (seed cfg "fw_seed", default 1000 + seed) and sample
                      minibatches (with replacement) only from them; batch >= N -> every step uses all N (true full-batch GD).
                      The chosen positions are saved to results/<name>/fixed_windows.npz.
  ckpt_every=K        also save checkpoints every K steps (rounded to the 50-step chunk grid), in addition to the log grid of
                      "ckpts" if that is set; every checkpoint is also an evaluation point.
  ckpt_dense=[K, T]   extra uniform checkpoints every K steps up to step T (dense coverage of the early escapes).
  corpus=name         text from data/corpora/<name>.npz (arrays 'train', 'val' [, 'test'] of byte ids in the vocabulary of
                      data.load_text(), plus optional 'meta' json) instead of TinyStories. Without 'test', test = val.
  balance_affine=True small_balanced init also uses the affine input-leg gauge (embedding translation), so the translation
                      charge D_c starts at 0 too (default False = the linear input-leg gauge used in report 2).
  log_charge=True     (mpslm) record the relative drift of the conserved charges (state bond, input leg) at every eval point,
                      curve[i]["charge_rel"] = [state, input], ||D(t) - D(0)||_F / (||G_out||_F + ||G_in||_F).
  init_rank=r         rank-r init on a fixed-Tucker-rank stratum (lowrank_init; cfg "init_rank_mode" aligned / independent),
                      re-imposed exactly after small_balanced balancing (reproject_lowrank); for the stratum-invariance test.
  emb_row_scale={"S": 0.1, ...}  (mpslm) init steering: multiply the embedding rows of the given bytes by the factors at init.
                      emb_row_scale_at="pre" (default): before small_balanced balancing (the balanced init keeps charge 0; the
                      balancing gauge e -> e T + c is common to all rows, so the scaled row's offset from the translation c stays
                      scaled); "post": after balancing (the charge D_in then changes by (s^2 - 1) e_x e_x^T; charge drift is
                      measured from the steered init).
  model="mpslm_untied"  untied MPS LM (models.mpslm_untied_apply): per-position A[t], B[t], emb[t]; init = the tied init
                      replicated per position; small_balanced = tied balancing of copy 0, replicate, then the per-bond min-norm point
                      (gauge.min_norm_chain_untied); log_charge records one drift per state bond and per input leg
                      (chain_untied_charges); init_rank: every state bond rank r, aligned.
  init_params=path    start from a saved parameter file (leaf order of ckpt_*.npz), applied after the init / balancing.
  start_step=S        (with init_params) begin at step S: the data-key sequence is replayed, so the batches after S are exactly
                      those of a run started at 0 (intervention twins: same file unmodified vs modified). Charge drift is then
                      measured from the provided parameters.
  resume=True         save results/<name>/partial.json at every checkpoint and, if it exists, continue from the last checkpoint
                      (same batch sequence; charge drift still measured from the step-0 init).
  teacher=path        (text, mpslm students) student-teacher data (report3/stuteach.py): every training batch is a FRESH sample
                      of 16+1-byte windows from the tied MPS LM in that parameter file (leaf order of ckpt_*.npz), i.e. infinite
                      data; models.mpslm_sample, first byte from the TinyStories train unigram. Drawn with the step's data key,
                      so the stream is replayed exactly by the key chain (resume / start_step). cfg "teacher_temp" (default 1)
                      divides the teacher's logits; cfg "teacher_markov": m makes every conditional use only the last m bytes
                      (models.mpslm_sample_markov: a controlled-memory teacher). Eval sets are fixed-key teacher samples (val / test keys 10^6 + 1 / 2).
  teacher_classes=path  (with teacher) npz 'map' [V]: byte -> class id; the student trains on the class sequences of the teacher's
                      byte samples (vocabulary = classes; report3/ladder.py Phase L5).
  enum_dist=path      explicit law of (n+1)-symbol windows (npz P [V^(n+1)], V): minibatches are exact samples of it; with
                      exact_gd=True every step uses the exact population gradient instead (report3/ladder.py Phase L7).
  x64=True            train in float64 (CPU single-thread: 2.4x slower at chi=16, batch 256; on the A10 GPU float64
                      throughput is ~1/32 of float32, so use it only for small CPU tests such as the stratum-invariance runs).
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import baselines as BL
import data as D
import gauge as GA
import models as M

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

DEFAULTS = dict(task="text", model="ttn", form="cond", chi=16, n=16, topo="balanced", shared=False,
                leaf="patch", init_scale=1.0, lr=3e-3, steps=20000, batch=256, seed=0, warmup=0.02,
                d=64, h=256, const=False, copy=False, layers=2, c1=16, c2=32, n_train=None, n_eval_curve=20000,
                n_eval=100000, save_params=True, ckpts=0, dataset="mnist", adam_eps=1e-8, opt="adam", init="default")


# --------------------------------------------------------------------------- tasks
CORPORA = os.path.join(D.ROOT, "corpora")


def load_corpus(name):
    """Intervention corpus data/corpora/<name>.npz: 'train', 'val' (and optionally 'test') byte-id arrays in the vocabulary of
    data.load_text(), plus optional 'meta' (json string). Returns (arrs, meta) like data.load_text(); meta["corpus"] = its meta."""
    z = np.load(os.path.join(CORPORA, f"{name}.npz"), allow_pickle=False)
    with open(os.path.join(D.ROOT, "tinystories", "vocab.json")) as f:
        meta = json.load(f)
    V = len(meta["vocab"])
    arrs = {k: np.asarray(z[k]) for k in ("train", "val")}
    arrs["test"] = np.asarray(z["test"]) if "test" in z.files else arrs["val"]
    for k, a in arrs.items():
        assert a.ndim == 1 and np.issubdtype(a.dtype, np.integer) and a.min() >= 0 and a.max() < V, (name, k, a.dtype)
        arrs[k] = a.astype(np.uint8) if V <= 256 else a
    cm = {}
    if "meta" in z.files:
        m = z["meta"]
        m = m.item() if m.ndim == 0 else m
        m = m.decode() if isinstance(m, bytes) else str(m)
        cm = json.loads(m)
    meta = {**meta, "corpus": {"name": name, **cm}}
    return arrs, meta


def fixed_subset(cfg, size):
    """Indices of the fixed training subset (None if cfg has no fixed_windows)."""
    N = cfg.get("fixed_windows")
    if not N:
        return None
    rng = np.random.default_rng(cfg.get("fw_seed", 1000 + cfg["seed"]))
    return np.sort(rng.choice(size, min(int(N), size), replace=False))


def teacher_task(cfg):
    """cfg "teacher": fresh windows sampled from a fixed MPS LM teacher every step (see the module docstring)."""
    arrs, meta = D.load_text()
    V, n = len(meta["vocab"]), cfg["n"]
    z = np.load(cfg["teacher"])
    tp = {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(("A", "B", "emb", "h0"))}
    unigram = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
    x1l = jnp.asarray(np.where(unigram > 0, np.log(np.maximum(unigram, 1e-300)), -1e9), jnp.float32)
    temp = float(cfg.get("teacher_temp", 1.0))

    mk = cfg.get("teacher_markov")  # optional: conditionals use only the last mk bytes (models.mpslm_sample_markov)
    draw = (lambda k, B: M.mpslm_sample_markov(tp, k, B, n, x1l, int(mk), temp)) if mk else (lambda k, B: M.mpslm_sample(tp, k, B, n, x1l, temp))
    if cfg.get("teacher_classes"):  # optional (report3/ladder.py, Phase L5): npz 'map' [V] byte -> class id; the student is trained
        cmap_np = np.asarray(np.load(cfg["teacher_classes"])["map"], np.int64)  # on the class sequences of the teacher's byte samples
        cmap = jnp.asarray(cmap_np, jnp.int32)
        draw_b = draw
        draw = lambda k, B: cmap[draw_b(k, B)]
        V = int(cmap_np.max()) + 1
        unigram = np.bincount(cmap_np, weights=unigram, minlength=V)

    def sample(key, B):
        w = draw(key, B)
        return w[:, :n], w[:, n]

    def evset(split, count):
        w = jax.jit(lambda k: draw(k, count))(jax.random.PRNGKey(10 ** 6 + {"val": 1, "test": 2}[split]))
        w = np.asarray(w, np.int32)
        return w[:, :n], w[:, n]

    return dict(V=V, C=V, sample=sample, evset=evset, unigram=unigram, meta=meta, ctx_len=n)


def enum_task(cfg):
    """cfg "enum_dist" (report3/ladder.py, Phase L7): an explicit law of (n+1)-symbol windows, npz with P [V^(n+1)] (oldest symbol
    most significant) and V. Minibatches are exact samples from it (inverse CDF); with cfg "exact_gd" the step uses the exact
    population gradient instead (every window weighted by P; the sampled batch is drawn but unused, so the key chain is shared)."""
    z = np.load(cfg["enum_dist"])
    P, V, n = np.asarray(z["P"], np.float64), int(z["V"]), cfg["n"]
    P = P / P.sum()
    Xall = np.array(np.unravel_index(np.arange(V ** (n + 1)), (V,) * (n + 1))).T.astype(np.int32)
    cdf = jnp.asarray(np.cumsum(P), jnp.float32)
    Xj = jnp.asarray(Xall)

    def sample(key, B):
        w = Xj[jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(key, (B,))), Xall.shape[0] - 1)]
        return w[:, :n], w[:, n]

    def evset(split, count):
        w, y = jax.jit(lambda k: sample(k, count))(jax.random.PRNGKey(10 ** 6 + {"val": 1, "test": 2}[split]))
        return np.asarray(w, np.int32), np.asarray(y, np.int32)

    keep = P > 0
    pop = (jnp.asarray(Xall[keep, :n]), jnp.asarray(Xall[keep, 1:]), jnp.asarray(P[keep], jnp.float32))
    uni = np.bincount(Xall[:, -1], weights=P, minlength=V)
    return dict(V=V, C=V, sample=sample, evset=evset, unigram=uni, meta={}, ctx_len=n, pop=pop)


def text_task(cfg):
    if cfg.get("enum_dist"):
        return enum_task(cfg)
    if cfg.get("teacher"):
        return teacher_task(cfg)
    arrs, meta = load_corpus(cfg["corpus"]) if cfg.get("corpus") else D.load_text()
    V = len(meta["vocab"])
    n = cfg["n"]
    ctx_len = n + 1 if cfg["form"] == "joint" else n  # joint models the window incl. target
    train = arrs["train"] if cfg["n_train"] is None else arrs["train"][:cfg["n_train"]]
    tr = jnp.asarray(train)
    offs = jnp.arange(-n, 0)
    fixed = fixed_subset(cfg, train.shape[0] - n)

    if fixed is None:
        def sample(key, B):
            pos = jax.random.randint(key, (B,), n, tr.shape[0])
            return tr[pos[:, None] + offs], tr[pos]
    else:
        fpos = jnp.asarray(fixed + n)  # target positions of the fixed windows

        def sample(key, B):
            pos = fpos if B >= fpos.shape[0] else fpos[jax.random.randint(key, (B,), 0, fpos.shape[0])]
            return tr[pos[:, None] + offs], tr[pos]

    def evset(split, count):
        a = arrs[split]
        seed = 1 if split == "val" else 2  # (corpus without 'test': a second, different sample of val)
        pos = D.text_eval_positions(a, n, min(count, len(a) - n), seed=seed)
        x, y = D.text_windows(a, pos, n)
        return x.astype(np.int32), y.astype(np.int32)

    unigram = np.bincount(train, minlength=V) / len(train)
    out = dict(V=V, C=V, sample=sample, evset=evset, unigram=unigram, meta=meta, ctx_len=ctx_len)
    if fixed is not None:
        out["fixed_pos"] = fixed + n
    return out


def image_task(cfg):
    ds = D.load_images(cfg["dataset"])
    Xtr, ytr = ds["train"]
    if cfg["n_train"] is not None:
        Xtr, ytr = Xtr[:cfg["n_train"]], ytr[:cfg["n_train"]]
    fixed = fixed_subset(cfg, Xtr.shape[0])
    if fixed is not None:
        Xtr, ytr = Xtr[fixed], ytr[fixed]
    Xd, yd = jnp.asarray(Xtr), jnp.asarray(ytr)

    def sample(key, B):
        if fixed is not None and B >= Xd.shape[0]:
            return Xd, yd
        i = jax.random.randint(key, (B,), 0, Xd.shape[0])
        return Xd[i], yd[i]

    def evset(split, count):
        X, y = ds[split]
        return X[:count], y[:count]

    unigram = np.bincount(ytr, minlength=10) / len(ytr)
    out = dict(C=10, sample=sample, evset=evset, unigram=unigram)
    if fixed is not None:
        out["fixed_pos"] = fixed
    return out


def warm_start_joint(p, cfg, tree, key):
    """Initialise a 2m-leaf joint model as q4(x_1..m) * q4(x_m+1..2m) from a trained m-leaf
    joint model (same chi), plus small noise so the product is not a saddle."""
    src = json.load(open(os.path.join(RESULTS, cfg["warm_from"], "result.json")))
    z = np.load(os.path.join(RESULTS, cfg["warm_from"], "params.npz"))
    sp0, *_ = build_model({**DEFAULTS, **src["cfg"]}, text_task({**DEFAULTS, **src["cfg"]}), jax.random.PRNGKey(0))
    leaves, treedef = jax.tree_util.tree_flatten(sp0)
    sp = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)]) for i in range(len(leaves))])
    c_src = src["info"]["out_mult"]
    eps = cfg.get("warm_noise", 1e-2)
    ks = jax.random.split(key, len(p["cores"]))
    S = len(sp["cores"])  # source stages; source root is stage S-1 with shape (k, chi, chi, 1)
    new = []
    for s, W in enumerate(p["cores"]):
        noise = eps * jax.random.normal(ks[s], W.shape) * jnp.std(W)
        if s < S - 1:  # copy the source's lower stages for both halves
            Wsrc = sp["cores"][s]
            new.append(jnp.concatenate([Wsrc, Wsrc], 0) + noise)
        elif s == S - 1:  # source root -> channel 0 of each half's top state
            R = sp["cores"][s]
            Z = jnp.zeros(W.shape).at[..., 0].set(jnp.concatenate([R[..., 0], R[..., 0]], 0))
            new.append(Z + noise * jnp.std(R))
        else:  # new root: product of the two halves' channel 0
            new.append(jnp.zeros(W.shape).at[:, 0, 0, 0].set(1.0) + noise * 1e-2)
    p = {"emb": sp["emb"], "cores": new}
    return p, c_src ** 2


def collision_prob(k):
    """sum_x p_hat(x)^2 over k-grams of the train subset (cached)."""
    path = os.path.join(D.ROOT, "tinystories", f"collision_{k}.json")
    if os.path.exists(path):
        return json.load(open(path))["c"]
    arrs, meta = D.load_text()
    a = arrs["train"].astype(np.int64)
    V = len(meta["vocab"])
    code = np.zeros(len(a) - k + 1, np.int64)
    for i in range(k):
        code = code * V + a[i:len(a) - k + 1 + i]
    _, cnt = np.unique(code, return_counts=True)
    c = float(np.sum((cnt / cnt.sum()) ** 2))
    json.dump({"c": c}, open(path, "w"))
    return c


# --------------------------------------------------------------------------- image leaf features
def patch_features(X):
    P = D.patches(X, 4)  # [B, 64, 16] row-major
    f = jnp.concatenate([jnp.ones(P.shape[:2] + (1,)), P], -1)
    return f / jnp.linalg.norm(f, axis=-1, keepdims=True)


def pixel_features(X):
    x = X.reshape(X.shape[0], -1)
    return jnp.stack([jnp.cos(np.pi / 2 * x), jnp.sin(np.pi / 2 * x)], -1)  # [B, 1024, 2]


def image_tree(cfg, n_leaves, side):
    rng = np.random.default_rng(1234)
    if cfg["topo"] == "morton":
        return M.balanced_tree(n_leaves, D.morton_order(side))
    if cfg["topo"] == "raster":
        return M.balanced_tree(n_leaves)
    if cfg["topo"] == "perm":
        return M.balanced_tree(n_leaves, rng.permutation(n_leaves))
    raise ValueError(cfg["topo"])


def text_tree(cfg, n):
    rng = np.random.default_rng(1234)
    t = cfg["topo"]
    if t == "balanced":
        return M.balanced_tree(n)
    if t == "perm":
        return M.balanced_tree(n, rng.permutation(n))
    if t == "chain":
        return M.chain_tree(n)
    if t == "recency":
        return M.recency_tree(n)
    raise ValueError(t)


def out_kind(cfg):
    """How to read model outputs: 'ce' = logits (softmax), 'mse' = raw probability estimates."""
    return "ce" if cfg.get("loss", "mse") in ("ce", "brier_sm") else "mse"


# --------------------------------------------------------------------------- models
def build_model(cfg, task, key):
    """Returns params, loss(params, x, y), predict(params, x) -> [B, C], info dict."""
    C = task["C"]
    if cfg.get("loss", "mse") == "ce":  # softmax cross-entropy on the same outputs (CE addendum)
        sq = lambda f, y: -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(f, -1), y[:, None], 1))
    elif cfg.get("loss") == "brier_sm":  # squared loss on softmax probabilities (outputs are logits)
        sq = lambda f, y: 0.5 * jnp.mean(jnp.sum((jax.nn.softmax(f, -1) - jax.nn.one_hot(y, C)) ** 2, -1))
    else:
        sq = lambda f, y: 0.5 * jnp.mean(jnp.sum((f - jax.nn.one_hot(y, C)) ** 2, -1))
    m = cfg["model"]
    info = {}

    if cfg["task"] == "text" and m == "ttn":
        n = task["ctx_len"]
        tree = text_tree(cfg, n)
        V = task["V"]
        if cfg["form"] == "cond":
            p = M.init_ttn(key, tree, cfg["chi"], C, leaf="embed", vocab=V, shared=cfg["shared"],
                           init_scale=cfg["init_scale"], const=cfg["const"], copy=cfg["copy"])
            f = lambda p, x: M.ttn_apply(p, x, tree, "embed", cfg["const"])
            loss = lambda p, x, y: sq(f(p, x), y)
            predict = f
        else:  # joint least-squares density over (ctx, y); y is the last leaf
            p = M.init_ttn(key, tree, cfg["chi"], 1, leaf="embed", vocab=V, shared=cfg["shared"],
                           init_scale=cfg["init_scale"], out_scale=cfg.get("out_scale", 1.0),
                           const=cfg["const"], copy=cfg["copy"])
            def leafmat(p):  # [V, chi]: leaf state of every symbol
                E = p["emb"]
                return jnp.concatenate([jnp.ones((V, 1)), E], 1) if cfg["const"] else E
            # fixed output multiplier c so that ||q||^2 = 0.1 * ||p_hat||^2 at init (sum_x p_hat(x)^2 is
            # the empirical (n)-gram collision probability); Adam then works at O(1) parameter scale
            Lm0 = leafmat(p)
            c = float(np.sqrt(cfg.get("joint_init", 0.1) * collision_prob(n) / float(M.gram_norm_sq(p, tree, Lm0.T @ Lm0))))
            if cfg.get("warm_from"):
                p, c = warm_start_joint(p, cfg, tree, key)
            info["out_mult"] = c
            info["collision_prob"] = cp = collision_prob(n)
            q = lambda p, xy: c * M.ttn_apply(p, xy, tree, "embed", cfg["const"])[:, 0]
            def loss(p, x, y):
                xy = jnp.concatenate([x, y[:, None]], 1)
                Lm = leafmat(p)
                # normalised by ||p_hat||^2: loss = ISE/||p_hat||^2 - 1 (O(1) for every window size)
                return (0.5 * c ** 2 * M.gram_norm_sq(p, tree, Lm.T @ Lm) - jnp.mean(q(p, xy))) / cp
            last = int(np.where(tree.leaf_order == n - 1)[0][0])
            def predict(p, x):  # q(ctx, y) for every y: q is linear in the last leaf state
                H = M.leaf_states(p, jnp.concatenate([x, x[:, :1]], 1), tree, "embed", cfg["const"])
                g = jax.grad(lambda h: jnp.sum(M.contract(p, H.at[:, last].set(h), tree)))(H[:, last])
                return c * g @ leafmat(p).T  # [B, V] unnormalised joint scores q(ctx, y)
            info["leafmat"] = True
            p_leafmat = leafmat
        info["n_nodes"] = len(tree.nodes)
        info["flops"] = int(sum(2 * cfg["chi"] ** 2 * (C if s == len(tree.stages) - 1 else cfg["chi"]) * len(idx)
                                for s, idx in enumerate(tree.stages)))
        info["tree"] = {"nodes": [list(map(int, nd)) for nd in tree.nodes], "leaf_order": tree.leaf_order.tolist()}
        info.pop("leafmat", None)
        return p, loss, predict, info, tree

    if cfg["task"] == "text" and m == "mpslm":
        n, V = cfg["n"], task["V"]
        p = M.init_mpslm(key, V, cfg["chi"], cfg["d"], init_scale=cfg["init_scale"], copy=cfg["copy"])
        # train on every position of the window (targets = next bytes); predict after the full context
        loss = lambda p, x, y: sq(M.mpslm_apply(p, x).reshape(-1, V),
                                  jnp.concatenate([x[:, 1:], y[:, None]], 1).reshape(-1))
        info["flops"] = int(n * 2 * (cfg["chi"] ** 2 * cfg["d"] + cfg["chi"] * V))
        info["targets_per_example"] = n
        return p, loss, (lambda p, x: M.mpslm_apply(p, x, all_positions=False)), info, None

    if cfg["task"] == "text" and m == "mpslm_untied":  # report 3: per-position A[t], B[t], emb[t] (init = tied init replicated)
        n, V = cfg["n"], task["V"]
        p = M.untie_mpslm(M.init_mpslm(key, V, cfg["chi"], cfg["d"], init_scale=cfg["init_scale"], copy=cfg["copy"]), n)
        loss = lambda p, x, y: sq(M.mpslm_untied_apply(p, x).reshape(-1, V),
                                  jnp.concatenate([x[:, 1:], y[:, None]], 1).reshape(-1))
        info["flops"] = int(n * 2 * (cfg["chi"] ** 2 * cfg["d"] + cfg["chi"] * V))
        info["targets_per_example"] = n
        return p, loss, (lambda p, x: M.mpslm_untied_apply(p, x, all_positions=False)), info, None

    if cfg["task"] == "text" and m == "lttn":
        n, V = cfg["n"], task["V"]
        L = int(np.log2(n))
        dims = cfg.get("dims") or [cfg["chi"]] * L
        if cfg["leaf"] == "onehot":
            dims = [V + 1] + list(dims[1:])
        ci = cfg.get("const_internal", False)
        p = M.init_lttn(key, n, V, C, dims, leaf=cfg["leaf"], const_internal=ci, copy=cfg["copy"],
                        init_scale=cfg["init_scale"], shared=cfg["shared"])
        f = lambda p, x: M.lttn_contract(p, M.lttn_leaves(p, x, V, cfg["leaf"]), ci)
        info["dims"] = dims
        info["flops"] = int(sum(2 * W.shape[0] * W.shape[1] * W.shape[2] * W.shape[3] for W in p["cores"]))
        return p, (lambda p, x, y: sq(f(p, x), y)), f, info, None

    if cfg["task"] == "image" and m == "ttn":
        if cfg["leaf"] == "patch":
            feat, n_leaves, side, d_feat = patch_features, 64, 8, 17
        else:
            feat, n_leaves, side, d_feat = pixel_features, 1024, 32, 2
        tree = image_tree(cfg, n_leaves, side)
        p = M.init_ttn(key, tree, cfg["chi"], C, leaf="linear", d_feat=d_feat, shared=cfg["shared"],
                       init_scale=cfg["init_scale"], const=cfg["const"], copy=cfg["copy"])
        f = lambda p, X: M.ttn_apply(p, feat(X), tree, "linear", cfg["const"])
        info["flops"] = int(sum(2 * cfg["chi"] ** 2 * (C if s == len(tree.stages) - 1 else cfg["chi"]) * len(idx)
                                for s, idx in enumerate(tree.stages)) + 2 * n_leaves * d_feat * cfg["chi"])
        info["tree"] = {"nodes": [list(map(int, nd)) for nd in tree.nodes], "leaf_order": tree.leaf_order.tolist()}
        return p, (lambda p, x, y: sq(f(p, x), y)), f, info, tree

    # ---- baselines
    if cfg["task"] == "text":
        n, V = cfg["n"], task["V"]
        if m == "linear":
            p, f = BL.init_text_linear(key, n, V), BL.text_linear
            info["flops"] = 2 * n * V
        elif m == "mlp":
            p, f = BL.init_text_mlp(key, n, V, cfg["d"], cfg["h"]), BL.text_mlp
            info["flops"] = 2 * (n * cfg["d"] * cfg["h"] + cfg["h"] * V)
        elif m == "transformer":
            p = BL.init_transformer(key, n, V, cfg["d"], cfg["layers"])
            fa = lambda p, x: BL.transformer_all(p, x, 4)
            # train on every position of the window (standard causal LM); predict the last
            arr_loss = lambda p, x, y: sq(fa(p, x).reshape(-1, V),
                                          jnp.concatenate([x[:, 1:], y[:, None]], 1).reshape(-1))
            d = cfg["d"]
            info["flops"] = int(n * (2 * cfg["layers"] * 12 * d * d + 2 * d * V) + 4 * cfg["layers"] * n * n * d)
            info["targets_per_example"] = n
            return p, arr_loss, (lambda p, x: fa(p, x)[:, -1]), info, None
        return p, (lambda p, x, y: sq(f(p, x), y)), f, info, None

    if m == "linear":
        p, f = BL.init_img_linear(key), BL.img_linear
        info["flops"] = 2 * 1024 * 10
    elif m == "mlp":
        p, f = BL.init_img_mlp(key, cfg["h"]), BL.img_mlp
        info["flops"] = 2 * (1024 * cfg["h"] + cfg["h"] * 10)
    elif m == "cnn":
        p, f = BL.init_cnn(key, cfg["c1"], cfg["c2"], cfg["h"]), BL.cnn
        info["flops"] = 2 * (32 * 32 * 9 * cfg["c1"] + 16 * 16 * 9 * cfg["c1"] * cfg["c2"]
                             + 64 * cfg["c2"] * cfg["h"] + cfg["h"] * 10)
    return p, (lambda p, x, y: sq(f(p, x), y)), f, info, None


# --------------------------------------------------------------------------- metrics
def metrics(F, y, C, joint=False, kind="mse"):
    """F: model outputs [N, C] (raw), y: labels. Brier = mean ||F - onehot||^2.
    kind: 'mse' (raw outputs estimate probabilities), 'ce' (outputs are logits), 'prob' (F is a distribution).
    bpb = mean -log2 p(y); for 'mse' p = clip-renormalise mixed with 1e-3 uniform (needed for finite log-loss)."""
    Y = np.eye(C)[y]
    out = {}
    if kind == "ce":
        Z = F - F.max(1, keepdims=True)
        P = np.exp(Z) / np.exp(Z).sum(1, keepdims=True)
        out["brier"] = float(np.mean(np.sum((P - Y) ** 2, 1)))
        out["acc"] = float(np.mean(F.argmax(1) == y))
        out["bpb"] = float(-np.mean(np.log2(np.maximum(P[np.arange(len(y)), y], 1e-30))))
        out["brier_clip"] = out["brier"]
        out["frac_zero_mass"] = 0.0
        return out
    if not joint:
        out["brier"] = float(np.mean(np.sum((F - Y) ** 2, 1)))
        out["acc"] = float(np.mean(F.argmax(1) == y))
    P = np.clip(F, 0, None)
    s = P.sum(1, keepdims=True)
    out["frac_zero_mass"] = float(np.mean(s[:, 0] <= 0))
    P = np.where(s > 0, P / np.where(s > 0, s, 1), 1.0 / C)
    out["brier_clip"] = float(np.mean(np.sum((P - Y) ** 2, 1)))
    if joint:
        out["acc"] = float(np.mean(F.argmax(1) == y))
        out["brier"] = out["brier_clip"]
    Pm = P if kind == "prob" else 0.999 * P + 0.001 / C
    out["bpb"] = float(-np.mean(np.log2(np.maximum(Pm[np.arange(len(y)), y], 1e-30))))
    return out


def evaluate(predict_j, p, X, y, C, joint, bs=4096, kind="mse"):
    F = np.concatenate([np.asarray(predict_j(p, X[i:i + bs])) for i in range(0, len(X), bs)])
    m = metrics(F, y, C, joint, kind)
    return m, F


def log_steps(total, k=16):
    s = np.unique(np.round(np.logspace(np.log10(max(1, total // 1000)), np.log10(total), k)).astype(int))
    return sorted(set(s.tolist()) | {total})


def ckpt_steps(total, k, ch):
    """k log-spaced checkpoint steps on the chunk grid (multiples of ch) in [ch, total]; denser log grid until
    k distinct grid points survive the rounding (or every chunk boundary if there are fewer than k)."""
    if k <= 0:
        return set()
    grid_max = max(1, int(round(total / ch)))
    if grid_max <= k:
        return set((ch * np.arange(1, grid_max + 1)).tolist())
    m = k
    while True:
        s = np.unique(np.clip(np.round(np.logspace(0, np.log10(grid_max), m)), 1, grid_max).astype(int))
        if len(s) >= k:
            return set((ch * s).tolist())
        m += 1


def balance_init(p, cfg, tree):
    """init='small_balanced': move the (small, random) initial model to the min-norm point of its gauge orbit, so every
    conserved bond imbalance of gradient flow starts at 0. For log-loss outputs the softmax-invisible row means of B are
    removed first (their gradient is 0, so they stay 0)."""
    if cfg["model"] == "mpslm_untied":  # tied small_balanced init of copy 0, replicated, then the per-bond min-norm point
        p0 = {"A": p["A"][0], "B": p["B"][0], "emb": p["emb"][0], "h0": p["h0"]}
        if out_kind(cfg) == "ce":
            p0 = {**p0, "B": p0["B"] - jnp.mean(p0["B"], 1, keepdims=True)}
        p0, info0 = GA.min_norm_chain(p0, iters=2000, affine=cfg.get("balance_affine", False))
        print(f"[{cfg['name']}] tied small_balanced init: norm^2 {info0['norm_trained']:.4g} -> {info0['norm_min']:.4g}", flush=True)
        p = M.untie_mpslm(p0, p["A"].shape[0])
        if cfg.get("init_rank"):
            p = lowrank_init(p, cfg, tree, jax.random.PRNGKey(cfg["seed"] + 7))
        p, info = GA.min_norm_chain_untied(p, iters=cfg.get("balance_iters", 3000), affine=cfg.get("balance_affine", False))
    elif cfg["model"] == "mpslm":
        if out_kind(cfg) == "ce":
            p = {**p, "B": p["B"] - jnp.mean(p["B"], 1, keepdims=True)}
        p, info = GA.min_norm_chain(p, iters=2000, affine=cfg.get("balance_affine", False))
    else:
        p, info = GA.min_norm_tree(p, tree, cfg["const"], iters=2000)
    print(f"[{cfg['name']}] small_balanced init: norm^2 {info['norm_trained']:.4g} -> {info['norm_min']:.4g}", flush=True)
    dt = jnp.float64 if cfg.get("x64") else jnp.float32
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dt), p)


def scale_emb_rows(p, cfg, task):
    """cfg emb_row_scale {byte: factor}: rescale those embedding rows (init steering; see the module docstring)."""
    vocab = task["meta"]["vocab"]
    E = p["emb"]
    for ch, s in cfg["emb_row_scale"].items():
        E = E.at[vocab.index(ch)].multiply(float(s))
    print(f"[{cfg['name']}] emb_row_scale {cfg['emb_row_scale']} ({cfg.get('emb_row_scale_at', 'pre')} balancing)", flush=True)
    return {**p, "emb": E}


def lowrank_init(p, cfg, tree, key):
    """cfg "init_rank": r -> put the (small) init exactly on a fixed-Tucker-rank stratum before any balancing (stratum-invariance
    test, report3/jobs.py A0). Chain (mpslm): cfg "init_rank_mode" = "aligned" (in-state leg, out-state leg, h0 and the state
    index of B all in one random r-dim subspace that contains e_0: bond rank r, a zero-padded block in a rotated basis) or
    "independent" (in-state leg rank r in subspace U, out-state leg rank r in an independent W; h0 and B untouched).
    Tree (model ttn, cores not shared): every internal bond rank r, aligned (child output leg and the parent's input leg on that
    bond projected onto the same random r-dim subspace)."""
    r = int(cfg["init_rank"])
    rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 30)))

    def proj(chi, first=None):
        Z = rng.standard_normal((chi, r))
        if first is not None:
            Z[:, 0] = first
        Q, _ = np.linalg.qr(Z)
        return Q @ Q.T

    if cfg["model"] == "mpslm":
        A = np.asarray(p["A"], np.float64)
        chi = A.shape[0]
        e0 = np.eye(chi)[0]
        mode = cfg.get("init_rank_mode", "aligned")
        if mode == "aligned":
            P = proj(chi, e0)
            out = {**p, "A": np.einsum("ai,ijk,kb->ajb", P, A, P), "h0": np.asarray(p["h0"]) @ P, "B": P @ np.asarray(p["B"])}
        elif mode == "independent":
            Pu, Pw = proj(chi), proj(chi)
            out = {**p, "A": np.einsum("ai,ijk,kb->ajb", Pu, A, Pw)}
        else:
            raise ValueError(mode)
    elif cfg["model"] == "mpslm_untied":  # every state bond k: rank r, aligned (A[k-1] out-leg, A[k] in-leg, B[k-1] rows)
        A, Bm = np.array(p["A"], np.float64), np.array(p["B"], np.float64)
        Tn, chi = A.shape[0], A.shape[1]
        h0 = np.asarray(p["h0"], np.float64)
        Ps = [proj(chi, h0 / np.linalg.norm(h0))] + [proj(chi) for _ in range(Tn)]
        A = np.stack([np.einsum("ai,ijk,kb->ajb", Ps[t], A[t], Ps[t + 1]) for t in range(Tn)])
        Bm = np.stack([Ps[t + 1] @ Bm[t] for t in range(Tn)])
        out = {**p, "A": A, "B": Bm, "h0": h0 @ Ps[0]}
    elif cfg["model"] == "ttn":
        assert not cfg["shared"], "init_rank for trees needs untied cores"
        n = tree.n_leaves
        cores = [np.array(W, np.float64) for W in p["cores"]]
        loc = {}  # node id -> (stage, index within stage)
        for s_, idx in enumerate(tree.stages):
            for t, j in enumerate(idx):
                loc[n + j] = (s_, t)
        for j, (a, b) in enumerate(tree.nodes):
            ps, pt = loc[n + j]
            for side, c in enumerate((a, b)):
                if c < n:
                    continue  # leaf bonds stay full rank
                cs, ct = loc[c]
                P = proj(cores[cs].shape[-1])
                cores[cs][ct] = cores[cs][ct] @ P
                cores[ps][pt] = np.einsum("ab,bjc->ajc", P, cores[ps][pt]) if side == 0 else np.einsum("ab,ibc->iac", P, cores[ps][pt])
        out = {**p, "cores": cores}
    else:
        raise ValueError(cfg["model"])
    dt = jnp.float64 if cfg.get("x64") else jnp.float32
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dt), out)


def reproject_lowrank(p, cfg, tree):
    """After balancing a rank-r init: the min-norm gauge is block-diagonal on (stratum, complement) only up to the L-BFGS
    tolerance, which misaligns the bond subspaces by ~1e-7 and gives a first-order leak out of the stratum. Re-impose the exact
    aligned structure with the projector onto the top-r subspace of the balanced tensors (changes them at that ~1e-7 level).
    The 'independent' chain mode is left as is (its in- and out-state subspaces differ on purpose)."""
    r = int(cfg["init_rank"])

    def top(M):
        U = np.linalg.svd(M, full_matrices=False)[0][:, :r]
        return U @ U.T

    dt = jnp.float64 if cfg.get("x64") else jnp.float32
    if cfg["model"] == "mpslm_untied":
        A, Bm = np.array(p["A"], np.float64), np.array(p["B"], np.float64)
        Tn = A.shape[0]
        Ps = [top(np.asarray(p["h0"], np.float64)[:, None])] + [top(A[t].reshape(-1, A.shape[-1]).T) for t in range(Tn)]
        A = np.stack([np.einsum("ai,ijk,kb->ajb", Ps[t], A[t], Ps[t + 1]) for t in range(Tn)])
        Bm = np.stack([Ps[t + 1] @ Bm[t] for t in range(Tn)])
        out = {**p, "A": A, "B": Bm, "h0": np.asarray(p["h0"], np.float64) @ Ps[0]}
        return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dt), out)
    if cfg["model"] == "mpslm":
        if cfg.get("init_rank_mode", "aligned") != "aligned":
            return p
        A = np.asarray(p["A"], np.float64)
        P = top(A.reshape(A.shape[0], -1))
        out = {**p, "A": np.einsum("ai,ijk,kb->ajb", P, A, P), "h0": np.asarray(p["h0"], np.float64) @ P,
               "B": P @ np.asarray(p["B"], np.float64)}
    else:
        n = tree.n_leaves
        cores = [np.array(W, np.float64) for W in p["cores"]]
        loc = {n + j: (s_, t) for s_, idx in enumerate(tree.stages) for t, j in enumerate(idx)}
        for j, (a, b) in enumerate(tree.nodes):
            ps, pt = loc[n + j]
            for side, c in enumerate((a, b)):
                if c < n:
                    continue
                cs, ct = loc[c]
                W = cores[cs][ct]
                P = top(W.reshape(-1, W.shape[-1]).T)
                cores[cs][ct] = W @ P
                cores[ps][pt] = np.einsum("ab,bjc->ajc", P, cores[ps][pt]) if side == 0 else np.einsum("ab,ibc->iac", P, cores[ps][pt])
        out = {**p, "cores": cores}
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dt), out)


def chain_charges(p, ce):
    """Conserved charges of the chain under gradient flow (= structure_emergence.chain_Q; B row-centred for log-loss):
    [(D, G_out, G_in)] for the state bond and the input leg."""
    A_, h0, B, E = (np.asarray(p[k], np.float64) for k in ("A", "h0", "B", "emb"))
    if ce:
        B = B - B.mean(1, keepdims=True)
    P = np.einsum("ijk,ijl->kl", A_, A_) + np.outer(h0, h0)
    N = np.einsum("ijk,ljk->il", A_, A_) + B @ B.T
    GA_ = np.einsum("ijk,ilk->jl", A_, A_)[1:, 1:]
    return [(P - N, P, N), (E.T @ E - GA_, E.T @ E, GA_)]


def chain_untied_charges(p, ce):
    """Untied MPS LM: one conserved charge per state bond k = 0..T (bond 0: h0 h0^T - G_in(A[0]); bond k: G_out(A[k-1]) -
    G_in(A[k]) - B[k-1] B[k-1]^T; bond T: G_out(A[T-1]) - B[T-1] B[T-1]^T) and per input leg t (emb[t]^T emb[t] - G_leg(A[t])
    without the constant channel). B row-centred for log-loss. Returns [(D, G_left, G_right)]: bonds 0..T, then legs 0..T-1."""
    A_, h0, B, E = (np.asarray(p[k], np.float64) for k in ("A", "h0", "B", "emb"))
    if ce:
        B = B - B.mean(2, keepdims=True)
    Tn = A_.shape[0]
    Gout = [np.einsum("ijk,ijl->kl", A_[t], A_[t]) for t in range(Tn)]
    Gin = [np.einsum("ijk,ljk->il", A_[t], A_[t]) for t in range(Tn)]
    BB = [B[t] @ B[t].T for t in range(Tn)]
    out = []
    for k in range(Tn + 1):
        P = np.outer(h0, h0) if k == 0 else Gout[k - 1]
        N = (Gin[k] if k < Tn else 0) + (BB[k - 1] if k > 0 else 0)
        out.append((P - N, P, N))
    for t in range(Tn):
        G = np.einsum("ijk,ilk->jl", A_[t], A_[t])[1:, 1:]
        out.append((E[t].T @ E[t] - G, E[t].T @ E[t], G))
    return out


def charge_rel_drift(p, D0, ce, fn=None):
    return [float(np.linalg.norm(D - d0) / (np.linalg.norm(Go) + np.linalg.norm(Gi)))
            for (D, Go, Gi), d0 in zip((fn or chain_charges)(p, ce), D0)]


# --------------------------------------------------------------------------- main
def run(cfg):
    cfg = {**DEFAULTS, **cfg}
    name = cfg["name"]
    if cfg.get("x64"):
        jax.config.update("jax_enable_x64", True)
    out_dir = os.path.join(RESULTS, name)
    os.makedirs(out_dir, exist_ok=True)
    if cfg.get("ckpt_every") or cfg.get("ckpt_dense"):  # dyn_measure.py can read checkpoints of an unfinished run
        with open(os.path.join(out_dir, "run_cfg.json"), "w") as f:
            json.dump(cfg, f)
    task = text_task(cfg) if cfg["task"] == "text" else image_task(cfg)
    if "fixed_pos" in task:
        np.savez(os.path.join(out_dir, "fixed_windows.npz"), pos=task["fixed_pos"])
    key = jax.random.PRNGKey(cfg["seed"])
    kinit, kdata = jax.random.split(key)
    p, loss, predict, info, tree = build_model(cfg, task, kinit)
    if cfg.get("x64"):
        p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)
    if cfg.get("init_rank") and cfg["model"] != "mpslm_untied":  # (untied: imposed inside balance_init, after replication)
        p = lowrank_init(p, cfg, tree, jax.random.fold_in(kinit, 7))
    steer = cfg.get("emb_row_scale")
    if steer and cfg.get("emb_row_scale_at", "pre") == "pre":
        p = scale_emb_rows(p, cfg, task)
    if cfg["init"] == "small_balanced":
        if cfg.get("balance_cpu"):  # opt-in: the min-norm L-BFGS can hang on the GPU at small chi (report 3, 2026-10-25)
            with jax.default_device(jax.devices("cpu")[0]):
                p = balance_init(jax.device_put(p, jax.devices("cpu")[0]), cfg, tree)
            p = jax.device_put(p, jax.devices()[0])
        else:
            p = balance_init(p, cfg, tree)
        if cfg.get("init_rank"):
            p = reproject_lowrank(p, cfg, tree)
    elif cfg["init"] != "default":
        raise ValueError(cfg["init"])
    if steer and cfg.get("emb_row_scale_at", "pre") == "post":
        p = scale_emb_rows(p, cfg, task)
    p_init = p  # the step-0 init (charge reference of an auto-resumed run)
    if cfg.get("init_params"):  # opt-in: start from a saved parameter file (same leaf order as ckpt_*.npz / params.npz)
        z = np.load(cfg["init_params"])
        leaves, treedef = jax.tree_util.tree_flatten(p)
        p = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)], a.dtype) for i, a in enumerate(leaves)])
        print(f"[{name}] init_params {cfg['init_params']}", flush=True)
    start_step, resumed = int(cfg.get("start_step", 0)), None
    if cfg.get("resume") and os.path.exists(os.path.join(out_dir, "partial.json")):  # opt-in: continue from the last checkpoint
        resumed = json.load(open(os.path.join(out_dir, "partial.json")))
        z = np.load(os.path.join(out_dir, f"ckpt_{resumed['step']}.npz"))
        leaves, treedef = jax.tree_util.tree_flatten(p)
        p = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)], a.dtype) for i, a in enumerate(leaves)])
        start_step = int(resumed["step"])
        print(f"[{name}] resuming at step {start_step}", flush=True)
    joint = cfg["form"] == "joint"
    n_params = int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(p)))

    sched = optax.warmup_cosine_decay_schedule(0.0, cfg["lr"], max(1, int(cfg["warmup"] * cfg["steps"])),
                                               cfg["steps"], cfg["lr"] * 1e-3)
    if cfg["opt"] == "adam":
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched, eps=cfg["adam_eps"]))
    elif cfg["opt"] == "sgd":  # plain SGD (no momentum), same schedule and clipping
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(sched))
    elif cfg["opt"] == "gd":  # gradient-flow-like: constant lr, no warmup / decay / momentum / clipping (unless cfg "clip")
        opt = optax.sgd(cfg["lr"])
        if cfg.get("clip"):
            opt = optax.chain(optax.clip_by_global_norm(float(cfg["clip"])), opt)
    else:
        raise ValueError(cfg["opt"])
    state = opt.init(p)

    if cfg.get("exact_gd"):  # opt-in (enum_dist, tied or untied mpslm, CE): exact population gradient of the every-position CE
        assert cfg.get("enum_dist") and cfg["model"] in ("mpslm", "mpslm_untied") and cfg.get("loss") == "ce"
        untied_ = cfg["model"] == "mpslm_untied"
        Vn, nn_ = task["V"], cfg["n"]
        Pw = np.asarray(np.load(cfg["enum_dist"])["P"], np.float64)
        Pw = Pw / Pw.sum()
        # prefix marginals: Pm[t] [V^(t+1), V] = law of (x_1..x_{t+1}, x_{t+2}), oldest symbol most significant
        Pm = [jnp.asarray(Pw.reshape(Vn ** (t + 2), -1).sum(1).reshape(Vn ** (t + 1), Vn), jnp.float32) for t in range(nn_)]

        def pop_loss(p, x, y):  # prefix-tree contraction with mpslm_apply's arithmetic (normalised state, log-norm, leaf norms)
            h, lg, ls, tot = p["h0"][None], jnp.zeros(1), jnp.zeros(1), 0.0  # untied: position t uses A[t], B[t], emb[t]
            for t in range(nn_):
                At, Bt, Et = (p["A"][t], p["B"][t], p["emb"][t]) if untied_ else (p["A"], p["B"], p["emb"])
                leaf = jnp.concatenate([jnp.ones((Vn, 1)), Et], -1)
                nl = jnp.linalg.norm(leaf, axis=-1)
                leafn = leaf / nl[:, None]
                v = jnp.einsum("pi,xj,ijk->pxk", h, leafn, At).reshape(-1, h.shape[-1])
                vn = jnp.linalg.norm(v, axis=-1) + 1e-30
                h = v / vn[:, None]
                lg = jnp.repeat(lg, Vn) + jnp.log(vn)
                ls = jnp.repeat(ls, Vn) + jnp.tile(jnp.log(nl), ls.shape[0])
                z = (h @ Bt) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None] * jnp.exp(ls)[:, None]
                tot = tot - jnp.sum(Pm[t] * jax.nn.log_softmax(z, -1))
            return tot / nn_
        step_loss = pop_loss
    else:
        step_loss = loss

    def train_chunk(p, state, key, k_steps):
        def body(carry, k):
            p, state = carry
            x, y = task["sample"](k, cfg["batch"])
            l, g = jax.value_and_grad(step_loss)(p, x, y)
            upd, state = opt.update(g, state, p)
            return (optax.apply_updates(p, upd), state), l
        (p, state), ls = jax.lax.scan(body, (p, state), jax.random.split(key, k_steps))
        return p, state, ls

    predict_j = jax.jit(predict)
    Xc, yc = task["evset"]("val", cfg["n_eval_curve"])
    marks = log_steps(cfg["steps"])
    curve, train_loss = [], []
    log_charge = bool(cfg.get("log_charge")) and cfg["model"] in ("mpslm", "mpslm_untied")
    if log_charge:
        cfn = chain_untied_charges if cfg["model"] == "mpslm_untied" else chain_charges
        D0 = [c[0] for c in cfn(p_init if resumed else p, out_kind(cfg) == "ce")]
        charge = lambda p: {"charge_rel": charge_rel_drift(p, D0, out_kind(cfg) == "ce", cfn)}
    else:
        charge = lambda p: {}
    CH = 50
    if resumed:
        curve, train_loss = resumed["curve"], resumed["train_loss"]
    else:
        m0, _ = evaluate(predict_j, p, Xc, yc, task["C"], joint, kind=out_kind(cfg))
        curve.append({"step": start_step, **m0, **charge(p)})
    step, t0, t_compute = start_step, time.time(), 0.0
    assert step % CH == 0, "start_step must be a multiple of the 50-step chunk"
    for _ in range(step // CH):  # replay the data-key sequence: the batches after step S are those of a run started at 0
        kdata, _k = jax.random.split(kdata)
    chunk = jax.jit(lambda p, s, kk: train_chunk(p, s, kk, CH))
    marks = sorted({max(CH, int(round(m / CH)) * CH) for m in marks})
    ckpt_marks = ckpt_steps(cfg["steps"], cfg["ckpts"], CH)
    if cfg.get("ckpt_every"):  # uniform checkpoints on the chunk grid
        K = max(CH, int(round(cfg["ckpt_every"] / CH)) * CH)
        ckpt_marks |= set(range(K, cfg["steps"] + 1, K)) | {int(np.ceil(cfg["steps"] / CH)) * CH}
    if cfg.get("ckpt_dense"):  # [K, T]: extra uniform checkpoints every K steps up to step T (early escapes)
        K, Tend = max(CH, int(round(cfg["ckpt_dense"][0] / CH)) * CH), min(int(cfg["ckpt_dense"][1]), cfg["steps"])
        ckpt_marks |= set(range(K, Tend + 1, K))
    stops = sorted(set(marks) | ckpt_marks)  # stop at eval marks and at checkpoint marks (evaluate at both)

    def save_ckpt(step, p):
        np.savez(os.path.join(out_dir, f"ckpt_{step}.npz"),
                 **{str(i): np.asarray(a) for i, a in enumerate(jax.tree_util.tree_leaves(p))})
        if cfg.get("resume"):
            with open(os.path.join(out_dir, "partial.json.tmp"), "w") as f:
                json.dump({"step": step, "curve": curve, "train_loss": train_loss}, f)
            os.replace(os.path.join(out_dir, "partial.json.tmp"), os.path.join(out_dir, "partial.json"))

    if (cfg["ckpts"] or cfg.get("ckpt_every") or cfg.get("ckpt_dense")) and not resumed:
        save_ckpt(step, p)
    jax.block_until_ready(chunk(p, state, kdata))  # compile outside the timer
    while step < cfg["steps"]:
        nxt = next(s for s in stops if s > step)
        while step < nxt:
            kdata, kk = jax.random.split(kdata)
            ta = time.time()
            p, state, ls = chunk(p, state, kk)
            ls = np.asarray(ls)
            t_compute += time.time() - ta
            train_loss.append([step + CH, float(ls.mean())])
            step += CH
        if not np.all(np.isfinite(ls)):
            print("non-finite loss; stopping", flush=True)
            break
        m, _ = evaluate(predict_j, p, Xc, yc, task["C"], joint, kind=out_kind(cfg))
        curve.append({"step": step, **m, **charge(p)})
        print(f"[{name}] step {step} loss {ls.mean():.5f} val {m}" + (f" charge_rel {curve[-1]['charge_rel']}" if log_charge else ""),
              flush=True)
        if step in ckpt_marks:
            save_ckpt(step, p)

    final = {}
    for split in ("val", "test"):
        X, y = task["evset"](split, cfg["n_eval"])
        final[split], _ = evaluate(predict_j, p, X, y, task["C"], joint, kind=out_kind(cfg))
    if joint:
        Lm = np.asarray(p["emb"])
        if cfg["const"]:
            Lm = np.concatenate([np.ones((Lm.shape[0], 1)), Lm], 1)
        G = jnp.asarray(Lm.T @ Lm)
        Xv, yv = task["evset"]("val", cfg["n_eval"])
        cm = info["out_mult"]
        q = jax.jit(lambda p, xy: cm * M.ttn_apply(p, xy, tree, "embed", cfg["const"])[:, 0])
        qv = np.concatenate([np.asarray(q(p, jnp.concatenate([Xv[i:i + 4096], yv[i:i + 4096, None]], 1)))
                             for i in range(0, len(Xv), 4096)])
        final["val"]["ise_minus_const"] = float(cm ** 2 * M.gram_norm_sq(p, tree, G) - 2 * qv.mean())
        final["val"]["ise_rel"] = final["val"]["ise_minus_const"] / info["collision_prob"] + 1  # ISE / ||p||^2
        final["val"]["frac_neg_q_data"] = float(np.mean(qv < 0))
    # unigram reference for Brier skill
    U = np.tile(task["unigram"], (1, 1))
    for split in final:
        X, y = task["evset"](split, cfg["n_eval"])
        bu = float(np.mean(np.sum((U - np.eye(task["C"])[y]) ** 2, 1)))
        final[split]["brier_unigram"] = bu
        final[split]["skill"] = 1 - final[split]["brier"] / bu
    res = {"cfg": cfg, "n_params": n_params, "info": info, "curve": curve, "train_loss": train_loss,
           "final": final, "wall": time.time() - t0, "compute_time": t_compute,
           "steps_per_s": step / max(t_compute, 1e-9), "steps_done": step}
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f)
    if cfg["save_params"]:
        np.savez(os.path.join(out_dir, "params.npz"),
                 **{str(i): np.asarray(a) for i, a in enumerate(jax.tree_util.tree_leaves(p))})
    print(f"[{name}] done: {final['val']} params {n_params} {res['steps_per_s']:.0f} steps/s", flush=True)
    return res


if __name__ == "__main__":
    run(json.loads(sys.argv[1]))
