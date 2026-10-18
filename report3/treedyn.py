"""Untied balanced binary text tree (16 bytes -> next byte, log-loss) trained by plain SGD from a small balanced init:
do its dynamics look like the tied chain's (report 3, quanta.py) and are they closer to the theory?

python report3/treedyn.py train '<json cfg>'      GPU (wrap in flock /tmp/r3_gpu.lock); resumable from the last checkpoint
python report3/treedyn.py measure <run> [--workers 8] [--every K]   CPU, per-checkpoint cache report3/data/_treedyn/<run>/
python report3/treedyn.py analyse [run ...]       -> report3/data/treedyn.json

Model: models.py TTN, task text, topo balanced, n = 16, const = True (leaf state [1, e(x)]), shared = False (untied cores),
loss = softmax cross-entropy on the root output. 15 cores: 8 at height 1 (stage 0), 4 / 2 at heights 2 / 3, root at height 4.

Init ("eps" = FUNCTION scale): a deep tree's output is multilinear of degree 15 in the cores (every output term has one entry of
every core), so a per-core scale a gives an escape time ~ a^-13 (deep-linear-network plateau), not log(1/a): a per-core 0.1 is
unreachable (the report-3 stratum test at per-core 0.5 never left the plateau in 6k steps). We therefore define eps as the rms
of the centred initial logits (nats, over fixed val windows): the reference init (models.init_ttn, per-core median-preserving
std, root out_scale 0.1) has every core multiplied by the same factor c so that rms = eps, then the parameters are moved to the
min-norm point of their gauge orbit (gauge.min_norm_tree, affine leaf gauge: every conserved charge of gradient flow starts at 0,
incl. the embedding-translation charge). Balancing does not change the function, so eps is exact; the balanced per-core norm
scales as eps^(1/15).
Training: optax.sgd(lr) constant, no momentum / clipping / warmup; minibatches of random train windows; uniform checkpoints.
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_treedyn")
OUT = os.path.join(HERE, "data", "treedyn.json")

BASE = dict(task="text", model="ttn", form="cond", topo="balanced", n=16, chi=32, shared=False, const=True, loss="ce",
            leaf="embed", copy=False, init="small_balanced_fn", batch=1024, seed=0, n_eval_curve=5000, ckpt_every=500,
            steps=40000)


CPU_ENV = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", JAX_DEFAULT_MATMUL_PRECISION="highest")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ training (GPU)
def build(cfg):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import gauge as GA
    import train as T
    full = {**T.DEFAULTS, **cfg}
    task = T.text_task(full)
    key = jax.random.PRNGKey(cfg["seed"])
    kinit, kdata = jax.random.split(key)
    p, loss, predict, info, tree = T.build_model(full, task, kinit)
    Xc, yc = task["evset"]("val", cfg["n_eval_curve"])
    pj = jax.jit(predict)

    def logit_rms(p):
        F = np.concatenate([np.asarray(pj(p, Xc[i:i + 2500])) for i in range(0, len(Xc), 2500)]).astype(np.float64)
        F = F - F.mean(1, keepdims=True)
        return float(np.sqrt(np.mean(np.sum(F ** 2, 1)) / F.shape[1])), F

    return dict(T=T, GA=GA, task=task, p=p, loss=loss, predict=predict, pj=pj, info=info, tree=tree, Xc=Xc, yc=yc,
                kdata=kdata, logit_rms=logit_rms, full=full)


def init_params(b, cfg):
    """Function-scale small balanced init (see module docstring)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    p = b["p"]
    r0, _ = b["logit_rms"](p)
    if cfg["init"] == "backbone":
        # ON the bond-rank-1 stratum: every core's constant-channel entry W[0,0,0] = 1 (passes the leaf constant up), root
        # constant row = (1,...,1)/sqrt(V) (unit norm, uniform logits: function-neutral), plus a perturbation of relative gain eps:
        # cores eps * (median-preserving random core), root eps * N(0, 1/V), embedding rows eps * unit vectors.
        eps = cfg["eps"]
        k = jax.random.PRNGKey(cfg["seed"] + 777)
        ks = jax.random.split(k, len(p["cores"]) + 1)
        V = p["cores"][-1].shape[-1]
        cores = []
        for s, W in enumerate(p["cores"]):
            if s == len(p["cores"]) - 1:
                u = np.ones(V) / np.sqrt(V)  # unit norm (balanced with the children's constant channel), softmax-invisible
                Wn = eps * np.asarray(jax.random.normal(ks[s], W.shape)) / np.sqrt(V)
                Wn[:, 0, 0, :] += u
            else:
                Wn = eps * np.asarray(W) / cfg.get("ref_init_scale", 1.0)
                Wn[:, 0, 0, 0] += 1.0
            cores.append(jnp.asarray(Wn, jnp.float32))
        p = {"emb": jnp.asarray(eps * np.asarray(p["emb"]), jnp.float32), "cores": cores}
        c = eps
    else:
        L = len(b["tree"].nodes)  # 15 cores (p["cores"] is per stage)
        c = (cfg["eps"] / r0) ** (1.0 / L)
        p = {**p, "cores": [W * c for W in p["cores"]]}
    r1, _ = b["logit_rms"](p)
    pb, inf = b["GA"].min_norm_tree(p, b["tree"], True, iters=3000, affine=True)
    pb = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), pb)
    r2, _ = b["logit_rms"](pb)
    norms = [float(np.sqrt(np.sum(np.asarray(W, np.float64) ** 2) / W.shape[0])) for W in pb["cores"]]
    meta = dict(ref_logit_rms=r0, core_factor=c, logit_rms_scaled=r1, logit_rms_balanced=r2, norm2_before=inf["norm_trained"],
                norm2_after=inf["norm_min"], core_norm_per_stage=norms, emb_norm=float(np.linalg.norm(np.asarray(pb["emb"]))))
    log(f"init: ref rms {r0:.4g} -> factor {c:.4f} -> rms {r1:.4g}; balanced rms {r2:.4g}, norm2 {inf['norm_trained']:.4g} -> "
        f"{inf['norm_min']:.4g}; per-core norms {np.round(norms, 3)}")
    return pb, meta


def train(cfg):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    cfg = {**BASE, **cfg}
    name = cfg["name"]
    out = os.path.join(RESULTS, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "result.json")):
        log(f"{name}: done already")
        return
    json.dump(cfg, open(os.path.join(out, "run_cfg.json"), "w"))
    b = build(cfg)
    T, task, tree = b["T"], b["task"], b["tree"]
    leaves0, treedef = jax.tree_util.tree_flatten(b["p"])
    prog_fn = os.path.join(out, "progress.json")
    have = sorted(int(f[5:-4]) for f in os.listdir(out) if f.startswith("ckpt_") and f.endswith(".npz"))
    if have and os.path.exists(prog_fn):
        prog = json.load(open(prog_fn))
        step = max(s for s in have if s <= prog["step"])
        prog["curve"] = [c for c in prog["curve"] if c["step"] <= step]
        prog["train_loss"] = [c for c in prog["train_loss"] if c[0] <= step]
        z = np.load(os.path.join(out, f"ckpt_{step}.npz"))
        p = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)]) for i in range(len(leaves0))])
        log(f"{name}: resuming at step {step}")
    else:
        p, meta = init_params(b, cfg)
        step = 0
        prog = dict(init=meta, curve=[], train_loss=[], step=0, wall=0.0)

    def save_ckpt(s, p):
        np.savez(os.path.join(out, f"ckpt_{s}.npz"), **{str(i): np.asarray(a) for i, a in enumerate(jax.tree_util.tree_leaves(p))})

    opt = optax.sgd(cfg["lr"])
    state = opt.init(p)
    CH = 50
    loss = b["loss"]

    def chunk(p, state, key):
        def body(carry, k):
            p, state = carry
            x, y = task["sample"](k, cfg["batch"])
            l, g = jax.value_and_grad(loss)(p, x, y)
            upd, state = opt.update(g, state, p)
            return (optax.apply_updates(p, upd), state), l
        (p, state), ls = jax.lax.scan(body, (p, state), jax.random.split(key, CH))
        return p, state, ls
    chunk = jax.jit(chunk)

    def evaluate(p):
        m, _ = T.evaluate(b["pj"], p, b["Xc"], b["yc"], task["C"], False, kind="ce")
        return m

    if step == 0:
        save_ckpt(0, p)
        prog["curve"].append({"step": 0, **evaluate(p)})
    K = int(cfg["ckpt_every"])
    dense = cfg.get("ckpt_dense")  # [K2, T2]: every K2 steps up to T2
    t0 = time.time()
    while step < cfg["steps"]:
        kk = jax.random.fold_in(b["kdata"], step // CH)
        p, state, ls = chunk(p, state, kk)
        ls = np.asarray(ls)
        step += CH
        prog["train_loss"].append([step, float(ls.mean())])
        if not np.all(np.isfinite(ls)):
            log(f"{name}: non-finite loss at {step}; stopping")
            prog["diverged"] = step
            break
        if step % K == 0 or (dense and step <= dense[1] and step % dense[0] == 0) or step >= cfg["steps"]:
            m = evaluate(p)
            prog["curve"].append({"step": step, **m})
            save_ckpt(step, p)
            prog["step"] = step
            prog["wall"] += time.time() - t0
            t0 = time.time()
            json.dump(prog, open(prog_fn, "w"))
            if step % (10 * K) == 0:
                log(f"{name} step {step} train {ls.mean():.4f} val bpb {m['bpb']:.4f} ({prog['wall']:.0f}s)")
    prog["wall"] += time.time() - t0
    res = dict(cfg=cfg, init=prog["init"], curve=prog["curve"], train_loss=prog["train_loss"], steps_done=step, wall=prog["wall"],
               diverged=prog.get("diverged"))
    json.dump(res, open(os.path.join(out, "result.json"), "w"))
    log(f"{name}: finished {step} steps, {prog['wall']:.0f}s")


# ============================================================================================ measurement (GPU, short; or CPU)
MEAS = dict(nwin=16000, seed=1, reset_lags=(2, 3, 4, 5, 6, 8), n_rand=1)


class TreeFixed:
    """Fixed val windows and the perturbed copies used by the behavioural probes (identical for every checkpoint and run)."""

    def __init__(self, opt=MEAS):
        import numpy as np
        import data as D
        arrs, meta = D.load_text()
        self.vocab = meta["vocab"]
        self.V = V = len(self.vocab)
        val = arrs["val"]
        pos = D.text_eval_positions(val, 16, opt["nwin"], seed=opt["seed"])
        X, Y = D.text_windows(val, pos, 16)
        self.X, self.Y = X.astype(np.int32), Y.astype(np.int32)
        rng = np.random.default_rng(12345)
        N = len(X)
        letters = np.array([i for i, c in enumerate(self.vocab) if c.isascii() and c.isalpha()])
        lower = np.array([i for i, c in enumerate(self.vocab) if c.isascii() and c.isalpha() and c.islower()])
        self.is_letter = np.isin(np.arange(V), letters)
        sep = np.array([c in (" ", "\n", "<eos>") for c in self.vocab])
        self.is_space = np.array([c == " " for c in self.vocab])
        perm = rng.permutation(N)
        # (a) lag ablation: position i replaced by the byte at the same position of another window
        self.lag_X = []
        for i in range(16):
            Xi = X.copy(); Xi[:, i] = X[perm, i]
            self.lag_X.append(Xi.astype(np.int32))
        # (b) old context: positions < 16 - L replaced by another window's bytes (L = kept recent bytes)
        self.old_keep = (4, 8, 12)
        self.old_X = []
        for L in self.old_keep:
            Xo = X.copy(); Xo[:, :16 - L] = X[perm, :16 - L]
            self.old_X.append(Xo.astype(np.int32))
        # (c) one-letter change at lag k (position 16 - k) of a letter to a different random lowercase letter;
        #     split by whether a separator (space / newline / eos) lies strictly after that position
        self.reset = []
        for k in opt["reset_lags"]:
            i = 16 - k
            ok = self.is_letter[X[:, i]]
            Xr = X.copy()
            newl = lower[rng.integers(0, len(lower), N)]
            same = newl == X[:, i]
            newl[same] = lower[(np.searchsorted(lower, newl[same]) + 1) % len(lower)]
            Xr[:, i] = newl
            after = sep[X[:, i + 1:]].any(1) if i + 1 < 16 else np.zeros(N, bool)
            sp_after = self.is_space[X[:, i + 1:]].any(1) if i + 1 < 16 else np.zeros(N, bool)
            self.reset.append(dict(k=k, X=Xr.astype(np.int32), ok=ok, sep_after=after, space_after=sp_after))
        # (d) previous word: windows whose last space is at position j <= 14 (current word non-empty) and whose previous
        #     word (between the space before it and j) is complete and has >= 2 letters; its letters -> random lowercase letters
        Xp = X.copy()
        pw = np.zeros(N, bool)
        for w in range(N):
            sp = np.where(self.is_space[X[w]])[0]
            if len(sp) < 2 or sp[-1] > 14:
                continue
            a, b_ = sp[-2] + 1, sp[-1]
            if b_ - a >= 2 and self.is_letter[X[w, a:b_]].all():
                Xp[w, a:b_] = lower[rng.integers(0, len(lower), b_ - a)]
                pw[w] = True
        self.pw_X, self.pw_ok = Xp.astype(np.int32), pw
        self.byte_n = np.bincount(self.Y, minlength=V)


def tree_spectra(p):
    """Tucker (mode-unfolding) SVs of every core and leg; root output leg centred over bytes (softmax-invisible mean removed);
    embedding: SVs of emb and of the column-centred emb (translation part of the leaf map removed)."""
    import numpy as np
    out = {}
    E = np.asarray(p["emb"], np.float64)
    out["emb"] = np.linalg.svd(E, compute_uv=False)
    out["emb_c"] = np.linalg.svd(E - E.mean(0), compute_uv=False)
    S = len(p["cores"])
    for s, Ws in enumerate(p["cores"]):
        Ws = np.asarray(Ws, np.float64)
        for t in range(Ws.shape[0]):
            W = Ws[t]
            if s == S - 1:
                W = W - W.mean(2, keepdims=True)
            for m, leg in enumerate(("L", "R", "O")):
                out[f"h{s + 1}n{t}{leg}"] = np.linalg.svd(np.moveaxis(W, m, 0).reshape(W.shape[m], -1), compute_uv=False)
    return out


def tree_charges(p, tree):
    """Conserved charges of gradient flow. Per internal bond (child node -> parent): D = A - B with A = Gramian of the child
    core's output leg, B = Gramian of the parent core's input leg on that bond. Leaf map (bond 'leaf'): A = emb^T emb,
    B = sum over the 16 leaf legs of the bottom cores' input Gramians (non-constant channels). Translation charge of the affine
    leaf gauge: emb^T 1 - sum_legs G_leg[1:, 0]. Root centred over bytes first (its mean has zero gradient)."""
    import numpy as np
    n = tree.n_leaves
    cores = [np.asarray(W, np.float64) for W in p["cores"]]
    cores[-1] = cores[-1] - cores[-1].mean(-1, keepdims=True)
    loc = {j: (s, t) for s, idx in enumerate(tree.stages) for t, j in enumerate(idx)}
    E = np.asarray(p["emb"], np.float64)
    out = {}
    Bl = np.zeros((E.shape[1], E.shape[1]))
    tvec = E.sum(0).copy()
    for j, (a, b) in enumerate(tree.nodes):
        s, t = loc[j]
        W = cores[s][t]
        for leg, c in ((0, a), (1, b)):
            G = np.tensordot(W, W, axes=([x for x in range(3) if x != leg], [x for x in range(3) if x != leg]))
            if c < n:
                Bl += G[1:, 1:]
                tvec -= G[1:, 0]
            else:
                cs, ct = loc[c - n]
                Wc = cores[cs][ct].reshape(-1, cores[cs][ct].shape[-1])
                A = Wc.T @ Wc
                out[f"h{cs + 1}n{ct}"] = (A - G, float(np.linalg.norm(A)), float(np.linalg.norm(G)),
                                          float(np.linalg.eigvalsh(A)[-1]), float(np.linalg.eigvalsh(G)[-1]))
    A = E.T @ E
    out["leaf"] = (A - Bl, float(np.linalg.norm(A)), float(np.linalg.norm(Bl)), float(np.linalg.eigvalsh(A)[-1]),
                   float(np.linalg.eigvalsh(Bl)[-1]))
    return out, tvec


def measure_ckpt(p, fx, fwd, tree):
    import numpy as np
    o = {}
    o["spec"] = tree_spectra(p)
    o["charges"], o["Dc"] = tree_charges(p, tree)
    lp = fwd(p, fx.X)                                   # log-probs [N, V]
    bits = -lp[np.arange(len(fx.Y)), fx.Y] / np.log(2)
    o["bpb"] = float(bits.mean())
    o["byte_bits"] = np.where(fx.byte_n >= 20, np.bincount(fx.Y, weights=bits, minlength=fx.V) / np.maximum(fx.byte_n, 1), np.nan)
    z0 = lp - lp.mean(1, keepdims=True)

    def dbits(Xp, mask=None):
        lq = fwd(p, Xp)
        b2 = -lq[np.arange(len(fx.Y)), fx.Y] / np.log(2)
        dz = np.linalg.norm((lq - lq.mean(1, keepdims=True)) - z0, axis=1)
        m = np.ones(len(b2), bool) if mask is None else mask
        return float((b2 - bits)[m].mean()), float(dz[m].mean()), dz
    o["lag_dbits"], o["lag_sens"] = [], []
    for Xi in fx.lag_X:
        a, b_, _ = dbits(Xi)
        o["lag_dbits"].append(a); o["lag_sens"].append(b_)
    o["old_dbits"] = [dbits(Xo)[0] for Xo in fx.old_X]
    o["reset"] = []
    for r in fx.reset:
        _, _, dz = dbits(r["X"])
        ok = r["ok"]
        a = dz[ok & ~r["sep_after"]]
        b_ = dz[ok & r["space_after"]]
        o["reset"].append(dict(k=r["k"], sens_letters=float(np.median(a)) if len(a) else None,
                               sens_space=float(np.median(b_)) if len(b_) else None, n_letters=int(len(a)), n_space=int(len(b_))))
    o["prevword_dbits"] = dbits(fx.pw_X, fx.pw_ok)[0]
    return o


def ckpts_of(name):
    d = os.path.join(RESULTS, name)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_ckpt(name, step):
    import numpy as np
    z = np.load(os.path.join(RESULTS, name, f"ckpt_{step}.npz"))
    L = [np.asarray(z[str(i)]) for i in range(len(z.files))]
    return {"cores": L[:-1], "emb": L[-1]}


def measure_run(name, every=1, shard=(0, 1)):
    """Measure every `every`-th checkpoint (plus all within the first 20) that is not cached yet."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import models as M
    cfg = {**BASE, **json.load(open(os.path.join(RESULTS, name, "run_cfg.json")))}
    tree = M.balanced_tree(16)
    fx = TreeFixed()
    f = jax.jit(lambda p, x: jax.nn.log_softmax(M.ttn_apply(p, x, tree, "embed", True), -1))

    def fwd(p, X):
        pj = jax.tree_util.tree_map(jnp.asarray, p)
        return np.concatenate([np.asarray(f(pj, X[i:i + 4000])) for i in range(0, len(X), 4000)]).astype(np.float64)
    cdir = os.path.join(CACHE, name)
    os.makedirs(cdir, exist_ok=True)
    steps = ckpts_of(name)
    sel = [s for i, s in enumerate(steps) if i % every == 0 or i < 20 or s == steps[-1]]
    t0 = time.time()
    sel = sel[shard[0]::shard[1]]
    for k, st in enumerate(sel):
        fn = os.path.join(cdir, f"ckpt_{st}.pkl")
        if os.path.exists(fn):
            continue
        p = load_ckpt(name, st)
        o = measure_ckpt(p, fx, fwd, tree)
        o["step"] = st
        pickle.dump(o, open(fn + ".tmp", "wb"))
        os.replace(fn + ".tmp", fn)
        if k % 20 == 0:
            log(f"{name} step {st}: bpb {o['bpb']:.3f} ({time.time() - t0:.0f}s)")
    log(f"{name}: measured {len(sel)} checkpoints")


# ============================================================================================ analysis (CPU, numpy)
def tree_bonds():
    """Bond list: (name, child-node key, parent key, parent leg, leaves under the child)."""
    import models as M
    tree = M.balanced_tree(16)
    n = 16
    loc = {j: (s, t) for s, idx in enumerate(tree.stages) for t, j in enumerate(idx)}
    key = lambda j: f"h{loc[j][0] + 1}n{loc[j][1]}"
    out = []
    for j, (a, b) in enumerate(tree.nodes):
        for leg, c in (("L", a), ("R", b)):
            if c >= n:
                out.append(dict(bond=key(c - n), child=key(c - n), parent=key(j), leg=leg,
                                leaves=tree.leaves_under(c)))
    return tree, out, key


def load_trace(name):
    import numpy as np
    cdir = os.path.join(CACHE, name)
    P = sorted((pickle.load(open(os.path.join(cdir, f), "rb")) for f in os.listdir(cdir) if f.endswith(".pkl")),
               key=lambda o: o["step"])
    cfg = {**BASE, **json.load(open(os.path.join(RESULTS, name, "run_cfg.json")))}
    t = dict(name=name, cfg=cfg, eps=cfg["eps"], lr=cfg["lr"], steps=np.array([o["step"] for o in P], float))
    t["gf"] = t["steps"] * cfg["lr"]
    t["bpb"] = np.array([o["bpb"] for o in P])
    t["byte_bits"] = np.array([o["byte_bits"] for o in P])
    t["lag_dbits"] = np.array([o["lag_dbits"] for o in P])
    t["lag_sens"] = np.array([o["lag_sens"] for o in P])
    t["old_dbits"] = np.array([o["old_dbits"] for o in P])
    t["prevword"] = np.array([o["prevword_dbits"] for o in P])
    ks = [r["k"] for r in P[0]["reset"]]
    t["reset_k"] = ks
    t["reset"] = np.array([[np.log(r["sens_letters"] / r["sens_space"]) for r in o["reset"]] for o in P])
    t["spec"] = {l: np.array([o["spec"][l] for o in P]) for l in P[0]["spec"]}
    bonds = list(P[0]["charges"])
    D0 = {b: P[0]["charges"][b][0] for b in bonds}
    t["charge"] = {b: np.array([np.linalg.norm(o["charges"][b][0] - D0[b]) / (o["charges"][b][1] + o["charges"][b][2])
                                for o in P]) for b in bonds}
    t["charge_abs"] = {b: np.array([np.linalg.norm(o["charges"][b][0]) / (o["charges"][b][1] + o["charges"][b][2])
                                    for o in P]) for b in bonds}
    if len(P[0]["charges"][bonds[0]]) > 3:  # drift relative to the Gramians minus their top eigen-component (backbone)
        ex = lambda c: np.sqrt(max(c[1] ** 2 - c[3] ** 2, 0)) + np.sqrt(max(c[2] ** 2 - c[4] ** 2, 0))
        t["charge_ex"] = {b: np.array([np.linalg.norm(o["charges"][b][0] - D0[b]) / max(ex(o["charges"][b]), 1e-12) for o in P])
                          for b in bonds}
    t["Dc"] = np.array([np.linalg.norm(o["Dc"] - P[0]["Dc"]) for o in P])
    rj = os.path.join(RESULTS, name, "result.json")
    if os.path.exists(rj):
        r = json.load(open(rj))
        t["init"] = r["init"]
        t["curve"] = r["curve"]
    return t


def legs_of(t):
    return [l for l in t["spec"] if l not in ("emb",)]


def level_of(leg):
    return 0 if leg.startswith("emb") else int(leg[1])


def rank_count(S, c=1.5, thr=None):
    """# SVs above c x the step-0 bulk edge e0 = S[0][n // 10] (or above an absolute threshold)."""
    e0 = S[0][len(S[0]) // 10]
    return (S > (thr if thr is not None else c * e0)).sum(1), e0


def first_reach(c):
    T = len(c)
    res = {}
    for k in range(int(c[0]) + 1, int(c.max()) + 1):
        for i in range(T):
            if all(c[j] >= k for j in range(i, min(i + 3, T))):
                res[k] = i
                break
    return res


def increments(t, c=1.5, legs=None, thr=None):
    ev = []
    for leg in legs or legs_of(t):
        cnt, e0 = rank_count(t["spec"][leg], c, None if thr is None else thr.get(leg))
        for k, i in first_reach(cnt).items():
            ev.append(dict(leg=leg, k=k, i=i, step=float(t["steps"][i]), gf=float(t["gf"][i]), level=level_of(leg)))
    ev.sort(key=lambda e: (e["i"], e["level"], e["leg"], e["k"]))
    return ev


def crossing(x, steps, thr):
    """First step where the series crosses thr (linear interpolation in log step)."""
    import numpy as np
    x = np.asarray(x, float)
    above = x >= thr if x[-1] >= x[0] else x <= thr
    idx = np.where(above)[0]
    if len(idx) == 0 or idx[0] == 0:
        return None if len(idx) == 0 else float(steps[0])
    i = idx[0]
    x0, x1 = x[i - 1], x[i]
    f = 0.0 if x1 == x0 else (thr - x0) / (x1 - x0)
    return float(steps[i - 1] + f * (steps[i] - steps[i - 1]))


def smooth(X):
    import numpy as np
    X = np.asarray(X, float)
    T = len(X)
    M = np.array([np.nanmedian(X[max(0, i - 2):i + 3], 0) for i in range(T)])
    S = M.copy()
    S[1:-1] = (M[:-2] + M[1:-1] + M[2:]) / 3
    return S


BPB_MARKS = (4.5, 3.8, 3.0, 2.5, 2.0, 1.8, 1.6)
CHAIN_RUNS = ("r3_a2_chi64_eps0.1_lr0.02", "r3_a2_chi64_eps0.03_lr0.02", "r3_a2_chi64_eps0.01_lr0.02")


def vocab_names():
    import data as D
    _, meta = D.load_text()
    disp = {"<eos>": "¶", "<unk>": "¿", "\n": "↵", " ": "␣", "\x80": "˙", "\x93": "–", "\x99": "’", "\x9c": "“", "\x9d": "”"}
    return meta["vocab"], [disp.get(c, c) for c in meta["vocab"]]


def byte_class(c):
    if c.isalpha() and c.isascii():
        return "vowel" if c.lower() in "aeiou" else ("capital" if c.isupper() else "consonant")
    return {" ": "space", "\n": "newline", "<eos>": "newline", ".": "sentence", "!": "sentence", "?": "sentence",
            '"': "quote", "\x9c": "quote", "\x9d": "quote", ",": "comma", ";": "comma", ":": "comma"}.get(c, "other")


def internal_bonds():
    _, bonds, _ = tree_bonds()
    return bonds


def bond_events(t, c=1.5, thr=None):
    """Rank increments of every internal bond, from the child's output-leg spectrum, with the parent-side leg as a check;
    plus the leaf legs, emb_c and the root's output leg."""
    import numpy as np
    ev = increments(t, c, thr=thr)
    by = {(e["leg"], e["k"]): e for e in ev}
    out = []
    for b in internal_bonds():
        o, pl = b["child"] + "O", b["parent"] + b["leg"]
        for (leg, k), e in by.items():
            if leg == o:
                ep = by.get((pl, k))
                out.append(dict(kind="bond", bond=b["bond"], parent=b["parent"], level=int(b["bond"][1]), k=k, i=e["i"],
                                step=e["step"], gf=e["gf"], i_parent_side=None if ep is None else ep["i"],
                                leaves=[min(b["leaves"]), max(b["leaves"])]))
    for e in ev:
        if e["leg"] == "emb_c" or e["leg"] == "h4n0O" or (e["leg"].startswith("h1") and e["leg"][-1] in "LR"):
            kind = "emb" if e["leg"] == "emb_c" else ("root_out" if e["leg"] == "h4n0O" else "leaf_leg")
            out.append(dict(kind=kind, bond=e["leg"], level=e["level"], k=e["k"], i=e["i"], step=e["step"], gf=e["gf"]))
    out.sort(key=lambda e: (e["i"], e["level"], e["bond"], e["k"]))
    return out


def stages(t, ev, kinds=("bond",), gap=1):
    """Group increments of the given kinds whose checkpoints are within `gap` checkpoints of the previous one."""
    es = [e for e in ev if e["kind"] in kinds]
    out = []
    for e in es:
        if out and e["i"] - out[-1]["i_hi"] <= gap:
            out[-1]["members"].append(e); out[-1]["i_hi"] = e["i"]
        else:
            out.append(dict(i_lo=e["i"], i_hi=e["i"], members=[e]))
    for s in out:
        s["step_lo"], s["step_hi"] = float(t["steps"][s["i_lo"]]), float(t["steps"][s["i_hi"]])
        s["bonds"] = sorted({f"{m['bond']}:{m['k']}" for m in s["members"]})
    return out


def sv_rise(t, leg, idx, e0, lo=1.25, hi=2.0):
    """Steps at which SV number idx of leg crosses lo*e0 and hi*e0."""
    S = t["spec"][leg][:, idx]
    return crossing(S, t["steps"], lo * e0), crossing(S, t["steps"], hi * e0)


def resolvability(t, ev, n_first=30):
    """For the first internal-bond increments: rise window (1.25 e0 -> 2 e0 of that SV, e0 = step-0 bulk edge) vs the gap to the
    next distinct increment time; number of internal-bond SVs in transit at once (max over checkpoints)."""
    import numpy as np
    es = [e for e in ev if e["kind"] == "bond"][:n_first]
    rows = []
    for e in es:
        leg = e["bond"] + "O"
        S = t["spec"][leg]
        e0 = S[0][len(S[0]) // 10]
        a, b = sv_rise(t, leg, e["k"] - 1, e0)
        rows.append(dict(bond=e["bond"], k=e["k"], step=e["step"], rise_lo=a, rise_hi=b))
    times = sorted({r["step"] for r in rows})
    for r in rows:
        nxt = [x for x in times if x > r["step"]]
        r["gap_next"] = (nxt[0] - r["step"]) if nxt else None
        r["width"] = None if (r["rise_lo"] is None or r["rise_hi"] is None) else r["rise_hi"] - r["rise_lo"]
        r["resolved"] = None if (r["width"] is None or r["gap_next"] is None) else bool(r["width"] < r["gap_next"])
    # transit count: SVs of internal bonds between 1.25 e0 and 2 e0 at each checkpoint
    tr = np.zeros(len(t["steps"]), int)
    for b in internal_bonds():
        S = t["spec"][b["child"] + "O"]
        e0 = S[0][len(S[0]) // 10]
        tr += ((S > 1.25 * e0) & (S < 2.0 * e0)).sum(1)
    return rows, tr


def per_byte(t, V, names, vocab):
    """Per target byte: t10/t50/t90 of its smoothed improvement, total improvement, harm ratio."""
    import numpy as np
    B = smooth(t["byte_bits"])
    ok = ~np.isnan(B).any(0)
    out = {}
    for j in np.where(ok)[0]:
        x = B[:, j]
        imp = np.clip(-np.diff(x), 0, None).sum()
        harm = np.clip(np.diff(x), 0, None).sum()
        fin = x[-1]
        tot = x[0] - fin
        qs = {}
        for q in (0.1, 0.5, 0.9):
            qs[f"t{int(q * 100)}"] = crossing(x, t["steps"], x[0] - q * tot) if tot > 0.05 else None
        out[names[j]] = dict(cls=byte_class(vocab[j]), bits0=float(x[0]), final=float(fin), improvement=float(imp),
                             harm_ratio=float(harm / max(imp, 1e-9)), **qs)
    return out


def seg_frac(B, lo, hi, imp):
    import numpy as np
    return -(B[hi] - B[lo]) / np.maximum(imp, 1e-9)


def quanta(t, ev, names, vocab, min_size=0.01, min_sim=0.5, kinds=("bond", "leaf_leg", "emb", "root_out")):
    """Chain-style quanta: increments at the same checkpoint form a window (tiling time between midpoints); adjacent windows
    merge while the cosine of their mean-removed byte-improvement profiles exceeds min_sim (tiny windows merge first)."""
    import numpy as np
    B = smooth(t["byte_bits"])
    ok = ~np.isnan(B).any(0)
    imp = np.clip(-np.diff(B, axis=0), 0, None).sum(0)
    big = ok & (imp > 0.3)
    bpb = smooth(t["bpb"])
    tot = bpb[0] - bpb.min()
    ks = sorted({e["i"] for e in ev if e["kind"] in kinds})
    T = len(t["steps"])
    wins = []
    for j, k in enumerate(ks):
        lo = 0 if j == 0 else (ks[j - 1] + k) // 2
        hi = T - 1 if j == len(ks) - 1 else (k + ks[j + 1]) // 2
        wins.append([lo, max(hi, lo + 1)])
    prof = lambda lo, hi: (lambda x: x - x.mean())(seg_frac(B, lo, hi, imp)[big])
    size = lambda lo, hi: max(float(np.mean(np.abs(seg_frac(B, lo, hi, imp)[big]))), abs((bpb[lo] - bpb[hi]) / tot))
    cosf = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    while len(wins) > 1:
        sims = [cosf(prof(*wins[a]), prof(*wins[a + 1])) for a in range(len(wins) - 1)]
        sizes = [size(*w) for w in wins]
        small = [i for i in range(len(wins)) if sizes[i] < min_size]
        if small:
            i = min(small, key=lambda i: sizes[i])
            cands = [a for a in (i - 1, i) if 0 <= a < len(wins) - 1]
            a = max(cands, key=lambda a: sims[a])
        else:
            a = int(np.argmax(sims))
            if sims[a] < min_sim:
                break
        wins[a:a + 2] = [[wins[a][0], wins[a + 1][1]]]
    cls = np.array([byte_class(v) for v in vocab])
    out = []
    for lo, hi in wins:
        fr = seg_frac(B, lo, hi, imp)
        med = np.median(fr[big])
        top = [names[j] for j in np.argsort(-np.where(big, fr - med, -np.inf))[:4] if big[j] and fr[j] - med > 0]
        worse = [names[j] for j in np.argsort(np.where(big, fr, np.inf))[:4] if big[j] and fr[j] < -0.05]
        cp = {c: float(np.mean(fr[big & (cls == c)])) for c in sorted(set(cls[big]))}
        mu = float(np.mean(list(cp.values())))
        lead = [c for c in sorted(cp, key=lambda c: -cp[c])[:2] if cp[c] > mu + 0.25 * abs(mu) + 0.02]
        incr = sorted({f"{e['bond']}:{e['k']}" for e in ev if lo <= e["i"] <= hi and e["kind"] in kinds})
        lag = t["lag_dbits"]
        out.append(dict(step_lo=float(t["steps"][lo]), step_hi=float(t["steps"][hi]), lo=lo, hi=hi,
                        frac_bpb=float((bpb[lo] - bpb[hi]) / tot), dbpb=float(bpb[hi] - bpb[lo]),
                        label=("+".join(lead) if lead else "broad") + f" [{''.join(top)}]" + (f" / worse: {''.join(worse)}" if worse else ""),
                        class_frac=cp, n_incr=len(incr), increments=incr[:40],
                        dlag_dbits=(lag[hi] - lag[lo])[::-1].tolist(),  # index 0 = most recent byte (lag 1)
                        dreset=float(np.mean(t["reset"][hi] - t["reset"][lo])),
                        frac={names[j]: float(fr[j]) for j in np.where(big)[0]}))
    return out


def chain_segments():
    """Chain (report-3 A2) quanta from report3/data/quanta.json (segment boundaries) with byte-fraction profiles recomputed
    from the chain's dyn traces by quanta.py's own smoothing (fraction of each byte's total improvement in the segment)."""
    import numpy as np
    sys.path.insert(0, HERE)
    import quanta as Q
    q = json.load(open(os.path.join(HERE, "data", "quanta.json")))
    out = {}
    for run, r in q["runs"].items():
        t = Q.load(run)
        sm = Q.smoothed(t)
        ok = Q.big_bytes(t)
        names = [Q.NAMES[b] for b in t["bytes"]]
        segs = []
        for sg in r["segments"]:
            lo = int(np.argmin(np.abs(t["steps"] - sg["step_lo"]))); hi = int(np.argmin(np.abs(t["steps"] - sg["step_hi"])))
            fr = Q.seg_stats(t, lo, hi)["frac"]
            segs.append(dict(label=sg["label"], step_lo=sg["step_lo"], step_hi=sg["step_hi"], frac_bpb=sg["frac_bpb"],
                             frac={names[j]: float(fr[j]) for j in np.where(ok)[0]}))
        out[run] = segs
    return out


def profile_cos(fa, fb):
    import numpy as np
    common = sorted(set(fa) & set(fb))
    a = np.array([fa[c] for c in common]); b = np.array([fb[c] for c in common])
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), len(common)


def first_above(x, steps, thr):
    import numpy as np
    idx = np.where(np.asarray(x) > thr)[0]
    return None if len(idx) == 0 else float(steps[idx[0]])


def q_times(x, steps, qs=(0.1, 0.5, 0.9)):
    """Times at which a smoothed series reaches q of its total change (from its first value to its final value)."""
    import numpy as np
    xs = smooth(np.asarray(x, float))
    tot = xs[-1] - xs[0]
    if abs(tot) < 1e-9:
        return {f"t{int(q * 100)}": None for q in qs}
    return {f"t{int(q * 100)}": crossing(xs, steps, xs[0] + q * tot) for q in qs}


def analyse_run(name, names, vocab, chain_segs=None):
    import numpy as np
    t = load_trace(name)
    st = t["steps"]
    r = dict(run=name, eps=t["eps"], lr=t["lr"], init=t["cfg"]["init"], batch=t["cfg"]["batch"], n_ckpt=len(st),
             final_step=float(st[-1]), final_gf=float(t["gf"][-1]), final_bpb=float(t["bpb"][-1]), init_meta=t.get("init"))
    r["bpb_marks"] = {str(m): crossing(t["bpb"], st, m) for m in BPB_MARKS}
    # charges
    bonds = list(t["charge"])
    def ch_at(i):
        return {b: float(t["charge"][b][i]) for b in bonds}
    marks_i = {}
    for m in (4.5, 3.8, 3.0, 2.0):
        s_ = r["bpb_marks"][str(m)]
        if s_ is not None:
            marks_i[str(m)] = int(np.argmin(np.abs(st - s_)))
    marks_i["end"] = len(st) - 1
    r["charge_rel"] = {k: ch_at(i) for k, i in marks_i.items()}
    r["charge_rel_summary"] = {k: dict(root_bonds_max=max(v[b] for b in v if b.startswith("h3")),
                                       other_max=max(v[b] for b in v if not b.startswith("h3")),
                                       other_median=float(np.median([v[b] for b in v if not b.startswith("h3")])))
                               for k, v in r["charge_rel"].items()}
    if "charge_ex" in t:
        r["charge_ex_summary"] = {k: dict(other_median=float(np.median([t["charge_ex"][b][i] for b in bonds if not b.startswith("h3")])))
                                  for k, i in marks_i.items()}
    # increments
    ev = bond_events(t)
    bev = [e for e in ev if e["kind"] == "bond"]
    r["n_increments"] = {k: sum(e["kind"] == k for e in ev) for k in ("bond", "leaf_leg", "emb", "root_out")}
    r["final_rank_edge1.5"] = {l: int(rank_count(t["spec"][l])[0][-1]) for l in legs_of(t)}
    r["step0_rank_edge1.5"] = {l: int(rank_count(t["spec"][l])[0][0]) for l in legs_of(t)}
    r["first_events"] = [dict(kind=e["kind"], bond=e["bond"], k=e["k"], step=e["step"], gf=e["gf"]) for e in ev[:60]]
    r["first_bond_increment"] = {}
    for b in internal_bonds():
        es = [e for e in bev if e["bond"] == b["bond"]]
        r["first_bond_increment"][b["bond"]] = None if not es else dict(step=es[0]["step"], gf=es[0]["gf"], leaves=b["leaves"],
                                                                         parent=b["parent"])
    r["parent_side_lag_ckpts"] = [None if e["i_parent_side"] is None else e["i_parent_side"] - e["i"] for e in bev]
    lags = [x for x in r["parent_side_lag_ckpts"] if x is not None]
    r["parent_side_agreement"] = dict(n=len(lags), same_ckpt=int(sum(x == 0 for x in lags)), within1=int(sum(abs(x) <= 1 for x in lags)))
    sts = stages(t, ev)
    r["stages_first20"] = [dict(step_lo=s_["step_lo"], step_hi=s_["step_hi"], bonds=s_["bonds"]) for s_ in sts[:20]]
    rows, tr = resolvability(t, ev, 30)
    r["resolvability_first30"] = rows
    res = [x["resolved"] for x in rows if x["resolved"] is not None]
    r["resolved_frac_first10"] = float(np.mean(res[:10])) if res else None
    r["resolved_frac_first30"] = float(np.mean(res)) if res else None
    r["transit_max"] = int(tr.max())
    r["transit_max_step"] = float(st[int(tr.argmax())])
    # dependency: child-bond first increment vs its parent bond's first increment (parent bond = the parent node's own bond)
    dep = []
    fb = r["first_bond_increment"]
    for b in internal_bonds():
        pb = b["parent"]
        if pb in fb and fb[b["bond"]] and fb[pb]:
            dep.append(dict(child=b["bond"], parent_bond=pb, child_step=fb[b["bond"]]["step"], parent_step=fb[pb]["step"],
                            order="child first" if fb[b["bond"]]["step"] < fb[pb]["step"] else
                            ("same ckpt" if fb[b["bond"]]["step"] == fb[pb]["step"] else "parent first")))
    r["dependency_first_increments"] = dep
    # rank-k dependency: for each increment of a parent-side bond, did a child bond (one level down, below it) increment at
    # the same checkpoint (path increment) or not (reuse of existing child directions)?
    kids = {}
    for b in internal_bonds():
        kids.setdefault(b["parent"], []).append(b["bond"])
    path_inc = dict(with_child=0, without_child=0)
    for e in bev:
        if e["level"] >= 2:
            ch_inc = [x for x in bev if x["bond"] in kids.get(e["bond"], []) and abs(x["i"] - e["i"]) <= 1]
            path_inc["with_child" if ch_inc else "without_child"] += 1
    r["bond_increments_with_child_increment"] = path_inc
    # which leaves reach the root (lag ablation), in order
    L = t["lag_dbits"]
    reach = {}
    for pos in range(16):
        lag = 16 - pos
        reach[str(lag)] = dict(first_0p05=first_above(smooth(L[:, pos]), st, 0.05), final=float(L[-1, pos]),
                               **q_times(L[:, pos], st))
    r["lag_reach"] = reach
    # behaviour
    rs = t["reset"]
    r["reset"] = dict(ks=t["reset_k"], final=rs[-1].tolist(), max=rs.max(0).tolist(), min=rs.min(0).tolist(),
                      mean_k234=dict(final=float(rs[-1, :3].mean()), **q_times(rs[:, :3].mean(1), st)))
    r["old_context"] = dict(keep=[4, 8, 12], final=t["old_dbits"][-1].tolist(), **q_times(t["old_dbits"][:, 0], st))
    r["prevword"] = dict(final=float(t["prevword"][-1]), **q_times(t["prevword"], st))
    r["bpb_q"] = q_times(t["bpb"], st)
    # quanta
    qs = quanta(t, ev, names, vocab)
    if chain_segs:
        cref = chain_segs.get(CHAIN_RUNS[0], [])
        for q in qs:
            cs = [profile_cos(q["frac"], c["frac"])[0] for c in cref[:6]]
            q["chain_cos_first6"] = cs
            j = int(np.argmax(cs)) if cs else None
            q["best_chain_segment"] = None if j is None else dict(index=j, label=cref[j]["label"], cos=cs[j])
    r["quanta"] = [{k: v for k, v in q.items() if k != "frac"} for q in qs[:14]]
    r["n_quanta"] = len(qs)
    r["per_byte"] = per_byte(t, len(vocab), names, vocab)
    return r, t, ev


def cross_eps(runs, traces):
    """runs: analyse_run outputs of one family (same lr), first = reference eps. Times in GF units (lr x steps)."""
    import numpy as np
    from scipy.stats import kendalltau, spearmanr
    ref, tr0 = runs[0], traces[0]
    out = {"ref": ref["run"], "eps": [r["eps"] for r in runs], "lr": [r["lr"] for r in runs]}
    # absolute thresholds: 1.5 x the reference run's step-0 bulk edge, per leg
    thr = {l: 1.5 * tr0["spec"][l][0][len(tr0["spec"][l][0]) // 10] for l in legs_of(tr0)}
    evs = [{(e["bond"], e["k"]): e for e in bond_events(t, thr=thr) if e["kind"] == "bond"} for t in traces]
    for r, t, ev in zip(runs[1:], traces[1:], evs[1:]):
        d = {}
        lr_ratio = r["lr"] / ref["lr"]
        pred_log = np.log(1 / r["eps"]) / np.log(1 / ref["eps"])
        d["pred_ratio_log1_over_eps"] = float(pred_log)
        common = sorted(set(evs[0]) & set(ev), key=lambda k: evs[0][k]["gf"])
        d["n_common_bond_increments"] = len(common)
        if common:
            a = np.array([evs[0][k]["gf"] for k in common]); b = np.array([ev[k]["gf"] for k in common])
            rat = b / np.maximum(a, 1e-9)
            d["median_ratio_gf"] = float(np.median(rat))
            d["first5"] = [dict(inc=f"{k[0]}:{k[1]}", gf_ref=float(x), gf=float(y)) for k, x, y in zip(common[:5], a[:5], b[:5])]
            d["ratio_first_increment"] = float(rat[0])
            d["implied_power_first_increment"] = float(np.log(rat[0]) / np.log(ref["eps"] / r["eps"]))
            if len(common) >= 4:
                d["kendall_tau_order"] = float(kendalltau(a, b)[0])
        marks = {}
        for m in ("4.5", "3.8", "3.0", "2.5", "2.0"):
            x, y = ref["bpb_marks"].get(m), r["bpb_marks"].get(m)
            if x and y:
                marks[m] = dict(gf_ref=x * ref["lr"], gf=y * r["lr"], ratio=y * r["lr"] / (x * ref["lr"]),
                                implied_power=float(np.log(y * r["lr"] / (x * ref["lr"])) / np.log(ref["eps"] / r["eps"])))
        d["bpb_marks"] = marks
        # per-byte t50 ratios (bytes whose loss dropped in both)
        pa, pb = ref["per_byte"], r["per_byte"]
        cb = [c for c in pa if c in pb and pa[c]["t50"] and pb[c]["t50"] and pa[c]["improvement"] > 0.3]
        if cb:
            ra = np.array([pb[c]["t50"] * r["lr"] / (pa[c]["t50"] * ref["lr"]) for c in cb])
            d["byte_t50_ratio_median"] = float(np.median(ra))
            d["byte_t50_ratio_q10_q90"] = [float(np.quantile(ra, 0.1)), float(np.quantile(ra, 0.9))]
            d["byte_t50_spearman"] = float(spearmanr([pa[c]["t50"] for c in cb], [pb[c]["t50"] for c in cb])[0])
        late = {}
        for k in ("reset", "prevword", "old_context"):
            A = ref[k]["mean_k234"] if k == "reset" else ref[k]
            B = r[k]["mean_k234"] if k == "reset" else r[k]
            late[k] = {q: (None if not (A.get(q) and B.get(q)) else B[q] * r["lr"] / (A[q] * ref["lr"])) for q in ("t10", "t50", "t90")}
        d["late_feature_time_ratios"] = late
        # trajectories aligned at the escape (GF time since bpb first < 3.8): equal values => eps-independent after the escape
        e0, e1 = crossing(tr0["bpb"], tr0["gf"], 3.8), crossing(t["bpb"], t["gf"], 3.8)
        al = []
        if e0 is not None and e1 is not None:
            for dgf in (50, 200, 500, 1000, 1400, 2000, 3000):
                row = dict(gf_after_escape=dgf)
                for tag, tt, e in (("ref", tr0, e0), ("run", t, e1)):
                    if e + dgf > tt["gf"][-1]:
                        row[tag] = None
                        continue
                    i = int(np.argmin(np.abs(tt["gf"] - (e + dgf))))
                    row[tag] = dict(bpb=float(tt["bpb"][i]), reset=float(tt["reset"][i, :3].mean()), prevword=float(tt["prevword"][i]),
                                    old_context=float(tt["old_dbits"][i, 0]))
                al.append(row)
        d["aligned_after_escape"] = al
        out[r["run"]] = d
    return out


def chain_byte_t50():
    q = json.load(open(os.path.join(HERE, "data", "quanta.json")))
    return {b["byte"]: b for b in q["runs"][CHAIN_RUNS[0]]["bytes"]}


def compare_chain_bytes(r):
    import numpy as np
    from scipy.stats import spearmanr
    cb = chain_byte_t50()
    pb = r["per_byte"]
    com = [c for c in cb if c in pb and pb[c]["t50"] and cb[c]["t50"] and pb[c]["improvement"] > 0.3]
    if len(com) < 5:
        return None
    rho = spearmanr([cb[c]["t50"] for c in com], [pb[c]["t50"] for c in com])[0]
    hr = spearmanr([cb[c]["harm_ratio"] for c in com], [pb[c]["harm_ratio"] for c in com])[0]
    first = sorted(com, key=lambda c: pb[c]["t50"])[:8]
    cfirst = sorted(com, key=lambda c: cb[c]["t50"])[:8]
    return dict(n=len(com), spearman_t50=float(rho), spearman_harm_ratio=float(hr), tree_first8="".join(first),
                chain_first8="".join(cfirst),
                harm_ratio_median=dict(tree=float(np.median([pb[c]["harm_ratio"] for c in com])),
                                       chain=float(np.median([cb[c]["harm_ratio"] for c in com]))))


FAMILIES = {"bb": ["r3_t_bb_e0.1", "r3_t_bb_e0.05", "r3_t_bb_e0.03"], "fn": ["r3_t_fn_e0.1", "r3_t_fn_e0.03", "r3_t_fn_e0.01"]}
if os.environ.get("TREEDYN_FAMILIES") == "pilot":  # interim: pilot runs in place of the main runs
    FAMILIES = {"bb": ["r3_t_pbb_e0.1_lr0.02"], "fn": ["r3_t_pilot_e0.1_lr0.02"]}
SPINE = [("h1n7", "h2n3R"), ("h2n3", "h3n1R"), ("h3n1", "h4n0R"), ("h1n6", "h2n3L"), ("h3n0", "h4n0L")]


def spine_series(t, n_pts=200):
    import numpy as np
    idx = np.unique(np.linspace(0, len(t["steps"]) - 1, n_pts).astype(int))
    out = dict(step=t["steps"][idx].tolist(), gf=t["gf"][idx].tolist(), bpb=t["bpb"][idx].tolist())
    for child, pleg in SPINE:
        out[child] = dict(child_side=t["spec"][child + "O"][idx, :4].tolist(), parent_side=t["spec"][pleg][idx, :4].tolist())
    out["emb_c"] = t["spec"]["emb_c"][idx, :4].tolist()
    out["h1n7_leaf_legs_top4"] = dict(L=t["spec"]["h1n7L"][idx, :4].tolist(), R=t["spec"]["h1n7R"][idx, :4].tolist())
    out["root_out"] = t["spec"]["h4n0O"][idx, :4].tolist()
    return out


def analyse(runs=None):
    import numpy as np
    vocab, names = vocab_names()
    try:
        cs = chain_segments()
    except Exception as e:  # noqa
        log(f"chain segments unavailable: {e}")
        cs = None
    out = {"_notes": [], "families": {}, "runs": {}, "pilots": {}}
    for fam, rl in FAMILIES.items():
        have = [r for r in rl if os.path.isdir(os.path.join(CACHE, r)) and os.listdir(os.path.join(CACHE, r))]
        res, trs = [], []
        for r in have:
            a, t, ev = analyse_run(r, names, vocab, cs)
            a["vs_chain_bytes"] = compare_chain_bytes(a)
            a["spine"] = spine_series(t)
            out["runs"][r] = a
            res.append(a); trs.append(t)
            log(f"analysed {r}")
        out["families"][fam] = dict(runs=have, cross_eps=cross_eps(res, trs) if len(res) > 1 else None)
    for r in ("r3_t_pbb_e0.1_lr0.05", "r3_t_pbb_e0.1_lr0.02", "r3_t_pbb_e0.1_lr0.01", "r3_t_pbb_e0.1_lr0.005",
              "r3_t_pilot_lr0.05", "r3_t_pilot_e0.1_lr0.02", "r3_t_pilot_e0.1_lr0.01"):
        fn = os.path.join(RESULTS, r, "result.json")
        if os.path.exists(fn):
            rr = json.load(open(fn))
            lr = rr["cfg"]["lr"]
            gf = np.array([c["step"] * lr for c in rr["curve"]]); b = np.array([c["bpb"] for c in rr["curve"]])
            d = dict(lr=lr, eps=rr["cfg"]["eps"], init=rr["cfg"].get("init"),
                     gf_at_bpb={str(m): crossing(b, gf, m) for m in (4.5, 3.8, 3.0, 2.0)})
            if os.path.isdir(os.path.join(CACHE, r)):
                t = load_trace(r)
                for g in (25, 100, 300):
                    i = int(np.argmin(np.abs(t["gf"] - g)))
                    d[f"charge_at_gf{g}"] = dict(root_bonds_max=float(max(t["charge"][k][i] for k in t["charge"] if k.startswith("h3"))),
                                                 other_max=float(max(t["charge"][k][i] for k in t["charge"] if not k.startswith("h3"))))
            out["pilots"][r] = d
    return out


def _f(x, d=3):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{d}g}"
    return str(x)


def make_notes(res):
    """Data-driven notes (numbers pulled from res)."""
    N = []
    N.append("DESIGN. Untied balanced binary TTN over 16 bytes (15 cores 8/4/2/1, chi=32, leaf [1, e(x)], softmax log-loss), plain "
             "constant-lr minibatch SGD (batch 1024), small balanced (min-norm, affine) init. A literal small per-core init is "
             "infeasible: the output is degree 15 in the cores, so a per-core scale a gives a plateau ~a^-13 (report-3 stratum "
             "test at per-core 0.5: no escape in 6k steps). Two families: fn = FUNCTION-scale eps (all cores scaled so the "
             "initial centred-logit rms = eps; per-core factor 0.79/0.73/0.69 of the median-preserving init for eps 0.1/0.03/0.01); "
             "bb = init ON the bond-rank-1 stratum (every core's constant-channel entry W[0,0,0]=1, root constant row uniform = "
             "softmax-invisible) plus a perturbation of relative gain eps on every core and the embedding (bulk SV edge ~2 eps vs "
             "backbone SV 1); a new feature must grow along a root-to-leaf path of ~5 small factors (plateau ~eps^-(5-2)). "
             "Times are given in gradient-flow units (lr x steps) where compared across lr.")
    for name, r in sorted(res.get("runs", {}).items()):
        fam = "bb" if r["init"] == "backbone" else "fn"
        m = r["bpb_marks"]
        gf = lambda k: None if m.get(k) is None else m[k] * r["lr"]
        cs = r["charge_rel_summary"]
        esc = "3.8" if "3.8" in cs else None
        N.append(f"[{name}] {fam} eps={r['eps']} lr={r['lr']}: final bpb {_f(r['final_bpb'])} at step {int(r['final_step'])} (GF "
                 f"{_f(r['final_gf'])}); GF time to bpb 4.5/3.8/3.0/2.0 = {_f(gf('4.5'))}/{_f(gf('3.8'))}/{_f(gf('3.0'))}/"
                 f"{_f(gf('2.0'))}; relative charge drift ||D(t)-D(0)||/(||A||+||B||): root bonds max "
                 f"{_f(cs.get(esc, {}).get('root_bonds_max'))} at bpb 3.8 / {_f(cs['end']['root_bonds_max'])} at end, other bonds max "
                 f"{_f(cs.get(esc, {}).get('other_max'))} / {_f(cs['end']['other_max'])} (median {_f(cs['end']['other_median'])}).")
        st = r["stages_first20"][:6]
        N.append(f"[{name}] internal-bond Tucker-rank increments (edge rule 1.5x the step-0 bulk edge): {r['n_increments']['bond']} "
                 f"(+ leaf legs {r['n_increments']['leaf_leg']}, emb {r['n_increments']['emb']}, root output "
                 f"{r['n_increments']['root_out']}); first stages: " +
                 "; ".join(f"{int(s['step_lo'])}-{int(s['step_hi'])}: {','.join(s['bonds'][:6])}" for s in st) +
                 f". Both sides of a bond increment at the same checkpoint in {r['parent_side_agreement']['same_ckpt']}/"
                 f"{r['parent_side_agreement']['n']} (within 1 ckpt: {r['parent_side_agreement']['within1']}). Higher-level bond "
                 f"increments with a child-bond increment within 1 ckpt: {r['bond_increments_with_child_increment']}. Resolved "
                 f"(rise 1.25->2 e0 shorter than the gap to the next increment) among the first 10/30: "
                 f"{_f(r['resolved_frac_first10'])}/{_f(r['resolved_frac_first30'])}; max internal SVs in transit at once "
                 f"{r['transit_max']} (step {int(r['transit_max_step'])}).")
        reach = sorted(((v["first_0p05"], int(k)) for k, v in r["lag_reach"].items() if v["first_0p05"] is not None))
        N.append(f"[{name}] which leaves reach the root (lag ablation, first time > 0.05 bits): " +
                 ", ".join(f"lag{l}@{int(t_)}" for t_, l in reach) +
                 f"; final dbits by lag 1..8: " + "/".join(_f(r["lag_reach"][str(l)]["final"], 2) for l in range(1, 9)) +
                 f"; lags never reached: {[int(k) for k, v in r['lag_reach'].items() if v['first_0p05'] is None]}.")
        q = r["quanta"][:6]
        N.append(f"[{name}] quanta ({r['n_quanta']} segments; chain-style merging of increment windows): " +
                 "; ".join(f"{int(x['step_lo'])}-{int(x['step_hi'])} {x['label']} ({_f(100 * x['frac_bpb'], 2)}% of drop"
                           + (f", best chain match '{x['best_chain_segment']['label'][:22]}' cos {_f(x['best_chain_segment']['cos'], 2)}"
                              if x.get("best_chain_segment") else "") + ")" for x in q))
        vc = r.get("vs_chain_bytes")
        if vc:
            N.append(f"[{name}] per-byte learning order vs the chain (eps=0.1): Spearman of byte t50 {_f(vc['spearman_t50'], 2)} "
                     f"(n={vc['n']}); first-learned bytes tree '{vc['tree_first8']}' vs chain '{vc['chain_first8']}'; median "
                     f"harm ratio (worse-before-better) tree {_f(vc['harm_ratio_median']['tree'], 2)} vs chain "
                     f"{_f(vc['harm_ratio_median']['chain'], 2)}.")
        rs, pw, oc = r["reset"], r["prevword"], r["old_context"]
        N.append(f"[{name}] behaviour: space reset log(sens letters-between / sens space-between) at lag 2/3/4 final "
                 f"{'/'.join(_f(x, 2) for x in rs['final'][:3])} (t10/t50/t90 of the lag-2..4 mean "
                 f"{_f(rs['mean_k234']['t10'])}/{_f(rs['mean_k234']['t50'])}/{_f(rs['mean_k234']['t90'])} steps); "
                 f"previous-word use (scramble the previous word) {_f(pw['final'], 2)} bits (t50/t90 {_f(pw['t50'])}/{_f(pw['t90'])}); "
                 f"context older than 4 bytes {_f(oc['final'][0], 2)} bits (t50/t90 {_f(oc['t50'])}/{_f(oc['t90'])}); bpb t50/t90 "
                 f"{_f(r['bpb_q']['t50'])}/{_f(r['bpb_q']['t90'])}.")
    for fam, F in res.get("families", {}).items():
        ce = F.get("cross_eps")
        if not ce:
            continue
        for run, d in ce.items():
            if not isinstance(d, dict) or "bpb_marks" not in d:
                continue
            bm = d["bpb_marks"]
            N.append(f"[{fam} cross-eps {run} vs {ce['ref']}] GF-time ratios at bpb 4.5/3.8/3.0/2.0: " +
                     "/".join(_f(bm.get(k, {}).get("ratio"), 3) for k in ("4.5", "3.8", "3.0", "2.0")) +
                     f" (implied power of 1/eps: " + "/".join(_f(bm.get(k, {}).get("implied_power"), 3) for k in ("4.5", "3.8", "3.0", "2.0")) +
                     f"; log(1/eps) predicts ratio {_f(d['pred_ratio_log1_over_eps'])}); matched internal-bond increments (abs "
                     f"threshold) {d['n_common_bond_increments']}, median GF ratio {_f(d.get('median_ratio_gf'))}, order Kendall tau "
                     f"{_f(d.get('kendall_tau_order'), 2)}; per-byte t50 ratio median {_f(d.get('byte_t50_ratio_median'))} "
                     f"(Spearman {_f(d.get('byte_t50_spearman'), 2)}); late-feature t50/t90 ratios reset "
                     f"{_f(d['late_feature_time_ratios']['reset']['t50'])}/{_f(d['late_feature_time_ratios']['reset']['t90'])}, "
                     f"prevword {_f(d['late_feature_time_ratios']['prevword']['t50'])}/"
                     f"{_f(d['late_feature_time_ratios']['prevword']['t90'])} (t90s depend on run length). Aligned at the escape "
                     f"(GF since bpb 3.8; ref vs run: bpb, reset, prevword, old ctx): " +
                     "; ".join(f"+{a['gf_after_escape']}: " + " vs ".join(
                         "n/a" if a[k] is None else f"{a[k]['bpb']:.3f}/{a[k]['reset']:.2f}/{a[k]['prevword']:.2f}/{a[k]['old_context']:.2f}"
                         for k in ("ref", "run")) for a in d.get("aligned_after_escape", []) if a["ref"] or a["run"]) + ".")
    N.append("LR / STABILITY CHECK (bb, eps=0.1, pilots; full-batch GD probes from checkpoints of the lr=0.01 pilot): the escape time "
             "in GF units is NOT lr-independent at lr >= 0.02 (bpb 3.8 reached at GF 228 / 119 / 99 for lr 0.05 / 0.02 / 0.01), "
             "and the root bonds' charge moves during the fast unigram stage in proportion to lr (0.48 / 0.22 / 0.09 at GF 25). "
             "Non-root drift through the first escape is small at lr 0.01 (<= 0.02 at bpb 3.8) but the recent-byte bond h1n7 "
             "drifts to 0.4-0.6 during the main loss drop at ALL of lr 0.05/0.02/0.01: at the step-20k checkpoint, 50 full-batch "
             "GD steps at lr 0.01 end with gradient norm 2.8 (oscillation: sharpness above 2/lr) and charge drift 5e-4 per 0.5 GF, "
             "vs gradient norm 0.22 and 1e-5 per 0.25 GF at lr 0.005 -> lr >= 0.01 sits at the edge of stability after the escape; "
             "the main bb runs use lr 0.005 (fn runs lr 0.01: fn escape times agree within 3% across lr 0.02/0.01).")
    for r, d in res.get("pilots", {}).items():
        N.append(f"[pilot {r}] init {d['init']} eps {d['eps']} lr {d['lr']}: GF time to bpb 4.5/3.8/3.0/2.0 = " +
                 "/".join(_f(d['gf_at_bpb'][k]) for k in ("4.5", "3.8", "3.0", "2.0")) +
                 "".join(f"; charge at GF {g}: root bonds {_f(d[f'charge_at_gf{g}']['root_bonds_max'], 2)}, other "
                         f"{_f(d[f'charge_at_gf{g}']['other_max'], 2)}" for g in (25, 100, 300) if f"charge_at_gf{g}" in d))
    return N


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(json.loads(sys.argv[2]))
    elif cmd == "analyse":
        sys.path.insert(0, HERE)
        res = analyse()
        res["_notes"] = make_notes(res)
        import structure_trees as ST
        json.dump(ST.r4(res), open(OUT, "w"), indent=1)
        log(f"wrote {OUT}")
    elif cmd == "measure":
        ev = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
        names = [a for a in sys.argv[2:] if a.startswith("r3_")]
        if "--shard" in sys.argv:
            r, W = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
            for nm in names:
                measure_run(nm, ev, (r, W))
        else:  # spawn CPU workers (single-threaded), one shard each
            import subprocess
            W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
            env = {**os.environ, **CPU_ENV}
            procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "measure", *names, "--every", str(ev),
                                       "--shard", f"{r}/{W}"], env=env) for r in range(W)]
            for pr in procs:
                pr.wait()
    else:
        raise SystemExit(f"unknown command {cmd}")
