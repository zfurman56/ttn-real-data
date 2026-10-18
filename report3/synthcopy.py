"""Held-out-name synthetic copy task (report 3, item 7 follow-up): does a task-necessary late feature (true copying at distance 5)
form as a Tucker-rank-increment escape or by within-rank reorganisation?

python report3/synthcopy.py build                 CPU: data/corpora/copy_synth5h.npz (+ line-start indices, name-split checks)
python report3/synthcopy.py train [name,...]      GPU, sequential, each train.py wrapped in `flock /tmp/r3_gpu.lock` (resumable)
python report3/synthcopy.py measure <run> <i> <n> CPU, single-threaded: checkpoints i::n of <run> -> _dyn/synthcopy/<run>/ckpt_<s>.pkl
python report3/synthcopy.py minnorm <run> [every] CPU: min-norm-gauge spectra (warm-started, sequential) every k-th checkpoint
python report3/synthcopy.py mech <run> [step]     CPU: end-of-training copy mechanism (state subspace, persistence, patching)
python report3/synthcopy.py assemble              -> report3/data/synthcopy.json (with _notes)

Corpus copy_synth5h: lines '<Name> <Name> w w.\n', Name = random capital + 3 random lowercase letters (26^4 = 456,976 types).
The name space is split once (seeded permutation): 85% train names, 7.5% val names, 7.5% test names -- val / test names never
occur in train. Each line draws its name uniformly from its split's pool, so a train name occurs ~7x in the 60M-byte train
array and is a copy target ~20-30x over a 400k x 512 run (memorising 388k names x 3 letters x 4.7 bits >> 138k parameters).
The capital of the repeat and each of its three lowercase letters sit exactly 5 bytes after their source (distance-5 copy, as in
copy_synth5 '<Abc>. <Abc>'). Ideal copier: 0 bits on each of the 4 repeated bytes; best non-copier: log2(26) = 4.70 bits each.
"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CORP = os.path.join(ROOT, "data", "corpora")
CNAME = "copy_synth5h"
CACHE = os.path.join(HERE, "data", "_dyn", "synthcopy")
OUT = os.path.join(HERE, "data", "synthcopy.json")
PY = os.path.expanduser("~/venvs/ttnrd/bin/python")
LOCK = "/tmp/r3_gpu.lock"
LN2 = np.log(2.0)
VOC = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
ID = {s: i for i, s in enumerate(VOC)}
UP = np.array([ID[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])
LO = np.array([ID[c] for c in "abcdefghijklmnopqrstuvwxyz"])
NAMELEN, DIST = 4, 5
LR = 0.005
CLIP = 10.0  # global-norm clip: above every typical gradient norm (median 0.5-6.2, max 6.8 over 60 batches at 20k-78k of the
#              unclipped run), so it only cuts spikes; the unclipped lr-0.005 run r3_s_h5_eps0.1_s0 diverged at 78k mid copy-rise
RUNS = [(f"r3_s_h5c_eps{e}_s{s}", e, s) for e in (0.1, 0.01) for s in (0, 1)]
NOCLIP_RUN = "r3_s_h5_eps0.1_s0"
STEPS = 400000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ corpus
def build(n_train=60_000_000, n_eval=4_000_000, seed=5):
    import corpora as C
    rng = np.random.default_rng(seed)
    W, ln, cnt = C.word_inventory(C.ARRS["train"], min_count=50, max_len=7)
    o = np.argsort(-cnt)[:300]
    words = [bytes(C.BYTES[W[i, :ln[i]]]).decode() for i in o]
    pw = cnt[o] / cnt[o].sum()
    U, L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"
    NT = 26 ** NAMELEN
    perm = rng.permutation(NT)
    a, b = int(0.85 * NT), int(0.925 * NT)
    pools = {"train": perm[:a], "val": perm[a:b], "test": perm[b:]}

    def nm(i):
        s = U[i // 26 ** 3]
        for k in (2, 1, 0):
            s += L[(i // 26 ** k) % 26]
        return s

    lut = np.zeros(256, np.uint8)
    for ch, i in C.ID.items():
        if len(ch) == 1 and ord(ch) < 128:
            lut[ord(ch)] = i
    out, starts, nidx = {}, {}, {}
    for split, nb in (("train", n_train), ("val", n_eval), ("test", n_eval)):
        parts, st, ids, tot = [], [], [], 0
        while tot < nb:
            k = 20000
            ni = rng.choice(pools[split], k)
            g2 = rng.integers(1, 4, k)
            wi = rng.choice(len(words), (k, 3), p=pw)
            for j in range(k):
                n_ = nm(ni[j])
                line = f"{n_} {n_} " + " ".join(words[x] for x in wi[j, :g2[j]]) + ".\n"
                st.append(tot)
                ids.append(ni[j])
                parts.append(line)
                tot += len(line)
        out[split] = lut[np.frombuffer("".join(parts).encode(), np.uint8)]
        starts[split], nidx[split] = np.array(st, np.int64), np.array(ids, np.int64)
    # checks
    for sp in ("val", "test"):
        assert not np.intersect1d(nidx[sp], nidx["train"]).size
    a_ = out["val"]
    s0 = starts["val"][:1000]
    for k in range(NAMELEN):
        assert np.all(a_[s0 + k] == a_[s0 + DIST + k])
    nn = {k: len(np.unique(v)) for k, v in nidx.items()}
    occ = len(nidx["train"]) / len(pools["train"])
    meta = dict(name=CNAME, description=__doc__.split("Corpus copy_synth5h:")[1].strip(),
                sizes={k: int(len(v)) for k, v in out.items()}, n_lines={k: int(len(v)) for k, v in starts.items()},
                name_types_total=NT, name_pool={k: int(len(v)) for k, v in pools.items()}, distinct_names_used=nn,
                train_occurrences_per_train_name=occ, val_test_names_in_train=0,
                mean_line_bytes=float(len(out["train"]) / len(starts["train"])))
    np.savez(os.path.join(CORP, CNAME + ".npz"), train=out["train"], val=out["val"], test=out["test"],
             meta=np.array(json.dumps(meta)), starts_train=starts["train"], starts_val=starts["val"], starts_test=starts["test"])
    log("built", json.dumps(meta)[:600])
    log(C.decode(out["val"][:200]))


# ============================================================================================ training (GPU, flock)
def cfg_of(name, eps, seed):
    base = json.load(open(os.path.join(RESULTS, "r3_a2_chi64_eps0.1_lr0.02", "result.json")))["cfg"]
    c = dict(base, name=name, corpus=CNAME, init_scale=eps, seed=seed, lr=LR, opt="gd", steps=STEPS, ckpts=0,
             ckpt_every=2500, ckpt_dense=[500, 300000])
    if name != NOCLIP_RUN:
        c["clip"] = CLIP
    return c


def train(which=None):
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "JAX_DEFAULT_MATMUL_PRECISION": "highest",
           "OMP_NUM_THREADS": "4"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for name, eps, seed in RUNS:
        if which and name not in which:
            continue
        if os.path.exists(os.path.join(RESULTS, name, "result.json")):
            log("skip (done)", name)
            continue
        cfg = cfg_of(name, eps, seed)
        t0 = time.time()
        with open(os.path.join(ROOT, "logs", f"{name}.log"), "a") as f:
            rc = subprocess.run(["flock", LOCK, PY, "train.py", json.dumps(cfg)], cwd=ROOT, env=env, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        log("trained", name, "rc", rc, f"{(time.time() - t0) / 60:.1f} min")


# ============================================================================================ model (JAX, CPU single thread)
def cpu_env():
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)


_F = None


def model_fns():
    """Same contraction as models.mpslm_apply (last position), also returning the final normalised state and log-scale."""
    global _F
    if _F is not None:
        return _F
    import jax
    import jax.numpy as jnp

    def leaves(emb):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1), emb.dtype), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        return L / n[:, None], jnp.log(n)

    def scan_states(A, emb, h, lg, sl, X):
        leafn, leaf_logn = leaves(emb)

        def f(c, x):
            h, lg, sl = c
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            c2 = (v / vn[:, None], lg + jnp.log(vn), sl + leaf_logn[x])
            return c2, c2[0]

        (h, lg, sl), Hs = jax.lax.scan(f, (h, lg, sl), X.T)
        return h, lg, sl, Hs

    def logp(B, h, lg, sl):
        Z = (h @ B) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None] * jnp.exp(sl)[:, None]
        return Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)

    def init(h0, X):
        z = jnp.zeros(X.shape[0], h0.dtype)
        return jnp.broadcast_to(h0, (X.shape[0], h0.shape[0])), z, z

    @jax.jit
    def fwd(A, B, emb, h0, X):
        h, lg, sl, _ = scan_states(A, emb, *init(h0, X), X)
        return logp(B, h, lg, sl), h

    @jax.jit
    def fwd_all(A, B, emb, h0, X):
        h, lg, sl, Hs = scan_states(A, emb, *init(h0, X), X)
        return logp(B, h, lg, sl), jnp.swapaxes(Hs, 0, 1)

    @jax.jit
    def prefix(A, emb, h0, X):
        h, lg, sl, _ = scan_states(A, emb, *init(h0, X), X)
        return h, lg, sl

    @jax.jit
    def cont(A, B, emb, h, lg, sl, X):
        h, lg, sl, _ = scan_states(A, emb, h, lg, sl, X)
        return logp(B, h, lg, sl)

    _F = dict(fwd=fwd, fwd_all=fwd_all, prefix=prefix, cont=cont, jnp=jnp)
    return _F


def load_p(run, step):
    z = np.load(os.path.join(RESULTS, run, "params.npz" if step == "final" else f"ckpt_{step}.npz"))
    return dict(zip(("A", "B", "emb", "h0"), [np.asarray(z[str(j)], np.float32) for j in range(4)]))


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def batched(fn, args, X, bs=8192):
    outs = [fn(*args, X[a:a + bs]) for a in range(0, len(X), bs)]
    return [np.concatenate([np.asarray(o[i]) for o in outs]) for i in range(len(outs[0]))]


# ============================================================================================ fixed evaluation sets
N_LINES = 2000


def fixed():
    fn = os.path.join(CACHE, "fixed.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in z.files}
    z = np.load(os.path.join(CORP, CNAME + ".npz"))
    rng = np.random.default_rng(11)
    out = {}
    for split in ("val", "train"):
        a, st = z[split].astype(np.int32), z["starts_" + split]
        st = st[(st >= 16) & (st + 16 < len(a))]
        s = np.sort(rng.choice(st, N_LINES, replace=False))
        out[f"{split}_s"] = s
        # windows ending just before repeated byte k (k = 0 capital, 1..3 letters); source = first-name byte k at window index 11
        out[f"{split}_X"] = np.stack([a[(s + DIST + k)[:, None] + np.arange(-16, 0)] for k in range(NAMELEN)], 1)  # [N,4,16]
        out[f"{split}_Y"] = np.stack([a[s + DIST + k] for k in range(NAMELEN)], 1)  # [N,4]
        # control: windows ending just before first-name byte k (not copyable)
        out[f"{split}_Xc"] = np.stack([a[(s + k)[:, None] + np.arange(-16, 0)] for k in range(NAMELEN)], 1)
        out[f"{split}_Yc"] = np.stack([a[s + k] for k in range(NAMELEN)], 1)
    # breaks (val): replace first-name byte j by a different random capital (j = 0) / lowercase letter (j >= 1)
    X, Y = out["val_X"], out["val_Y"]
    R = np.zeros((N_LINES, NAMELEN), np.int32)
    for j in range(NAMELEN):
        pool = UP if j == 0 else LO
        src = X[:, 0, 11 + j]  # first-name byte j (window for k = 0 ends at the second capital; first name at 11..14)
        idx = rng.integers(0, 25, N_LINES)
        cand = np.array([[c for c in pool if c != s_][i] for s_, i in zip(src, idx)])
        R[:, j] = cand
    XB = np.repeat(X[:, None], NAMELEN, 1).copy()  # [N, j, k, 16]
    for j in range(NAMELEN):
        for k in range(NAMELEN):
            XB[:, j, k, 11 - k + j] = R[:, j]
            assert np.all(X[:, k, 11 - k + j] == X[:, 0, 11 + j])
    out["val_XB"], out["val_R"] = XB, R
    os.makedirs(CACHE, exist_ok=True)
    np.savez(fn, **out)
    return out


# ============================================================================================ per-checkpoint measurement
def svd_legs(p):
    A = np.asarray(p["A"], np.float64)
    o = {}
    for m, leg in enumerate(("A_in", "A_leg", "A_out")):
        U, s, _ = np.linalg.svd(np.moveaxis(A, m, 0).reshape(A.shape[m], -1), full_matrices=False)
        o[leg], o["U_" + leg] = s, U.astype(np.float32)
    B = np.asarray(p["B"], np.float64)
    U, s, _ = np.linalg.svd(B - B.mean(1, keepdims=True), full_matrices=False)
    o["B"], o["U_B"] = s, U.astype(np.float32)
    E = np.asarray(p["emb"], np.float64)
    o["emb_c"] = np.linalg.svd(E - E.mean(0), compute_uv=False)
    o["h0"] = np.array([np.linalg.norm(p["h0"])])
    return o


def centroids(H, lab, ncls=26, pool=None):
    """class means (rows ordered by pool) minus grand mean, and within-class variance (total)."""
    H = np.asarray(H, np.float64)
    mu = H.mean(0)
    M = np.stack([H[lab == c].mean(0) if np.any(lab == c) else mu for c in pool]) - mu
    W = float(np.mean([((H[lab == c] - H[lab == c].mean(0)) ** 2).sum(1).mean() for c in pool if np.sum(lab == c) > 1]))
    return M.astype(np.float32), W


def measure_ckpt(run, st, fx):
    F = model_fns()
    p = load_p(run, st)
    args = [F["jnp"].asarray(p[k]) for k in ("A", "B", "emb", "h0")]
    o = {"step": st, "spec": svd_legs(p)}
    N = N_LINES
    ar = np.arange(N)

    def bits(X, Y):
        lp, h = batched(F["fwd"], args, X.reshape(-1, 16))
        return -lp[np.arange(len(lp)), Y.reshape(-1)] / LN2, lp, h

    b, lp, h = bits(fx["val_X"], fx["val_Y"])
    o["bits"] = b.reshape(N, NAMELEN).mean(0)
    lp = lp.reshape(N, NAMELEN, -1)
    H = h.reshape(N, NAMELEN, -1)
    o["bits_tr"] = bits(fx["train_X"], fx["train_Y"])[0].reshape(N, NAMELEN).mean(0)
    o["bits_ctrl"] = bits(fx["val_Xc"], fx["val_Yc"])[0].reshape(N, NAMELEN).mean(0)
    # p(letter class) on copy targets: is the class (capital / lowercase) predicted? (separates format from copy)
    cls = [UP] + [LO] * (NAMELEN - 1)
    o["bits_class"] = np.array([float(-np.log2(np.exp(lp[:, k, cls[k]]).sum(1)).mean()) for k in range(NAMELEN)])
    # breaks
    XB = fx["val_XB"]
    lpb, hb = batched(F["fwd"], args, XB.reshape(-1, 16))
    lpb = lpb.reshape(N, NAMELEN, NAMELEN, -1)
    hb = hb.reshape(N, NAMELEN, NAMELEN, -1)
    Y, R = fx["val_Y"], fx["val_R"]
    cost = np.zeros((NAMELEN, NAMELEN))
    follow = np.zeros(NAMELEN)
    for j in range(NAMELEN):
        for k in range(NAMELEN):
            cost[j, k] = float(((lp[ar, k, Y[:, k]] - lpb[ar, j, k, Y[:, k]]) / LN2).mean())
        follow[j] = float(((lpb[ar, j, j, R[:, j]] - lp[ar, j, R[:, j]]) / LN2).mean())
    o["cost"], o["follow"] = cost, follow
    # state code of the earlier name at the read position of each target k (final state of window k):
    # centroids by the source letter (the byte to be copied next), and the break-induced state change
    src = fx["val_X"][:, 0, 11:15]  # first-name bytes
    o["cent"], o["within"], o["dh_break"] = [], [], []
    for k in range(NAMELEN):
        M, W = centroids(H[:, k], src[:, k], pool=(UP if k == 0 else LO))
        o["cent"].append(M)
        o["within"].append(W)
        o["dh_break"].append(float(np.linalg.norm(hb[:, k, k] - H[:, k], axis=1).mean()))
    # state after the gap byte (window k = 0 ends after the space): centroids for each first-name byte j
    o["cent_gap"] = [centroids(H[:, 0], src[:, j], pool=(UP if j == 0 else LO))[0] for j in range(NAMELEN)]
    return o


def measure(run, wi=0, nw=1):
    cpu_env()
    fx = fixed()
    d = os.path.join(CACHE, run)
    os.makedirs(d, exist_ok=True)
    while True:
        steps = ckpt_steps(run)[wi::nw]
        todo = [s for s in steps if not os.path.exists(os.path.join(d, f"ckpt_{s}.pkl"))]
        for s in todo:
            t0 = time.time()
            try:
                o = measure_ckpt(run, s, fx)
            except Exception as e:  # checkpoint being written
                log("retry later", run, s, repr(e)[:100])
                continue
            fn = os.path.join(d, f"ckpt_{s}.pkl")
            pickle.dump(o, open(fn + ".tmp", "wb"))
            os.replace(fn + ".tmp", fn)
            log(run, s, "bits", np.round(o["bits"], 3), "cost_jj", np.round(np.diag(o["cost"]), 3), f"{time.time() - t0:.1f}s")
        if os.path.exists(os.path.join(RESULTS, run, "result.json")) and not todo:
            break
        if not todo:
            time.sleep(60)



# ============================================================================================ min-norm gauge spectra (CPU)
def minnorm(run, every=5):
    cpu_env()
    import dyn_measure as DM
    d = os.path.join(CACHE, run)
    os.makedirs(d, exist_ok=True)
    bal = DM.Balancer()
    while True:
        steps = ckpt_steps(run)
        steps = [s for i, s in enumerate(steps) if i % every == 0]
        n_new = 0
        for s in steps:
            fn = os.path.join(d, f"min_{s}.pkl")
            if os.path.exists(fn):
                bal.prev = pickle.load(open(fn, "rb"))["gauge"]
                continue
            t0 = time.time()
            p = {k: np.asarray(v, np.float64) for k, v in load_p(run, s).items()}
            pm, nmin, g = bal(p, True)
            Bc = p["B"] - p["B"].mean(1, keepdims=True)
            norm = float(sum(np.sum(a ** 2) for a in (p["A"], Bc, p["emb"], p["h0"])))
            o = dict(step=s, spec_min=DM.chain_spectra(pm, False), norm=norm, norm_min=float(nmin), gauge=g)
            pickle.dump(o, open(fn + ".tmp", "wb"))
            os.replace(fn + ".tmp", fn)
            n_new += 1
            log(run, "minnorm", s, f"excess {(norm - nmin) / norm:.4f}", f"{time.time() - t0:.1f}s")
        if os.path.exists(os.path.join(RESULTS, run, "result.json")) and n_new == 0:
            break
        if n_new == 0:
            time.sleep(120)


# ============================================================================================ end-of-training mechanism (CPU)
def mech(run, step=None, n=4000):
    """What carries the earlier name across the gap (held-out val names): per source byte j, the state code along the window
    (between-letter variance fraction eta2, nearest-centroid decoding accuracy, break-induced state change) from the source
    (index 11) to the read position (index 15 = final state of the window for target j); subspace dimension of the letter code at
    the read position (participation ratio, #dims for 90% of between-letter variance); ablation / keep-only patching of its top-m
    directions at the read position (copy bits); overlap between the subspaces of different source bytes at the gap state."""
    cpu_env()
    F = model_fns()
    jnp = F["jnp"]
    if step is None:
        step = max(ckpt_steps(run))
    p = load_p(run, step)
    args = [jnp.asarray(p[k]) for k in ("A", "B", "emb", "h0")]
    z = np.load(os.path.join(CORP, CNAME + ".npz"))
    a, st = z["val"].astype(np.int32), z["starts_val"]
    st = st[(st >= 16) & (st + 20 < len(a))]
    s = np.sort(np.random.default_rng(13).choice(st, n, replace=False))
    fit = np.arange(n) < n // 2
    out = {"run": run, "step": int(step), "n": n, "per_byte": []}
    B = np.asarray(p["B"], np.float64)
    Bc = B - B.mean(1, keepdims=True)
    for j in range(NAMELEN):
        pool = UP if j == 0 else LO
        X = a[(s + DIST + j)[:, None] + np.arange(-16, 0)]
        Y = a[s + DIST + j]
        lab = X[:, 11]
        assert np.all(lab == Y)
        lp, Hs = batched(F["fwd_all"], args, X)
        Hs = np.asarray(Hs, np.float64)
        bits0 = float(-(lp[np.arange(n), Y] / LN2).mean())
        rng = np.random.default_rng(100 + j)
        Xb = X.copy()
        Xb[:, 11] = np.array([[c for c in pool if c != y][i] for y, i in zip(Y, rng.integers(0, 25, n))])
        _, Hb = batched(F["fwd_all"], args, Xb)
        lpb_, _ = batched(F["fwd"], args, Xb)
        cap_ = X.copy()
        cap_[:, 11 - j] = np.array([[c for c in UP if c != y][i] for y, i in zip(X[:, 11 - j], rng.integers(0, 25, n))])
        lpc_, _ = batched(F["fwd"], args, cap_)
        row = {"byte": j, "bits": bits0, "along": [], "top1_true": float(np.mean(lp.argmax(1) == Y)),
               "top1_follows_written_letter": float(np.mean(lpb_.argmax(1) == Xb[:, 11])),
               "median_cost_break_source": float(np.median((lp[np.arange(n), Y] - lpb_[np.arange(n), Y]) / LN2)),
               "top1_true_after_capital_break": float(np.mean(lpc_.argmax(1) == Y)) if j > 0 else None,
               "median_cost_break_capital": float(np.median((lp[np.arange(n), Y] - lpc_[np.arange(n), Y]) / LN2)) if j > 0 else None}
        for i in range(11, 16):
            H = Hs[:, i]
            mu = H.mean(0)
            C = np.stack([H[lab == c].mean(0) for c in pool]) - mu
            tot = float(((H - mu) ** 2).sum(1).mean())
            between = float(np.mean([np.sum(lab == c) * (C[q] ** 2).sum() for q, c in enumerate(pool)]) * len(pool) / n)
            # nearest-centroid decoding (fit half -> eval half)
            Cf = np.stack([H[fit & (lab == c)].mean(0) for c in pool])
            pred = pool[np.argmin(((H[~fit, None, :] - Cf[None]) ** 2).sum(-1), 1)]
            acc = float(np.mean(pred == lab[~fit]))
            dh = float(np.linalg.norm(Hb[:, i] - H, axis=1).mean())
            Uc = np.linalg.svd(C.T, full_matrices=False)[0][:, :2]
            row["along"].append(dict(index=i, lag=i - 11, eta2=between / tot, acc=acc, dh_break=dh,
                                     code_pr=code_pr(C)[0], _U=Uc))
        # does the 2-dim letter code stay in one subspace across the gap (a fixed slot) or move (shift register)?
        Ul = [x.pop("_U") for x in row["along"]]
        row["code2_overlap_consecutive_lags"] = [float(np.sum((Ul[q].T @ Ul[q + 1]) ** 2) / 2) for q in range(len(Ul) - 1)]
        row["code2_overlap_lag0_vs_read"] = float(np.sum((Ul[0].T @ Ul[-1]) ** 2) / 2)
        # letter-code subspace at the read position
        H = Hs[:, 15]
        mu = H.mean(0)
        C = np.stack([H[lab == c].mean(0) for c in pool]) - mu
        U, sv, _ = np.linalg.svd(C.T, full_matrices=False)
        e = sv ** 2 / np.sum(sv ** 2)
        row["code_sv"] = sv.tolist()
        row["code_pr"] = float(1 / np.sum(e ** 2))
        row["code_dims90"] = int(np.searchsorted(np.cumsum(e), 0.9) + 1)
        # readout alignment: fraction of the code's energy inside the readout's row space (top singular dirs of centred B)
        Ub, sb, _ = np.linalg.svd(Bc, full_matrices=False)
        r_b = int((sb > 0.05 * sb[0]).sum())
        row["code_in_readout"] = float(np.sum((Ub[:, :r_b].T @ U) ** 2 * sv ** 2) / np.sum(sv ** 2))
        row["readout_rank_rel05"] = r_b
        # patching at the read position: remove (ablate) / keep only the top-m code directions; logits from the patched state
        hfin, lg, sl = [np.asarray(x, np.float64) for x in batched(F["prefix"], [args[0], args[2], args[3]], X)]
        scale = np.exp(np.clip(lg, -60, 60) + sl)

        def bits_from(h):
            Z = (h @ B) * scale[:, None]
            Z = Z - Z.max(1, keepdims=True)
            lpz = Z - np.log(np.exp(Z).sum(1, keepdims=True))
            return float(-(lpz[np.arange(n), Y] / LN2).mean())

        # ablate: remove the top-m code directions of the state's deviation from the mean (h - P_m (h - mu));
        # keep: replace the letter-specific (class-centroid) part c(letter) by its projection onto the top-m code directions
        pos = {int(c): q for q, c in enumerate(pool)}
        cls_part = C[np.array([pos[int(x)] for x in lab])]
        pat = []
        for m in (1, 2, 3, 4, 6, 8, 12, 16, 25):
            P = U[:, :m] @ U[:, :m].T
            pat.append(dict(m=m, ablate=bits_from(hfin - (hfin - mu) @ P), keep=bits_from(hfin - cls_part + cls_part @ P)))
        row["bits_no_centroid_part"] = bits_from(hfin - cls_part)
        row["patch"] = pat
        row["U"] = U[:, :25].astype(np.float32)
        out["per_byte"].append(row)
    # overlap between the code subspaces of different source bytes at the gap state (window for k = 0: the state after the space)
    X = a[(s + DIST)[:, None] + np.arange(-16, 0)]
    _, Hs = batched(F["fwd_all"], args, X)
    H = np.asarray(Hs, np.float64)[:, 15]
    mu = H.mean(0)
    Us = []
    for j in range(NAMELEN):
        pool = UP if j == 0 else LO
        lab = X[:, 11 + j]
        C = np.stack([H[lab == c].mean(0) for c in pool]) - mu
        U, sv, _ = np.linalg.svd(C.T, full_matrices=False)
        k90 = int(np.searchsorted(np.cumsum(sv ** 2) / np.sum(sv ** 2), 0.9) + 1)
        Us.append((U[:, :k90], sv, k90))
    ov = np.zeros((NAMELEN, NAMELEN))
    for i in range(NAMELEN):
        for j in range(NAMELEN):
            ov[i, j] = float(np.sum((Us[i][0].T @ Us[j][0]) ** 2) / min(Us[i][2], Us[j][2]))
    out["gap_dims90"] = [u[2] for u in Us]
    out["gap_overlap"] = ov.tolist()
    out["gap_union_dims"] = int(np.linalg.matrix_rank(np.concatenate([u[0] for u in Us], 1), tol=0.3))
    for r_ in out["per_byte"]:
        r_["U"] = r_["U"].tolist()
    return out



# ============================================================================================ assemble
LEGS = ("A_in", "A_leg", "A_out", "B", "emb_c")
H26 = float(np.log2(26))
LEVELS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0)


def load_run(run):
    d = os.path.join(CACHE, run)
    P = [pickle.load(open(os.path.join(d, f), "rb")) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".pkl")]
    P.sort(key=lambda o: o["step"])
    Mn = [pickle.load(open(os.path.join(d, f), "rb")) for f in os.listdir(d) if f.startswith("min_") and f.endswith(".pkl")]
    Mn.sort(key=lambda o: o["step"])
    res = json.load(open(os.path.join(RESULTS, run, "result.json"))) if os.path.exists(os.path.join(RESULTS, run, "result.json")) else None
    return P, Mn, res


def finite_prefix(P):
    ok = [i for i, o in enumerate(P) if np.all(np.isfinite(o["bits"])) and np.all(np.isfinite(o["spec"]["A_in"]))]
    n = 0
    while n < len(P) and n in ok:
        n += 1
    return P[:n]


def t_cross(steps, y, level, up=True):
    """first step where y crosses level (log-time interpolation); None if never."""
    steps, y = np.asarray(steps, float), np.asarray(y, float)
    hit = np.flatnonzero(y >= level) if up else np.flatnonzero(y <= level)
    if not hit.size:
        return None
    i = hit[0]
    if i == 0:
        return float(steps[0])
    a, b = y[i - 1], y[i]
    f = (level - a) / (b - a) if b != a else 1.0
    lt = np.log(max(steps[i - 1], 1.0)) + f * (np.log(steps[i]) - np.log(max(steps[i - 1], 1.0)))
    return float(np.exp(lt))


def code_pr(C):
    s = np.linalg.svd(np.asarray(C, np.float64), compute_uv=False)
    e = s ** 2 / max(np.sum(s ** 2), 1e-30)
    return float(1 / np.sum(e ** 2)) if np.sum(s ** 2) > 0 else 0.0, float(np.sqrt(np.sum(s ** 2) / len(C)))


def analyse_run(run):
    P, Mn, res = load_run(run)
    n_all = len(P)
    P = finite_prefix(P)
    st = np.array([o["step"] for o in P], float)
    bits = np.array([o["bits"] for o in P])
    ctrl = np.array([o["bits_ctrl"] for o in P])
    btr = np.array([o["bits_tr"] for o in P])
    cost = np.array([o["cost"] for o in P])
    follow = np.array([o["follow"] for o in P])
    copy_bits = bits[:, 1:].mean(1)
    gain = H26 - copy_bits
    gain_k = H26 - bits  # per byte (k = 0 capital: vs log2 26 too)
    ccost = np.array([np.diag(c)[1:].mean() for c in cost])
    capcost = cost[:, 0, 1:].mean(1)
    other = np.array([np.mean([c[j, k] for j in range(1, NAMELEN) for k in range(1, NAMELEN) if j != k]) for c in cost])
    gfin = float(gain[-1])
    out = {"run": run, "n_ckpt": int(len(P)), "n_ckpt_all": int(n_all), "last_step": int(st[-1])}
    if res:
        out["diverged"] = bool(not np.isfinite(res["final"]["val"]["bpb"]))
        out["steps_done"] = res["steps_done"]
        cv = res["curve"]
        cs = np.array([c["step"] for c in cv], float)
        bpb = np.array([c["bpb"] for c in cv], float)
        out["t_first_drop"] = t_cross(cs[cs > 0], -bpb[cs > 0], -(6.1898 - 0.05))
        ch = np.array([c.get("charge_rel", [np.nan, np.nan]) for c in cv], float)
    # format escape (first-name lowercase letters: 6.19 -> 4.70 bits, not copyable) as the reference escape
    cl = ctrl[:, 1:].mean(1)
    out["t_format10"] = t_cross(st[1:], -cl[1:], -(6.19 - 0.1 * (6.19 - H26)))
    out["t_format90"] = t_cross(st[1:], -cl[1:], -(6.19 - 0.9 * (6.19 - H26)))
    out["levels"] = {f"gain>={L}": t_cross(st[1:], gain[1:], L) for L in LEVELS}
    out["levels_cost"] = {f"cost>={L}": t_cross(st[1:], ccost[1:], L) for L in LEVELS}
    out["levels_byte"] = {f"k{k}": {f"gain>={L}": t_cross(st[1:], gain_k[1:, k], L) for L in (0.1, 1.0, 2.0, 4.0)} for k in range(NAMELEN)}
    out["t_copy_onset"] = out["levels"]["gain>=0.1"]  # copied-letter bits below 4.60 (= 4.70 - 0.1)
    if gfin > 0.2:
        out["t_gain10pct"] = t_cross(st[1:], gain[1:], 0.1 * gfin)
        out["t_gain50pct"] = t_cross(st[1:], gain[1:], 0.5 * gfin)
        out["t_gain90pct"] = t_cross(st[1:], gain[1:], 0.9 * gfin)
        if out["t_gain10pct"] and out["t_gain90pct"]:
            out["width_dex_10_90"] = float(np.log10(out["t_gain90pct"] / out["t_gain10pct"]))
    if out["t_format10"] and out["t_format90"]:
        out["format_width_dex_10_90"] = float(np.log10(out["t_format90"] / out["t_format10"]))
    out["final"] = dict(step=int(st[-1]), bits=bits[-1].tolist(), copy_bits=float(copy_bits[-1]), gain=gfin,
                        copy_cost=float(ccost[-1]), cap_cost=float(capcost[-1]), other_letter_cost=float(other[-1]),
                        cost=cost[-1].tolist(), follow=follow[-1].tolist(), memorisation_gap_tr_minus_val=(btr[-1] - bits[-1]).tolist(),
                        ctrl=ctrl[-1].tolist(), bits_class=P[-1]["bits_class"].tolist())
    out["max_memorisation_gap"] = float(np.max(np.abs((btr - bits)[:, 1:].mean(1))))
    # ranks
    S0 = P[0]["spec"]
    thr = {l: 1.5 * float(S0[l].max()) for l in LEGS}
    rk = {l: np.array([(o["spec"][l] > thr[l]).sum() for o in P]) for l in LEGS}
    rr = {l: np.array([(o["spec"][l] > 0.05 * o["spec"][l][0]).sum() for o in P]) for l in LEGS}
    out["thr_bulk"] = thr

    def rank_at(t, R):
        if t is None:
            return None
        i = int(np.searchsorted(st, t))
        return {l: int(R[l][min(i, len(st) - 1)]) for l in LEGS}

    keyt = {"format10": out["t_format10"], "format90": out["t_format90"], "copy_onset": out["t_copy_onset"],
            "gain10pct": out.get("t_gain10pct"), "gain50pct": out.get("t_gain50pct"), "gain90pct": out.get("t_gain90pct"),
            "final": float(st[-1])}
    out["rank_bulk_at"] = {k: rank_at(t, rk) for k, t in keyt.items()}
    out["rank_rel05_at"] = {k: rank_at(t, rr) for k, t in keyt.items()}
    # increments (bulk rule) per leg: steps at which the rank count rises
    inc = {l: [float(st[i]) for i in range(1, len(st)) for _ in range(max(0, int(rk[l][i] - rk[l][i - 1])))] for l in LEGS}
    out["increments_bulk"] = {l: inc[l] for l in LEGS}
    out["last_increment_bulk"] = {l: (inc[l][-1] if inc[l] else None) for l in LEGS}
    # copy window: increments inside [gain10pct, gain90pct] vs an equal log-width window just before
    a_, b_ = out.get("t_gain10pct"), out.get("t_gain90pct")
    if a_ and b_:
        w = np.log(b_ / a_)
        pre = (a_ * np.exp(-w), a_)
        out["increments_in_copy_window"] = {l: int(sum(a_ <= t <= b_ for t in inc[l])) for l in LEGS}
        out["increments_in_pre_window"] = {l: int(sum(pre[0] <= t < pre[1] for t in inc[l])) for l in LEGS}
        post = (b_, b_ * np.exp(w))
        out["increments_in_post_window"] = {l: int(sum(post[0] < t <= post[1] for t in inc[l])) for l in LEGS}
        out["copy_window"] = [a_, b_]
        # spectral change across the copy window: log ratio of each SV (sorted) between the window ends
        ia, ib = int(np.searchsorted(st, a_)), min(int(np.searchsorted(st, b_)), len(st) - 1)
        ip = int(np.searchsorted(st, pre[0]))
        out["spec_change_copy_window"] = {l: dict(
            max_log10_ratio=float(np.max(np.log10((P[ib]["spec"][l] + 1e-12) / (P[ia]["spec"][l] + 1e-12))[:max(1, rk[l][ib])])),
            frob_log10_ratio=float(np.log10(np.linalg.norm(P[ib]["spec"][l]) / np.linalg.norm(P[ia]["spec"][l]))),
            pre_max_log10_ratio=float(np.max(np.log10((P[ia]["spec"][l] + 1e-12) / (P[ip]["spec"][l] + 1e-12))[:max(1, rk[l][ia])])))
            for l in LEGS}
        # subspace reuse: energy of the letter code (class centroids by source letter at the read position, k = 1..3, and the
        # gap state's code for j = 1..3) at gain90pct inside the A_out / A_in top-r subspace AT gain10pct (r = bulk rank then);
        # random baseline r / 64; and the rotation of that subspace across the window
        reuse = {}
        for leg in ("A_out", "A_in"):
            r = int(rk[leg][ia])
            Ua = P[ia]["spec"]["U_" + leg][:, :max(r, 1)].astype(np.float64)
            Ub = P[ib]["spec"]["U_" + leg][:, :max(int(rk[leg][ib]), 1)].astype(np.float64)
            fr = []
            for k in range(1, NAMELEN):
                C = np.asarray(P[ib]["cent"][k], np.float64)
                fr.append(float(np.sum((C @ Ua) ** 2) / np.sum(C ** 2)))
            frg = []
            for j in range(1, NAMELEN):
                C = np.asarray(P[ib]["cent_gap"][j], np.float64)
                frg.append(float(np.sum((C @ Ua) ** 2) / np.sum(C ** 2)))
            reuse[leg] = dict(rank_at_start=r, rank_at_end=int(rk[leg][ib]), random_baseline=r / P[ia]["spec"]["U_" + leg].shape[0],
                              code_read_frac_in_start_subspace=fr, code_gap_frac_in_start_subspace=frg,
                              subspace_overlap_start_end=float(np.sum((Ua.T @ Ub) ** 2) / Ua.shape[1]))
        out["subspace_reuse"] = reuse
    # letter-code size / dimension over time (read position, k = 1..3)
    pr = np.array([[code_pr(o["cent"][k])[0] for k in range(1, NAMELEN)] for o in P])
    amp = np.array([[code_pr(o["cent"][k])[1] for k in range(1, NAMELEN)] for o in P])
    wthn = np.array([[o["within"][k] for k in range(1, NAMELEN)] for o in P])
    # thinned time series for plotting (<= 220 points)
    idx = np.unique(np.round(np.linspace(0, len(P) - 1, min(220, len(P)))).astype(int))
    out["series"] = dict(step=st[idx].tolist(), bits=np.round(bits[idx], 4).tolist(), ctrl=np.round(ctrl[idx], 4).tolist(),
                         bits_train_names=np.round(btr[idx], 4).tolist(), copy_cost=np.round(ccost[idx], 4).tolist(),
                         cap_cost=np.round(capcost[idx], 4).tolist(), other_letter_cost=np.round(other[idx], 4).tolist(),
                         follow=np.round(follow[idx], 4).tolist(),
                         rank_bulk={l: rk[l][idx].tolist() for l in LEGS}, rank_rel05={l: rr[l][idx].tolist() for l in LEGS},
                         code_pr=np.round(pr[idx], 3).tolist(), code_amp=np.round(amp[idx], 5).tolist(),
                         code_within=np.round(wthn[idx], 5).tolist(),
                         sv={l: [np.round(P[i]["spec"][l], 5).tolist() for i in idx] for l in LEGS})
    # which A_out / A_in / B directions carry the letter code at the end, and when those directions were born
    out["code_directions"] = code_directions(P, st, thr, out)
    # eps-independent rule: the bulk thresholds of the eps = 0.1 seed-0 run (absolute SV levels), for comparing across eps
    ref = pickle.load(open(os.path.join(CACHE, RUNS[0][0], "ckpt_0.pkl"), "rb"))["spec"]
    thr_abs = {l: 1.5 * float(ref[l].max()) for l in LEGS}
    rka = {l: np.array([(o["spec"][l] > thr_abs[l]).sum() for o in P]) for l in LEGS}
    out["thr_abs"] = thr_abs
    out["rank_abs_at"] = {k: rank_at(t, rka) for k, t in keyt.items()}
    inca = {l: [float(st[i]) for i in range(1, len(st)) for _ in range(max(0, int(rka[l][i] - rka[l][i - 1])))] for l in LEGS}
    if a_ and b_:
        out["increments_abs_in_copy_window"] = {l: int(sum(a_ <= t <= b_ for t in inca[l])) for l in LEGS}
        out["increments_abs_in_pre_window"] = {l: int(sum(pre[0] <= t < pre[1] for t in inca[l])) for l in LEGS}
        out["increments_abs_in_post_window"] = {l: int(sum(post[0] < t <= post[1] for t in inca[l])) for l in LEGS}
    out["code_directions_abs"] = code_directions(P, st, thr_abs, out)
    out["series"]["rank_abs"] = {l: rka[l][idx].tolist() for l in LEGS}
    if Mn:
        Mn = [m for m in Mn if m["step"] <= st[-1]]
        out["minnorm"] = dict(step=[m["step"] for m in Mn], excess_norm=[(m["norm"] - m["norm_min"]) / m["norm"] for m in Mn],
                              rank_bulk={l: [int((m["spec_min"][l] > thr.get(l, 1.5 * Mn[0]["spec_min"][l].max())).sum()) for m in Mn]
                                         for l in ("A_in", "A_leg", "A_out", "B")})
    if res:
        out["charge_rel_at"] = {k: (ch[min(int(np.searchsorted(cs, t)), len(cs) - 1)].tolist() if t else None) for k, t in keyt.items()}
    return out




def code_directions(P, st, thr, out):
    """Letter code at the read position (class centroids by source letter, k = 1..3 pooled) at gain50pct, gain90pct and the last
    checkpoint: its energy over the CURRENT singular directions of A_out (states are written into A_out's column space), A_in (read
    by the next step) and centred B (read out), the fraction inside the current above-threshold subspace, and the fraction inside the
    above-threshold subspace that existed at the format escape (format90) / at the copy onset (gain >= 0.1) [U of that checkpoint,
    top rank_bulk columns]; random baseline r / chi."""
    res = {}
    idx = lambda t: min(int(np.searchsorted(st, t)), len(P) - 1) if t else None
    keyt = {"final": len(P) - 1, "gain50pct": idx(out.get("t_gain50pct")), "gain90pct": idx(out.get("t_gain90pct"))}
    refs = {"format90": idx(out.get("t_format90")), "copy_onset": idx(out.get("t_copy_onset"))}
    for tag, i in keyt.items():
        if i is None:
            continue
        C = np.concatenate([np.asarray(P[i]["cent"][k], np.float64) for k in range(1, NAMELEN)], 0)
        tot = float(np.sum(C ** 2))
        r_ = {"step": float(st[i])}
        for leg in ("A_out", "A_in", "B"):
            U = np.asarray(P[i]["spec"]["U_" + leg], np.float64)
            w = np.sum((C @ U) ** 2, 0) / tot
            rn = int((P[i]["spec"][leg] > thr[leg]).sum())
            d = dict(top_energy=[round(float(x), 4) for x in w[:16]], weighted_index=float(np.sum(w * np.arange(len(w)))),
                     rank_now=rn, frac_in_rank_now=float(w[:rn].sum()), random_now=rn / U.shape[0])
            for rt, j in refs.items():
                if j is None:
                    continue
                r0 = int((P[j]["spec"][leg] > thr[leg]).sum())
                U0 = np.asarray(P[j]["spec"]["U_" + leg], np.float64)[:, :max(r0, 1)]
                d[f"rank_at_{rt}"] = r0
                d[f"frac_in_subspace_at_{rt}"] = float(np.sum((C @ U0) ** 2) / tot) if r0 else 0.0
                d[f"random_{rt}"] = r0 / U.shape[0]
            r_[leg] = d
        res[tag] = r_
    return res


def cross_run(R):
    """timing vs log(1/eps) at fixed absolute levels; seed reproducibility."""
    out = {"eps_ratio_pred_log": float(np.log(1 / 0.01) / np.log(1 / 0.1))}
    keys = [f"gain>={L}" for L in LEVELS]

    def t(run, key):
        r = R.get(run)
        if r is None:
            return None
        if key in ("t_first_drop", "t_format10", "t_format90", "t_gain50pct"):
            return r.get(key)
        return r["levels"].get(key)

    ratios, seeds = {}, {}
    for key in ["t_first_drop", "t_format10", "t_format90"] + keys + ["t_gain50pct"]:
        rr = []
        for s in (0, 1):
            a, b = t(f"r3_s_h5c_eps0.1_s{s}", key), t(f"r3_s_h5c_eps0.01_s{s}", key)
            rr.append(b / a if a and b else None)
        ratios[key] = rr
        sd = []
        for e in ("0.1", "0.01"):
            a, b = t(f"r3_s_h5c_eps{e}_s0", key), t(f"r3_s_h5c_eps{e}_s1", key)
            sd.append(float(np.log10(b / a)) if a and b else None)
        seeds[key] = sd
    out["time_ratio_eps0.01_over_eps0.1_per_seed"] = ratios
    out["seed_log10_ratio_s1_over_s0_per_eps"] = seeds
    # delay of the copy onset after the format escape, and its eps ratio
    dl = {}
    for run, r in R.items():
        if r.get("t_copy_onset") and r.get("t_format90"):
            dl[run] = dict(onset_minus_format90=r["t_copy_onset"] - r["t_format90"], onset_over_format90=r["t_copy_onset"] / r["t_format90"])
    out["copy_delay"] = dl
    return out


def assemble():
    R = {}
    for run in [r for r, _, _ in RUNS] + [NOCLIP_RUN]:
        d = os.path.join(CACHE, run)
        if os.path.isdir(d) and sum(f.startswith("ckpt_") for f in os.listdir(d)) >= 20:
            R[run] = analyse_run(run)
    mechs = {}
    for f in sorted(os.listdir(CACHE)):
        if f.startswith("mech_") and f.endswith(".json"):
            m = json.load(open(os.path.join(CACHE, f)))
            for r_ in m["per_byte"]:
                r_.pop("U", None)
            mechs[f[5:-5]] = m
    z = np.load(os.path.join(CORP, CNAME + ".npz"))
    meta = json.loads(str(z["meta"]))
    o = {"corpus": meta, "config": cfg_of("r3_s_h5c_eps0.1_s0", 0.1, 0), "runs": R, "cross": cross_run(R), "mech": mechs,
         "ideal": dict(bits_per_copied_byte_copier=0.0, bits_per_copied_byte_noncopier=H26, copyable_bytes_per_line=NAMELEN,
                       gain_bits_per_line=NAMELEN * H26, gain_bits_per_byte=NAMELEN * H26 / meta["mean_line_bytes"])}
    o["_notes"] = notes(o)
    json.dump(o, open(OUT, "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    log("wrote", OUT)
    for n_ in o["_notes"]:
        print("-", n_)
    return o


def _f(x, fmt="{:.3g}"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def _k(x):
    return "n/a" if x is None else f"{x / 1000:.1f}k"


def notes(o):
    N = []
    cm, R, X = o["corpus"], o["runs"], o["cross"]
    main = [r for r, _, _ in RUNS if r in R]
    N.append(f"Corpus {CNAME}: '<Abcd> <Abcd> w w.' with {cm['name_types_total']} name types split 85/7.5/7.5 (train/val/test, "
             f"0 val/test names in train); a train name occurs {cm['train_occurrences_per_train_name']:.1f}x in the train array. "
             f"Ideal copier gain {NAMELEN}x{H26:.2f} = {NAMELEN * H26:.1f} bits/line = {o['ideal']['gain_bits_per_byte']:.2f} bits/byte; "
             f"held-out-vs-train-name gap on copied letters max |{max(R[r]['max_memorisation_gap'] for r in main):.3f}| bits over all "
             f"checkpoints -> no memorisation, copying is the only route.")
    if NOCLIP_RUN in R:
        r = R[NOCLIP_RUN]
        N.append(f"Recipe: plain SGD lr {LR}, chi 64, small balanced init. Without clipping lr {LR} diverged at {_k(r['last_step'])} in the "
                 f"middle of the copy rise (copied-letter gain {r['final']['gain']:.2f} bits); all main runs use global-norm clip {CLIP:g} "
                 f"(above the typical gradient norms 0.5-6.8): the clipped eps=0.1 seed-0 run reproduces the unclipped one up to 78k "
                 f"(val bpb 2.355 vs 2.362), so clipping only removes the late spike.")
    for run in main:
        r = R[run]
        fin = r["final"]
        N.append(f"{run}: format escape (first-name letters 6.19->4.70 bits) 10/90% at {_k(r['t_format10'])}/{_k(r['t_format90'])}; "
                 f"copy onset (gain>=0.1 bit) {_k(r['t_copy_onset'])}, 10/50/90% of final gain at {_k(r.get('t_gain10pct'))}/"
                 f"{_k(r.get('t_gain50pct'))}/{_k(r.get('t_gain90pct'))}, width {_f(r.get('width_dex_10_90'), '{:.3f}')} dex; "
                 f"final ({_k(fin['step'])}{', diverged' if r.get('diverged') else ''}) bits on repeated capital/b/c/d "
                 f"{'/'.join(f'{x:.3f}' for x in fin['bits'])}.")
    cap = []
    for run in main:
        lb = R[run]["levels_byte"]
        cap.append(f"{run[8:]} capital {_k(lb['k0']['gain>=0.1'])}->{_k(lb['k0']['gain>=4.0'])} vs letters b/c/d onset "
                   f"{'/'.join(_k(lb[f'k{k}']['gain>=0.1']) for k in (1, 2, 3))}")
    N.append("Per-byte copy onset (gain >= 0.1 -> >= 4 bits): " + "; ".join(cap) + ". At eps 0.1 the repeated capital is copied together "
             "with (slightly before) the letters; at eps 0.01 the letters are copied first and the capital is a separate, much later "
             "step (~1.7-2.0x the letter onset), so the letter-copy step does not need the capital.")
    w = [R[r].get("width_dex_10_90") for r in main if R[r].get("width_dex_10_90")]
    fw = [R[r].get("format_width_dex_10_90") for r in main if R[r].get("format_width_dex_10_90")]
    if w:
        N.append(f"Sharpness: copy 10-90% width {min(w):.3f}-{max(w):.3f} dex in log-time (single-exponential reference 0.313 dex; "
                 f"format escape {min(fw):.3f}-{max(fw):.3f} dex): an abrupt step, {0.313 / np.mean(w):.1f}x narrower than the reference.")
    rt = X["time_ratio_eps0.01_over_eps0.1_per_seed"]

    def rr(k):
        v = [x for x in rt.get(k, []) if x]
        return "/".join(f"{x:.2f}" for x in v) if v else "n/a"

    N.append(f"log(1/eps) clock (eps 0.01/0.1 time ratio per seed, predicted {X['eps_ratio_pred_log']:.1f} from step 0): first loss drop "
             f"{rr('t_first_drop')}, format 90% {rr('t_format90')}; copy gain>=0.1 {rr('gain>=0.1')}, >=1 {rr('gain>=1.0')}, "
             f">=4 {rr('gain>=4.0')}, 50% {rr('t_gain50pct')}.")
    dl = X.get("copy_delay", {})
    if dl:
        parts = []
        for s in (0, 1):
            a, b = dl.get(f"r3_s_h5c_eps0.1_s{s}"), dl.get(f"r3_s_h5c_eps0.01_s{s}")
            if a and b:
                parts.append(f"seed {s}: delay onset-format90 {a['onset_minus_format90'] / 1000:.1f}k vs {b['onset_minus_format90'] / 1000:.1f}k "
                             f"(ratio {b['onset_minus_format90'] / a['onset_minus_format90']:.2f}), onset/format90 {a['onset_over_format90']:.2f} vs "
                             f"{b['onset_over_format90']:.2f}")
        N.append("Relative to the format escape: " + "; ".join(parts) + ".")
    sd = X["seed_log10_ratio_s1_over_s0_per_eps"]
    N.append("Seed reproducibility (log10 t_s1/t_s0 at eps 0.1 / 0.01): format90 " +
             "/".join(_f(x, "{:+.3f}") for x in sd["t_format90"]) + ", copy onset " + "/".join(_f(x, "{:+.3f}") for x in sd["gain>=0.1"]) +
             ", gain>=1 " + "/".join(_f(x, "{:+.3f}") for x in sd["gain>=1.0"]) + ", 50% " + "/".join(_f(x, "{:+.3f}") for x in sd["t_gain50pct"]) + " dex.")
    for run in main:
        r = R[run]
        if "increments_in_copy_window" not in r:
            continue
        ra, rb = r["rank_bulk_at"]["gain10pct"], r["rank_bulk_at"]["gain90pct"]
        N.append(f"{run} ranks (bulk rule, A_in/A_leg/A_out/B/emb_c): format90 {list(r['rank_bulk_at']['format90'].values())}, "
                 f"copy 10% {list(ra.values())}, 90% {list(rb.values())}, end {list(r['rank_bulk_at']['final'].values())}; increments "
                 f"inside the copy window {list(r['increments_in_copy_window'].values())} vs equal log-window before "
                 f"{list(r['increments_in_pre_window'].values())} and after {list(r['increments_in_post_window'].values())}; max SV log10-change in window "
                 f"{'/'.join('%.2f' % r['spec_change_copy_window'][l]['max_log10_ratio'] for l in LEGS)} vs before "
                 f"{'/'.join('%.2f' % r['spec_change_copy_window'][l]['pre_max_log10_ratio'] for l in LEGS)}.")
        cd = r.get("code_directions", {})
        if cd.get("gain90pct") and cd.get("final"):
            g9, fi = cd["gain90pct"]["A_out"], cd["final"]["A_out"]
            N.append(f"{run} subspace (A_out, letter code at the read position): at 90% copy, {g9['frac_in_subspace_at_copy_onset']:.2f} of the "
                     f"code lies in the A_out subspace that was above threshold at the copy onset (rank {g9['rank_at_copy_onset']}, random "
                     f"{g9['random_copy_onset']:.2f}) and {g9['frac_in_subspace_at_format90']:.2f} in that of the format escape (rank "
                     f"{g9['rank_at_format90']}, random {g9['random_format90']:.2f}); {g9['frac_in_rank_now']:.2f} in the then-current rank "
                     f"{g9['rank_now']}; at the end {fi['frac_in_subspace_at_copy_onset']:.2f} / {fi['frac_in_rank_now']:.2f} (rank {fi['rank_now']}). "
                     f"Readout B at 90%: {cd['gain90pct']['B']['frac_in_subspace_at_copy_onset']:.2f} in the onset subspace (rank "
                     f"{cd['gain90pct']['B']['rank_at_copy_onset']}); A_in: {cd['gain90pct']['A_in']['frac_in_subspace_at_copy_onset']:.2f} "
                     f"(rank {cd['gain90pct']['A_in']['rank_at_copy_onset']}).")
        if "increments_abs_in_copy_window" in r and r["run"] != RUNS[0][0]:
            ca = r["code_directions_abs"].get("gain90pct", {}).get("A_out")
            N.append(f"{run} with the eps-independent (absolute, eps=0.1-seed-0) thresholds: ranks format90 "
                     f"{list(r['rank_abs_at']['format90'].values())}, copy 10% {list(r['rank_abs_at']['gain10pct'].values())}, 90% "
                     f"{list(r['rank_abs_at']['gain90pct'].values())}; increments in window {list(r['increments_abs_in_copy_window'].values())} "
                     f"vs before {list(r['increments_abs_in_pre_window'].values())} / after {list(r['increments_abs_in_post_window'].values())}"
                     + (f"; at 90% copy {ca['frac_in_subspace_at_copy_onset']:.2f} of the letter code lies in the A_out subspace present at "
                        f"onset (rank {ca['rank_at_copy_onset']}, random {ca['random_copy_onset']:.2f}), {ca['frac_in_rank_now']:.2f} in the "
                        f"current rank {ca['rank_now']}." if ca else "."))
        if "minnorm" in r:
            ex = r["minnorm"]["excess_norm"]
            ch = r.get("charge_rel_at", {}).get("copy_onset")
            N.append(f"{run} gauge: excess norm over the min-norm point max {max(ex):.3f}; charge drift (state, input) at copy onset "
                     f"{_f(ch[0], '{:.2f}') if ch else 'n/a'}/{_f(ch[1], '{:.2f}') if ch else 'n/a'}.")
    for run in main:
        r = R[run]
        f = r["final"]
        c = np.array(f["cost"])
        N.append(f"{run} end tests: breaking the earlier letter costs {'/'.join(f'{c[j, j]:.1f}' for j in range(1, NAMELEN))} bits on b/c/d "
                 f"and the prediction follows the written letter ({'/'.join(f'{x:.1f}' for x in f['follow'][1:])} bits); breaking the earlier "
                 f"capital costs {'/'.join(f'{c[0, k]:.2f}' for k in range(1, NAMELEN))} on b/c/d; breaking a non-corresponding earlier "
                 f"letter {f['other_letter_cost']:.2f} on average.")
    for key, m in o["mech"].items():
        pb = m["per_byte"]
        al = lambda r_: "/".join(f"{x['acc']:.2f}" for x in r_["along"])
        N.append(f"mech {key}: top-1 correct on repeated capital/b/c/d {'/'.join('%.3f' % r_['top1_true'] for r_ in pb)}; after "
                 f"writing a different letter at the source the top-1 prediction is that letter in {'/'.join('%.3f' % r_['top1_follows_written_letter'] for r_ in pb)} "
                 f"(median cost {'/'.join('%.1f' % r_['median_cost_break_source'] for r_ in pb)} bits); after breaking the earlier capital b/c/d stay "
                 f"top-1 in {'/'.join('%.3f' % r_['top1_true_after_capital_break'] for r_ in pb[1:])} (median cost "
                 f"{'/'.join('%.2f' % r_['median_cost_break_capital'] for r_ in pb[1:])} bits) -> positional copy.")
        N.append(f"mech {key}: letter code at the read position participation ratio "
                 f"{'/'.join('%.1f' % r_['code_pr'] for r_ in pb)} (capital/b/c/d), dims for 90% {'/'.join(str(r_['code_dims90']) for r_ in pb)}; "
                 f"keep-only-top-1 direction bits {'/'.join('%.2f' % r_['patch'][0]['keep'] for r_ in pb)} vs intact "
                 f"{'/'.join('%.2f' % r_['bits'] for r_ in pb)}, ablate-top-1 {'/'.join('%.2f' % r_['patch'][0]['ablate'] for r_ in pb)}; "
                 f"nearest-centroid decoding of the source letter along the gap (lag 0..4) b {al(pb[1])}, c {al(pb[2])}, d {al(pb[3])}; "
                 f"gap-state code dims {m['gap_dims90']} (union {m['gap_union_dims']}, max overlap between letter slots "
                 f"{max(m['gap_overlap'][i][j] for i in range(NAMELEN) for j in range(NAMELEN) if i != j):.2f}); the top-2 code plane of b moves "
                 f"along the gap (overlap between consecutive lags {'/'.join('%.2f' % x for x in pb[1]['code2_overlap_consecutive_lags'])}, "
                 f"source vs read {pb[1]['code2_overlap_lag0_vs_read']:.2f}).")
    return N


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "train":
        train(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "minnorm":
        minnorm(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    elif cmd == "mech":
        o = mech(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
        os.makedirs(CACHE, exist_ok=True)
        json.dump(o, open(os.path.join(CACHE, f"mech_{sys.argv[2]}_{o['step']}.json"), "w"))
        for r in o["per_byte"]:
            print(r["byte"], "bits", round(r["bits"], 3), "pr", round(r["code_pr"], 1), "d90", r["code_dims90"],
                  "along", [(x["lag"], round(x["eta2"], 3), round(x["acc"], 2)) for x in r["along"]],
                  "patch", [(x["m"], round(x["ablate"], 2), round(x["keep"], 2)) for x in r["patch"]])
        print("gap dims90", o["gap_dims90"], "union", o["gap_union_dims"], np.round(o["gap_overlap"], 2))
    elif cmd == "assemble":
        assemble()
    elif cmd == "measure":
        measure(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[4]) if len(sys.argv) > 4 else 1)
