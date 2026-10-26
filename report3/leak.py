"""Boundary leakage (2026-10-26; Fable/Astra review of the reset metric): how much of the word BEFORE a space/newline still reaches
the predictions AFTER it, in absolute terms, with valid perturbations.
python report3/leak.py RUN [npts] -> data/leak/<RUN>.json

For probe windows with a boundary b (space or newline, 4 <= b <= n-3) whose preceding word w = x[a:b] lies wholly in the window
(x[a-1] is a boundary, a >= 1), the word is replaced by R other words of the same length drawn from the pool's word frequencies
(so every perturbed history is a valid one). Per checkpoint and boundary type:
  before:   mean log centred-logit distance at t = b-1 (the last letter of the word; sensitivity to the word before the boundary)
  after:    the same at t = b (just after consuming the boundary) and t = b+1, b+2 (the next word's letters)
  kl:       mean KL(p(.|orig) || p(.|swap)) in bits at t = b, b+1, b+2 (predictive leakage; 0 at the optimum of an iid-word source)
  cost:     bits(own) - bits(mixture over the R swaps + orig) of the true next symbol at t = b..b+2: negative = the model pays for
            carrying the previous word across the boundary (on an iid-word source the optimum is 0).
"""
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", JAX_PLATFORMS="cpu",
                  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
if os.environ.get("LEAK_CORE"):
    os.sched_setaffinity(0, {int(os.environ["LEAK_CORE"])})
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

import ladder as L

NB, R, LN2 = 1500, 8, np.log(2)


def boundaries():
    _, meta, _ = L.ts_meta()
    voc = meta["vocab"]
    return voc.index(" "), voc.index("\n")


def word_table(pool, isb):
    """Words (maximal non-boundary runs bounded on both sides by boundaries) in the pool windows -> {len: (words [m, len], p [m])}."""
    out = {}
    P = np.asarray(pool[:200000], np.int64)
    B = isb[P]
    for ln in range(1, 8):
        rows = []
        for a in range(1, P.shape[1] - ln):
            m = B[:, a - 1] & B[:, a + ln] & ~B[:, a:a + ln].any(1)
            rows.append(P[m, a:a + ln])
        w = np.concatenate(rows)
        if not len(w):
            continue
        u, c = np.unique(w, axis=0, return_counts=True)
        out[ln] = (u, c / c.sum())
    return out


def build_probe(src, seed=5):
    S = L.parse_src(src)
    D = L.load_src(src)
    n, V = S["n"], L.src_V(S)
    sp, nl = boundaries()
    isb = np.zeros(max(V, 128), bool)
    isb[[sp, nl]] = True
    if S["kind"] == "enum":
        z = np.load(S["enum"])
        isb[:] = False
        isb[int(z["space"])] = True
        if "newline" in z.files:
            isb[int(z["newline"])] = True
            sp, nl = int(z["space"]), int(z["newline"])
    pool = np.load(os.path.join(L.src_dir(src), "pool.npy"), mmap_mode="r")
    WT = word_table(pool, isb)
    W = np.asarray(D["W"], np.int64)
    rng = np.random.default_rng(seed)
    X, meta = [], []
    for i in rng.permutation(len(W)):
        x = W[i, :n + 1]
        cand = [b for b in range(4, n - 2) if isb[x[b]] and not isb[x[b - 1]]]
        if not cand:
            continue
        b = cand[rng.integers(len(cand))]
        a = b - 1
        while a > 0 and not isb[x[a - 1]]:
            a -= 1
        ln = b - a
        if a < 1 or ln not in WT:
            continue
        u, p = WT[ln]
        orig = x[a:b]
        same = (u == orig).all(1)
        q = np.where(same, 0, p)
        if q.sum() <= 0:
            continue
        sel = rng.choice(len(u), R, p=q / q.sum())
        Xi = np.repeat(x[None], R + 1, 0)
        Xi[1:, a:b] = u[sel]
        X.append(Xi)
        meta.append((b, int(x[b] == nl)))
        if len(X) >= NB:
            break
    return np.stack(X), np.array(meta), n, V


def measure(model, p, X, meta, n, V):
    jnp = model.jnp
    pj = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
    Nb = len(X)
    lq = model.lp_all(pj, X.reshape(-1, X.shape[-1])[:, :n], V).reshape(Nb, R + 1, n, V)
    c = lq - lq.mean(-1, keepdims=True)
    d = np.linalg.norm(c[:, 1:] - c[:, :1], axis=-1) + 1e-30  # [Nb, R, n]
    pq = np.exp(lq)
    kl = (pq[:, :1] * (lq[:, :1] - lq[:, 1:])).sum(-1) / LN2  # [Nb, R, n]
    mix = np.log(pq.mean(1))  # [Nb, n, V]
    b = meta[:, 0]
    out = {}
    for typ, tn in ((0, "space"), (1, "newline")):
        m = meta[:, 1] == typ
        if m.sum() < 20:
            continue
        idx = np.flatnonzero(m)
        o = {"n": int(m.sum())}
        o["before"] = float(np.mean(np.log(d[idx, :, b[idx] - 1])))
        for k in range(3):
            t = b[idx] + k
            o[f"after{k}"] = float(np.mean(np.log(d[idx, :, t])))
            o[f"kl{k}"] = float(np.mean(kl[idx, :, t]))
            y = X[idx, 0, t + 1]
            own = -lq[idx, 0, t, y] / LN2
            mx = -mix[idx, t, y] / LN2
            o[f"cost{k}"] = float(np.mean(mx - own))
        out[tn] = o
    return out


def main():
    run = sys.argv[1]
    npts = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    cfg = L.run_cfg(run)
    src = L.src_of_cfg(cfg)
    model = L.Model(cfg)
    X, meta, n, V = build_probe(src)
    st = np.array(sorted(L.ckpt_steps(run)))
    st = st[st >= 1000]
    pick = sorted({int(st[np.argmin(abs(np.log(st) - np.log(x)))]) for x in np.exp(np.linspace(np.log(st[0]), np.log(st[-1]), npts))})
    rows = []
    for s in pick:
        r = dict(step=s, **measure(model, L.load_params(run, s), X, meta, n, V))
        rows.append(r)
        sp = r.get("space", {})
        L.log(run, s, "space before %.2f after %.2f kl0 %.3f cost0 %+.3f" % (sp.get("before", np.nan), sp.get("after0", np.nan),
                                                                              sp.get("kl0", np.nan), sp.get("cost0", np.nan)))
    os.makedirs(os.path.join(HERE, "data", "leak"), exist_ok=True)
    L.jdump(dict(run=run, src=src, nb=len(X), R=R, rows=rows), os.path.join(HERE, "data", "leak", run + ".json"))


if __name__ == "__main__":
    main()
