"""Non-local structure in the regime runs (report 3): how much of the model's prediction depends on bytes older than the last k,
when that dependence appears, what it is, and causal tests of two long-range candidates (quote state, name copying).

python report3/nonlocal.py prep                 CPU: contexts, matched/random resampled windows, intervention sets -> _dyn/nonlocal/sets.npz
python report3/nonlocal.py eval [run ...]       GPU (one small process): every checkpoint -> _dyn/nonlocal/<run>/*.npy (resumable)
python report3/nonlocal.py datasets             CPU: data-side oracles (Witten-Bell n-grams, empirical quote/copy statistics)
python report3/nonlocal.py rbias [run ...]      GPU: final checkpoints with R=64 resampled windows -> finite-R bias of the gains
python report3/nonlocal.py analyse              CPU -> report3/data/nonlocal.json  (module name is a Python keyword: run it, don't import it)
(default eval runs: the three SGD regime runs, the two Adam emergence runs, and the published Adam finals)

1. LOCAL vs NON-LOCAL. Contexts: 5,000 of the 20,000 unsup_quanta contexts (16 val bytes, predict byte 17; random subset, seed 7).
   For k in {1,2,3,4,8} and 'w' (suffix of length max(4, current word incl. its leading space): context older than BOTH the last 4
   bytes and the current word = cross-word information): f_k(c) = mean over R=16
   real 16-byte windows from val+test whose last k bytes equal those of c ("matched": real older context drawn from the data's own
   distribution given the suffix, no junction artefact; the context's own occurrence excluded) of the model's centred log-probs.
   Geometric (mean centred log-probs, renormalised) = the linear projection used for the decomposition N_k = f - f_k; arithmetic
   (mean probabilities) = the model's own k-local predictive distribution, for loss comparisons. 'random' variant = the literal
   recipe: prefix = first 16-k bytes of a random val window, then the last k bytes of c (junction artefacts included).
   Gain_k = loss(f_k) - loss(f) (bits on the true next byte) = bits the model gets from context older than k bytes.
2. Data side: interpolated Witten-Bell n-grams (ngram.py) on train with context 0..9 bytes, evaluated on the same contexts, and
   the empirical next-byte distribution of the matched windows (= order-(k+1) MLE on val+test).
3. QUOTES. Q: inside a quote at the prediction point with the opening '"' the ONLY quote byte in the window (d = bytes between it
   and the end); interventions: quote -> space; quote deleted (older byte shifted in). C: matched controls (same last 2 bytes, no
   quote byte in the window, outside quotes), intervention: insert '"' after a space at the matched distance (oldest byte dropped).
4. NAME COPY. P: last byte = a word-initial capital, and the same capital starts a word >= 4 bytes earlier in the window followed by
   a lowercase letter (the "copy" byte); intervention: that earlier capital replaced by another frequent capital.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_dyn", "nonlocal")
OUT = os.path.join(HERE, "data", "nonlocal.json")
SGD_RUNS = [f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")]
ADAM_RUNS = ["r3_a2adam_copy", "r3_a2adam_bal"]
FINALS = ["txt_mps_chi64_lr0.003_ce", "txt_mps_chi128_ce_lr0.001"]
N_MAIN, R, CTX_LEN = 5000, 16, 16
KS = (1, 2, 3, 4)
VARS = ("1", "2", "3", "4", "8", "w")
NVAR = len(VARS)
MIX = 1 + NVAR  # bits rows: 0 = f, 1.. = geometric f_v, MIX.. = mixture f_v; kl rows: 0.. geometric, NVAR.. mixture
LN2 = np.log(2.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ prep
def quote_state(a, ids):
    """state AFTER each byte: '"' toggles, “ opens, ” closes, <eos> resets (as unsup_quanta.Ctx)."""
    ev = np.where(np.isin(a, [ids['"'], ids["\x9c"], ids["\x9d"], ids["<eos>"]]))[0]
    st, cur = np.zeros(len(ev), np.int8), 0
    for j, i in enumerate(ev):
        b = a[i]
        cur = (1 - cur) if b == ids['"'] else (1 if b == ids["\x9c"] else 0)
        st[j] = cur
    k = np.searchsorted(ev, np.arange(len(a)), side="right") - 1
    state = np.where(k >= 0, st[np.maximum(k, 0)], 0).astype(np.int8)
    last_ev = np.where(k >= 0, ev[np.maximum(k, 0)], -1)
    return state, last_ev


def suffix_hashes(pool, L):
    P = np.uint64(1000003)
    H = np.zeros(len(pool) + 1, np.uint64)  # H[j] = code of pool[j-L:j]
    a = pool.astype(np.uint64) + np.uint64(1)
    for ell in range(1, L + 1):
        H[ell:] = H[ell:] + a[: len(pool) + 1 - ell] * (P ** np.uint64(ell - 1))
        H[:ell] = 0
    return H


def prep():
    import data as D
    t0 = time.time()
    arrs, meta = D.load_text()
    V = meta["vocab"]
    ids = {c: i for i, c in enumerate(V)}
    val, test = arrs["val"], arrs["test"]
    nv = len(val)
    pool = np.concatenate([val, test]).astype(np.int32)
    pos20 = D.text_eval_positions(val, CTX_LEN, 20000, seed=101)
    rng = np.random.default_rng(7)
    sel = np.sort(rng.choice(20000, N_MAIN, replace=False))
    pos = pos20[sel]
    X = val[pos[:, None] + np.arange(-16, 0)].astype(np.int32)
    Y = val[pos].astype(np.int32)
    sp = np.isin(X, [ids[" "], ids["\n"], ids["<eos>"]])
    rev = sp[:, ::-1]
    wordpos = np.where(rev.any(1), rev.argmax(1), 16)
    Lw = np.where(wordpos <= 14, np.maximum(wordpos + 1, 4), 0)
    # ---- matched windows
    valid_end = np.arange(16, len(pool) + 1)
    valid_end = valid_end[~((valid_end > nv) & (valid_end < nv + 16))]
    W = {v: np.zeros((N_MAIN, R, 16), np.int32) for v in VARS}
    nmatch = {v: np.zeros(N_MAIN, np.int64) for v in VARS}
    for L in range(1, 16):
        need_k = [str(L)] if L in KS + (8,) else []
        cw = np.where(Lw == L)[0]
        if not need_k and len(cw) == 0:
            continue
        H = suffix_hashes(pool, L)
        keys = H[valid_end]
        o = np.argsort(keys, kind="stable")
        sk = keys[o]
        for v in need_k + (["w"] if len(cw) else []):
            cs = np.arange(N_MAIN) if v != "w" else cw
            q = H[pos[cs]]
            lo, hi = np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right")
            for c, a_, b_ in zip(cs, lo, hi):
                n = b_ - a_
                cand = valid_end[o[a_ + rng.choice(n, size=min(n, 4 * R), replace=False)]] if n > 0 else np.zeros(0, int)
                cand = cand[np.abs(cand - pos[c]) >= 16]
                nmatch[v][c] = max(n - 1, 0)
                if len(cand) == 0:
                    js = np.full(R, pos[c])
                else:
                    js = cand[:R] if len(cand) >= R else rng.choice(cand, R, replace=True)
                W[v][c] = pool[js[:, None] + np.arange(-16, 0)]
        log("L", L, "done", f"{time.time() - t0:.0f}s")
    for c in np.where(Lw == 0)[0]:
        W["w"][c] = X[c]
    for v in VARS:
        k = int(v) if v != "w" else None
        if k:
            assert (W[v][:, :, -k:] == X[:, None, -k:]).all()
    # ---- random-prefix variant
    rp = D.text_eval_positions(val, CTX_LEN, N_MAIN * R, seed=202)
    rng.shuffle(rp)
    RW = val[rp[:, None] + np.arange(-16, 0)].reshape(N_MAIN, R, 16).astype(np.int32)
    Wr = {}
    for k in KS:
        w = RW.copy()
        w[:, :, 16 - k:] = X[:, None, 16 - k:]
        Wr[k] = w
    # ---- quote sets
    state, last_ev = quote_state(val, ids)
    qb = np.isin(val, [ids['"'], ids["\x9c"], ids["\x9d"]]).astype(np.int32)
    cq = np.concatenate([[0], np.cumsum(qb)])  # number of quote bytes in val[a:b] = cq[b]-cq[a]
    pp = np.arange(17, nv)
    nq16 = cq[pp] - cq[pp - 16]
    nq17 = cq[pp] - cq[pp - 17]
    inq = state[pp - 1] == 1
    lq = last_ev[pp - 1]
    d = pp - 1 - lq
    isq = (lq >= 0) & (val[np.maximum(lq, 0)] == ids['"'])
    qok = inq & isq & (nq17 == 1) & (d <= 15) & (d >= 0)
    punct = np.isin(val[pp - 1], [ids[c] for c in ".,!?"])
    Qsel = []
    for nm, m, n in (("punct", qok & punct & (d >= 4), 1500), ("other", qok & ~punct & (d >= 4), 1500), ("near", qok & (d <= 3), 500)):
        cand = pp[m]
        Qsel.append((nm, np.sort(rng.choice(cand, min(n, len(cand)), replace=False))))
        log("quote set", nm, len(cand), "available")
    Qp = np.concatenate([s for _, s in Qsel])
    Qgrp = np.concatenate([[nm] * len(s) for nm, s in Qsel])
    Qd = Qp - 1 - last_ev[Qp - 1]
    QX = val[Qp[:, None] + np.arange(-16, 0)].astype(np.int32)
    QXs = QX.copy()
    QXs[np.arange(len(Qp)), 15 - Qd] = ids[" "]
    QXd = np.zeros_like(QX)
    for i, (p, dd) in enumerate(zip(Qp, Qd)):
        w = val[p - 17:p].astype(np.int32)
        QXd[i] = np.delete(w, 16 - dd)
    assert (QX[np.arange(len(Qp)), 15 - Qd] == ids['"']).all()
    # controls: same last 2 bytes, no quote byte in the 17-byte span, outside quotes
    cok = (nq17 == 0) & (state[pp - 1] == 0)
    big = val[pp - 2].astype(np.int64) * 100 + val[pp - 1]
    cpos = pp[cok]
    cbig = big[cok]
    o = np.argsort(cbig, kind="stable")
    cpos, cbig = cpos[o], cbig[o]
    letters = np.array([c.isalpha() and c.isascii() for c in V])
    Cp, Cs, Cmiss = np.zeros(len(Qp), np.int64), np.zeros(len(Qp), np.int64), 0
    for i, (p, dd) in enumerate(zip(Qp, Qd)):
        b = val[p - 2] * 100 + val[p - 1]
        a_, b_ = np.searchsorted(cbig, b, "left"), np.searchsorted(cbig, b, "right")
        best = None
        for t in rng.permutation(np.arange(a_, b_))[:200]:
            w = val[cpos[t] - 16:cpos[t]]
            ss = np.where((w[:-1] == ids[" "]) & letters[w[1:]])[0]
            ss = ss[(ss >= 1) & (ss <= 14)]
            if len(ss) == 0:
                continue
            s = ss[np.argmin(np.abs((15 - ss) - max(dd, 1)))]
            if best is None or abs((15 - s) - dd) < abs((15 - best[1]) - dd):
                best = (cpos[t], s)
            if abs((15 - s) - dd) <= 1:
                break
        if best is None:
            Cmiss += 1
            best = (cpos[rng.integers(len(cpos))], 7)
        Cp[i], Cs[i] = best
    CX = val[Cp[:, None] + np.arange(-16, 0)].astype(np.int32)
    CXi = np.zeros_like(CX)
    for i, (w, s) in enumerate(zip(CX, Cs)):
        CXi[i] = np.concatenate([w[1:s + 1], [ids['"']], w[s + 1:]])
    Cd = 15 - Cs
    log("controls", len(Cp), "missing", Cmiss, "median |d_ctrl - d_q|", float(np.median(np.abs(Cd - Qd))))
    # ---- name-copy set
    caps = np.array([c.isupper() and c.isascii() and c.isalpha() for c in V])
    lower = np.array([c.islower() and c.isascii() and c.isalpha() for c in V])
    bnd = np.zeros(len(V), bool)
    bnd[[ids[" "], ids["\n"], ids['"'], ids["<eos>"]]] = True
    cand = pp[caps[val[pp - 1]] & bnd[val[pp - 2]]]
    Wc = val[cand[:, None] + np.arange(-16, 0)]
    Pp, Pi = [], []
    for p, w in zip(cand, Wc):
        ii = [i for i in range(1, 12) if w[i] == w[15] and bnd[w[i - 1]] and lower[w[i + 1]]]
        if ii:
            Pp.append(p)
            Pi.append(ii[-1])  # most recent earlier occurrence
    Pp, Pi = np.array(Pp), np.array(Pi)
    log("copy set available", len(Pp))
    take = np.sort(rng.choice(len(Pp), min(2000, len(Pp)), replace=False))
    Pp, Pi = Pp[take], Pi[take]
    PX = val[Pp[:, None] + np.arange(-16, 0)].astype(np.int32)
    Pcopy = PX[np.arange(len(Pp)), Pi + 1]
    capf = np.bincount(val, minlength=len(V)) * caps
    top_caps = np.argsort(-capf)[:12]
    PXb = PX.copy()
    for i in range(len(Pp)):
        alt = [c for c in top_caps if c != PX[i, 15]]
        PXb[i, Pi[i]] = rng.choice(alt)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "sets.npz"), sel=sel, pos=pos, X=X, Y=Y, wordpos=wordpos, Lw=Lw,
             **{f"W_{v}": W[v] for v in VARS}, **{f"n_{v}": nmatch[v] for v in VARS}, **{f"Wr_{k}": Wr[k] for k in KS},
             Qp=Qp, Qgrp=Qgrp, Qd=Qd, QX=QX, QXs=QXs, QXd=QXd, QY=val[Qp].astype(np.int32),
             Cp=Cp, Cd=Cd, CX=CX, CXi=CXi, CY=val[Cp].astype(np.int32),
             Pp=Pp, Pi=Pi, PX=PX, PXb=PXb, PY=val[Pp].astype(np.int32), Pcopy=Pcopy)
    log("prep done", f"{time.time() - t0:.0f}s", {v: float(np.median(nmatch[v])) for v in VARS})


# ============================================================================================ eval (GPU)
def iv_blocks(S):
    """intervention sequences in a fixed order -> (matrix, {name: slice})."""
    names = ("QX", "QXs", "QXd", "CX", "CXi", "PX", "PXb")
    M, sl, a = [], {}, 0
    for nm in names:
        M.append(S[nm])
        sl[nm] = (a, a + len(S[nm]))
        a += len(S[nm])
    return np.concatenate(M), sl


def ckpts_of(run):
    d = os.path.join(RESULTS, run)
    st = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))
    if st:
        return [(s, os.path.join(d, f"ckpt_{s}.npz")) for s in st]
    return [(-1, os.path.join(d, "params.npz"))]


def eval_runs(runs):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
    import jax
    import jax.numpy as jnp
    S = dict(np.load(os.path.join(CACHE, "sets.npz")))
    IV, _ = iv_blocks(S)
    Vn = 73

    def fwd(A, B, emb, h0, X):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1), emb.dtype), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        leafn, leaf_logn = L / n[:, None], jnp.log(n)
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0], emb.dtype)

        def f(c, x):
            h, s = c
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            return (v / vn[:, None], s + jnp.log(vn) + leaf_logn[x]), None

        (h, s), _ = jax.lax.scan(f, (h, s), X.T)
        Z = (h @ B) * jnp.exp(jnp.clip(s, -60.0, 60.0))[:, None]
        lp = Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)
        return lp, h

    fwd_j = jax.jit(fwd)

    @jax.jit
    def fwd_mean(A, B, emb, h0, X):
        lp, h = fwd(A, B, emb, h0, X)
        lp = lp.reshape(-1, R, lp.shape[-1])
        geo = lp.mean(1)
        geo = geo - jax.scipy.special.logsumexp(geo, axis=1, keepdims=True)
        mix = jax.scipy.special.logsumexp(lp, axis=1) - jnp.log(float(R))
        return geo, mix, h.reshape(-1, R, h.shape[-1]).mean(1)

    CH = 1000  # contexts per call (x R sequences)
    X, Y = S["X"], S["Y"]
    ar = np.arange(N_MAIN)

    def bits(lp):
        return -lp[ar, Y] / LN2

    def kl(lp, lq):
        return (np.exp(lp) * (lp - lq)).sum(1) / LN2

    for run in runs:
        ck = ckpts_of(run)
        T = len(ck)
        d = os.path.join(CACHE, run)
        os.makedirs(d, exist_ok=True)
        steps = [s for s, _ in ck]
        shapes = dict(f=((T, N_MAIN, Vn), np.float32), N=((T, len(VARS), N_MAIN, Vn), np.float16), bits=((T, 1 + 2 * NVAR, N_MAIN), np.float32),
                      kl=((T, 2 * NVAR, N_MAIN), np.float32), rbits=((T, 8, N_MAIN), np.float32), rkl=((T, 8, N_MAIN), np.float32),
                      hb=((T, 4, N_MAIN, 64), np.float16), iv=((T, len(IV), Vn), np.float16))
        mm, fresh = {}, not os.path.exists(os.path.join(d, "progress.json"))
        for nm, (shp, dt) in shapes.items():
            fn = os.path.join(d, f"{nm}.npy")
            mm[nm] = np.lib.format.open_memmap(fn, "w+" if fresh else "r+", dt, shp)
        prog = dict(steps=steps, done=[False] * T) if fresh else json.load(open(os.path.join(d, "progress.json")))
        assert prog["steps"] == steps
        t0 = time.time()
        for i, (st, fn) in enumerate(ck):
            if prog["done"][i]:
                continue
            z = np.load(fn)
            p = [jnp.asarray(np.asarray(z[str(j)], np.float32)) for j in range(4)]
            chi = p[0].shape[0]
            lp, h = (np.asarray(a) for a in fwd_j(*p, jnp.asarray(X)))
            f = lp - lp.mean(1, keepdims=True)
            mm["f"][i] = f
            b = np.zeros((1 + 2 * NVAR, N_MAIN), np.float32)
            kk = np.zeros((2 * NVAR, N_MAIN), np.float32)
            b[0] = bits(lp)
            hb = np.zeros((4, N_MAIN, 64), np.float16)
            if chi == 64:
                hb[0] = h
            for j, v in enumerate(VARS):
                G, Mx, Hb = [], [], []
                for a in range(0, N_MAIN, CH):
                    g, m_, hh = fwd_mean(*p, jnp.asarray(S[f"W_{v}"][a:a + CH].reshape(-1, 16)))
                    G.append(np.asarray(g))
                    Mx.append(np.asarray(m_))
                    Hb.append(np.asarray(hh))
                g, m_ = np.concatenate(G), np.concatenate(Mx)
                mm["N"][i, j] = (f - (g - g.mean(1, keepdims=True))).astype(np.float16)
                b[1 + j], b[MIX + j] = bits(g), bits(m_)
                kk[j], kk[NVAR + j] = kl(lp, g), kl(lp, m_)
                if chi == 64 and v in ("3", "4", "w"):
                    hb[1 + ("3", "4", "w").index(v)] = np.concatenate(Hb)
            mm["bits"][i], mm["kl"][i], mm["hb"][i] = b, kk, hb
            rb = np.zeros((8, N_MAIN), np.float32)
            rk = np.zeros((8, N_MAIN), np.float32)
            for j, k in enumerate(KS):
                G, Mx = [], []
                for a in range(0, N_MAIN, CH):
                    g, m_, _ = fwd_mean(*p, jnp.asarray(S[f"Wr_{k}"][a:a + CH].reshape(-1, 16)))
                    G.append(np.asarray(g))
                    Mx.append(np.asarray(m_))
                g, m_ = np.concatenate(G), np.concatenate(Mx)
                rb[j], rb[4 + j] = bits(g), bits(m_)
                rk[j], rk[4 + j] = kl(lp, g), kl(lp, m_)
            mm["rbits"][i], mm["rkl"][i] = rb, rk
            L = [np.asarray(fwd_j(*p, jnp.asarray(IV[a:a + 16000]))[0]) for a in range(0, len(IV), 16000)]
            mm["iv"][i] = np.concatenate(L).astype(np.float16)
            prog["done"][i] = True
            if i % 10 == 0 or i == T - 1:
                for m in mm.values():
                    m.flush()
                json.dump(prog, open(os.path.join(d, "progress.json"), "w"))
                log(run, i, st, f"bits {b[0].mean():.3f}", "gain_k(mix) " + " ".join(f"{(b[MIX + j] - b[0]).mean():.3f}" for j in range(NVAR)),
                    f"{time.time() - t0:.0f}s")
        for m in mm.values():
            m.flush()
        json.dump(prog, open(os.path.join(d, "progress.json"), "w"))
        log(run, "done")


# ============================================================================================ data side (CPU)
def ent_from_counts(c):
    """conditional entropy (bits) of the last axis given the others, from a count array [..., V]; plus per-row totals."""
    n = c.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(c > 0, c * np.log2(c / np.maximum(n, 1)), 0).sum()
    return float(h / c.sum())


def datasets():
    import data as D
    from ngram import NGram
    t0 = time.time()
    arrs, meta = D.load_text()
    V = meta["vocab"]
    nV = len(V)
    ids = {c: i for i, c in enumerate(V)}
    S = dict(np.load(os.path.join(CACHE, "sets.npz")))
    tr = arrs["train"].astype(np.int64)
    out = {}
    # ---- Witten-Bell n-grams on the main contexts, the quote and copy sets
    ng = NGram(tr, nV, 10)
    full = ng.tables
    log("ngram built", f"{time.time() - t0:.0f}s")
    evs = dict(main=(S["X"], S["Y"]), QX=(S["QX"], S["QY"]), QXd=(S["QXd"], S["QY"]), CX=(S["CX"], S["CY"]), CXi=(S["CXi"], S["CY"]),
               PX=(S["PX"], S["PY"]), PXb=(S["PXb"], S["PY"]))
    NGB = {}
    NGP = {}
    for nm, (x, y) in evs.items():
        B = np.zeros((10, len(y)), np.float32)
        Pk = []
        for k in range(10):
            ng.tables = full[:k]
            P = ng.predict(x[:, 16 - k:].astype(np.int64)) if k > 0 else np.tile(ng.uni, (len(y), 1))
            B[k] = -np.log2(P[np.arange(len(y)), y])
            Pk.append(P.astype(np.float32))
        NGB[nm] = B
        NGP[nm] = np.stack(Pk)
    ng.tables = full
    log("ngram eval done", f"{time.time() - t0:.0f}s")
    # ---- empirical quote statistics on train: H(next | last k) - H(next | last k, inQ), k = 1..4
    state, last_ev = quote_state(tr, ids)
    inq = np.zeros(len(tr), np.int8)
    inq[1:] = state[:-1]  # state at the prediction point of position i (after byte i-1)
    qinfo = {}
    for k in (1, 2, 3, 4):
        code = np.zeros(len(tr) - k, np.int64)
        for i in range(k):
            code = code * nV + tr[i:len(tr) - k + i]
        nxt = tr[k:]
        q = inq[k:]
        far = (np.arange(k, len(tr)) - 1 - last_ev[np.arange(k, len(tr)) - 1]) >= k  # last quote event older than the last k bytes
        res = {}
        for nm, m in (("all", np.ones(len(nxt), bool)), ("event_beyond_k", far)):
            c1 = code[m] * nV + nxt[m]
            c2 = (code[m] * 2 + q[m]) * nV + nxt[m]
            def H(cc):
                u, cnt = np.unique(cc, return_counts=True)
                ctx = u // nV
                cu, st = np.unique(ctx, return_index=True)
                tot = np.add.reduceat(cnt, st)
                tot_r = np.repeat(tot, np.diff(np.append(st, len(u))))
                return float(-(cnt * np.log2(cnt / tot_r)).sum() / cnt.sum())
            h1, h2 = H(c1), H(c2)
            res[nm] = dict(H_next_given_lastk=h1, H_next_given_lastk_inQ=h2, info_bits=h1 - h2, frac_positions=float(m.mean()),
                           frac_inQ=float(q[m].mean()))
        qinfo[str(k)] = res
        log("quote info k", k, res)
    out["quote_info_train"] = qinfo
    # last-3 conditional tables with quote state -> data-ideal intervention effects on the Q / C sets
    k = 3
    code = np.zeros(len(tr) - k, np.int64)
    for i in range(k):
        code = code * nV + tr[i:len(tr) - k + i]
    cnt = np.bincount((code * 2 + inq[k:]) * nV + tr[k:], minlength=nV ** 3 * 2 * nV).reshape(nV ** 3, 2, nV).astype(np.float64)
    def pq(x, s):
        c = (x[:, -3] * nV + x[:, -2]) * nV + x[:, -1]
        a = cnt[c, s]
        b = cnt[c].sum(1)
        p = (a + 0.5 * b / np.maximum(b.sum(1, keepdims=True), 1) * 1.0 + 1e-3) / (a.sum(1, keepdims=True) + 0.5 + 73e-3)
        return p / p.sum(1, keepdims=True)
    qx, qy = S["QX"], S["QY"]
    pin, pout = pq(qx, 1), pq(qx, 0)
    ar = np.arange(len(qy))
    out["quote_ideal_Q"] = dict(dbits_true=(np.log2(pin[ar, qy]) - np.log2(pout[ar, qy])).tolist(),
                                kl_in_out=(pin * np.log2(pin / pout)).sum(1).tolist(), p_quote_in=pin[:, ids['"']].tolist(),
                                p_quote_out=pout[:, ids['"']].tolist())
    cx_, cy = S["CX"], S["CY"]
    pin, pout = pq(cx_, 1), pq(cx_, 0)
    out["quote_ideal_C"] = dict(dbits_true=(np.log2(pin[ar, cy]) - np.log2(pout[ar, cy])).tolist(),
                                kl_in_out=(pout * np.log2(pout / pin)).sum(1).tolist(), p_quote_in=pin[:, ids['"']].tolist(),
                                p_quote_out=pout[:, ids['"']].tolist())
    np.savez(os.path.join(CACHE, "data_side.npz"), **{f"ngbits_{k}": v for k, v in NGB.items()},
             **{f"ngp_{k}": v for k, v in NGP.items() if k != "main"}, ngp_main=NGP["main"][[0, 1, 2, 3, 4, 6, 9]])
    json.dump(out, open(os.path.join(CACHE, "data_side.json"), "w"))
    log("datasets done", f"{time.time() - t0:.0f}s")


# ============================================================================================ analysis (CPU)
class Shim:
    """minimal RunData stand-in for unsup_quanta's kernel-space routines."""

    def __init__(self, steps, Lmean):
        self.steps = np.asarray(steps, float)
        self.T = len(self.steps)
        self.tau = np.log10(np.maximum(self.steps, 1.0))
        self.Lm = Lmean

    def t_first(self, drop=0.02):
        return int(np.argmax(self.Lm < self.Lm[0] - drop))

    def idx(self, step):
        return int(np.argmin(np.abs(self.steps - step)))


def smooth_log(y, tau, sig=0.04):
    ok = np.isfinite(tau)
    W = np.exp(-(tau[:, None] - tau[None, :]) ** 2 / (2 * sig ** 2))
    W /= W.sum(1, keepdims=True)
    return W @ y


def tq(y, steps, qs=(0.1, 0.5, 0.9), ref=None):
    """first step where y >= q * ref (ref = mean of the last 5 values)."""
    ref = float(np.mean(y[-5:])) if ref is None else ref
    out = {}
    for q in qs:
        hit = np.where(y >= q * ref)[0]
        out[f"t{int(q * 100)}"] = float(steps[hit[0]]) if len(hit) and ref > 0 else None
    return out


def regrowth(y, steps):
    """after the transient: global min of y (after the first drop), then t50 of the rise from that min to the final value."""
    j = int(np.argmin(y))
    yf = float(np.mean(y[-3:]))
    tl = np.log10(np.maximum(steps, 1))
    jr = int(np.searchsorted(tl, tl[-1] - 0.15))
    rising = bool(y[-1] - y[jr] > 0.1 * max(abs(yf), 1e-9))
    if yf <= y[j]:
        return dict(min=float(y[j]), at_min=float(steps[j]), final=yf, t50_from_min=None, rising_at_end=rising)
    hit = np.where((np.arange(len(y)) > j) & (y >= y[j] + 0.5 * (yf - y[j])))[0]
    hit90 = np.where((np.arange(len(y)) > j) & (y >= y[j] + 0.9 * (yf - y[j])))[0]
    return dict(min=float(y[j]), at_min=float(steps[j]), final=yf, t50_from_min=float(steps[hit[0]]) if len(hit) else None,
                t90_from_min=float(steps[hit90[0]]) if len(hit90) else None, rising_at_end=rising)


def kst(s):
    if s is None:
        return "—"
    return f"{s / 1000:.1f}k" if s < 100000 else f"{s / 1000:.0f}k"


def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


class Main:
    def __init__(self):
        import unsup_quanta as U
        self.U = U
        self.S = dict(np.load(os.path.join(CACHE, "sets.npz")))
        self.cx = U.Ctx()
        sel = self.S["sel"]
        self.f = {k: v[sel] for k, v in self.cx.f.items()}
        self.names = self.cx.names
        self.inner = self.cx.inner
        X, Y = self.S["X"], self.S["Y"]
        V = self.cx.vocab
        txt = ["".join(self.inner[b] for b in x) for x in X]
        wp = self.S["wordpos"]
        # features of the OLDER context (beyond the last 4 bytes): lag-4..7 bytes, the previous word, the quote distance
        for j in range(4, 8):
            self.f[f"lag{j}"] = X[:, -1 - j]
        pw = []
        for t, w_ in zip(txt, wp):
            head = t[:16 - min(w_, 16)].rstrip(" ↵¶")
            toks = head.replace("↵", " ").split(" ")
            pw.append(toks[-1] if len(toks) >= 2 and toks[-1] else "<none>")
        self.f["prev_word"] = np.unique(np.array(pw), return_inverse=True)[1]
        self.f["qdist"] = np.minimum(qdist_feature(self), 16)
        self.older_feats = ("lag4", "lag5", "lag6", "lag7", "prev_word", "qdist", "since_sent", "in_quote", "word")
        self.groups = {
            "all": np.ones(N_MAIN, bool),
            "in_quote": self.f["in_quote"] == 1,
            "once_upon (window has 'nce upon')": np.array(["nce upon" in t for t in txt]),
            "after '.'": X[:, -1] == V.index("."),
            "after ',' / '!' / '?'": np.isin(X[:, -1], [V.index(c) for c in ",!?"]),
            "word start (last byte space)": X[:, -1] == V.index(" "),
            "in word, typed 1-3 letters": (wp >= 1) & (wp <= 3),
            "in word, typed >= 4 letters": (wp >= 4) & (wp < 16),
        }

    def s(self, c, k):
        x = self.S["X"][c]
        k = int(k) if k != "w" else int(self.S["Lw"][c])
        return "".join(self.inner[b] for b in x[:16 - k]) + "|" + "".join(self.names[b] for b in x[16 - k:]) + "|→" + self.names[self.S["Y"][c]]


def load_run(run):
    d = os.path.join(CACHE, run)
    prog = json.load(open(os.path.join(d, "progress.json")))
    done = np.array(prog["done"])
    r = dict(run=run, steps=np.array(prog["steps"], float)[done], done=done)
    for nm in ("bits", "kl", "rbits", "rkl"):
        r[nm] = np.load(os.path.join(d, f"{nm}.npy"), mmap_mode="r")[done]
    for nm in ("f", "N", "hb", "iv"):
        r[nm] = np.load(os.path.join(d, f"{nm}.npy"), mmap_mode="r")
    r["ix"] = np.where(done)[0]
    return r


def gains(r, M, data):
    """time series and final values of the non-local gain."""
    b, kl = np.asarray(r["bits"]), np.asarray(r["kl"])
    rb = np.asarray(r["rbits"])
    out = dict(steps=r["steps"], bits=b[:, 0].mean(1))
    for j, v in enumerate(VARS):
        out[f"gain_mix_{v}"] = (b[:, MIX + j] - b[:, 0]).mean(1)
        out[f"gain_geo_{v}"] = (b[:, 1 + j] - b[:, 0]).mean(1)
        out[f"kl_mix_{v}"] = kl[:, NVAR + j].mean(1)
        out[f"kl_geo_{v}"] = kl[:, j].mean(1)
        out[f"loss_mix_{v}"] = b[:, MIX + j].mean(1)
    for j, k in enumerate(KS):
        out[f"rgain_mix_{k}"] = (rb[:, 4 + j] - b[:, 0]).mean(1)
        out[f"rgain_geo_{k}"] = (rb[:, j] - b[:, 0]).mean(1)
    fin = {}
    last = slice(-3, None) if len(r["steps"]) > 3 else slice(-1, None)
    for gname, m in M.groups.items():
        g = dict(n=int(m.sum()))
        for j, v in enumerate(VARS):
            g[f"gain_mix_{v}"] = float((b[last, MIX + j][:, m] - b[last, 0][:, m]).mean())
            g[f"kl_mix_{v}"] = float(kl[last, NVAR + j][:, m].mean())
        g["bits"] = float(b[last, 0][:, m].mean())
        if data is not None:
            nb = data["ngbits_main"]
            g["ngram_bits_k"] = {str(k): float(nb[k][m].mean()) for k in range(10)}
            g["data_gain_beyond_k_ngram9"] = {str(k): float((nb[k][m] - nb[9][m]).mean()) for k in KS}
        fin[gname] = g
    return out, fin


def interval_test(steps, y, inc_steps, i0, nb=3):
    """share of the rise of y (positive part of the per-interval change) in intervals containing an increment, time-stratified."""
    dy = np.diff(y)
    has = np.array([any(steps[i] < s <= steps[i + 1] for s in inc_steps) for i in range(len(steps) - 1)])
    keep = np.arange(len(dy)) >= i0
    pos = np.maximum(dy, 0)
    res = dict(frac_rise_in_incr_intervals=float(pos[keep & has].sum() / max(pos[keep].sum(), 1e-12)),
               frac_intervals_with_incr=float(has[keep].mean()))
    tau = np.log10(np.maximum(steps[1:], 1))
    edges = np.quantile(tau[keep], np.linspace(0, 1, nb + 1))
    bins = []
    for a, b_ in zip(edges[:-1], edges[1:]):
        m = keep & (tau >= a) & (tau <= b_)
        if (m & has).sum() >= 3 and (m & ~has).sum() >= 3:
            bins.append(dict(lo=float(10 ** a), hi=float(10 ** b_), ratio=float(dy[m & has].mean() / dy[m & ~has].mean())
                             if dy[m & ~has].mean() != 0 else None, n_with=int((m & has).sum()), n_without=int((m & ~has).sum())))
    res["bins"] = bins
    return res


def nl_gram(r, var, P):
    """Fisher-metric Gram of the non-local trajectory N_var(t) (T x T) and the unigram-metric one."""
    j = VARS.index(var)
    T = len(r["ix"])
    K = np.zeros((T, T))
    Kw = np.zeros((T, T))
    sq = np.sqrt(P)
    for a in range(0, N_MAIN, 1000):
        n = np.asarray(r["N"][r["ix"], j, a:a + 1000], np.float32)
        pa = P[a:a + 1000]
        nf = (n - np.einsum("tnv,nv->tn", n, pa)[..., None]) * sq[a:a + 1000][None]
        nf = nf.reshape(T, -1).astype(np.float64)
        K += nf @ nf.T
    return K


def materialise(r, var, P, C):
    j = VARS.index(var)
    G = np.zeros((len(C), N_MAIN, 73), np.float32)
    sq = np.sqrt(P)
    for a in range(0, N_MAIN, 1000):
        n = np.asarray(r["N"][r["ix"], j, a:a + 1000], np.float32)
        pa = P[a:a + 1000]
        nf = (n - np.einsum("tnv,nv->tn", n, pa)[..., None]) * sq[a:a + 1000][None]
        G[:, a:a + 1000] = np.einsum("kt,tnv->knv", C.astype(np.float32), nf)
    return G


def pbar_of(r, i0):
    ix = r["ix"][i0:]
    tau = np.log10(np.maximum(r["steps"][i0:], 1))
    w = np.gradient(tau) if len(tau) > 1 else np.ones(1)
    w = w / w.sum()
    P = np.zeros((N_MAIN, 73))
    for wi, i in zip(w, ix):
        z = np.asarray(r["f"][i], np.float64)
        z = np.exp(z - z.max(1, keepdims=True))
        P += wi * z / z.sum(1, keepdims=True)
    return P


def decompose(r, M, var, incs, bases, P):
    """windowed velocity components and sigmoid fit of the non-local trajectory; components read through their top contexts."""
    U = M.U
    sh = Shim(r["steps"], np.asarray(r["bits"])[:, 0].mean(1))
    K = nl_gram(r, var, P)
    W = U.window_pcs(sh, K)
    wc = U.window_components(sh, K, W)
    sf = U.sigmoid_fit(sh, K, Kmax=6)
    Kuse = 6
    Cs, ms, ss = U.sigmoid_components(sh, sf, Kuse)
    keep = [c for c in wc if c["net_in_span"] >= 0.05][:12]
    Cw = np.zeros((len(keep), sh.T))
    for j, c in enumerate(keep):
        Cw[j, c["ix"]] = c["alpha"]
    Call = np.concatenate([Cs, Cw], 0)
    G = materialise(r, var, P, Call)
    Gw = materialise(r, var, np.tile(M.cx.unigram[None], (N_MAIN, 1)), Call)
    b = np.asarray(r["bits"])
    jv = VARS.index(var)
    gain_c = b[:, MIX + jv] - b[:, 0]  # [T, N]
    comps, store = [], []
    for j in range(len(G)):
        if j < Kuse:
            lo, hi = 10 ** (ms[j] - 2.2 * ss[j]), 10 ** (ms[j] + 2.2 * ss[j])
            meta = dict(kind="sigmoid", mid=float(10 ** ms[j]), width_dex=float(ss[j]))
        else:
            c = keep[j - Kuse]
            lo, hi = c["lo"], c["hi"]
            meta = dict(kind="window", dom=c["dom"], mean_window_dom=c["mean_window_dom"], n_windows=len(c["windows"]),
                        net_in_span=c["net_in_span"])
        lo_c, hi_c = max(lo, sh.steps[1]), min(hi, sh.steps[-1])
        g = G[j].astype(np.float64)
        Uu, s_, Vt = np.linalg.svd(g, full_matrices=False)
        a, bb = Uu[:, 0] * s_[0], Vt[0]
        sg = U.skew_sign(a)
        a, bb = a * sg, bb * sg
        o = np.argsort(-a)
        il, ih = sh.idx(lo_c), sh.idx(hi_c)
        rn = np.linalg.norm(g, axis=1)
        top = np.argsort(-rn)[:200]
        e = {fn: U.eta2(a, M.f[fn]) for fn in tuple(U.CTX_FEATS) + M.older_feats if fn in M.f}
        best = sorted(e, key=lambda k: -e[k])[:6]
        bl = U.byte_list(bb, M.cx, k=8)
        rec = dict(id=f"{'S' if j < Kuse else 'W'}{j if j < Kuse else j - Kuse}", **meta, lo=float(lo_c), hi=float(hi_c),
                   norm=float(np.linalg.norm(g)), rank1_frac=float(s_[0] ** 2 / (s_ ** 2).sum()),
                   top=[M.s(i, var) for i in o[:8]], bottom=[M.s(i, var) for i in o[::-1][:4]], bytes_up=bl["up"], bytes_down=bl["down"],
                   eta2={k: e[k] for k in best}, frac_mass_top10pct=float(np.sort(rn ** 2)[::-1][:N_MAIN // 10].sum() / (rn ** 2).sum()),
                   dgain_span_top200=float(gain_c[ih, top].mean() - gain_c[il, top].mean()),
                   dgain_span_all=float(gain_c[ih].mean() - gain_c[il].mean()))
        # alignment with rank increments born in the window: content correlation with their NON-LOCAL state projections
        if incs is not None and var in ("3", "4", "w"):
            hj = 1 + ("3", "4", "w").index(var)
            rows = []
            for ev in incs:
                if ev["leg"] not in ("A_in", "A_out", "B") or not (lo_c <= ev["step"] <= hi_c):
                    continue
                i_k = sh.idx(ev["step"])
                i_a = min(max(i_k + 1, int(np.searchsorted(sh.steps, ev["step"] * 10 ** 0.05))), sh.T - 1)
                u = bases[ev["leg"]][i_a][:, ev["k"] - 1].astype(np.float64)
                hb = np.asarray(r["hb"][r["ix"][i_a]], np.float64)
                sc = (hb[0] - hb[hj]) @ u
                sc_full = hb[0] @ u
                rows.append(dict(id=f"{ev['leg']}:{ev['k']}", step=ev["step"], corr_nonlocal=float(np.corrcoef(a, sc)[0, 1]),
                                 corr_full=float(np.corrcoef(a, sc_full)[0, 1])))
            rows.sort(key=lambda q: -abs(q["corr_nonlocal"]))
            rec["n_incr_in_span"] = len(rows)
            rec["incr_best"] = rows[:3]
        comps.append(rec)
        gw = Gw[j].reshape(-1)
        store.append(dict(id=rec["id"], t=meta.get("mid", float(np.sqrt(lo_c * hi_c))), g=gw / (np.linalg.norm(gw) + 1e-30)))
    res = dict(explained=sf["explained"], pca_bound=sf["pca_bound"],
               windows_dom_median_early=float(np.median([w["dom"] for w in W[: max(1, len(W) // 3)]])),
               windows_dom_median_late=float(np.median([w["dom"] for w in W[-max(1, len(W) // 3):]])),
               n_window_components=len(wc), components=comps,
               traj_norm=[float(np.sqrt(max(K[i, i], 0))) for i in range(sh.T)])
    return res, store


def qdist_feature(M):
    """bytes since the last quote byte in the window (16 = none)."""
    V = M.cx.vocab
    X = M.S["X"]
    q = np.isin(X, [V.index('"'), V.index("\x9c"), V.index("\x9d")])[:, ::-1]
    return np.where(q.any(1), q.argmax(1), 16)


def iv_effects(r, S, data_json):
    """per checkpoint: quote & copy intervention effects."""
    _, sl = iv_blocks(S)
    T = len(r["ix"])
    iv = r["iv"]
    qy, cy, py, pc = S["QY"], S["CY"], S["PY"], S["Pcopy"]
    grp = S["Qgrp"]
    cmatch = (S["CX"][:, -2:] == S["QX"][:, -2:]).all(1)
    qid = 5  # '"'
    out = {k: [] for k in ("Q_space_dbits", "Q_del_dbits", "Q_space_kl", "Q_del_kl", "C_ins_dbits", "C_ins_kl", "P_break_dbits",
                           "P_break_dlogp_copy", "P_break_kl")}
    per_grp = {g: {"space_dbits": [], "del_dbits": [], "del_kl": [], "del_dlogp_quote": [], "orig_p_quote": []} for g in ("punct", "other", "near")}
    for t in range(T):
        L = np.asarray(iv[r["ix"][t]], np.float32)
        a = lambda nm: L[sl[nm][0]:sl[nm][1]]
        q0, qs, qd, c0, ci, p0, pb = (a(n) for n in ("QX", "QXs", "QXd", "CX", "CXi", "PX", "PXb"))
        ar = np.arange(len(qy))

        def bt(lp, y):
            return -lp[np.arange(len(y)), y] / LN2

        def klf(lp, lq):
            p = np.exp(lp)
            return (p * (lp - lq)).sum(1) / LN2

        dqs, dqd = bt(qs, qy) - bt(q0, qy), bt(qd, qy) - bt(q0, qy)
        kqs, kqd = klf(q0, qs), klf(q0, qd)
        dci, kci = bt(ci, cy) - bt(c0, cy), klf(c0, ci)
        dpb = bt(pb, py) - bt(p0, py)
        dpc = (p0[np.arange(len(pc)), pc] - pb[np.arange(len(pc)), pc]) / LN2
        kpb = klf(p0, pb)
        far = S["Qd"] >= 4
        cfar = cmatch & (S["Cd"] >= 4)
        out.setdefault("Q_del_dbits_far", []).append(float(dqd[far].mean()))
        out.setdefault("Q_del_kl_far", []).append(float(kqd[far].mean()))
        out.setdefault("C_ins_dbits_far", []).append(float(dci[cfar].mean()))
        out.setdefault("C_ins_kl_far", []).append(float(kci[cfar].mean()))
        out.setdefault("Q_del_kl_d4_7", []).append(float(kqd[(S["Qd"] >= 4) & (S["Qd"] <= 7)].mean()))
        out.setdefault("Q_del_kl_d8_15", []).append(float(kqd[S["Qd"] >= 8].mean()))
        out["Q_space_dbits"].append(float(dqs.mean()))
        out["Q_del_dbits"].append(float(dqd.mean()))
        out["Q_space_kl"].append(float(kqs.mean()))
        out["Q_del_kl"].append(float(kqd.mean()))
        out["C_ins_dbits"].append(float(dci[cmatch].mean()))
        out["C_ins_kl"].append(float(kci[cmatch].mean()))
        out["P_break_dbits"].append(float(dpb.mean()))
        out["P_break_dlogp_copy"].append(float(dpc.mean()))
        out["P_break_kl"].append(float(kpb.mean()))
        for g in per_grp:
            m = grp == g
            per_grp[g]["space_dbits"].append(float(dqs[m].mean()))
            per_grp[g]["del_dbits"].append(float(dqd[m].mean()))
            per_grp[g]["del_kl"].append(float(kqd[m].mean()))
            per_grp[g]["del_dlogp_quote"].append(float(((q0[m, qid] - qd[m, qid]) / LN2).mean()))
            per_grp[g]["orig_p_quote"].append(float(np.exp(q0[m, qid]).mean()))
        if t == T - 1:
            fin = dict(Q_del_dbits_se=se(dqd), Q_space_dbits_se=se(dqs), C_ins_dbits_se=se(dci[cmatch]), P_break_dbits_se=se(dpb),
                       Q_del_dbits_punct_se=se(dqd[grp == "punct"]),
                       P_break_dbits_hit=float(dpb[py == pc].mean()), P_break_dbits_miss=float(dpb[py != pc].mean()),
                       P_p_copy_orig=float(np.exp(p0[np.arange(len(pc)), pc]).mean()),
                       P_p_copy_broken=float(np.exp(pb[np.arange(len(pc)), pc]).mean()))
            cd_ = S["Cd"]
            fin["C_ins_dbits_by_d"] = {f"{a_}-{b_}": float(dci[cmatch & (cd_ >= a_) & (cd_ <= b_)].mean()) for a_, b_ in ((1, 3), (4, 7), (8, 11), (12, 15))}
            fin["C_ins_kl_by_d"] = {f"{a_}-{b_}": float(kci[cmatch & (cd_ >= a_) & (cd_ <= b_)].mean()) for a_, b_ in ((1, 3), (4, 7), (8, 11), (12, 15))}
            # p('"' next) at punctuation: inside quotes (Q punct) vs matched controls vs after deletion
            gp = (grp == "punct")
            fin["p_quote_punct"] = dict(Q=float(np.exp(q0[gp, qid]).mean()), Q_del=float(np.exp(qd[gp, qid]).mean()),
                                        C=float(np.exp(c0[gp & cmatch, qid]).mean()), C_ins=float(np.exp(ci[gp & cmatch, qid]).mean()),
                                        C_ins_far=float(np.exp(ci[gp & cmatch & (cd_ >= 4), qid]).mean()),
                                        C_far=float(np.exp(c0[gp & cmatch & (cd_ >= 4), qid]).mean()))
            dd_far = S["Qd"] >= 4
            fin["Q_del_dbits_far_median"] = float(np.median(dqd[dd_far]))
            fin["Q_del_dbits_far"] = float(dqd[dd_far].mean())
            fin["Q_del_dbits_far_se"] = se(dqd[dd_far])
            fin["Q_del_kl_far"] = float(kqd[dd_far].mean())
            fin["C_ins_dbits_far"] = float(dci[cmatch & (cd_ >= 4)].mean())
            fin["C_ins_kl_far"] = float(kci[cmatch & (cd_ >= 4)].mean())
            # by distance of the quote
            dd = S["Qd"]
            fin["Q_del_dbits_by_d"] = {f"{a_}-{b_}": float(dqd[(dd >= a_) & (dd <= b_)].mean()) for a_, b_ in ((0, 0), (1, 3), (4, 7), (8, 11), (12, 15))}
            fin["Q_del_kl_by_d"] = {f"{a_}-{b_}": float(kqd[(dd >= a_) & (dd <= b_)].mean()) for a_, b_ in ((0, 0), (1, 3), (4, 7), (8, 11), (12, 15))}
            # examples with the largest effect
            o = np.argsort(-kqd)[:5]
            fin["Q_top_kl_examples"] = [f"{S['QX'][i].tolist()}" for i in o]
            fin["_top_idx"] = o.tolist()
    return out, per_grp, fin


def analyse():
    t0 = time.time()
    M = Main()
    S = M.S
    data = dict(np.load(os.path.join(CACHE, "data_side.npz"))) if os.path.exists(os.path.join(CACHE, "data_side.npz")) else None
    dj = json.load(open(os.path.join(CACHE, "data_side.json"))) if os.path.exists(os.path.join(CACHE, "data_side.json")) else {}
    out = dict(_notes=[], runs={}, data={})
    if data is not None:
        nb = data["ngbits_main"]
        out["data"]["ngram_bits_by_k_main"] = {str(k): float(nb[k].mean()) for k in range(10)}
        out["data"]["data_gain_beyond_k_vs_9"] = {str(k): float((nb[k] - nb[9]).mean()) for k in range(10)}
        out["data"]["quote_info_train"] = dj.get("quote_info_train")
        qi = dj.get("quote_ideal_Q")
        if qi:
            grp = S["Qgrp"]
            out["data"]["quote_ideal_Q"] = {g: dict(dbits_true=float(np.mean(np.array(qi["dbits_true"])[grp == g])),
                                                    kl_in_out=float(np.mean(np.array(qi["kl_in_out"])[grp == g])),
                                                    p_quote_in=float(np.mean(np.array(qi["p_quote_in"])[grp == g])),
                                                    p_quote_out=float(np.mean(np.array(qi["p_quote_out"])[grp == g])))
                                            for g in ("punct", "other", "near")}
            ci = dj["quote_ideal_C"]
            cm = (S["CX"][:, -2:] == S["QX"][:, -2:]).all(1)
            out["data"]["quote_ideal_C"] = dict(dbits_true_if_inQ_assumed=float(-np.mean(np.array(ci["dbits_true"])[cm])),
                                                kl_out_in=float(np.mean(np.array(ci["kl_in_out"])[cm])))
        # copy: data hit rate vs n-gram probabilities of the copy byte
        pc, py = S["Pcopy"], S["PY"]
        ngp = data["ngp_PX"]
        out["data"]["copy"] = dict(n=int(len(pc)), hit_rate=float((py == pc).mean()),
                                   ngram_p_copy={str(k): float(ngp[k][np.arange(len(pc)), pc].mean()) for k in (1, 2, 4, 9)},
                                   ngram_bits_true={str(k): float(data["ngbits_PX"][k].mean()) for k in (1, 2, 4, 9)},
                                   ngram9_bits_true_broken=float(data["ngbits_PXb"][9].mean()))
        out["data"]["quote_ngram"] = dict(Q_ng9_bits=float(data["ngbits_QX"][9].mean()), Q_del_ng9_bits=float(data["ngbits_QXd"][9].mean()),
                                          C_ng9_bits=float(data["ngbits_CX"][9].mean()), C_ins_ng9_bits=float(data["ngbits_CXi"][9].mean()))
    runs = [r for r in SGD_RUNS + ADAM_RUNS + FINALS if os.path.exists(os.path.join(CACHE, r, "progress.json"))]
    stores = {}
    for run in runs:
        r = load_run(run)
        if not r["done"].all():
            log(run, "incomplete, skipped")
            continue
        log(run, len(r["ix"]), "ckpts")
        R = dict(n_ckpt=int(len(r["ix"])))
        ts, fin = gains(r, M, data)
        R["final_by_group"] = fin
        R["final"] = {k: float(np.mean(v[-3:])) for k, v in ts.items() if k != "steps"}
        multi = len(r["ix"]) > 5
        if multi:
            tau = np.log10(np.maximum(ts["steps"], 1))
            sm = {k: smooth_log(v, tau) for k, v in ts.items() if k != "steps"}
            i0 = int(np.argmax(ts["bits"] < ts["bits"][0] - 0.02))
            R["first_drop_step"] = float(ts["steps"][i0])
            R["timing"] = {k: tq(sm[k][i0:], ts["steps"][i0:]) for k in sm if k.startswith(("gain_mix", "kl_mix"))}
            R["peak"] = {k: dict(max=float(sm[k][i0:].max()), at=float(ts["steps"][i0 + int(np.argmax(sm[k][i0:]))]),
                                 min=float(sm[k][i0:].min()), at_min=float(ts["steps"][i0 + int(np.argmin(sm[k][i0:]))]))
                         for k in sm if k.startswith(("gain_mix", "gain_geo"))}
            sub = np.unique(np.searchsorted(tau, np.linspace(tau[i0] - 0.1, tau[-1], 40)).clip(0, len(tau) - 1))
            R["series"] = {k: [float(x) for x in np.asarray(v)[sub]] for k, v in ts.items()}
            # group time courses
            b = np.asarray(r["bits"])
            R["group_timing"] = {}
            for gname, m in M.groups.items():
                gg = {}
                for v in ("4", "w"):
                    jv = VARS.index(v)
                    y = smooth_log((b[:, MIX + jv][:, m] - b[:, 0][:, m]).mean(1), tau)
                    gg[v] = dict(**tq(y[i0:], ts["steps"][i0:]), final=float(y[-1]), max=float(y[i0:].max()))
                R["group_timing"][gname] = gg
        incs, bases = None, None
        if run in SGD_RUNS:
            incs = M.U.get_increments(run)
            bases = M.U.leg_bases.__wrapped__ if False else None
            bp = os.path.join(M.U.CACHE, run, "bases.npz")
            if os.path.exists(bp):
                z = np.load(bp)
                bases = {k: z[k] for k in ("A_in", "A_out", "B")}
                assert bases["A_in"].shape[0] == len(r["ix"]), (bases["A_in"].shape, len(r["ix"]))
            dyn = json.load(open(os.path.join(HERE, "data", "dyn", f"{run}.json")))
            reset = np.array([np.nan if v is None else v for v in dyn["reset_space"]], float)
            R["reset_space_regrowth"] = regrowth(smooth_log(np.nan_to_num(reset), tau)[i0:], ts["steps"][i0:])
            qj = json.load(open(os.path.join(HERE, "data", "quanta.json")))["runs"]
            if run in qj:
                R["reset_space_quanta_json"] = {k: qj[run]["features"]["reset_space"][k] for k in ("t10", "t50", "t90", "min_step", "zero_cross")}
            first = {}
            for e in incs:
                first.setdefault(e["leg"], e["step"])
            R["first_increment"] = first
            R["n_increments"] = len(incs)
            A_inc = [e["step"] for e in incs if e["leg"] in ("A_in", "A_out", "A_leg")]
            all_inc = [e["step"] for e in incs]
            R["interval_test"] = {v: dict(A=interval_test(ts["steps"], sm[f"gain_mix_{v}"], A_inc, i0),
                                          any=interval_test(ts["steps"], sm[f"gain_mix_{v}"], all_inc, i0)) for v in ("3", "4", "w")}
            R["interval_test_baseline"] = dict(loss_drop=interval_test(ts["steps"], -sm["bits"], A_inc, i0),
                                               local4_loss_drop=interval_test(ts["steps"], -sm["loss_mix_4"], A_inc, i0))
            ok = np.isfinite(reset)
            R["corr_gain4_reset_over_time"] = float(np.corrcoef(sm["gain_mix_4"][i0:][ok[i0:]], reset[i0:][ok[i0:]])[0, 1])
            R["corr_gainw_reset_over_time"] = float(np.corrcoef(sm["gain_mix_w"][i0:][ok[i0:]], reset[i0:][ok[i0:]])[0, 1])
        if multi and run in SGD_RUNS + ADAM_RUNS:
            i0 = int(np.argmax(ts["bits"] < ts["bits"][0] - 0.02))
            P = pbar_of(r, i0)
            R["decomposition"] = {}
            for v in ("3", "4", "w"):
                res, st = decompose(r, M, v, incs, bases, P)
                R["decomposition"][v] = res
                stores[(run, v)] = st
                log(run, "decomposed", v, f"{time.time() - t0:.0f}s")
        ivs, per_grp, ivfin = iv_effects(r, S, dj)
        ivfin["Q_top_kl_examples"] = [M.s(None, 0) if False else "".join(M.inner[b] for b in S["QX"][i]) + "→" + M.names[S["QY"][i]]
                                      for i in ivfin.pop("_top_idx")]
        R["interventions_final"] = dict({k: float(np.mean(v[-3:])) for k, v in ivs.items()}, **ivfin,
                                        by_group={g: {k: float(np.mean(v[-3:])) for k, v in d.items()} for g, d in per_grp.items()})
        if multi:
            sm_iv = {k: smooth_log(np.array(v), tau) for k, v in ivs.items()}
            sm_g = {g: {k: smooth_log(np.array(v), tau) for k, v in d.items()} for g, d in per_grp.items()}
            R["interventions_timing"] = {k: dict(**tq(v[i0:], ts["steps"][i0:]), max=float(v[i0:].max()),
                                                 at_max=float(ts["steps"][i0 + int(np.argmax(v[i0:]))])) for k, v in sm_iv.items()}
            R["regrowth"] = {k: regrowth(sm_iv[k][i0:], ts["steps"][i0:]) for k in ("Q_del_dbits_far", "Q_del_kl_far", "Q_del_kl_d4_7",
                                                                                   "C_ins_dbits_far", "P_break_dbits", "P_break_dlogp_copy")}
            R["regrowth"].update({k: regrowth(sm[k][i0:], ts["steps"][i0:]) for k in ("gain_mix_4", "gain_mix_w", "gain_mix_8", "gain_mix_3")})
            R["interventions_timing_punct"] = {k: dict(**tq(v[i0:], ts["steps"][i0:]), max=float(v[i0:].max()),
                                                       at_max=float(ts["steps"][i0 + int(np.argmax(v[i0:]))]))
                                               for k, v in sm_g["punct"].items()}
            R["interventions_series"] = dict(steps=[float(x) for x in ts["steps"][sub]],
                                             **{k: [float(x) for x in np.array(v)[sub]] for k, v in ivs.items()},
                                             **{f"punct_{k}": [float(x) for x in np.array(v)[sub]] for k, v in per_grp["punct"].items()})
        out["runs"][run] = R
    # across eps: replication of non-local components
    cross = {}
    for a_, b_ in ((SGD_RUNS[0], SGD_RUNS[1]), (SGD_RUNS[0], SGD_RUNS[2]), (SGD_RUNS[1], SGD_RUNS[2]), (SGD_RUNS[0], ADAM_RUNS[0])):
        for v in ("3", "4", "w"):
            if (a_, v) not in stores or (b_, v) not in stores:
                continue
            A, B = stores[(a_, v)], stores[(b_, v)]
            C = np.abs(np.array([[x["g"] @ y["g"] for y in B] for x in A]))
            rows = []
            for i, x in enumerate(A):
                j = int(np.argmax(C[i]))
                rows.append(dict(a=x["id"], b=B[j]["id"], cos=float(C[i, j]), t_ratio=float(B[j]["t"] / x["t"])))
            cross[f"{a_}->{b_}:{v}"] = rows
    out["cross"] = cross
    fb = os.path.join(CACHE, "rbias.json")
    if os.path.exists(fb):
        out["finite_R_bias_final"] = json.load(open(fb))
    out["_notes"] = make_notes(out, M)
    json.dump(r4(out), open(OUT, "w"), indent=1, ensure_ascii=False)
    log("analyse done", f"{time.time() - t0:.0f}s")
    print("\n".join(out["_notes"]))


def r4(x):
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.4g}")
    return x


def make_notes(out, M):
    N = []
    d = out["data"]
    tag = {SGD_RUNS[0]: "SGD eps=0.1", SGD_RUNS[1]: "SGD eps=0.03", SGD_RUNS[2]: "SGD eps=0.01", ADAM_RUNS[0]: "Adam copy-init chi=64",
           ADAM_RUNS[1]: "Adam small-balanced chi=64", FINALS[0]: "Adam chi=64 published", FINALS[1]: "Adam chi=128 published"}
    f2 = lambda x: "—" if x is None else f"{x:.2f}"
    f3 = lambda x: "—" if x is None else f"{x:.3f}"
    if "ngram_bits_by_k_main" in d:
        nb = d["ngram_bits_by_k_main"]
        g = d["data_gain_beyond_k_vs_9"]
        N.append(f"[data] Witten-Bell n-gram (train 147M bytes) on the 5,000 contexts: bits with k-byte context k=0..9: "
                 + " ".join(f"{nb[str(k)]:.2f}" for k in range(10)) + f"; the data hold >= {g['4']:.2f} bits/byte beyond the last 4 bytes "
                 f"(n-gram 4->9 bytes), {g['3']:.2f} beyond 3, only {g['8']:.2f} between 8 and 9 bytes (longer contexts not estimable).")
        qi = d["quote_info_train"]
        N.append(f"[data] quote state: I(in-quote; next | last k) = {qi['3']['all']['info_bits']:.3f} (k=3) / {qi['4']['all']['info_bits']:.3f} (k=4) "
                 f"bits per byte on train ({100 * qi['4']['all']['frac_inQ']:.0f}% of positions inside quotes); concentrated at in-quote "
                 f"punctuation: p('\"' next | last 3, inside) = {d['quote_ideal_Q']['punct']['p_quote_in']:.3f} vs outside "
                 f"{d['quote_ideal_Q']['punct']['p_quote_out']:.3f}; an ideal state-tracker would lose {d['quote_ideal_Q']['punct']['dbits_true']:.2f} "
                 f"(punct) / {d['quote_ideal_Q']['other']['dbits_true']:.2f} (other) bits on the true next byte if the opening quote were deleted.")
        c = d["copy"]
        N.append(f"[data] name copy set (n={c['n']}: last byte a word-initial capital whose letter also starts a word >= 4 bytes earlier): the "
                 f"next byte equals the byte after the earlier capital in {100 * c['hit_rate']:.0f}%; n-gram p(copy byte) with 2/4/9-byte context "
                 f"{c['ngram_p_copy']['2']:.2f}/{c['ngram_p_copy']['4']:.2f}/{c['ngram_p_copy']['9']:.2f} (bits {c['ngram_bits_true']['4']:.2f} -> "
                 f"{c['ngram_bits_true']['9']:.2f}): a real long-range (5-9 byte) signal.")
    fb = out.get("finite_R_bias_final", {})
    for run, R in out["runs"].items():
        t = tag.get(run, run)
        F = R["final"]
        line = (f"[{t}] non-local gain at the end (bits/byte on the true next byte; f_k = mixture of the model over R=16 real windows sharing "
                f"the last k bytes): k=1 {F['gain_mix_1']:.2f}, 2 {F['gain_mix_2']:.2f}, 3 {F['gain_mix_3']:.2f}, 4 {F['gain_mix_4']:.2f}, "
                f"8 {F['gain_mix_8']:.3f}; beyond the last 4 bytes AND the current word {F['gain_mix_w']:.2f} (model loss {F['bits']:.3f})")
        if run in fb:
            line += (f"; R->inf extrapolation k=3 {fb[run]['3']['extrapolated_Rinf']:.2f}, k=4 {fb[run]['4']['extrapolated_Rinf']:.2f}, "
                     f"w {fb[run]['w']['extrapolated_Rinf']:.2f}, k=8 {fb[run]['8']['extrapolated_Rinf']:.3f} (R=16 bias {fb[run]['4']['bias_at_R16']:.3f} at k=4)")
        N.append(line + f"; literal random-prefix recipe gives k=4 {F['rgain_mix_4']:.2f} (junction artefacts).")
        G = R["final_by_group"]
        AFTER_DOT = "after '.'"
        N.append(f"[{t}] where (k=4 / w): word start {G['word start (last byte space)']['gain_mix_4']:.2f}/{G['word start (last byte space)']['gain_mix_w']:.2f}, "
                 f"in word 1-3 letters {G['in word, typed 1-3 letters']['gain_mix_4']:.2f}/{G['in word, typed 1-3 letters']['gain_mix_w']:.2f}, "
                 f">=4 letters {G['in word, typed >= 4 letters']['gain_mix_4']:.2f}/{G['in word, typed >= 4 letters']['gain_mix_w']:.2f}, inside quotes "
                 f"{G['in_quote']['gain_mix_4']:.2f}/{G['in_quote']['gain_mix_w']:.2f}, after '.' {G[AFTER_DOT]['gain_mix_4']:.2f}; data (n-gram 4->9) "
                 f"word start {G['word start (last byte space)']['data_gain_beyond_k_ngram9']['4']:.2f}, in word {G['in word, typed 1-3 letters']['data_gain_beyond_k_ngram9']['4']:.2f}"
                 f"/{G['in word, typed >= 4 letters']['data_gain_beyond_k_ngram9']['4']:.2f}: the non-local use is previous-word -> current-word prediction "
                 f"(cross-word part {F['gain_mix_w']:.2f} of {F['gain_mix_4']:.2f}).")
        if "timing" in R:
            T = R["timing"]
            rg = R["regrowth"]
            line = (f"[{t}] timing: first loss drop {kst(R['first_drop_step'])}; at the first quanta older context HURTS (gain_4 min "
                    f"{rg['gain_mix_4']['min']:+.2f} bits @ {kst(rg['gain_mix_4']['at_min'])}); gain t10/t50/t90 k=3 "
                    f"{kst(T['gain_mix_3']['t10'])}/{kst(T['gain_mix_3']['t50'])}/{kst(T['gain_mix_3']['t90'])}, k=4 {kst(T['gain_mix_4']['t10'])}/"
                    f"{kst(T['gain_mix_4']['t50'])}/{kst(T['gain_mix_4']['t90'])}, w {kst(T['gain_mix_w']['t10'])}/{kst(T['gain_mix_w']['t50'])}/"
                    f"{kst(T['gain_mix_w']['t90'])}, k=8 {kst(T['gain_mix_8']['t50'])} (t50)")
            if "first_increment" in R:
                rq = R.get("reset_space_quanta_json")
                line += (f"; first A increments {kst(R['first_increment'].get('A_out'))}; space reset t50 "
                         f"{kst(rq['t50']) if rq else kst(R['reset_space_regrowth']['t50_from_min'])}; corr(gain_4, reset) over time "
                         f"{R['corr_gain4_reset_over_time']:.2f}: non-local use grows slowly, alongside the reset, long after the first quanta")
            N.append(line + ".")
        if "interval_test" in R:
            it = R["interval_test"]["4"]["A"]
            bl = R["interval_test_baseline"]
            N.append(f"[{t}] coupling to A-leg rank increments: {100 * it['frac_rise_in_incr_intervals']:.0f}% of the gain_4 rise falls in the "
                     f"{100 * it['frac_intervals_with_incr']:.0f}% of checkpoint intervals with an increment (time-binned ratios "
                     + ", ".join(f2(b_['ratio']) for b_ in it["bins"]) + f"); baseline total loss drop {100 * bl['loss_drop']['frac_rise_in_incr_intervals']:.0f}% "
                     f"(ratios " + ", ".join(f2(b_['ratio']) for b_ in bl["loss_drop"]["bins"]) + f"), local f_4 loss drop "
                     f"{100 * bl['local4_loss_drop']['frac_rise_in_incr_intervals']:.0f}%.")
        if "decomposition" in R:
            for v in ("4", "w"):
                D = R["decomposition"][v]
                cs = D["components"]
                sig = [c for c in cs if c["kind"] == "sigmoid"]
                win = [c for c in cs if c["kind"] == "window"]
                maxeta = max(max(c["eta2"].values()) for c in cs)
                maxcorr = max([abs(x["corr_nonlocal"]) for c in cs for x in c.get("incr_best", [])] + [0])
                ex = sorted(sig, key=lambda c: -c["dgain_span_all"])[:2]
                N.append(f"[{t}] N_{v} trajectory: 1/2/6 logistic-in-log-t directions explain {D['explained'][0]:.2f}/{D['explained'][1]:.2f}/"
                         f"{D['explained'][5]:.2f} (PCA bound {D['pca_bound'][0]:.2f}/{D['pca_bound'][1]:.2f}/{D['pca_bound'][5]:.2f}); window PC1 dominance "
                         f"early {D['windows_dom_median_early']:.2f} vs late {D['windows_dom_median_late']:.2f}; the first component (S0, "
                         f"{kst(sig[0]['lo'])}-{kst(sig[0]['hi'])}) changes the gain by {sig[0]['dgain_span_all']:+.2f} bits; the gain-carrying ones "
                         + "; ".join(f"{c['id']} {kst(c['lo'])}-{kst(c['hi'])} (width {c['width_dex']:.2f} dex, +{c['dgain_span_all']:.2f} bits, "
                                     f"bytes up {c['bytes_up'][:9]}, e.g. {c['top'][0]})" for c in ex)
                         + f"; max eta2 of any component on any context feature (incl. lag4-7, previous word, quote distance) {maxeta:.3f}; max |corr| with "
                         f"a born direction's non-local state projection {maxcorr:.2f}: no bounded, feature-defined non-local quantum.")
    for k, rows in out.get("cross", {}).items():
        if not k.endswith(":4"):
            continue
        a_, b_ = k[:-2].split("->")
        ra = out["runs"].get(a_, {})
        rb = out["runs"].get(b_, {})
        pred = None
        if a_ in SGD_RUNS and b_ in SGD_RUNS:
            ea, eb = ra.get("final") and float(a_.split("eps")[1].split("_")[0]), float(b_.split("eps")[1].split("_")[0])
            pred = np.log(1 / eb) / np.log(1 / ea)
        w = [r_ for r_ in rows if r_["a"].startswith("W")]
        sg = [r_ for r_ in rows if r_["a"].startswith("S")]
        N.append(f"[{tag.get(a_, a_)} -> {tag.get(b_, b_)}] N_4 components: window components best-match cos median "
                 f"{np.median([r_['cos'] for r_ in w]):.2f} (time ratio median {np.median([r_['t_ratio'] for r_ in w]):.2f}"
                 + (f", predicted log(1/eps) ratio {pred:.2f}" if pred else "") + f"); sigmoids S0-S3 cos " + ", ".join(f"{r_['cos']:.2f}" for r_ in sg[:4])
                 + " (late broad growth does not replicate as a direction).")
    for run, R in out["runs"].items():
        t = tag.get(run, run)
        I = R["interventions_final"]
        line = (f"[{t}] quotes (opening '\"' = only quote byte in window, inside a quote at the prediction point): deleting it costs "
                f"{I['Q_del_dbits_by_d']['0-0']:.1f} bits at d=0, {I['Q_del_dbits_by_d']['1-3']:.2f} at d=1-3, {I['Q_del_dbits_by_d']['4-7']:.3f} at d=4-7, "
                f"{I['Q_del_dbits_by_d']['8-11']:.3f} at 8-11, {I['Q_del_dbits_by_d']['12-15']:.3f} at 12-15 (d>=4 mean {I['Q_del_dbits_far']:.3f} +- "
                f"{I['Q_del_dbits_far_se']:.3f}, median {I['Q_del_dbits_far_median']:.3f}, KL {I['Q_del_kl_far']:.3f}); inserting one into matched "
                f"out-of-quote controls (d>=4) costs {I['C_ins_dbits_far']:.3f}; at in-quote punctuation p('\"' next) = {I['p_quote_punct']['Q']:.3f} vs "
                f"{I['p_quote_punct']['C']:.3f} in controls and {I['p_quote_punct']['Q_del']:.3f} after deletion: a fading memory of the quote byte, "
                f"not a quote-state bit")
        if "regrowth" in R:
            it = R["interventions_timing"]
            rg = R["regrowth"]
            line += (f"; time course: transient {it['Q_del_dbits_far']['max']:.2f} bits @ {kst(it['Q_del_dbits_far']['at_max'])} (with insertion "
                     f"min {rg['C_ins_dbits_far']['min']:+.2f}: quote bytes then help in- and out-of-quote alike), then {rg['Q_del_dbits_far']['min']:.3f} @ "
                     f"{kst(rg['Q_del_dbits_far']['at_min'])}, regrowth to the final level t50 {kst(rg['Q_del_dbits_far']['t50_from_min'])}")
        N.append(line + ".")
        line = (f"[{t}] name copy: breaking the earlier capital costs {I['P_break_dbits']:.3f} +- {I['P_break_dbits_se']:.3f} bits ({I['P_break_dbits_hit']:.2f} "
                f"when the next byte is the copy byte, {I['P_break_dbits_miss']:+.2f} otherwise); p(copy byte) {I['P_p_copy_orig']:.2f} -> "
                f"{I['P_p_copy_broken']:.2f} (data hit rate {d.get('copy', {}).get('hit_rate', float('nan')):.2f})")
        if "regrowth" in R:
            rg = R["regrowth"]["P_break_dbits"]
            tt = R["interventions_timing"]["P_break_dbits"]
            line += (f"; after a transient (min {rg['min']:+.2f} @ {kst(rg['at_min'])}: the earlier capital then misleads) it grows gradually, "
                     f"t50/t90 of the final level {kst(tt['t50'])}/{kst(tt['t90'])}" + (" and still rising at the end" if rg["rising_at_end"] else ""))
        N.append(line + ".")
    sg = [r for r in SGD_RUNS if r in out["runs"] and "interventions_series" in out["runs"][r]]
    if len(sg) == 3:
        vals = []
        for r in sg:
            ser = out["runs"][r]["interventions_series"]
            st = np.array(ser["steps"])
            vals.append(ser["P_break_dbits"][int(np.argmin(np.abs(st - 4e5)))])
        N.append("[SGD across eps] name-copy effect at ~400k steps: " + "/".join(f"{v:.2f}" for v in vals) + " bits for eps 0.1/0.03/0.01 "
                 "(no log(1/eps) ordering; like the space reset, this late growth does not scale with the init), while the early N_k "
                 "window components do scale (see above).")
    N.append("[caveat] f_k averages the model over the data's own older contexts given the last k bytes (16-byte windows from val+test "
             "sharing the suffix); the gain therefore measures dependence on older bytes as they occur, not under arbitrary edits; the "
             "R=16 mixture overstates gains by 0.03-0.05 bits at k=4 (finite_R_bias_final); models see only 16 bytes from h0, so "
             "'non-local' here means 5-16 bytes back; the data-side bound uses a 9-byte n-gram; quote insertion in controls puts a '\"' "
             "before arbitrary words (partly out of distribution); the quote set requires the opening quote to be the only quote byte in the window.")
    return N


# ============================================================================================ finite-R bias (GPU, final checkpoints only)
def rbias(runs, RB=64):
    """gain_v at R = 2..64 resampled windows (subsets of one R=64 draw) on the final checkpoint -> extrapolation in 1/R."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    import jax
    import jax.numpy as jnp
    import data as D
    arrs, _ = D.load_text()
    val, test = arrs["val"], arrs["test"]
    nv = len(val)
    pool = np.concatenate([val, test]).astype(np.int32)
    S = dict(np.load(os.path.join(CACHE, "sets.npz")))
    pos, X, Y, Lw = S["pos"], S["X"], S["Y"], S["Lw"]
    rng = np.random.default_rng(11)
    valid_end = np.arange(16, len(pool) + 1)
    valid_end = valid_end[~((valid_end > nv) & (valid_end < nv + 16))]
    W = {v: np.repeat(X[:, None], RB, 1).copy() for v in VARS}
    for L in range(1, 16):
        vs = ([str(L)] if L in KS + (8,) else []) + (["w"] if (Lw == L).any() else [])
        if not vs:
            continue
        H = suffix_hashes(pool, L)
        keys = H[valid_end]
        o = np.argsort(keys, kind="stable")
        sk = keys[o]
        for v in vs:
            cs = np.arange(N_MAIN) if v != "w" else np.where(Lw == L)[0]
            q = H[pos[cs]]
            lo, hi = np.searchsorted(sk, q, "left"), np.searchsorted(sk, q, "right")
            for c, a_, b_ in zip(cs, lo, hi):
                n = b_ - a_
                cand = valid_end[o[a_ + rng.choice(n, size=min(n, 4 * RB), replace=False)]] if n > 0 else np.zeros(0, int)
                cand = cand[np.abs(cand - pos[c]) >= 16]
                if len(cand) == 0:
                    continue
                js = cand[:RB] if len(cand) >= RB else rng.choice(cand, RB, replace=True)
                W[v][c] = pool[js[:, None] + np.arange(-16, 0)]
        log("rbias L", L)

    def fwd(A, B, emb, h0, X):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1), emb.dtype), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        leafn, leaf_logn = L / n[:, None], jnp.log(n)
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0], emb.dtype)

        def f(c, x):
            h, s = c
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            return (v / vn[:, None], s + jnp.log(vn) + leaf_logn[x]), None

        (h, s), _ = jax.lax.scan(f, (h, s), X.T)
        Z = (h @ B) * jnp.exp(jnp.clip(s, -60.0, 60.0))[:, None]
        return Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)

    fj = jax.jit(fwd)
    Rs = (2, 4, 8, 16, 32, 64)
    res = {}
    for run in runs:
        st, fn = ckpts_of(run)[-1]
        z = np.load(fn)
        p = [jnp.asarray(np.asarray(z[str(j)], np.float32)) for j in range(4)]
        lp0 = np.asarray(fj(*p, jnp.asarray(X)))
        b0 = -lp0[np.arange(N_MAIN), Y] / LN2
        rr = {}
        for v in VARS:
            LP = np.zeros((N_MAIN, RB), np.float32)  # log p(true next) per resampled window
            for a in range(0, N_MAIN, 250):
                lp = np.asarray(fj(*p, jnp.asarray(W[v][a:a + 250].reshape(-1, 16)))).reshape(-1, RB, 73)
                LP[a:a + 250] = lp[np.arange(len(lp)), :, Y[a:a + 250]]
            g = {}
            for Rr in Rs:
                # average over disjoint subsets of size Rr
                vals = []
                for j0 in range(0, RB, Rr):
                    m = np.log(np.exp(LP[:, j0:j0 + Rr].astype(np.float64)).mean(1))
                    vals.append((-m / LN2 - b0).mean())
                g[str(Rr)] = float(np.mean(vals))
            x = 1.0 / np.array(Rs[2:], float)
            yv = np.array([g[str(Rr)] for Rr in Rs[2:]])
            slope, icpt = np.polyfit(x, yv, 1)
            rr[v] = dict(gain_by_R=g, extrapolated_Rinf=float(icpt), bias_at_R16=float(g["16"] - icpt))
            log(run, v, rr[v])
        res[run] = rr
    json.dump(res, open(os.path.join(CACHE, "rbias.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "eval":
        eval_runs(sys.argv[2:] or SGD_RUNS + ADAM_RUNS + FINALS)
    elif cmd == "datasets":
        datasets()
    elif cmd == "rbias":
        rbias(sys.argv[2:] or SGD_RUNS + ADAM_RUNS + FINALS)
    elif cmd == "analyse":
        analyse()
