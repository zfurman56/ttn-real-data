"""Slow regime, phase 0 (report3/SLOW_PLAN.md): measurement fixes requested after review of report3/slow.py.

python report3/slow_p0.py gauge RUN [--workers K]   CPU: full GL(64) gauge component of the motion, integrated along the trajectory
python report3/slow_p0.py hankel RUN [--workers K]  CPU: GL-invariant 'state geometry' (Hankel-type logit matrix) and its rotation
python report3/slow_p0.py klift                      CPU: own-metric kernel drift lifted into common logit coordinates
python report3/slow_p0.py prep                       CPU: within-word letter-change pairs (contrast set for the drive)
python report3/slow_p0.py drive RUN STEP [STEP ...]  GPU: actual drive dC_d/dtau = -<grad C_d, grad L> vs distance d, and the
                                                    per-occurrence decomposition of the A-part of the drive (cancellation)
python report3/slow_p0.py analyse                    CPU -> new keys in report3/data/slow.json (+ '_notes_phase0')

GAUGE. The forward pass restores the accumulated norms (models.mpslm_apply), so the model output equals the unnormalised product
h0 M_x1 ... M_xt B with M_x = sum_j leaf_j(x) A[:, j, :]. The exact symmetry group therefore contains the full similarity
A_j -> S^-1 A_j S, B -> S^-1 B, h0 -> h0 S (S in GL(64)), the input-leg map leaf -> leaf R (R in GL(32) fixing the constant
channel), and the softmax shift B -> B + b 1^T. Tangent at theta: X in gl(64): dA_j = A_j X - X A_j, dB = -X B, dh0 = h0 X;
Y (32x32, first column 0): demb = (leaf Y)[:, 1:], dA[:, j, :] = -sum_l Y[j, l] A[:, l, :]; b in R^64: dB = b 1^T.
Projection of a displacement onto the tangent = least squares (LSQR on the explicit linear map and its adjoint).

UNTIED model (mpslm_untied: A[t], B[t], emb[t] per position t): the gauge is per bond (S_t between positions) and is not used here.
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
CACHE = os.path.join(HERE, "data", "_dyn", "slow", "p0")
SLOWJ = os.path.join(HERE, "data", "slow.json")
LN2 = np.log(2.0)
LR = 0.02
KEYS = ("A", "B", "emb", "h0")
TIED = "r3_a2_chi64_eps0.1_lr0.02"
UNTIED = "r3_u_chi64_eps0.1_lr0.02"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_np(run, st):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
    return {k: np.asarray(z[str(i)], np.float64) for i, k in enumerate(KEYS)}


# ============================================================================ gauge (CPU)
class Gauge:
    """Tangent map z = (X 64x64, Y 32x31 [columns 1..31], b 64) -> dtheta at p, and its adjoint. orth=True: X antisymmetric."""

    def __init__(self, p, orth=False):
        self.A, self.B, self.E, self.h0 = p["A"], p["B"], p["emb"], p["h0"]
        self.leaf = np.concatenate([np.ones((self.E.shape[0], 1)), self.E], 1)
        self.chi, self.d, _ = self.A.shape
        self.V = self.B.shape[1]
        self.orth = orth
        self.nz = self.chi ** 2 + self.d * (self.d - 1) + self.chi
        self.sizes = [self.A.size, self.B.size, self.E.size, self.h0.size]

    def split(self, z):
        c, d = self.chi, self.d
        X = z[:c * c].reshape(c, c)
        if self.orth:
            X = X - X.T
        Y = np.zeros((d, d))
        Y[:, 1:] = z[c * c:c * c + d * (d - 1)].reshape(d, d - 1)
        b = z[c * c + d * (d - 1):]
        return X, Y, b

    def mv(self, z):
        X, Y, b = self.split(z)
        A = self.A
        dA = np.einsum("ijk,kl->ijl", A, X) - np.einsum("li,ijk->ljk", X, A) - np.einsum("jl,ilk->ijk", Y, A)
        dB = -X @ self.B + np.outer(b, np.ones(self.V))
        dE = (self.leaf @ Y)[:, 1:]
        dh = self.h0 @ X
        return np.concatenate([dA.ravel(), dB.ravel(), dE.ravel(), dh.ravel()])

    def rmv(self, v):
        s = np.cumsum([0] + self.sizes)
        dA = v[s[0]:s[1]].reshape(self.A.shape)
        dB = v[s[1]:s[2]].reshape(self.B.shape)
        dE = v[s[2]:s[3]].reshape(self.E.shape)
        dh = v[s[3]:s[4]]
        A = self.A
        Xb = np.einsum("ijk,ijl->kl", A, dA) - np.einsum("ljk,ijk->li", dA, A) - dB @ self.B.T + np.outer(self.h0, dh)
        if self.orth:
            Xb = Xb - Xb.T
        Yb = -np.einsum("ijk,ilk->jl", dA, A)
        Yb[:, 1:] += self.leaf.T @ dE
        bb = dB.sum(1)
        return np.concatenate([Xb.ravel(), Yb[:, 1:].ravel(), bb])

    def project(self, v, iters=400):
        from scipy.sparse.linalg import LinearOperator, lsqr
        op = LinearOperator((v.size, self.nz), matvec=self.mv, rmatvec=self.rmv, dtype=np.float64)
        z = lsqr(op, v, atol=1e-10, btol=1e-10, iter_lim=iters)[0]
        return self.mv(z)


def flat(p):
    return np.concatenate([p[k].ravel() for k in KEYS])


def _gauge_pair(args):
    run, s0, s1 = args
    p0, p1 = load_np(run, s0), load_np(run, s1)
    d = flat(p1) - flat(p0)
    pm = {k: 0.5 * (p0[k] + p1[k]) for k in KEYS}
    out = dict(s0=s0, s1=s1, d2=float(d @ d))
    for nm, orth in (("gl", False), ("orth", True)):
        g = Gauge(pm, orth=orth)
        pr = g.project(d)
        out[f"{nm}2"] = float(pr @ pr)
    return out


def gauge_traj(run, workers=8):
    from multiprocessing import Pool
    os.makedirs(CACHE, exist_ok=True)
    st = [s for s in ckpt_steps(run) if s >= 2000]
    pairs = [(run, a, b) for a, b in zip(st[:-1], st[1:])]
    # long chord, as in the earlier T4 number, with the full GL tangent at both ends
    with Pool(workers) as pool:
        rows = pool.map(_gauge_pair, pairs, chunksize=2)
    chord = {}
    for a, b in ((100700, 400000), (25000, 100700), (8000, 25000)):
        if a in st and b in st:
            p0, p1 = load_np(run, a), load_np(run, b)
            d = flat(p1) - flat(p0)
            o = {}
            for where, p in (("at_s0", p0), ("at_s1", p1)):
                for nm, orth in (("gl", False), ("orth", True)):
                    pr = Gauge(p, orth=orth).project(d)
                    o[f"{where}_{nm}"] = float(pr @ pr / (d @ d))
            chord[f"{a}-{b}"] = o
    # self-test: exactness of the GL symmetry and of the adjoint
    p = load_np(run, 100700)
    g = Gauge(p)
    rng = np.random.default_rng(0)
    z, v = rng.standard_normal(g.nz), rng.standard_normal(flat(p).size)
    adj = float(abs(g.mv(z) @ v - z @ g.rmv(v)) / abs(g.mv(z) @ v))
    json.dump(dict(rows=rows, chord=chord, adjoint_rel_err=adj), open(os.path.join(CACHE, f"gauge_{run}.json"), "w"))
    log(run, "gauge pairs", len(rows), "adjoint err", adj)


def gl_symmetry_check(run, step):
    """logits change under a finite random GL similarity (should be round-off)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import models as M
    p = load_np(run, step)
    rng = np.random.default_rng(1)
    S = np.eye(64) + 0.3 * rng.standard_normal((64, 64)) / 8
    Si = np.linalg.inv(S)
    q = dict(p)
    q["A"] = np.einsum("ai,ijk,kb->ajb", Si, p["A"], S)
    q["B"] = Si @ p["B"]
    q["h0"] = p["h0"] @ S
    X = jnp.asarray(np.load(os.path.join(HERE, "data", "_dyn", "slow", "sets.npz"))["VX"][:200])
    za = M.mpslm_apply({k: jnp.asarray(v) for k, v in p.items()}, X)
    zb = M.mpslm_apply({k: jnp.asarray(v) for k, v in q.items()}, X)
    return float(jnp.max(jnp.abs(za - zb)) / jnp.max(jnp.abs(za)))


# ============================================================================ GL-invariant state geometry (CPU)
def hankel_sets(n_ctx=1000, n_fut=24, seed=0):
    import data as D
    fn = os.path.join(CACHE, "hankel_sets.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return z["C"], z["F"]
    arrs, _ = D.load_text()
    val = arrs["val"]
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(np.arange(12, len(val) - 4), n_ctx, replace=False))
    C = val[pos[:, None] + np.arange(-12, 0)].astype(np.int32)
    # futures: 4-byte strings drawn from val at random positions (data distribution of continuations)
    fp = rng.choice(np.arange(0, len(val) - 4), n_fut, replace=False)
    F = val[fp[:, None] + np.arange(4)].astype(np.int32)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(fn, C=C, F=F)
    return C, F


def _hankel_one(args):
    run, st = args
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax.numpy as jnp
    import models as M
    C, F = hankel_sets()
    p = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, st).items()}
    nC, nF = len(C), len(F)
    X = np.concatenate([np.repeat(C, nF, 0), np.tile(F, (nC, 1))], 1)  # [nC*nF, 16]
    Z = np.concatenate([np.asarray(M.mpslm_apply(p, jnp.asarray(X[i:i + 4000]))) for i in range(0, len(X), 4000)])
    Z = Z.reshape(nC, nF, 16, -1)[:, :, 11:, :].astype(np.float64)  # positions 11 (empty future) .. 15 (4-byte future)
    Z = Z - Z.mean(-1, keepdims=True)
    # columns: empty future once + (future, prefix length 1..4)
    R = np.concatenate([Z[:, 0, 0, :], Z[:, :, 1:, :].reshape(nC, -1)], 1)
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    k = 64
    return dict(step=st, s=s[:k].astype(np.float32), Vt=Vt[:k].astype(np.float32), U=U[:, :k].astype(np.float32),
                Gh=(R @ R.T).astype(np.float32))


def hankel(run, workers=8, n=48):
    from multiprocessing import Pool
    os.makedirs(CACHE, exist_ok=True)
    st = [s for s in ckpt_steps(run) if s >= 6000]
    lt = np.log(st)
    pick = sorted({int(np.argmin(np.abs(lt - v))) for v in np.linspace(lt[0], lt[-1], n)})
    sts = [st[i] for i in pick]
    for extra in (8000, 25000, 100700, 400000):
        if extra in st and extra not in sts:
            sts.append(extra)
    sts = sorted(sts)
    hankel_sets()
    with Pool(workers) as pool:
        rows = pool.map(_hankel_one, [(run, s) for s in sts])
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        o = dict(s0=a["step"], s1=b["step"])
        for k in (8, 16, 32, 64):
            o[f"rot_fut_top{k}"] = float(1 - np.sum((a["Vt"][:k] @ b["Vt"][:k].T) ** 2) / k)
            o[f"rot_hist_top{k}"] = float(1 - np.sum((a["U"][:, :k].T @ b["U"][:, :k]) ** 2) / k)
        dG = np.linalg.norm(b["Gh"] - a["Gh"]) ** 2
        dl = np.linalg.norm(np.linalg.eigvalsh(b["Gh"].astype(np.float64)) - np.linalg.eigvalsh(a["Gh"].astype(np.float64))) ** 2
        o["Gh_rel_dG2"] = float(dG / np.linalg.norm(a["Gh"]) ** 2)
        o["Gh_rot"] = float(1 - dl / max(dG, 1e-30))
        out.append(o)
    # long-interval subspace rotations
    by = {r["step"]: r for r in rows}
    longr = {}
    for a, b in ((8000, 25000), (25000, 100700), (100700, 400000)):
        if a in by and b in by:
            longr[f"{a}-{b}"] = {f"rot_fut_top{k}": float(1 - np.sum((by[a]["Vt"][:k] @ by[b]["Vt"][:k].T) ** 2) / k) for k in (8, 16, 32, 64)}
            longr[f"{a}-{b}"].update({f"rot_hist_top{k}": float(1 - np.sum((by[a]["U"][:, :k].T @ by[b]["U"][:, :k]) ** 2) / k) for k in (8, 16, 32, 64)})
    spec = {r["step"]: r["s"][:16].round(4).tolist() for r in rows}
    json.dump(dict(intervals=out, long=longr, spectra=spec), open(os.path.join(CACHE, f"hankel_{run}.json"), "w"))
    log(run, "hankel done", len(rows))


# ============================================================================ own-metric kernel drift, lifted (CPU)
def klift():
    import slow as SL
    out = {}
    for run, sts in SL._kfiles().items():
        rows = []
        for a, b in zip(sts[:-1], sts[1:]):
            z0, z1 = SL._kload(run, a), SL._kload(run, b)
            n = SL.NG * SL.MDIR
            K0, K1 = z0["K_own"][:n, :n].astype(np.float64), z1["K_own"][:n, :n].astype(np.float64)
            U0, U1 = z0["U"][:SL.NG].astype(np.float64), z1["U"][:SL.NG].astype(np.float64)  # [NG, V, MDIR]
            W = np.einsum("cvr,cvs->crs", U0, U1)  # per-context change of basis t1 -> t0 coordinates (in logit space)
            Wb = np.zeros((n, n))
            for c in range(SL.NG):
                Wb[c * SL.MDIR:(c + 1) * SL.MDIR, c * SL.MDIR:(c + 1) * SL.MDIR] = W[c]
            K1t = Wb @ K1 @ Wb.T  # = (lifted K1) compressed onto t0's lifted coordinates
            n0, n1 = np.linalg.norm(K0), np.linalg.norm(K1)
            ip = float(np.sum(K0 * K1t))
            rel = float(np.sqrt(max(n0 ** 2 + n1 ** 2 - 2 * ip, 0)) / n0)
            mu0, V0 = SL._eigG(run, a, "own")
            mu1, V1 = SL._eigG(run, b, "own")
            o = dict(t0=a, t1=b, rel_fro_lifted=rel, align_lifted=float(ip / (n0 * n1)),
                     basis_overlap_mean=float(np.mean(np.sum(W ** 2, (1, 2)) / SL.MDIR)),
                     frac_negative_matched_axes=float(np.mean(np.einsum("crr->cr", W) < 0)))
            for k in (10, 100, 1000):
                M_ = V0[:, :k].astype(np.float64).T @ Wb @ V1[:, :k].astype(np.float64)
                o[f"overlap_top{k}_lifted"] = float(np.sum(M_ ** 2) / k)
            # naive (own-basis) numbers for reference
            o["rel_fro_naive"] = float(np.linalg.norm(K1 - K0) / n0)
            o["align_naive"] = float(np.sum(K0 * K1) / (n0 * n1))
            rows.append(o)
            log(run, a, b, {k: round(v, 3) for k, v in o.items() if isinstance(v, float)})
        out[run] = rows
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(os.path.join(CACHE, "klift.json"), "w"))


# ============================================================================ drive (GPU)
def prep():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import structure_chain_behaviour as SB
    Tx = SB.Text()
    Xo, Xm, J, pos = SB.memory_pairs(Tx, n_win=16000, seed=41)
    val = Tx.arrs["val"]
    let = np.array([c == "letter" for c in Tx.cls])
    inw = np.array([let[Xo[b, J[b] + 1:]].all() for b in range(len(J))])
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "inword_sets.npz"), X=Xo[inw].astype(np.int32), Xb=Xm[inw].astype(np.int32), J=J[inw],
             Y=val[pos[inw]].astype(np.int32))
    sp = np.zeros(Tx.V, bool)
    for ch in (" ", "\n", "<eos>"):
        if ch in Tx.ids:
            sp[Tx.ids[ch]] = True
    np.save(os.path.join(CACHE, "space_ids.npy"), sp)
    log("inword pairs", int(inw.sum()), "d hist", np.bincount(15 - J[inw]).tolist())


def _occ_forward(As, B, emb, h0, X, untied):
    """forward with an explicit per-step core stack As [T, chi, d, chi] (tied: copies of A); B/emb per step if untied.
    Returns logits at all positions [N, T, V] (identical to models.mpslm_apply / mpslm_untied_apply)."""
    import jax
    import jax.numpy as jnp
    T = X.shape[1]
    if untied:
        leafE = emb[jnp.arange(T)[None, :], X]
        Bs = B[:T]
    else:
        leafE = emb[X]
        Bs = jnp.broadcast_to(B, (T,) + B.shape)
    leaf = jnp.concatenate([jnp.ones(X.shape + (1,)), leafE], -1)
    leafn = leaf / jnp.linalg.norm(leaf, axis=-1, keepdims=True)
    h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
    lg = jnp.zeros(X.shape[0])

    def step(c, inp):
        h, lg = c
        lt, At, Bt = inp
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, At)
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        h, lg = v / vn, lg + jnp.log(vn[:, 0])
        return (h, lg), (h @ Bt) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]

    (_, _), outs = jax.lax.scan(step, (h, lg), (jnp.swapaxes(leafn, 0, 1), As[:T], Bs))
    outs = jnp.swapaxes(outs, 0, 1)
    return outs * jnp.exp(jnp.cumsum(jnp.log(jnp.linalg.norm(leaf, axis=-1)), axis=1))[..., None]


def drive(run, steps, n_train=65536, n_dec=16384):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    import jax
    import jax.numpy as jnp
    import data as D
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    untied = cfg["model"] == "mpslm_untied"
    lr = cfg["lr"]
    od = os.path.join(CACHE, "drive")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    pw = np.load(os.path.join(HERE, "data", "_dyn", "slow", "pw_sets.npz"))
    iw = np.load(os.path.join(CACHE, "inword_sets.npz"))
    spid = np.load(os.path.join(CACHE, "space_ids.npy"))
    groups = {}
    for nm, S_ in (("pw", pw), ("in", iw)):
        d = 15 - S_["J"]
        for dd in np.unique(d):
            m = d == dd
            if m.sum() >= 150:
                groups[f"{nm}_{dd}"] = np.where(m)[0]
        groups[f"{nm}_all"] = np.arange(len(d))
    for nm, lo, hi in (("pw_3to5", 3, 5), ("pw_6to8", 6, 8), ("pw_9to14", 9, 14)):
        d = 15 - pw["J"]
        groups[nm] = np.where((d >= lo) & (d <= hi))[0]
    dec_groups = ["pw_all", "pw_3to5", "pw_6to8", "pw_9to14", "in_all"]
    arrs, _ = D.load_text()
    rng = np.random.default_rng(123)
    tp = rng.integers(16, len(arrs["train"]), n_train)
    TX = arrs["train"][tp[:, None] + np.arange(-16, 0)].astype(np.int32)
    TY = arrs["train"][tp].astype(np.int32)
    TT = np.concatenate([TX[:, 1:], TY[:, None]], 1)

    def unpack(p):
        As = p["A"] if untied else jnp.broadcast_to(p["A"], (16,) + p["A"].shape)
        return As

    def logits(p, X):
        return _occ_forward(unpack(p), p["B"], p["emb"], p["h0"], X, untied)

    def C_of(p, X, Xb, Y):
        lo = jax.nn.log_softmax(logits(p, X)[:, -1])
        lb = jax.nn.log_softmax(logits(p, Xb)[:, -1])
        ar = jnp.arange(X.shape[0])
        return jnp.mean(lo[ar, Y] - lb[ar, Y]) / LN2

    def L_of(p, X, T):
        Z = logits(p, X)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), T[..., None], -1))

    gC = jax.jit(jax.grad(C_of))
    fC = jax.jit(C_of)
    gL = jax.jit(jax.grad(L_of))

    def setsof(g):
        S_ = pw if g.startswith("pw") else iw
        idx = groups[g]
        return S_["X"][idx], S_["Xb"][idx], S_["Y"][idx]

    def Cval(p, g):
        X, Xb, Y = setsof(g)
        tot = 0.0
        for i in range(0, len(X), 2000):
            tot += float(fC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))) * len(X[i:i + 2000])
        return tot / len(X)

    def Cgrad(p, g):
        X, Xb, Y = setsof(g)
        tot = None
        for i in range(0, len(X), 2000):
            gi = gC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))
            w = len(X[i:i + 2000]) / len(X)
            tot = jax.tree_util.tree_map(lambda a: a * w, gi) if tot is None else jax.tree_util.tree_map(lambda a, b: a + b * w, tot, gi)
        return tot

    def dot(a, b, keys=KEYS):
        return float(sum(jnp.vdot(a[k], b[k]) for k in keys))

    allst = ckpt_steps(run)
    occ_f = jax.jit(lambda As, B, emb, h0, X, tangent: jax.jvp(
        lambda A_: _occ_forward(A_, B, emb, h0, X, untied), (As,), (tangent,)))
    for st in steps:
        if str(st) in res:
            continue
        t0 = time.time()
        p = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, st).items()}
        # training gradient: 16 chunks of 4096 windows -> mean and chunk spread
        CHN = 4096
        gch = [gL(p, jnp.asarray(TX[i:i + CHN]), jnp.asarray(TT[i:i + CHN])) for i in range(0, n_train, CHN)]
        gLm = jax.tree_util.tree_map(lambda *a: sum(a) / len(a), *gch)
        nL = float(np.sqrt(dot(gLm, gLm)))
        # neighbours for the measured derivative
        i = allst.index(st)
        nb = {"pm1": (allst[i - 1], allst[i + 1]), "pm2": (allst[i - 2], allst[i + 2])} if i + 2 < len(allst) else {"pm1": (allst[i - 1], allst[i]), "pm2": (allst[i - 2], allst[i])}
        pn = {s: {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, s).items()} for pr in nb.values() for s in pr}
        row = dict(step=st, lr=lr, grad_L_norm=nL, groups={})
        Gs = {}
        for g in groups:
            G = Cgrad(p, g)
            Gs[g] = G
            nC = float(np.sqrt(dot(G, G)))
            dr = -dot(G, gLm)
            drs = [-dot(G, gc) for gc in gch]
            o = dict(n=int(len(groups[g])), C=Cval(p, g), grad_C_norm=nC, drive=dr, drive_se=float(np.std(drs) / np.sqrt(len(drs))),
                     cos=float(dr / max(nC * nL, 1e-30)),  # cos(grad C, -grad L)
                     drive_by_block={k: -dot(G, gLm, (k,)) for k in KEYS})
            for nm, (a, b) in nb.items():
                Ca, Cb = Cval(pn[a], g), Cval(pn[b], g)
                o[f"measured_{nm}"] = float((Cb - Ca) / (lr * (b - a)))
            row["groups"][g] = o
        # per-occurrence decomposition of the A-part of the drive
        dec = {}
        Xd, Td = jnp.asarray(TX[:n_dec]), jnp.asarray(TT[:n_dec])
        sp = spid[TX[:n_dec]]  # [N, 16] space/newline/eos at input position i
        csum = np.cumsum(sp, 1)
        As0 = unpack(p)
        Z0 = None
        for g in dec_groups:
            GA = Gs[g]["A"]
            S_jt = np.zeros((16, 16))
            S_jt_cross = np.zeros((16, 16))
            abs_b = np.zeros((16, 16))
            for j in range(16):
                tan = jnp.zeros_like(As0).at[j].set(GA[j] if untied else GA)
                Z, dZ = occ_f(As0, p["B"], p["emb"], p["h0"], Xd, tan)
                lp = jax.nn.log_softmax(Z, -1)
                P_ = jnp.exp(lp)
                # d loss_{b,t} = -(d z_y - sum_v p_v dz_v)
                dzy = jnp.take_along_axis(dZ, Td[..., None], -1)[..., 0]
                dl = -(dzy - jnp.sum(P_ * dZ, -1))
                a = -np.asarray(dl, np.float64) / (n_dec * 16)  # a_{b,j,t}: contribution of occurrence j (output t) to -<G, grad L>
                cross = (csum - csum[:, j:j + 1]) > 0  # any space among inputs j+1..t
                S_jt[j] = a.sum(0)
                S_jt_cross[j] = (a * cross).sum(0)
                abs_b[j] = np.abs(a).sum(0)
            gA_dec = jax.grad(L_of)(p, Xd, Td)["A"]
            direct = -float(jnp.vdot(GA, gA_dec))
            tot = S_jt.sum()
            dist = {}
            for dlt in range(16):
                m = np.array([[t - j == dlt for t in range(16)] for j in range(16)])
                dist[dlt] = dict(sum=float(S_jt[m].sum()), sum_cross=float(S_jt_cross[m].sum()), sum_within=float((S_jt - S_jt_cross)[m].sum()),
                                 abs_window_sum=float(abs_b[m].sum()))
            per_j = S_jt.sum(1)
            dec[g] = dict(total=float(tot), direct_check=direct, ratio_occ=float(abs(tot) / max(np.abs(per_j).sum(), 1e-30)),
                          ratio_jt=float(abs(tot) / max(np.abs(S_jt).sum(), 1e-30)),
                          ratio_window=float(abs(tot) / max(abs_b.sum(), 1e-30)),
                          ratio_dist=float(abs(tot) / max(sum(abs(v["sum"]) for v in dist.values()), 1e-30)),
                          ratio_dist_cross=float(abs(tot) / max(sum(abs(v["sum_cross"]) + abs(v["sum_within"]) for v in dist.values()), 1e-30)),
                          cross_total=float(S_jt_cross.sum()), within_total=float((S_jt - S_jt_cross).sum()),
                          per_occurrence=per_j.tolist(), by_distance=dist)
        row["decomposition"] = dec
        res[str(st)] = row
        json.dump(res, open(fn, "w"))
        log(run, st, f"{time.time() - t0:.0f}s", {g: (round(row['groups'][g]['drive'], 5), round(row['groups'][g]['measured_pm1'], 5)) for g in ('pw_all', 'in_all')})


def drive_avg(run, steps, K=512, n_full=8192, n_dec=8192, K_dec=32):
    """Time-averaged drive. At the edge of stability the instantaneous full-batch gradient is dominated by the oscillating sharp
    direction, so -<grad C, grad L(theta_t)> does not give dC/dtau. Here: replay the run's own SGD steps from checkpoint t (exact
    batches) for K steps; at every step take the full-batch gradient g_s on a fixed set of n_full windows; drive(K') = -<grad C(theta_t),
    mean_{s<K'} g_s>, to be compared with the measured (C(theta_{t+K}) - C(theta_t)) / (eta K) along the same replay and with the
    checkpoint finite differences. The per-occurrence decomposition (A part) is averaged over the first K_dec iterates."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import data as D
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    untied = cfg["model"] == "mpslm_untied"
    lr, Bsz = cfg["lr"], cfg["batch"]
    od = os.path.join(CACHE, "drive_avg")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    pw = np.load(os.path.join(HERE, "data", "_dyn", "slow", "pw_sets.npz"))
    iw = np.load(os.path.join(CACHE, "inword_sets.npz"))
    spid = np.load(os.path.join(CACHE, "space_ids.npy"))
    groups = {}
    dpw, diw = 15 - pw["J"], 15 - iw["J"]
    for dd in range(3, 15):
        groups[f"pw_{dd}"] = ("pw", np.where(dpw == dd)[0])
    for dd in (3, 4):
        groups[f"in_{dd}"] = ("in", np.where(diw == dd)[0])
    groups["pw_all"] = ("pw", np.arange(len(dpw)))
    groups["in_all"] = ("in", np.arange(len(diw)))
    for nm, lo, hi in (("pw_3to5", 3, 5), ("pw_6to8", 6, 8), ("pw_9to14", 9, 14)):
        groups[nm] = ("pw", np.where((dpw >= lo) & (dpw <= hi))[0])
    gnames = list(groups)
    dec_groups = ["pw_all", "pw_3to5", "pw_6to8", "pw_9to14", "in_all"]
    arrs, _ = D.load_text()
    tr = jnp.asarray(arrs["train"])
    rng = np.random.default_rng(321)
    tp = rng.integers(16, len(arrs["train"]), n_full)
    FX = jnp.asarray(arrs["train"][tp[:, None] + np.arange(-16, 0)].astype(np.int32))
    FT = jnp.asarray(np.concatenate([np.asarray(FX[:, 1:]), arrs["train"][tp][:, None].astype(np.int32)], 1))
    offs = jnp.arange(-16, 0)

    def unpack(p):
        return p["A"] if untied else jnp.broadcast_to(p["A"], (16,) + p["A"].shape)

    def logits(p, X):
        return _occ_forward(unpack(p), p["B"], p["emb"], p["h0"], X, untied)

    def L_of(p, X, T):
        Z = logits(p, X)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), T[..., None], -1))

    def C_of(p, X, Xb, Y):
        lo = jax.nn.log_softmax(logits(p, X)[:, -1])
        lb = jax.nn.log_softmax(logits(p, Xb)[:, -1])
        ar = jnp.arange(X.shape[0])
        return jnp.mean(lo[ar, Y] - lb[ar, Y]) / LN2

    gC, fC = jax.jit(jax.grad(C_of)), jax.jit(C_of)

    def setsof(g):
        S_ = pw if groups[g][0] == "pw" else iw
        idx = groups[g][1]
        return S_["X"][idx], S_["Xb"][idx], S_["Y"][idx]

    def Cval(p, g):
        X, Xb, Y = setsof(g)
        return sum(float(fC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))) * len(X[i:i + 2000])
                   for i in range(0, len(X), 2000)) / len(X)

    def Cgrad(p, g):
        X, Xb, Y = setsof(g)
        tot = None
        for i in range(0, len(X), 2000):
            gi = gC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))
            w = len(X[i:i + 2000]) / len(X)
            tot = jax.tree_util.tree_map(lambda a: a * w, gi) if tot is None else jax.tree_util.tree_map(lambda a, b: a + b * w, tot, gi)
        return tot

    def sample(key):
        pos = jax.random.randint(key, (Bsz,), 16, tr.shape[0])
        return tr[pos[:, None] + offs].astype(jnp.int32), tr[pos].astype(jnp.int32)

    def mb_loss(p, key):
        x, y = sample(key)
        return L_of(p, x, jnp.concatenate([x[:, 1:], y[:, None]], 1))

    sgd = jax.jit(lambda p, key: jax.tree_util.tree_map(lambda a, g: a - lr * g, p, jax.grad(mb_loss)(p, key)))
    gfull = jax.jit(lambda p: jax.grad(L_of)(p, FX, FT))
    occ_f = jax.jit(lambda As, B, emb, h0, X, tangent: jax.jvp(lambda A_: _occ_forward(A_, B, emb, h0, X, untied), (As,), (tangent,)))
    Xd, Td = FX[:n_dec], FT[:n_dec]
    sp = spid[np.asarray(Xd)]
    csum = np.cumsum(sp, 1)
    allst = ckpt_steps(run)
    for st in steps:
        if str(st) in res:
            continue
        t0 = time.time()
        p0 = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, st).items()}
        Gs = {g: Cgrad(p0, g) for g in gnames}
        Gf = jnp.stack([ravel_pytree(Gs[g])[0] for g in gnames])  # [n_groups, P]
        C0 = {g: Cval(p0, g) for g in gnames}
        # key chain of train.py up to step st
        _, kd = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
        for _ in range(st // 50):
            kd, _ = jax.random.split(kd)
        p = p0
        dots, gnorm, keys = [], [], []
        acc = None
        # decomposition accumulators (A part, averaged over the first K_dec iterates)
        dec_acc = {g: dict(a=np.zeros((n_dec, 16, 16)), n=0) for g in dec_groups}
        As_t = {g: Gs[g]["A"] for g in dec_groups}
        s_ = 0
        while s_ < K:
            kd, kk = jax.random.split(kd)
            ks = jax.random.split(kk, 50)
            for k in ks:
                if s_ >= K:
                    break
                g = gfull(p)
                gv = ravel_pytree(g)[0]
                dots.append(np.asarray(Gf @ gv))
                gnorm.append(float(jnp.linalg.norm(gv)))
                acc = gv if acc is None else acc + gv
                if s_ < K_dec:
                    As0 = unpack(p)
                    for gname in dec_groups:
                        GA = As_t[gname]
                        for j in range(16):
                            tan = jnp.zeros_like(As0).at[j].set(GA[j] if untied else GA)
                            Z, dZ = occ_f(As0, p["B"], p["emb"], p["h0"], Xd, tan)
                            lp = jax.nn.log_softmax(Z, -1)
                            dzy = jnp.take_along_axis(dZ, Td[..., None], -1)[..., 0]
                            dl = -(dzy - jnp.sum(jnp.exp(lp) * dZ, -1))
                            dec_acc[gname]["a"][:, j, :] += -np.asarray(dl, np.float64) / (n_dec * 16)
                        dec_acc[gname]["n"] += 1
                p = sgd(p, k)
                s_ += 1
        dots = -np.array(dots)  # [K, n_groups]: instantaneous drives along the replay
        CK = {g: Cval(p, g) for g in gnames}
        gbar = acc / K
        row = dict(step=st, K=K, lr=lr, grad_norm_inst_mean=float(np.mean(gnorm)), grad_norm_avg=float(jnp.linalg.norm(gbar)), groups={})
        i = allst.index(st)
        nb = (allst[i - 1], allst[min(i + 1, len(allst) - 1)])
        pa = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, nb[0]).items()}
        pb = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, nb[1]).items()}
        for gi, gname in enumerate(gnames):
            o = dict(n=int(len(groups[gname][1])), C=C0[gname], grad_C_norm=float(jnp.linalg.norm(Gf[gi])))
            for Kp in (1, 2, 4, 8, 32, 128, 512):
                if Kp <= K:
                    o[f"drive_K{Kp}"] = float(dots[:Kp, gi].mean())
            o["drive_inst_sd"] = float(dots[:, gi].std())
            o["cos_avg"] = float(-(Gf[gi] @ gbar) / (jnp.linalg.norm(Gf[gi]) * jnp.linalg.norm(gbar)))
            o["measured_replay"] = float((CK[gname] - C0[gname]) / (lr * K))
            o["measured_ckpt"] = float((Cval(pb, gname) - Cval(pa, gname)) / (lr * (nb[1] - nb[0])))
            row["groups"][gname] = o
        dec = {}
        for gname in dec_groups:
            a = dec_acc[gname]["a"] / max(dec_acc[gname]["n"], 1)  # [N, j, t]
            cross = np.stack([(csum - csum[:, j:j + 1]) > 0 for j in range(16)], 1)  # [N, j, t]
            valid = np.arange(16)[None, :, None] <= np.arange(16)[None, None, :]
            tot = float(a.sum())
            S_jt = a.sum(0)
            dist = {}
            for dlt in range(16):
                m = (np.arange(16)[None, :, None] + dlt == np.arange(16)[None, None, :])
                dist[dlt] = dict(sum=float((a * m).sum()), sum_cross=float((a * m * cross).sum()), sum_within=float((a * m * ~cross).sum()),
                                 abs_window=float(np.abs(a * m).sum()))
            dec[gname] = dict(total=tot, n_iter=dec_acc[gname]["n"], cross_total=float((a * cross).sum()), within_total=float((a * ~cross).sum()),
                              ratio_occ=float(abs(tot) / max(np.abs(S_jt.sum(1)).sum(), 1e-30)),
                              ratio_jt=float(abs(tot) / max(np.abs(S_jt).sum(), 1e-30)),
                              ratio_dist_cross=float(abs(tot) / max(sum(abs(v["sum_cross"]) + abs(v["sum_within"]) for v in dist.values()), 1e-30)),
                              ratio_window=float(abs(tot) / max(np.abs(a).sum(), 1e-30)),
                              ratio_window_by_cross={c: float(abs((a * (cross == (c == 'cross')) * valid).sum()) /
                                                          max(np.abs(a * (cross == (c == 'cross')) * valid).sum(), 1e-30)) for c in ("cross", "within")},
                              per_occurrence=S_jt.sum(1).tolist(), by_distance=dist)
        row["decomposition"] = dec
        res[str(st)] = row
        json.dump(res, open(fn, "w"))
        log(run, st, f"{time.time() - t0:.0f}s", {g: [round(row['groups'][g][k], 5) for k in ('drive_K1', 'drive_K8', f'drive_K{K}', 'measured_replay', 'measured_ckpt')] for g in ('pw_all', 'in_all')})


def drive_path(run, steps, K=1024, dec_groups=("pw_all", "in_all"), every=0, refresh=2048, tag=""):
    """Exact first-order drive along the actual SGD path. Replay the run's own K SGD steps from checkpoint t; at each step the
    minibatch gradient g_s (which IS the update) gives dC = -eta <grad C, g_s>; summing over the path gives the first-order
    prediction of C(theta_K) - C(theta_0) (with grad C at theta_0, at theta_K, and the trapezoid average), compared with the measured
    change along the replay. The A part of each step's drive is split into occurrences (positions) j and outputs t by JVPs on that
    step's own minibatch, so the decomposition sums exactly to the A part of the realised drive."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import data as D
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    untied = cfg["model"] == "mpslm_untied"
    lr, Bsz = cfg["lr"], cfg["batch"]
    od = os.path.join(CACHE, "drive_path")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}{tag}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    pw = np.load(os.path.join(HERE, "data", "_dyn", "slow", "pw_sets.npz"))
    iw = np.load(os.path.join(CACHE, "inword_sets.npz"))
    spid = jnp.asarray(np.load(os.path.join(CACHE, "space_ids.npy")))
    groups = {}
    dpw, diw = 15 - pw["J"], 15 - iw["J"]
    for dd in range(3, 15):
        groups[f"pw_{dd}"] = ("pw", np.where(dpw == dd)[0])
    for dd in (3, 4):
        groups[f"in_{dd}"] = ("in", np.where(diw == dd)[0])
    groups["pw_all"] = ("pw", np.arange(len(dpw)))
    groups["in_all"] = ("in", np.arange(len(diw)))
    for nm, lo, hi in (("pw_3to5", 3, 5), ("pw_6to8", 6, 8), ("pw_9to14", 9, 14)):
        groups[nm] = ("pw", np.where((dpw >= lo) & (dpw <= hi))[0])
    gnames = list(groups)
    arrs, _ = D.load_text()
    tr = jnp.asarray(arrs["train"])
    offs = jnp.arange(-16, 0)

    def unpack(p):
        return p["A"] if untied else jnp.broadcast_to(p["A"], (16,) + p["A"].shape)

    def logits(p, X):
        return _occ_forward(unpack(p), p["B"], p["emb"], p["h0"], X, untied)

    def L_of(p, X, T):
        Z = logits(p, X)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), T[..., None], -1))

    def C_of(p, X, Xb, Y):
        lo = jax.nn.log_softmax(logits(p, X)[:, -1])
        lb = jax.nn.log_softmax(logits(p, Xb)[:, -1])
        ar = jnp.arange(X.shape[0])
        return jnp.mean(lo[ar, Y] - lb[ar, Y]) / LN2

    gC, fC = jax.jit(jax.grad(C_of)), jax.jit(C_of)

    def setsof(g):
        S_ = pw if groups[g][0] == "pw" else iw
        idx = groups[g][1]
        return S_["X"][idx], S_["Xb"][idx], S_["Y"][idx]

    def Cval(p, g):
        X, Xb, Y = setsof(g)
        return sum(float(fC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))) * len(X[i:i + 2000])
                   for i in range(0, len(X), 2000)) / len(X)

    def Cgrad(p, g):
        X, Xb, Y = setsof(g)
        tot = None
        for i in range(0, len(X), 2000):
            gi = gC(p, jnp.asarray(X[i:i + 2000]), jnp.asarray(Xb[i:i + 2000]), jnp.asarray(Y[i:i + 2000]))
            w = len(X[i:i + 2000]) / len(X)
            tot = jax.tree_util.tree_map(lambda a: a * w, gi) if tot is None else jax.tree_util.tree_map(lambda a, b: a + b * w, tot, gi)
        return tot

    def sample(key):
        pos = jax.random.randint(key, (Bsz,), 16, tr.shape[0])
        x = tr[pos[:, None] + offs].astype(jnp.int32)
        return x, jnp.concatenate([x[:, 1:], tr[pos].astype(jnp.int32)[:, None]], 1)

    nG = len(dec_groups)

    def L_occ(As, rest, X, T):
        Z = _occ_forward(As, rest["B"], rest["emb"], rest["h0"], X, untied)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), T[..., None], -1))

    @jax.jit
    def step_plain(p, key, Gf, GAs):
        x, t = sample(key)
        As = unpack(p)
        rest = {k: p[k] for k in ("B", "emb", "h0")}
        gAs, grest = jax.grad(L_occ, argnums=(0, 1))(As, rest, x, t)  # gAs[j] = gradient through occurrence j
        g = dict(grest, A=gAs if untied else gAs.sum(0))
        gv = ravel_pytree({k: g[k] for k in KEYS})[0]
        occ = jnp.stack([jnp.einsum("jabc,jabc->j", gAs, GA) if untied else jnp.einsum("jabc,abc->j", gAs, GA) for GA in GAs])  # [nG, 16]
        p2 = jax.tree_util.tree_map(lambda a_, g_: a_ - lr * g_, p, {k: g[k] for k in KEYS})
        return p2, Gf @ gv, jnp.linalg.norm(gv), occ

    @jax.jit
    def step_fn(p, key, Gf, GAs):
        x, t = sample(key)
        g = jax.grad(L_of)(p, x, t)
        gv = ravel_pytree(g)[0]
        dots = Gf @ gv  # <grad C_group, g_s>
        As0 = unpack(p)
        cs = jnp.cumsum(spid[x], 1)
        cross = (cs[:, None, :] - cs[:, :, None]) > 0  # [b, j, t]: a space among inputs j+1..t

        def occ(j, GA):
            tan = jnp.zeros_like(As0).at[j].set(GA[j] if untied else GA)
            Z, dZ = jax.jvp(lambda A_: _occ_forward(A_, p["B"], p["emb"], p["h0"], x, untied), (As0,), (tan,))
            dzy = jnp.take_along_axis(dZ, t[..., None], -1)[..., 0]
            dl = dzy - jnp.sum(jax.nn.softmax(Z, -1) * dZ, -1)  # = -d loss_{b,t}
            return dl / (x.shape[0] * 16)  # a_{b,t} for occurrence j: contribution to -<G, g_s>
        outs = []
        for gi in range(nG):
            a = jnp.stack([occ(j, GAs[gi]) for j in range(16)], 1)  # [b, j, t]
            S = a.sum(0)
            Sc = (a * cross).sum(0)
            Ab = jnp.abs(a).sum(0)
            outs.append((S, Sc, Ab))
        p2 = jax.tree_util.tree_map(lambda a_, g_: a_ - lr * g_, p, g)
        return p2, dots, outs, jnp.linalg.norm(gv)

    allst = ckpt_steps(run)
    for st in steps:
        if str(st) in res:
            continue
        t0 = time.time()
        p0 = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, st).items()}
        Gs0 = {g: Cgrad(p0, g) for g in gnames}
        Gf0 = jnp.stack([ravel_pytree(Gs0[g])[0] for g in gnames])
        GAs = [Gs0[g]["A"] for g in dec_groups]
        Gf_start = Gf0
        C0 = {g: Cval(p0, g) for g in gnames}
        _, kd = jax.random.split(jax.random.PRNGKey(cfg["seed"]))
        for _ in range(st // 50):
            kd, _ = jax.random.split(kd)
        p = p0
        D0 = np.zeros(len(gnames))
        S_acc = [np.zeros((16, 16)) for _ in dec_groups]
        Sc_acc = [np.zeros((16, 16)) for _ in dec_groups]
        Ab_acc = [np.zeros((16, 16)) for _ in dec_groups]
        Sabs_step = [np.zeros((16, 16)) for _ in dec_groups]  # sum over steps of |per-step (j,t) contributions|
        gn = []
        dsteps = []
        n_dec = 0
        occ_acc = np.zeros((len(dec_groups), 16))
        s_ = 0
        while s_ < K:
            kd, kk = jax.random.split(kd)
            for k in jax.random.split(kk, 50):
                if s_ >= K:
                    break
                if s_ > 0 and s_ % refresh == 0:  # piecewise first order: refresh grad C on the path
                    Gs_r = {g: Cgrad(p, g) for g in gnames}
                    Gf0 = jnp.stack([ravel_pytree(Gs_r[g])[0] for g in gnames])
                    GAs = [Gs_r[g]["A"] for g in dec_groups]
                if every > 0 and s_ % every == 0:
                    p, dots, outs, gnorm = step_fn(p, k, Gf0, GAs)
                    for gi, (S, Sc, Ab) in enumerate(outs):
                        occ_acc[gi] += lr * np.asarray(S, np.float64).sum(1)
                    for gi, (S, Sc, Ab) in enumerate(outs):
                        S, Sc, Ab = np.asarray(S, np.float64), np.asarray(Sc, np.float64), np.asarray(Ab, np.float64)
                        S_acc[gi] += lr * S
                        Sc_acc[gi] += lr * Sc
                        Ab_acc[gi] += lr * Ab
                        Sabs_step[gi] += lr * np.abs(S)
                    n_dec += 1
                else:
                    p, dots, gnorm, occ = step_plain(p, k, Gf0, GAs)
                    occ_acc += -lr * np.asarray(occ, np.float64)
                dd = -lr * np.asarray(dots, np.float64)
                D0 += dd
                dsteps.append(dd[[gnames.index(g) for g in dec_groups]])
                gn.append(float(gnorm))
                s_ += 1
        GsK = {g: Cgrad(p, g) for g in gnames}
        GfK = jnp.stack([ravel_pytree(GsK[g])[0] for g in gnames])
        dth = ravel_pytree(p)[0] - ravel_pytree(p0)[0]
        D1 = np.asarray(GfK @ dth, np.float64)
        CK = {g: Cval(p, g) for g in gnames}
        i = allst.index(st)
        nb = (allst[i - 1], allst[min(i + 1, len(allst) - 1)])
        pa = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, nb[0]).items()}
        pb = {k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, nb[1]).items()}
        dsteps = np.array(dsteps)
        row = dict(step=st, K=K, lr=lr, minibatch_grad_norm_mean=float(np.mean(gn)), displacement=float(jnp.linalg.norm(dth)),
                   path_velocity_over_grad=float(jnp.linalg.norm(dth) / (lr * K * np.mean(gn))), groups={})
        for gi, g in enumerate(gnames):
            meas = CK[g] - C0[g]
            o = dict(n=int(len(groups[g][1])), C=C0[g], grad_C_norm=float(jnp.linalg.norm(Gf_start[gi])),
                     dC_measured=float(meas), dC_pred_path=float(D0[gi]), dC_pred_end_chord=float(D1[gi]), dC_pred_start_chord=float(Gf_start[gi] @ dth),
                     dC_pred_trap=float(D0[gi]),
                     rate_measured=float(meas / (lr * K)), rate_pred_path=float(D0[gi] / (lr * K)),
                     rate_ckpt=float((Cval(pb, g) - Cval(pa, g)) / (lr * (nb[1] - nb[0]))),
                     cos_path=float((Gf_start[gi] @ dth) / (jnp.linalg.norm(Gf_start[gi]) * jnp.linalg.norm(dth))))
            # long-run trend from the run's checkpoints within +-K/2 (linear fit of C vs steps)
            win = [s2 for s2 in allst if abs(s2 - (st + K / 2)) <= K / 2]
            if len(win) >= 3:
                cw = [Cval({k: jnp.asarray(v, jnp.float32) for k, v in load_np(run, s2).items()}, g) for s2 in win] if g in ("pw_all", "pw_9to14", "in_all", "pw_3to5", "pw_6to8") else None
                if cw is not None:
                    o["rate_ckpt_trend"] = float(np.polyfit(np.array(win, float), np.array(cw), 1)[0] / lr)
                    o["ckpt_window"] = [int(win[0]), int(win[-1]), len(win)]
            row["groups"][g] = o
        dec = {}
        for gi, g in enumerate(dec_groups):
            S, Sc, Ab, Sst = S_acc[gi], Sc_acc[gi], Ab_acc[gi], Sabs_step[gi]
            tot = float(S.sum())
            dist = {}
            for dlt in range(16):
                m = np.array([[t - j == dlt for t in range(16)] for j in range(16)])
                dist[dlt] = dict(sum=float(S[m].sum()), cross=float(Sc[m].sum()), within=float((S - Sc)[m].sum()), abs_steps=float(Sst[m].sum()),
                                 abs_windows=float(Ab[m].sum()))
            ds = dsteps[:, gi]
            oc = occ_acc[gi]
            exact_occ = dict(per_occurrence=oc.tolist(), total_A=float(oc.sum()), ratio_occ=float(abs(oc.sum()) / max(np.abs(oc).sum(), 1e-30)))
            if every != 1:  # (j, t, cross) split only valid when every step is decomposed
                dec[g] = dict(exact_occurrence=exact_occ, total_all_params=float(D0[gnames.index(g)]),
                              ratio_steps=float(abs(float(ds.sum())) / max(np.abs(ds).sum(), 1e-30)))
                continue
            dec[g] = dict(exact_occurrence=exact_occ, total_A=tot, n_steps_decomposed=n_dec, every=every, total_all_params=float(D0[gnames.index(g)]), cross_total=float(Sc.sum()), within_total=float((S - Sc).sum()),
                          ratio_occ=float(abs(tot) / max(np.abs(S.sum(1)).sum(), 1e-30)), ratio_jt=float(abs(tot) / max(np.abs(S).sum(), 1e-30)),
                          ratio_dist_cross=float(abs(tot) / max(sum(abs(v["cross"]) + abs(v["within"]) for v in dist.values()), 1e-30)),
                          ratio_steps=float(abs(float(ds.sum())) / max(np.abs(ds).sum(), 1e-30)),
                          ratio_steps_jt=float(abs(tot) / max(Sst.sum(), 1e-30)),
                          ratio_windows=float(abs(tot) / max(Ab.sum(), 1e-30)), per_occurrence=S.sum(1).tolist(), by_distance=dist)
        row["decomposition"] = dec
        res[str(st)] = row
        json.dump(res, open(fn, "w"))
        log(run, st, f"{time.time() - t0:.0f}s", {g: [round(row['groups'][g][k], 5) for k in ('dC_measured', 'dC_pred_path', 'rate_measured', 'rate_ckpt')] for g in ('pw_all', 'pw_9to14', 'in_all')})


# ============================================================================ phase-0 analysis -> slow.json
def _load(fn):
    p = os.path.join(CACHE, fn)
    return json.load(open(p)) if os.path.exists(p) else None


def analyse_p0():
    out = {}
    g = _load(f"gauge_{TIED}.json")
    if g:
        R = g["rows"]
        s1 = np.array([r["s1"] for r in R])
        d2 = np.array([r["d2"] for r in R])
        gl = np.array([r["gl2"] for r in R])
        o_ = np.array([r["orth2"] for r in R])
        win = {}
        for a, b in ((2000, 8000), (8000, 25000), (25000, 100700), (100700, 400001)):
            m = (s1 > a) & (s1 <= b)
            win[f"{a}-{b}"] = dict(n_intervals=int(m.sum()), energy_share_gl=float(gl[m].sum() / d2[m].sum()),
                                   energy_share_orth=float(o_[m].sum() / d2[m].sum()),
                                   length_share_gl=float(np.sqrt(gl[m]).sum() / np.sqrt(d2[m]).sum()),
                                   median_interval_share_gl=float(np.median(gl[m] / d2[m])))
        out["P0_gauge_GL"] = dict(run=TIED, integrated_by_window=win, chords=g["chord"], adjoint_rel_err=g["adjoint_rel_err"],
                                  gl_symmetry_logit_rel_err_100k=4.685e-15, intervals=R)
    h = _load(f"hankel_{TIED}.json")
    if h:
        I = h["intervals"]
        s1 = np.array([r["s1"] for r in I])
        win = {}
        for a, b in ((8000, 25000), (25000, 100700), (100700, 400001)):
            m = (s1 > a) & (s1 <= b)
            dG = np.array([r["Gh_rel_dG2"] for r in I])[m]
            rot = np.array([r["Gh_rot"] for r in I])[m]
            win[f"{a}-{b}"] = dict(Gh_sum_rel_dG2=float(dG.sum()), Gh_rot_frac_weighted=float((dG * rot).sum() / dG.sum()),
                                   mean_interval_rot_fut_top32=float(np.mean([r["rot_fut_top32"] for r in np.array(I)[m]])))
        out["P0_invariant_rotation"] = dict(run=TIED, by_window=win, long_interval_subspace_rotation=h["long"],
                                            gramian_reference_quanta_json={"8k-25k": {"G_in": 0.14, "G_out": 0.35}, "25k-100k": {"G_in": 0.23, "G_out": 0.28},
                                                                           "100k-end": {"G_in": 0.48, "G_out": 0.57}}, intervals=I)
    k = _load("klift.json")
    if k:
        out["P0_kernel_own_lifted"] = k
    for run in (TIED, UNTIED):
        d = _load(os.path.join("drive", f"{run}.json"))
        if d:
            out.setdefault("P0_drive_instantaneous", {})[run] = {st: dict(grad_L_norm=r["grad_L_norm"], groups={
                gname: {kk: v for kk, v in o.items()} for gname, o in r["groups"].items()},
                decomposition={gname: {kk: v for kk, v in o.items() if kk != "by_distance"} for gname, o in r["decomposition"].items()})
                for st, r in d.items()}
        d = _load(os.path.join("drive_avg", f"{run}.json"))
        if d:
            out.setdefault("P0_drive_avg512", {})[run] = d
        for tag in ("", "_jt"):
            d = _load(os.path.join("drive_path", f"{run}{tag}.json"))
            if d:
                out.setdefault("P0_drive_path" + tag, {})[run] = d
    return out


def write_p0(notes, superseded):
    S = json.load(open(SLOWJ))
    res = analyse_p0()
    S.update(res)
    S["_notes_phase0"] = notes
    S["_superseded_by_phase0"] = superseded
    # mark superseded notes in place
    nn = []
    for n in S["_notes"]:
        tag = next((v for k, v in superseded.items() if n.startswith(k)), None)
        nn.append(("[SUPERSEDED (phase 0): " + tag + "] " + n) if tag and not n.startswith("[SUPERSEDED") else n)
    S["_notes"] = nn
    json.dump(S, open(SLOWJ, "w"))
    log("wrote", SLOWJ, list(res))


if __name__ == "__main__":
    cmd = sys.argv[1]
    a = sys.argv[2:]
    wk = int(a[a.index("--workers") + 1]) if "--workers" in a else 8
    if cmd == "gauge":
        gauge_traj(a[0], wk)
    elif cmd == "glcheck":
        print(gl_symmetry_check(a[0], int(a[1])))
    elif cmd == "hankel":
        hankel(a[0], wk)
    elif cmd == "klift":
        klift()
    elif cmd == "prep":
        prep()
    elif cmd == "driveavg":
        kk = int(a[a.index("--K") + 1]) if "--K" in a else 512
        kdec = int(a[a.index("--Kdec") + 1]) if "--Kdec" in a else 32
        drive_avg(a[0], [int(x) for x in a[1:] if x.isdigit() and x not in (str(kk), str(kdec))], K=kk, K_dec=kdec)
    elif cmd == "drivepath":
        kk = int(a[a.index("--K") + 1]) if "--K" in a else 1024
        ev = int(a[a.index("--every") + 1]) if "--every" in a else 0
        dg = tuple(a[a.index("--groups") + 1].split(",")) if "--groups" in a else ("pw_all", "in_all")
        tag = a[a.index("--tag") + 1] if "--tag" in a else ""
        drive_path(a[0], [int(x) for x in a[1:] if x.isdigit() and x not in (str(kk), str(ev))], K=kk, every=ev, dec_groups=dg, tag=tag)
    elif cmd == "drive":
        drive(a[0], [int(x) for x in a[1:]])
    else:
        raise SystemExit(__doc__)
