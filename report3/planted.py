"""Planted-correlation benchmark ladder for the slow regime (report 3, phase 2).

python report3/planted.py corpus <name> '<json spec>'      build data/corpora/planted_<name>.npz (see make_corpus)
python report3/planted.py measure <run> [--every K] [--hess-every K] [--workers N]
                                                          per-checkpoint suite -> report3/data/_planted/<run>/ckpt_<step>.pkl
python report3/planted.py analyse                          -> report3/data/planted.json (predictions written first, then results)

Generator (B1/B2). A stream of independent episodes
    R, X, F_1, ..., F_{d-1}, Y, [P x gap]
R = reset marker, X uniform over 16 source symbols, F_i = d-1 DISTINCT deterministic filler symbols (slot i always shows F_i),
Y over 16 target symbols with P(Y=y | X=x) = (1/16)[1 + sum_k rho_k phi_k(x) psi_k(y)], phi_k, psi_k = +-1 Walsh functions
(zero mean, orthonormal under the uniform measure), P = optional pad symbol (episode density control).
Every symbol identifies its episode phase, so the deterministic skeleton (R->X class, X->F_1, F_i->F_{i+1}, F_{d-1}->Y class,
Y->R) is a bigram background that the model learns first; the ONLY non-local structure is the planted X->Y correlation, carried
across d-1 fillers. Why distinct fillers rather than one repeated filler or iid fillers: with one repeated filler (or iid fillers)
the model would also need a counter to know when Y comes, which is itself a slow multi-step escape and would confound the mode's
clock; with positional fillers the timing of Y is local and the transport across fillers is a fixed product of d-1 transfer
matrices. (The iid-uniform-bytes generator of Fable v2 section 6, where no carrier exists at all, is the regime-B probe; planned for B3.)
The stream is generated in exactly stratified blocks of 8192 episodes: within each block the (x, y) counts are exactly
8192 * P(x, y) (integers because every rho_k is a multiple of 1/32), shuffled. So the empirical data operator equals the planted
one exactly (no sampling noise in rho over the stream).
"""
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
CORPORA = os.path.join(ROOT, "data", "corpora")
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_planted")
OUT_JSON = os.path.join(HERE, "data", "planted.json")
CPU_CORES = os.environ.get("PLANTED_CORES", "22-29")  # 8 cores for all measurement workers together
CPU_ENV = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", JAX_DEFAULT_MATMUL_PRECISION="highest")

VOCAB = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
ID = {s: i for i, s in enumerate(VOCAB)}
RESET = ID["\n"]
PAD = ID[" "]
SOURCES = [ID[c] for c in "ABCDEFGHIJKLMNOP"]
TARGETS = [ID[c] for c in "abcdefghijklmnop"]
FILLERS = [ID[c] for c in "!\"',-.13:;?"]  # up to 11 fillers -> d <= 12
NSYM = 16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def walsh(S, n=NSYM):
    """+-1 Walsh function (-1)^popcount(x & S) on x = 0..n-1 (S != 0: zero mean, orthogonal for distinct S)."""
    x = np.arange(n)
    return np.array([(-1) ** bin(int(v) & S).count("1") for v in x], np.float64)


def make_corpus(name, spec):
    """spec: rho [list], phi_S [list], psi_S [list], d (lag), gap (pad symbols after Y, default 0), n_train, n_val (symbols),
    seed. Writes data/corpora/planted_<name>.npz (train, val uint8 ids, meta json)."""
    rho = [float(r) for r in spec["rho"]]
    phiS, psiS = list(spec["phi_S"]), list(spec["psi_S"])
    d, gap = int(spec["d"]), int(spec.get("gap", 0))
    assert 1 <= d <= len(FILLERS) + 1 and len(rho) == len(phiS) == len(psiS)
    assert sum(abs(r) for r in rho) < 1
    phi = np.array([walsh(S) for S in phiS])
    psi = np.array([walsh(S) for S in psiS])
    blk = 8192
    Pxy = (1.0 + np.einsum("k,kx,ky->xy", np.array(rho), phi, psi)) / NSYM ** 2 if rho else np.full((NSYM, NSYM), 1 / NSYM ** 2)
    cnt = Pxy * blk
    assert np.allclose(cnt, np.round(cnt)), "rho must be multiples of 1/32"
    cnt = np.round(cnt).astype(int)
    pairs = np.repeat(np.arange(NSYM * NSYM), cnt.ravel())  # one block: exact counts
    Lep = d + 2 + gap
    ep_tmpl = np.array([RESET, 0] + FILLERS[:d - 1] + [0] + [PAD] * gap, np.uint8)
    out = {}
    for split, n_sym, sd in (("train", spec.get("n_train", 32_000_000), 0), ("val", spec.get("n_val", 2_000_000), 1)):
        rng = np.random.default_rng([spec.get("seed", 0), sd])
        n_ep = int(np.ceil(n_sym / Lep / blk)) * blk
        pr = np.concatenate([rng.permutation(pairs) for _ in range(n_ep // blk)])
        ep = np.tile(ep_tmpl, (n_ep, 1))
        ep[:, 1] = np.array(SOURCES, np.uint8)[pr // NSYM]
        ep[:, d + 1] = np.array(TARGETS, np.uint8)[pr % NSYM]
        a = ep.ravel()
        kap = float(spec.get("noise", 0.0))
        if kap > 0:  # emission noise: each symbol independently replaced by a uniform draw from the full vocabulary
            m = rng.random(a.shape) < kap
            a = a.copy()
            a[m] = rng.integers(0, len(VOCAB), int(m.sum())).astype(np.uint8)
        out[split] = a
    exact = exact_operator(rho, phi, psi, float(spec.get("noise", 0.0)))
    meta = dict(name=name, spec=spec, rho=rho, phi_S=phiS, psi_S=psiS, d=d, gap=gap, L_ep=Lep, reset=RESET, pad=PAD,
                sources=SOURCES, targets=TARGETS, fillers=FILLERS[:d - 1], noise=float(spec.get("noise", 0.0)), exact=exact,
                doc="planted.py make_corpus: episodes R X F_1..F_{d-1} Y [pad*gap], P(y|x)=(1+sum rho phi psi)/16, stratified")
    os.makedirs(CORPORA, exist_ok=True)
    path = os.path.join(CORPORA, f"planted_{name}.npz")
    np.savez(path, train=out["train"], val=out["val"], meta=json.dumps(meta))
    log(f"wrote {path}: train {len(out['train'])} val {len(out['val'])} symbols, L_ep {Lep}")
    return path


def exact_operator(rho, phi, psi, kap, V=None):
    """Exact joint specification of the observed (X_obs, Y_obs) pair at the X / Y phases (episode phase = stream index mod L_ep,
    so the phase is known exactly; noise is iid). Hidden X uniform over the 16 sources, P(Y|X) planted, emission
    e(o | h) = (1-kap) delta(o,h) + kap/V over the V-symbol vocabulary.
    Returns: joint covariance of the indicators, conditional deviation, whitened strength, drive s (= E[phi(X_obs) psi(Y_obs)],
    phi/psi = 0 off the source/target alphabets), Bayes logit contrast a* = E_{x,y unif}[phi psi log P(Y_obs=y|X_obs=x)]."""
    V = V or len(VOCAB)
    K = len(rho)
    Pyx = (1.0 + np.einsum("k,kx,ky->xy", np.array(rho), phi, psi)) / NSYM if K else np.full((NSYM, NSYM), 1.0 / NSYM)
    Phid = Pyx / NSYM  # hidden joint P(X=x, Y=y) over (source, target) indices
    Ex = np.full((V, NSYM), kap / V)  # e(o | hidden source x)
    Ey = np.full((V, NSYM), kap / V)
    for x in range(NSYM):
        Ex[SOURCES[x], x] += 1 - kap
        Ey[TARGETS[x], x] += 1 - kap
    Pobs = Ex @ Phid @ Ey.T  # [V, V] joint of observed symbols at the X and Y phases
    px, py = Pobs.sum(1), Pobs.sum(0)
    Cjoint = Pobs - np.outer(px, py)
    Pcond = Pobs / np.maximum(px, 1e-300)[:, None]  # P(Y_obs | X_obs)
    S, T = np.array(SOURCES), np.array(TARGETS)
    out = {"kappa": kap, "V": V}
    out["joint_cov_planted_block_sv"] = np.linalg.svd(Cjoint[np.ix_(S, T)], compute_uv=False)[:max(K, 1)].tolist()
    sx, sy = px > 0, py > 0
    Mw = Cjoint[np.ix_(sx, sy)] / np.sqrt(np.outer(px[sx], py[sy]))  # whitened cross-covariance (canonical correlations)
    out["whitened_strength_sv"] = np.linalg.svd(Mw, compute_uv=False)[:max(K, 1)].tolist()
    out["cond_dev_planted_block_sv"] = np.linalg.svd(Pcond[np.ix_(S, T)] - py[T][None], compute_uv=False)[:max(K, 1)].tolist()
    for k in range(K):
        out[f"s_drive{k}"] = float(np.einsum("x,y,xy->", phi[k], psi[k], Pobs[np.ix_(S, T)]) / Pobs.sum())
        out[f"s_drive_given_src{k}"] = float(np.einsum("x,y,xy->", phi[k], psi[k], Pcond[np.ix_(S, T)]) / NSYM)
        L = np.log(Pcond[np.ix_(S, T)])
        out[f"a_star_bayes{k}"] = float(np.einsum("x,y,xy->", phi[k], psi[k], L) / NSYM ** 2)
        out[f"mass_targets_given_src{k}"] = float(Pcond[np.ix_(S, T)].sum(1).mean())
    return out


def corpus_meta(corpus):
    z = np.load(os.path.join(CORPORA, f"{corpus}.npz"), allow_pickle=False)
    return json.loads(str(z["meta"])), z


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "corpus":
    make_corpus(sys.argv[2], json.loads(sys.argv[3]))


# ============================================================================================ measurement
def load_run(run):
    cfg = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    meta, z = corpus_meta(cfg["corpus"])
    return cfg, meta, z


def ckpt_steps_of(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_params(run, step, cfg):
    import jax
    import jax.numpy as jnp
    import models as M
    V, chi, dd = len(VOCAB), cfg["chi"], cfg["d"]
    p = M.init_mpslm(jax.random.PRNGKey(0), V, chi, dd)
    if cfg["model"] == "mpslm_untied":
        p = M.untie_mpslm(p, cfg["n"])
    leaves, treedef = jax.tree_util.tree_flatten(p)
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)], jnp.float32) for i in range(len(leaves))])


class Probe:
    """Fixed measurement sets for one corpus (deterministic given the corpus):
    cf   : counterfactual set. For each X window-position i = 0..16-d, P val windows whose position i holds a source; each is
           replicated 16x with every source substituted at i. The Y prediction is the output at position j = i+d-1.
           Mode amplitude a_k = mean_{i,w} (1/16) sum_x phi_k(x) * (1/16) sum_y psi_k(y) z_j(y | w, x)  (exact phi-contrast).
    tr   : training-distribution windows (random offsets in the train stream) for loss gradients / curvature.
    ev   : natural held-out windows (val) for losses and the secondary (sampled) amplitude estimator."""

    def __init__(self, meta, z, n_cf=16, n_tr=1024, n_ev=4096, n=16, seed=0):
        self.meta, self.n = meta, n
        d = self.d = meta["d"]
        phiS, psiS, rho = list(meta["phi_S"]), list(meta["psi_S"]), list(meta["rho"])
        if not rho:  # rho = 0 control: measure the reference pattern of the B1 runs (phi S=7, psi S=11) at strength 0
            phiS, psiS, rho = [7], [11], [0.0]
        self.K = len(rho)
        self.phi = np.array([walsh(S) for S in phiS]).reshape(self.K, NSYM)
        self.psi = np.array([walsh(S) for S in psiS]).reshape(self.K, NSYM)
        self.rho = np.array(rho)
        val, tr = np.asarray(z["val"]), np.asarray(z["train"])
        rng = np.random.default_rng(seed)
        Lep = self.Lep = meta["L_ep"]
        self.kappa = meta.get("noise", 0.0)
        is_src = (np.arange(len(val)) % Lep) == 1  # X phase (phase = stream index mod L_ep; episodes start at index 0)
        self.pos_i = list(range(0, n - d + 1))  # X positions with Y prediction inside the window (j = i+d-1 <= 15)
        X = []
        for i in self.pos_i:
            starts = np.nonzero(is_src[i:len(val) - n - 1])[0]  # window start w with val[w+i] a source
            w = rng.choice(starts, n_cf, replace=False)
            win = val[w[:, None] + np.arange(n)]
            rep = np.repeat(win, NSYM, 0)
            rep[:, i] = np.tile(SOURCES, n_cf)
            X.append(rep)
        self.cf_X = np.stack(X).astype(np.int32)  # [n_i, n_cf*16, n]
        self.n_cf = n_cf
        self.cf_noise = np.mean(~np.isin(np.stack(X)[:, ::NSYM, :], SOURCES + TARGETS + FILLERS + [RESET, PAD]))
        wt = rng.integers(0, len(tr) - n - 1, n_tr)
        self.tr_X = tr[wt[:, None] + np.arange(n)].astype(np.int32)
        self.tr_Y = tr[wt[:, None] + np.arange(1, n + 1)].astype(np.int32)
        we = rng.integers(0, len(val) - n - 1, n_ev)
        self.ev_X = val[we[:, None] + np.arange(n)].astype(np.int32)
        self.ev_Y = val[we[:, None] + np.arange(1, n + 1)].astype(np.int32)
        # informative Y targets: target at output position j is a target symbol and its X (window position j+1-d) is visible
        jj = np.arange(n)[None, :]
        for nm, Xw, Yw, w0 in (("tr", self.tr_X, self.tr_Y, wt), ("ev", self.ev_X, self.ev_Y, we)):
            ph = (w0[:, None] + np.arange(1, n + 1)[None, :]) % Lep  # phase of each target
            setattr(self, nm + "_phase", ph)
            isY = (ph == d + 1) & (jj >= d - 1)
            xs = np.where(isY, np.take_along_axis(Xw, np.broadcast_to(np.clip(jj + 1 - d, 0, n - 1), Xw.shape), 1), 0)
            sidx = np.searchsorted(SOURCES, xs)
            sidx = np.clip(sidx, 0, NSYM - 1)
            ok = isY & np.isin(xs, SOURCES)
            setattr(self, nm + "_maskY", ok)  # informative phase with an observed source at the X position
            setattr(self, nm + "_maskYphase", isY)  # informative phase (all, including noise-corrupted X)
            setattr(self, nm + "_phi", np.where(ok[None], self.phi[:, sidx], 0.0))  # [K, B, n]
            yidx = np.clip(np.searchsorted(TARGETS, Yw), 0, NSYM - 1)
            setattr(self, nm + "_yidx", yidx)
        # exact data weights (section "constants"): W = fraction of all scored targets that are informative Y targets
        self.W_emp = float(self.tr_maskYphase.mean())
        ex = exact_operator(list(self.rho), self.phi, self.psi, self.kappa)
        self.exact = ex
        V = len(VOCAB)
        Pyx = (1.0 + np.einsum("k,kx,ky->xy", self.rho, self.phi, self.psi)) / NSYM if self.K else np.full((NSYM, NSYM), 1 / NSYM)
        Ex = np.full((V, NSYM), self.kappa / V)
        for x in range(NSYM):
            Ex[SOURCES[x], x] += 1 - self.kappa
        Ey = np.full((V, NSYM), self.kappa / V)
        for x in range(NSYM):
            Ey[TARGETS[x], x] += 1 - self.kappa
        Pobs = Ex @ (Pyx / NSYM) @ Ey.T
        self.Pcond = Pobs / np.maximum(Pobs.sum(1, keepdims=True), 1e-300)  # P(Y_obs | X_obs), [V, V]

    # ---------------------------------------------------------------- model pieces
    @staticmethod
    def logits(p, X, untied):
        import models as M
        return M.mpslm_untied_apply(p, X) if untied else M.mpslm_apply(p, X)

    @staticmethod
    def states(p, X, untied):
        """normalised states hhat [B, T, chi] and total log-scale L [B, T] (carried log-norm + leaf log-norms), so the
        multilinear (unnormalised) state is hhat * exp(L) and logits = exp(L) * hhat @ B."""
        import jax
        import jax.numpy as jnp
        Tn = X.shape[1]
        if untied:
            E = p["emb"][:Tn]
            leafE = E[jnp.arange(Tn)[None, :], X]
        else:
            leafE = p["emb"][X]
        leaf = jnp.concatenate([jnp.ones(X.shape + (1,)), leafE], -1)
        ln = jnp.linalg.norm(leaf, axis=-1)
        leafn = leaf / ln[..., None]
        As = p["A"][:Tn] if untied else jnp.broadcast_to(p["A"], (Tn,) + p["A"].shape)

        def step(c, inp):
            h, lg = c
            lt, At = inp
            v = jnp.einsum("bi,bj,ijk->bk", h, lt, At)
            vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
            return (v / vn, lg + jnp.log(vn[:, 0])), (v / vn, lg + jnp.log(vn[:, 0]))

        h = jnp.broadcast_to(p["h0"], (X.shape[0], p["h0"].shape[0]))
        _, (H, LG) = jax.lax.scan(step, (h, jnp.zeros(X.shape[0])), (jnp.swapaxes(leafn, 0, 1), As))
        return jnp.swapaxes(H, 0, 1), jnp.swapaxes(LG, 0, 1) + jnp.cumsum(jnp.log(ln), 1)

    def amp_fn(self, untied, k=0, i_sel=None):
        """a_k(p) on the counterfactual set (mean over X positions i, or only i_sel)."""
        import jax.numpy as jnp
        d, nc = self.d, self.n_cf
        phi, psi = jnp.asarray(self.phi[k]), jnp.asarray(self.psi[k])
        tg = jnp.asarray(TARGETS)
        ii = self.pos_i if i_sel is None else i_sel
        Xs = [jnp.asarray(self.cf_X[self.pos_i.index(i)][:, :i + d]) for i in ii]

        def f(p):
            tot = 0.0
            for i, Xi in zip(ii, Xs):
                z = self.logits(p, Xi, untied)[:, i + d - 1][:, tg]  # [nc*16, 16]
                c = (z @ psi / NSYM).reshape(nc, NSYM)
                tot = tot + jnp.mean(c @ phi / NSYM)
            return tot / len(ii)
        return f

    def loss_fn(self, untied, which="all", per_pos=False):
        """training CE on the tr windows (mean over windows x 16 positions, as in train.py); which='Y' keeps only the
        informative Y targets (same normalisation, so L = L_Y + L_rest)."""
        import jax
        import jax.numpy as jnp
        X, Y = jnp.asarray(self.tr_X), jnp.asarray(self.tr_Y)
        m = jnp.asarray(self.tr_maskYphase, jnp.float32)

        def f(p):
            lp = jax.nn.log_softmax(self.logits(p, X, untied), -1)
            ce = -jnp.take_along_axis(lp, Y[..., None], -1)[..., 0]  # [B, n]
            if which == "Y":
                ce = ce * m
            return jnp.mean(ce, 0) / self.n if per_pos else jnp.mean(ce)
        return f


def lanczos_top(hvp, v0, iters=30):
    """Largest-algebraic Ritz pairs of a symmetric operator (full reorthogonalisation). Returns (evals desc, Ritz vectors)."""
    import jax.numpy as jnp
    Q = [v0 / jnp.linalg.norm(v0)]
    al, be = [], []
    for it in range(iters):
        w = hvp(Q[-1])
        a_ = float(jnp.vdot(w, Q[-1]))
        al.append(a_)
        for q in Q:
            w = w - jnp.vdot(w, q) * q
        for q in Q:
            w = w - jnp.vdot(w, q) * q
        b = float(jnp.linalg.norm(w))
        if b < 1e-12 or it == iters - 1:
            break
        be.append(b)
        Q.append(w / b)
    k = len(al)
    Tm = np.diag(al) + np.diag(be[:k - 1], 1) + np.diag(be[:k - 1], -1)
    ev, U = np.linalg.eigh(Tm)
    order = np.argsort(-ev)
    Qm = jnp.stack(Q[:k])
    return ev[order], [jnp.asarray(U[:, j]) @ Qm for j in order]


def lanczos_bottom(hvp, v0, iters=24):
    """Smallest-algebraic Ritz pairs (Lanczos on -H)."""
    ev, R = lanczos_top(lambda v: -hvp(v), v0, iters)
    return -ev, R


def _flat(p):
    from jax.flatten_util import ravel_pytree
    return ravel_pytree(p)


def block_energy(vec_tree):
    tot = sum(float(np.sum(np.asarray(v, np.float64) ** 2)) for v in vec_tree.values())
    return {k: float(np.sum(np.asarray(v, np.float64) ** 2)) / max(tot, 1e-300) for k, v in vec_tree.items()}


def spectra(p, untied, pr, k_vec=16):
    """Absolute Tucker spectra (trained gauge) + top singular vectors for frame tracking + planted-pattern overlaps."""
    A, B, E = (np.asarray(p[k], np.float64) for k in ("A", "B", "emb"))
    tg, sc = np.array(TARGETS), np.array(SOURCES)
    out = {}

    def one(At, Bt, Et, suf):
        for m, leg in enumerate(("in", "leg", "out")):
            Mx = np.moveaxis(At, m, 0).reshape(At.shape[m], -1)
            U, S, _ = np.linalg.svd(Mx, full_matrices=False)
            out[f"A_{leg}{suf}"] = S
            out[f"U_A_{leg}{suf}"] = U[:, :k_vec].astype(np.float32)
        Bc = Bt - Bt.mean(1, keepdims=True)
        U, S, _ = np.linalg.svd(Bc, full_matrices=False)
        out[f"B{suf}"], out[f"U_B{suf}"] = S, U[:, :k_vec].astype(np.float32)
        Ec = Et - Et.mean(0)
        out[f"emb_c{suf}"] = np.linalg.svd(Ec, compute_uv=False)
        out[f"normA{suf}"], out[f"normB{suf}"], out[f"normE{suf}"] = (float(np.linalg.norm(x)) for x in (At, Bc, Et))
        for k in range(pr.K):
            ps, ph = pr.psi[k] / 4.0, pr.phi[k] / 4.0  # unit vectors on the target / source symbols
            r = Bc[:, tg] @ ps  # read vector (chi): B's psi-contrast
            e = Et[sc].T @ ph  # embedding phi-contrast of the sources (d-1)
            out[f"read{k}{suf}"] = float(np.linalg.norm(r))
            out[f"read_frac{k}{suf}"] = float(np.linalg.norm(r) ** 2 / max(np.linalg.norm(Bc[:, tg]) ** 2, 1e-300))
            out[f"embw{k}{suf}"] = float(np.linalg.norm(e))
            out[f"embw_frac{k}{suf}"] = float(np.linalg.norm(e) ** 2 / max(np.linalg.norm(Et[sc] - Et[sc].mean(0)) ** 2, 1e-300))
            # A along the source-contrast leaf direction [0, e]: ||A x_2 u|| / ||A x_2 (mean source leaf)||
            u = np.concatenate([[0.0], e]) / max(np.linalg.norm(e), 1e-300)
            lm = np.concatenate([[1.0], Et[sc].mean(0)])
            out[f"Aleg_w{k}{suf}"] = float(np.linalg.norm(np.einsum("ijk,j->ik", At, u)) /
                                           max(np.linalg.norm(np.einsum("ijk,j->ik", At, lm / np.linalg.norm(lm))), 1e-300))
    if untied:
        for t in range(A.shape[0]):
            one(A[t], B[t], E[t], f"@{t}")
    else:
        one(A, B, E, "")
    out["h0"] = float(np.linalg.norm(p["h0"]))
    return out


_FN_CACHE = {}


def _fns(pr, untied, p):
    """jitted functions built once per (probe, model kind); data passed as arguments (no large constants, no recompiles)."""
    key = (id(pr), untied)
    if key in _FN_CACHE:
        return _FN_CACHE[key]
    import jax
    import jax.numpy as jnp
    d = pr.d
    _, unr = _flat(p)
    tg = jnp.asarray(TARGETS)
    F = {}
    F["logits"] = jax.jit(lambda p, X: Probe.logits(p, X, untied))
    F["states"] = jax.jit(lambda p, X: Probe.states(p, X, untied))
    cfX = [jnp.asarray(pr.cf_X[n][:, :i + d]) for n, i in enumerate(pr.pos_i)]
    F["cfX_long"] = [jnp.asarray(pr.cf_X[n][:, :min(i + d + 3, pr.n)]) for n, i in enumerate(pr.pos_i)]
    F["cfX"] = cfX

    def amp_i(p, Xi, i, phi, psi):  # one X position i (static through the shape of Xi)
        z = Probe.logits(p, Xi, untied)[:, i + d - 1][:, tg]
        c = (z @ psi / NSYM).reshape(pr.n_cf, NSYM)
        return jnp.mean(c @ phi / NSYM)
    F["amp_i"] = jax.jit(amp_i, static_argnums=(2,))

    def amp_flat(v, Xs, phi, psi):
        pp = unr(v)
        return sum(amp_i(pp, Xi, i, phi, psi) for i, Xi in zip(pr.pos_i, Xs)) / len(Xs)

    def ce_mat(v, X, Y):
        lp = jax.nn.log_softmax(Probe.logits(unr(v), X, untied), -1)
        return -jnp.take_along_axis(lp, Y[..., None], -1)[..., 0]  # [B, n]

    L = lambda v, X, Y, m: jnp.mean(ce_mat(v, X, Y) * m)
    Lpos = lambda v, X, Y, m: jnp.mean(ce_mat(v, X, Y) * m, 0) / pr.n
    F["grad_a"] = jax.jit(jax.grad(amp_flat))
    F["grad_L"] = jax.jit(jax.grad(L))
    F["hvp_a"] = jax.jit(lambda v, t, Xs, phi, psi: jax.jvp(lambda w: jax.grad(amp_flat)(w, Xs, phi, psi), (v,), (t,))[1])
    F["hvp_L"] = jax.jit(lambda v, t, X, Y, m: jax.jvp(lambda w: jax.grad(L)(w, X, Y, m), (v,), (t,))[1])

    def curv_pos(v, t, X, Y, m):  # per-position second directional derivative along t
        g1 = lambda e: jax.jvp(lambda e_: Lpos(v + e_ * t, X, Y, m), (e,), (jnp.ones_like(e),))[1]
        return jax.jvp(g1, (jnp.zeros(()),), (jnp.ones(()),))[1]
    F["curv_pos"] = jax.jit(curv_pos)
    F["unr"] = unr
    _FN_CACHE[key] = F
    return F


def measure_ckpt(p, pr, cfg, hess=True, lanczos_iters=16, n_ritz=8, p_next=None):
    import jax
    import jax.numpy as jnp
    untied = cfg["model"] == "mpslm_untied"
    d = pr.d
    F = _fns(pr, untied, p)
    out = {"spec": spectra(p, untied, pr)}
    # ---- amplitudes (counterfactual, exact contrast), per mode and per X position
    for k in range(pr.K):
        phi, psi = jnp.asarray(pr.phi[k], jnp.float32), jnp.asarray(pr.psi[k], jnp.float32)
        out[f"a{k}_i"] = np.array([float(F["amp_i"](p, Xi, i, phi, psi)) for i, Xi in zip(pr.pos_i, F["cfX"])])
        out[f"a{k}"] = float(np.mean(out[f"a{k}_i"]))
    # ---- transport of the phi-contrast through the fillers (counterfactual set), mode 0
    rel = np.zeros((len(pr.pos_i), d))
    cdir = np.zeros((d, p["A"].shape[-1]))
    mY_ = []
    for n_i, i in enumerate(pr.pos_i):
        H, L = F["states"](p, F["cfX"][n_i])
        H, L = np.asarray(H[:, i:i + d], np.float64), np.asarray(L[:, i:i + d], np.float64)  # [nc*16, d, chi], [nc*16, d]
        H = H.reshape(pr.n_cf, NSYM, d, -1)
        L = L.reshape(pr.n_cf, NSYM, d)
        u = H * np.exp(L - L.mean(1, keepdims=True))[..., None]
        delta = np.einsum("x,wxkc->wkc", pr.phi[0] / NSYM, u)
        mean = u.mean(1)
        rel[n_i] = np.mean(np.linalg.norm(delta, axis=-1) / np.linalg.norm(mean, axis=-1), 0)
        cdir += np.sum(delta / np.linalg.norm(mean, axis=-1, keepdims=True), 0)
        mY_.append(mean[:, d - 1] / np.linalg.norm(mean[:, d - 1], axis=-1, keepdims=True))
    Mb = np.concatenate(mY_)  # normalised x-averaged Y-prediction states (background part)
    Ub, Sb, _ = np.linalg.svd(Mb.T, full_matrices=False)
    out["bgY_sv"] = Sb[:16] / np.sqrt(len(Mb))
    out["bgY_U"] = Ub[:, :16].astype(np.float32)
    out["contrast_dir"] = (cdir / np.maximum(np.linalg.norm(cdir, axis=-1, keepdims=True), 1e-300)).astype(np.float32)
    out["contrast_coherence"] = float(np.linalg.norm(cdir[d - 1]) / max(np.sum(rel[:, d - 1]) * pr.n_cf, 1e-300))
    out["rel_contrast"] = rel  # [i, k]: |phi-contrast| / |mean state|, k steps after X (multilinear states)
    # proper read amplitude: component of B's psi-read along the carried contrast at the Y-prediction state (the static
    # random-init part of B's psi column dominates |B psi_hat| and hides the learned read)
    psiV_ = np.zeros(len(VOCAB)); psiV_[TARGETS] = pr.psi[0] / 4.0
    Bn = np.asarray(p["B"], np.float64)
    if Bn.ndim == 3:
        Bn = Bn[8]
    rvec = (Bn - Bn.mean(-1, keepdims=True)) @ psiV_
    out["read_along_cY"] = float(rvec @ out["contrast_dir"][d - 1])
    out["read_cos_cY"] = float(out["read_along_cY"] / (np.linalg.norm(rvec) + 1e-300))
    out["gamma_d"] = float(np.exp(np.mean(np.log(rel[:, d - 1] / rel[:, 0]))))
    # ---- carried-but-unread variance: x-dependence of the predictions where the target does not depend on x.
    # V_k = E_w mean_x KL(p(.|w,x) || mean_x p(.|w,x)) at the output k steps after X (k = 0..d-2: filler predictions,
    # k = d-1: the Y prediction (read), k = d, d+1, d+2: after Y), in nats, averaged over the X positions where available.
    Vk = np.full((len(pr.pos_i), d + 3), np.nan)
    for n_i, i in enumerate(pr.pos_i):
        Zl = np.asarray(F["logits"](p, F["cfX_long"][n_i]), np.float64)  # [nc*16, len, V]
        for k_ in range(d + 3):
            j = i + k_
            if j >= Zl.shape[1]:
                break
            z = Zl[:, j].reshape(pr.n_cf, NSYM, -1)
            lpz = z - z.max(-1, keepdims=True); lpz = lpz - np.log(np.exp(lpz).sum(-1, keepdims=True))
            pz = np.exp(lpz)
            pbar = pz.mean(1, keepdims=True)
            Vk[n_i, k_] = float(np.mean(np.sum(pz * (lpz - np.log(pbar + 1e-300)), -1)))
    out["unread_var"] = np.nanmean(Vk, 0)
    # ---- natural held-out windows: losses by target class, sampled amplitude
    Z = np.asarray(F["logits"](p, jnp.asarray(pr.ev_X)), np.float64)
    lp = Z - Z.max(-1, keepdims=True)
    lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
    ce = -np.take_along_axis(lp, pr.ev_Y[..., None], -1)[..., 0]
    mY = pr.ev_maskY
    out["ce_all"] = float(ce.mean())
    if pr.kappa == 0:
        Pyx = np.full(ce.shape, 1.0 / NSYM)
        for k in range(pr.K):
            Pyx = Pyx + pr.rho[k] * pr.ev_phi[k] * pr.psi[k][pr.ev_yidx] / NSYM
        out["exc_Y"] = float(np.mean((ce + np.log(Pyx))[mY]))  # excess over Bayes at informative Y targets (nats)
    else:  # Bayes given (X_obs, Y_obs) only (ignores the small extra phase information of the rest of the window)
        xo = np.take_along_axis(pr.ev_X, np.broadcast_to(np.clip(np.arange(pr.n)[None] + 1 - d, 0, pr.n - 1), pr.ev_X.shape), 1)
        out["exc_Y"] = float(np.mean((ce + np.log(pr.Pcond[xo, pr.ev_Y]))[mY]))
    ph = pr.ev_phase
    det = (ph != 1) & (ph != d + 1)  # targets whose clean symbol is deterministic given the phase
    out["ce_det"] = float(ce[det].mean())
    out["ce_det_ref"] = float(-(1 - pr.kappa + pr.kappa / len(VOCAB)) * np.log(1 - pr.kappa + pr.kappa / len(VOCAB))
                              - (pr.kappa * (len(VOCAB) - 1) / len(VOCAB)) * np.log(max(pr.kappa / len(VOCAB), 1e-300)))
    out["exc_src"] = float(ce[ph == 1].mean() - np.log(NSYM))
    out["exc_Yblind"] = float(ce[(ph == d + 1) & ~pr.ev_maskYphase].mean() - np.log(NSYM))
    for k in range(pr.K):
        c = Z[..., TARGETS] @ pr.psi[k] / NSYM
        out[f"a{k}_nat"] = float(np.sum(pr.ev_phi[k] * c) / mY.sum())
        out[f"a{k}_nat_j"] = np.array([float(np.sum((pr.ev_phi[k] * c)[:, j]) / max(mY[:, j].sum(), 1)) for j in range(pr.n)])
    if not hess:
        return out
    # ---- kernel, drive, curvature of the mode (mode 0). Gradients are of the actual training forward pass (models.py),
    # so they include the log-norm scale paths (logits = B h exp(logn)).
    unr = F["unr"]
    flat = _flat(p)[0]
    phi, psi = jnp.asarray(pr.phi[0], jnp.float32), jnp.asarray(pr.psi[0], jnp.float32)
    Xs = F["cfX"]
    X, Y = jnp.asarray(pr.tr_X), jnp.asarray(pr.tr_Y)
    m1 = jnp.ones(X.shape, jnp.float32)
    mYp = jnp.asarray(pr.tr_maskYphase, jnp.float32)
    ga = F["grad_a"](flat, Xs, phi, psi)
    gL = F["grad_L"](flat, X, Y, m1)
    gY = F["grad_L"](flat, X, Y, mYp)
    out["K_aa"] = float(jnp.vdot(ga, ga))
    out["K_aa_block"] = {k: float(np.sum(np.asarray(v, np.float64) ** 2)) for k, v in unr(ga).items()}
    out["G_full"] = float(jnp.vdot(ga, gL))  # da/dt (gradient flow) = -eta * G_full
    out["G_Y"] = float(jnp.vdot(ga, gY))
    out["gradL_norm"] = float(jnp.linalg.norm(gL))
    hvp_a = lambda t: F["hvp_a"](flat, t, Xs, phi, psi)
    hvp_L = lambda t: F["hvp_L"](flat, t, X, Y, m1)
    hvp_LY = lambda t: F["hvp_L"](flat, t, X, Y, mYp)
    v0 = ga + 1e-3 * jnp.linalg.norm(ga) * jax.random.normal(jax.random.PRNGKey(1), ga.shape)
    ev, R = lanczos_top(hvp_a, v0, lanczos_iters)
    out["Ha_evals"] = ev[:n_ritz]
    out["Ha_top_block"] = block_energy(unr(R[0]))
    if untied:  # where along the chain the top eigenvector lives (energy per position of A, B, emb)
        t = unr(R[0])
        out["Ha_top_pos"] = {k: np.sum(np.asarray(t[k], np.float64).reshape(t[k].shape[0], -1) ** 2, 1) for k in ("A", "B", "emb")}
    out["ga_dot_top"] = float(jnp.vdot(ga, R[0]) / (jnp.linalg.norm(ga) + 1e-30))
    # ---- escape direction: most negative curvature of the TRAINING loss inside S = span(top Ritz vectors of H_a, grad a).
    # Prediction: d ln a/dt = 2 eta |lam_min(S)|.
    Qs = [R[j] for j in range(min(n_ritz, len(R)))] + [ga]
    Qm = np.linalg.qr(np.stack([np.asarray(q, np.float64) for q in Qs], 1))[0]
    Qj = [jnp.asarray(Qm[:, j], jnp.float32) for j in range(Qm.shape[1])]
    HQ = [hvp_L(q) for q in Qj]
    HYQ = [hvp_LY(q) for q in Qj]
    MS = np.array([[float(jnp.vdot(a_, b_)) for b_ in HQ] for a_ in Qj]); MS = (MS + MS.T) / 2
    MY = np.array([[float(jnp.vdot(a_, b_)) for b_ in HYQ] for a_ in Qj]); MY = (MY + MY.T) / 2
    HAQ = [hvp_a(q) for q in Qj]
    MA = np.array([[float(jnp.vdot(a_, b_)) for b_ in HAQ] for a_ in Qj]); MA = (MA + MA.T) / 2
    out["M_L"], out["M_LY"], out["M_a"] = MS, MY, MA  # H_L, H_{L_Y}, H_a projected on S (orthonormal basis Q)
    out["Q_block"] = [block_energy(unr(q)) for q in Qj]
    out["Q_dot_ga"] = np.array([float(jnp.vdot(q, ga)) for q in Qj])
    eY, UY = np.linalg.eigh(MY)  # data-driven escape direction: most negative curvature of the informative-Y loss in S
    vY = UY[:, 0]
    out["vY_HL"], out["vY_HLY"], out["vY_Ha"] = float(vY @ MS @ vY), float(eY[0]), float(vY @ MA @ vY)
    eS, US = np.linalg.eigh(MS)
    out["HL_S_evals"] = eS[:6]
    out["HLY_S_evals"] = np.linalg.eigvalsh(MY)[:6]
    uS = sum(float(US[j, 0]) * Qj[j] for j in range(len(Qj)))
    out["uS_HLY"] = float(US[:, 0] @ MY @ US[:, 0])  # curvature of the Y-target loss alone along uS
    out["uS_Ha"] = float(jnp.vdot(uS, hvp_a(uS)))  # data-operator part: uS_HLY ~ -W s uS_Ha + Y-target Gauss-Newton
    out["uS_block"] = block_energy(unr(uS))
    out["uS_dot_ga"] = float(jnp.vdot(uS, ga) / (jnp.linalg.norm(ga) + 1e-30))
    if untied:
        t = unr(uS)
        out["uS_pos"] = {k: np.sum(np.asarray(t[k], np.float64).reshape(t[k].shape[0], -1) ** 2, 1) for k in ("A", "B", "emb")}
    # ---- two-factor reduced model (Fable regime A with explicit coefficients): read factor b = r (x) psi_hat in B (the planted
    # readout direction; the Tucker analysis shows it is a clean new singular direction of B), write/transport partner h = the
    # non-B part of H_L b; alternate (b <- psi-read part of H_L h, h <- non-B part of H_L b) a few times, then the 2x2 reduced
    # Hessian [[p_b, -g], [-g, p_h]] on (b, h): g = coupling (= W s c_d in the theory), p_b, p_h = background penalties.
    # Predicted escape rate of a = 2 eta * (-lam_min) with lam_min = (p_b+p_h)/2 - sqrt(((p_b-p_h)/2)^2 + g^2).
    pt = unr(jnp.zeros_like(flat))
    psiV = jnp.zeros(len(VOCAB)).at[jnp.asarray(TARGETS)].set(psi / 4.0)
    Bkey = "B"

    def mk_b(r):
        t = {k_: jnp.zeros_like(v_) for k_, v_ in pt.items()}
        if untied:
            t[Bkey] = r[:, :, None] * psiV[None, None, :]  # r [T, chi]
        else:
            t[Bkey] = r[:, None] * psiV[None, :]
        return _flat(t)[0]

    def read_part(v):
        Bv = unr(v)[Bkey]
        return Bv @ psiV  # [chi] or [T, chi]

    def nonB(v):
        t = unr(v)
        t = {**t, Bkey: jnp.zeros_like(t[Bkey])}
        return _flat(t)[0]

    cY = jnp.asarray(out["contrast_dir"][d - 1], jnp.float32)
    r0 = jnp.broadcast_to(cY, (pr.n, cY.shape[0])) if untied else cY
    b = mk_b(r0); b = b / jnp.linalg.norm(b)
    for name_, hv in (("tf", hvp_L), ("tfY", hvp_LY)):
        bb = b
        for _ in range(3):
            h = -nonB(hv(bb)); h = h / (jnp.linalg.norm(h) + 1e-30)
            bb = mk_b(-read_part(hv(h))); bb = bb / (jnp.linalg.norm(bb) + 1e-30)
        h = -nonB(hv(bb)); h = h / (jnp.linalg.norm(h) + 1e-30)
        Hb, Hh = hv(bb), hv(h)
        pb, ph, g = float(jnp.vdot(bb, Hb)), float(jnp.vdot(h, Hh)), -float(jnp.vdot(h, Hb))
        lam = (pb + ph) / 2 - np.sqrt(((pb - ph) / 2) ** 2 + g ** 2)
        out[f"{name_}_pb"], out[f"{name_}_ph"], out[f"{name_}_g"], out[f"{name_}_lam"] = pb, ph, g, float(lam)
        out[f"{name_}_h_block"] = block_energy(unr(h))
        out[f"{name_}_g_a"] = float(jnp.vdot(h, hvp_a(bb)))  # data-operator coupling: theory g = W s * (h^T H_a b)
        if name_ == "tf":
            out["tf_b_read_ov_cY"] = float(abs(jnp.vdot(read_part(bb).ravel(), r0.ravel())) /
                                           (jnp.linalg.norm(read_part(bb)) * jnp.linalg.norm(r0) + 1e-30))
    # tf2: read factor fixed to the contrast direction with the background Y-state subspace removed (directions carrying
    # >= 1e-4 of the x-averaged state energy), so that b does not bias the target logits; partner h = -(non-B part of H_L b).
    kb = int(np.sum(out["bgY_sv"] ** 2 > 1e-4))
    Ubk = jnp.asarray(out["bgY_U"][:, :kb])
    rperp = cY - Ubk @ (Ubk.T @ cY)
    out["tf2_kbg"], out["tf2_rperp_frac"] = kb, float(jnp.linalg.norm(rperp) / jnp.linalg.norm(cY))
    b2 = mk_b(jnp.broadcast_to(rperp, (pr.n, rperp.shape[0])) if untied else rperp); b2 = b2 / jnp.linalg.norm(b2)
    for name_, hv in (("tf2", hvp_L), ("tf2Y", hvp_LY)):
        Hb = hv(b2)
        h = -nonB(Hb); h = h / (jnp.linalg.norm(h) + 1e-30)
        Hh = hv(h)
        pb, ph, g = float(jnp.vdot(b2, Hb)), float(jnp.vdot(h, Hh)), -float(jnp.vdot(h, Hb))
        out[f"{name_}_pb"], out[f"{name_}_ph"], out[f"{name_}_g"] = pb, ph, g
        out[f"{name_}_lam"] = float((pb + ph) / 2 - np.sqrt(((pb - ph) / 2) ** 2 + g ** 2))
        out[f"{name_}_g_a"] = float(jnp.vdot(h, hvp_a(b2)))
    # ---- read contraction mu_r: eta * Fisher/Hessian curvature of the training loss along b = c_Y (x) psi_hat in B
    cYn = np.asarray(out["contrast_dir"][d - 1], np.float64)
    tmB = {k_: jnp.zeros_like(v_) for k_, v_ in pt.items()}
    if untied:
        tmB[Bkey] = jnp.asarray(np.broadcast_to(np.outer(cYn, np.asarray(psiV)), pt[Bkey].shape), jnp.float32)
    else:
        tmB[Bkey] = jnp.asarray(np.outer(cYn, np.asarray(psiV)), jnp.float32)
    bR = _flat(tmB)[0]; bR = bR / jnp.linalg.norm(bR)
    out["mu_r_readcurv"] = float(cfg["lr"] * jnp.vdot(bR, hvp_L(bR)))
    out["mu_r_readcurv_Y"] = float(cfg["lr"] * jnp.vdot(bR, hvp_LY(bR)))
    # ---- T-curv: curvature along the actual parameter velocity to the next checkpoint
    if p_next is not None:
        vel = _flat(p_next)[0] - flat
        nv = float(jnp.linalg.norm(vel))
        if nv > 0:
            vh = vel / nv
            out["vel_norm"] = nv
            out["vel_curv"] = float(jnp.vdot(vh, hvp_L(vh)))
            out["vel_curv_Y"] = float(jnp.vdot(vh, hvp_LY(vh)))
            out["vel_dot_uS"] = float(jnp.vdot(vh, uS))
            out["vel_dot_ga"] = float(jnp.vdot(vh, ga) / (jnp.linalg.norm(ga) + 1e-30))
    # ---- n_eff: coherence of the per-position curvature along the escape vector uS and the H_a top vector
    # (at a saddle the drive is second order, kappa_tau = v^T H_tau v), full per-position loss and its informative-Y part
    for nm, vec in (("uS", uS), ("top", R[0])):
        for lab, mm in (("full", m1), ("Y", mYp)):
            c = np.asarray(F["curv_pos"](flat, vec, X, Y, mm), np.float64)
            out[f"n_eff_{nm}_{lab}"] = float(c.sum() ** 2 / max(np.sum(c ** 2), 1e-300))
            out[f"curv_pos_{nm}_{lab}"] = c
    return out


def _worker(run, steps, hess_steps, tag):
    import jax  # noqa
    cfg, meta, z = load_run(run)
    pr = Probe(meta, z)
    cdir = os.path.join(CACHE, run)
    for st in steps:
        f = os.path.join(cdir, f"ckpt_{st}.pkl")
        want_h = st in hess_steps
        if os.path.exists(f):
            with open(f, "rb") as fh:
                old = pickle.load(fh)
            if (not want_h) or ("tf2_lam" in old):
                continue
        p = load_params(run, st, cfg)
        allst = ckpt_steps_of(run)
        nxt = [s_ for s_ in allst if s_ > st]
        p_next = load_params(run, nxt[0], cfg) if (want_h and nxt) else None
        t = time.time()
        o = measure_ckpt(p, pr, cfg, hess=want_h, p_next=p_next)
        if p_next is not None:
            o["next_step"] = nxt[0]
        o["step"] = st
        with open(f + ".tmp", "wb") as fh:
            pickle.dump(o, fh)
        os.replace(f + ".tmp", f)
        log(f"[{tag}] {run} {st} a0={o['a0']:.4g} hess={want_h} {time.time() - t:.1f}s")


def measure_run(run, every=1, hess_every=4, workers=8, hess_max_step=None):
    workers = min(workers, 8)
    """CPU workers over the checkpoints of a run (resumable: cached per checkpoint). Checkpoints that are still being written are
    picked up on a later call."""
    import subprocess
    steps = ckpt_steps_of(run)[::every]
    hess = set(steps[::hess_every]) if hess_every else set()
    if hess_max_step is not None:
        hess = {s for s in hess if s <= hess_max_step}
    os.makedirs(os.path.join(CACHE, run), exist_ok=True)
    hl = sorted(hess)
    rest = [s_ for s_ in steps if s_ not in hess]
    chunks = [hl[w::workers] + rest[w::workers] for w in range(workers)]  # Hessian checkpoints spread over the workers
    env = {**os.environ, **CPU_ENV}
    procs = []
    for w, ch in enumerate(chunks):
        if not ch:
            continue
        code = (f"import sys; sys.path.insert(0, {HERE!r}); sys.path.insert(0, {ROOT!r}); import planted as P; "
                f"P._worker({run!r}, {ch!r}, {sorted(hess & set(ch))!r}, 'w{w}')")
        # all workers share one fixed set of CPU_CORES cores (taskset), so the total load stays <= len(CPU_CORES) whatever
        # threads XLA starts; the env also pins every BLAS / Eigen pool to one thread
        lo, hi = (int(x) for x in CPU_CORES.split("-"))
        core = str(lo + w % (hi - lo + 1))  # one core per worker: XLA ignores the thread env for its own pools
        procs.append(subprocess.Popen(["taskset", "-c", core, sys.executable, "-c", code], env=env, cwd=HERE))
    rc = [pr_.wait() for pr_ in procs]
    log(f"measure {run}: {len(steps)} ckpts, {len(hess)} with hessian, rc {rc}")


def load_trace(run):
    cdir = os.path.join(CACHE, run)
    recs = []
    for f in os.listdir(cdir):
        if f.endswith(".pkl"):
            with open(os.path.join(cdir, f), "rb") as fh:
                recs.append(pickle.load(fh))
    return sorted(recs, key=lambda r: r["step"])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "measure":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--hess-every", type=int, default=4)
    ap.add_argument("--hess-max-step", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    measure_run(a.run, a.every, a.hess_every, a.workers, a.hess_max_step)


# ============================================================================================ analysis
def _cross(t, y, thr):
    """first upward crossing of thr (linear interpolation in t); None if never."""
    for n in range(1, len(y)):
        if y[n - 1] < thr <= y[n]:
            return float(t[n - 1] + (thr - y[n - 1]) / (y[n] - y[n - 1]) * (t[n] - t[n - 1]))
    return None


def summarize(run, k=0):
    tr = load_trace(run)
    cfg, meta, _ = load_run(run)
    eta, d, Lep = cfg["lr"], meta["d"], meta["L_ep"]
    rho_planted = meta["rho"][k] if meta["rho"] else 0.0
    ex = meta.get("exact") or exact_operator(meta["rho"], np.array([walsh(S) for S in meta["phi_S"]]).reshape(-1, NSYM),
                                              np.array([walsh(S) for S in meta["psi_S"]]).reshape(-1, NSYM), 0.0)
    rho = ex.get(f"s_drive{k}", 0.0)  # exact drive per informative-phase target (= rho when noise-free)
    W = (cfg["n"] + 1 - d) / (cfg["n"] * Lep)
    t = np.array([r["step"] for r in tr], float)
    a = np.array([r[f"a{k}"] if f"a{k}" in r else np.nan for r in tr])
    ce_det = np.array([r["ce_det"] for r in tr])
    out = dict(run=run, model=cfg["model"], chi=cfg["chi"], lr=eta, eps=cfg["init_scale"], rho=rho_planted, s_drive=rho, d=d,
               L_ep=Lep, W=W, kappa=meta.get("noise", 0.0),
               steps=t.tolist(), a=a.tolist(), ce_det=ce_det.tolist(), exc_Y=[r["exc_Y"] for r in tr],
               gamma_d=[r["gamma_d"] for r in tr], rel0=[float(np.mean(r["rel_contrast"][:, 0])) for r in tr])
    ref = tr[0].get("ce_det_ref", 0.0)
    ib = np.nonzero(ce_det < ref + 0.5)[0]
    out["t_bg"] = float(t[ib[0]]) if len(ib) else None
    if not rho or out["t_bg"] is None:
        return out
    astar = float(ex.get(f"a_star_bayes{k}", np.arctanh(rho)))
    out["a_star"] = astar
    out["a_final"] = float(np.nanmean(a[-5:]))
    for q in (0.1, 0.5, 0.9):
        out[f"t{int(q * 100)}"] = _cross(t, a, q * astar)
    n0 = ib[0]
    out["a0"] = float(a[n0])
    # growth window: from the background escape until a reaches a*/4, where a > 0
    win = [n for n in range(n0, len(t)) if 0 < a[n] < astar / 4]
    if out["t50"] is not None:
        win = [n for n in win if t[n] <= out["t50"]]
    hw = [n for n in win if "HL_S_evals" in tr[n]]
    out["n_win"], out["n_win_hess"] = len(win), len(hw)
    if len(win) >= 3:
        tw, lw = t[win], np.log(a[win])
        out["lam_meas"] = float(np.polyfit(tw, lw, 1)[0])
        # instantaneous measured rate between consecutive checkpoints
        out["rate_inst"] = [[float((t[m] + t[m + 1]) / 2), float((np.log(a[m + 1]) - np.log(a[m])) / (t[m + 1] - t[m]))]
                            for m in win if m + 1 < len(t) and a[m + 1] > 0]
    if hw:
        lamS = np.array([-tr[n]["HL_S_evals"][0] for n in hw])
        lamHa = np.array([tr[n]["Ha_evals"][0] for n in hw])
        uSHa = np.array([tr[n]["uS_Ha"] for n in hw])
        out["lam_pred_S"] = float(2 * eta * np.mean(lamS))  # 2 eta |lambda_min(H_L restricted to the mode subspace)|
        out["lam_pred_S_series"] = [[float(t[n]), float(2 * eta * l)] for n, l in zip(hw, lamS)]
        out["lam_pred_Ha"] = float(2 * eta * W * rho * np.mean(lamHa))  # naive: 2 eta W rho lam_max(H_a)
        out["lam_pred_uS_Ha"] = float(2 * eta * W * rho * np.mean(uSHa))  # data-operator part along the escape vector
        out["HLY_S"] = float(np.mean([tr[n]["HLY_S_evals"][0] for n in hw]))
        out["HL_S"] = float(-np.mean(lamS))
        out["uS_block"] = {b: float(np.mean([tr[n]["uS_block"][b] for n in hw])) for b in ("A", "B", "emb")}
        for nm in ("n_eff_uS_Y", "n_eff_uS_full", "n_eff_top_Y", "n_eff_top_full"):
            out[nm] = float(np.median([tr[n][nm] for n in hw]))
        Ks = np.array([tr[n]["K_aa"] for n in hw])
        aa = a[hw]
        if len(hw) >= 3 and np.all(aa > 0):
            sl = float(np.polyfit(np.log(aa), np.log(Ks), 1)[0])
            out["K_slope"] = sl
            out["m_from_K"] = float(2 / (2 - sl)) if sl < 2 else None
        vc = [tr[n].get("vel_curv") for n in hw if "vel_curv" in tr[n]]
        out["vel_curv"] = float(np.median(vc)) if vc else None
    if out.get("lam_pred_S") and out["a0"] > 0:
        out["t50_pred"] = out["t_bg"] + float(np.log(astar / out["a0"] - 1) / out["lam_pred_S"])
    if out.get("t10") and out.get("t90"):
        out["width"] = out["t90"] - out["t10"]
        if out.get("lam_meas"):
            out["width_pred_from_lam_meas"] = float(np.log(81) / out["lam_meas"])
    return out


def analyse(runs):
    J = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {}
    J.setdefault("runs", {})
    for r in runs:
        try:
            J["runs"][r] = summarize(r)
        except FileNotFoundError as e:
            log("skip", r, e)
    json.dump(J, open(OUT_JSON, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    return J


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "analyse":
    analyse(sys.argv[2:])


def tucker_mode(run, every=1, k=0):
    """Is the planted mode a Tucker direction? Per checkpoint (trained gauge, absolute values):
    B: right singular vectors (symbol space) of the row-centred readout; the one most aligned with psi_hat (on the target
       symbols) -> its singular value, rank index and overlap; continuous tracking by maximal overlap with the previous frame.
    A_leg: left singular vectors (leaf space, d) vs the source-contrast leaf direction u = [0, E_src^T phi_hat] / norm.
    A_out / A_in: state-space singular vectors vs the measured phi-contrast direction right after X (contrast_dir[0]) and at the
       Y-prediction state (contrast_dir[d-1])."""
    cfg, meta, _ = load_run(run)
    untied = cfg["model"] == "mpslm_untied"
    tr = {r["step"]: r for r in load_trace(run)}
    steps = [s for s in ckpt_steps_of(run) if s in tr][::every]
    phi = walsh(meta["phi_S"][k]) / 4
    psi = walsh(meta["psi_S"][k]) / 4
    psi_v = np.zeros(len(VOCAB)); psi_v[TARGETS] = psi
    d = meta["d"]
    rows, prev = [], None
    for st in steps:
        p = load_params(run, st, cfg)
        A, B, E = (np.asarray(p[x], np.float64) for x in ("A", "B", "emb"))
        if untied:  # use the position where the Y prediction is made for X at position 8-d+1 .. report position 8
            A, B, E = A[8], B[8], E[8 - d + 1]
        Bc = B - B.mean(1, keepdims=True)
        U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
        ov = (Vt @ psi_v) ** 2
        j = int(np.argmax(ov))
        row = dict(step=st, a=tr[st][f"a{k}"], B_sv=S[:24].tolist(), B_psi_idx=j, B_psi_sv=float(S[j]), B_psi_ov=float(ov[j]),
                   B_psi_proj=float(np.linalg.norm(Bc @ psi_v)))
        if prev is not None:  # continuity of the psi-aligned direction
            row["B_psi_cont"] = float(abs(Vt[j] @ prev))
        prev = Vt[j]
        u = np.concatenate([[0.0], E[SOURCES].T @ phi]); u /= np.linalg.norm(u)
        Ul, Sl, _ = np.linalg.svd(np.moveaxis(A, 1, 0).reshape(A.shape[1], -1), full_matrices=False)
        ovl = (Ul.T @ u) ** 2
        jl = int(np.argmax(ovl))
        row.update(leg_sv=Sl[:12].tolist(), leg_u_idx=jl, leg_u_ov=float(ovl[jl]), leg_u_energy=float(np.linalg.norm(np.einsum("ijk,j->ik", A, u))))
        cd = tr[st]["contrast_dir"]
        for leg, m in (("out", 2), ("in", 0)):
            Us, Ss, _ = np.linalg.svd(np.moveaxis(A, m, 0).reshape(A.shape[m], -1), full_matrices=False)
            for kk, nm in ((0, "c0"), (d - 1, "cY")):
                o = (Us.T @ cd[kk]) ** 2
                jj = int(np.argmax(o))
                row[f"{leg}_{nm}_idx"], row[f"{leg}_{nm}_ov"], row[f"{leg}_{nm}_sv"] = jj, float(o[jj]), float(Ss[jj])
                row[f"{leg}_{nm}_energy"] = float(np.linalg.norm(np.moveaxis(A, m, 0).reshape(A.shape[m], -1).T @ cd[kk]))
            row[f"{leg}_sv"] = Ss[:24].tolist()
        rows.append(row)
    return rows


# ============================================================================================ TinyStories mixture (positive control)
TS_RESET = ID["<unk>"]  # 8e-6 of TinyStories bytes
TS_FILLERS = [ID["X"], ID["Q"], ID[";"]]  # 1.7e-6, 5.6e-6, 5.2e-6: fixed positional fillers (d <= 4)
TS_SOURCES = [ID[c] for c in "abcdefghijklmnop"]
TS_TARGETS = [ID[c] for c in "ABCDEFGHIJKLMNOP"]


def make_ts_mixture(name, spec):
    """TinyStories train/val with planted episodes <unk> X F_1..F_{d-1} Y inserted after random spaces, so that a fraction p of
    all bytes are episode bytes. X uniform over 16 lowercase letters a-p, P(Y|X) = (1/16)(1 + sum rho phi psi) over the
    capitals A-P (+-1 Walsh patterns: both marginals uniform for every rho, so the rho = 0 twin has identical marginals),
    fillers = fixed rare symbols X Q ; (no counting needed). Episode (x, y) counts exactly stratified in blocks of 8192.
    Saves train, val and the episode start indices train_ep / val_ep."""
    import data as D
    arrs, _ = D.load_text()
    rho, phiS, psiS = [float(r) for r in spec["rho"]], list(spec["phi_S"]), list(spec["psi_S"])
    d, p = int(spec["d"]), float(spec["p"])
    assert 1 <= d <= len(TS_FILLERS) + 1
    phi = np.array([walsh(S) for S in phiS]).reshape(len(rho), NSYM)
    psi = np.array([walsh(S) for S in psiS]).reshape(len(rho), NSYM)
    Pxy = (1.0 + np.einsum("k,kx,ky->xy", np.array(rho), phi, psi)) / NSYM ** 2 if rho else np.full((NSYM, NSYM), 1 / NSYM ** 2)
    blk = 8192
    cnt = np.round(Pxy * blk).astype(int)
    assert np.allclose(Pxy * blk, cnt)
    pairs = np.repeat(np.arange(NSYM * NSYM), cnt.ravel())
    Lep = d + 2
    out = {}
    for split, sd in (("train", 0), ("val", 1)):
        a = np.asarray(arrs[split])
        rng = np.random.default_rng([spec.get("seed", 0), sd, 7])
        n_ep = int(round(p * len(a) / (Lep * (1 - p))))
        n_ep = int(np.ceil(n_ep / blk)) * blk
        sp = np.nonzero(a == PAD)[0]
        ins = np.sort(rng.choice(sp, n_ep, replace=len(sp) < n_ep)) + 1  # insert right after a space
        pr = np.concatenate([rng.permutation(pairs) for _ in range(n_ep // blk)])
        ep = np.tile(np.array([TS_RESET, 0] + TS_FILLERS[:d - 1] + [0], np.uint8), (n_ep, 1))
        ep[:, 1] = np.array(TS_SOURCES, np.uint8)[pr // NSYM]
        ep[:, d + 1] = np.array(TS_TARGETS, np.uint8)[pr % NSYM]
        pieces, last = [], 0
        starts = ins + Lep * np.arange(n_ep)  # episode start indices in the mixed stream
        segs = np.split(a, ins)
        mixed = np.empty(len(a) + n_ep * Lep, np.uint8)
        pos = 0
        for k, s in enumerate(segs):
            mixed[pos:pos + len(s)] = s; pos += len(s)
            if k < n_ep:
                mixed[pos:pos + Lep] = ep[k]; pos += Lep
        assert pos == len(mixed)
        out[split], out[split + "_ep"] = mixed, starts.astype(np.int64)
    meta = dict(name=name, kind="ts_mixture", spec=spec, rho=rho, phi_S=phiS, psi_S=psiS, d=d, p=p, L_ep=Lep, reset=TS_RESET,
                sources=TS_SOURCES, targets=TS_TARGETS, fillers=TS_FILLERS[:d - 1],
                exact={**{f"s_drive{k}": rho[k] for k in range(len(rho))}, **{f"a_star_bayes{k}": float(np.arctanh(rho[k])) for k in range(len(rho))}},
                doc="planted.py make_ts_mixture: TinyStories with planted episodes <unk> X fillers Y after random spaces")
    path = os.path.join(CORPORA, f"planted_{name}.npz")
    np.savez(path, train=out["train"], val=out["val"], train_ep=out["train_ep"], val_ep=out["val_ep"], meta=json.dumps(meta))
    log(f"wrote {path}: train {len(out['train'])} ({len(out['train_ep'])} episodes, {len(out['train_ep']) * Lep / len(out['train']):.4f} of bytes)")
    return path


class TSProbe:
    """Amplitude probe for the TinyStories mixture: counterfactual windows built from natural val text with an episode written
    in at window position i (X at i, Y predicted at i+d-1), all 16 sources substituted."""

    def __init__(self, meta, z, n_cf=16, n=16, seed=0):
        self.meta, self.n, self.d = meta, n, meta["d"]
        self.K = len(meta["rho"])
        self.phi = np.array([walsh(S) for S in meta["phi_S"]]).reshape(self.K, NSYM)
        self.psi = np.array([walsh(S) for S in meta["psi_S"]]).reshape(self.K, NSYM)
        val = np.asarray(z["val"])
        rng = np.random.default_rng(seed)
        d = self.d
        self.pos_i = list(range(1, n - d + 1))  # the reset marker sits at i-1
        X = []
        for i in self.pos_i:
            w = rng.integers(0, len(val) - n - 1, n_cf)
            win = val[w[:, None] + np.arange(n)].copy()
            win[:, i - 1] = TS_RESET
            win[:, i + 1:i + d] = np.array(TS_FILLERS[:d - 1], np.uint8)
            rep = np.repeat(win, NSYM, 0)
            rep[:, i] = np.tile(TS_SOURCES, n_cf)
            X.append(rep)
        self.cf_X = np.stack(X).astype(np.int32)
        self.n_cf = n_cf

    def amps(self, p, untied=False):
        import jax.numpy as jnp
        tg = jnp.asarray(TS_TARGETS)
        out = []
        for k in range(self.K):
            phi, psi = jnp.asarray(self.phi[k]), jnp.asarray(self.psi[k])
            vals = []
            for n_i, i in enumerate(self.pos_i):
                Xi = jnp.asarray(self.cf_X[n_i][:, :i + self.d])
                z = Probe.logits(p, Xi, untied)[:, i + self.d - 1][:, tg]
                c = (z @ psi / NSYM).reshape(self.n_cf, NSYM)
                vals.append(float(jnp.mean(c @ phi / NSYM)))
            out.append(vals)
        return np.array(out)  # [K, positions]


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "tsmix":
    make_ts_mixture(sys.argv[2], json.loads(sys.argv[3]))
