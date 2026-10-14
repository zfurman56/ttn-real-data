"""Behaviour-level (mostly gauge-free) structure of the trained shared-core chain (uniform MPS LM) on TinyStories bytes.

Usage: python structure_chain_behaviour.py [--quick]      -> report2/data/chain_behaviour.json

Sections (each label says which numbers are gauge-free / trained gauge / min-norm gauge):
  memory       : perturb one letter k bytes back, track centred-logit L2 and JS of next-byte predictions vs bytes since the
                 difference; split by the strongest boundary crossed; per-step contraction by the consumed byte.     [gauge-free]
  families     : behavioural fingerprint of each frequent byte (change of centred logits when appended to shared prefixes);
                 cosine matrix + clustering; compared with embedding cosine and per-byte transfer-matrix (M_x) cosine in the
                 trained and the min-norm gauge.                                       [behaviour gauge-free; emb/M_x gauge-dependent]
  commutator   : JS(ctx.ab, ctx.ba) for frequent byte pairs, vs empirical trigram order sensitivity and the algebraic
                 commutator ||[M_a, M_b]|| (gauge-dependent).
  hankel       : spectra of [prefix x next byte] (and [prefix x two-byte suffix]) centred log-prob matrices: model from the
                 start state (WFA Hankel, rank <= chi for the linear version), model marginal over real contexts ending in the
                 prefix, and empirical Witten-Bell n-gram estimates.                                          [gauge-free]
  atlas        : PCA of states over val positions (trained gauge, min-norm gauge, gauge-free centred logits), per-step
                 log-norm increment (gauge-dependent) vs predicted entropy.
  per_byte_loss: val bits/byte split by target byte.                                                          [gauge-free]

Model facts (models.py:mpslm_apply): leaf(x) = [1, emb(x)] (normalised; its norm is carried in the scale),
h <- normalise(h . M_x), M_x = sum_j leafn_j(x) A[:, j, :], logits = (h B) exp(s), s = sum of log state norms + log leaf norms.
"""
import json
import os
import sys
import time

for _k, _v in dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
    os.environ.setdefault(_k, _v)

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import analysis as AN  # noqa: E402
import data as D  # noqa: E402
import gauge as G  # noqa: E402
import models as M  # noqa: E402
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report2", "data", "chain_behaviour.json")
RUN_A = "txt_mps_chi64_lr0.003_ce"
RUN_B = "txt_mps_chi128_ce_lr0.001"
LN2 = np.log(2.0)


# ============================================================================================ helpers
def sig4(x):
    """Recursively convert to plain JSON types, floats rounded to 4 significant digits, NaN/inf -> None."""
    if isinstance(x, dict):
        return {str(k): sig4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sig4(v) for v in x]
    if isinstance(x, np.ndarray):
        return sig4(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not np.isfinite(x):
            return None
        return float(f"{x:.4g}")
    return x


def log_softmax(Z):
    Z = Z - Z.max(-1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(-1, keepdims=True))


def centred(Z):
    return Z - Z.mean(-1, keepdims=True)


def entropy_bits(Z):
    L = log_softmax(Z)
    return -(np.exp(L) * L).sum(-1) / LN2


def js_bits(Z1, Z2):
    L1, L2 = log_softmax(Z1), log_softmax(Z2)
    P1, P2 = np.exp(L1), np.exp(L2)
    Mx = 0.5 * (P1 + P2)
    Lm = np.log(np.maximum(Mx, 1e-300))
    return np.maximum(0.5 * (P1 * (L1 - Lm)).sum(-1) + 0.5 * (P2 * (L2 - Lm)).sum(-1), 0.0) / LN2


def js_prob(P1, P2):
    Mx = 0.5 * (P1 + P2)
    f = lambda P: np.sum(np.where(P > 0, P * (np.log(np.maximum(P, 1e-300)) - np.log(np.maximum(Mx, 1e-300))), 0), -1)
    return np.maximum(0.5 * f(P1) + 0.5 * f(P2), 0) / LN2


def eff_ranks(s):
    s = np.asarray(s, np.float64)
    e = s ** 2 / np.sum(s ** 2)
    c = np.cumsum(e)
    return dict(participation=float(np.sum(s ** 2) ** 2 / np.sum(s ** 4)),
                entropy=float(np.exp(-np.sum(e[e > 0] * np.log(e[e > 0])))),
                n90=int(np.searchsorted(c, 0.90) + 1), n99=int(np.searchsorted(c, 0.99) + 1),
                n999=int(np.searchsorted(c, 0.999) + 1))


def spectrum(Hm, keep=None):
    s = np.linalg.svd(Hm, compute_uv=False)
    r = dict(sv=(s / s[0])[:keep] if keep else s / s[0], col_centred=eff_ranks(s))
    s2 = np.linalg.svd(Hm - Hm.mean(0, keepdims=True), compute_uv=False)
    r["double_centred"] = eff_ranks(s2)
    r["sv_double_centred"] = (s2 / s2[0])[:keep] if keep else s2 / s2[0]
    return r


def upper(Mx):
    i, j = np.triu_indices(Mx.shape[0], 1)
    return Mx[i, j]


def cosmat(F):
    F = F.reshape(F.shape[0], -1)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    return F @ F.T


def corr_pair(a, b):
    return dict(pearson=float(pearsonr(a, b)[0]), spearman=float(spearmanr(a, b)[0]))


def cluster_order(C, k=8):
    Dm = np.clip(1 - C, 0, None)
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), "average")
    return leaves_list(Z).tolist(), fcluster(Z, k, "maxclust").tolist()


# ============================================================================================ chain model
class Chain:
    """Shared-core chain forward pass that also returns states h and the total log scale s (logits = (h B) e^s)."""

    def __init__(self, p):
        self.p = {k: jnp.asarray(np.asarray(p[k], np.float64)) for k in ("emb", "A", "h0", "B")}
        self.V, self.chi = self.p["B"].shape[1], self.p["A"].shape[0]
        self.leafn, self.leaf_logn = self._leaves()
        self._scan = jax.jit(self._scan_impl)

    def _leaves(self):
        L = jnp.concatenate([jnp.ones((self.V, 1)), self.p["emb"]], 1)
        n = jnp.linalg.norm(L, axis=1)
        return L / n[:, None], jnp.log(n)

    def Mx(self, xs=None, unit_leaf=True):
        """Transfer matrices M_x = sum_j leaf_j(x) A[:, j, :], [len(xs), chi, chi]. unit_leaf=True uses the normalised leaf
        (its norm depends on the input-leg gauge); unit_leaf=False uses the true leaf [1, emb(x)] (gauge-covariant:
        M_x -> S^-1 M_x S exactly)."""
        if unit_leaf:
            Lf = self.leafn if xs is None else self.leafn[np.asarray(xs)]
        else:
            Lf = self.leafn * jnp.exp(self.leaf_logn)[:, None]
            Lf = Lf if xs is None else Lf[np.asarray(xs)]
        return np.asarray(jnp.einsum("xj,ijk->xik", Lf, self.p["A"]))

    def _scan_impl(self, X, h, s):
        A, B = self.p["A"], self.p["B"]

        def f(c, x):
            h, s = c
            v = jnp.einsum("bi,bj,ijk->bk", h, self.leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1)
            h = v / vn[:, None]
            s = s + jnp.log(vn) + self.leaf_logn[x]
            return (h, s), (h, s, (h @ B) * jnp.exp(s)[:, None])

        _, (H, S, Z) = jax.lax.scan(f, (h, s), X.T)
        return jnp.swapaxes(H, 0, 1), S.T, jnp.swapaxes(Z, 0, 1)

    def init(self, n):
        return np.broadcast_to(np.asarray(self.p["h0"]), (n, self.chi)).copy(), np.zeros(n)

    def run(self, X, h=None, s=None, bs=4096, last_only=False):
        """X [N, T] -> H [N, T, chi], S [N, T], Z [N, T, V] (numpy); last_only keeps only position T-1."""
        X = np.asarray(X, np.int32)
        if h is None:
            h, s = self.init(len(X))
        outs = []
        for i in range(0, len(X), bs):
            H, S, Z = self._scan(jnp.asarray(X[i:i + bs]), jnp.asarray(h[i:i + bs]), jnp.asarray(s[i:i + bs]))
            if last_only:
                H, S, Z = H[:, -1], S[:, -1], Z[:, -1]
            outs.append((np.asarray(H), np.asarray(S), np.asarray(Z)))
        return tuple(np.concatenate([o[k] for o in outs]) for k in range(3))


def min_norm(p, affine=True):
    """Min-norm gauge including the softmax shift (B centred across classes first; centring commutes with S^-1 B).
    affine=True: full input-leg gauge group (embedding may also be translated; A_0 absorbs it)."""
    pc = {k: jnp.asarray(np.asarray(p[k], np.float64)) for k in ("emb", "A", "h0", "B")}
    pc["B"] = pc["B"] - pc["B"].mean(1, keepdims=True)
    pm, info = G.min_norm_chain(pc, affine=affine)
    info["norm_trained_uncentred_B"] = float(G.chain_norm({k: jnp.asarray(np.asarray(p[k], np.float64))
                                                           for k in ("emb", "A", "h0", "B")}))
    return {k: np.asarray(v) for k, v in pm.items()}, info


# ============================================================================================ data / bytes
class Text:
    def __init__(self):
        arrs, meta = D.load_text()
        self.arrs, self.vocab = arrs, meta["vocab"]
        self.V = len(self.vocab)
        self.unigram = np.bincount(arrs["train"], minlength=self.V) / len(arrs["train"])
        ids = {c: i for i, c in enumerate(self.vocab)}
        self.ids = ids
        disp = {"<eos>": "¶", "<unk>": "¿", "\n": "↵", "\x80": "˙", "\x93": "–", "\x99": "’", "\x9c": "“", "\x9d": "”"}
        self.disp = [disp.get(c, c) for c in self.vocab]
        cls = []
        for c in self.vocab:
            if c.isalpha() and c.isascii():
                cls.append("letter")
            elif c == " ":
                cls.append("space")
            elif c in ("\n", "<eos>"):
                cls.append("newline")
            elif c in (".", "!", "?"):
                cls.append("sentence")
            elif c in ('"', "\x9c", "\x9d"):
                cls.append("quote")
            elif c in (",", ";", ":"):
                cls.append("comma")
            else:
                cls.append("other")
        self.cls = np.array(cls)
        order = np.argsort(-self.unigram)
        self.freq_order = [int(i) for i in order if self.vocab[i] != "<unk>"]

    def s(self, xs):
        return "".join(self.disp[int(x)] for x in xs)

    def top(self, k):
        return self.freq_order[:k]


CLASS_RANK = {"letter": 0, "other": 1, "space": 2, "comma": 3, "quote": 4, "sentence": 5, "newline": 6}
CATS = ["letter", "other", "space", "comma", "quote", "sentence", "newline"]


class NGram:
    """Exact n-gram counts (n <= nmax) on a byte array; Witten-Bell interpolated conditionals."""

    def __init__(self, arr, V, nmax):
        self.V, self.nmax = V, nmax
        a = arr.astype(np.int64)
        self.tab = {}
        code = np.zeros(len(a), np.int64)
        for n in range(1, nmax + 1):
            code = code[:len(a) - n + 1] * V + a[n - 1:]
            k, c = np.unique(code, return_counts=True)
            self.tab[n] = (k, c)
        self.N = len(a)

    def count(self, n, codes):
        k, c = self.tab[n]
        i = np.clip(np.searchsorted(k, codes), 0, len(k) - 1)
        return np.where(k[i] == codes, c[i], 0)

    def encode(self, w):
        c = 0
        for x in w:
            c = c * self.V + int(x)
        return c

    def cond(self, w):
        """Witten-Bell p(. | w) over all V bytes."""
        cu = self.count(1, np.arange(self.V))
        p = (cu + 0.5) / (cu.sum() + 0.5 * self.V)
        for k in range(len(w) - 1, -1, -1):  # contexts w[k:], shortest first
            ctx = w[k:]
            n = len(ctx) + 1
            cnt = self.count(n, self.encode(ctx) * self.V + np.arange(self.V))
            tot, u = cnt.sum(), np.sum(cnt > 0)
            if tot > 0:
                p = (cnt + u * p) / (tot + u)
        return p


# ============================================================================================ 1. memory
def memory_pairs(T, n_win=8000, n=16, seed=11):
    """Windows from val; perturb one letter at position j in [1, 12] to the frequency-rank neighbour of the same case."""
    rng = np.random.default_rng(seed)
    val = T.arrs["val"]
    pos = np.sort(rng.choice(np.arange(n, len(val) - 4), n_win, replace=False))
    X, _ = D.text_windows(val, pos, n)
    X = X.astype(np.int32)
    lower = [i for i in T.freq_order if T.vocab[i].islower() and T.cls[i] == "letter"]
    upperc = [i for i in T.freq_order if T.vocab[i].isupper() and T.cls[i] == "letter"]
    keep, J, Xm = [], [], []
    for b in range(n_win):
        cand = [j for j in range(1, 13) if T.cls[X[b, j]] == "letter"]
        if not cand:
            continue
        j = int(rng.choice(cand))
        lst = lower if X[b, j] in lower else upperc
        r = lst.index(int(X[b, j]))
        nb = [q for q in (r - 1, r + 1) if 0 <= q < len(lst)]
        sub = lst[int(rng.choice(nb))]
        xm = X[b].copy()
        xm[j] = sub
        keep.append(b), J.append(j), Xm.append(xm)
    return X[keep], np.array(Xm), np.array(J), pos[keep]


def memory_analysis(T, chain, Xo, Xm, J, n_examples=30, seed=12):
    n = Xo.shape[1]
    _, _, Zo = chain.run(Xo)
    _, _, Zm = chain.run(Xm)
    l2 = np.linalg.norm(centred(Zo) - centred(Zm), axis=-1)  # [N, n]
    js = js_bits(Zo, Zm)
    N, Lmax = len(J), n - 1
    l2L = np.full((N, n), np.nan)
    jsL = np.full((N, n), np.nan)
    catL = np.full((N, n), -1)
    stepbyte = np.full((N, n), -1)
    for b in range(N):
        j = J[b]
        for L in range(0, n - j):
            l2L[b, L], jsL[b, L] = l2[b, j + L], js[b, j + L]
            if L == 0:
                catL[b, L] = 0
            else:
                catL[b, L] = max(catL[b, L - 1], CLASS_RANK[T.cls[Xo[b, j + L]]])
                stepbyte[b, L] = Xo[b, j + L]
    ratio = l2L / l2L[:, :1]
    lags = list(range(Lmax + 1))

    def agg(mask):
        out = dict(n=[], js=[], l2=[], ratio_geo=[], ratio_med=[], frac_js_gt_0p01=[])
        for L in lags:
            m = mask[:, L] & np.isfinite(l2L[:, L])
            out["n"].append(int(m.sum()))
            if m.sum() < 1:
                for k in ("js", "l2", "ratio_geo", "ratio_med", "frac_js_gt_0p01"):
                    out[k].append(None)
                continue
            out["js"].append(float(np.mean(jsL[m, L])))
            out["l2"].append(float(np.mean(l2L[m, L])))
            out["ratio_geo"].append(float(np.exp(np.mean(np.log(ratio[m, L] + 1e-12)))))
            out["ratio_med"].append(float(np.median(ratio[m, L])))
            out["frac_js_gt_0p01"].append(float(np.mean(jsL[m, L] > 0.01)))
        return out

    res = dict(lags=lags, overall=agg(np.ones_like(catL, bool)), by_cat={})
    for ci, c in enumerate(CATS):
        a = agg(catL == ci)
        for k in ("js", "l2", "ratio_geo", "ratio_med", "frac_js_gt_0p01"):  # drop thin cells
            a[k] = [v if a["n"][L] >= 30 else None for L, v in enumerate(a[k])]
        res["by_cat"][c] = a
    # per-step contraction: log L2(L)/L2(L-1) for the step that consumes byte stepbyte[b, L]
    lr = np.log(l2L[:, 1:] + 1e-12) - np.log(l2L[:, :-1] + 1e-12)
    ljs = np.log(jsL[:, 1:] + 1e-12) - np.log(jsL[:, :-1] + 1e-12)
    sb = stepbyte[:, 1:]
    lagi = np.broadcast_to(np.arange(1, n), sb.shape)
    ok = (sb >= 0) & np.isfinite(lr)
    by_class, by_byte = {}, {}
    for c in CATS:
        m = ok & (T.cls[np.maximum(sb, 0)] == c)
        if m.sum() >= 20:
            by_class[c] = dict(n=int(m.sum()), mean_log_ratio_l2=float(lr[m].mean()),
                               factor_l2=float(np.exp(lr[m].mean())), factor_js=float(np.exp(ljs[m].mean())),
                               factor_l2_lag1=float(np.exp(lr[m & (lagi == 1)].mean())) if (m & (lagi == 1)).sum() > 10 else None)
    for x in T.top(45):
        m = ok & (sb == x)
        if m.sum() >= 20:
            by_byte[T.disp[x]] = dict(n=int(m.sum()), factor_l2=float(np.exp(lr[m].mean())),
                                      factor_js=float(np.exp(ljs[m].mean())), cls=str(T.cls[x]))
    res["step_factor_by_class"] = by_class
    res["step_factor_by_byte"] = by_byte
    # examples: diverse boundary types, long spans
    rng = np.random.default_rng(seed)
    ex = []
    want = {"newline": 5, "sentence": 5, "quote": 5, "comma": 4, "space": 6, "letter": 5}
    final_cat = np.array([CATS[catL[b, n - 1 - J[b]]] for b in range(N)])
    for c, k in want.items():
        cand = np.where((final_cat == c) & (J <= 5))[0]
        if len(cand) == 0:
            cand = np.where(final_cat == c)[0]
        for b in rng.choice(cand, min(k, len(cand)), replace=False):
            j = int(J[b])
            Po, Pm_ = np.exp(log_softmax(Zo[b])), np.exp(log_softmax(Zm[b]))
            ex.append(dict(orig=T.s(Xo[b]), mod=T.s(Xm[b]), j=j, final_cat=c,
                           js=js[b, j:].tolist(), l2=l2[b, j:].tolist(),
                           top_o=[T.disp[int(i)] for i in Po[j:].argmax(1)], p_o=Po[j:].max(1).tolist(),
                           top_m=[T.disp[int(i)] for i in Pm_[j:].argmax(1)], p_m=Pm_[j:].max(1).tolist()))
    return res, ex


# ============================================================================================ 2. families
def families(T, chains, prefixes, k=45):
    top = T.top(k)
    out = dict(labels=[T.disp[x] for x in top], ids=top)
    beh = {}
    for name, ch in chains.items():
        H, S, _ = ch.run(prefixes, last_only=True)
        P = len(prefixes)
        Hr, Sr = np.repeat(H, k, 0), np.repeat(S, k, 0)
        Xa = np.tile(np.array(top, np.int32), P)[:, None]
        _, _, Z = ch.run(Xa, Hr, Sr, last_only=True)
        Zc = centred(Z).reshape(P, k, -1)
        F = Zc - Zc.mean(1, keepdims=True)  # [P, k, V]
        beh[name] = cosmat(np.transpose(F, (1, 0, 2)))
    return out, beh


def algebraic_sims(chain, chain_min, top, emb_tr, emb_min):
    r = {}
    for g, ch, E in (("trained", chain, emb_tr), ("min_norm", chain_min, emb_min)):
        Mx = ch.Mx(top)
        r[f"M_{g}"] = cosmat(Mx)
        r[f"Mc_{g}"] = cosmat(Mx - Mx.mean(0, keepdims=True))
        r[f"emb_{g}"] = cosmat(E[top])
        r[f"embc_{g}"] = cosmat(E[top] - E[top].mean(0, keepdims=True))
    return r


# ============================================================================================ 3. commutator
def commutator(T, ch, ctx, top, suffix):
    k, P = len(top), len(ctx)
    H, S, _ = ch.run(ctx, last_only=True)
    t = np.array(top, np.int32)
    # states after ctx.a
    Ha, Sa, _ = ch.run(np.tile(t, P)[:, None], np.repeat(H, k, 0), np.repeat(S, k, 0), last_only=True)  # [P*k]
    # after ctx.a.b : index (p, a, b)
    Hab, Sab, Zab = ch.run(np.tile(t, P * k)[:, None], np.repeat(Ha, k, 0), np.repeat(Sa, k, 0), last_only=True)
    Zab = Zab.reshape(P, k, k, -1)
    js0 = js_bits(Zab, np.transpose(Zab, (0, 2, 1, 3))).mean(0)  # [a, b]
    u = np.array(suffix, np.int32)
    js1 = np.zeros((k, k))
    Hab, Sab = Hab.reshape(P, k, k, -1), Sab.reshape(P, k, k)
    for a in range(k):
        Hx = np.concatenate([Hab[:, a], Hab[:, :, a]], 1).reshape(-1, ch.chi)  # (p, [ab_b..., ba_b...])
        Sx = np.concatenate([Sab[:, a], Sab[:, :, a]], 1).reshape(-1)
        n2 = len(Hx)
        _, _, Zu = ch.run(np.tile(u, n2)[:, None], np.repeat(Hx, len(u), 0), np.repeat(Sx, len(u), 0), last_only=True)
        Zu = Zu.reshape(P, 2, k, len(u), -1)
        js1[a] = js_bits(Zu[:, 0], Zu[:, 1]).mean((0, 2))
    return js0, js1


def commutator_algebraic(ch, top):
    Mx = ch.Mx(top)
    k = len(top)
    C = np.zeros((k, k))
    nrm = np.linalg.norm(Mx, axis=(1, 2))
    for a in range(k):
        AB = Mx[a][None] @ Mx
        BA = Mx @ Mx[a][None]
        C[a] = np.linalg.norm(AB - BA, axis=(1, 2)) / (nrm[a] * nrm)
    return C


def commutator_empirical(T, ng, top):
    k = len(top)
    P1 = {a: ng.cond([a]) for a in top}
    E2 = np.zeros((k, k))
    E1 = np.zeros((k, k))
    P2 = {(a, b): ng.cond([a, b]) for a in top for b in top}
    for i, a in enumerate(top):
        for j, b in enumerate(top):
            E2[i, j] = js_prob(P2[(a, b)], P2[(b, a)])
            E1[i, j] = js_prob(P1[b], P1[a])
    return E2, E1


# ============================================================================================ 4. hankel
def choose_prefixes(T, ng, n_per=387, maxlen=6):
    pref = []
    bad = {T.ids["<eos>"], T.ids["<unk>"]}
    for L in range(1, maxlen + 1):
        k, c = ng.tab[L]
        o = np.argsort(-c)
        got = 0
        for i in o:
            code = int(k[i])
            w = []
            for _ in range(L):
                w.append(code % T.V)
                code //= T.V
            w = w[::-1]
            if any(x in bad for x in w):
                continue
            pref.append(w)
            got += 1
            if got >= (n_per if L > 1 else 10 ** 9):
                break
    return pref


def model_start_hankel(ch, prefs, top2):
    """From h0: centred log p(x|w) [W, V]; joint 2-byte centred log-prob [W, k2*k2]; linear WFA Hankel rows
    a_w M_x Bc (row-normalised) [W, k2*V] with unnormalised leaves, so it is gauge-free (state gauge cancels in
    M_x Bc; the row-normalisation removes the gauge-dependent norm of a_w; the input-leg gauge leaves M_x unchanged)."""
    W = len(prefs)
    Hs, Ss, Zs = np.zeros((W, ch.chi)), np.zeros(W), np.zeros((W, ch.V))
    for L in sorted(set(map(len, prefs))):
        idx = [i for i, w in enumerate(prefs) if len(w) == L]
        H, S, Z = ch.run(np.array([prefs[i] for i in idx], np.int32), last_only=True)
        Hs[idx], Ss[idx], Zs[idx] = H, S, Z
    lp1 = log_softmax(Zs)
    k2 = len(top2)
    t = np.array(top2, np.int32)
    _, _, Z2 = ch.run(np.tile(t, W)[:, None], np.repeat(Hs, k2, 0), np.repeat(Ss, k2, 0), last_only=True)
    lp2 = log_softmax(Z2).reshape(W, k2, -1)[:, :, t]  # [W, x, y]
    joint = lp1[:, t][:, :, None] + lp2
    Bc = np.asarray(ch.p["B"]) - np.asarray(ch.p["B"]).mean(1, keepdims=True)
    MB = np.einsum("xik,kv->xiv", ch.Mx(top2, unit_leaf=False), Bc)  # [k2, chi, V]; true leaves -> gauge-free
    lin = np.einsum("wi,xiv->wxv", Hs, MB).reshape(W, -1)
    lin = lin / np.linalg.norm(lin, axis=1, keepdims=True)
    return centred(lp1), centred(joint.reshape(W, -1)), lin, lp1


def model_context_hankel(ch, prefs, arr, top2, n=16, n_occ=32, seed=5):
    """Model marginal over real contexts: p_bar(x|w) = mean over occurrences of w (ending a 16-byte window) of p(x|window);
    joint 2-byte version p_bar(xy|w) = mean p(x|ctx) p(y|ctx x)."""
    rng = np.random.default_rng(seed)
    a = arr.astype(np.int64)
    W, V, k2 = len(prefs), ch.V, len(top2)
    t = np.array(top2, np.int32)
    P1 = np.zeros((W, V))
    P2 = np.zeros((W, k2, k2))
    nocc = np.zeros(W, int)
    by_len = {}
    for i, w in enumerate(prefs):
        by_len.setdefault(len(w), []).append(i)
    for L, idx in by_len.items():
        code = np.zeros(len(a) - L + 1, np.int64)
        for q in range(L):
            code = code * V + a[q:len(a) - L + 1 + q]
        o = np.argsort(code, kind="stable")
        cs = code[o]
        windows, owner = [], []
        for i in idx:
            c = 0
            for x in prefs[i]:
                c = c * V + int(x)
            lo, hi = np.searchsorted(cs, c), np.searchsorted(cs, c, side="right")
            starts = o[lo:hi]
            ends = starts + L  # exclusive end of w; window = a[ends-n:ends]
            ends = ends[(ends >= n) & (ends < len(a))]
            if len(ends) > n_occ:
                ends = rng.choice(ends, n_occ, replace=False)
            nocc[i] = len(ends)
            for e in ends:
                windows.append(a[e - n:e])
                owner.append(i)
        Xw = np.array(windows, np.int32)
        owner = np.array(owner)
        H, S, Z = ch.run(Xw, last_only=True)
        lp = log_softmax(Z)
        _, _, Z2 = ch.run(np.tile(t, len(Xw))[:, None], np.repeat(H, k2, 0), np.repeat(S, k2, 0), last_only=True)
        lp2 = log_softmax(Z2).reshape(len(Xw), k2, -1)[:, :, t]
        jp = np.exp(lp[:, t][:, :, None] + lp2)
        np.add.at(P1, owner, np.exp(lp))
        np.add.at(P2, owner, jp)
    P1 /= nocc[:, None]
    P2 /= nocc[:, None, None]
    return centred(np.log(P1)), centred(np.log(P2).reshape(W, -1)), P1, nocc


def empirical_hankel(ng, prefs, top2):
    W, k2 = len(prefs), len(top2)
    P1 = np.array([ng.cond(w) for w in prefs])
    J = np.zeros((W, k2, k2))
    for i, w in enumerate(prefs):
        for xi, x in enumerate(top2):
            J[i, xi] = P1[i, x] * ng.cond(list(w) + [x])[top2]
    return centred(np.log(P1)), centred(np.log(J).reshape(W, -1)), P1


# ============================================================================================ 5. atlas
def quote_state(T, arr):
    """inq[t] = inside a quotation after consuming byte t (straight quotes toggle; curly open/close set; story end resets)."""
    q, eos = T.ids['"'], T.ids["<eos>"]
    op, cl = T.ids.get("\x9c", -1), T.ids.get("\x9d", -1)
    inq = np.zeros(len(arr), np.int8)
    s = 0
    for i, x in enumerate(arr):
        if x == eos:
            s = 0
        elif x == q:
            s = 1 - s
        elif x == op:
            s = 1
        elif x == cl:
            s = 0
        inq[i] = s
    return inq


def pca(Xc, k=3):
    Xc = Xc - Xc.mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T, (s ** 2 / np.sum(s ** 2))


def atlas(T, ch, ch_min, n_pts=4000, n=16, seed=31):
    rng = np.random.default_rng(seed)
    val = T.arrs["val"]
    pos = np.sort(rng.choice(np.arange(n + 24, len(val) - 1), n_pts, replace=False))
    X, y = D.text_windows(val, pos, n)
    tpos = rng.integers(8, n, n_pts)  # position inside the window of the current byte
    H, S, Z = ch.run(X)
    Hm, Sm, Zm = ch_min.run(X)
    r = np.arange(n_pts)
    h, s, z = H[r, tpos], S[r, tpos], Z[r, tpos]
    hm, sm = Hm[r, tpos], Sm[r, tpos]
    zmin = Zm[r, tpos]
    s_prev = np.where(tpos > 0, S[r, tpos - 1], 0.0)
    sm_prev = np.where(tpos > 0, Sm[r, tpos - 1], 0.0)
    ds, dsm = s - s_prev, sm - sm_prev
    gabs = pos - n + tpos  # absolute index of current byte
    cur, nxt = val[gabs], val[gabs + 1]
    ent = entropy_bits(z)
    lp = log_softmax(z)
    loss = -lp[r, nxt] / LN2
    zc = centred(z)
    Bc = np.asarray(ch.p["B"]) - np.asarray(ch.p["B"]).mean(1, keepdims=True)
    Bcm = np.asarray(ch_min.p["B"]) - np.asarray(ch_min.p["B"]).mean(1, keepdims=True)
    dirn = np.linalg.norm(h @ Bc, axis=1)  # direction factor (trained gauge)
    dirn_m = np.linalg.norm(hm @ Bcm, axis=1)
    # entropy with the scale replaced by its median (direction only) vs the true entropy
    ent_dir = entropy_bits((h @ Bc) * np.exp(np.median(s)))
    ent_dir_m = entropy_bits((hm @ Bcm) * np.exp(np.median(sm)))
    inq = quote_state(T, val)
    piw = np.zeros(n_pts, int)
    for i in range(n_pts):
        k = 0
        while k < 30 and T.cls[val[gabs[i] - k]] == "letter":
            k += 1
        piw[i] = k
    eos_flag = np.isin(T.cls[cur], ["sentence"])
    pc_tr, ev_tr = pca(h)
    pc_mn, ev_mn = pca(hm / np.linalg.norm(hm, axis=1, keepdims=True))
    pc_z, ev_z = pca(zc)
    ctx = [T.s(val[g - 19:g + 1]) for g in gabs]
    pts = dict(ctx=ctx, seen=(tpos + 1).tolist(), cur=[T.disp[x] for x in cur], nxt=[T.disp[x] for x in nxt],
               cur_cls=[str(T.cls[x]) for x in cur], pos_in_word=piw.tolist(), in_quote=inq[gabs].astype(int).tolist(),
               end_sentence=eos_flag.astype(int).tolist(), entropy=ent, loss=loss, s=s, ds=ds, s_min=sm, ds_min=dsm,
               zc_norm=np.linalg.norm(zc, axis=1), pc_trained=pc_tr, pc_min=pc_mn, pc_logit=pc_z)
    sp = lambda a, b: float(spearmanr(a, b)[0])
    summ = dict(
        explained_var_trained=ev_tr[:10], explained_var_min=ev_mn[:10], explained_var_logit=ev_z[:10],
        spearman_entropy_vs_s_trained=sp(ent, s), spearman_entropy_vs_ds_trained=sp(ent, ds),
        spearman_entropy_vs_s_min=sp(ent, sm), spearman_entropy_vs_ds_min=sp(ent, dsm),
        spearman_entropy_vs_log_zc_norm=sp(ent, np.log(np.linalg.norm(zc, axis=1))),
        spearman_entropy_vs_dirnorm_trained=sp(ent, dirn), spearman_entropy_vs_dirnorm_min=sp(ent, dirn_m),
        pearson_entropy_vs_entropy_dir_only_trained=float(pearsonr(ent, ent_dir)[0]),
        pearson_entropy_vs_entropy_dir_only_min=float(pearsonr(ent, ent_dir_m)[0]),
        var_log_scale_trained=float(np.var(s)), var_log_dirnorm_trained=float(np.var(np.log(dirn))),
        var_log_scale_min=float(np.var(sm)), var_log_dirnorm_min=float(np.var(np.log(dirn_m))),
        cov_log_scale_log_dirnorm_trained=float(np.cov(s, np.log(dirn))[0, 1]),
        cov_log_scale_log_dirnorm_min=float(np.cov(sm, np.log(dirn_m))[0, 1]),
        mean_s_by_t=[float(np.mean(S[:, t])) for t in range(n)], mean_s_min_by_t=[float(np.mean(Sm[:, t])) for t in range(n)],
        mean_entropy=float(ent.mean()), mean_loss_bits=float(loss.mean()),
        function_check_max_abs_centred_logit_diff_min_vs_trained=float(np.max(np.abs(centred(zmin) - zc))),
    )
    # mean ds and entropy by current byte
    byb = {}
    for x in T.top(45):
        m = cur == x
        if m.sum() >= 5:
            byb[T.disp[x]] = dict(n=int(m.sum()), ds=float(ds[m].mean()), ds_min=float(dsm[m].mean()),
                                  entropy=float(ent[m].mean()), s=float(s[m].mean()))
    summ["by_current_byte"] = byb
    byc = {}
    for c in CATS:
        m = T.cls[cur] == c
        if m.sum() >= 5:
            byc[c] = dict(n=int(m.sum()), ds=float(ds[m].mean()), ds_min=float(dsm[m].mean()), entropy=float(ent[m].mean()),
                          ds_sd=float(ds[m].std()))
    summ["by_current_class"] = byc
    # how much of ds is explained by the current byte alone (eta^2)
    tot = np.var(ds)
    within = sum(np.sum((ds[cur == x] - ds[cur == x].mean()) ** 2) for x in np.unique(cur)) / len(ds)
    summ["eta2_ds_by_current_byte_trained"] = float(1 - within / tot)
    tot = np.var(dsm)
    within = sum(np.sum((dsm[cur == x] - dsm[cur == x].mean()) ** 2) for x in np.unique(cur)) / len(dsm)
    summ["eta2_ds_by_current_byte_min"] = float(1 - within / tot)
    return pts, summ


def atlas_summary_only(T, ch, n_pts=4000, n=16, seed=31):
    rng = np.random.default_rng(seed)
    val = T.arrs["val"]
    pos = np.sort(rng.choice(np.arange(n + 24, len(val) - 1), n_pts, replace=False))
    X, _ = D.text_windows(val, pos, n)
    tpos = rng.integers(8, n, n_pts)
    H, S, Z = ch.run(X)
    r = np.arange(n_pts)
    h, s, z = H[r, tpos], S[r, tpos], Z[r, tpos]
    ds = s - S[r, tpos - 1]
    ent = entropy_bits(z)
    Bc = np.asarray(ch.p["B"]) - np.asarray(ch.p["B"]).mean(1, keepdims=True)
    ent_dir = entropy_bits((h @ Bc) * np.exp(np.median(s)))
    _, ev = pca(h)
    return dict(explained_var_trained=ev[:10], spearman_entropy_vs_s_trained=float(spearmanr(ent, s)[0]),
                spearman_entropy_vs_ds_trained=float(spearmanr(ent, ds)[0]),
                pearson_entropy_vs_entropy_dir_only_trained=float(pearsonr(ent, ent_dir)[0]),
                mean_entropy=float(ent.mean()))


# ============================================================================================ 6. per-byte loss
def per_byte_loss(T, ch, X, y, top):
    _, _, Z = ch.run(X, last_only=True)
    lp = log_softmax(Z)
    bits = -lp[np.arange(len(y)), y] / LN2
    acc = Z.argmax(1) == y
    tot = bits.sum()
    rows = []
    for x in top:
        m = y == x
        rows.append(dict(byte=T.disp[x], n=int(m.sum()), freq=float(m.mean()), bits=float(bits[m].mean()),
                         share=float(bits[m].sum() / tot), acc=float(acc[m].mean()),
                         unigram_bits=float(-np.log2(T.unigram[x]))))
    by_cls = {}
    for c in CATS:
        m = T.cls[y] == c
        by_cls[c] = dict(n=int(m.sum()), bits=float(bits[m].mean()), share=float(bits[m].sum() / tot))
    return dict(bpb=float(bits.mean()), acc=float(acc.mean()), rows=rows, by_class=by_cls)


# ============================================================================================ main
def main(quick=False):
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
    T = Text()
    runs = {RUN_A: AN.load_run(RUN_A), RUN_B: AN.load_run(RUN_B)}
    P = {k: {q: np.asarray(v["p"][q], np.float64) for q in ("emb", "A", "h0", "B")} for k, v in runs.items()}
    chains = {k: Chain(P[k]) for k in P}
    out = {"_notes": []}
    sanity = {}

    # ---------------------------------------------------------------- sanity: forward + min-norm gauge
    Xs, ys = runs[RUN_A]["task"]["evset"]("val", 512)
    for k, ch in chains.items():
        ref = np.asarray(M.mpslm_apply(jax.tree_util.tree_map(jnp.asarray, P[k]), jnp.asarray(Xs)))
        _, _, Z = ch.run(Xs)
        sanity[f"forward_max_rel_diff_{k}"] = float(np.max(np.abs(ref - Z)) / np.max(np.abs(ref)))
    log("forward check", sanity)
    Pmin, ginfo = min_norm(P[RUN_A], affine=True)
    ch_min = Chain(Pmin)
    Plin, ginfo_lin = min_norm(P[RUN_A], affine=False)  # previous (linear input-leg) min-norm, only for comparison
    ch_lin = Chain(Plin)
    _, _, Za = chains[RUN_A].run(Xs)
    _, _, Zb = ch_min.run(Xs)
    sanity["min_norm_centred_logit_max_abs_diff"] = float(np.max(np.abs(centred(Za) - centred(Zb))))
    sanity["min_norm_centred_logit_scale"] = float(np.max(np.abs(centred(Za))))
    gauge_info = dict(norm2_trained=ginfo["norm_trained_uncentred_B"], norm2_trained_Bcentred=ginfo["norm_trained"],
                      norm2_min=ginfo["norm_min"], ratio=ginfo["norm_trained_uncentred_B"] / ginfo["norm_min"],
                      affine=True, norm2_min_linear_input_gauge=ginfo_lin["norm_min"],
                      ratio_linear_input_gauge=ginfo_lin["norm_trained_uncentred_B"] / ginfo_lin["norm_min"],
                      translation_c_norm=float(np.linalg.norm(ginfo["c"])))
    log("min-norm", gauge_info, sanity)

    # ---------------------------------------------------------------- 6. per-byte loss
    top45 = T.top(45)
    Xe, ye = runs[RUN_A]["task"]["evset"]("val", 20000 if quick else 100000)
    pbl = {"labels": [T.disp[x] for x in top45]}
    for k, ch in chains.items():
        pbl[k] = per_byte_loss(T, ch, Xe, ye, top45)
        sanity[f"bpb_val_{k}"] = pbl[k]["bpb"]
        sanity[f"bpb_val_reported_{k}"] = runs[k]["res"]["final"]["val"]["bpb"]
    out["per_byte_loss"] = pbl
    log("per-byte loss", {k: pbl[k]["bpb"] for k in chains})

    # ---------------------------------------------------------------- 1. memory
    Xo, Xm, J, mpos = memory_pairs(T, n_win=2000 if quick else 8000)
    mem = {"n_pairs": len(J), "categories": CATS}
    for k, ch in chains.items():
        res, ex = memory_analysis(T, ch, Xo, Xm, J)
        mem[k] = res
        if k == RUN_A:
            mem["examples"] = ex
    out["memory"] = mem
    log("memory done", len(J))

    # ---------------------------------------------------------------- n-gram counts (train head)
    ng = NGram(T.arrs["train"][: (5_000_000 if quick else 30_000_000)], T.V, 8)
    log("ngram counts")

    # ---------------------------------------------------------------- 2. families
    rng = np.random.default_rng(21)
    val = T.arrs["val"]
    ppos = np.sort(rng.choice(np.arange(15, len(val)), 500, replace=False))
    prefixes = D.text_windows(val, ppos, 15)[0].astype(np.int32)
    fam, beh = families(T, chains, prefixes, 45)
    alg = algebraic_sims(chains[RUN_A], ch_min, top45, P[RUN_A]["emb"], Pmin["emb"])
    order, clus = cluster_order(beh[RUN_A], 8)
    fam["order"], fam["clusters8"] = order, clus
    fam["behaviour"] = beh[RUN_A]
    fam["behaviour_chi128"] = beh[RUN_B]
    fam.update(alg)
    ub = upper(beh[RUN_A])
    fam["corr_with_behaviour"] = {k: corr_pair(ub, upper(v)) for k, v in alg.items()}
    fam["corr_with_behaviour"]["behaviour_chi128"] = corr_pair(ub, upper(beh[RUN_B]))
    fam["cluster_members"] = {int(c): [fam["labels"][i] for i in range(45) if clus[i] == c] for c in sorted(set(clus))}
    out["families"] = fam
    alg_lin = algebraic_sims(chains[RUN_A], ch_lin, top45, P[RUN_A]["emb"], Plin["emb"])
    cmp_lin = {"families_corr_with_behaviour_linear_gauge": {k: corr_pair(ub, upper(v)) for k, v in alg_lin.items()
                                                            if k.endswith("min_norm")},
               "families_max_abs_change_affine_vs_linear": {k: float(np.max(np.abs(alg[k] - alg_lin[k])))
                                                           for k in alg if k.endswith("min_norm")}}
    log("families done", fam["corr_with_behaviour"])

    # ---------------------------------------------------------------- 3. commutator
    top30 = T.top(30)
    cpos = np.sort(np.random.default_rng(22).choice(np.arange(14, len(val)), 300, replace=False))
    ctx = D.text_windows(val, cpos, 14)[0].astype(np.int32)
    suffix = T.top(8)
    com = dict(labels=[T.disp[x] for x in top30], suffix=[T.disp[x] for x in suffix])
    js0, js1 = commutator(T, chains[RUN_A], ctx, top30, suffix)
    js0b, js1b = commutator(T, chains[RUN_B], ctx, top30, suffix)
    E2, E1 = commutator_empirical(T, ng, top30)
    Ctr = commutator_algebraic(chains[RUN_A], top30)
    Cmn = commutator_algebraic(ch_min, top30)
    com.update(js_lag0=js0, js_lag1=js1, js_lag0_chi128=js0b, js_lag1_chi128=js1b, emp_trigram_js=E2,
               emp_bigram_js=E1, alg_trained=Ctr, alg_min=Cmn)
    o2, _ = cluster_order(1 - js0 / js0.max(), 6)
    com["order"] = o2
    u0 = upper(js0)
    Clin = commutator_algebraic(ch_lin, top30)
    cmp_lin["commutator_alg_min_linear_gauge_corr_js_lag1"] = corr_pair(upper(js1), upper(Clin))
    cmp_lin["commutator_alg_min_max_abs_change_affine_vs_linear"] = float(np.max(np.abs(Cmn - Clin)))
    com["corr_with_js_lag0"] = {k: corr_pair(u0, upper(v)) for k, v in
                                dict(js_lag1=js1, js_lag0_chi128=js0b, emp_trigram_js=E2, emp_bigram_js=E1,
                                     alg_trained=Ctr, alg_min=Cmn).items()}
    com["corr_js_lag1_vs_alg"] = dict(trained=corr_pair(upper(js1), upper(Ctr)), min_norm=corr_pair(upper(js1), upper(Cmn)))
    # excess over the bigram (last-byte-only) reference: model order sensitivity beyond "the last byte differs"
    com["corr_js_lag0_minus_bigram_vs_trigram_minus_bigram"] = corr_pair(u0 - upper(E1), upper(E2) - upper(E1))
    out["commutator"] = com
    log("commutator done", com["corr_with_js_lag0"])

    # ---------------------------------------------------------------- 4. hankel
    prefs = choose_prefixes(T, ng, n_per=120 if quick else 387)
    top2 = T.top(30)
    hk = dict(n_prefixes=len(prefs), n_by_len={L: sum(len(w) == L for w in prefs) for L in range(1, 7)},
              n_suffix_bytes=len(top2), examples=[T.s(w) for w in prefs[::97]])
    E1h, E2h, Pemp = empirical_hankel(ng, prefs, top2)
    hk["empirical"] = dict(one=spectrum(E1h, 73), two=spectrum(E2h, 300))
    arr_occ = T.arrs["train"][30_000_000:60_000_000] if not quick else T.arrs["train"][5_000_000:10_000_000]
    for k, ch in chains.items():
        A1, A2, Alin, lpA = model_start_hankel(ch, prefs, top2)
        C1, C2, Pc, nocc = model_context_hankel(ch, prefs, arr_occ, top2, n_occ=16 if quick else 32)
        r = dict(start_one=spectrum(A1, 73), start_two=spectrum(A2, 300), start_linear_two=spectrum(Alin, 300),
                 context_one=spectrum(C1, 73), context_two=spectrum(C2, 300))
        kl = lambda Pa, Pb: np.sum(Pa * (np.log(Pa) - np.log(Pb)), 1) / LN2
        r["kl_emp_vs_context_bits_mean"] = float(np.mean(kl(Pemp, Pc)))
        r["kl_emp_vs_start_bits_mean"] = float(np.mean(kl(Pemp, np.exp(lpA))))
        r["min_occurrences"] = int(nocc.min())
        sv = np.linalg.svd(Alin, compute_uv=False)
        r["linear_two_sv_at_chi_plus_1_rel"] = float(sv[ch.chi] / sv[0]) if len(sv) > ch.chi else None
        sv1 = np.linalg.svd(A1, compute_uv=False)
        r["start_one_sv_at_chi_plus_1_rel"] = float(sv1[ch.chi] / sv1[0]) if len(sv1) > ch.chi else None
        hk[k] = r
        sanity[f"hankel_linear_rank_check_{k}"] = r["linear_two_sv_at_chi_plus_1_rel"]
        log("hankel", k, {q: r[q]["col_centred"] for q in ("start_one", "context_one")})
    out["hankel"] = hk

    # ---------------------------------------------------------------- 5. atlas
    pts, summ = atlas(T, chains[RUN_A], ch_min, n_pts=1000 if quick else 4000)
    out["atlas"] = dict(points=pts, summary=summ, summary_chi128=atlas_summary_only(T, chains[RUN_B], 1000 if quick else 4000))
    sanity["atlas_min_norm_function_check"] = summ["function_check_max_abs_centred_logit_diff_min_vs_trained"]
    pts_l, summ_l = atlas(T, chains[RUN_A], ch_lin, n_pts=1000 if quick else 4000)
    keys = [k for k in summ if k.endswith("_min") and not isinstance(summ[k], dict)]
    cmp_lin["atlas_min_norm_summary_linear_gauge"] = {k: summ_l[k] for k in keys}
    cmp_lin["atlas_min_norm_summary_affine_gauge"] = {k: summ[k] for k in keys}
    cmp_lin["atlas_pc_min_abs_corr_affine_vs_linear"] = [float(abs(np.corrcoef(np.asarray(pts["pc_min"])[:, i],
                                                                                 np.asarray(pts_l["pc_min"])[:, i])[0, 1]))
                                                          for i in range(3)]
    cmp_lin["atlas_ds_min_corr_affine_vs_linear"] = float(np.corrcoef(pts["ds_min"], pts_l["ds_min"])[0, 1])
    out["affine_vs_linear_min_norm"] = cmp_lin
    log("atlas done")

    out["sanity"] = sanity
    out["_meta"] = dict(runs=dict(main=RUN_A, second=RUN_B), gauge=gauge_info, quick=quick,
                        vocab=T.vocab, vocab_display=T.disp, byte_class=T.cls.tolist(), top45=[T.disp[x] for x in top45],
                        settings=dict(window=16, memory="val windows of 16; one letter at j in [1,12] swapped for the "
                                                        "same-case letter adjacent in train-frequency rank",
                                      families="500 val prefixes of 15 bytes; fingerprint = centred logits after prefix+x "
                                               "minus mean over the 45 bytes",
                                      commutator="300 val contexts of 14 bytes + ab vs ba; lag1 = then one common byte, "
                                                 "averaged over the 8 most frequent",
                                      hankel="prefixes: all single bytes + top-387 per length 2-6 (train head 30M bytes); "
                                             "suffix bytes = 30 most frequent; empirical = Witten-Bell on 30M train bytes; "
                                             "context version = up to 32 occurrences in train[30M:60M]",
                                      atlas="4000 val windows, position t in [8,15] uniform"),
                        labels=dict(memory="gauge-free", families_behaviour="gauge-free", emb_M="trained / min-norm gauge",
                                    commutator_js="gauge-free", commutator_alg="trained / min-norm gauge",
                                    hankel="gauge-free (start/linear-WFA versions use true, unnormalised leaves)", atlas_pc_trained="trained gauge", atlas_pc_min="min-norm gauge (affine input leg)",
                                    atlas_pc_logit="gauge-free", ds="gauge-dependent (trained / min-norm)",
                                    per_byte_loss="gauge-free"),
                        wall_s=time.time() - t0)
    out["_notes"] = make_notes(out)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    s = json.dumps(sig4(out), separators=(",", ":"), ensure_ascii=False)
    with open(OUT, "w") as f:
        f.write(s)
    log("wrote", OUT, f"{len(s.encode()) / 1e6:.2f} MB")
    for n_ in out["_notes"]:
        print(" -", n_)


def make_notes(o):
    notes = []
    try:
        m = o["memory"][RUN_A]
        ov = m["overall"]
        L = [i for i in (1, 3, 6, 10) if ov["ratio_geo"][i] is not None]
        notes.append("memory (gauge-free, chi=64): centred-logit L2 after a one-letter change shrinks to "
                     + ", ".join(f"{ov['ratio_geo'][i]:.2f}x at lag {i}" for i in L)
                     + f" (geo-mean); mean JS {ov['js'][0]:.3f} bits at lag 0 -> {ov['js'][L[-1]]:.4f} at lag {L[-1]}")
        bc = m["step_factor_by_class"]
        notes.append("memory per-step L2 factor by consumed byte class (chi=64): "
                     + ", ".join(f"{c} {bc[c]['factor_l2']:.2f}" for c in CATS if c in bc))
        b2 = o["memory"][RUN_B]["step_factor_by_class"]
        notes.append("same, chi=128: " + ", ".join(f"{c} {b2[c]['factor_l2']:.2f}" for c in CATS if c in b2))
        bcat = m["by_cat"]
        notes.append("memory survival at lag 4 by strongest boundary crossed (L2 ratio vs lag 0, chi=64): "
                     + ", ".join(f"{c} {bcat[c]['ratio_geo'][4]:.2f} (n={bcat[c]['n'][4]})" for c in CATS
                                 if bcat[c]["ratio_geo"][4] is not None))
        b2c = o["memory"][RUN_B]["by_cat"]
        notes.append("memory survival at lag 4, chi=128: " + ", ".join(
            f"{c} {b2c[c]['ratio_geo'][4]:.2f}" for c in CATS if b2c[c]["ratio_geo"][4] is not None))
        notes.append("caveat: the boundary split is observational - pairs are grouped by which bytes happen to follow the "
                     "perturbation in real text (conditioning on the continuation), not an intervention that inserts a boundary")
        bb = m["step_factor_by_byte"]
        srt = sorted(bb.items(), key=lambda kv: kv[1]["factor_l2"])
        notes.append("strongest memory-erasing bytes (L2 factor/step, chi=64): "
                     + ", ".join(f"'{k}' {v['factor_l2']:.2f}" for k, v in srt[:6])
                     + "; weakest: " + ", ".join(f"'{k}' {v['factor_l2']:.2f}" for k, v in srt[-4:]))
    except Exception as e:  # noqa: BLE001
        notes.append(f"memory notes failed: {e}")
    try:
        f = o["families"]
        c = f["corr_with_behaviour"]
        notes.append("byte families: behavioural-cosine vs (Pearson, upper triangle) "
                     + ", ".join(f"{k} {v['pearson']:.2f}" for k, v in c.items()))
        notes.append("behavioural clusters (8, chi=64): " + " | ".join("".join(v) for v in f["cluster_members"].values()))
    except Exception as e:  # noqa: BLE001
        notes.append(f"family notes failed: {e}")
    try:
        c = o["commutator"]
        js0 = np.array(c["js_lag0"])
        js1 = np.array(c["js_lag1"])
        notes.append(f"order sensitivity (gauge-free): mean JS(ab,ba) {upper(js0).mean():.3f} bits at lag 0, "
                     f"{upper(js1).mean():.3f} after one more common byte; corr with empirical trigram order JS "
                     f"{c['corr_with_js_lag0']['emp_trigram_js']['pearson']:.2f}, with bigram (last-byte) reference "
                     f"{c['corr_with_js_lag0']['emp_bigram_js']['pearson']:.2f}; algebraic ||[M_a,M_b]|| corr with lag-1 JS: "
                     f"trained {c['corr_js_lag1_vs_alg']['trained']['pearson']:.2f}, min-norm "
                     f"{c['corr_js_lag1_vs_alg']['min_norm']['pearson']:.2f}")
        x = c["corr_js_lag0_minus_bigram_vs_trigram_minus_bigram"]["pearson"]
        notes.append(f"order sensitivity beyond the last-byte (bigram) effect: corr(model JS - bigram JS, empirical trigram JS "
                     f"- bigram JS) = {x:.2f}; chi=64 vs chi=128 lag-0 heatmaps corr "
                     f"{c['corr_with_js_lag0']['js_lag0_chi128']['pearson']:.2f}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"commutator notes failed: {e}")
    try:
        h = o["hankel"]
        for k in (RUN_A, RUN_B):
            r = h[k]
            notes.append(f"Hankel ({k}, gauge-free) participation/n99: start-state 1-step "
                         f"{r['start_one']['col_centred']['participation']:.1f}/{r['start_one']['col_centred']['n99']}, "
                         f"in-context 1-step {r['context_one']['col_centred']['participation']:.1f}/"
                         f"{r['context_one']['col_centred']['n99']}, 2-step in-context n99 "
                         f"{r['context_two']['col_centred']['n99']}, linear WFA 2-step (true leaves, gauge-free) n99 "
                         f"{r['start_linear_two']['col_centred']['n99']} (sigma_chi+1/sigma_1 = "
                         f"{r['linear_two_sv_at_chi_plus_1_rel']:.1e}); KL(emp||model-context) {r['kl_emp_vs_context_bits_mean']:.3f} bits")
            notes.append(f"Hankel ({k}) double-centred (prefix mean removed) n90/n99: start-state 1-step "
                         f"{r['start_one']['double_centred']['n90']}/{r['start_one']['double_centred']['n99']}, in-context "
                         f"{r['context_one']['double_centred']['n90']}/{r['context_one']['double_centred']['n99']}; "
                         f"start-state 1-step sigma_chi+1/sigma_1 = {r['start_one_sv_at_chi_plus_1_rel'] or 0:.1e}")
        e = h["empirical"]
        notes.append(f"empirical double-centred n90/n99: {e['one']['double_centred']['n90']}/{e['one']['double_centred']['n99']}")
        notes.append(f"empirical Hankel (Witten-Bell): 1-step participation {e['one']['col_centred']['participation']:.1f}, "
                     f"n99 {e['one']['col_centred']['n99']}; 2-step n99 {e['two']['col_centred']['n99']}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"hankel notes failed: {e}")
    try:
        s = o["atlas"]["summary"]
        notes.append(f"atlas PCA variance in 3 PCs: trained gauge {sum(s['explained_var_trained'][:3]):.2f}, min-norm "
                     f"{sum(s['explained_var_min'][:3]):.2f}, centred logits (gauge-free) {sum(s['explained_var_logit'][:3]):.2f}")
        notes.append(f"[minor; s and ds are gauge-dependent] norm as confidence (chi=64): Spearman(entropy, log-scale s) trained {s['spearman_entropy_vs_s_trained']:.2f}"
                     f", min-norm {s['spearman_entropy_vs_s_min']:.2f}; Spearman(entropy, ds) trained "
                     f"{s['spearman_entropy_vs_ds_trained']:.2f}, min-norm {s['spearman_entropy_vs_ds_min']:.2f}; "
                     f"entropy with scale frozen at median correlates {s['pearson_entropy_vs_entropy_dir_only_trained']:.2f} "
                     f"(trained) / {s['pearson_entropy_vs_entropy_dir_only_min']:.2f} (min-norm) with true entropy")
        notes.append(f"[minor, gauge-dependent] log logit-scale decomposition (chi=64): var(s) {s['var_log_scale_trained']:.3f} vs var(log||h Bc||) "
                     f"{s['var_log_dirnorm_trained']:.3f}, cov {s['cov_log_scale_log_dirnorm_trained']:.3f} (trained); min-norm "
                     f"{s['var_log_scale_min']:.3f} / {s['var_log_dirnorm_min']:.3f} / {s['cov_log_scale_log_dirnorm_min']:.3f}")
        bc = s["by_current_class"]
        notes.append("[gauge-dependent] mean ds by current byte class (trained / min-norm; entropy bits): "
                     + ", ".join(f"{c} {bc[c]['ds']:+.2f}/{bc[c]['ds_min']:+.2f} ({bc[c]['entropy']:.2f})" for c in CATS if c in bc))
        notes.append(f"ds explained by the current byte alone: eta^2 {s['eta2_ds_by_current_byte_trained']:.2f} (trained), "
                     f"{s['eta2_ds_by_current_byte_min']:.2f} (min-norm)")
    except Exception as e:  # noqa: BLE001
        notes.append(f"atlas notes failed: {e}")
    try:
        g = o["_meta"]["gauge"]
        c = o["affine_vs_linear_min_norm"]
        notes.append(f"min-norm gauge now uses the affine input-leg group: norm^2 ratio trained/min {g['ratio']:.2f}x "
                     f"(linear input gauge {g['ratio_linear_input_gauge']:.2f}x, |c| = {g['translation_c_norm']:.3f}); "
                     f"min-norm M_x/emb cosine corr with behaviour: "
                     + ", ".join(f"{k} {o['families']['corr_with_behaviour'][k]['pearson']:.2f} (linear "
                                 f"{c['families_corr_with_behaviour_linear_gauge'][k]['pearson']:.2f})"
                                 for k in ("M_min_norm", "Mc_min_norm", "emb_min_norm", "embc_min_norm"))
                     + f"; atlas pc_min |corr| affine vs linear {', '.join(f'{v:.3f}' for v in c['atlas_pc_min_abs_corr_affine_vs_linear'])}"
                     f", ds_min corr {c['atlas_ds_min_corr_affine_vs_linear']:.3f}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"gauge notes failed: {e}")
    try:
        p = o["per_byte_loss"][RUN_A]
        rows = sorted(p["rows"], key=lambda r: -r["share"])
        notes.append(f"per-target-byte loss (chi=64, bpb {p['bpb']:.3f}): largest loss shares "
                     + ", ".join(f"'{r['byte']}' {r['share']:.1%} ({r['bits']:.2f} b)" for r in rows[:6]))
        bc = p["by_class"]
        notes.append("bits by target class: " + ", ".join(f"{c} {bc[c]['bits']:.2f} ({bc[c]['share']:.0%})" for c in CATS
                                                         if bc[c]["n"] > 0))
    except Exception as e:  # noqa: BLE001
        notes.append(f"loss notes failed: {e}")
    return notes


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
