"""Unsupervised quanta of the regime runs (report 3, A2): parameter-native vs function-native, cross-checked.

python report3/unsup_quanta.py eval [run ...]       GPU (one process, small memory): every checkpoint on N fixed val contexts
                                                    -> cache report3/data/_dyn/unsup/<run>/{F,L,H,S}.npy (gitignored dir)
python report3/unsup_quanta.py analyse [run ...]    CPU -> report3/data/unsup_quanta.json
(default runs: r3_a2_chi64_eps{0.1,0.03,0.01}_lr0.02 whose dyn json exists)

Contexts: N = 20,000 val windows of 16 bytes (data.text_eval_positions(val, 16, N, seed=101)); the chain starts from h0 at the window
start and we keep ONLY THE LAST POSITION (state after 16 bytes -> prediction of byte 17): one prediction per window, so contexts
are (nearly) independent and each has a full 16-byte history. Context strings show the 16 bytes, the last one in [..], then
"→" and the actual next byte; ▯ = undecodable byte.
Per checkpoint (all ~300): F = centred logits over the 73 bytes (float32), L = log-loss of the actual next byte (bits),
H = normalised state at the last position (float16), S = log scale (logits = (h B) e^S).

1. PARAMETER-NATIVE cards. Increments = quanta.py 'abs' rule (s_k > 1.5 x step-0 bulk edge of the eps = 0.1 run; robust order
   across eps). For increment (leg, k, step t_k): the k-th singular vector at t_after = first ckpt >= max(t_k * 10^0.05, next
   ckpt) ("shortly after it finishes rising"; the rise 1.25 -> 1.5 e0 is a median 0.04-0.2 dex), tracked to the end by continuity
   (at each later ckpt the singular vector of the same leg with the largest |overlap| with the previous tracked one). Stability:
   |cos| with the vector at t_k, at 2 t_after and at the end (tracked), min step-to-step overlap, and the fraction of the vector
   inside the end's top-k subspace.
   A_in / A_out / B-left (state directions, R^chi): score_c = h_c . u over the N contexts (sign: long tail positive) -> top-12 and
   bottom-12 contexts; correlation ratio eta^2 of the score with context features (lag-j byte j = 0..3, next byte, bytes since the
   last space, inside quotes, sentence start) -> auto description; output effect = u^T B_c (centred readout row) -> bytes raised /
   lowered. A_leg (R^d, leaf coordinates) / emb_c (R^V): per-byte scores (leafn(x) . v, centred). B-right: next-byte logit pattern.
2. FUNCTION-NATIVE. Function vector of a checkpoint: f_t(c, v) = sqrt(u_v) (F_t(c, v) - sum_v' u_v' F_t(c, v')) with u the train
   unigram (Fisher metric at the unigram: rare bytes' push-down does not dominate); 'uniform' (unweighted centred logits) is a
   robustness check. Everything is done in the Gram (kernel) space K_ij = <f_i, f_j> (T x T), so no N*73 x T SVD is needed;
   directions are materialised as combinations of f_t only when read out.
   (a) per-context loss curves L_c(t), Gaussian-smoothed in log t (sigma 0.04 dex) on a log grid; improvement d_c(t) = L_c(0) - L_c(t);
       shape = d / max|d|; k-means on shapes (k by silhouette) + features (log t10/t50/t90 of the improvement, harm = max excess
       over L_c(0) relative to the final gain); then the same on BYTE-RESIDUAL curves (L_c(t) minus the mean curve of contexts with
       the same next byte) -> context-dependent quanta the per-target-byte signatures cannot see. Each cluster read by enrichment
       (lift) of next byte, last byte, last bigram, word position, quote state, plus examples.
   (b) windowed velocity: windows of 0.15 dex in log t (stride 0.05 dex); PCA of the centred trajectory inside the window; a window
       is "dominated" when PC1 carries > 60% of its motion; PC1 directions tracked across windows by |overlap|; runs of consecutive
       windows with overlap > 0.7 = one function component (switch-on window = where it starts dominating). Global fit
       f_t - f_0 ~ sum_k g_k sigma_k(log t) (logistic in log t, fitted in kernel space; explained fraction vs K, compared with the
       PCA bound of K fixed directions with arbitrary time courses).
   Components read via the rank-1 split of g (N x 73) = a b^T: per-context loading a (top contexts, eta^2 features) and byte pattern b.
3. CROSS-CHECK. For each function component: increments whose t_after lies in its window, content correlation corr_c(a_c,
   h_c(t) . u) (state legs), corr(b, B right vector) (B), corr(a_c, score(last byte)) (A_leg / emb_c); R^2 of a on the new
   directions born in the window vs on the old top subspace at the window start.
4. ACROSS EPS: the contexts are identical across runs, so function components and state-direction scores are compared directly
   (cosine of g, correlation of per-context scores), with time ratios vs log(1/eps).
"""
import glob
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
DYN = os.path.join(HERE, "data", "dyn")
CACHE = os.path.join(HERE, "data", "_dyn", "unsup")
OUT = os.path.join(HERE, "data", "unsup_quanta.json")
RUNS = [f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")]
N_CTX, CTX_LEN, CTX_SEED = 20000, 16, 101
LN2 = np.log(2.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_params(run, step):
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    return dict(zip(("A", "B", "emb", "h0"), [np.asarray(z[str(i)], np.float64) for i in range(4)]))


def contexts():
    import data as D
    arrs, meta = D.load_text()
    val = arrs["val"]
    pos = D.text_eval_positions(val, CTX_LEN, N_CTX, seed=CTX_SEED)
    X, Y = D.text_windows(val, pos, CTX_LEN)
    unigram = np.bincount(arrs["train"], minlength=len(meta["vocab"])) / len(arrs["train"])
    return X.astype(np.int32), Y.astype(np.int32), pos, meta["vocab"], unigram


# ============================================================================================ eval (GPU)
def eval_runs(runs):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.08")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    X, Y, pos, vocab, unigram = contexts()

    @jax.jit
    def fwd(A, B, emb, h0, X):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1)), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        leafn, leaf_logn = L / n[:, None], jnp.log(n)
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0])

        def f(c, x):
            h, s = c
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1)
            return (v / vn[:, None], s + jnp.log(vn) + leaf_logn[x]), None

        (h, s), _ = jax.lax.scan(f, (h, s), X.T)
        Z = (h @ B) * jnp.exp(s)[:, None]
        Zc = Z - Z.mean(1, keepdims=True)
        lp = Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)
        return Zc, h, s, lp

    Xj = jnp.asarray(X)
    for run in runs:
        d = os.path.join(CACHE, run)
        os.makedirs(d, exist_ok=True)
        steps = ckpt_steps(run)
        T = len(steps)
        if os.path.exists(os.path.join(d, "done.json")) and json.load(open(os.path.join(d, "done.json")))["steps"] == steps:
            log(run, "cached")
            continue
        F = np.lib.format.open_memmap(os.path.join(d, "F.npy"), "w+", np.float32, (T, N_CTX, 73))
        H = np.lib.format.open_memmap(os.path.join(d, "H.npy"), "w+", np.float16, (T, N_CTX, 64))
        Lb = np.zeros((T, N_CTX), np.float32)
        S = np.zeros((T, N_CTX), np.float32)
        t0 = time.time()
        for i, st in enumerate(steps):
            p = load_params(run, st)
            Zc, h, s, lp = fwd(*(jnp.asarray(p[k]) for k in ("A", "B", "emb", "h0")), Xj)
            lp = np.asarray(lp)
            F[i] = np.asarray(Zc, np.float32)
            H[i] = np.asarray(h, np.float16)
            S[i] = np.asarray(s, np.float32)
            Lb[i] = -lp[np.arange(N_CTX), Y] / LN2
            if i % 50 == 0:
                log(run, i, st, f"bits {Lb[i].mean():.3f}", f"{time.time() - t0:.0f}s")
        F.flush()
        H.flush()
        del F, H
        np.save(os.path.join(d, "L.npy"), Lb)
        np.save(os.path.join(d, "S.npy"), S)
        np.save(os.path.join(d, "ctx.npy"), np.stack([pos, Y]))
        json.dump(dict(steps=steps, n=N_CTX), open(os.path.join(d, "done.json"), "w"))
        log(run, "done", T, "ckpts", f"{time.time() - t0:.0f}s")


# ============================================================================================ analysis: contexts / features
DISPC = {"<eos>": "¶", "<unk>": "▯", "\n": "↵", "\x80": "▯", "â": "▯", "\x93": "–", "\x99": "’", "\x9c": "“", "\x9d": "”"}
FEATS = ("lag0", "lag1", "lag2", "lag3", "next", "bigram", "trans", "trans2", "word", "wordpos", "since_sent", "in_quote", "prev_word_byte",
         "lag0_cls", "next_cls")
CTX_FEATS = tuple(f for f in FEATS if f not in ("next", "trans", "trans2", "next_cls"))  # features of the context alone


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
        return None if not np.isfinite(x) else float(f"{x:.3g}")
    return x


def bclass(c):
    if c.isalpha() and c.isascii():
        return "vowel" if c.lower() in "aeiou" else ("capital" if c.isupper() else "consonant")
    return {" ": "space", "\n": "newline", "<eos>": "newline", ".": "sentence", "!": "sentence", "?": "sentence",
            '"': "quote", "\x9c": "quote", "\x9d": "quote", ",": "comma", ";": "comma", ":": "comma"}.get(c, "other")


class Ctx:
    """The N fixed contexts, their display strings and categorical features."""

    def __init__(self):
        import data as D
        arrs, meta = D.load_text()
        val = arrs["val"]
        V = self.vocab = meta["vocab"]
        self.V = len(V)
        self.unigram = np.bincount(arrs["train"], minlength=self.V) / len(arrs["train"])
        pos = D.text_eval_positions(val, CTX_LEN, N_CTX, seed=CTX_SEED)
        X, Y = D.text_windows(val, pos, CTX_LEN)
        self.X, self.Y, self.pos = X.astype(np.int32), Y.astype(np.int32), pos
        X, Y = self.X, self.Y
        self.inner = [DISPC.get(c, c) for c in V]
        self.names = [DISPC.get(c, "␣" if c == " " else c) for c in V]
        self.cls = np.array([bclass(c) for c in V])
        ids = {c: i for i, c in enumerate(V)}
        sp = np.isin(X, [ids[" "], ids["\n"], ids["<eos>"]])
        rev = sp[:, ::-1]
        wordpos = np.where(rev.any(1), rev.argmax(1), 16)
        se = np.isin(X, [ids[c] for c in ".!?\n"] + [ids["<eos>"]])
        rs = se[:, ::-1]
        ss = np.where(rs.any(1), rs.argmax(1), 99)
        ss_bin = np.digitize(ss, [1, 2, 3, 6, 11, 17])  # 0,1,2,3-5,6-10,11-16,none
        # quote state over the whole val text: '"' toggles, “ opens, ” closes, <eos> resets
        qi = np.where(np.isin(val, [ids['"'], ids["\x9c"], ids["\x9d"], ids["<eos>"]]))[0]
        st, cur = np.zeros(len(qi), np.int8), 0
        for j, i in enumerate(qi):
            b = val[i]
            cur = (1 - cur) if b == ids['"'] else (1 if b == ids["\x9c"] else 0)
            st[j] = cur
        k = np.searchsorted(qi, pos - 1, side="right") - 1
        in_quote = np.where(k >= 0, st[np.maximum(k, 0)], 0)
        words = []
        for x, wp in zip(X, wordpos):
            w = x[16 - wp:] if 0 < wp <= 4 else None
            words.append("".join(self.inner[b] for b in w) if w is not None and all(V[b].isalpha() for b in w)
                         else ("<long>" if wp > 4 and wp < 16 else ("<sp>" if wp == 0 else "<other>")))
        wu, winv = np.unique(np.array(words), return_inverse=True)
        cls_u = sorted(set(self.cls))
        cidx = {c: i for i, c in enumerate(cls_u)}
        pwb = np.where((wordpos >= 1) & (wordpos < 15), X[np.arange(len(X)), np.clip(14 - wordpos, 0, 15)], 99)
        self.f = dict(lag0=X[:, -1], lag1=X[:, -2], lag2=X[:, -3], lag3=X[:, -4], next=Y, bigram=X[:, -2] * 100 + X[:, -1],
                      trans=X[:, -1] * 100 + Y, trans2=(X[:, -2] * 100 + X[:, -1]) * 100 + Y, prev_word_byte=pwb,
                      word=winv, wordpos=np.minimum(wordpos, 8), since_sent=ss_bin, in_quote=in_quote,
                      lag0_cls=np.array([cidx[c] for c in self.cls[X[:, -1]]]), next_cls=np.array([cidx[c] for c in self.cls[Y]]))
        ssl = ["0", "1", "2", "3-5", "6-10", "11-16", "none"]
        self.flabel = dict(
            lag0=lambda v: self.names[v], lag1=lambda v: self.names[v], lag2=lambda v: self.names[v], lag3=lambda v: self.names[v],
            next=lambda v: "→" + self.names[v], bigram=lambda v: self.names[v // 100] + self.names[v % 100], word=lambda v: wu[v],
            trans=lambda v: self.names[v // 100] + "→" + self.names[v % 100],
            trans2=lambda v: self.names[v // 10000] + self.names[(v // 100) % 100] + "→" + self.names[v % 100],
            prev_word_byte=lambda v: ("pw:" + self.names[v]) if v < 99 else "pw:none",
            wordpos=lambda v: f"wp{v}" + ("+" if v == 8 else ""), since_sent=lambda v: f"ss{ssl[v]}", in_quote=lambda v: "inQ" if v else "outQ",
            lag0_cls=lambda v: cls_u[v], next_cls=lambda v: "→" + cls_u[v])

    def s(self, c):
        x = self.X[c]
        return "".join(self.inner[b] for b in x[:-1]) + "[" + self.names[x[-1]] + "]→" + self.names[self.Y[c]]


def eta2(x, cat, min_n=30):
    """Correlation ratio of x on a categorical feature (groups < min_n pooled), chance-adjusted."""
    u, inv, cnt = np.unique(cat, return_inverse=True, return_counts=True)
    keep = cnt >= min_n
    remap = np.where(keep, np.cumsum(keep) - 1, keep.sum())
    g = remap[inv]
    G = g.max() + 1
    n = np.bincount(g, minlength=G).astype(float)
    s = np.bincount(g, x, minlength=G)
    m = x.mean()
    tot = ((x - m) ** 2).sum()
    if tot <= 0:
        return 0.0
    e = ((s[n > 0] ** 2 / n[n > 0]).sum() - len(x) * m ** 2) / tot
    ch = (G - 1) / (len(x) - 1)
    return float((e - ch) / (1 - ch))


def feat_desc(x, cx, feats=FEATS, top=3):
    """eta^2 of a per-context score on each feature; best feature with its extreme group means (z units)."""
    e = {f: eta2(x, cx.f[f]) for f in feats}
    best = sorted(e, key=lambda f: -e[f])
    sd = x.std() + 1e-12
    out = {"eta2": {f: e[f] for f in best[:5]}}
    for f in best[:2]:
        u, inv, cnt = np.unique(cx.f[f], return_inverse=True, return_counts=True)
        m = (np.bincount(inv, x) / cnt - x.mean()) / sd
        ok = np.where(cnt >= 30)[0]
        o = ok[np.argsort(-m[ok])]
        out[f] = dict(hi=[f"{cx.flabel[f](u[i])}({m[i]:+.1f})" for i in o[:top]], lo=[f"{cx.flabel[f](u[i])}({m[i]:+.1f})" for i in o[::-1][:top]])
    out["best"] = best[0]
    return out


def enrichment(mask, cx, feats=FEATS, nf=4, top=3):
    """Features most informative about membership (mutual information, bits) and their top lifts."""
    n1 = mask.sum()
    res = []
    for f in feats:
        u, inv, cnt = np.unique(cx.f[f], return_inverse=True, return_counts=True)
        rare = cnt < 30
        if rare.any():  # pool rare values (MI is biased upwards by many small categories)
            pool = len(u)
            inv = np.where(rare[inv], pool, inv)
            u = np.append(u, -1)
            cnt = np.bincount(inv, minlength=len(u))
        c1 = np.bincount(inv[mask], minlength=len(u))
        p1, p = c1 / n1, cnt / len(mask)
        pm = n1 / len(mask)
        mi = 0.0
        for a, b in ((c1, n1), (cnt - c1, len(mask) - n1)):
            pa = a / len(mask)
            ok = pa > 0
            mi += float((pa[ok] * np.log2(pa[ok] / (p[ok] * (b / len(mask))))).sum())
        lift = np.where((c1 >= max(10, 0.03 * n1)) & (u != -1), p1 / np.maximum(p, 1e-12), 0)
        o = np.argsort(-lift)[:top]
        res.append((mi, f, [f"{cx.flabel[f](u[i])} x{lift[i]:.1f} ({100 * p1[i]:.0f}%)" for i in o if lift[i] > 1.2]))
        del pm
    res.sort(key=lambda r: -r[0])
    return {f: dict(mi=mi, lifts=l) for mi, f, l in res[:nf]}


def byte_list(v, cx, k=6, w=None):
    o = np.argsort(-v)
    return dict(up=" ".join(f"{cx.names[i]}" for i in o[:k]), down=" ".join(f"{cx.names[i]}" for i in o[::-1][:k]))


def skew_sign(x, w=None):
    w = np.ones_like(x) / len(x) if w is None else w / w.sum()
    m = (w * x).sum()
    return 1.0 if (w * (x - m) ** 3).sum() >= 0 else -1.0


def kstep(s):
    return f"{s / 1000:.1f}k" if s < 100000 else f"{s / 1000:.0f}k"


# ============================================================================================ run data
class RunData:
    def __init__(self, run, cx):
        d = os.path.join(CACHE, run)
        self.run = run
        self.steps = np.array(json.load(open(os.path.join(d, "done.json")))["steps"], float)
        self.T = len(self.steps)
        self.tau = np.log10(np.maximum(self.steps, 1.0))
        self.F = np.load(os.path.join(d, "F.npy"), mmap_mode="r")
        self.H = np.load(os.path.join(d, "H.npy"), mmap_mode="r")
        self.L = np.load(os.path.join(d, "L.npy"))
        self.S = np.load(os.path.join(d, "S.npy"))
        self.eps = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))["init_scale"]
        self.sq = np.sqrt(cx.unigram).astype(np.float32)
        self.u = cx.unigram.astype(np.float32)

    def pbar(self):
        """Trajectory-averaged model probabilities per context (log-time weights over ckpts after the first loss drop)."""
        if getattr(self, "_pbar", None) is not None:
            return self._pbar
        fn = os.path.join(CACHE, self.run, "pbar.npy")
        if os.path.exists(fn):
            self._pbar = np.load(fn)
            return self._pbar
        i0 = self.t_first()
        ix = np.arange(i0, self.T)
        w = np.gradient(self.tau[ix])
        w = w / w.sum()
        P = np.zeros((N_CTX, 73))
        for wi, i in zip(w, ix):
            z = np.asarray(self.F[i], np.float64)
            z = np.exp(z - z.max(1, keepdims=True))
            P += wi * z / z.sum(1, keepdims=True)
        self._pbar = P.astype(np.float32)
        np.save(fn, self._pbar)
        return self._pbar

    def t_first(self, drop=0.02):
        """first ckpt index where the mean loss has dropped by `drop` bits."""
        m = self.L.mean(1)
        return int(np.argmax(m < m[0] - drop))

    def fchunk(self, a, b, kind="fisher", idx=None):
        Fc = np.asarray(self.F[:, a:b] if idx is None else self.F[idx, a:b], np.float32)
        if kind == "fisher":
            P = self.pbar()[a:b]
            return (Fc - np.einsum("tnv,nv->tn", Fc, P)[..., None]) * np.sqrt(P)[None]
        if kind == "w":
            return (Fc - np.einsum("tnv,v->tn", Fc, self.u)[..., None]) * self.sq
        return Fc

    def gram(self, kind="fisher", cs=2000):
        fn = os.path.join(CACHE, self.run, f"K_{kind}.npy")
        if os.path.exists(fn):
            return np.load(fn)
        K = np.zeros((self.T, self.T))
        for a in range(0, N_CTX, cs):
            f = self.fchunk(a, a + cs, kind).reshape(self.T, -1).astype(np.float64)
            K += f @ f.T
        np.save(fn, K)
        return K

    def materialise(self, C, kind="fisher", cs=2000):
        """C [K, T] -> G [K, N, V] = sum_t C_kt f_t."""
        G = np.zeros((len(C), N_CTX, 73), np.float32)
        for a in range(0, N_CTX, cs):
            G[:, a:a + cs] = np.einsum("kt,tnv->knv", C.astype(np.float32), self.fchunk(a, a + cs, kind))
        return G

    def idx(self, step):
        return int(np.argmin(np.abs(self.steps - step)))


# ============================================================================================ 1. parameter-native cards
def leg_bases(rd):
    fn = os.path.join(CACHE, rd.run, "bases.npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return {k: z[k] for k in z.files}
    out = {k: [] for k in ("A_in", "A_leg", "A_out", "emb_c", "B", "B_right", "s_A_in", "s_A_leg", "s_A_out", "s_emb_c", "s_B", "leafn")}
    for st in rd.steps:
        p = load_params(rd.run, int(st))
        A = p["A"]
        for leg, m in (("A_in", 0), ("A_leg", 1), ("A_out", 2)):
            U, s, _ = np.linalg.svd(np.moveaxis(A, m, 0).reshape(A.shape[m], -1), full_matrices=False)
            out[leg].append(U)
            out["s_" + leg].append(s)
        E = p["emb"] - p["emb"].mean(0)
        U, s, _ = np.linalg.svd(E, full_matrices=False)
        out["emb_c"].append(U)
        out["s_emb_c"].append(s)
        Bc = p["B"] - p["B"].mean(1, keepdims=True)
        U, s, Vt = np.linalg.svd(Bc, full_matrices=False)
        out["B"].append(U)
        out["B_right"].append(Vt.T)
        out["s_B"].append(s)
        Lf = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
        out["leafn"].append(Lf / np.linalg.norm(Lf, axis=1, keepdims=True))
    out = {k: np.array(v, np.float32) for k, v in out.items()}
    np.savez(fn, **out)
    return out


def get_increments(run):
    import quanta as Q
    qj = json.load(open(os.path.join(HERE, "data", "quanta.json")))
    t = Q.load(run)
    ev = Q.increments(t, "spec", "abs", qj["abs_thr"])
    return ev


STATE_LEGS = ("A_in", "A_out", "B")


def param_directions(rd, cx, bases, ev, n_cards=40, n_dirs=400):
    """New singular direction of each increment, tracked to the end; context / byte scores; cards for the first n_cards."""
    T = rd.T
    dirs, cards = [], []
    H_end = np.asarray(rd.H[T - 1], np.float32)
    for n, e in enumerate(ev[:n_dirs]):
        leg, k = e["leg"], e["k"]
        i_k = rd.idx(e["step"])
        tgt = e["step"] * 10 ** 0.05
        i_a = min(max(i_k + 1, int(np.searchsorted(rd.steps, tgt))), T - 1)
        U = bases[leg]
        v = U[i_a][:, k - 1].astype(np.float64)
        # orientation
        if leg in STATE_LEGS:
            Ha = np.asarray(rd.H[i_a], np.float32)
            sgn = skew_sign(Ha @ v)
        elif leg == "A_leg":
            sgn = skew_sign(bases["leafn"][i_a] @ v, cx.unigram)
        else:
            sgn = skew_sign(v, cx.unigram)
        v = v * sgn
        # tracking
        vt, ov, i2 = v.copy(), [], min(T - 1, int(np.searchsorted(rd.steps, 2 * rd.steps[i_a])))
        v2, jend = None, k - 1
        for t in range(i_a + 1, T):
            o = U[t].T @ vt
            j = int(np.argmax(np.abs(o)))
            vt = U[t][:, j] * np.sign(o[j])
            ov.append(float(abs(o[j])))
            if t == i2:
                v2 = vt.copy()
            jend = j
        if v2 is None:
            v2 = vt
        Ue = U[T - 1]
        stab = dict(cos_at_incr=float(abs(U[i_k][:, k - 1] @ v)), cos_2t=float(abs(v2 @ v)), cos_end=float(abs(vt @ v)),
                    min_step_overlap=float(min(ov)) if ov else None, end_index=jend + 1,
                    frac_in_end_topk=float(np.sum((Ue[:, :k].T @ v) ** 2)))
        rec = dict(id=f"{leg}:{k}", leg=leg, k=k, step=e["step"], i_k=i_k, i_after=i_a, step_after=float(rd.steps[i_a]),
                   v=v, v_end=vt, stab=stab)
        if leg in STATE_LEGS:
            sc = Ha @ v
            sc_end = H_end @ vt
            stab["score_corr_end"] = float(np.corrcoef(sc, sc_end)[0, 1])
            rec["score"] = sc.astype(np.float32)
        elif leg == "A_leg":
            bs = bases["leafn"][i_a] @ v
            bs = bs - (cx.unigram * bs).sum()
            rec["byte_score"] = bs
            rec["score"] = bs[cx.X[:, -1]].astype(np.float32)
            be = bases["leafn"][T - 1] @ vt
            stab["byte_corr_end"] = float(np.corrcoef(bs, be - (cx.unigram * be).sum())[0, 1])
        else:  # emb_c
            rec["byte_score"] = v
            rec["score"] = v[cx.X[:, -1]].astype(np.float32)
            stab["byte_corr_end"] = float(np.corrcoef(v, vt)[0, 1])
        if leg == "B":
            w = bases["B_right"][i_a][:, k - 1].astype(np.float64) * sgn
            rec["byte_out"] = w
        dirs.append(rec)
        if n < n_cards:
            cards.append(make_card(rd, cx, rec, bases))
    return dirs, cards


def make_card(rd, cx, rec, bases):
    leg = rec["leg"]
    c = dict(id=rec["id"], step=rec["step"], step_after=rec["step_after"],
             sv_after=float(bases["s_" + leg][rec["i_after"]][rec["k"] - 1]), stab=rec["stab"])
    desc = []
    sc = rec["score"]
    if leg in STATE_LEGS:
        o = np.argsort(-sc)
        top, bot = o[:12], o[::-1][:12]
        c["top"] = [cx.s(i) for i in top]
        c["bottom"] = [cx.s(i) for i in bot]
        for side, ii in (("top", top), ("bottom", bot)):
            for nm, arr in (("ends in", cx.X[ii, -1]), ("next", cx.Y[ii])):
                u, cnt = np.unique(arr, return_counts=True)
                if cnt.max() >= 8:
                    desc.append(f"{side} {nm} {cx.names[u[cnt.argmax()]]} {cnt.max()}/12")
                else:
                    u, cnt = np.unique(cx.cls[arr], return_counts=True)
                    if cnt.max() >= 9:
                        desc.append(f"{side} {nm} {u[cnt.argmax()]} {cnt.max()}/12")
        p = load_params(rd.run, int(rd.steps[rec["i_after"]]))
        Bc = p["B"] - p["B"].mean(1, keepdims=True)
        eff = (rec["v"] @ Bc) * np.exp(np.median(rd.S[rec["i_after"]]))
        bl = byte_list(eff, cx)
        c["readout_up"], c["readout_down"] = bl["up"], bl["down"]
        c["readout_scale"] = float(np.abs(eff).max())
        if leg == "B":
            bo = byte_list(rec["byte_out"], cx)
            c["B_right_up"], c["B_right_down"] = bo["up"], bo["down"]
    else:
        bs = rec["byte_score"]
        bl = byte_list(bs, cx, k=8)
        c["bytes_hi"], c["bytes_lo"] = bl["up"], bl["down"]
        o = np.argsort(-bs)
        for side, ii in (("hi", o[:8]), ("lo", o[::-1][:8])):
            u, cnt = np.unique(cx.cls[ii], return_counts=True)
            if cnt.max() >= 5:
                desc.append(f"{side}: {u[cnt.argmax()]} {cnt.max()}/8")
    fd = feat_desc(sc.astype(np.float64), cx)
    c["eta2"] = fd["eta2"]
    b = fd["best"]
    if leg in STATE_LEGS:
        desc.append(f"{b} η²={fd['eta2'][b]:.2f} (+ {' '.join(fd[b]['hi'])} | − {' '.join(fd[b]['lo'])})")
        desc.append(f"reads out ↑{c['readout_up'][:11]} ↓{c['readout_down'][:11]}")
    c["desc"] = "; ".join(desc)
    return c


# ============================================================================================ 2a. per-context loss curves
def smooth_curves(rd, grid, sig=0.04):
    ok = rd.steps > 0
    W = np.exp(-(grid[:, None] - rd.tau[None, ok]) ** 2 / (2 * sig ** 2))
    W /= W.sum(1, keepdims=True)
    return (W @ rd.L[ok]).T  # [N, G]


def crossing(d, grid, q, dend, min_gain=0.3):
    """first grid point where d >= q * dend (per row), NaN if never / dend small."""
    hit = d >= q * dend[:, None]
    i = np.where(hit.any(1), hit.argmax(1), -1)
    out = np.where(i >= 0, grid[np.maximum(i, 0)], np.nan)
    return np.where(dend > min_gain, out, np.nan)


def pick_k(Z, ks, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Z), min(4000, len(Z)), replace=False)
    best, res = None, {}
    for k in ks:
        km = KMeans(k, n_init=4, random_state=seed).fit(Z)
        res[k] = float(silhouette_score(Z[sub], km.labels_[sub]))
        if best is None or res[k] > res[best[0]]:
            best = (k, km)
    return best[1], res


def g20(n):
    return np.linspace(0, n - 1, 20).astype(int)


def describe_clusters(labels, curves, grid, cx, L0, Ls, examples=6):
    out = []
    for c in np.unique(labels[labels >= 0]):
        m = labels == c
        mc = curves[m].mean(0)
        d = (L0[m][:, None] - Ls[m]).mean(0)
        dend = d[-1]
        q = {}
        for qq in (0.1, 0.5, 0.9):
            hit = np.where(d >= qq * dend)[0] if dend > 0 else []
            q[f"t{int(qq * 100)}"] = float(10 ** grid[hit[0]]) if len(hit) else None
        ex = Ls[m] - L0[m][:, None]
        harm = float(max(0.0, ex.mean(0).max()))
        cen = curves[m] - mc
        typ = np.where(m)[0][np.argsort((cen ** 2).sum(1))[:examples]]
        out.append(dict(cluster=int(c), n=int(m.sum()), frac=float(m.mean()), final_bits=float(Ls[m, -1].mean()),
                        mean_curve_20=mc[g20(len(grid))], harm_bits=harm, frac_harm05=float((ex.max(1) > 0.5).mean()),
                        **q, enrich=enrichment(m, cx), examples=[cx.s(i) for i in typ]))
    return sorted(out, key=lambda r: r["t50"] or 1e9)


def loss_curve_analysis(rd, cx):
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import adjusted_rand_score
    t_lo = rd.tau[rd.t_first()] - 0.1
    grid = np.linspace(t_lo, rd.tau[-1], 100)
    Ls = smooth_curves(rd, grid)
    L0 = rd.L[0]
    d = L0[:, None] - Ls
    dmax = np.abs(d).max(1) + 1e-9
    shape = d / dmax[:, None]
    dend = d[:, -1]
    t10, t50, t90 = (crossing(d, grid, q, dend) for q in (0.1, 0.5, 0.9))
    harm = np.maximum(0, (Ls - L0[:, None]).max(1))
    harm_ratio = harm / (harm + np.maximum(dend, 0) + 1e-9)
    km, sil = pick_k(shape[:, ::2], range(4, 13))
    lab = km.labels_
    raw = dict(k=int(km.n_clusters), silhouette=sil, grid_steps_20=10 ** grid[g20(len(grid))],
               clusters=describe_clusters(lab, shape, grid, cx, L0, Ls))
    # GMM on onset features
    ok = np.isfinite(t10) & np.isfinite(t50) & np.isfinite(t90)
    Fz = np.stack([t10[ok], t50[ok], t90[ok], harm_ratio[ok]], 1)
    Fz = (Fz - Fz.mean(0)) / Fz.std(0)
    bics, best = {}, None
    for k in range(2, 11):
        gm = GaussianMixture(k, random_state=0, n_init=2).fit(Fz)
        bics[k] = float(gm.bic(Fz))
        if best is None or bics[k] < bics[best[0]]:
            best = (k, gm)
    glab = best[1].predict(Fz)
    gm_cl = []
    for c in np.unique(glab):
        full = np.zeros(N_CTX, bool)
        full[np.where(ok)[0][glab == c]] = True
        gm_cl.append(dict(n=int(full.sum()), t10=float(10 ** np.median(t10[full])), t50=float(10 ** np.median(t50[full])),
                          t90=float(10 ** np.median(t90[full])), harm_ratio=float(np.median(harm_ratio[full])),
                          enrich=enrichment(full, cx, nf=3)))
    gm_cl.sort(key=lambda r: r["t50"])
    raw["gmm_onset"] = dict(k=best[0], n_valid=int(ok.sum()), clusters=gm_cl, ari_vs_kmeans=float(adjusted_rand_score(lab[ok], glab)))
    hr = (harm > 0.5) & (dend > 0.5)
    raw["harm_recover"] = dict(n=int(hr.sum()), frac=float(hr.mean()), enrich=enrichment(hr, cx),
                               t_peak_harm_median=float(10 ** np.median(grid[(Ls - L0[:, None]).argmax(1)[hr]])) if hr.any() else None,
                               t50_median=float(10 ** np.nanmedian(t50[hr])) if hr.any() else None,
                               examples=[cx.s(i) for i in np.where(hr)[0][np.argsort(-harm[hr])][:8]])
    # BYTE-RESIDUAL PROGRESS: progress P = d / d_end (contexts with >= 0.5 bits gain), minus the mean progress of contexts with the
    # same next byte -> who is early / late / transiently harmed relative to byte-mates (invisible to per-target-byte signatures)
    Y = cx.Y
    good = dend > 0.5
    P = np.clip(d / np.where(good, dend, 1)[:, None], -2, 1.5)
    cnt = np.bincount(Y[good], minlength=cx.V)
    okb = good & (cnt[Y] >= 50)
    Mb = np.zeros((cx.V, len(grid)))
    for bb in np.where(cnt >= 50)[0]:
        Mb[bb] = P[good & (Y == bb)].mean(0)
    RP = (P - Mb[Y])
    pca = PCA(8).fit(RP[okb])
    Zs = pca.transform(RP[okb])
    km2, sil2 = pick_k(Zs[:, :6], range(4, 11), seed=1)
    lab2 = np.full(N_CTX, -1)
    lab2[okb] = km2.labels_
    tb50 = np.full(N_CTX, np.nan)
    for bb in np.where(cnt >= 50)[0]:
        hit = np.where(Mb[bb] >= 0.5)[0]
        tb50[Y == bb] = grid[hit[0]] if len(hit) else np.nan
    shift = np.where(okb, t50 - tb50, np.nan)
    oks = np.isfinite(shift)
    sh_desc = feat_desc(shift[oks], _sub(cx, oks), feats=CTX_FEATS + ("trans", "trans2"))
    rclusters = []
    for c in range(km2.n_clusters):
        m = lab2 == c
        mc = RP[m].mean(0)
        j = int(np.argmax(np.abs(mc)))
        typ = np.where(m)[0][np.argsort(((RP[m] - mc) ** 2).sum(1))[:6]]
        rclusters.append(dict(cluster=c, n=int(m.sum()), frac=float(m.mean()), resid_progress_20=mc[g20(len(grid))],
                              peak_resid=float(mc[j]), peak_step=float(10 ** grid[j]),
                              shift_dex_median=float(np.nanmedian(shift[m])), harm_frac=float((harm[m] > 0.5).mean()),
                              enrich=enrichment(m, cx, feats=CTX_FEATS + ("next", "trans")), examples=[cx.s(i) for i in typ]))
    rclusters.sort(key=lambda r: r["n"])
    resid = dict(n_contexts=int(okb.sum()), pca_var_ratio=pca.explained_variance_ratio_,
                 pca_time_profiles_20=pca.components_[:3, g20(len(grid))], k=int(km2.n_clusters), silhouette=sil2, clusters=rclusters,
                 onset_shift=dict(n=int(oks.sum()), sd_dex=float(np.std(shift[oks])), desc=sh_desc))
    return dict(grid_lo=float(10 ** t_lo), raw=raw, resid=resid), dict(lab=lab, lab2=lab2, t50=t50, shift=shift, harm=harm)


def group_probes(cx, lcx):
    """Post-hoc probes of context groups that the unsupervised readings pointed to (defined by string patterns on the window)."""
    txt = ["".join(cx.vocab[b] for b in x) for x in cx.X]
    f = cx.f
    groups = {
        "once_upon (window contains 'nce upon')": np.array(["nce upon" in t for t in txt]),
        "after opening quote (last byte '\"', now inside quotes)": (cx.X[:, -1] == cx.vocab.index('"')) & (f["in_quote"] == 1),
        "sentence start ('.␣' / '!␣' / '?␣')": np.isin(cx.X[:, -2], [cx.vocab.index(c) for c in ".!?"]) & (cx.X[:, -1] == cx.vocab.index(" ")),
        "after '.' (predict space/newline/quote)": cx.X[:, -1] == cx.vocab.index("."),
        "inside a long word (>= 4 letters typed)": (f["wordpos"] >= 4) & (f["wordpos"] < 16) & np.array([cx.vocab[b].isalpha() for b in cx.X[:, -1]]),
        "word start (last byte space, not after punctuation)": (cx.X[:, -1] == cx.vocab.index(" ")) & np.array([cx.vocab[b].isalpha() for b in cx.X[:, -2]]),
    }
    out = {}
    for nm, m in groups.items():
        ok = m & np.isfinite(lcx["shift"])
        out[nm] = dict(n=int(m.sum()), t50_median=float(10 ** np.nanmedian(lcx["t50"][m])) if np.isfinite(lcx["t50"][m]).any() else None,
                       shift_dex_median=float(np.median(lcx["shift"][ok])) if ok.any() else None,
                       harm_frac=float((lcx["harm"][m] > 0.5).mean()) if m.any() else None)
    return out


def _sub(cx, m):
    class S:
        pass
    s = S()
    s.f = {k: v[m] for k, v in cx.f.items()}
    s.flabel = cx.flabel
    return s


# ============================================================================================ 2b. function-space components
def window_pcs(rd, K, width=0.06, stride=0.03, min_n=5):
    """Adaptive windows in log t (>= width dex and >= min_n ckpts), from the first loss drop; PCA of the centred trajectory."""
    tau = rd.tau
    i0 = rd.t_first()
    W, c = [], tau[i0] - 0.03
    while c <= tau[-1] - width / 2:
        ix = np.where((tau >= c - width / 2) & (tau <= c + width / 2))[0]
        if len(ix) < min_n:  # widen symmetrically to min_n ckpts
            j = int(np.argmin(np.abs(tau - c)))
            ix = np.arange(max(1, j - min_n // 2), min(rd.T, j - min_n // 2 + min_n))
        n = len(ix)
        J = np.eye(n) - 1.0 / n
        lam, Vv = np.linalg.eigh(J @ K[np.ix_(ix, ix)] @ J)
        lam, Vv = np.maximum(lam[::-1], 0), Vv[:, ::-1]
        a = J @ Vv[:, 0] / np.sqrt(max(lam[0], 1e-30))
        net = np.sqrt(max(K[ix[0], ix[0]] + K[ix[-1], ix[-1]] - 2 * K[ix[0], ix[-1]], 0))
        W.append(dict(c=c, ix=ix, lam=lam, dom=float(lam[0] / max(lam.sum(), 1e-30)), alpha=a, motion=float(lam.sum() / n), net=float(net),
                      speed=float(net / max(tau[ix[-1]] - tau[ix[0]], 1e-3))))
        c += stride
    for w0, w1 in zip(W[:-1], W[1:]):
        w0["ov_next"] = float(abs(w0["alpha"] @ K[np.ix_(w0["ix"], w1["ix"])] @ w1["alpha"]))
    return W


def overlap(K, ia, a, ib, b):
    return float(abs(a @ K[np.ix_(ia, ib)] @ b))


def pc1(K, ix):
    n = len(ix)
    J = np.eye(n) - 1.0 / n
    lam, Vv = np.linalg.eigh(J @ K[np.ix_(ix, ix)] @ J)
    lam = np.maximum(lam[::-1], 0)
    a = J @ Vv[:, ::-1][:, 0] / np.sqrt(max(lam[0], 1e-30))
    return a, float(lam[0] / max(lam.sum(), 1e-30))


def window_components(rd, K, W, thr=0.8, anchor=0.5):
    """Runs of consecutive windows whose PC1 directions overlap (> thr with the previous, > anchor with the run's first)."""
    comps, cur = [], [0]
    for j in range(1, len(W)):
        ok = W[cur[-1]].get("ov_next", 0) >= thr and overlap(K, W[cur[0]]["ix"], W[cur[0]]["alpha"], W[j]["ix"], W[j]["alpha"]) >= anchor
        if ok:
            cur.append(j)
        else:
            comps.append(cur)
            cur = [j]
    comps.append(cur)
    out = []
    tot_net = np.sqrt(max(K[0, 0] + K[-1, -1] - 2 * K[0, -1], 0))
    for cw in comps:
        ix = np.unique(np.concatenate([W[j]["ix"] for j in cw]))
        a, dom = pc1(K, ix)
        p = a @ K[ix, :]  # projection of every f_t on the component direction
        if p[ix[-1]] < p[ix[0]]:
            a, p = -a, -p
        rng = p.max() - p.min()
        out.append(dict(windows=cw, ix=ix, alpha=a, dom=dom, lo=float(rd.steps[ix[0]]), hi=float(rd.steps[ix[-1]]),
                        mean_window_dom=float(np.mean([W[j]["dom"] for j in cw])),
                        frac_of_proj_range_in_span=float((p[ix[-1]] - p[ix[0]]) / max(rng, 1e-30)),
                        net_in_span=float(np.sqrt(max(K[ix[0], ix[0]] + K[ix[-1], ix[-1]] - 2 * K[ix[0], ix[-1]], 0)) / max(tot_net, 1e-30)),
                        proj=p))
    return out


def sigmoid_fit(rd, K, Kmax=10):
    from scipy.optimize import minimize
    ok = np.arange(max(1, rd.t_first() - 3), rd.T)
    tau = rd.tau[ok]
    K0 = K - K[0][None, :] - K[:, 0][:, None] + K[0, 0]
    K0 = K0[np.ix_(ok, ok)]
    w = np.gradient(tau)
    w = w / w.sum()
    Wh = np.sqrt(w)
    Kw = Wh[:, None] * K0 * Wh[None, :]
    tr = np.trace(Kw)
    lam = np.maximum(np.linalg.eigvalsh(Kw)[::-1], 0)
    pca_bound = np.cumsum(lam[:Kmax]) / tr

    def Smat(th):
        m, ls = th[0::2], th[1::2]
        return 1.0 / (1.0 + np.exp(-(tau[:, None] - m[None, :]) / np.exp(ls)[None, :]))

    def expl(th):
        S = Wh[:, None] * Smat(th)
        G = S.T @ S + 1e-10 * np.eye(S.shape[1])
        return float(np.trace(np.linalg.solve(G, S.T @ Kw @ S)) / tr)

    th = np.zeros(0)
    curve, fits = [], []
    mgrid = np.arange(tau[0], tau[-1], 0.02)
    for k in range(Kmax):
        best = None
        for m in mgrid:
            for s_ in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
                e = expl(np.concatenate([th, [m, np.log(s_)]]))
                if best is None or e > best[0]:
                    best = (e, m, s_)
        th = np.concatenate([th, [best[1], np.log(best[2])]])
        bnds = [(tau[0] - 0.3, tau[-1] + 0.3) if i % 2 == 0 else (np.log(0.004), np.log(1.5)) for i in range(len(th))]
        r = minimize(lambda x: -expl(x), th, method="L-BFGS-B", bounds=bnds)
        th = r.x
        curve.append(-r.fun)
        fits.append(th.copy())
    return dict(ok=ok, tau=tau, w=w, pca_bound=pca_bound, explained=np.array(curve), fits=fits, Smat=Smat, Wh=Wh)


def sigmoid_components(rd, sf, K_use):
    th = sf["fits"][K_use - 1]
    S = sf["Smat"](th)
    Sw = sf["Wh"][:, None] * S
    C = np.linalg.solve(Sw.T @ Sw + 1e-10 * np.eye(K_use), Sw.T * sf["Wh"][None, :])  # [K, T_ok] acting on (f_t - f_0)
    Cf = np.zeros((K_use, rd.T))
    Cf[:, sf["ok"]] = C
    Cf[:, 0] -= C.sum(1)
    m, s = th[0::2], np.exp(th[1::2])
    o = np.argsort(m)
    return Cf[o], m[o], s[o]


def cross_space(a, cx):
    """Dependence of a component's per-context loading on the previous word (last byte before the last space), beyond the current
    word: eta^2 of a, residualised on current-word group means, on prev_word_byte (within-word contexts only)."""
    m = cx.f["prev_word_byte"] < 99
    x = a[m]
    wv = cx.f["word"][m]
    u, inv, cnt = np.unique(wv, return_inverse=True, return_counts=True)
    r = x - (np.bincount(inv, x) / cnt)[inv]
    return dict(eta2_prev_word_given_word=eta2(r, cx.f["prev_word_byte"][m]), eta2_word=eta2(x, wv))


def read_component(g, cx, rd, lo, hi):
    """g [N, V] (Fisher-weighted function space): rank-1 split, top contexts, byte pattern, features, loss change in the span."""
    U, s, Vt = np.linalg.svd(g.astype(np.float64), full_matrices=False)
    a, b = U[:, 0] * s[0], Vt[0]
    sg = skew_sign(a)
    a, b = a * sg, b * sg
    o = np.argsort(-a)
    rn = np.linalg.norm(g, axis=1)
    il, ih = rd.idx(lo), rd.idx(hi)
    dL = rd.L[ih] - rd.L[il]
    top = np.argsort(-rn)[:200]
    fd = feat_desc(a, cx)
    bl = byte_list(b, cx, k=8)
    out = dict(norm=float(np.linalg.norm(g)), rank1_frac=float(s[0] ** 2 / (s ** 2).sum()),
               top=[cx.s(i) for i in o[:10]], bottom=[cx.s(i) for i in o[::-1][:6]],
               bytes_up=bl["up"], bytes_down=bl["down"], eta2=fd["eta2"], best_feat={fd["best"]: fd[fd["best"]]},
               dbits_span_top200=float(dL[top].mean()), dbits_span_all=float(dL.mean()),
               frac_mass_top10pct=float(np.sort(rn ** 2)[::-1][:N_CTX // 10].sum() / (rn ** 2).sum()),
               cross_space=cross_space(a, cx))
    nm = fd["best"]
    out["desc"] = f"{nm} η²={fd['eta2'][nm]:.2f} (+ {' '.join(fd[nm]['hi'])} | − {' '.join(fd[nm]['lo'])}); bytes ↑{bl['up'][:11]} ↓{bl['down'][:11]}"
    return out, a, b


# ============================================================================================ 3. cross-check
def r2(y, Xr):
    if Xr is None or Xr.shape[1] == 0:
        return 0.0
    Xr = np.concatenate([Xr, np.ones((len(y), 1))], 1)
    coef, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    res = y - Xr @ coef
    r = 1 - res.var() / y.var()
    p = Xr.shape[1] - 1
    return float(1 - (1 - r) * (len(y) - 1) / (len(y) - p - 1))


def cross_check(rd, cx, bases, dirs, a, b, lo, hi, thr_abs):
    inspan = [d for d in dirs if lo <= d["step_after"] <= hi or lo <= d["step"] <= hi]
    rows = []
    for d in inspan:
        r = dict(id=d["id"], step=d["step"], corr=float(np.corrcoef(a, d["score"])[0, 1]))
        if d["leg"] == "B":
            r["corr_bytes"] = float(np.corrcoef(b, d["byte_out"] * np.sqrt(cx.unigram))[0, 1])
        rows.append(r)
    rows.sort(key=lambda r: -abs(r["corr"]))
    il, ih = rd.idx(lo), rd.idx(hi)
    Hh = np.asarray(rd.H[ih], np.float64)
    Xn = np.stack([d["score"] for d in inspan], 1).astype(np.float64) if inspan else None
    k_old = int((bases["s_A_out"][il] > thr_abs["A_out"]).sum())
    Xo = Hh @ bases["A_out"][il][:, :k_old].astype(np.float64) if k_old else None
    res = dict(n_incr_in_span=len(inspan), best=rows[:4], r2_new=r2(a, Xn), k_old=k_old, r2_old=r2(a, Xo), r2_full=r2(a, Hh))
    best = max([abs(r["corr"]) for r in rows] + [0])
    if best >= 0.5 or res["r2_new"] >= 0.5:
        res["type"] = "rank increment"
    elif res["r2_new"] < 0.25 and (not inspan or res["r2_old"] >= 0.5 * res["r2_full"]):
        res["type"] = "inside fixed ranks"
    else:
        res["type"] = "mixed"
    return res, rows


# ============================================================================================ per run
def analyse_run(run, cx, thr_abs):
    log(run, "start")
    rd = RunData(run, cx)
    R = dict(run=run, eps=rd.eps, n_ckpt=rd.T, final_bits_last_pos=float(rd.L[-1].mean()), first_drop_step=float(rd.steps[rd.t_first()]))
    bases = leg_bases(rd)
    ev = get_increments(run)
    log(run, len(ev), "increments")
    dirs, cards = param_directions(rd, cx, bases, ev)
    R["cards"] = cards
    st = [d["stab"] for d in dirs[:40]]
    R["card_stability"] = {k: dict(median=float(np.nanmedian([s[k] for s in st if s.get(k) is not None])),
                                   q10=float(np.nanpercentile([s[k] for s in st if s.get(k) is not None], 10)),
                                   q90=float(np.nanpercentile([s[k] for s in st if s.get(k) is not None], 90)))
                           for k in ("cos_at_incr", "cos_2t", "cos_end", "frac_in_end_topk", "score_corr_end", "byte_corr_end")
                           if any(s.get(k) is not None for s in st)}
    log(run, "cards done")
    lc, lcx = loss_curve_analysis(rd, cx)
    R["loss_curves"] = lc
    R["discovered_groups"] = group_probes(cx, lcx)
    log(run, "loss curves done")
    K = rd.gram("fisher")
    Kw = rd.gram("w")
    Ku = rd.gram("u")
    W = window_pcs(rd, K)
    mmax = max(w["motion"] for w in W)
    R["windows"] = [dict(step=float(10 ** w["c"]), n=len(w["ix"]), dom=w["dom"], pc2=float(w["lam"][1] / max(w["lam"].sum(), 1e-30)),
                         rel_motion=w["motion"] / mmax, speed=w["speed"], ov_next=w.get("ov_next")) for w in W]
    R["windows_dom_unigram_metric"] = [w["dom"] for w in window_pcs(rd, Kw)]
    R["windows_dom_uniform_metric"] = [w["dom"] for w in window_pcs(rd, Ku)]
    wc = window_components(rd, K, W)
    seg = {}
    for nm, lo_s, hi_s in (("first_quanta", rd.steps[rd.t_first()], 16000.0 * (1 if rd.eps >= 0.1 else (1.5 if rd.eps >= 0.03 else 2.0))),
                           ("late_after_30k", 30000.0, rd.steps[-1])):
        ix = np.where((rd.steps >= lo_s) & (rd.steps <= hi_s))[0]
        n = len(ix)
        J = np.eye(n) - 1.0 / n
        lam = np.maximum(np.linalg.eigvalsh(J @ K[np.ix_(ix, ix)] @ J)[::-1], 0)
        seg[nm] = dict(lo=float(rd.steps[ix[0]]), hi=float(rd.steps[ix[-1]]), n=n, pca_cum5=np.cumsum(lam[:5]) / lam.sum(),
                       participation=float(lam.sum() ** 2 / (lam ** 2).sum()))
    R["trajectory_pca"] = seg
    sf = sigmoid_fit(rd, K)
    sfw = sigmoid_fit(rd, Kw, Kmax=6)
    sfu = sigmoid_fit(rd, Ku, Kmax=6)
    R["sigmoid_fit"] = dict(explained=sf["explained"], pca_bound=sf["pca_bound"], explained_unigram_metric=sfw["explained"],
                            pca_bound_unigram_metric=sfw["pca_bound"][:6], explained_uniform_metric=sfu["explained"],
                            pca_bound_uniform_metric=sfu["pca_bound"][:6])
    Kuse = max(6, int(1 + np.argmax(sf["explained"] >= sf["explained"][-1] - 0.01)))
    Cs, ms, ss = sigmoid_components(rd, sf, Kuse)
    keep_wc = [c for c in wc if c["net_in_span"] >= 0.02]
    log(run, "kernel fits done; sigmoid K", Kuse, "window comps", len(wc), "kept", len(keep_wc))
    Cw = np.zeros((len(keep_wc), rd.T))
    for j, c in enumerate(keep_wc):
        Cw[j, c["ix"]] = c["alpha"]
    Call = np.concatenate([Cs, Cw], 0)
    G = rd.materialise(Call, "fisher")
    Gw = rd.materialise(Call, "w")  # unigram metric: shared coordinates across runs (for cross-eps cosines)
    tsub = np.unique(np.searchsorted(rd.tau, np.linspace(rd.tau[rd.t_first()] - 0.05, rd.tau[-1], 30)).clip(0, rd.T - 1))
    comps, store, allrows = [], [], []
    qj = json.load(open(os.path.join(HERE, "data", "quanta.json")))["runs"]
    qsegs = qj[run]["segments"] if run in qj else []
    for j in range(len(G)):
        if j < Kuse:
            lo, hi = 10 ** (ms[j] - 2.2 * ss[j]), 10 ** (ms[j] + 2.2 * ss[j])
            meta = dict(kind="sigmoid", mid=float(10 ** ms[j]), width_dex=float(ss[j]), lo=lo, hi=hi)
        else:
            c = keep_wc[j - Kuse]
            lo, hi = c["lo"], c["hi"]
            pr = c["proj"]
            meta = dict(kind="window", lo=lo, hi=hi, dom=c["dom"], mean_window_dom=c["mean_window_dom"], n_windows=len(c["windows"]),
                        net_in_span=c["net_in_span"], frac_proj_in_span=c["frac_of_proj_range_in_span"],
                        proj_steps=rd.steps[tsub], proj=(pr[tsub] - pr[0]) / max(np.abs(pr - pr[0]).max(), 1e-30))
        lo_c, hi_c = max(lo, rd.steps[1]), min(hi, rd.steps[-1])
        rc, a, b = read_component(G[j], cx, rd, lo_c, hi_c)
        cc, rows = cross_check(rd, cx, bases, dirs, a, b, lo_c, hi_c, thr_abs)
        comps.append(dict(id=f"{'S' if j < Kuse else 'W'}{j if j < Kuse else j - Kuse}", **meta, **rc, cross=cc,
                          byte_segments=[f"{kstep(q['step_lo'])}-{kstep(q['step_hi'])} {q['label'][:40]}" for q in qsegs
                                         if q["step_lo"] < hi_c and q["step_hi"] > lo_c][:4]))
        allrows.append(rows)
        g = Gw[j].reshape(-1)
        store.append(dict(kind=meta["kind"], id=comps[-1]["id"], t=meta.get("mid", np.sqrt(lo * hi)), g=g / (np.linalg.norm(g) + 1e-30), a=a))
    R["components"] = comps
    R["component_types"] = {k: [c["id"] for c in comps if c["cross"]["type"] == k] for k in ("rank increment", "mixed", "inside fixed ranks")}
    rev = []
    for d in dirs[:40]:
        best = None
        for j, rows in enumerate(allrows):
            for r in rows:
                if r["id"] == d["id"] and (best is None or abs(r["corr"]) > abs(best[1])):
                    best = (comps[j]["id"], r["corr"])
        rev.append(dict(id=d["id"], step=d["step"], comp=None if best is None else best[0], corr=None if best is None else best[1]))
    R["increment_to_component"] = rev
    log(run, "components read")
    keep = dict(dirs=[{k: d[k] for k in ("id", "leg", "k", "step", "step_after", "score")} for d in dirs], store=store, **lcx)
    return R, keep


# ============================================================================================ 4. across eps
def cross_eps(ref, oth, Rref, Roth):
    from sklearn.metrics import adjusted_rand_score
    from scipy.stats import kendalltau, spearmanr
    er, eo = Rref["eps"], Roth["eps"]
    out = dict(pred_ratio=float(np.log(1 / eo) / np.log(1 / er)))
    for kind in ("sigmoid", "window"):
        A = [s for s in ref["store"] if s["kind"] == kind]
        B = [s for s in oth["store"] if s["kind"] == kind]
        if not A or not B:
            continue
        M = np.abs(np.array([[a["g"] @ b["g"] for b in B] for a in A]))
        Ma = np.abs(np.array([[np.corrcoef(a["a"], b["a"])[0, 1] for b in B] for a in A]))
        pairs = []
        for i in range(len(A)):
            j = int(M[i].argmax())
            pairs.append(dict(ref=A[i]["id"], other=B[j]["id"], cos=float(M[i, j]), loading_corr=float(Ma[i, j]),
                              t_ref=float(A[i]["t"]), t_other=float(B[j]["t"]), ratio=float(B[j]["t"] / A[i]["t"])))
        good = [p for p in pairs if p["cos"] >= 0.5]
        out[kind] = dict(pairs=pairs, n_ref=len(A), n_other=len(B), n_matched_cos05=len(good),
                         order_tau=float(kendalltau([p["t_ref"] for p in good], [p["t_other"] for p in good])[0]) if len(good) > 2 else None,
                         ratio_median=float(np.median([p["ratio"] for p in good])) if good else None)
    out["loss_clusters_ari"] = float(adjusted_rand_score(ref["lab"], oth["lab"]))
    m = (ref["lab2"] >= 0) & (oth["lab2"] >= 0)
    out["resid_clusters_ari"] = float(adjusted_rand_score(ref["lab2"][m], oth["lab2"][m]))
    ok = np.isfinite(ref["t50"]) & np.isfinite(oth["t50"])
    out["context_t50"] = dict(n=int(ok.sum()), spearman=float(spearmanr(ref["t50"][ok], oth["t50"][ok])[0]),
                              ratio_median=float(10 ** np.median(oth["t50"][ok] - ref["t50"][ok])))
    ok = np.isfinite(ref["shift"]) & np.isfinite(oth["shift"])
    out["context_shift_corr"] = float(np.corrcoef(ref["shift"][ok], oth["shift"][ok])[0, 1])
    out["context_harm_corr"] = float(np.corrcoef(ref["harm"], oth["harm"])[0, 1])
    dr = {d["id"]: d for d in ref["dirs"]}
    first_ids = [x["id"] for x in ref["dirs"][:40]]
    rows = []
    for d in oth["dirs"]:
        if d["id"] in dr:
            r = dr[d["id"]]
            rows.append(dict(id=d["id"], corr=float(abs(np.corrcoef(r["score"], d["score"])[0, 1])), ratio=float(d["step"] / r["step"])))
    first = [r for r in rows if r["id"] in first_ids]
    # best match among the other run's first 60 directions (index may shift by a few within a leg)
    oth_by_leg = {}
    for d in oth["dirs"][:60]:
        oth_by_leg.setdefault(d["leg"], []).append(d)
    bm = []
    for d in ref["dirs"][:40]:
        cands = oth_by_leg.get(d["leg"], [])
        if cands:
            cs = [abs(np.corrcoef(d["score"], c["score"])[0, 1]) for c in cands]
            j = int(np.argmax(cs))
            bm.append((d["id"], cands[j]["id"], round(float(cs[j]), 2)))
    out["increments"] = dict(n=len(rows), median_abs_score_corr_first40=float(np.median([r["corr"] for r in first])),
                             frac_corr05_first40=float(np.mean([r["corr"] >= 0.5 for r in first])),
                             median_time_ratio_first40=float(np.median([r["ratio"] for r in first])),
                             same_id=[(r["id"], round(r["corr"], 2)) for r in first],
                             best_match_same_leg=bm,
                             frac_best_match_corr05=float(np.mean([x[2] >= 0.5 for x in bm])),
                             frac_best_match_same_k=float(np.mean([x[0] == x[1] for x in bm])))
    return out


def analyse_all(runs):
    cx = Ctx()
    thr_abs = json.load(open(os.path.join(HERE, "data", "quanta.json")))["abs_thr"]
    runs = sorted(runs, key=lambda r: -json.load(open(os.path.join(RESULTS, r, "run_cfg.json")))["init_scale"])
    res, keep = {}, {}
    ctxinfo = dict(n=N_CTX, len=CTX_LEN, seed=CTX_SEED, position="last only (state after 16 bytes -> byte 17)",
                   metric="Fisher at the trajectory-averaged model probabilities (per context); robustness: unigram-weighted, uniform")
    for run in runs:
        res[run], keep[run] = analyse_run(run, cx, thr_abs)
        json.dump(r4(dict(contexts=ctxinfo, runs=res)), open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
    ce = {}
    for run in runs[1:]:
        ce[f"{res[runs[0]]['eps']}->{res[run]['eps']}"] = cross_eps(keep[runs[0]], keep[run], res[runs[0]], res[run])
    if len(runs) > 2:
        ce[f"{res[runs[1]]['eps']}->{res[runs[2]]['eps']}"] = cross_eps(keep[runs[1]], keep[runs[2]], res[runs[1]], res[runs[2]])
    out = dict(contexts=ctxinfo, cross_eps=ce, runs=res)
    try:
        nts = notes(out)
    except Exception as e:  # never lose the analysis to a note-formatting bug
        nts = [f"notes failed: {e!r}"]
    out = dict(_notes=nts, **out)
    json.dump(r4(out), open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
    log("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


def notes(out):
    N = []
    k = lambda x: "NA" if x is None else kstep(x)
    f2 = lambda x: "NA" if x is None else f"{x:.2f}"
    for run, R in out["runs"].items():
        e = R["eps"]
        sf = R["sigmoid_fit"]
        tp = R["trajectory_pca"]
        W = R["windows"]
        early = [w["dom"] for w in W if w["step"] <= 2 * R["first_drop_step"]]
        late = [w["dom"] for w in W if w["step"] >= 100000]
        N.append(f"[eps={e}] function trajectory (N={N_CTX} contexts x 73 bytes, Fisher metric): first loss drop at {k(R['first_drop_step'])}; "
                 f"K=1/2/6 logistic-in-log-t directions explain {f2(sf['explained'][0])}/{f2(sf['explained'][1])}/{f2(sf['explained'][5])} of "
                 f"f_t-f_0 (PCA bound with free time courses {f2(sf['pca_bound'][0])}/{f2(sf['pca_bound'][1])}/{f2(sf['pca_bound'][5])}; unigram metric "
                 f"{f2(sf['explained_unigram_metric'][5])}, uniform {f2(sf['explained_uniform_metric'][5])} at K=6): a few sigmoidal directions do explain the "
                 f"(early-dominated) trajectory; window PC1 dominance median {f2(np.median(early))} up to 2x first drop vs {f2(np.median(late))} after 100k; "
                 f"late (>30k) motion PC1 {f2(tp['late_after_30k']['pca_cum5'][0])}, participation {f2(tp['late_after_30k']['participation'])}.")
        cs = R["card_stability"]
        heads = [c for c in R["cards"] if c["id"] in ("A_in:1", "A_out:1", "B:2", "B:3", "B:4", "B:5", "A_out:3", "A_in:3")]
        N.append(f"[eps={e}] parameter cards (first 40 'abs' increments): new singular vectors are interpretable but not stable: |cos| with the "
                 f"vector at the increment {f2(cs['cos_at_incr']['median'])}, at 2t {f2(cs['cos_2t']['median'])}, at the end (tracked) "
                 f"{f2(cs['cos_end']['median'])}; byte-leg score corr with end {f2(cs.get('byte_corr_end', {}).get('median'))}. Examples: "
                 + " | ".join(f"{c['id']}@{k(c['step'])}: {c['desc'].split('; reads')[0][:110]}" for c in heads[:6]) + ".")
        comps = R["components"]
        ear = [c for c in comps if c["kind"] == "window"][:6]
        N.append(f"[eps={e}] function components (windowed PC1, tracked by overlap>0.8): "
                 + " | ".join(f"{c['id']} {k(c['lo'])}-{k(c['hi'])} dom {f2(c['dom'])} [{c['cross']['type']}; r2_new {f2(c['cross']['r2_new'])}] "
                              f"{c['desc'].split(';')[0][:70]}; top {c['top'][0]}" for c in ear) + ".")
        ty = R["component_types"]
        rv = R["increment_to_component"]
        nal = sum(1 for r in rv if r["corr"] is not None and abs(r["corr"]) >= 0.4)
        late_w = [c for c in comps if c["kind"] == "window" and c["lo"] >= 60000]
        N.append(f"[eps={e}] cross-check: components typed rank-increment {len(ty['rank increment'])}, mixed {len(ty['mixed'])}, inside fixed ranks "
                 f"{len(ty['inside fixed ranks'])}; {nal}/40 first increments have |corr|>=0.4 between their state/byte score and a "
                 f"time-overlapping component's per-context loading; late windows (>=60k, n={len(late_w)}) have median r2_new "
                 f"{f2(np.median([c['cross']['r2_new'] for c in late_w]) if late_w else None)} and median loss change "
                 f"{f2(np.median([c['dbits_span_all'] for c in late_w]) if late_w else None)} bits (margin growth on long-word completions, not new ranks).")
        lc = R["loss_curves"]
        raw, rs = lc["raw"], lc["resid"]
        hr = raw["harm_recover"]
        sh = rs["onset_shift"]
        N.append(f"[eps={e}] loss-curve clusters: k={raw['k']} (silhouette); harm-then-recover contexts (>0.5 bits worse before >0.5 bits better) "
                 f"{100 * hr['frac']:.0f}%, harm peak {k(hr['t_peak_harm_median'])}, t50 {k(hr['t50_median'])}; onset shift vs byte-mates sd "
                 f"{f2(sh['sd_dex'])} dex, best predicted by the (last byte -> next byte) transition eta2 {f2(sh['desc']['eta2'].get('trans'))} "
                 f"(trigram {f2(sh['desc']['eta2'].get('trans2'))}, context bigram {f2(sh['desc']['eta2'].get('bigram'))}): transitions are learned as units.")
        dg = R["discovered_groups"]
        N.append(f"[eps={e}] context groups pointed to by the readings (shift = t50 minus byte-mates' t50, dex): "
                 + "; ".join(f"{nm.split(' (')[0]} n={v['n']} shift {f2(v['shift_dex_median'])} t50 {k(v['t50_median'])}" for nm, v in dg.items()) + ".")
    for key, c in out["cross_eps"].items():
        si, wi, inc = c.get("sigmoid", {}), c.get("window", {}), c["increments"]
        top3 = ", ".join(f"{p['ref']}->{p['other']} cos {f2(p['cos'])} x{f2(p['ratio'])}" for p in si.get("pairs", [])[:3])
        N.append(f"[eps {key}] function quanta replicate (same contexts, direct cosines): sigmoid {top3} (pred x{f2(c['pred_ratio'])}); later sigmoids "
                 f"cos {', '.join(f2(p['cos']) for p in si.get('pairs', [])[3:])}; windows matched (cos>=0.5) {wi.get('n_matched_cos05')}/{wi.get('n_ref')}, "
                 f"order tau {f2(wi.get('order_tau'))}, median time ratio {f2(wi.get('ratio_median'))}.")
        N.append(f"[eps {key}] per-context timing replicates: t50 Spearman {f2(c['context_t50']['spearman'])} (ratio {f2(c['context_t50']['ratio_median'])}), "
                 f"onset shift vs byte-mates corr {f2(c['context_shift_corr'])}, harm corr {f2(c['context_harm_corr'])}, loss-cluster ARI "
                 f"{f2(c['loss_clusters_ari'])}, residual-cluster ARI {f2(c['resid_clusters_ari'])}; increment directions (same leg,k) context-score |corr| median "
                 f"{f2(inc['median_abs_score_corr_first40'])} (first 40; {100 * inc['frac_corr05_first40']:.0f}% >= 0.5; best same-leg match >= 0.5 for "
                 f"{100 * inc['frac_best_match_corr05']:.0f}%), time ratio {f2(inc['median_time_ratio_first40'])}.")
    return N


if __name__ == "__main__":
    cmd = sys.argv[1]
    runs = sys.argv[2:] or [r for r in RUNS if os.path.exists(os.path.join(DYN, f"{r}.json"))]
    if cmd == "eval":
        eval_runs(runs)
    elif cmd == "analyse":
        analyse_all(runs)
