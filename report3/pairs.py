"""A3 dead-simple causal test (report 3): does making information across a space useful prevent the chain from learning to forget
at spaces? Word-pair corpora "w1 w2\\n" (data/corpora/pairs_*.npz, corpora.py), chi=64 chain, small balanced init, report-2 SGD
recipe (jobs.py g_A3_pairs), runs r3_a3_pairs_{indep0,indep,rep50,rep100}_s{0,1,2}.

python report3/pairs.py oracle                    exact per-position entropies of w2 bytes from the generative process
python report3/pairs.py measure [run ...] [--workers N]   per-checkpoint measurements (CPU, single-threaded workers; resumable)
python report3/pairs.py assemble                  -> report3/data/pairs.json
python report3/pairs.py all [--workers N]

Eval set (per corpus, fixed): NL val lines; window = the 16 bytes ending with the line's newline (the line plus the tail of the
previous line, from h0: exactly a training window that happens to end at a newline). Variants: w1 replaced by the w1 of another
eval line of the same length ("swapL": kills identity, keeps length) or of any length ("swapA": kills identity and length).
Per checkpoint:
  bits    : -log2 p of each target, by role: w1[k] (k>=1), space, w2[k] (k = 0..6), newline after w2; true / swapL / swapA.
            copy_bits = sum over the w2 targets (letters + newline) of bits(swap) - bits(true), per line: cross-space information
            the model USES (swapL: identity beyond length; swapA: identity + length).
  probes  : linear softmax probes (interp_chain.fit_softmax, fit on 2/3 of the lines, eval on the rest) of w1's first byte, last
            byte, length and identity (top-32 words; lines with other w1 dropped) from the normalised state after: last byte of
            w1 (end1), the space (sp), w2[0], w2[1], the newline (nl). Information = prior CE - probe CE (bits).
            In rep100 any probe from w2 positions is confounded (w2 = w1): only end1 -> sp is a memory test there.
  subspace: w1-identity scatter of the normalised states (words with >= 20 eval lines): eta2 = tr Sb / tr St, between-class
            variance tr Sb, participation ratio and 90%-dimension of Sb's spectrum, and the share of Sb(sp) inside the top
            between-class subspace of end1 (persistence of the same directions across the space).
  maps    : SVs of the unit-leaf transfer matrices M_space, M_newline and the mean over letters (participation ratio, top SV ratio).
Assemble also reads report3/data/dyn/<run>.json (reset_space, step factors, lag info, Tucker spectra; rank counts with quanta.py's
'abs' rule: s > 1.5 e0, e0 = step-0 SV at index n // 10, averaged over the 12 runs) and results/<run>/result.json (train-loss
curve every 50 steps: copy gain in the training loss = paired (same seed) loss difference to pairs_indep0).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
DYN = os.path.join(HERE, "data", "dyn")
CACHE = os.path.join(HERE, "data", "_dyn", "pairs")
OUT = os.path.join(HERE, "data", "pairs.json")
RESULTS = os.path.join(ROOT, "results")
CONDS = ("indep0", "indep", "rep50", "rep100")
SEEDS = (0, 1, 2)
RUNS = [f"r3_a3_pairs_{c}_s{s}" for c in CONDS for s in SEEDS]
LN2 = np.log(2.0)
NL_EVAL = 9000
WIN = 16
POS = ("end1", "sp", "w2_0", "w2_1", "nl")
TARGETS = ("first", "last", "len", "ident")
TOPW = 32
MIN_CLASS = 20
LEGS = ("A_in", "A_leg", "A_out", "emb_c", "B")
CPU_ENV = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
VOCAB = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
SP, NLB = VOCAB.index(" "), VOCAB.index("\n")


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.4g}")
    return x


def corpus_arr(corpus, split):
    return np.load(os.path.join(ROOT, "data", "corpora", f"pairs_{corpus}.npz"))[split]


def split_lines(a, max_lines=None):
    """byte array -> list of (start, w1 tuple, w2 tuple) for complete lines 'w1 w2\\n' (the first partial line is dropped)."""
    nl = np.flatnonzero(a == NLB)
    if max_lines:
        nl = nl[: max_lines + 1]
    out = []
    for i in range(len(nl) - 1):
        s, e = nl[i] + 1, nl[i + 1]
        seg = a[s:e]
        sp = np.flatnonzero(seg == SP)
        if len(sp) != 1:
            continue
        out.append((int(s), tuple(int(x) for x in seg[: sp[0]]), tuple(int(x) for x in seg[sp[0] + 1:])))
    return out


# ============================================================================================ oracle
def cond_entropy_by_pos(dist):
    """dist: {word tuple: prob}; returns per position k (0..7) [H(X_k | X_<k) * P(len >= k), P(reach k)] where X_len = newline."""
    H = np.zeros(8)
    groups = {}
    for w, p in dist.items():
        s = w + (NLB,)
        for k in range(len(s)):
            groups.setdefault((k, s[:k]), {}).setdefault(s[k], 0.0)
            groups[(k, s[:k])][s[k]] += p
    for (k, _), nxt in groups.items():
        q = np.array(list(nxt.values()))
        tot = q.sum()
        H[k] += -(q * np.log2(q / tot)).sum()
    return H


def oracle():
    """Exact per-position entropies of w2's bytes (letters and the newline) under each corpus' generative process, with the word
    distribution p(w) estimated from 2M train lines of pairs_indep0 (w1 marginal; all corpora share it)."""
    fn = os.path.join(CACHE, "oracle.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    os.makedirs(CACHE, exist_ok=True)
    a = corpus_arr("indep0", "train")[:25_000_000]
    lines = split_lines(a)
    cnt = {}
    for _, w1, w2 in lines:
        cnt[w1] = cnt.get(w1, 0) + 1
    N = sum(cnt.values())
    p = {w: c / N for w, c in cnt.items()}
    byL = {}
    for w, q in p.items():
        byL.setdefault(len(w), {})[w] = q
    pL = {L: sum(d.values()) for L, d in byL.items()}
    condL = {L: {w: q / pL[L] for w, q in d.items()} for L, d in byL.items()}
    H_marg = cond_entropy_by_pos(p)                                        # no cross-space information (indep0 truth)
    H_len = sum(pL[L] * cond_entropy_by_pos(condL[L]) for L in condL)      # w1 tells len(w2) only (indep truth)
    # rep50: given w1, w2 = w1 w.p. 1/2, else ~ p(. | len(w1)) (corpora.py: "as pairs_indep, but with prob 0.5 w2 = w1")
    H_r50 = np.zeros(8)
    for w1, q1 in p.items():
        d = {w: 0.5 * q for w, q in condL[len(w1)].items()}
        d[w1] = d.get(w1, 0.0) + 0.5
        H_r50 += q1 * cond_entropy_by_pos(d)
    Hw = -sum(q * np.log2(q) for q in p.values())
    reach = np.array([sum(q for w, q in p.items() if len(w) >= k) for k in range(8)])
    res = dict(n_lines=len(lines), n_words=len(p), H_word_bits=Hw, H_len_bits=-sum(q * np.log2(q) for q in pL.values()),
               reach=reach, per_pos={"indep0": H_marg, "indep": H_len, "rep50": H_r50, "rep100": np.zeros(8)},
               note="per_pos[k] = sum over prefixes of P(prefix) H(w2[k] | prefix, w1-information of the corpus); k = len(w2) is "
                    "the newline; sum over k = H(w2 | what the corpus lets w1 tell). Line-level copy ceiling = H_marg.sum() - "
                    "per_pos[c].sum() = I(w1; w2).")
    res["copy_ceiling_bits"] = {c: float(H_marg.sum() - res["per_pos"][c].sum()) for c in CONDS}
    res = r4(res)
    json.dump(res, open(fn, "w"))
    return res


# ============================================================================================ eval set
class EvalSet:
    def __init__(self, corpus):
        val = corpus_arr(corpus, "val")
        lines = [l for l in split_lines(val, 400_000) if l[0] >= WIN]
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(lines), NL_EVAL, replace=False))
        self.lines = [lines[i] for i in idx]
        self.w1 = [l[1] for l in self.lines]
        self.w2 = [l[2] for l in self.lines]
        l1 = np.array([len(w) for w in self.w1])
        n = len(self.lines)
        # swaps
        permA = rng.permutation(n)
        permL = np.arange(n)
        for L in np.unique(l1):
            ii = np.flatnonzero(l1 == L)
            permL[ii] = ii[rng.permutation(len(ii))]
        self.X, self.meta = {}, {}
        for name, perm in (("true", np.arange(n)), ("swapL", permL), ("swapA", permA)):
            X = np.zeros((n, WIN), np.int32)
            m = np.zeros((n, 3), np.int32)  # off (line start), l1, l2
            for b, (s, w1, w2) in enumerate(self.lines):
                w1v = self.w1[perm[b]]
                line = list(w1v) + [SP] + list(w2) + [NLB]
                full = list(val[s - WIN:s]) + line
                X[b] = full[-WIN:]
                m[b] = (WIN - len(line), len(w1v), len(w2))
            self.X[name], self.meta[name] = X, m
        self.fit = np.arange(n) < int(n * 2 / 3)
        # probe labels (true w1)
        self.first = np.array([w[0] for w in self.w1])
        self.last = np.array([w[-1] for w in self.w1])
        self.len = l1
        cnt = {}
        for w in self.w1:
            cnt[w] = cnt.get(w, 0) + 1
        order = sorted(cnt, key=lambda w: -cnt[w])
        top = {w: i for i, w in enumerate(order[:TOPW])}
        self.ident = np.array([top.get(w, -1) for w in self.w1])
        self.cls_words = [w for w in order if cnt[w] >= MIN_CLASS]
        cw = {w: i for i, w in enumerate(self.cls_words)}
        self.cls = np.array([cw.get(w, -1) for w in self.w1])
        self.top_words = ["".join(VOCAB[x] for x in w) for w in order[:TOPW]]


def gather_bits(Z, X, meta):
    """Z [N, 16, V] logits after each prefix; returns dict role -> per-line bits arrays (nan where absent)."""
    from structure_chain_behaviour import log_softmax
    lp = log_softmax(Z)
    n = len(X)
    off, l1, l2 = meta[:, 0], meta[:, 1], meta[:, 2]
    bits = np.full((n, WIN), np.nan)
    tgt = X[:, 1:]
    bits[:, 1:] = -np.take_along_axis(lp[:, :-1], tgt[..., None], -1)[..., 0] / LN2
    out = {}
    r = np.arange(n)
    out["space"] = bits[r, off + l1]
    for k in range(8):
        t = off + l1 + 1 + k
        ok = k <= l2
        v = np.full(n, np.nan)
        v[ok] = bits[r[ok], t[ok]]
        out[f"w2_{k}"] = v  # k == l2 is the newline
    out["w2_nl"] = bits[r, off + l1 + 1 + l2]
    out["w2_letters"] = np.array([np.nansum(bits[b, off[b] + l1[b] + 1: off[b] + l1[b] + 1 + l2[b]]) for b in range(n)])
    out["w2_line"] = out["w2_letters"] + out["w2_nl"]
    for k in range(1, 7):
        t = off + k
        ok = (k < l1) & (t >= 1)
        v = np.full(n, np.nan)
        v[ok] = bits[r[ok], t[ok]]
        out[f"w1_{k}"] = v
    return out


def state_at(H, meta, pos):
    off, l1 = meta[:, 0], meta[:, 1]
    t = {"end1": off + l1 - 1, "sp": off + l1, "w2_0": off + l1 + 1, "w2_1": off + l1 + 2, "nl": np.full(len(off), WIN - 1)}[pos]
    ok = t >= 0
    if pos == "w2_1":
        ok &= meta[:, 2] >= 2
    if pos == "end1":
        ok &= t >= 0
    return H[np.arange(len(H)), np.maximum(t, 0)], ok


def scatter_stats(Hs, cls, ok):
    m = ok & (cls >= 0)
    X, y = Hs[m], cls[m]
    cc = np.bincount(y)
    keep = cc[y] >= 5
    X, y = X[keep], np.unique(y[keep], return_inverse=True)[1]
    mu = X.mean(0)
    Xc = X - mu
    St = Xc.T @ Xc / len(X)
    K = y.max() + 1
    Mu = np.stack([Xc[y == c].mean(0) for c in range(K)])
    w = np.bincount(y, minlength=K) / len(y)
    Sb = (Mu * w[:, None]).T @ Mu
    ev, U = np.linalg.eigh(Sb)
    ev, U = ev[::-1], U[:, ::-1]
    ev = np.maximum(ev, 0)
    pr = ev.sum() ** 2 / (ev ** 2).sum()
    d90 = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
    return dict(eta2=float(np.trace(Sb) / np.trace(St)), trSb=float(np.trace(Sb)), trSt=float(np.trace(St)), pr=float(pr),
                d90=d90, ev_top=ev[:8] / ev.sum()), U, Sb


def map_stats(ch):
    letters = [i for i, c in enumerate(VOCAB) if c.isalpha() and c.isascii() and c.islower()]
    out = {}
    for name, xs in (("space", [SP]), ("newline", [NLB]), ("letters", letters)):
        M = ch.Mx(xs)
        s = np.array([np.linalg.svd(m, compute_uv=False) for m in M]).mean(0)
        out[name] = dict(pr=float(s.sum() ** 2 / (s ** 2).sum()), s1_over_s2=float(s[0] / s[1]), top=s[:6],
                         s_rel10=float(s[9] / s[0]), s_rel20=float(s[19] / s[0]))
    return out


# ============================================================================================ per-checkpoint measurement
def measure_ckpt(p, ev):
    import structure_chain_behaviour as SB
    import interp_chain as IC
    ch = SB.Chain(p)
    res = {"bits": {}, "probe": {}, "scatter": {}}
    Hs = {}
    for v in ("true", "swapL", "swapA"):
        H, _, Z = ch.run(ev.X[v])
        b = gather_bits(Z, ev.X[v], ev.meta[v])
        res["bits"][v] = {k: float(np.nanmean(a)) for k, a in b.items()}
        if v == "true":
            Hs = H
            btrue = b
            # per-w1-length and per-w2-length line bits for diagnostics
        else:
            d = b["w2_line"] - btrue["w2_line"]
            res["bits"][f"copy_{v}"] = float(np.mean(d))
            res["bits"][f"copy_{v}_first"] = float(np.mean(b["w2_0"] - btrue["w2_0"]))
            res["bits"][f"copy_{v}_nl"] = float(np.mean(b["w2_nl"] - btrue["w2_nl"]))
    meta = ev.meta["true"]
    labels = {"first": ev.first, "last": ev.last, "len": ev.len, "ident": ev.ident}
    U_end1 = None
    for pos in POS:
        S, ok = state_at(Hs, meta, pos)
        res["probe"][pos] = {}
        for tname in TARGETS:
            y = labels[tname]
            m = ok & (y >= 0)
            uniq, yy = np.unique(y[m], return_inverse=True)
            fitm, evm = ev.fit[m], ~ev.fit[m]
            Sm = S[m]
            r = IC.fit_softmax(Sm[fitm], yy[fitm], Sm[evm], yy[evm], len(uniq), lams=(1e-3,), maxit=300)
            res["probe"][pos][tname] = dict(info=r["info_bits"], prior=r["ce_prior_bits"], acc=r["acc"])
        st, U, Sb = scatter_stats(S, ev.cls, ok)
        if pos == "end1":
            U_end1 = U[:, :max(1, min(st["d90"], 12))]
        st["share_in_end1_subspace"] = float(np.trace(U_end1.T @ Sb @ U_end1) / np.trace(Sb))
        res["scatter"][pos] = st
    res["maps"] = map_stats(ch)
    return res


def measure_run(run):
    import dyn_measure as DM
    cfg = DM.run_cfg(run)
    corpus = cfg["corpus"].replace("pairs_", "")
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"{run}.json")
    done = json.load(open(fn)) if os.path.exists(fn) else {}
    ev = EvalSet(corpus)
    steps = DM.ckpt_list(run)
    t0 = time.time()
    for st in steps:
        if str(st) in done:
            continue
        p = DM.load_params(run, st, cfg)
        done[str(st)] = r4(measure_ckpt(p, ev))
        tmp = fn + ".tmp"
        json.dump(done, open(tmp, "w"))
        os.replace(tmp, fn)
        print(f"{time.strftime('%T')} {run} step {st} ({time.time() - t0:.0f} s)", flush=True)
    return run


def parity_run(run):
    """Per checkpoint: "which word am I in" (w1 vs w2) linear probe from the states after the letters of the current line
    (lines whose window starts before the line, so the previous newline was seen), and the readout contrast
    |B[:, space] - B[:, newline]| / mean centred column norm. In indep0 this bit is the ONLY information the chain must carry
    across a space (space vs newline after a word)."""
    import dyn_measure as DM
    import structure_chain_behaviour as SB
    import interp_chain as IC
    cfg = DM.run_cfg(run)
    ev = EvalSet(cfg["corpus"].replace("pairs_", ""))
    fn = os.path.join(CACHE, f"{run}_parity.json")
    done = json.load(open(fn)) if os.path.exists(fn) else {}
    X, meta = ev.X["true"], ev.meta["true"]
    rows, lab, fitm = [], [], []
    for b in range(len(X)):
        off, l1, l2 = meta[b]
        if off < 1:
            continue
        for t in range(off, off + l1):
            rows.append((b, t)); lab.append(0); fitm.append(ev.fit[b])
        for t in range(off + l1 + 1, off + l1 + 1 + l2):
            rows.append((b, t)); lab.append(1); fitm.append(ev.fit[b])
    rows, lab, fitm = np.array(rows), np.array(lab), np.array(fitm)
    rng = np.random.default_rng(3)
    fi = rng.choice(np.flatnonzero(fitm), 8000, replace=False)
    ei = rng.choice(np.flatnonzero(~fitm), 4000, replace=False)
    for st in DM.ckpt_list(run):
        if str(st) in done:
            continue
        p = DM.load_params(run, st, cfg)
        ch = SB.Chain(p)
        H, _, _ = ch.run(X)
        S = H[rows[:, 0], rows[:, 1]]
        r = IC.fit_softmax(S[fi], lab[fi], S[ei], lab[ei], 2, lams=(1e-3,), maxit=300)
        Bc = p["B"] - p["B"].mean(1, keepdims=True)
        con = float(np.linalg.norm(Bc[:, SP] - Bc[:, NLB]) / np.linalg.norm(Bc, axis=0).mean())
        done[str(st)] = r4(dict(info=r["info_bits"], acc=r["acc"], prior=r["ce_prior_bits"], B_sp_nl=con))
        json.dump(done, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
    print(run, "parity done", flush=True)
    return run


def copy_items(ev, rng, n=3000):
    """Copy probes: (kind, w1, w2_target) lines; contexts are the previous-line tails of eval lines.
    words_hi / words_lo: in-vocabulary w1 from the top / bottom frequency third of the eval set (w2 = w1);
    typo: an in-vocabulary word (len >= 3) with one interior letter replaced by a random other letter (target = the typo'd string,
          i.e. literal copy; 'orig' records the letter the word would have had);
    rand: uniformly random lowercase strings of length 3..6 (letters drawn from the letter unigram)."""
    letters = [i for i, c in enumerate(VOCAB) if c.isalpha() and c.isascii() and c.islower()]
    words = list(ev.w1)
    cnt = {}
    for w in words:
        cnt[w] = cnt.get(w, 0) + 1
    order = sorted(cnt, key=lambda w: -cnt[w])
    cum = np.cumsum([cnt[w] for w in order]) / len(words)
    hi = [w for w, c in zip(order, cum) if c <= 1 / 3]
    lo = [w for w, c in zip(order, cum) if c > 2 / 3]
    lf = np.array([np.sum([w.count(x) for w in words]) for x in letters], float)
    lf /= lf.sum()
    items = []
    for _ in range(n):
        items.append(("words_hi", hi[rng.integers(len(hi))], None))
        items.append(("words_lo", lo[rng.integers(len(lo))], None))
        w = [x for x in words[rng.integers(len(words))]]
        while len(w) < 3:
            w = [x for x in words[rng.integers(len(words))]]
        j = int(rng.integers(1, len(w) - 1))
        orig = w[j]
        w[j] = int(rng.choice([x for x in letters if x != orig]))
        items.append(("typo", tuple(w), (j, orig)))
        L = int(rng.integers(3, 7))
        items.append(("rand", tuple(int(x) for x in rng.choice(letters, L, p=lf)), None))
    return items


def copytest_run(run):
    """Per checkpoint (rep runs): bits and top-1 accuracy of the literal copy w2 = w1 for in-vocabulary words (frequent / rare),
    one-letter typos of words (and whether the model predicts the typo'd or the original letter at the typo position) and
    random letter strings. A lookup over the trained vocabulary copies words but autocorrects typos and fails on random strings;
    an algorithmic copy (letters stored and replayed) copies all three."""
    import dyn_measure as DM
    import structure_chain_behaviour as SB
    cfg = DM.run_cfg(run)
    ev = EvalSet(cfg["corpus"].replace("pairs_", ""))
    rng = np.random.default_rng(17)
    items = copy_items(ev, rng)
    val = corpus_arr(cfg["corpus"].replace("pairs_", ""), "val")
    X = np.zeros((len(items), WIN), np.int32)
    meta = np.zeros((len(items), 3), np.int32)
    for b, (kind, w, _) in enumerate(items):
        s = ev.lines[b % len(ev.lines)][0]
        line = list(w) + [SP] + list(w) + [NLB]
        full = list(val[s - WIN:s]) + line
        X[b] = full[-WIN:]
        meta[b] = (WIN - len(line), len(w), len(w))
    kinds = np.array([it[0] for it in items])
    fn = os.path.join(CACHE, f"{run}_copytest.json")
    done = json.load(open(fn)) if os.path.exists(fn) else {}
    from structure_chain_behaviour import log_softmax
    for st in DM.ckpt_list(run):
        if str(st) in done:
            continue
        p = DM.load_params(run, st, cfg)
        ch = SB.Chain(p)
        _, _, Z = ch.run(X)
        lp = log_softmax(Z)
        res = {}
        bits = {k: [] for k in ("words_hi", "words_lo", "typo", "rand")}
        acc = {k: [] for k in bits}
        accpos = {k: np.zeros((7, 2)) for k in bits}
        typo = dict(p_typo=[], p_orig=[], top_typo=[], top_orig=[])
        for b, (kind, w, extra) in enumerate(items):
            off, l1, _ = meta[b]
            bl, ok = 0.0, True
            for k in range(l1):
                t = off + l1 + 1 + k          # target position of w2[k]
                pr_ = lp[b, t - 1]
                bl += -pr_[X[b, t]] / LN2
                hit = int(np.argmax(pr_) == X[b, t])
                ok &= bool(hit)
                accpos[kind][k] += (hit, 1)
                if kind == "typo" and k == extra[0]:
                    typo["p_typo"].append(np.exp(pr_[X[b, t]]))
                    typo["p_orig"].append(np.exp(pr_[extra[1]]))
                    typo["top_typo"].append(hit)
                    typo["top_orig"].append(int(np.argmax(pr_) == extra[1]))
            bits[kind].append(bl / l1)
            acc[kind].append(ok)
        for k in bits:
            res[k] = dict(bits_per_letter=float(np.mean(bits[k])), word_acc=float(np.mean(acc[k])),
                          letter_acc_by_pos=(accpos[k][:, 0] / np.maximum(accpos[k][:, 1], 1)).tolist())
        res["typo_at_pos"] = {k: float(np.mean(v)) for k, v in typo.items()}
        done[str(st)] = r4(res)
        json.dump(done, open(fn + ".tmp", "w"))
        os.replace(fn + ".tmp", fn)
    print(run, "copytest done", flush=True)
    return run


def _cworker(run):
    os.chdir(ROOT)
    return copytest_run(run)


def _pworker(run):
    os.chdir(ROOT)
    return parity_run(run)


def _worker(run):
    os.chdir(ROOT)
    return measure_run(run)


def measure_all(runs, workers):
    for k, v in CPU_ENV.items():
        os.environ[k] = v
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_worker, runs):
            print("done", r, flush=True)


# ============================================================================================ assemble
def logt_cross(steps, y, frac, y0=None, y1=None):
    """First step (log-interpolated) at which y crosses y0 + frac (y1 - y0) (rising)."""
    steps, y = np.asarray(steps, float), np.asarray(y, float)
    y0 = y[0] if y0 is None else y0
    y1 = y[-1] if y1 is None else y1
    thr = y0 + frac * (y1 - y0)
    for i in range(1, len(y)):
        if (y[i] - thr) * np.sign(y1 - y0) >= 0:
            a, b = y[i - 1], y[i]
            f = 0 if b == a else (thr - a) / (b - a)
            la, lb = np.log(max(steps[i - 1], 1)), np.log(steps[i])
            return float(np.exp(la + f * (lb - la)))
    return None


def smooth_train(run, win=5):
    tl = np.array(json.load(open(os.path.join(RESULTS, run, "result.json")))["train_loss"])
    st, v = tl[:, 0], tl[:, 1] / LN2
    k = np.ones(win) / win
    vs = np.convolve(v, k, mode="same")
    return st[win:-win], vs[win:-win]


def rank_counts(d, thr):
    S = {l: np.array([np.asarray(s, float) for s in d["spec"]["sv"][l]]) for l in LEGS}
    return {l: (S[l] > thr[l]).sum(1) for l in LEGS}


def first_reach(steps, c, k):
    for i in range(len(c)):
        if all(c[j] >= k for j in range(i, min(i + 3, len(c)))):
            return int(steps[i])
    return None


def assemble():
    orc = oracle()
    dyn = {r: json.load(open(os.path.join(DYN, f"{r}.json"))) for r in RUNS}
    meas = {r: {int(k): v for k, v in json.load(open(os.path.join(CACHE, f"{r}.json"))).items()} for r in RUNS}
    steps = np.array(dyn[RUNS[0]]["steps"])
    # abs rank threshold per leg (quanta.py 'abs': 1.5 x e0, e0 = step-0 SV at n // 10; averaged over the 12 runs, all eps = 0.1)
    thr = {}
    for l in LEGS:
        e0 = [np.asarray(dyn[r]["spec"]["sv"][l][0], float) for r in RUNS]
        thr[l] = 1.5 * float(np.mean([s[len(s) // 10] for s in e0]))
    out = dict(runs=RUNS, steps=steps, oracle=orc, rank_thr=thr, per_run={}, by_cond={})
    for r in RUNS:
        d, m = dyn[r], meas[r]
        ms = sorted(m)
        assert ms == list(steps), (r, ms[:5])
        rc = rank_counts(d, thr)
        T = lambda f: [f(m[s]) for s in ms]
        pr = dict(
            bpb_t8=d["bpb_t8"], reset_space=d["reset_space"], reset_newline=d["reset_newline"],
            f_space=d["step_factor"]["space"], f_letter=d["step_factor"]["letter"], f_newline=d["step_factor"]["newline"],
            lag_info=d["lag_info"],
            ranks={l: rc[l] for l in LEGS},
            rank_first={l: {k: first_reach(steps, rc[l], k) for k in (1, 2, 3, 5, 10, 20)} for l in LEGS},
            w2_bits_true={f"w2_{k}": T(lambda x: x["bits"]["true"][f"w2_{k}"]) for k in range(8)},
            w2_line_true=T(lambda x: x["bits"]["true"]["w2_line"]),
            w2_line_swapA=T(lambda x: x["bits"]["swapA"]["w2_line"]),
            space_bits=T(lambda x: x["bits"]["true"]["space"]),
            nl_bits=T(lambda x: x["bits"]["true"]["w2_nl"]),
            copy_swapL=T(lambda x: x["bits"]["copy_swapL"]), copy_swapA=T(lambda x: x["bits"]["copy_swapA"]),
            copy_swapL_first=T(lambda x: x["bits"]["copy_swapL_first"]),
            copy_swapA_nl=T(lambda x: x["bits"]["copy_swapA_nl"]),
            probe={pos: {t: T(lambda x: x["probe"][pos][t]["info"]) for t in TARGETS} for pos in POS},
            probe_prior={t: m[ms[-1]]["probe"]["end1"][t]["prior"] for t in TARGETS},
            scatter={pos: {k: T(lambda x: x["scatter"][pos][k]) for k in ("eta2", "trSb", "pr", "d90", "share_in_end1_subspace")}
                     for pos in POS},
            maps={x: {k: T(lambda y: y["maps"][x][k]) for k in ("pr", "s1_over_s2", "s_rel10", "s_rel20")}
                  for x in ("space", "newline", "letters")},
        )
        par = {int(k): v for k, v in json.load(open(os.path.join(CACHE, f"{r}_parity.json"))).items()}
        pr["parity_info"] = [par[s_]["info"] for s_ in ms]
        pr["B_sp_nl"] = [par[s_]["B_sp_nl"] for s_ in ms]
        cfn = os.path.join(CACHE, f"{r}_copytest.json")
        if os.path.exists(cfn):
            ct = {int(k): v for k, v in json.load(open(cfn)).items()}
            pr["copytest"] = {k: {q: [ct[s_][k][q] for s_ in ms] for q in ("bits_per_letter", "word_acc")}
                              for k in ("words_hi", "words_lo", "typo", "rand")}
            pr["copytest"]["letter_acc_by_pos_final"] = {k: ct[ms[-1]][k]["letter_acc_by_pos"] for k in ("words_hi", "words_lo", "typo", "rand")}
            pr["copytest"]["typo_at_pos"] = {q: [ct[s_]["typo_at_pos"][q] for s_ in ms] for q in ("p_typo", "p_orig", "top_typo", "top_orig")}
        cond = r.split("_")[3]
        Hm = float(np.sum(orc["per_pos"]["indep0"]))
        pr["gain_vs_marginal"] = [Hm - v for v in pr["w2_line_true"]]       # bits/line below the no-cross-information entropy
        pr["gain_ceiling"] = orc["copy_ceiling_bits"][cond]
        # retention of w1 information across the space (probe info sp / end1; between-class variance ratio)
        pr["retain_ident"] = [a / b if b and b > 0.05 else None for a, b in zip(pr["probe"]["sp"]["ident"], pr["probe"]["end1"]["ident"])]
        pr["retain_first"] = [a / b if b and b > 0.05 else None for a, b in zip(pr["probe"]["sp"]["first"], pr["probe"]["end1"]["first"])]
        pr["retain_trSb"] = [a / b if b and b > 1e-6 else None for a, b in zip(pr["scatter"]["sp"]["trSb"], pr["scatter"]["end1"]["trSb"])]
        # timing (checkpoint grid, log-interpolated)
        tim = {}
        for key, y in (("bpb_drop", -np.asarray(d["bpb_t8"])), ("copy_swapL", pr["copy_swapL"]), ("copy_swapA", pr["copy_swapA"]),
                       ("ident_sp", pr["probe"]["sp"]["ident"]), ("ident_end1", pr["probe"]["end1"]["ident"]),
                       ("first_sp", pr["probe"]["sp"]["first"]), ("len_sp", pr["probe"]["sp"]["len"]),
                       ("parity", pr["parity_info"]), ("gain_vs_marginal", pr["gain_vs_marginal"]),
                       ("nl_bits_drop", -np.asarray(pr["nl_bits"])), ("space_bits_drop", -np.asarray(pr["space_bits"]))):
            y = np.asarray([np.nan if v is None else v for v in y], float)
            ymax = np.nanmax(y)
            tim[key] = {f"t{int(f * 100)}": logt_cross(steps, y, f, y0=y[0], y1=ymax) for f in (0.1, 0.5, 0.9)}
        rs = np.asarray([np.nan if v is None else v for v in d["reset_space"]], float)
        tim["reset_space_min"] = dict(step=int(steps[np.nanargmin(rs)]), value=float(np.nanmin(rs)))
        rs_late = np.where(steps >= 9150, rs, np.nan)
        tim["reset_space_min_after9150"] = dict(step=int(steps[np.nanargmin(rs_late)]), value=float(np.nanmin(rs_late)))
        # reset_space crossing levels after its post-escape minimum (when does forgetting at spaces form, if at all)
        i0 = int(np.nanargmin(rs_late))
        tim["reset_space_cross"] = {f"{lv:g}": next((int(steps[i]) for i in range(i0, len(rs)) if rs[i] >= lv), None)
                                    for lv in (0.0, 0.1, 0.2, 0.3)}
        def first_after(y, lv, below, after=4200):
            for i, (st_, v) in enumerate(zip(steps, y)):
                if st_ >= after and v is not None and ((v <= lv) if below else (v >= lv)):
                    return int(st_)
            return None
        tim["retain_trSb_below"] = {f"{lv:g}": first_after(pr["retain_trSb"], lv, True) for lv in (0.03, 0.01, 0.003, 0.001)}
        tim["retain_trSb_above"] = {f"{lv:g}": first_after(pr["retain_trSb"], lv, False) for lv in (0.3, 0.5, 0.9)}
        tim["Mspace_pr_below"] = {f"{lv:g}": first_after(pr["maps"]["space"]["pr"], lv, True) for lv in (15, 10, 5)}
        tim["Mspace_pr_above"] = {f"{lv:g}": first_after(pr["maps"]["space"]["pr"], lv, False) for lv in (30, 35, 40)}
        pr["timing"] = tim
        out["per_run"][r] = pr
    # train-loss copy gain at 50-step resolution: paired (same seed) difference to indep0
    tl = {}
    for c in CONDS:
        for s in SEEDS:
            r = f"r3_a3_pairs_{c}_s{s}"
            tl[r] = smooth_train(r, 9)
    out["trainloss_gain"] = {}
    for c in CONDS[1:]:
        for s in SEEDS:
            st, v = tl[f"r3_a3_pairs_{c}_s{s}"]
            _, v0 = tl[f"r3_a3_pairs_indep0_s{s}"]
            g = v0 - v
            gf = np.mean(g[-200:])
            # main drop of the indep0 run: first step where its smoothed loss falls 10% / 50% / 90% of the way to its final value
            def cross(y, f, rising):
                thr_ = y[0] + f * (np.mean(y[-200:]) - y[0])
                idx = np.flatnonzero((y >= thr_) if rising else (y <= thr_))
                return int(st[idx[0]]) if len(idx) else None
            out["trainloss_gain"][f"{c}_s{s}"] = dict(
                final_gain_bits=float(gf),
                t10=cross(g, 0.1, True), t25=cross(g, 0.25, True), t50=cross(g, 0.5, True), t90=cross(g, 0.9, True),
                indep0_drop_t10=cross(v0, 0.1, False), indep0_drop_t50=cross(v0, 0.5, False), indep0_drop_t90=cross(v0, 0.9, False),
                curve_steps=st[::20], curve_gain=g[::20])
    # per-condition summaries (mean +- sd over seeds) at the final checkpoint and selected steps
    for c in CONDS:
        rr = [f"r3_a3_pairs_{c}_s{s}" for s in SEEDS]
        P = [out["per_run"][r] for r in rr]

        def fin(f):
            v = np.array([f(p) for p in P], float)
            return [float(v.mean()), float(v.std())]
        out["by_cond"][c] = dict(
            final_bpb=fin(lambda p: p["bpb_t8"][-1]),
            final_reset_space=fin(lambda p: p["reset_space"][-1]),
            min_reset_space=fin(lambda p: np.nanmin([np.nan if v is None else v for v in p["reset_space"]])),
            final_reset_newline=fin(lambda p: p["reset_newline"][-1]),
            final_f_space_over_letter=fin(lambda p: p["f_space"][-1] / p["f_letter"][-1]),
            final_copy_swapL=fin(lambda p: p["copy_swapL"][-1]), final_copy_swapA=fin(lambda p: p["copy_swapA"][-1]),
            final_w2_line=fin(lambda p: p["w2_line_true"][-1]),
            final_gain_vs_marginal=fin(lambda p: p["gain_vs_marginal"][-1]),
            final_parity_info=fin(lambda p: p["parity_info"][-1]),
            parity_traj=np.mean([p["parity_info"] for p in P], 0),
            nl_bits_traj=np.mean([p["nl_bits"] for p in P], 0),
            space_bits_traj=np.mean([p["space_bits"] for p in P], 0),
            final_w2_pos={f"w2_{k}": fin(lambda p: p["w2_bits_true"][f"w2_{k}"][-1]) for k in range(8)},
            final_probe={pos: {t: fin(lambda p: p["probe"][pos][t][-1]) for t in TARGETS} for pos in POS},
            final_scatter={pos: {k: fin(lambda p: p["scatter"][pos][k][-1]) for k in ("eta2", "trSb", "pr", "d90",
                                                                                        "share_in_end1_subspace")} for pos in POS},
            final_retain_ident=fin(lambda p: p["retain_ident"][-1]), final_retain_trSb=fin(lambda p: p["retain_trSb"][-1]),
            final_maps={x: {k: fin(lambda p: p["maps"][x][k][-1]) for k in ("pr", "s1_over_s2", "s_rel10", "s_rel20")}
                        for x in ("space", "newline", "letters")},
            final_ranks={l: fin(lambda p: p["ranks"][l][-1]) for l in LEGS},
            lag_info_final=[fin(lambda p: p["lag_info"][-1][j]) for j in range(5)],
            reset_space_traj=np.nanmean([[np.nan if v is None else v for v in p["reset_space"]] for p in P], 0),
            copy_swapL_traj=np.mean([p["copy_swapL"] for p in P], 0),
            ident_sp_traj=np.mean([p["probe"]["sp"]["ident"] for p in P], 0),
            ident_end1_traj=np.mean([p["probe"]["end1"]["ident"] for p in P], 0),
        )
    # paired rank differences vs indep0 (same seed = same init)
    out["rank_diff_vs_indep0"] = {}
    for c in CONDS[1:]:
        out["rank_diff_vs_indep0"][c] = {l: np.mean([np.asarray(out["per_run"][f"r3_a3_pairs_{c}_s{s}"]["ranks"][l]) -
                                                     np.asarray(out["per_run"][f"r3_a3_pairs_indep0_s{s}"]["ranks"][l])
                                                     for s in SEEDS], 0) for l in LEGS}
    # indep0's late step in the training loss (the w1-vs-w2 bit): steepest descent in 8k..20k, 10/90% of the drop within +-2.5k
    out["parity_step_indep0"] = {}
    for s_ in SEEDS:
        t, v = smooth_train(f"r3_a3_pairs_indep0_s{s_}", 21)
        m = (t > 8000) & (t < 20000)
        tt, vv = t[m], v[m]
        dd = -np.gradient(vv, tt)
        pk = tt[np.argmax(dd)]
        a, b = vv[np.argmin(abs(tt - (pk - 2500)))], vv[np.argmin(abs(tt - (pk + 2500)))]
        w = (tt > pk - 2500) & (tt < pk + 2500)
        out["parity_step_indep0"][f"s{s_}"] = dict(peak=int(pk), t10=int(tt[w][np.argmax(vv[w] <= a - 0.1 * (a - b))]),
                                                    t90=int(tt[w][np.argmax(vv[w] <= a - 0.9 * (a - b))]), drop_bits=float(a - b))
    out["_notes"] = notes(out)
    json.dump(r4(out), open(OUT, "w"), indent=None)
    print("wrote", OUT)
    return out


def notes(o):
    B, R, TG = o["by_cond"], o["per_run"], o["trainloss_gain"]
    f = lambda c, k: B[c][k][0]
    mp = lambda c, x: B[c]["final_maps"][x]["pr"][0]
    per = lambda c, key: [R[f"r3_a3_pairs_{c}_s{s}"]["timing"][key] for s in SEEDS]
    ct = lambda c, s, k, q, step: R[f"r3_a3_pairs_{c}_s{s}"]["copytest"][k][q][list(o["steps"]).index(step)]
    ps = o["parity_step_indep0"]
    n = [
        "Setup: chi=64 chain, small balanced init, report-2 SGD (lr 0.1, warmup 3.2k, cosine, clip), 160k steps, 31 log-spaced "
        "checkpoints; eval = 9000 val lines per corpus, window = 16 bytes ending at the line's newline. Compare conditions "
        "with each other only (no punctuation/capitals; space and newline 10.7% each).",
        "CAUSAL ANSWER: yes, dose-response. Final reset_space (dyn, log f_letter/f_space; mean of 3 seeds) "
        f"indep0 {f('indep0','final_reset_space'):+.2f} / indep {f('indep','final_reset_space'):+.2f} / rep50 "
        f"{f('rep50','final_reset_space'):+.2f} / rep100 {f('rep100','final_reset_space'):+.2f} (seed sd <= 0.02). "
        "rep100 never forgets at spaces: the space step preserves letter perturbations 1.57x better than a letter step.",
        "Space transfer map M_space (unit leaf) participation ratio at the end: "
        f"{mp('indep0','space'):.1f} / {mp('indep','space'):.1f} / {mp('rep50','space'):.1f} / {mp('rep100','space'):.1f} "
        f"(letters {mp('indep0','letters'):.0f}-{mp('rep50','letters'):.0f}; newline {mp('rep100','newline'):.1f}-{mp('indep0','newline'):.1f} "
        "in every condition): in indep0 the space becomes the same near-rank-1 reset as the newline; in rep100 it is as full-rank as a letter.",
        "Between-w1 variance of the unit-norm state kept across the space (tr Sb(after space) / tr Sb(end of w1)): "
        f"{f('indep0','final_retain_trSb'):.1e} / {f('indep','final_retain_trSb'):.2f} / {f('rep50','final_retain_trSb'):.2f} / "
        f"{f('rep100','final_retain_trSb'):.2f}; in indep the kept part is low-dimensional (PR {B['indep']['final_scatter']['sp']['pr'][0]:.1f}, "
        f"d90 {B['indep']['final_scatter']['sp']['d90'][0]:.0f}: length), rep100 keeps PR {B['rep100']['final_scatter']['sp']['pr'][0]:.1f}, "
        f"d90 {B['rep100']['final_scatter']['sp']['d90'][0]:.0f} dims. The chain forgets exactly the useless part.",
        "Caveat on probes: linear probes are scale-invariant, so the top-32 w1-identity probe after the space is saturated (~4.5 of "
        "4.6 bits) in ALL conditions, including indep0 where the w1 signal is ~4e-4 of the end-of-word variance; use the "
        "variance ratio / map spectra / swap test as the forgetting measures.",
        "Use of cross-space information (w2 line bits: oracle no-info entropy 8.31 bits/line minus model): "
        f"{f('indep0','final_gain_vs_marginal'):.2f} / {f('indep','final_gain_vs_marginal'):.2f} / {f('rep50','final_gain_vs_marginal'):.2f} / "
        f"{f('rep100','final_gain_vs_marginal'):.2f} bits/line vs oracle ceilings 0 / 2.44 / 4.52 / 8.31 (all at the ceiling to <=0.4 bits). "
        f"Same-length w1 swap costs {f('indep0','final_copy_swapL'):.3f} / {f('indep','final_copy_swapL'):.3f} / {f('rep50','final_copy_swapL'):.2f} / "
        f"{f('rep100','final_copy_swapL'):.1f} bits/line (indep uses length only, as designed).",
        "Forgetting in indep0 is NOT a quantum: all conditions first reset at BOTH boundaries at the first escape (reset_space "
        f"~+0.16..0.25 at 4.2k, w1 variance kept only 0.06-0.10 at 4.2k), then reset_space dips negative (min {f('indep0','min_reset_space'):+.2f} indep0, "
        f"{f('rep100','min_reset_space'):+.2f} rep100 at 7-12k) and the indep0 reset forms slowly over 10x in time: variance kept <0.03 at 9.2k, "
        "<0.01 at 20k, <0.001 at 123-160k; M_space PR <15 at 20k, <10 at 34k, <5 at 95k; reset_space crosses 0 at 20-26k, +0.3 "
        "at 123k -- identical checkpoints in all 3 seeds. indep: crosses 0 at 11.9k; rep50 at 43.6k (ends +0.21); rep100 never.",
        "indep0 DOES have one sharp late quantum: the w1-vs-w2 ('which word am I in') bit, needed to predict space vs newline. "
        "Probe info from letter states 0.00 -> 1.00 bit between checkpoints 11.85k->15.35k (s0, s1) and 9.15k->11.85k (s2); "
        f"train-loss step peaks at {ps['s0']['peak']}/{ps['s1']['peak']}/{ps['s2']['peak']} steps, 10-90% in ~2.5-3k steps, "
        f"drop {ps['s0']['drop_bits']:.2f}/{ps['s1']['drop_bits']:.2f}/{ps['s2']['drop_bits']:.2f} bits/byte (~2 bits/line = 1 bit per boundary); "
        "space/newline target bits ~1.4-1.6 -> ~0.3 in one checkpoint; |B_space - B_newline| readout contrast 0.19 -> 1.6. "
        "In indep/rep50/rep100 the same bit arrives at ~6.1k (t50, all 9 runs) with the newline-from-length/copy information. "
        "It is not memory across the space: both boundary maps reset to different start states and letters carry the bit.",
        "Copy in rep100: w2 is predicted to 0.0096 bits/line (oracle 0; no-info 8.31). Train-loss gain vs paired indep0 "
        f"(same seed) t10/t50/t90 = {TG['rep100_s0']['t10']}/{TG['rep100_s0']['t50']}/{TG['rep100_s0']['t90']}, "
        f"{TG['rep100_s1']['t10']}/{TG['rep100_s1']['t50']}/{TG['rep100_s1']['t90']}, {TG['rep100_s2']['t10']}/{TG['rep100_s2']['t50']}/{TG['rep100_s2']['t90']} "
        "steps (s0/s1/s2), i.e. right after the main drop (indep0 loss t50 3.6-4.1k), reproducible to ~+-400 steps; rep50 and "
        "indep gains have the same timing (t50 5.8-6.5k).",
        "Copy mechanism = vocabulary lookup, not letter replay: at 160k word-level copy accuracy is 1.00 (frequent third) / "
        f"{ct('rep100',0,'words_lo','word_acc',160000):.2f} (rare third) for trained words, but "
        f"{ct('rep100',0,'typo','word_acc',160000):.2f} for one-letter typos and {ct('rep100',0,'rand','word_acc',160000):.2f} for random "
        "3-6-letter strings; at the typo position the model predicts the ORIGINAL letter ~31% and the typo'd letter ~12% of "
        "the time (autocorrect). The state after the space is a function of w1 (eta2 = 1.00) occupying ~18 dims (d90).",
        "Copy acquisition is frequency-ordered, not one quantum: frequent-word copy accuracy 0.14-0.28 at 4.2k, 0.56-0.84 at "
        "5.4k, 1.00 at 7.05k; rare-word accuracy 0.03-0.10 at 7.05k, 0.45-0.50 at 9.15k, 0.84-0.87 at 15.35k, 0.98-0.99 at 56k. "
        "Same order in all 3 seeds.",
        "Tucker ranks (abs rule, 1.5 x step-0 bulk edge, common thresholds) grow by ~5-10 per state leg per checkpoint interval "
        "in every condition from 3.2k on (dyn_measure's event detector finds a single cluster 3.2k-123k with one loss peak at "
        "~3.7k): neither the copy nor the parity bit is a resolvable single rank increment on this grid. Paired (same seed) "
        "rank excess rep100 - indep0 during copy acquisition is on the state legs: A_in +5/+9/+14/+16, A_out +5/+10/+15/+16 at "
        "7.05/9.15/11.85/15.35k vs A_leg +1..3, emb_c +1, B +1..2; rep50 about half, indep about a third. All conditions "
        "saturate (A_in 60-64, A_out 63) by the end.",
        "Reproducibility: final bpb 1.785 / 1.519 / 1.339 / 0.895 with seed sd <= 0.001; reset_space sd <= 0.02; all timing "
        "measures agree across seeds to within one checkpoint (copy/parity t50 within ~+-500 steps).",
        "Caveats: the report-2 SGD recipe (warmup + cosine + clip, lr 0.1) is not the small-lr gradient-flow regime, so quanta "
        "are compressed into 3-15k; 31 log-spaced checkpoints (gaps ~25-30%) limit rank/feature timing; the w1-identity probe "
        "uses only the top-32 words; reset_space perturbs letters only (so length memory, as in indep, does not count as memory).",
    ]
    return n


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "all"
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 6
    runs = [x for x in a[1:] if x.startswith("r3_")] or RUNS
    if cmd in ("oracle", "all"):
        print(json.dumps(oracle()["copy_ceiling_bits"]))
    if cmd in ("measure", "all"):
        measure_all(runs, workers)
    if cmd in ("parity", "all"):
        for k, v in CPU_ENV.items():
            os.environ[k] = v
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_pworker, runs))
    if cmd in ("copytest", "all"):
        for k, v in CPU_ENV.items():
            os.environ[k] = v
        cr = [r for r in runs if "_rep" in r or "_indep0_" in r]
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(_cworker, cr))
    if cmd in ("assemble", "all"):
        assemble()


if __name__ == "__main__":
    main()
