"""Name-copy mechanism in the uniform MPS LM (report 3): circuit, sub-mechanisms, timing law, corpus interventions.

python report3/copymech.py corpora            CPU: build data/corpora/copy_randnames.npz, copy_fixednames.npz (+ validation stats)
python report3/copymech.py train [which,...]  GPU, sequential: the r3_c_ intervention runs (skips runs with result.json)
python report3/copymech.py ...                (analysis subcommands: see main())

Corpora (built with corpora.py helpers; existing corpora untouched):
  name types : letter-only words (apostrophe splits: "Lily's" -> "Lily" + "'s") with a capital first letter, seen >= 20 times in
               train in a non-sentence-initial slot (previous byte a space and the byte before it a letter or , ; : -), and whose
               lowercase form is rare (count(lower) <= 5% of the capitalised count); "I", all-caps words and titles (Mr, Mrs, ...) excluded.
  story names: name types occurring >= 2 times in a story (any slot). Every occurrence of such a name in that story is replaced.
  copy_randnames : by a name drawn uniformly from a fixed pool (all name types with >= 100 train occurrences), distinct story
                   names -> distinct pool names, consistent within the story: the global name prior is destroyed and copying the
                   earlier occurrence is the only way to predict a repeated name.
  copy_fixednames: by the single name FIXED_NAME (copying is then useless: the bigram after its capital already predicts it).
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
CACHE = os.path.join(HERE, "data", "_dyn", "copymech")
OUT = os.path.join(HERE, "data", "copymech.json")
PY = os.path.expanduser("~/venvs/ttnrd/bin/python")
FIXED_NAME = "Zoe"
TITLES = {"Mr", "Mrs", "Ms", "Dr", "Miss", "Sir", "Mister"}
LN2 = np.log(2.0)
SGD_RUNS = [f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")]
ADAM_RUNS = ["r3_a2adam_copy", "r3_a2adam_bal"]
FINALS = ["txt_mps_chi64_lr0.003_ce", "txt_mps_chi128_ce_lr0.001"]
SWEEP_RUNS = SGD_RUNS + ADAM_RUNS + FINALS
VOC = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]


def _train_stats():
    fn = os.path.join(CACHE, "train_stats.npz")
    if not os.path.exists(fn):
        import data as D
        arrs, _ = D.load_text()
        a = arrs["train"]
        V = len(VOC)
        uni = np.bincount(a, minlength=V) / len(a)
        bnd = np.zeros(V, bool)
        for ch in (" ", "\n", '"'):
            bnd[VOC.index(ch)] = True
        bnd[0] = True
        pos = np.flatnonzero(bnd[a[:-2]]) + 1
        big = np.bincount(a[pos].astype(np.int64) * V + a[pos + 1], minlength=V * V).reshape(V, V)
        os.makedirs(CACHE, exist_ok=True)
        np.savez(fn, uni=uni, wi_bigram=big)
    z = np.load(fn)
    return z["uni"], z["wi_bigram"]


UNIGRAM, WI_BIGRAM = _train_stats()
IS_LOWER = np.array([len(ch) == 1 and ch.isascii() and ch.islower() for ch in VOC])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ corpora
def _word_keys(a, s, e, C, lower_first=False):
    """64-bit polynomial hash of each letter run a[s:e] (optionally with the first letter lowercased)."""
    L = e - s
    key = np.zeros(len(s), np.uint64)
    lut = np.arange(C.V, dtype=np.uint64)
    if lower_first:
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            lut[C.ID[ch]] = C.ID[ch.lower()]
    P = np.uint64(1000003)
    with np.errstate(over="ignore"):
        for k in range(int(L.max())):
            m = L > k
            c = a[np.minimum(s + k, len(a) - 1)].astype(np.uint64)
            if k == 0:
                c = lut[a[s]]
            key = np.where(m, key * P + c + np.uint64(1), key)
    return key


def name_types(C):
    a = C.ARRS["train"]
    s, e = C.runs(C.IS_LETTER[a])
    caps = np.zeros(C.V, bool)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        caps[C.ID[ch]] = True
    cap = caps[a[s]]
    key = _word_keys(a, s, e, C)
    lkey = _word_keys(a, s, e, C, lower_first=True)
    okprev = np.zeros(C.V, bool)
    okprev[C.IS_LETTER] = True
    for ch in ",;:-":
        okprev[C.ID[ch]] = True
    nonin = (s >= 2) & (a[np.maximum(s - 1, 0)] == C.SP) & okprev[a[np.maximum(s - 2, 0)]]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ncap = np.bincount(inv, weights=cap, minlength=len(uk))
    nnon = np.bincount(inv, weights=cap & nonin, minlength=len(uk))
    # lowercase count of each capitalised type: count of words whose key equals the lowercased key
    lk_of_type = np.zeros(len(uk), np.uint64)
    lk_of_type[inv] = lkey
    pos_in = np.searchsorted(uk, lk_of_type)
    pos_in = np.minimum(pos_in, len(uk) - 1)
    nlow = np.where(uk[pos_in] == lk_of_type, cnt[pos_in], 0)
    first = np.full(len(uk), -1, np.int64)
    first[inv[::-1]] = np.arange(len(s))[::-1]
    spell = lambda t: "".join(C.VOCAB[x] for x in a[s[first[t]]:e[first[t]]])
    is_name = (ncap == cnt) & (nnon >= 20) & (nlow <= 0.05 * ncap)
    out = {}
    for t in np.flatnonzero(is_name):
        w = spell(t)
        if w == "I" or len(w) < 2 or w.isupper() or w in TITLES:
            continue
        out[int(uk[t])] = dict(w=w, n=int(cnt[t]), nonin=int(nnon[t]), low=int(nlow[t]))
    return out


def edit_names(a, C, types, mode, rng, pool=None):
    """Replace every story name (type occurring >= 2 times in its story) -> new array + stats."""
    s, e = C.runs(C.IS_LETTER[a])
    key = _word_keys(a, s, e, C)
    tk = np.array(sorted(types), np.uint64)
    j = np.searchsorted(tk, key)
    j = np.minimum(j, len(tk) - 1)
    isn = tk[j] == key
    st_s, st_e = C.story_bounds(a)
    story = np.searchsorted(st_e, s, side="left")  # story index of each word (word before its <eos>)
    ws, we, wj, wst = s[isn], e[isn], j[isn], story[isn]
    # count (story, type)
    pair = wst.astype(np.int64) * len(tk) + wj
    up, pinv, pc = np.unique(pair, return_inverse=True, return_counts=True)
    rep = pc[pinv] >= 2
    ws, we, wj, wst, pinv = ws[rep], we[rep], wj[rep], wst[rep], pinv[rep]
    # replacement spelling per (story, type)
    upr = np.unique(pinv)
    rid = np.full(len(up), -1, np.int64)
    pool_ids = [np.array([C.ID[ch] for ch in w], np.uint8) for w in pool] if pool is not None else None
    if mode == "rand":
        ust = up[upr] // len(tk)
        # distinct pool names within a story: random permutation slice per story
        o = np.argsort(ust, kind="stable")
        ust_o = ust[o]
        starts = np.flatnonzero(np.r_[True, ust_o[1:] != ust_o[:-1]])
        rank = np.arange(len(o)) - np.repeat(starts, np.diff(np.r_[starts, len(o)]))
        choice = np.empty(len(o), np.int64)
        for si, (a0, b0) in enumerate(zip(starts, np.r_[starts[1:], len(o)])):
            k = b0 - a0
            choice[a0:b0] = rng.choice(len(pool), k, replace=False) if k > 1 else rng.integers(len(pool))
        rid[upr[o]] = choice
        new = [pool_ids[rid[p]] for p in pinv]
    else:
        fixed = np.array([C.ID[ch] for ch in FIXED_NAME], np.uint8)
        new = None
    # rebuild: segments of the original + replacement words
    parts, last = [], 0
    o = np.argsort(ws)
    ws, we, pinv = ws[o], we[o], pinv[o]
    if mode == "rand":
        new = [new[i] for i in o]
    for i in range(len(ws)):
        parts.append(a[last:ws[i]])
        parts.append(new[i] if mode == "rand" else fixed)
        last = we[i]
    parts.append(a[last:])
    b = np.concatenate(parts).astype(np.uint8)
    nst = len(st_s)
    stats = dict(n_words=int(len(s)), n_name_tokens_replaced=int(len(ws)), frac_words_replaced=float(len(ws) / len(s)),
                 n_story_names=int(len(upr)), stories=int(nst), stories_with_names=int(len(np.unique(up[upr] // len(tk)))),
                 bytes_before=int(len(a)), bytes_after=int(len(b)))
    return b, stats


def copy_stats(b, C, n=400000, seed=0):
    """data-side copy statistics on 16-byte windows: last byte a word-initial capital whose letter started a word >= 4 bytes
    earlier (followed by a lowercase letter): hit rate of the copy byte, unigram-bigram p(next|capital) entropy."""
    rng = np.random.default_rng(seed)
    caps = np.zeros(C.V, bool)
    lower = np.zeros(C.V, bool)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        caps[C.ID[ch]] = True
        lower[C.ID[ch.lower()]] = True
    bnd = np.zeros(C.V, bool)
    for ch in (" ", "\n", '"'):
        bnd[C.ID[ch]] = True
    bnd[C.EOS] = True
    pp = np.flatnonzero(caps[b[17:-1]] & bnd[b[16:-2]]) + 18  # pp = target position; b[pp-1] capital
    pp = rng.choice(pp, min(n, len(pp)), replace=False)
    W = b[pp[:, None] + np.arange(-16, 0)]
    hit, cand = [], 0
    for w, y in zip(W, b[pp]):
        ii = [i for i in range(1, 12) if w[i] == w[15] and bnd[w[i - 1]] and lower[w[i + 1]]]
        if ii:
            cand += 1
            hit.append(w[ii[-1] + 1] == y)
    # bigram entropy of the byte after a word-initial capital (all positions)
    allp = np.flatnonzero(caps[b[1:-1]] & bnd[b[:-2]]) + 2
    big = b[allp - 1].astype(np.int64) * C.V + b[allp]
    H = C.cond_entropy(b[allp - 1], b[allp], C.V, C.V)
    return dict(copy_frac_of_capital_positions=float(cand / len(pp)), copy_hit_rate=float(np.mean(hit)),
                H_next_given_capital_bits=H, n_capital_positions=int(len(allp)))


def name_token_stats(b, C, words):
    """H(2nd letter | capital) over tokens of the given name spellings (bits), and the share of those tokens."""
    s, e = C.runs(C.IS_LETTER[b])
    key = _word_keys(b, s, e, C)
    wk = []
    for w in words:
        arr = np.array([C.ID[ch] for ch in w], np.uint8)
        wk.append(_word_keys(arr, np.array([0]), np.array([len(arr)]), C)[0])
    m = np.isin(key, np.array(wk, np.uint64)) & (e - s >= 2)
    H = C.cond_entropy(b[s[m]], b[s[m] + 1], C.V, C.V)
    return dict(n_name_tokens=int(m.sum()), H_second_given_capital_bits=H)


def build_corpora():
    import corpora as C
    t0 = time.time()
    types = name_types(C)
    log("name types", len(types), f"{time.time() - t0:.0f}s")
    top = sorted(types.values(), key=lambda d: -d["n"])
    pool = [d["w"] for d in top if d["n"] >= 100]
    log("pool", len(pool), "top", [d["w"] for d in top[:30]])
    info = dict(n_name_types=len(types), pool_size=len(pool), pool_first_letters=dict(
        zip(*np.unique([w[0] for w in pool], return_counts=True))) if pool else {}, top30=[(d["w"], d["n"]) for d in top[:30]],
        fixed_name=FIXED_NAME)
    info["pool_first_letters"] = {k: int(v) for k, v in info["pool_first_letters"].items()}
    orig = copy_stats(C.ARRS["val"], C)
    orig.update(name_token_stats(C.ARRS["val"], C, pool))
    res = {"original_val": orig, "info": info}
    log("original val copy stats", orig)
    for name, mode in (("copy_randnames", "rand"), ("copy_fixednames", "fixed")):
        out, st = {}, {}
        for split in ("train", "val", "test"):
            rng = C.rng_for(name, split)
            out[split], st[split] = edit_names(C.ARRS[split], C, types, mode, rng, pool)
            log(name, split, st[split], f"{time.time() - t0:.0f}s")
        cs = copy_stats(out["val"], C)
        cs.update(name_token_stats(out["val"], C, pool if mode == "rand" else [FIXED_NAME]))
        log(name, "val copy stats", cs)
        stats = C.base_stats(out["train"])
        meta = dict(name=name, description=__doc__.split("Corpora")[1].strip(), params=dict(seed=C.SEED, mode=mode, **info),
                    sizes={k: int(len(v)) for k, v in out.items()}, stats=stats, edit=st, copy_stats_val=cs, vocab_size=C.V)
        np.savez(os.path.join(C.OUT, f"{name}.npz"), train=out["train"], val=out["val"], test=out["test"],
                 meta=np.array(json.dumps(meta)))
        res[name] = dict(edit=st, copy_stats_val=cs, sample=C.decode(out["val"][:1500]))
    os.makedirs(CACHE, exist_ok=True)
    json.dump(res, open(os.path.join(CACHE, "corpora.json"), "w"), indent=1)
    log("corpora done", f"{time.time() - t0:.0f}s")


# ============================================================================================ context sets
BLOCKS = ("P", "Pb", "K", "Kb", "Pm", "Pmb", "S", "D", "Db", "G")
N_P, N_K, N_M, N_D, N_G = 12000, 4000, 4000, 4000, 8000


def _windows(b, pos):
    return b[pos[:, None] + np.arange(-16, 0)].astype(np.int32)


def prep():
    """Context sets from the ORIGINAL val+test (windows never cross the split boundary):
    P   copy: last byte a word-initial capital X; the same capital starts a word at window index i in 1..11 (preceded by a
        boundary, followed by a lowercase letter = the copy byte c); most recent such i. Pb: that earlier capital -> another of the
        12 most frequent capitals (!= X).
    K   matched non-copy controls: last byte a word-initial capital X, no earlier word-initial X, but an earlier word-initial capital
        Z != X at i in 1..11 followed by a lowercase letter; Kb: Z -> another frequent capital (!= X, Z).
    Pm  mismatch (subset of P): the final capital X -> X' (frequent, absent as an earlier word-initial capital); Pmb = Pm with the
        earlier capital broken as in Pb (does the earlier word still push its 2nd letter when the capitals differ?).
    S   name swap (P contexts whose earlier word is a pool name w1): w1 -> w2 (pool name, same capital and length, other 2nd letter).
    D   copy depth: last two bytes 'X c' start a word, an earlier word starts with 'X c' followed by a letter l (3rd letter);
        Db: the earlier capital broken.
    G   generic: last byte a word-initial capital (any history), for the per-capital local (bigram) quantum."""
    import corpora as C
    rng = np.random.default_rng(11)
    V = C.V
    caps, lower = np.zeros(V, bool), np.zeros(V, bool)
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        caps[C.ID[ch]] = True
        lower[C.ID[ch.lower()]] = True
    bnd = np.zeros(V, bool)
    for ch in (" ", "\n", '"'):
        bnd[C.ID[ch]] = True
    bnd[C.EOS] = True
    capf = np.bincount(C.ARRS["train"], minlength=V) * caps
    top_caps = np.argsort(-capf)[:12]
    types = name_types(C)
    pool = [d["w"] for d in sorted(types.values(), key=lambda d: -d["n"]) if d["n"] >= 100]
    pool_ids = {w: tuple(C.ID[ch] for ch in w) for w in pool}
    by_xl = {}
    for w, t in pool_ids.items():
        by_xl.setdefault((t[0], len(t)), []).append(t)
    sets = {k: [] for k in ("P", "K", "D", "G")}
    for split in ("val", "test"):
        b = C.ARRS[split]
        pp = np.arange(18, len(b))
        pp = pp[caps[b[pp - 1]] & bnd[b[pp - 2]]]
        W = _windows(b, pp)
        i_ = np.arange(1, 12)
        isw = bnd[W[:, i_ - 1]] & caps[W[:, i_]] & lower[W[:, i_ + 1]]  # word-initial capital + lowercase at i
        same = isw & (W[:, i_] == W[:, 15:16])
        has = same.any(1)
        last_i = 11 - np.argmax(same[:, ::-1], 1)
        sets["P"].append((split, pp[has], last_i[has]))
        # controls: no earlier word-initial X anywhere in 1..14; an earlier word-initial other capital
        anyX = (bnd[W[:, 0:14]] & (W[:, 1:15] == W[:, 15:16])).any(1)
        oth = isw & (W[:, i_] != W[:, 15:16])
        okk = ~anyX & oth.any(1)
        ki = 11 - np.argmax(oth[:, ::-1], 1)
        sets["K"].append((split, pp[okk], ki[okk]))
        sets["G"].append((split, pp, np.zeros(len(pp), int)))
        # depth: last two bytes X c (X word-initial at 14)
        pd = np.arange(18, len(b))
        pd = pd[caps[b[pd - 2]] & bnd[b[pd - 3]] & lower[b[pd - 1]]]
        Wd = _windows(b, pd)
        i2 = np.arange(1, 11)
        sd = bnd[Wd[:, i2 - 1]] & (Wd[:, i2] == Wd[:, 14:15]) & (Wd[:, i2 + 1] == Wd[:, 15:16]) & C.IS_LETTER[Wd[:, i2 + 2]]
        hd = sd.any(1)
        sets["D"].append((split, pd[hd], (10 - np.argmax(sd[:, ::-1], 1))[hd]))
    out = {}

    def take(lst, n):
        allr = [(sp, p, i) for sp, P_, I_ in lst for p, i in zip(P_, I_)]
        sel = np.sort(rng.choice(len(allr), min(n, len(allr)), replace=False))
        return [allr[j] for j in sel], len(allr)

    def mats(rows):
        X = np.stack([_windows(C.ARRS[sp], np.array([p]))[0] for sp, p, _ in rows])
        Y = np.array([C.ARRS[sp][p] for sp, p, _ in rows], np.int32)
        I = np.array([i for _, _, i in rows], np.int32)
        return X, Y, I

    avail = {}
    for k, n in (("P", N_P), ("K", N_K), ("D", N_D), ("G", N_G)):
        rows, avail[k] = take(sets[k], n)
        out[k + "_X"], out[k + "_Y"], out[k + "_i"] = mats(rows)
        out[k + "_src"] = np.array([(0 if sp == "val" else 1, p) for sp, p, _ in rows], np.int64)
    log("available", avail)
    X, I = out["P_X"], out["P_i"]
    n = len(X)
    ar = np.arange(n)
    out["P_c"] = X[ar, I + 1]
    Xb = X.copy()
    for j in range(n):
        Xb[j, I[j]] = rng.choice([c for c in top_caps if c != X[j, 15]])
    out["Pb_X"] = Xb
    # earlier word (letters from i) and distance
    Lw = np.zeros(n, np.int32)
    for j in range(n):
        k = I[j]
        while k < 16 and C.IS_LETTER[X[j, k]]:
            k += 1
        Lw[j] = k - I[j]
    out["P_Lw"] = Lw
    words = ["".join(C.VOCAB[x] for x in X[j, I[j]:I[j] + Lw[j]]) for j in range(n)]
    out["P_word"] = np.array(words)
    out["P_pool"] = np.array([w in pool_ids for w in words])
    # controls broken
    XK, IK = out["K_X"], out["K_i"]
    XKb = XK.copy()
    for j in range(len(XK)):
        XKb[j, IK[j]] = rng.choice([c for c in top_caps if c not in (XK[j, 15], XK[j, IK[j]])])
    out["Kb_X"] = XKb
    # mismatch
    msel = np.sort(rng.choice(n, min(N_M, n), replace=False))
    Pm, Pmb = X[msel].copy(), Xb[msel].copy()
    for jj, j in enumerate(msel):
        earlier = set(X[j, 1:15][bnd[X[j, 0:14]]].tolist())
        alt = [c for c in top_caps if c != X[j, 15] and c not in earlier]
        Pm[jj, 15] = Pmb[jj, 15] = rng.choice(alt)
    rng2 = np.random.default_rng(99)  # (post-hoc fix, applied to the cached sets too: Pmb's broken capital != X, X')
    for jj, j in enumerate(msel):
        if Pmb[jj, I[j]] in (Pm[jj, 15], X[j, 15]):
            Pmb[jj, I[j]] = rng2.choice([c for c in top_caps if c not in (Pm[jj, 15], X[j, 15])])
    out["Pm_X"], out["Pmb_X"], out["Pm_idx"] = Pm, Pmb, msel
    # name swap
    S, sidx, c2 = [], [], []
    for j in range(n):
        if not out["P_pool"][j]:
            continue
        t1 = pool_ids[words[j]]
        cand = [t for t in by_xl.get((t1[0], len(t1)), []) if t[1] != t1[1]]
        if not cand:
            continue
        t2 = cand[rng.integers(len(cand))]
        x = X[j].copy()
        x[I[j]:I[j] + len(t2)] = t2
        S.append(x)
        sidx.append(j)
        c2.append(t2[1])
    out["S_X"], out["S_idx"], out["S_c2"] = np.array(S, np.int32), np.array(sidx), np.array(c2, np.int32)
    # depth
    XD, ID_ = out["D_X"], out["D_i"]
    out["D_l"] = XD[np.arange(len(XD)), ID_ + 2]
    XDb = XD.copy()
    for j in range(len(XD)):
        XDb[j, ID_[j]] = rng.choice([c for c in top_caps if c != XD[j, 14]])
    out["Db_X"] = XDb
    log("sets", {k: v.shape for k, v in out.items() if k.endswith("_X")})
    os.makedirs(CACHE, exist_ok=True)
    np.savez(os.path.join(CACHE, "sets.npz"), **out, top_caps=top_caps, pool=np.array(pool),
             avail=np.array(json.dumps(avail)))


def load_sets():
    z = np.load(os.path.join(CACHE, "sets.npz"))
    return {k: z[k] for k in z.files}


def iv_matrix(S):
    M, sl, a = [], {}, 0
    for nm in BLOCKS:
        x = S[nm + "_X"]
        M.append(x)
        sl[nm] = (a, a + len(x))
        a += len(x)
    return np.concatenate(M).astype(np.int32), sl


# ============================================================================================ model (JAX)
def jax_env():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)
    import jax
    return jax


def ckpts_of(run):
    d = os.path.join(RESULTS, run)
    st = sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))
    if st:
        return [(s, os.path.join(d, f"ckpt_{s}.npz")) for s in st]
    return [(-1, os.path.join(d, "params.npz"))]


def load_p(fn):
    z = np.load(fn)
    return [np.asarray(z[str(j)], np.float32) for j in range(4)]


def model_fns():
    jax = jax_env()
    import jax.numpy as jnp

    def leaves(emb):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1), emb.dtype), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        return L / n[:, None], jnp.log(n)

    def run_states(A, emb, h, s, X):
        leafn, leaf_logn = leaves(emb)

        def f(c, x):
            h, s = c
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            h2, s2 = v / vn[:, None], s + jnp.log(vn) + leaf_logn[x]
            return (h2, s2), (h2, s2)

        (h, s), (Hs, Ss) = jax.lax.scan(f, (h, s), X.T)
        return h, s, Hs, Ss

    def logp(B, h, s):
        Z = (h @ B) * jnp.exp(jnp.clip(s, -60.0, 60.0))[:, None]
        return Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)

    @jax.jit
    def fwd(A, B, emb, h0, X):
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0], A.dtype)
        h, s, _, _ = run_states(A, emb, h, s, X)
        return logp(B, h, s)

    @jax.jit
    def fwd_states(A, B, emb, h0, X):
        """normalised states after each byte [N,16,chi], log scales [N,16], final log-probs."""
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0], A.dtype)
        h, s, Hs, Ss = run_states(A, emb, h, s, X)
        return jnp.swapaxes(Hs, 0, 1), Ss.T, logp(B, h, s)

    @jax.jit
    def step_from(A, B, emb, h, s, X):
        """continue from state (h, s) over the bytes X [N,k] -> final log-probs."""
        h, s, _, _ = run_states(A, emb, h, s, X)
        return logp(B, h, s)

    return dict(fwd=fwd, fwd_states=fwd_states, step_from=step_from, jnp=jnp, jax=jax)


def batched(fn, p, X, bs=16000):
    return np.concatenate([np.asarray(fn(*p, X[a:a + bs])) for a in range(0, len(X), bs)])


# ============================================================================================ sweep (GPU): every checkpoint
def sweep(runs):
    """every checkpoint x every block: centred log-probs at the last position (float16) and log p of the true next byte
    (float32) -> _dyn/copymech/<run>/{lpc,lpy}.npy (resumable)."""
    F = model_fns()
    S = load_sets()
    IV, sl = iv_matrix(S)
    Y = np.concatenate([S[(nm if nm in ("P", "K", "D", "G") else {"Pb": "P", "Kb": "K", "Db": "D"}.get(nm, "P")) + "_Y"]
                        if nm not in ("Pm", "Pmb", "S") else
                        (S["P_Y"][S["Pm_idx"]] if nm != "S" else S["P_Y"][S["S_idx"]]) for nm in BLOCKS]).astype(np.int64)
    assert len(Y) == len(IV)
    jnp = F["jnp"]
    for run in runs:
        ck = ckpts_of(run)
        T = len(ck)
        d = os.path.join(CACHE, run)
        os.makedirs(d, exist_ok=True)
        steps = [s_ for s_, _ in ck]
        fresh = not os.path.exists(os.path.join(d, "progress.json"))
        if not fresh:
            prog = json.load(open(os.path.join(d, "progress.json")))
            if prog["steps"] != steps:  # run still training when last swept: extend
                old = prog
                prog = dict(steps=steps, done=[s_ in set(st for st, dn in zip(old["steps"], old["done"]) if dn) for s_ in steps])
                lo, ly = np.load(os.path.join(d, "lpc.npy"), mmap_mode="r"), np.load(os.path.join(d, "lpy.npy"), mmap_mode="r")
                idx_old = {s_: i for i, s_ in enumerate(old["steps"])}
                nlo = np.lib.format.open_memmap(os.path.join(d, "lpc_new.npy"), "w+", np.float16, (T, len(IV), 73))
                nly = np.lib.format.open_memmap(os.path.join(d, "lpy_new.npy"), "w+", np.float32, (T, len(IV)))
                for i, s_ in enumerate(steps):
                    if prog["done"][i]:
                        nlo[i], nly[i] = lo[idx_old[s_]], ly[idx_old[s_]]
                nlo.flush(), nly.flush()
                del lo, ly, nlo, nly
                os.replace(os.path.join(d, "lpc_new.npy"), os.path.join(d, "lpc.npy"))
                os.replace(os.path.join(d, "lpy_new.npy"), os.path.join(d, "lpy.npy"))
                json.dump(prog, open(os.path.join(d, "progress.json"), "w"))
        else:
            prog = dict(steps=steps, done=[False] * T)
        mode = "w+" if fresh else "r+"
        lpc = np.lib.format.open_memmap(os.path.join(d, "lpc.npy"), mode, np.float16, (T, len(IV), 73))
        lpy = np.lib.format.open_memmap(os.path.join(d, "lpy.npy"), mode, np.float32, (T, len(IV)))
        t0 = time.time()
        for i, (st, fn) in enumerate(ck):
            if prog["done"][i]:
                continue
            p = [jnp.asarray(a) for a in load_p(fn)]
            lp = batched(F["fwd"], p, IV)
            lpy[i] = lp[np.arange(len(Y)), Y]
            lpc[i] = (lp - lp.mean(1, keepdims=True)).astype(np.float16)
            prog["done"][i] = True
            if i % 20 == 0 or i == T - 1:
                lpc.flush(), lpy.flush()
                json.dump(prog, open(os.path.join(d, "progress.json"), "w"))
                a, b_ = sl["P"], sl["Pb"]
                cost = (lpy[i, a[0]:a[1]] - lpy[i, b_[0]:b_[1]]).mean() / LN2
                log(run, i, st, f"copy cost {cost:.3f} bits", f"{time.time() - t0:.0f}s")
        lpc.flush(), lpy.flush()
        json.dump(prog, open(os.path.join(d, "progress.json"), "w"))
        json.dump(dict(sl={k: list(v) for k, v in sl.items()}), open(os.path.join(d, "blocks.json"), "w"))
        log(run, "swept")


# ============================================================================================ mechanism (final models / ckpt subset)
def generic_set():
    z = np.load(os.path.join(HERE, "data", "_dyn", "nonlocal", "sets.npz"))
    return z["X"].astype(np.int32), z["Y"].astype(np.int64)


def hosvd(A):
    """leg factors of A [chi, d, chi]: U[l] columns = left singular vectors of the leg-l unfolding, s[l] singular values."""
    U, S_ = [], []
    for l in range(3):
        M = np.moveaxis(A, l, 0).reshape(A.shape[l], -1)
        u, sv, _ = np.linalg.svd(M, full_matrices=False)
        U.append(u)
        S_.append(sv)
    return U, S_


def mech_fns(F):
    jax, jnp = F["jax"], F["jnp"]

    def leaves(emb):
        L = jnp.concatenate([jnp.ones((emb.shape[0], 1), emb.dtype), emb], 1)
        n = jnp.linalg.norm(L, axis=1)
        return L / n[:, None], jnp.log(n)

    @jax.jit
    def fwd_ablate(A, B, emb, h0, X, Q, mask):
        """forward; after byte t (mask[:, t]) the state's component in span(Q) is removed (then renormalised)."""
        leafn, leaf_logn = leaves(emb)
        h = jnp.broadcast_to(h0, (X.shape[0], h0.shape[0]))
        s = jnp.zeros(X.shape[0], A.dtype)

        def f(c, xm):
            h, s = c
            x, m = xm
            v = jnp.einsum("bi,bj,ijk->bk", h, leafn[x], A)
            v = jnp.where(m[:, None], v - (v @ Q) @ Q.T, v)
            vn = jnp.linalg.norm(v, axis=-1) + 1e-30
            return (v / vn[:, None], s + jnp.log(vn) + leaf_logn[x]), None

        (h, s), _ = jax.lax.scan(f, (h, s), (X.T, mask.T))
        Z = (h @ B) * jnp.exp(jnp.clip(s, -60.0, 60.0))[:, None]
        return Z - jax.scipy.special.logsumexp(Z, axis=1, keepdims=True)

    return dict(fwd_ablate=fwd_ablate)


def _bits(lp, y):
    return -lp[np.arange(len(y)), y] / LN2


def lyapunov(Ms, seq, k=16):
    """Lyapunov exponents (nats/byte) of the row-vector product h <- h M_x along seq (QR iteration); first k."""
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((Ms.shape[1], k)))[0]
    acc = np.zeros(k)
    for t, x in enumerate(seq):
        Z = Ms[x].T @ Q          # (h M)^T = M^T h^T: column-vector form
        Q, R = np.linalg.qr(Z)
        acc += np.log(np.abs(np.diag(R)) + 1e-300)
    return acc / len(seq), Q


def mech_state(p, S, F, MF, gen):
    """states / deltas / copy quantities of one checkpoint (numpy)."""
    jnp = F["jnp"]
    pj = [jnp.asarray(a) for a in p]
    out = {}
    for nm in ("P", "Pb"):
        H, Sc, lp = [], [], []
        X = S[nm + "_X"]
        for a in range(0, len(X), 6000):
            h, sc, l = F["fwd_states"](*pj, jnp.asarray(X[a:a + 6000]))
            H.append(np.asarray(h))
            Sc.append(np.asarray(sc))
            lp.append(np.asarray(l))
        out[nm] = (np.concatenate(H), np.concatenate(Sc), np.concatenate(lp))
    return out


def copy_metrics(lpo, lpb, y, c):
    ar = np.arange(len(y))
    return dict(cost=float(((lpo[ar, y] - lpb[ar, y]) / LN2).mean()), dlogp_c=float(((lpo[ar, c] - lpb[ar, c]) / LN2).mean()))


def mech_run(run, step=None, quick=False):
    """circuit analysis of one checkpoint (default: last)."""
    F = model_fns()
    MF = mech_fns(F)
    jnp = F["jnp"]
    S = load_sets()
    ck = ckpts_of(run)
    st, fn = ck[-1] if step is None else next(c for c in ck if c[0] == step)
    p = load_p(fn)
    A, B, emb, h0 = p
    pj = [jnp.asarray(a) for a in p]
    Xg, Yg = generic_set()
    R = dict(run=run, step=st)
    ms = mech_state(p, S, F, MF, None)
    Ho, Sco, lpo = ms["P"]
    Hb, Scb, lpb = ms["Pb"]
    y, c, I, Lw = S["P_Y"].astype(np.int64), S["P_c"].astype(np.int64), S["P_i"], S["P_Lw"]
    n = len(y)
    ar = np.arange(n)
    d = 15 - I
    R["copy"] = copy_metrics(lpo, lpb, y, c)
    R["copy"]["p_copy_orig"] = float(np.exp(lpo[ar, c]).mean())
    R["copy"]["p_copy_broken"] = float(np.exp(lpb[ar, c]).mean())
    # ---- deltas at the state before the final capital (after byte 14)
    D14 = Ho[:, 14] - Hb[:, 14]
    tr, te = ar % 2 == 0, ar % 2 == 1
    _, sv, Vt = np.linalg.svd(D14[tr], full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum()
    R["delta14_pca_energy_cum"] = np.cumsum(ev)[:16].round(4).tolist()
    R["delta14_participation"] = float(1 / (ev ** 2).sum())
    R["delta14_norm_median"] = float(np.median(np.linalg.norm(D14, axis=1)))
    # pooled gap deltas (positions after the earlier word's end .. 14)
    e_ = np.minimum(I + Lw, 14)
    gap = np.arange(16)[None, :]
    gm = (gap >= e_[:, None]) & (gap <= 14)
    Dg = (Ho - Hb)[gm]
    _, svg, Vg = np.linalg.svd(Dg, full_matrices=False)
    evg = svg ** 2 / (svg ** 2).sum()
    R["gap_pca_energy_cum"] = np.cumsum(evg)[:16].round(4).tolist()
    # ---- sufficiency: patch the top-k delta subspace (fit on even, test on odd) into the broken run at 14
    def patch_lp(Hrec, Screc, Hdon, Q, Xrest):
        hp = Hrec + (Hdon - Hrec) @ Q @ Q.T
        hp = hp / np.linalg.norm(hp, axis=1, keepdims=True)
        return np.asarray(F["step_from"](pj[0], pj[1], pj[2], jnp.asarray(hp), jnp.asarray(Screc), jnp.asarray(Xrest)))

    X15 = S["P_X"][:, 15:16]
    full_te = copy_metrics(lpo[te], lpb[te], y[te], c[te])
    rng = np.random.default_rng(0)
    suff = {}
    for k in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        Q = Vt[:k].T
        lpp = patch_lp(Hb[te, 14], Scb[te, 14], Ho[te, 14], Q, X15[te])
        m = copy_metrics(lpp, lpb[te], y[te], c[te])
        Qr = np.linalg.qr(rng.standard_normal((A.shape[0], k)))[0]
        lpr = patch_lp(Hb[te, 14], Scb[te, 14], Ho[te, 14], Qr, X15[te])
        mr = copy_metrics(lpr, lpb[te], y[te], c[te])
        suff[k] = dict(recovered_cost=m["cost"] / full_te["cost"], recovered_dlogp_c=m["dlogp_c"] / full_te["dlogp_c"],
                       random_recovered_cost=mr["cost"] / full_te["cost"])
    R["patch14_sufficiency"] = suff
    # ---- name swap (Lily -> Lucy) + patch back of the top-k delta subspace
    si, c2 = S["S_idx"], S["S_c2"].astype(np.int64)
    Hs, Scs, lps = (np.asarray(v) for v in F["fwd_states"](*pj, jnp.asarray(S["S_X"])))
    c1 = c[si]
    lo1, lo2 = lpo[si, c1], lpo[si, c2]
    ls1, ls2 = lps[np.arange(len(si)), c1], lps[np.arange(len(si)), c2]
    sw = dict(n=int(len(si)), dlogp_c1=float(((ls1 - lo1) / LN2).mean()), dlogp_c2=float(((ls2 - lo2) / LN2).mean()),
              pref_c1_orig=float((lo1 > lo2).mean()), pref_c1_swapped=float((ls1 > ls2).mean()))
    sw["examples"] = []
    for j in range(5):
        jj = si[j]
        sw["examples"].append(dict(orig=dec(S["P_X"][jj]), swapped=dec(S["S_X"][j]), c1=VOC[c1[j]], c2=VOC[c2[j]],
                                   p_c1=[float(np.exp(lo1[j])), float(np.exp(ls1[j]))], p_c2=[float(np.exp(lo2[j])), float(np.exp(ls2[j]))]))
    for k in (1, 2, 4, 8, 16):
        Q = Vt[:k].T
        lpp = patch_lp(Hs[:, 14], Scs[:, 14], Ho[si, 14], Q, S["S_X"][:, 15:16])
        p1, p2 = lpp[np.arange(len(si)), c1], lpp[np.arange(len(si)), c2]
        Qr = np.linalg.qr(rng.standard_normal((A.shape[0], k)))[0]
        lpr = patch_lp(Hs[:, 14], Scs[:, 14], Ho[si, 14], Qr, S["S_X"][:, 15:16])
        r1, r2 = lpr[np.arange(len(si)), c1], lpr[np.arange(len(si)), c2]
        sw[f"patch_k{k}"] = dict(pref_c1=float((p1 > p2).mean()), restore_frac=float(np.mean((p1 - p2) - (ls1 - ls2)) / max(np.mean((lo1 - lo2) - (ls1 - ls2)), 1e-9)),
                                 random_pref_c1=float((r1 > r2).mean()))
    R["name_swap"] = sw
    # ---- persistence: survival of the delta per intervening byte, decay with distance
    nrm = np.linalg.norm(Ho - Hb, axis=2)
    surv = {}
    Xp = S["P_X"]
    cls = byte_class_arr()
    for t in range(2, 15):
        m = t > e_
        if not m.any():
            continue
        r_ = np.log(nrm[m, t] + 1e-12) - np.log(nrm[m, t - 1] + 1e-12)
        for cl, v in zip(cls[Xp[m, t]], r_):
            surv.setdefault(cl, []).append(v)
    R["survival_log_per_byte"] = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), n=len(v)) for k, v in surv.items()}
    R["delta_norm_by_dist"] = {}
    for dd in range(4, 15):
        m = d == dd
        if m.sum() > 50:
            R["delta_norm_by_dist"][dd] = dict(n=int(m.sum()), delta14=float(np.median(nrm[m, 14])),
                                               delta_at_word_end=float(np.median(nrm[m, e_[m]])),
                                               cost=float(((lpo[m, y[m]] - lpb[m, y[m]]) / LN2).mean()))
    # write / transport / read factors
    wr = nrm[ar, e_]
    tp = nrm[:, 14] / np.maximum(wr, 1e-12)
    dl = (lpo[ar, c] - lpb[ar, c]) / LN2
    rd_ = dl / np.maximum(nrm[:, 14], 1e-12)
    R["factors"] = dict(write=float(np.median(wr)), transport=float(np.median(tp)), read=float(np.median(rd_)),
                        dlogp_c=float(dl.mean()))
    # ---- transfer matrices, Lyapunov spectrum, eigenvalues
    Ms = transfer_mats(A, emb)
    uni = UNIGRAM
    Mbar = np.einsum("x,xij->ij", uni, Ms)
    ids = {ch: i for i, ch in enumerate(VOC)}
    lowers = [ids[ch] for ch in "abcdefghijklmnopqrstuvwxyz"]
    Mlow = np.einsum("x,xij->ij", uni[lowers] / uni[lowers].sum(), Ms[lowers])
    def eigs(M):
        w = np.linalg.eigvals(M)
        w = w[np.argsort(-np.abs(w))]
        return (np.abs(w[:8]) / np.abs(w[0])).round(4).tolist()
    R["eig_rel"] = dict(Mbar=eigs(Mbar), M_space=eigs(Ms[ids[" "]]), M_lower_mean=eigs(Mlow), M_newline=eigs(Ms[ids["\n"]]),
                        M_period=eigs(Ms[ids["."]]))
    seq = load_val_stream(20000)
    lyap, Qly = lyapunov(Ms, seq, k=16)
    R["lyapunov_rel"] = (lyap - lyap[0]).round(4).tolist()
    R["memory_bytes_from_gap12"] = float(1 / max(lyap[0] - lyap[1], 1e-9))
    # ---- subspace overlaps: delta subspace vs Tucker legs of A, B readout, Lyapunov slow subspace
    U, SV = hosvd(A)
    Q4 = Vt[:4].T
    Q8 = Vt[:8].T
    def energy_by_rank(Q, Ub):
        e = ((Ub.T @ Q) ** 2).sum(1)
        return e / e.sum()
    eo, ei = energy_by_rank(Q8, U[2]), energy_by_rank(Q8, U[0])
    bands = [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64)]
    R["delta8_energy_in_Aout_bands"] = {f"{a_}-{b_}": float(eo[a_:b_].sum()) for a_, b_ in bands}
    R["delta8_energy_in_Ain_bands"] = {f"{a_}-{b_}": float(ei[a_:b_].sum()) for a_, b_ in bands}
    Hgen = np.asarray(F["fwd_states"](*pj, jnp.asarray(Xg))[0])[:, 14]
    eg = ((U[2].T @ Hgen.T) ** 2).sum(1)
    eg = eg / eg.sum()
    R["state_energy_in_Aout_bands"] = {f"{a_}-{b_}": float(eg[a_:b_].sum()) for a_, b_ in bands}
    Hc = Hgen - Hgen.mean(0)
    egc = ((U[2].T @ Hc.T) ** 2).sum(1)
    egc = egc / egc.sum()
    R["state_var_in_Aout_bands"] = {f"{a_}-{b_}": float(egc[a_:b_].sum()) for a_, b_ in bands}
    R["Aout_sv_rel"] = (SV[2] / SV[2][0]).round(4)[[0, 3, 7, 15, 31, 63]].tolist()
    Bc = B - B.mean(1, keepdims=True)
    ub, sb, _ = np.linalg.svd(Bc, full_matrices=False)
    eb = ((ub.T @ Q8) ** 2).sum(1)
    eb = eb / eb.sum()
    R["delta8_energy_in_B_bands"] = {f"{a_}-{b_}": float(eb[a_:b_].sum()) for a_, b_ in bands}
    R["readout_gain_delta_vs_state"] = float(np.linalg.norm(Q8.T @ Bc) / np.sqrt(8) / (np.linalg.norm(Hc @ Bc) / np.linalg.norm(Hc)))
    R["delta4_in_lyap_top8"] = float(np.linalg.norm(Qly[:, :8].T @ Q4) ** 2 / 4)
    R["delta4_in_lyap_2to9"] = float(np.linalg.norm(Qly[:, 1:9].T @ Q4) ** 2 / 4)
    R["delta4_in_lyap_top8_random_expect"] = 8 / 64
    # ---- necessity: project out S_k (delta PCs / Lyapunov / Aout bands / random) at all positions (gap) or at spaces only
    Xb_ = S["Pb_X"]
    sp_ids = [ids[ch] for ch in (" ", "\n", ".", ",", '"', "!", "?")]
    def run_abl(X, Q, policy):
        if policy == "all":
            m = np.ones(X.shape, bool)
            m[:, 15] = False
        else:
            m = np.isin(X, sp_ids)
            m[:, 15] = False
        return batched(lambda *a: MF["fwd_ablate"](*a), pj + [jnp.asarray(Q)], X, bs=16000) if False else \
            np.concatenate([np.asarray(MF["fwd_ablate"](*pj, jnp.asarray(X[a:a + 12000]), jnp.asarray(Q), jnp.asarray(m[a:a + 12000])))
                            for a in range(0, len(X), 12000)])
    base_gen = _bits(np.asarray(F["fwd"](*pj, jnp.asarray(Xg))), Yg).mean()
    full = copy_metrics(lpo[te], lpb[te], y[te], c[te])
    nec = {}
    cands = {}
    for k in (1, 2, 3, 4, 6, 8, 12, 16):
        cands[f"delta_k{k}"] = Vt[:k].T
    for k in (2, 4, 8):
        cands[f"gap_k{k}"] = Vg[:k].T
        cands[f"lyap2_k{k}"] = Qly[:, 1:1 + k]
        cands[f"random_k{k}"] = np.linalg.qr(rng.standard_normal((A.shape[0], k)))[0]
        cands[f"Aout_top{k}"] = U[2][:, :k]
        cands[f"Aout_tail{k}"] = U[2][:, -k:]
    for name, Q in cands.items():
        for pol in ("all", "spaces"):
            lo_ = run_abl(S["P_X"][te], Q, pol)
            lb_ = run_abl(Xb_[te], Q, pol)
            m = copy_metrics(lo_, lb_, y[te], c[te])
            lg = _bits(run_abl(Xg, Q, pol), Yg).mean()
            nec[f"{name}/{pol}"] = dict(copy_left=m["cost"] / full["cost"], dlogp_c_left=m["dlogp_c"] / full["dlogp_c"],
                                        local_cost_bits=float(lg - base_gen))
    R["ablation"] = nec
    R["generic_bits"] = float(base_gen)
    # ---- binding vs priming: crossed edits
    R["binding"] = binding_tests(pj, S, F, lpo, lpb)
    return R


def byte_class_arr():
    out = []
    for ch in VOC:
        if ch in (" ",):
            out.append("space")
        elif ch == "\n":
            out.append("newline")
        elif ch.isascii() and ch.islower():
            out.append("lower")
        elif ch.isascii() and ch.isupper():
            out.append("upper")
        elif ch in ".!?":
            out.append("sent_end")
        elif ch in ',;:-"\'':
            out.append("punct")
        else:
            out.append("other")
    return np.array(out)


def transfer_mats(A, emb):
    L = np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return np.einsum("xj,ijk->xik", L, A)


_VAL = None


def load_val_stream(n):
    import data as D
    arrs, _ = D.load_text()
    return arrs["val"][100000:100000 + n].astype(np.int64)


def dec(x):
    return "".join({"\n": "¶", "<eos>": "▮"}.get(VOC[b], VOC[b] if VOC[b].isprintable() else "▯") for b in x)


def binding_tests(pj, S, F, lpo, lpb):
    """crossed edits on the P contexts (final capital C, earlier word 'C a ...'):
    arbitrary continuation 'C b ...' (b random lowercase != a) -> does p(b) rise after the final C (vs the same edit with the
    earlier capital broken)? split by the familiarity of the word-initial bigram 'Cb' in train; conflict 'C a ... C b ... C'."""
    jnp = F["jnp"]
    rng = np.random.default_rng(5)
    X, Xb, I, y, c = S["P_X"], S["Pb_X"], S["P_i"], S["P_Y"].astype(np.int64), S["P_c"].astype(np.int64)
    n = len(X)
    ar = np.arange(n)
    ids = {ch: i for i, ch in enumerate(VOC)}
    lowers = np.array([ids[ch] for ch in "abcdefghijklmnopqrstuvwxyz"])
    b = np.array([rng.choice(lowers[lowers != c[j]]) for j in range(n)])
    Xe, Xeb = X.copy(), Xb.copy()
    Xe[ar, I + 1] = b
    Xeb[ar, I + 1] = b
    le = batched(F["fwd"], pj, Xe)
    leb = batched(F["fwd"], pj, Xeb)
    db = (le[ar, b] - leb[ar, b]) / LN2
    dc = (lpo[ar, c] - lpb[ar, c]) / LN2
    fam = WI_BIGRAM[X[:, 15], b]  # count of words starting 'C b' in train
    out = dict(dlogp_copy_orig=float(dc.mean()), dlogp_b_arbitrary=float(db.mean()), transfer_ratio=float(db.mean() / dc.mean()))
    # capital priming: does an earlier 'C b..' (b arbitrary) raise the familiar continuations of C (top word-initial bigram)?
    topc = np.argmax(WI_BIGRAM[X[:, 15]] * IS_LOWER[None, :], 1)
    ok = topc != b
    out["dlogp_top_continuation_after_arbitrary"] = float(((le[ar, topc] - leb[ar, topc]) / LN2)[ok].mean())
    out["dlogp_copy_byte_after_arbitrary"] = float(((le[ar, c] - leb[ar, c]) / LN2).mean())
    qs = [0, 10, 1000, 1e12]
    out["by_familiarity"] = {}
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (fam >= lo) & (fam < hi)
        out["by_familiarity"][f"count[{lo:g},{hi:g})"] = dict(n=int(m.sum()), dlogp_b=float(db[m].mean()) if m.any() else None)
    # earlier word familiar name vs not
    pool = S["P_pool"]
    out["orig_dlogp_c_pool_names"] = float(dc[pool].mean())
    out["orig_dlogp_c_other_words"] = float(dc[~pool].mean())
    # conflict: another lowercase word start j (space before, 2 letters) -> 'C b', b != a
    rows, js, bs = [], [], []
    for j in range(n):
        x = X[j]
        cand = [k for k in range(1, 13) if x[k - 1] == ids[" "] and x[k] in lowers and x[k + 1] in lowers and not (I[j] - 1 <= k <= I[j] + S["P_Lw"][j])]
        if not cand:
            continue
        k = cand[rng.integers(len(cand))]
        xx = x.copy()
        xx[k] = x[15]
        bb = rng.choice(lowers[lowers != c[j]])
        xx[k + 1] = bb
        rows.append(j)
        js.append(k)
        bs.append(bb)
    rows, js, bs = np.array(rows), np.array(js), np.array(bs)
    lc = batched(F["fwd"], pj, np.stack([X[r] for r in rows]) if len(rows) else X[:0])
    for nm, xx in (("conflict", None),):
        pass
    Xc_ = X[rows].copy()
    Xc_[np.arange(len(rows)), js] = X[rows, 15]
    Xc_[np.arange(len(rows)), js + 1] = bs
    lc = batched(F["fwd"], pj, Xc_)
    pa, pb_ = lc[np.arange(len(rows)), c[rows]], lc[np.arange(len(rows)), bs]
    newer = js > I[rows]
    out["conflict"] = dict(n=int(len(rows)), a_wins_when_a_more_recent=float((pa > pb_)[~newer].mean()),
                           a_wins_when_b_more_recent=float((pa > pb_)[newer].mean()),
                           dlogp_a_vs_single=float(((pa - lpo[rows, c[rows]]) / LN2).mean()))
    return out


# ============================================================================================ trajectories (ckpt subset)
def ckpt_subset(run, n=32, t_min=4000):
    ck = [c for c in ckpts_of(run) if c[0] >= t_min]
    if len(ck) <= n:
        return ck
    lt = np.log10([c[0] for c in ck])
    tg = np.linspace(lt[0], lt[-1], n)
    idx = sorted(set(int(np.argmin(np.abs(lt - t))) for t in tg))
    return [ck[i] for i in idx]


def traj_run(run, n=32):
    """write / transport / read factors, binding, swap, spectra and per-direction ablations over a log-spaced ckpt subset."""
    F = model_fns()
    jnp = F["jnp"]
    S = load_sets()
    Xg, Yg = generic_set()
    seq = load_val_stream(4000)
    y, c, I, Lw = S["P_Y"].astype(np.int64), S["P_c"].astype(np.int64), S["P_i"], S["P_Lw"]
    ar = np.arange(len(y))
    d = 15 - I
    e_ = np.minimum(I + Lw, 14)
    ids = {ch: i for i, ch in enumerate(VOC)}
    rows = []
    for st, fn in ckpt_subset(run, n):
        p = load_p(fn)
        A, B, emb, h0 = p
        pj = [jnp.asarray(a) for a in p]
        ms = mech_state(p, S, F, None, None)
        Ho, _, lpo = ms["P"]
        Hb, _, lpb = ms["Pb"]
        nrm = np.linalg.norm(Ho - Hb, axis=2)
        dl = (lpo[ar, c] - lpb[ar, c]) / LN2
        r = dict(step=st, **copy_metrics(lpo, lpb, y, c))
        r["write"] = float(np.median(nrm[ar, e_]))
        r["transport"] = float(np.median(nrm[:, 14] / np.maximum(nrm[ar, e_], 1e-12)))
        r["read"] = float(np.median(dl / np.maximum(nrm[:, 14], 1e-12)))
        r["dlogp_c_by_d"] = {int(k): float(dl[d == k].mean()) for k in range(4, 15)}
        r["cost_by_d"] = {int(k): float(((lpo[ar, y] - lpb[ar, y]) / LN2)[d == k].mean()) for k in range(4, 15)}
        r["dlogp_c_pool"] = float(dl[S["P_pool"]].mean())
        r["dlogp_c_other"] = float(dl[~S["P_pool"]].mean())
        # survival per byte class
        cls = byte_class_arr()
        sv = {}
        for t in range(2, 15):
            m = t > e_
            v = np.log(nrm[m, t] + 1e-12) - np.log(nrm[m, t - 1] + 1e-12)
            for cl in ("space", "lower", "sent_end", "punct"):
                mm = cls[S["P_X"][m, t]] == cl
                sv.setdefault(cl, []).extend(v[mm].tolist())
        r["survival"] = {k: float(np.mean(v)) for k, v in sv.items() if v}
        # binding / swap
        bt = binding_tests(pj, S, F, lpo, lpb)
        r["binding"] = {k: bt[k] for k in ("dlogp_b_arbitrary", "dlogp_top_continuation_after_arbitrary", "dlogp_copy_byte_after_arbitrary")}
        r["binding"]["conflict_a_wins_b_recent"] = bt["conflict"]["a_wins_when_b_more_recent"]
        si, c2 = S["S_idx"], S["S_c2"].astype(np.int64)
        lps = batched(F["fwd"], pj, S["S_X"])
        c1 = c[si]
        js = np.arange(len(si))
        r["swap"] = dict(dlogp_c1=float(((lps[js, c1] - lpo[si, c1]) / LN2).mean()), dlogp_c2=float(((lps[js, c2] - lpo[si, c2]) / LN2).mean()))
        # spectra
        Ms = transfer_mats(A, emb)
        ly, _ = lyapunov(Ms, seq, k=4)
        r["lyap_gap"] = float(ly[0] - ly[1])
        w = np.linalg.eigvals(Ms[ids[" "]])
        w = np.sort(np.abs(w))[::-1]
        r["eig_space_rel2"] = float(w[1] / w[0])
        Mbar = np.einsum("x,xij->ij", UNIGRAM, Ms)
        w = np.sort(np.abs(np.linalg.eigvals(Mbar)))[::-1]
        r["eig_mbar_rel2"] = float(w[1] / w[0])
        r["generic_bits"] = float(_bits(np.asarray(F["fwd"](*pj, jnp.asarray(Xg))), Yg).mean())
        rows.append(r)
        log(run, st, f"cost {r['cost']:.3f} write {r['write']:.3f} transport {r['transport']:.3f} read {r['read']:.3f} "
                     f"arb {r['binding']['dlogp_b_arbitrary']:.3f} swap {r['swap']['dlogp_c2']:.3f} lyap_gap {r['lyap_gap']:.3f}")
    return rows


# ---------------------------------------------------------------------------------------------- parameter side
def param_fns(F):
    jax, jnp = F["jax"], F["jnp"]

    def C_copy(p, Xo, Xb, y):
        lo = F["fwd"](*p, Xo)
        lb = F["fwd"](*p, Xb)
        ar = jnp.arange(y.shape[0])
        return jnp.mean(lo[ar, y] - lb[ar, y]) / LN2

    def L_gen(p, X, y):
        lp = F["fwd"](*p, X)
        return -jnp.mean(lp[jnp.arange(y.shape[0]), y]) / LN2

    return dict(gC=jax.jit(jax.value_and_grad(C_copy)), gL=jax.jit(jax.value_and_grad(L_gen)))


def ablate_param(p, kind, Q):
    """remove span(Q) from one leg / factor of the parameters."""
    A, B, emb, h0 = (np.array(x) for x in p)
    if kind == "A_in":
        A = A - np.einsum("ia,ajk->ijk", Q @ Q.T, A)
    elif kind == "A_leg":
        A = A - np.einsum("ja,iak->ijk", Q @ Q.T, A)
    elif kind == "A_out":
        A = A - np.einsum("ija,ak->ijk", A, Q @ Q.T)
    elif kind == "emb":   # directions of the centred embedding (columns space R^{d-1})
        mu = emb.mean(0)
        emb = mu + (emb - mu) - (emb - mu) @ Q @ Q.T
    elif kind == "B":     # state directions of the centred readout
        Bm = B.mean(1, keepdims=True)
        B = Bm + (B - Bm) - Q @ Q.T @ (B - Bm)
    return [A, B, emb, h0]


def bases_of(p):
    A, B, emb, h0 = p
    U, _ = hosvd(A)
    ue = np.linalg.svd(emb - emb.mean(0), full_matrices=False)[2].T
    ub = np.linalg.svd(B - B.mean(1, keepdims=True), full_matrices=False)[0]
    return {"A_in": U[0], "A_leg": U[1], "A_out": U[2], "emb": ue, "B": ub}


def param_run(run, n_abl=10, n_win=40):
    F = model_fns()
    jnp = F["jnp"]
    PF = param_fns(F)
    S = load_sets()
    Xg, Yg = generic_set()
    Xo, Xb = jnp.asarray(S["P_X"]), jnp.asarray(S["Pb_X"])
    y = jnp.asarray(S["P_Y"].astype(np.int32))
    Xgj, ygj = jnp.asarray(Xg), jnp.asarray(Yg.astype(np.int32))
    out = dict(ablation=[], windows=[])
    abl_fn = os.path.join(CACHE, f"param_abl_{run}.json")
    if os.path.exists(abl_fn):
        out["ablation"] = json.load(open(abl_fn))
    # (1) per-direction ablation over a ckpt subset
    for st, fn in ckpt_subset(run, n_abl, t_min=8000) if not out["ablation"] else []:
        p = load_p(fn)
        pj = [jnp.asarray(a) for a in p]
        C0 = float(PF["gC"](pj, Xo, Xb, y)[0])
        L0 = float(PF["gL"](pj, Xgj, ygj)[0])
        bs = bases_of(p)
        rec = dict(step=st, C=C0, L=L0, dirs={})
        for kind, U in bs.items():
            dC, dL = [], []
            for j in range(U.shape[1]):
                q = [jnp.asarray(a) for a in ablate_param(p, kind, U[:, j:j + 1])]
                dC.append(float(PF["gC"](q, Xo, Xb, y)[0]) - C0)
                dL.append(float(PF["gL"](q, Xgj, ygj)[0]) - L0)
            rec["dirs"][kind] = dict(dC=dC, dL=dL)
        out["ablation"].append(rec)
        allC = np.concatenate([np.array(v["dC"]) for v in rec["dirs"].values()])
        log(run, "ablation", st, f"C {C0:.3f}", "most copy-reducing", np.round(np.sort(allC)[:5], 3).tolist())
    json.dump(out["ablation"], open(abl_fn, "w"))
    # (2) windowed update attribution (first order, trapezoid gradients)
    ck = ckpt_subset(run, n_win, t_min=4000)
    fin = load_p(ck[-1][1])
    Ufin = bases_of(fin)
    prev = None
    for st, fn in ck:
        p = load_p(fn)
        pj = [jnp.asarray(a) for a in p]
        C, gC = PF["gC"](pj, Xo, Xb, y)
        L, gL = PF["gL"](pj, Xgj, ygj)
        cur = dict(step=st, p=p, C=float(C), L=float(L), gC=[np.asarray(g) for g in gC], gL=[np.asarray(g) for g in gL])
        if prev is not None:
            out["windows"].append(window_attr(prev, cur, Ufin))
            w = out["windows"][-1]
            log(run, "window", prev["step"], st, f"dC {w['dC']:.4f} lin {w['dC_lin']:.4f}", "top3 share A_out", w["legs"]["A_out"]["C_top3_share"])
        prev = cur
    return out


def window_attr(a, b, Ufin):
    dth = [pb - pa for pa, pb in zip(a["p"], b["p"])]
    gC = [(x + y) / 2 for x, y in zip(a["gC"], b["gC"])]
    gL = [(x + y) / 2 for x, y in zip(a["gL"], b["gL"])]
    names = ["A", "B", "emb", "h0"]
    w = dict(t0=a["step"], t1=b["step"], dC=b["C"] - a["C"], dL=b["L"] - a["L"],
             dC_lin=float(sum((g * x).sum() for g, x in zip(gC, dth))), dL_lin=float(sum((g * x).sum() for g, x in zip(gL, dth))),
             by_tensor={nm: dict(C=float((g * x).sum()), L=float((h * x).sum())) for nm, g, h, x in zip(names, gC, gL, dth)})
    dA, gA, hA = dth[0], gC[0], gL[0]
    w["legs"] = {}
    for l, nm in ((0, "A_in"), (1, "A_leg"), (2, "A_out")):
        M = np.moveaxis(dA, l, 0).reshape(dA.shape[l], -1)
        G = np.moveaxis(gA, l, 0).reshape(dA.shape[l], -1)
        H = np.moveaxis(hA, l, 0).reshape(dA.shape[l], -1)
        u, sv, vt = np.linalg.svd(M, full_matrices=False)
        aC = np.einsum("ir,ij,rj->r", u, G, vt) * sv
        aL = np.einsum("ir,ij,rj->r", u, H, vt) * sv
        o = np.argsort(-aC)
        tot = aC.sum()
        w["legs"][nm] = dict(C_attr=aC.round(6).tolist(), L_attr=aL.round(6).tolist(), sv=sv.round(6).tolist(),
                             C_top1_share=float(aC[o[0]] / tot) if tot > 0 else None,
                             C_top3_share=float(aC[o[:3]].sum() / tot) if tot > 0 else None,
                             u_top=[u[:, o[k]].round(5).tolist() for k in range(3)])
    # fixed final Tucker basis: attribution per (in-band, out-band) block and per out direction
    U0, U1, U2 = Ufin["A_in"], Ufin["A_leg"], Ufin["A_out"]
    tC = np.einsum("ijk,ia,jb,kc->abc", gA, U0, U1, U2, optimize=True)
    tD = np.einsum("ijk,ia,jb,kc->abc", dA, U0, U1, U2, optimize=True)
    tL = np.einsum("ijk,ia,jb,kc->abc", hA, U0, U1, U2, optimize=True)
    eC, eL = tC * tD, tL * tD
    bands = [(0, 4), (4, 8), (8, 16), (16, 32), (32, 64)]
    w["fixed_blocks_C"] = [[float(eC[a0:a1, :, c0:c1].sum()) for c0, c1 in bands] for a0, a1 in bands]
    w["fixed_blocks_L"] = [[float(eL[a0:a1, :, c0:c1].sum()) for c0, c1 in bands] for a0, a1 in bands]
    w["fixed_out_dir_C"] = eC.sum((0, 1)).round(6).tolist()
    w["fixed_in_dir_C"] = eC.sum((1, 2)).round(6).tolist()
    w["fixed_leg_dir_C"] = eC.sum((0, 2)).round(6).tolist()
    for nm, U, g, x in (("emb", Ufin["emb"], gC[2], dth[2]), ("B", Ufin["B"], gC[1], dth[1])):
        if nm == "emb":
            w["fixed_emb_dir_C"] = ((g @ U) * (x @ U)).sum(0).round(6).tolist()
        else:
            w["fixed_B_dir_C"] = ((U.T @ g) * (U.T @ x)).sum(1).round(6).tolist()
    return w


# ============================================================================================ analysis of the sweep (CPU)
class Sweep:
    def __init__(self, run):
        d = os.path.join(CACHE, run)
        self.run = run
        pr = json.load(open(os.path.join(d, "progress.json")))
        done = np.array(pr["done"])
        self.ix = np.where(done)[0]
        self.steps = np.array(pr["steps"], float)[self.ix]
        self.T = len(self.steps)
        self.tau = np.log10(np.maximum(self.steps, 1.0))
        self.lpc = np.load(os.path.join(d, "lpc.npy"), mmap_mode="r")
        lpy_all = np.load(os.path.join(d, "lpy.npy"), mmap_mode="r")
        fin = np.array([bool(np.isfinite(lpy_all[i]).all()) for i in self.ix])
        if not fin.all():
            log(run, "skipping", int((~fin).sum()), "non-finite checkpoints (steps", np.array(pr["steps"])[self.ix[~fin]][:5].tolist(), "...)")
        self.ix = self.ix[fin]
        self.steps = np.array(pr["steps"], float)[self.ix]
        self.T = len(self.steps)
        self.tau = np.log10(np.maximum(self.steps, 1.0))
        self.lpy = lpy_all[self.ix] / LN2
        self.sl = {k: tuple(v) for k, v in json.load(open(os.path.join(d, "blocks.json")))["sl"].items()} if \
            os.path.exists(os.path.join(d, "blocks.json")) else iv_matrix(load_sets())[1]
        rj = os.path.join(RESULTS, run, "result.json")
        self.cfg = json.load(open(rj))["cfg"] if os.path.exists(rj) else json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))

    def blk(self, nm, rows=None, t=None):
        a, b = self.sl[nm]
        idx = self.ix if t is None else self.ix[t]
        x = self.lpc[idx, a:b] if rows is None else self.lpc[idx][..., a:b, :][..., rows, :]
        return np.asarray(x, np.float32)

    def y(self, nm):
        a, b = self.sl[nm]
        return self.lpy[:, a:b]

    def lp_at(self, nm, cols):
        """log2 p of a per-context byte (cols [N]) over time [T, N] from the centred log-probs."""
        a, b = self.sl[nm]
        out = np.zeros((self.T, b - a), np.float32)
        for k, i in enumerate(self.ix):
            z = np.asarray(self.lpc[i, a:b], np.float32)
            m = z.max(1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
            out[k] = (z[np.arange(b - a), cols] - lse) / LN2
        return out

    def t_first(self):
        g = self.y("G").mean(1)
        return int(np.argmax(g > g[0] + 0.02 * abs(g[0]) + 0.02))


def smooth_log(y, tau, grid, sig=0.04):
    W = np.exp(-(grid[:, None] - tau[None, :]) ** 2 / (2 * sig ** 2))
    W /= W.sum(1, keepdims=True)
    return y @ W.T if y.ndim == 2 else W @ y


def t_at_level(y, steps, level):
    """first step where y >= level (linear interpolation), None if never."""
    ok = np.where(y >= level)[0]
    if not len(ok):
        return None
    i = ok[0]
    if i == 0:
        return float(steps[0])
    f = (level - y[i - 1]) / max(y[i] - y[i - 1], 1e-12)
    return float(10 ** (np.log10(steps[i - 1]) + f * (np.log10(steps[i]) - np.log10(steps[i - 1]))))


def tq_curve(y, steps, ref=None, qs=(0.1, 0.5, 0.9)):
    """t10/t50/t90 of the rise towards ref (default: the final value), measured after the curve's minimum."""
    ref = y[-1] if ref is None else ref
    i0 = int(np.argmin(y))
    out = {}
    for q in qs:
        lev = y[i0] + q * (ref - y[i0])
        t = t_at_level(y[i0:], steps[i0:], lev) if ref > y[i0] else None
        out[f"t{int(q * 100)}"] = t
    return out


def sigmoid_fit1(y, tau):
    """y(tau) ~ b + a / (1 + exp(-(tau - m) / w)) (least squares) -> a, m (log10 step), w (dex), r2."""
    from scipy.optimize import curve_fit
    f = lambda t, b, a, m, w: b + a / (1 + np.exp(-(t - m) / w))
    best = None
    for m0 in np.linspace(tau[0], tau[-1], 9):
        for w0 in (0.05, 0.2, 0.5):
            try:
                pr, _ = curve_fit(f, tau, y, p0=[y[0], y[-1] - y[0], m0, w0], bounds=([-5, -5, tau[0] - 1, 0.005], [5, 5, tau[-1] + 1.5, 3]), maxfev=4000)
            except Exception:
                continue
            r = ((f(tau, *pr) - y) ** 2).sum()
            if best is None or r < best[0]:
                best = (r, pr)
    if best is None:
        return None
    r, pr = best
    return dict(b=float(pr[0]), a=float(pr[1]), m=float(pr[2]), t_mid=float(10 ** pr[2]), w_dex=float(pr[3]),
                r2=float(1 - r / max(((y - y.mean()) ** 2).sum(), 1e-12)), mid_beyond_end=bool(pr[2] > tau[-1]))


def context_features(S):
    I, Lw, X = S["P_i"], S["P_Lw"], S["P_X"]
    n = len(I)
    words = S["P_word"]
    top_words = [w for w, _ in sorted(zip(*np.unique(words, return_counts=True)), key=lambda t: -t[1])[:40]]
    gap = np.array([dec(X[j, I[j] + Lw[j]:15]) for j in range(n)])
    ug, cg = np.unique(gap, return_counts=True)
    topg = set(ug[np.argsort(-cg)[:30]])
    f = dict(X=np.array([VOC[x] for x in X[:, 15]]), c=np.array([VOC[x] for x in S["P_c"]]), d=15 - I, Lw=Lw,
             word=np.array([w if w in top_words else "other" for w in words]), pool=S["P_pool"].astype(int),
             hit=(S["P_Y"] == S["P_c"]).astype(int), y=np.array([VOC[x] for x in S["P_Y"]]),
             gap=np.array([g if g in topg else "other" for g in gap]),
             sent_in_gap=np.array([any(ch in g for ch in ".!?") for g in gap]).astype(int),
             b14=np.array([dec([x]) for x in X[:, 14]]), b13=np.array([dec([x]) for x in X[:, 13]]))
    return f


def eta2(x, cat, min_n=30):
    u, inv, cnt = np.unique(cat, return_inverse=True, return_counts=True)
    keep = cnt >= min_n
    remap = np.where(keep, np.cumsum(keep) - 1, keep.sum())
    g = remap[inv]
    G = g.max() + 1
    nn = np.bincount(g, minlength=G).astype(float)
    sm = np.bincount(g, x, minlength=G)
    m = x.mean()
    tot = ((x - m) ** 2).sum()
    if tot <= 0 or len(x) < 3:
        return 0.0
    e = ((sm[nn > 0] ** 2 / nn[nn > 0]).sum() - len(x) * m ** 2) / tot
    ch = (G - 1) / (len(x) - 1)
    return float((e - ch) / (1 - ch))


def describe_mask(mask, f, top=4):
    """features most enriched in a context subset (lift of feature values, >= 3% of the subset)."""
    out = {}
    for k, v in f.items():
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        c1 = np.bincount(inv[mask], minlength=len(u))
        p1, p0 = c1 / max(mask.sum(), 1), cnt / len(v)
        lift = np.where(c1 >= max(5, 0.03 * mask.sum()), p1 / p0, 0)
        o = np.argsort(-lift)[:top]
        # mutual information of membership with the feature (bits)
        mi = 0.0
        for a_, nb in ((c1, mask.sum()), (cnt - c1, len(v) - mask.sum())):
            pa = a_ / len(v)
            ok = pa > 0
            mi += float((pa[ok] * np.log2(pa[ok] / (cnt[ok] / len(v) * nb / len(v)))).sum())
        out[k] = dict(mi=mi, lifts=[f"{u[i]} x{lift[i]:.1f} ({100 * p1[i]:.0f}%)" for i in o if lift[i] > 1.2])
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["mi"])[:5])


class _RD:  # duck type for unsup_quanta window / sigmoid helpers
    def __init__(self, steps, i0):
        self.steps, self.T, self.tau, self._i0 = steps, len(steps), np.log10(np.maximum(steps, 1.0)), i0

    def t_first(self):
        return self._i0


def function_side(sw, f, S, n_clusters=(2, 3, 4, 5, 6, 8)):
    """label-free decomposition of the copy-effect trajectory E_t = lp(P) - lp(Pb) (centred, contexts x 73) and clustering
    of the per-context copy-cost curves."""
    import unsup_quanta as UQ
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    T, N = sw.T, sw.sl["P"][1] - sw.sl["P"][0]
    out = {}
    # Gram of E_t (uniform metric on centred log-probs)
    K = np.zeros((T, T))
    cs = 1500
    for a in range(0, N, cs):
        E = (np.asarray(sw.lpc[sw.ix, sw.sl["P"][0] + a:sw.sl["P"][0] + min(a + cs, N)], np.float32) -
             np.asarray(sw.lpc[sw.ix, sw.sl["Pb"][0] + a:sw.sl["Pb"][0] + min(a + cs, N)], np.float32)).reshape(T, -1).astype(np.float64)
        K += E @ E.T
    K = 0.5 * (K + K.T)
    i0 = sw.t_first()
    rd = _RD(sw.steps, i0)
    _eigh = np.linalg.eigh

    def robust_eigh(M):
        M = 0.5 * (np.asarray(M, np.float64) + np.asarray(M, np.float64).T)
        try:
            return _eigh(M)
        except np.linalg.LinAlgError:
            import scipy.linalg as sl
            return sl.eigh(M + 1e-12 * np.trace(M) / len(M) * np.eye(len(M)), driver="evr")
    UQ.np.linalg.eigh = robust_eigh
    out["effect_norm"] = np.sqrt(np.maximum(np.diag(K), 0) / N).round(4).tolist()
    W = UQ.window_pcs(rd, K, width=0.12, stride=0.05, min_n=5)
    comps = UQ.window_components(rd, K, W, thr=0.8, anchor=0.5)
    out["window_dominance"] = [dict(c=float(10 ** w["c"]), dom=w["dom"], speed=w["speed"]) for w in W]
    out["window_components"] = [dict(lo=c_["lo"], hi=c_["hi"], n_windows=len(c_["windows"]), dom=c_["dom"],
                                     net_in_span=c_["net_in_span"]) for c_ in comps]
    sf = UQ.sigmoid_fit(rd, K, Kmax=6)
    out["sigmoid_explained"] = np.round(sf["explained"], 4).tolist()
    out["sigmoid_pca_bound"] = np.round(sf["pca_bound"], 4).tolist()
    Kuse = int(min(6, max(1, np.searchsorted(sf["explained"], 0.95) + 1)))
    Cf, m, w_ = UQ.sigmoid_components(rd, sf, Kuse)
    # materialise components g_k = sum_t C_kt E_t  [K, N, 73]
    G = np.zeros((Kuse, N, 73), np.float32)
    for a in range(0, N, cs):
        E = (np.asarray(sw.lpc[sw.ix, sw.sl["P"][0] + a:sw.sl["P"][0] + min(a + cs, N)], np.float32) -
             np.asarray(sw.lpc[sw.ix, sw.sl["Pb"][0] + a:sw.sl["Pb"][0] + min(a + cs, N)], np.float32))
        G[:, a:a + cs] = np.einsum("kt,tnv->knv", Cf.astype(np.float32), E)
    comp = []
    c_ = S["P_c"].astype(int)
    for k in range(Kuse):
        U_, s_, Vt = np.linalg.svd(G[k].astype(np.float64), full_matrices=False)
        a, b = U_[:, 0] * s_[0], Vt[0]
        # orient: copy byte raised on average
        sgn = np.sign((G[k][np.arange(N), c_]).mean() + 1e-12)
        gc = G[k][np.arange(N), c_] - G[k].mean(1)  # component's push on the copy byte, per context
        rn = np.linalg.norm(G[k], axis=1)
        e2 = {kk: eta2(rn, v) for kk, v in f.items()}
        e2c = {kk: eta2(gc, v) for kk, v in f.items()}
        top = np.argsort(-rn)[: N // 10]
        mask = np.zeros(N, bool)
        mask[top] = True
        bo = np.argsort(-b * np.sign(a.sum() + 1e-12))
        comp.append(dict(t_mid=float(10 ** m[k]), width_dex=float(w_[k]), norm=float(np.linalg.norm(G[k]) / np.sqrt(N)),
                         rank1_frac=float(s_[0] ** 2 / (s_ ** 2).sum()), copy_push_mean=float(gc.mean()),
                         copy_push_hit=float(gc[f["hit"] == 1].mean()), frac_norm2_top10pct=float((rn[top] ** 2).sum() / (rn ** 2).sum()),
                         eta2_norm=dict(sorted(e2.items(), key=lambda kv: -kv[1])[:4]),
                         eta2_copy_push=dict(sorted(e2c.items(), key=lambda kv: -kv[1])[:4]),
                         top10pct_enrichment=describe_mask(mask, f), bytes_up=[VOC[i] for i in bo[:8]], bytes_down=[VOC[i] for i in bo[::-1][:8]],
                         examples=[dec(S["P_X"][j]) + "→" + VOC[S["P_Y"][j]] for j in top[:6]]))
    out["sigmoid_components"] = comp
    out["K_used"] = Kuse
    # ---- per-context cost curves: clustering by shape (no prior grouping)
    cost = sw.y("P") - sw.y("Pb")  # [T, N] bits gained on the true next byte by having the earlier capital
    grid = np.linspace(np.log10(max(sw.steps[i0], 1000)), sw.tau[-1], 60)
    cur = smooth_log(cost.T.astype(np.float64), sw.tau, grid)  # [N, G]
    fin = cur[:, -5:].mean(1)
    sel = np.abs(fin) > 0.3
    shape = cur[sel] / np.abs(fin[sel])[:, None]
    res = {}
    rng = np.random.default_rng(0)
    sub = rng.choice(sel.sum(), min(4000, sel.sum()), replace=False)
    best = None
    for k in n_clusters:
        km = KMeans(k, n_init=4, random_state=0).fit(shape)
        res[k] = float(silhouette_score(shape[sub], km.labels_[sub]))
        if best is None or res[k] > res[best[0]]:
            best = (k, km)
    out["cluster_silhouette"] = res
    lab = np.full(N, -1)
    lab[sel] = best[1].labels_
    cl = []
    for kk in range(best[0]):
        m_ = lab == kk
        mc = cur[m_].mean(0)
        ref = mc[-1]
        q = {}
        for qq in (0.1, 0.5, 0.9):
            lvl = mc.min() + qq * (ref - mc.min())
            hit = np.where(mc >= lvl)[0] if ref > mc.min() else []
            q[f"t{int(qq * 100)}"] = float(10 ** grid[hit[0]]) if len(hit) else None
        cen = cur[m_] - mc
        typ = np.where(m_)[0][np.argsort((cen ** 2).sum(1))[:6]]
        cl.append(dict(n=int(m_.sum()), final_bits=float(ref), min_bits=float(mc.min()), **q,
                       curve12=mc[np.linspace(0, len(grid) - 1, 12).astype(int)].round(3).tolist(),
                       enrich=describe_mask(m_, f), examples=[dec(S["P_X"][j]) + "→" + VOC[S["P_Y"][j]] for j in typ]))
    out["clusters"] = sorted(cl, key=lambda r: r["t50"] or 1e9)
    out["cluster_grid12"] = (10 ** grid[np.linspace(0, len(grid) - 1, 12).astype(int)]).round(0).tolist()
    out["n_clustered"] = int(sel.sum())
    out["frac_sel_negative"] = float((fin[sel] < 0).mean())
    return out


def unit_curves(sw, f, S, Sd):
    """secondary view: copy cost / dlogp(copy byte) by name, capital, copy byte, distance; t at fixed levels; sigmoid fits."""
    cost = sw.y("P") - sw.y("Pb")
    c_ = S["P_c"].astype(int)
    dlc = sw.lp_at("P", c_) - sw.lp_at("Pb", c_)
    out = {}
    tau = sw.tau
    for key in ("word", "X", "c", "d", "gap"):
        u, cnt = np.unique(f[key], return_counts=True)
        rows = {}
        for val, n in zip(u, cnt):
            if n < 80 or val == "other":
                continue
            m = f[key] == val
            yc = cost[:, m].mean(1)
            yl = dlc[:, m].mean(1)
            ys = smooth_log(yc.astype(np.float64), tau, tau, 0.05)
            r = dict(n=int(n), final_cost=float(ys[-1]), final_dlogp_c=float(yl[-1]), hit=float(f["hit"][m].mean()),
                     t_level={str(l): t_at_level(ys, sw.steps, l) for l in (0.05, 0.1, 0.2, 0.4)}, **tq_curve(ys, sw.steps))
            sf = sigmoid_fit1(ys[sw.steps >= 8000], tau[sw.steps >= 8000])
            r["sigmoid"] = sf
            rows[str(val)] = r
        out[key] = rows
    yall = smooth_log(cost.mean(1).astype(np.float64), tau, tau, 0.05)
    out["all"] = dict(final=float(yall[-1]), t_level={str(l): t_at_level(yall, sw.steps, l) for l in (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)},
                      **tq_curve(yall, sw.steps), sigmoid=sigmoid_fit1(yall[sw.steps >= 8000], tau[sw.steps >= 8000]),
                      curve=[(float(s_), float(v)) for s_, v in zip(sw.steps[::6], yall[::6])])
    # controls, mismatch, depth, local quantum per capital
    out["controls_K_cost_final"] = float((sw.y("K") - sw.y("Kb"))[-5:].mean())
    pm = Sd["P_c"][Sd["Pm_idx"]].astype(int)
    dm = sw.lp_at("Pm", pm) - sw.lp_at("Pmb", pm)
    out["mismatch_dlogp_c"] = [(float(s_), float(v)) for s_, v in zip(sw.steps[::6], dm.mean(1)[::6])]
    out["mismatch_dlogp_c_final"] = float(dm[-5:].mean())
    out["match_dlogp_c_final"] = float(dlc[-5:].mean())
    out["match_dlogp_c"] = [(float(s_), float(v)) for s_, v in zip(sw.steps[::6], dlc.mean(1)[::6])]
    dD = sw.lp_at("D", Sd["D_l"].astype(int)) - sw.lp_at("Db", Sd["D_l"].astype(int))
    out["depth3_dlogp_l"] = [(float(s_), float(v)) for s_, v in zip(sw.steps[::6], dD.mean(1)[::6])]
    out["depth3_cost_final"] = float((sw.y("D") - sw.y("Db"))[-5:].mean())
    # local bigram quantum per capital: bits on the byte after a word-initial capital (generic contexts)
    gX = Sd["G_X"][:, 15]
    gy = -sw.y("G")
    loc = {}
    for x in np.unique(gX):
        m = gX == x
        if m.sum() < 80:
            continue
        yy = smooth_log(gy[:, m].mean(1).astype(np.float64), tau, tau, 0.05)
        drop = yy[0] - yy
        loc[VOC[x]] = dict(n=int(m.sum()), final_bits=float(yy[-1]), t50_drop=t_at_level(drop, sw.steps, 0.5 * drop[-1]),
                           t90_drop=t_at_level(drop, sw.steps, 0.9 * drop[-1]))
    out["local_after_capital"] = loc
    return out


# ============================================================================================ data-side signal per unit
def data_signal(corpus=None):
    """train-side copy statistics per earlier word / capital / distance: count (per byte), hit rate P(next = copy byte),
    word-initial-bigram baseline p(copy byte | X), and the gain of an ideal copy mixture over the bigram (bits/context)."""
    import data as D
    a = D.load_text()[0]["train"] if corpus is None else np.load(os.path.join(ROOT, "data", "corpora", corpus + ".npz"))["train"]
    V = len(VOC)
    caps = np.array([len(ch) == 1 and ch.isascii() and ch.isupper() for ch in VOC])
    bnd = np.zeros(V, bool)
    for ch in (" ", "\n", '"', "<eos>"):
        bnd[VOC.index(ch)] = True
    isl = np.array([len(ch) == 1 and ch.isascii() and ch.isalpha() for ch in VOC])
    pp = np.arange(18, len(a))
    pp = pp[caps[a[pp - 1]] & bnd[a[pp - 2]]]
    W = a[pp[:, None] + np.arange(-16, 0)]
    i_ = np.arange(1, 12)
    same = bnd[W[:, i_ - 1]] & (W[:, i_] == W[:, 15:16]) & IS_LOWER[W[:, i_ + 1]]
    has = same.any(1)
    I = (11 - np.argmax(same[:, ::-1], 1))[has]
    W, pp = W[has], pp[has]
    n = len(pp)
    X, c, y = W[:, 15], W[np.arange(n), I + 1], a[pp]
    # word strings (letters from I)
    L = np.zeros(n, int)
    for k in range(10):
        ok = (I + k < 15) & isl[W[np.arange(n), np.minimum(I + k, 15)]] & (L == k)
        L[ok] += 1
    keys = np.zeros((n, 10), np.uint8)
    for k in range(10):
        keys[:, k] = np.where(k < L, W[np.arange(n), np.minimum(I + k, 15)], 0)
    uk, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    words = np.array(["".join(VOC[x] for x in row if x) for row in uk])
    big = WI_BIGRAM.astype(np.float64) + 0.01
    pb = big / big.sum(1, keepdims=True)
    hit = (y == c)
    out = dict(n_contexts=int(n), bytes=int(len(a)), hit=float(hit.mean()))

    def unit(m):
        h = hit[m].mean()
        pbc = pb[X[m], c[m]]
        pby = pb[X[m], y[m]]
        pcopy = np.where(hit[m], h + (1 - h) * pbc, (1 - h) * pby / np.maximum(1 - pbc, 1e-9))
        g = np.log2(np.maximum(pcopy, 1e-12)) - np.log2(pby)
        return dict(n=int(m.sum()), freq_per_byte=float(m.sum() / len(a)), hit=float(h), p_bigram_copy=float(pbc.mean()),
                    gain_bits=float(g.mean()), sigma=float(m.sum() / len(a) * g.mean()),
                    corr_signal=float(m.sum() / len(a) * (h - pbc.mean())))
    out["word"] = {}
    for j in np.argsort(-cnt)[:80]:
        out["word"][words[j]] = unit(inv == j)
    out["X"] = {VOC[x]: unit(X == x) for x in np.unique(X) if (X == x).sum() >= 200}
    d = 15 - I
    out["d"] = {int(k): unit(d == k) for k in range(4, 15)}
    out["word_d"] = {}
    for j in np.argsort(-cnt)[:30]:
        for k in (4, 5, 6):
            m = (inv == j) & (d == k)
            if m.sum() >= 100:
                out["word_d"][f"{words[j]}|{k}"] = unit(m)
    return out


# ============================================================================================ timing law
T_FIRST = {"r3_a2_chi64_eps0.1_lr0.02": 8000, "r3_a2_chi64_eps0.03_lr0.02": 12500, "r3_a2_chi64_eps0.01_lr0.02": 15700}
EPS = {"r3_a2_chi64_eps0.1_lr0.02": 0.1, "r3_a2_chi64_eps0.03_lr0.02": 0.03, "r3_a2_chi64_eps0.01_lr0.02": 0.01}


def _fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    A_ = np.vstack([x[ok], np.ones(ok.sum())]).T
    co, res, *_ = np.linalg.lstsq(A_, y[ok], rcond=None)
    pred = A_ @ co
    r2 = 1 - ((y[ok] - pred) ** 2).sum() / max(((y[ok] - y[ok].mean()) ** 2).sum(), 1e-12)
    from scipy.stats import spearmanr
    return dict(slope=float(co[0]), icpt=float(co[1]), r2=float(r2), n=int(ok.sum()), spearman=float(spearmanr(x[ok], y[ok])[0]))


def timing_law(FS, DS):
    """per-name onset vs data signal (1/sigma law?) and vs eps; fixed-level eps fits; prerequisite order."""
    ref = "r3_a2_chi64_eps0.1_lr0.02"
    out = {}
    U = {r: FS[r]["units"] for r in FS}
    names = [w for w, r in U[ref]["word"].items() if w in DS["word"] and r["final_cost"] > 0.1 and DS["word"][w]["hit"] > 0.4]
    rows = []
    for w in names:
        sig = DS["word"][w]
        row = dict(word=w, n_ctx=U[ref]["word"][w]["n"], sigma=sig["sigma"], freq=sig["freq_per_byte"], gain=sig["gain_bits"],
                   corr_signal=sig["corr_signal"])
        lev = 0.5 * U[ref]["word"][w]["final_cost"]
        for r in U:
            if w not in U[r]["word"]:
                continue
            uw = U[r]["word"][w]
            row[f"final|{EPS.get(r, r)}"] = uw["final_cost"]
            row[f"t50|{EPS.get(r, r)}"] = uw["t50"]
            row[f"t01|{EPS.get(r, r)}"] = uw["t_level"]["0.1"]
            row[f"sig_mid|{EPS.get(r, r)}"] = (uw["sigmoid"] or {}).get("t_mid")
            row[f"sig_w|{EPS.get(r, r)}"] = (uw["sigmoid"] or {}).get("w_dex")
        rows.append(row)
    out["names"] = rows
    for key in ("t50|0.1", "t01|0.1", "sig_mid|0.1"):
        xs = [np.log10(r["sigma"]) if r["sigma"] > 0 else np.nan for r in rows]
        ys = [np.log10(r[key]) if r.get(key) else np.nan for r in rows]
        out[f"fit_log_{key}_vs_log_sigma"] = _fit_line(xs, ys)
        xs = [np.log10(r["freq"]) for r in rows]
        out[f"fit_log_{key}_vs_log_freq"] = _fit_line(xs, ys)
    # eps dependence per name (t at 0.1 bits) and of the whole effect at fixed absolute levels
    rat = {}
    for e in (0.03, 0.01):
        v = [r[f"t01|{e}"] / r["t01|0.1"] for r in rows if r.get(f"t01|{e}") and r.get("t01|0.1")]
        rat[str(e)] = dict(median=float(np.median(v)) if v else None, n=len(v), predicted_log_ratio=float(np.log(1 / e) / np.log(10)))
    out["name_t01_ratio_vs_eps0.1"] = rat
    lv = {}
    for l in ("0.02", "0.05", "0.1", "0.15", "0.2", "0.25"):
        ts = {EPS[r]: U[r]["all"]["t_level"].get(l) for r in U if r in EPS}
        if all(ts.values()) and len(ts) == 3:
            x = [np.log(1 / e) for e in ts]
            y = [ts[e] for e in ts]
            f_ = _fit_line(x, y)
            age = {str(e): ts[e] - T_FIRST[[r for r in EPS if EPS[r] == e][0]] for e in ts}
            lv[l] = dict(t={str(e): ts[e] for e in ts}, fit_t_vs_log1eps=f_, post_escape_age=age)
        else:
            lv[l] = dict(t={str(e): ts[e] for e in ts})
    out["fixed_levels"] = lv
    # prerequisite: local quantum after capital X vs copy onset for X
    pre = {}
    for x, r in U[ref]["X"].items():
        loc = U[ref]["local_after_capital"].get(x)
        if loc and r["final_cost"] > 0.05:
            pre[x] = dict(copy_t05=r["t_level"]["0.05"], copy_t50=r["t50"], local_t50=loc["t50_drop"], local_t90=loc["t90_drop"])
    out["prerequisite_by_capital"] = pre
    return out


# ============================================================================================ synthetic copy task
def build_synth(n_bytes=60_000_000, seed=3, short=False):
    """copy_synth: lines '<Name> w w. <Name> w w\n' where Name = random capital + 2 random lowercase letters drawn FRESH for
    every line (no name can be memorised: predicting the repeat's letters requires binding / copying) and w = random words from
    the 300 most frequent lowercase TinyStories words (1-3 words per gap). Copy gain of an ideal copier: log2(26) bits on each of
    the two letters after the repeated capital."""
    import corpora as C
    rng = np.random.default_rng(seed)
    W, ln, cnt = C.word_inventory(C.ARRS["train"], min_count=50, max_len=7)
    o = np.argsort(-cnt)[:300]
    words = [bytes(C.BYTES[W[i, :ln[i]]]).decode() for i in o]
    pw = cnt[o] / cnt[o].sum()
    U, L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"
    out = {}
    for split, nb in (("train", n_bytes), ("val", 4_000_000), ("test", 4_000_000)):
        parts, tot = [], 0
        while tot < nb:
            k = 20000
            caps = rng.integers(0, 26, k)
            l2 = rng.integers(0, 26, (k, 2))
            g1 = rng.integers(1, 4, k)
            g2 = rng.integers(1, 4, k)
            wi = rng.choice(len(words), (k, 6), p=pw)
            for j in range(k):
                nm = U[caps[j]] + L[l2[j, 0]] + L[l2[j, 1]]
                a_ = " ".join(words[x] for x in wi[j, :g1[j]])
                b_ = " ".join(words[x] for x in wi[j, 3:3 + g2[j]])
                line = f"{nm} {a_}. {nm} {b_}.\n" if not short else f"{nm}. {nm} {b_}.\n"
                parts.append(line)
                tot += len(line)
        txt = "".join(parts).encode()
        out[split] = np.array([C.ID[chr(b)] for b in range(256) if chr(b) in C.ID] and [0], np.uint8)
        lut = np.zeros(256, np.uint8)
        for ch, i in C.ID.items():
            if len(ch) == 1 and ord(ch) < 128:
                lut[ord(ch)] = i
        out[split] = lut[np.frombuffer(txt, np.uint8)]
    cname = "copy_synth5" if short else "copy_synth"
    meta = dict(name=cname, description=build_synth.__doc__ + (" SHORT variant: '<Name>. <Name> w w.' (capital distance 5)." if short else ""),
                sizes={k: int(len(v)) for k, v in out.items()})
    np.savez(os.path.join(C.OUT, cname + ".npz"), train=out["train"], val=out["val"], test=out["test"], meta=np.array(json.dumps(meta)))
    log("synth", meta["sizes"], C.decode(out["val"][:300]))


SYNTH_RUNS = (("r3_c_synth_eps0.1", 0.1), ("r3_c_synth_eps0.01", 0.01), ("r3_c_synth5_eps0.1", 0.1), ("r3_c_synth5_eps0.01", 0.01),
              ("r3_c_synth5lr01_eps0.1", 0.1), ("r3_c_synth5lr01_eps0.01", 0.01))  # lr 0.02 synth5 runs diverged at the copy onset


def train_synth():
    import subprocess
    base = json.load(open(os.path.join(RESULTS, "r3_a2_chi64_eps0.1_lr0.02", "result.json")))["cfg"]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "OMP_NUM_THREADS": "4"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for name, eps in SYNTH_RUNS:
        if os.path.exists(os.path.join(RESULTS, name, "result.json")):
            continue
        cfg = dict(base, name=name, corpus="copy_synth5" if "synth5" in name else "copy_synth", init_scale=eps, steps=200000, ckpt_every=2000, ckpt_dense=[250, 20000], ckpts=60)
        if "lr01" in name:
            cfg.update(lr=0.01, steps=300000, ckpt_every=3000, ckpt_dense=[250, 40000])
        t0 = time.time()
        with open(os.path.join(ROOT, "logs", f"{name}.log"), "a") as f:
            rc = subprocess.run([PY, "train.py", json.dumps(cfg)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        log("trained", name, "rc", rc, f"{(time.time() - t0) / 60:.1f} min")


def synth_eval(run, n=6000):
    """copy contexts of the synthetic task: window ends at the repeated capital; break = first capital replaced."""
    F = model_fns()
    jnp = F["jnp"]
    z = np.load(os.path.join(ROOT, "data", "corpora", ("copy_synth5" if "synth5" in run else "copy_synth") + ".npz"))
    b = z["val"].astype(np.int32)
    caps = np.array([len(ch) == 1 and ch.isascii() and ch.isupper() for ch in VOC])
    pp = np.flatnonzero(caps[b[17:-2]]) + 18  # target positions (byte after a capital)
    pp = pp[(b[pp - 2] == VOC.index(" "))]
    W = b[pp[:, None] + np.arange(-16, 0)]
    has = (W[:, :14] == W[:, 15:16]).any(1) & (np.arange(len(pp)) >= 0)
    first = np.argmax(W[:, :14] == W[:, 15:16], 1)
    sel = np.flatnonzero(has & (first >= 0))[:n]
    X, I, Y = W[sel], first[sel], b[pp[sel]]
    rng = np.random.default_rng(0)
    Xb = X.copy()
    for j in range(len(X)):
        Xb[j, I[j]] = rng.choice([c for c in np.flatnonzero(caps) if c != X[j, 15]])
    # second letter (2 bytes after): extend windows by the true next byte
    X2 = np.concatenate([X[:, 1:], Y[:, None]], 1)
    Xb2 = np.concatenate([Xb[:, 1:], Y[:, None]], 1)
    Y2 = b[pp[sel] + 1]
    rows = []
    for st, fn in ckpts_of(run):
        pj = [jnp.asarray(a) for a in load_p(fn)]
        lo, lb = batched(F["fwd"], pj, X), batched(F["fwd"], pj, Xb)
        lo2, lb2 = batched(F["fwd"], pj, X2), batched(F["fwd"], pj, Xb2)
        ar = np.arange(len(Y))
        rows.append(dict(step=st, cost1=float(((lo[ar, Y] - lb[ar, Y]) / LN2).mean()), bits1=float(-(lo[ar, Y] / LN2).mean()),
                         cost2=float(((lo2[ar, Y2] - lb2[ar, Y2]) / LN2).mean()), bits2=float(-(lo2[ar, Y2] / LN2).mean()),
                         d_median=float(np.median(15 - I))))
    return rows


# ============================================================================================ assemble copymech.json
def _ld(name):
    fn = os.path.join(CACHE, name)
    return json.load(open(fn)) if os.path.exists(fn) else None


def param_summary(P, n_top=6):
    out = dict(ablation=[], windows=[])
    for rec in P["ablation"]:
        items = []
        for kind, v in rec["dirs"].items():
            for j, (dc, dl) in enumerate(zip(v["dC"], v["dL"])):
                items.append((dc, dl, kind, j))
        items.sort()
        C = rec["C"]
        spec = [(k, j, dc, dl) for dc, dl, k, j in items if dc < -0.25 * max(C, 0.05) and dl < 0.02]
        out["ablation"].append(dict(step=rec["step"], C=C, L=rec["L"],
                                    top=[dict(dir=f"{k}[{j}]", dC=round(dc, 4), dL=round(dl, 4)) for dc, dl, k, j in items[:n_top]],
                                    n_dirs_kill25pct_cheap=len(spec), cheap=[f"{k}[{j}] dC {dc:.3f} dL {dl:.3f}" for k, j, dc, dl in spec[:6]],
                                    median_abs_dC=float(np.median([abs(i[0]) for i in items]))))
    prev_u = None
    for w in P["windows"]:
        r = dict(t0=w["t0"], t1=w["t1"], dC=w["dC"], dC_lin=w["dC_lin"], dL=w["dL"], dL_lin=w["dL_lin"],
                 by_tensor={k: round(v["C"], 5) for k, v in w["by_tensor"].items()})
        for leg in ("A_in", "A_leg", "A_out"):
            g = w["legs"][leg]
            a = np.array(g["C_attr"])
            r[leg] = dict(top1=g["C_top1_share"], top3=g["C_top3_share"], n_eff=float(a.sum() ** 2 / max((a ** 2).sum(), 1e-30)) if a.sum() > 0 else None)
        u = np.array(w["legs"]["A_out"]["u_top"][0])
        r["A_out_top_cos_prev"] = float(abs(u @ prev_u)) if prev_u is not None else None
        prev_u = u
        fb = np.array(w["fixed_blocks_C"])
        r["fixed_blocks_C"] = fb.round(5).tolist()
        r["fixed_out_dir_C_top"] = [int(i) for i in np.argsort(-np.array(w["fixed_out_dir_C"]))[:5]]
        out["windows"].append(r)
    # time course of the fixed-basis attribution per out direction: how bounded is each direction's contribution?
    if P["windows"]:
        M = np.array([w["fixed_out_dir_C"] for w in P["windows"] if w["t0"] >= 10000])  # [W, chi] (after the first-escape window, where 1st order fails)
        tot = M.sum(0)
        cum = np.cumsum(M, 0)
        steps = np.array([w["t1"] for w in P["windows"] if w["t0"] >= 10000], float)
        dirs = []
        for k in np.argsort(-tot)[:8]:
            if tot[k] <= 0:
                continue
            c = cum[:, k] / tot[k]
            t10 = steps[np.argmax(c >= 0.1)]
            t90 = steps[np.argmax(c >= 0.9)]
            dirs.append(dict(out_dir=int(k), share=float(tot[k] / tot[tot > 0].sum()), t10=float(t10), t90=float(t90),
                             width_dex=float(np.log10(t90 / t10))))
        out["fixed_out_dirs"] = dirs
        out["fixed_out_share_top5"] = float(np.sort(tot)[::-1][:5].sum() / max(tot[tot > 0].sum(), 1e-12))
        out["total_dC_lin"] = float(sum(w["dC_lin"] for w in P["windows"]))
        out["total_dC"] = float(sum(w["dC"] for w in P["windows"]))
        bt = {k: float(sum(w["by_tensor"][k]["C"] for w in P["windows"])) for k in P["windows"][0]["by_tensor"]}
        out["dC_by_tensor"] = bt
    return out


def assemble():
    out = dict(corpora=_ld("corpora.json"), mechanism={}, trajectory={}, function_side={}, parameter_side={}, interventions={})
    if out["corpora"]:
        for k in ("copy_randnames", "copy_fixednames"):
            out["corpora"][k].pop("sample", None)
    for r in SGD_RUNS + ADAM_RUNS + FINALS + [c["name"] for c in train_cfgs()] + [x[0] for x in RANK_RUNS]:
        m = _ld(f"mech_{r}.json")
        if m:
            out["mechanism"][r] = m
        t = _ld(f"traj_{r}.json")
        if t:
            out["trajectory"][r] = t
        f = _ld(f"fside_{r}.json")
        if f:
            out["function_side"][r] = f
        pr = _ld(f"param_{r}.json")
        if pr:
            out["parameter_side"][r] = param_summary(pr)
    out["timing"] = _ld("timing.json")
    ds = _ld("datasig.json")
    if ds:
        out["data_signal"] = {k: dict(n_contexts=v["n_contexts"], hit=v["hit"], d=v["d"], X=v["X"],
                                      word={w: v["word"][w] for w in list(v["word"])[:40]}) for k, v in ds.items()}
    out["synth"] = _ld("synth.json")
    out["own_corpus"] = _ld("own_corpus.json")
    out["_notes"] = NOTES + auto_notes(out)
    json.dump(out, open(OUT, "w"), default=float)
    log("wrote", OUT, len(out["_notes"]), "notes")


NOTES = [
    "[data] train copy contexts (last byte a word-initial capital X, same capital started a word 4-14 bytes earlier, followed by a lowercase letter): 149.6k (0.10% of bytes), next byte = copy byte 67%; ideal-copy gain over the word-initial bigram 1.38/1.32/1.34 bits per context at d=5/6/7 (n 51k/26k/12k), 0.5-0.8 at d>=8; Tim 27.6k contexts (gain 0.92), Tom 15.9k, Sue 8.2k, Spot 5.6k (gain 2.5).",
    "[corpora] copy_randnames: 1.31M name tokens (4.4% of words; 136k of 183k stories) = name types seen >= 2x in a story, replaced consistently per story by uniform draws from a 246-name pool: H(2nd letter | capital) on name tokens 1.10 -> 1.98 bits, val copy hit rate 0.674 -> 0.762; copy_fixednames: every such name -> 'Zoe' (hit 0.97, H 0); bytes +0.9% / -0.4%.",
    "[SGD eps=0.1 final] the effect is SHORT-RANGE: copy cost by capital distance d=4/5/6/7/8-14 = +0.41/+0.77/+0.31/-0.06/|<=0.05| bits although the data gain at d=7 equals d=5 (1.34 vs 1.38 bits); 50% of the copy set (and most of the effect) is 'Name. N' (gap '. ': 0.52 bits); same cut-off for eps 0.03/0.01 (d=7: +0.03).",
    "[SGD eps=0.1 final] NOT binding: writing an arbitrary 2nd letter b into the earlier word gives dlogp(b) = -1.03 bits after the final capital (eps 0.01: -0.91; Adam chi=128: -0.39) vs +0.22 for the real copy byte; familiar pool names +0.44 vs other earlier words -0.23; swapping familiar names works (Tim->Tom: p(o) +1.10 bits, p(i) -1.25; preference for the original 2nd letter 84% -> 56%); in a conflict 'C a .. C b .. C' (b arbitrary) a wins 94-96% whichever is more recent: lexical priming by familiar names, gated by the final capital (dlogp(copy byte) +0.18 if the final capital matches vs -1.99 if it is replaced).",
    "[SGD eps=0.1 final] storage: the orig-minus-broken state difference before the final capital has participation ratio 11 (eps 0.01: 5.7; Adam chi=128: 18); patching its top 1/8 PCs into the broken run restores 54%/70% of the copy cost (random 1-d: 3%); patching the top 16 back after a Tim->Tom swap restores 49%; its energy across A_out singular bands (0-4/4-8/8-16/16-32/32-64: .07/.05/.14/.24/.50) mirrors the generic state variance (.15/.08/.14/.21/.43): no special Tucker alignment; overlap with the slow Lyapunov subspace (dirs 2-9) 0.16 vs 0.125 random.",
    "[SGD eps=0.1 final] necessity: projecting the top-1 difference direction out at spaces/punctuation leaves 20% of the copy (eps 0.01: 5%) at 0.03 (0.05) bits generic cost, but a RANDOM 2-d projection at the same positions also leaves only 14% at 0.05 bits, and nothing removes >= 70% at < 0.01 bits: a fragile, distributed fading memory, not a dedicated slot.",
    "[SGD eps=0.1 final] persistence: Lyapunov gap lambda1-lambda2 = 0.26 nats/byte (memory 3.8 bytes; eps 0.01 4.0; Adam chi=128 9.3); survival of the name difference per byte (log ratio): lowercase -0.22, space -0.36, punct -0.63, newline -0.64, sentence end -0.78; second |eigenvalue| of M_space 0.83, of the mean M 0.80.",
    "[SGD eps=0.1 trajectory] write x transport x read: median |delta| at the end of the earlier word 0.11 (13k) -> 0.36 (400k), transport to the read point 0.23 -> 0.55, read (dlogp copy byte per unit |delta|) reaches ~1.0 by 160k and plateaus; space survival -1.09 (13k) -> -0.37, mean-M 2nd |eig| 0.48 -> 0.79, Lyapunov gap 0.54 -> 0.26 nats: the late growth is a slowly lengthening memory (write + transport), the read-out is in place early.",
    "[SGD eps=0.1 trajectory] transient generic copying: at the first quanta (9.8k) the earlier capital hurts (cost -0.42 bits); 11-17k an arbitrary-continuation copy appears (dlogp(b) +0.39..+0.55; eps 0.03 +0.92 at 19k; name swap +0.5..+0.7) and is unlearned by 25-30k (-0.8..-1.3), while familiar-name copying regrows slowly (swap -0.13 at 32k -> +1.10 at 400k); same sequence at eps 0.03/0.01, shifted.",
    "[sub-mechanisms] per-name units (eps 0.1): Tim (n=2181) is one sharp step: t50 15k, sigmoid width 0.06 dex (0.02 at eps 0.03), final 0.70 bits; Sam 19k, Sue 28k, Ben 39k, Spot 62k (width 0.34 dex, final 1.18 bits), Max 92k; by distance the curves are NESTED: t(0.1 bits) for d=4/5/6 = 10.5k/15.7k/73k (eps 0.03: 16k/24k/120k; eps 0.01: 20k/32k/162k), d>=7 never.",
    "[timing law] per-name onset vs data signal sigma = freq x ideal copy gain (11 names): log t50 vs log sigma slope +0.03 (r2 0.00, Spearman 0.03), vs log freq -0.28 (r2 0.11): no 1/sigma law (slope -1 expected).",
    "[timing law] eps: per-name t(0.1 bits) ratios eps0.03/eps0.1 1.89, eps0.01/eps0.1 3.05 (median; log(1/eps) predicts 1.52/2.00); whole effect at fixed absolute levels: 0.02 bits at 16.0k/25.1k/34.0k (linear in log 1/eps, r2 0.9996, 7.8k steps per e-fold; 8.0k/12.6k/18.3k after the first loss drop), 0.1 bits at 69k/116k/95k, 0.2 bits at 162k/195k/161k: the onset inherits the log(1/eps) delay of the early escapes, the growth beyond ~0.05 bits is eps-independent within noise.",
    "[prerequisite] the copy for capital T starts (0.05 bits) at 14.9k, after T's local next-byte quantum (t90 11.7k); S 35k vs 15.9k; L 12.2k vs t50 9.3k: copying follows the local letter quanta of its capital.",
    "[interventions] r3_c_base (eps 0.1 recipe, fresh 1.2M-step run): copy cost on the original-val copy set (8k own sample) 0.26 @396k -> 0.32 @688k -> 0.37 @1.2M (12k set: 0.39; d=5 0.96): still rising ~log-linearly, no saturation; arbitrary-continuation suppression weakens (-1.03 @400k -> -0.62), familiar swap grows (1.14 -> 1.45 bits).",
    "[interventions] copy_randnames (story names -> uniform random pool names): copying does NOT form faster or stronger. Own-corpus copy contexts at 1.2M: randnames model 0.072 bits vs base model 0.076 bits on the same contexts (d=5 0.18 vs 0.50); on original val 0.17 vs 0.37; arbitrary-continuation transfer +0.04 (no binding), familiar swap 0.02 (name-specific associations gone).",
    "[interventions] copy_fixednames (all story names -> 'Zoe'): copy cost 0.05 bits on its own corpus and on original val (0.04 at 800k vs base 0.26): no copying when it is useless; but the persistence statistics develop identically in all three corpora (Lyapunov gap 0.54 -> 0.26 nats; final memory 4.2/4.0/3.8 bytes base/randnames/fixednames), while the read strength differs (0.92 / 0.32 / 0.39): the memory is generic (driven by other non-local structure), the copy-specific part is the name-specific read-out association.",
    "[rank test] continuation from 22.5k with A's state legs held at rank 32 (fixed subspaces from 22.5k, or top-32 recomputed every 50 steps; the two are indistinguishable): copy cost 0.008 @25k -> 0.09 @100k -> 0.19 @200k -> 0.20 @400k vs free control (same code, r=64) 0.05 -> 0.13 -> 0.22 -> 0.30 (= original run 0.32); generic bits 1.50 vs 1.26; memory 2.6 vs 3.9 bytes (Lyapunov gap stuck at 0.38 vs 0.26 nats); d=5 0.51 vs 0.69, d=6 0.12 vs 0.31: two thirds of the copy forms with NO new Tucker directions after 22.5k (reorganisation inside a frozen 32-dim state space); the deficit is the shorter memory (long-distance part).",
    "[depend.json, parallel study] a seed change shifts per-name late memory growth by up to 0.9 dex (so per-name late timings are seed-level noisy), and scaling only the S embedding row at init moves all S-name memories (onset 34.8k -> 103k at x0.1, -> 17.7k at x3) without moving S's local quantum or other names (|shift| <= 0.07 dex): consistent with the circuit, in which the capital's transfer map M_S both writes the name trace (at the earlier S) and gates the read (at the final S).",
    "[revision] vs the interim: (i) destroying the name prior does NOT speed copying (it slows it), and the synthetic fresh-name task shows whether true binding can form at all (see synth notes); (ii) copying needs no new rank (rank-32 continuation keeps 2/3 of it); (iii) per-name timing scatter is comparable to seed noise, so the 'staggered per-name units' are weak evidence; (iv) the stable picture: generic fading memory (persistence tuned slowly and identically across corpora) x name-specific read-out associations learned at a rate set by each name's statistics.",
]


def auto_notes(o):
    N = []
    for r, F in o["function_side"].items():
        U, Fs = F["units"], F["fside"]
        comps = ", ".join(f"{c['t_mid'] / 1000:.1f}k (w {c['width_dex']:.2f} dex, copy push {c['copy_push_mean']:+.2f})" for c in Fs["sigmoid_components"])
        N.append(f"[{r}] function side: copy-effect trajectory E_t (12k contexts x 73) explained by 1/2/4 logistic-in-log-t components "
                 f"{Fs['sigmoid_explained'][0]:.2f}/{Fs['sigmoid_explained'][1]:.2f}/{Fs['sigmoid_explained'][3]:.2f} (PCA bound "
                 f"{Fs['sigmoid_pca_bound'][0]:.2f}/{Fs['sigmoid_pca_bound'][1]:.2f}/{Fs['sigmoid_pca_bound'][3]:.2f}); components {comps}; "
                 f"window PC1 dominance early {Fs['window_dominance'][0]['dom']:.2f} -> late {np.mean([w['dom'] for w in Fs['window_dominance'][-5:]]):.2f}.")
        cl = "; ".join(f"n={c['n']} final {c['final_bits']:+.2f} bits t50 {(c['t50'] or 0) / 1000:.0f}k" for c in Fs["clusters"])
        N.append(f"[{r}] per-context copy-cost curves (|final| > 0.3 bits, n={Fs['n_clustered']}): best k-means k={max(Fs['cluster_silhouette'], key=Fs['cluster_silhouette'].get)} "
                 f"(silhouette {max(Fs['cluster_silhouette'].values()):.2f}): {cl}.")
        dd = ", ".join(f"d={d} {v['final_cost']:+.2f}" for d, v in U["d"].items() if int(d) <= 9)
        N.append(f"[{r}] copy cost by distance (bits, end): {dd}; t(0.1 bits) d=4/5/6: "
                 + "/".join(f"{(U['d'][k]['t_level']['0.1'] or float('nan')) / 1000:.0f}k" for k in ("4", "5", "6") if k in U["d"])
                 + f"; matched-capital vs mismatched final capital dlogp(copy byte) {U['match_dlogp_c_final']:+.2f} vs {U['mismatch_dlogp_c_final']:+.2f} bits; "
                 f"non-copy controls (break another earlier capital) {U['controls_K_cost_final']:+.3f} bits; 3rd-letter copy {U['depth3_cost_final']:+.3f} bits.")
    base = o["trajectory"].get("r3_a2_chi64_eps0.1_lr0.02")
    for r in [c["name"] for c in train_cfgs()] + [x[0] for x in RANK_RUNS]:
        if r not in o["mechanism"] or r not in o["trajectory"]:
            continue
        m, tr = o["mechanism"][r], o["trajectory"][r]
        def at(rows, st):
            j = int(np.argmin([abs(x["step"] - st) for x in rows]))
            return rows[j]
        pts = [st for st in (25000, 50000, 100000, 200000, 400000, 800000, 1200000) if st <= tr[-1]["step"] * 1.01]
        cmp = "; ".join(f"{st // 1000}k {at(tr, st)['cost']:+.2f}" + (f" (base {at(base, st)['cost']:+.2f})" if base and st <= base[-1]["step"] * 1.01 else "") for st in pts)
        N.append(f"[{r}] copy cost on the ORIGINAL-val copy set over training: {cmp}; final: cost {m['copy']['cost']:.3f} bits, "
                 f"arbitrary-continuation transfer dlogp(b) {m['binding']['dlogp_b_arbitrary']:+.2f} (orig copy {m['binding']['dlogp_copy_orig']:+.2f}), "
                 f"pool names {m['binding']['orig_dlogp_c_pool_names']:+.2f} vs other words {m['binding']['orig_dlogp_c_other_words']:+.2f}, "
                 f"name swap dlogp(new 2nd letter) {m['name_swap']['dlogp_c2']:+.2f}; Lyapunov memory {m['memory_bytes_from_gap12']:.1f} bytes; "
                 f"generic bits {m['generic_bits']:.3f}.")
    if o.get("synth"):
        for r, rows in o["synth"].items():
            c1 = np.array([x["cost1"] for x in rows])
            st = np.array([x["step"] for x in rows], float)
            fin = c1[-3:].mean()
            t10 = st[np.argmax(c1 >= 0.1 * fin)] if fin > 0.05 else None
            t50 = st[np.argmax(c1 >= 0.5 * fin)] if fin > 0.05 else None
            t90 = st[np.argmax(c1 >= 0.9 * fin)] if fin > 0.05 else None
            N.append(f"[{r}] synthetic fresh-name copy (binding required): copy gain on the 1st letter after the repeated capital {fin:.2f} bits "
                     f"(ideal log2 26 = 4.70), 2nd letter {np.mean([x['cost2'] for x in rows[-3:]]):.2f}; t10/t50/t90 "
                     + (f"{t10 / 1000:.0f}k/{t50 / 1000:.0f}k/{t90 / 1000:.0f}k (width {np.log10(t90 / max(t10, 1)):.2f} dex)" if t10 else "n/a")
                     + f"; median capital distance {rows[-1]['d_median']:.0f}.")
    for r, P in o["parameter_side"].items():
        if not P.get("windows"):
            continue
        sh = [w["A_out"]["top3"] for w in P["windows"] if w["A_out"]["top3"] is not None and w["dC"] > 0.005]
        N.append(f"[{r}] parameter side: first-order window attribution sums to {P['total_dC_lin']:.3f} vs actual {P['total_dC']:.3f} bits; "
                 f"by tensor " + ", ".join(f"{k} {v:+.3f}" for k, v in P["dC_by_tensor"].items()) +
                 f"; in windows with copy gain > 0.005 the top-3 SVD components of dA (out leg) carry median {np.median(sh) if sh else float('nan'):.2f} of it; "
                 f"fixed final-basis out directions: top-5 share {P['fixed_out_share_top5']:.2f}, top dirs " +
                 ", ".join(f"#{d['out_dir']} {d['share']:.2f} ({d['t10'] / 1000:.0f}k-{d['t90'] / 1000:.0f}k, {d['width_dex']:.2f} dex)" for d in P["fixed_out_dirs"][:4]))
        last = P["ablation"][-1]
        N.append(f"[{r}] single-direction ablations at {last['step']}: C={last['C']:.3f}; most copy-reducing " +
                 ", ".join(f"{t['dir']} dC {t['dC']:+.3f} dL {t['dL']:+.3f}" for t in last["top"][:4]) +
                 f"; directions removing >25% of the copy effect at < 0.02 bits general cost: {last['n_dirs_kill25pct_cheap']}.")
    return N


# ============================================================================================ training (GPU, sequential)
def train_cfgs():
    base = json.load(open(os.path.join(RESULTS, "r3_a2_chi64_eps0.1_lr0.02", "result.json")))["cfg"]
    base = {k: v for k, v in base.items()}
    out = []
    for name, corpus, steps in (("r3_c_randnames", "copy_randnames", 1200000), ("r3_c_base", None, 1200000),
                                ("r3_c_fixednames", "copy_fixednames", 800000)):
        cfg = dict(base, name=name, steps=steps, ckpt_every=4000, ckpt_dense=[250, 25000], ckpts=60)
        if corpus:
            cfg["corpus"] = corpus
        out.append(cfg)
    return out


def train(which=None):
    import subprocess
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "OMP_NUM_THREADS": "4"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    for cfg in train_cfgs():
        if which and cfg["name"] not in which:
            continue
        if os.path.exists(os.path.join(RESULTS, cfg["name"], "result.json")):
            log("skip (done)", cfg["name"])
            continue
        t0 = time.time()
        with open(os.path.join(ROOT, "logs", f"{cfg['name']}.log"), "a") as f:
            rc = subprocess.run([PY, "train.py", json.dumps(cfg)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        log("trained", cfg["name"], "rc", rc, f"{(time.time() - t0) / 60:.1f} min")


# ============================================================================================ rank-constrained continuation (GPU)
RANK_RUNS = (("r3_c_rankfree22k", 22500, 64, 64, "fix"), ("r3_c_rankfix22k", 22500, 32, 32, "fix"),
             ("r3_c_rankrot22k", 22500, 32, 32, "rot"))


def rank_train(name, branch, r_in, r_out, mode, total=400000, src="r3_a2_chi64_eps0.1_lr0.02"):
    """Continue the eps=0.1 SGD run from ckpt `branch` with the A legs constrained: A <- A x_in P_in x_out P_out after every step.
    mode 'fix': P = projector on the top-r leg subspaces AT THE BRANCH (no new directions, rotation only inside them);
    'rot': P recomputed every 50-step chunk from the current A (rank r on each state leg, subspaces free to rotate)."""
    import jax
    import jax.numpy as jnp
    import optax
    import train as T
    out_dir = os.path.join(RESULTS, name)
    if os.path.exists(os.path.join(out_dir, "result.json")):
        log("skip (done)", name)
        return
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(RESULTS, src, "result.json")))["cfg"]
    cfg = {**T.DEFAULTS, **cfg, "name": name, "branch": dict(src=src, step=branch, r_in=r_in, r_out=r_out, mode=mode)}
    json.dump(cfg, open(os.path.join(out_dir, "run_cfg.json"), "w"))
    task = T.text_task(cfg)
    key = jax.random.PRNGKey(cfg["seed"])
    kinit, kdata = jax.random.split(key)
    p, loss, predict, info, tree = T.build_model(cfg, task, kinit)
    z = np.load(os.path.join(RESULTS, src, f"ckpt_{branch}.npz"))
    keys = sorted(p.keys())
    assert keys == ["A", "B", "emb", "h0"], keys
    p = {k: jnp.asarray(z[str(i)]) for i, k in enumerate(keys)}

    HI = jax.lax.Precision.HIGHEST  # (default GPU matmuls are TF32: a per-step TF32 projection injected ~1e-3 noise -> NaN)

    def projs(A, r0, r2):
        u0 = jnp.linalg.svd(A.reshape(A.shape[0], -1), full_matrices=False)[0][:, :r0]
        u2 = jnp.linalg.svd(jnp.moveaxis(A, 2, 0).reshape(A.shape[2], -1), full_matrices=False)[0][:, :r2]
        return jnp.matmul(u0, u0.T, precision=HI), jnp.matmul(u2, u2.T, precision=HI)

    def proj(A, P0, P2):
        return jnp.einsum("ai,ajb,bk->ijk", P0, A, P2, precision=HI)

    free = r_in >= p["A"].shape[0] and r_out >= p["A"].shape[2]
    P0, P2 = projs(p["A"], r_in, r_out)
    if not free:
        p["A"] = proj(p["A"], P0, P2)
    opt = optax.sgd(cfg["lr"])
    state = opt.init(p)
    CH = 50

    @jax.jit
    def chunk(p, state, key, P0, P2):
        def body(carry, k):
            p, state = carry
            x, y = task["sample"](k, cfg["batch"])
            l, g = jax.value_and_grad(loss)(p, x, y)
            upd, state = opt.update(g, state, p)
            p = optax.apply_updates(p, upd)
            if not free:
                p = {**p, "A": proj(p["A"], P0, P2)}
            return (p, state), l
        (p, state), ls = jax.lax.scan(body, (p, state), jax.random.split(key, CH))
        return p, state, ls

    projs_j = jax.jit(projs, static_argnums=(1, 2))
    Xc, yc = task["evset"]("val", cfg["n_eval_curve"])
    predict_j = jax.jit(predict)
    marks = set(range(branch + 2000, total + 1, 2000)) | {int(round(branch * 10 ** (k / 20) / 50)) * 50 for k in range(1, 60)}
    marks = sorted(m for m in marks if branch < m <= total)
    kdata = jax.random.fold_in(kdata, branch)
    step, curve, t0 = branch, [], time.time()

    def save(step, p):
        np.savez(os.path.join(out_dir, f"ckpt_{step}.npz"), **{str(i): np.asarray(p[k]) for i, k in enumerate(keys)})

    save(step, p)
    for m in marks:
        while step < m:
            kdata, kk = jax.random.split(kdata)
            if mode == "rot":
                P0, P2 = projs_j(p["A"], r_in, r_out)
            p, state, ls = chunk(p, state, kk, P0, P2)
            step += CH
        mt, _ = T.evaluate(predict_j, p, Xc, yc, task["C"], False, kind=T.out_kind(cfg))
        curve.append({"step": step, **mt, "train_loss": float(np.asarray(ls).mean())})
        save(step, p)
        if len(curve) % 10 == 0:
            log(name, step, f"bpb {mt['bpb']:.4f}", f"{time.time() - t0:.0f}s")
    json.dump(dict(cfg=cfg, curve=curve, wall=time.time() - t0, steps_done=step), open(os.path.join(out_dir, "result.json"), "w"))
    log(name, "done", f"{(time.time() - t0) / 60:.1f} min")


def corpus_copy_set(arr, n=8000, seed=21):
    """P/Pb copy contexts (same rule as prep) from any byte array."""
    V = len(VOC)
    caps = np.array([len(ch) == 1 and ch.isascii() and ch.isupper() for ch in VOC])
    bnd = np.zeros(V, bool)
    for ch in (" ", "\n", '"', "<eos>"):
        bnd[VOC.index(ch)] = True
    rng = np.random.default_rng(seed)
    b = arr
    pp = np.arange(18, len(b))
    pp = pp[caps[b[pp - 1]] & bnd[b[pp - 2]]]
    W = _windows(b, pp)
    i_ = np.arange(1, 12)
    same = bnd[W[:, i_ - 1]] & (W[:, i_] == W[:, 15:16]) & IS_LOWER[W[:, i_ + 1]]
    has = same.any(1)
    I = (11 - np.argmax(same[:, ::-1], 1))[has]
    X, pp = W[has], pp[has]
    sel = np.sort(rng.choice(len(X), min(n, len(X)), replace=False))
    X, I, pp = X[sel], I[sel], pp[sel]
    top_caps = np.argsort(-UNIGRAM * caps)[:12]
    Xb = X.copy()
    for j in range(len(X)):
        Xb[j, I[j]] = rng.choice([c for c in top_caps if c != X[j, 15]])
    return dict(X=X, Xb=Xb, I=I, Y=b[pp].astype(np.int64), c=X[np.arange(len(X)), I + 1].astype(np.int64))


def own_corpus_eval(runs=("r3_c_base", "r3_c_randnames", "r3_c_fixednames"), n_ck=28):
    import data as D
    F = model_fns()
    jnp = F["jnp"]
    sets = {"orig": corpus_copy_set(D.load_text()[0]["val"])}
    for cp in ("copy_randnames", "copy_fixednames"):
        sets[cp] = corpus_copy_set(np.load(os.path.join(ROOT, "data", "corpora", cp + ".npz"))["val"])
    out = {"n": {k: int(len(v["X"])) for k, v in sets.items()},
           "hit": {k: float((v["Y"] == v["c"]).mean()) for k, v in sets.items()}, "runs": {}}
    for run in runs:
        rows = []
        for st, fn in ckpt_subset(run, n_ck, t_min=8000):
            pj = [jnp.asarray(a) for a in load_p(fn)]
            r = dict(step=st)
            for k, v in sets.items():
                lo, lb = batched(F["fwd"], pj, v["X"]), batched(F["fwd"], pj, v["Xb"])
                ar = np.arange(len(v["Y"]))
                d = 15 - v["I"]
                cost = (lo[ar, v["Y"]] - lb[ar, v["Y"]]) / LN2
                r[k] = dict(cost=float(cost.mean()), dlogp_c=float(((lo[ar, v["c"]] - lb[ar, v["c"]]) / LN2).mean()),
                            cost_d5=float(cost[d == 5].mean()), cost_d7plus=float(cost[d >= 7].mean()),
                            bits=float(-(lo[ar, v["Y"]] / LN2).mean()))
            rows.append(r)
            log(run, st, " ".join(f"{k} {r[k]['cost']:+.3f}" for k in sets))
        out["runs"][run] = rows
    json.dump(out, open(os.path.join(CACHE, "own_corpus.json"), "w"), default=float)
    return out


def post_one(r, S, f):
    sweep([r])
    sw = Sweep(r)
    json.dump(dict(units=unit_curves(sw, f, S, S), fside=function_side(sw, f, S)), open(os.path.join(CACHE, f"fside_{r}.json"), "w"), default=float)
    json.dump(traj_run(r), open(os.path.join(CACHE, f"traj_{r}.json"), "w"), default=float)
    json.dump(mech_run(r), open(os.path.join(CACHE, f"mech_{r}.json"), "w"), indent=1, default=float)


def post():
    """analyse every finished intervention run once (sweep, function side, trajectory, mechanism); synth eval; assemble."""
    fn = os.path.join(CACHE, "post_done.json")
    done = json.load(open(fn)) if os.path.exists(fn) else []
    S = load_sets()
    f = context_features(S)
    for r in [c["name"] for c in train_cfgs()] + [x[0] for x in RANK_RUNS]:
        if r in done or not os.path.exists(os.path.join(RESULTS, r, "result.json")):
            continue
        log("post", r)
        try:
            post_one(r, S, f)
        except Exception as e:  # skip-and-log
            import traceback
            log("post FAILED", r, repr(e))
            traceback.print_exc()
            continue
        done.append(r)
        json.dump(done, open(fn, "w"))
    if any(os.path.exists(os.path.join(RESULTS, r, "result.json")) for r, _ in SYNTH_RUNS):
        res = {r: synth_eval(r) for r, _ in SYNTH_RUNS if os.path.exists(os.path.join(RESULTS, r, "result.json"))}
        json.dump(res, open(os.path.join(CACHE, "synth.json"), "w"), default=float)
    assemble()


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "help"
    if cmd == "corpora":
        build_corpora()
    elif cmd == "prep":
        prep()
    elif cmd == "sweep":
        sweep(a[1:] or SWEEP_RUNS)
    elif cmd == "mech":
        res = mech_run(a[1], int(a[2]) if len(a) > 2 else None)
        os.makedirs(CACHE, exist_ok=True)
        json.dump(res, open(os.path.join(CACHE, f"mech_{a[1]}.json"), "w"), indent=1, default=float)
        print(json.dumps(res, indent=1, default=float)[:6000])
    elif cmd == "rank_train":
        for nm, br, ri, ro, mode in RANK_RUNS:
            if len(a) > 1 and nm not in a[1].split(","):
                continue
            rank_train(nm, br, ri, ro, mode)
    elif cmd in ("traj", "param"):
        runs = a[1:] or SGD_RUNS
        for run in runs:
            fn = os.path.join(CACHE, f"{cmd}_{run}.json")
            if os.path.exists(fn):
                continue
            res = traj_run(run) if cmd == "traj" else param_run(run)
            json.dump(res, open(fn, "w"), default=float)
    elif cmd == "fside":
        S = load_sets()
        f = context_features(S)
        for run in a[1:] or SGD_RUNS:
            fn = os.path.join(CACHE, f"fside_{run}.json")
            sw = Sweep(run)
            t0 = time.time()
            res = dict(units=unit_curves(sw, f, S, S), fside=function_side(sw, f, S))
            json.dump(res, open(fn, "w"), default=float)
            log(run, "fside done", f"{time.time() - t0:.0f}s")
    elif cmd == "datasig":
        res = {"orig": data_signal()}
        for cp in ("copy_randnames", "copy_fixednames"):
            res[cp] = data_signal(cp)
        json.dump(res, open(os.path.join(CACHE, "datasig.json"), "w"), default=float)
        log("datasig done")
    elif cmd == "synth_corpus":
        build_synth(short=len(a) > 1 and a[1] == "short")
    elif cmd == "synth_train":
        train_synth()
    elif cmd == "synth_eval":
        res = {r: synth_eval(r) for r, _ in SYNTH_RUNS if os.path.exists(os.path.join(RESULTS, r))}
        json.dump(res, open(os.path.join(CACHE, "synth.json"), "w"), default=float)
    elif cmd == "own":
        own_corpus_eval()
    elif cmd == "post":
        post()
    elif cmd == "assemble":
        assemble()
    elif cmd == "train":
        train(a[1].split(",") if len(a) > 1 else None)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
