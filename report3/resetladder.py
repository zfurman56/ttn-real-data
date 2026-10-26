"""Reset ladder (2026-10-26): simplify the source while keeping the space reset as the thing to explain.
R1 = pairs_indep0 (lines 'w1 w2\\n', w1 and w2 iid TinyStories words; corpora.py), R2 = the same restricted to the K most frequent
words (renormalised frequencies). python report3/resetladder.py build K [K ...] -> data/corpora/pairsK<K>.npz
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

import corpora as C

N_TRAIN, N_VAL = 40_000_000, 4_000_000


def top_inventory(K):
    W, ln, cnt = C.word_inventory(C.ARRS["train"])
    o = np.argsort(-cnt, kind="stable")[:K]
    return W[o], ln[o], cnt[o]


def word_str(w):
    return "".join(C.VOCAB[c] for c in w if c)


def build(K):
    inv = top_inventory(K)
    C.INV = inv
    out = {}
    for split, nb in (("train", N_TRAIN), ("val", N_VAL)):
        out[split] = C._pairs(C.rng_for(f"pairsK{K}", split), nb, "free").astype(np.uint8)
    p = inv[2] / inv[2].sum()
    meta = dict(name=f"pairsK{K}", description=f"lines 'w1 w2\\n', w1, w2 iid from the {K} most frequent (lowercased, len<=7) "
                "TinyStories words, renormalised frequencies (reset ladder R2)", K=K,
                words=[word_str(w) for w in inv[0][:50]], probs=[float(x) for x in p[:50]],
                word_entropy_bits=float(-(p * np.log2(p)).sum()), sizes={k: int(len(v)) for k, v in out.items()})
    np.savez(os.path.join(C.OUT, f"pairsK{K}.npz"), train=out["train"], val=out["val"], meta=np.array(json.dumps(meta)))
    print(meta["name"], meta["sizes"], "H(word) %.2f bits" % meta["word_entropy_bits"], meta["words"][:12], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for k in sys.argv[2:]:
            build(int(k))


# ---------------------------------------------------------------- R4: exact bottom rung (miniature word-pair source, enumerable)
BW_WORDS = ("00", "011", "10", "111")  # letters {0, 1}; Astra's suggestion (2026-10-26): variable length, needs within-word state
BW_P = (0.4, 0.3, 0.2, 0.1)
BW_SYM = {"0": 0, "1": 1, " ": 2, "\n": 3}


def bw_law(mode, n=8, words=BW_WORDS, pw=BW_P):
    """Exact (n+1)-window law of the stationary stream of iid lines 'w1 w2\\n' (mode free: w2 iid; rep<k>: w2 = w1 w.p. k/100)."""
    pw = np.asarray(pw, float) / np.sum(pw)
    rep = 0.0 if mode == "free" else int(mode[3:]) / 100
    lines = {}
    for i, a in enumerate(words):
        for j, b in enumerate(words):
            pr = pw[i] * ((1 - rep) * pw[j] + rep * (i == j))
            if pr > 0:
                lines[a + " " + b + "\n"] = lines.get(a + " " + b + "\n", 0) + pr
    L = [([BW_SYM[c] for c in s], p) for s, p in lines.items()]
    Elen = sum(p * len(s) for s, p in L)
    V, m = 4, n + 1
    P = np.zeros(V ** m)

    def ext(seq, pr):
        if len(seq) >= m:
            P[np.ravel_multi_index(tuple(seq[:m]), (V,) * m)] += pr
            return
        for s, p in L:
            ext(seq + s, pr * p)

    for s, p in L:
        for j in range(len(s)):
            ext(s[j:], p / Elen)
    assert abs(P.sum() - 1) < 1e-9, P.sum()
    return P


def bw_build(mode):
    import ladder as LD
    P = bw_law(mode)
    name = f"BW{mode}"
    fn = os.path.join(LD.CACHE, "enum", f"{name}.npz")
    np.savez(fn, P=P, V=4, space=2, newline=3, words=np.array(BW_WORDS), pw=np.array(BW_P), mode=mode)
    nz = P[P > 0]
    print(name, "support", len(nz), "H(window) %.3f bits" % float(-(nz * np.log2(nz)).sum()), fn)


if __name__ == "__main__" and sys.argv[1] == "bw":
    sys.path.insert(0, HERE)
    for md in sys.argv[2:]:
        bw_build(md)
