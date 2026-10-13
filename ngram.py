"""Interpolated Witten-Bell byte n-gram baseline (estimates p(next | ctx) directly,
which is the squared-loss optimum). Writes results/ngram_K<K>/result.json for each K.

python ngram.py [Kmax]
"""
import json
import os
import sys

import numpy as np

import data as D
from train import RESULTS, metrics


class NGram:
    def __init__(self, train, V, K):
        self.V, self.K = V, K
        a = train.astype(np.int64)
        self.uni = (np.bincount(a, minlength=V) + 1) / (len(a) + V)
        self.tables = []  # per context length k=1..K-1: (ctx codes, ctx counts, ctx n1, pair codes, pair counts)
        for k in range(1, K):
            N = len(a) - k
            c = np.zeros(N, np.int64)
            for i in range(k):
                c = c * V + a[i:i + N]
            pair = c * V + a[k:k + N]
            pu, pc = np.unique(pair, return_counts=True)
            cu, cstart = np.unique(pu // V, return_index=True)
            n1 = np.diff(np.append(cstart, len(pu)))
            ccnt = np.add.reduceat(pc, cstart)
            self.tables.append((cu, ccnt, n1, pu, pc))
            print(f"  order {k + 1}: {len(cu)} contexts, {len(pu)} pairs", flush=True)

    def n_params(self):
        return int(sum(len(t[3]) for t in self.tables) + self.V)

    def predict(self, ctx):
        """ctx: [B, n] int; returns [B, V] distributions."""
        B, n = ctx.shape
        V = self.V
        P = np.tile(self.uni, (B, 1))
        for k, (cu, ccnt, n1, pu, pc) in enumerate(self.tables, start=1):
            if k > n:
                break
            c = np.zeros(B, np.int64)
            for i in range(n - k, n):
                c = c * V + ctx[:, i]
            j = np.searchsorted(cu, c)
            j = np.minimum(j, len(cu) - 1)
            found = cu[j] == c
            C = np.where(found, ccnt[j], 0).astype(np.float64)
            N1 = np.where(found, n1[j], 0).astype(np.float64)
            codes = c[:, None] * V + np.arange(V)[None]
            jj = np.minimum(np.searchsorted(pu, codes), len(pu) - 1)
            cy = np.where(pu[jj] == codes, pc[jj], 0).astype(np.float64)
            newP = (cy + N1[:, None] * P) / np.maximum(C + N1, 1)[:, None]
            P = np.where(found[:, None], newP, P)
        return P


def sample(model, meta, prompt_ids, n_ctx, length, rng, temp=1.0):
    seq = list(prompt_ids)
    for _ in range(length):
        ctx = np.array([([0] * n_ctx + seq)[-n_ctx:]])
        p = model.predict(ctx)[0] ** (1 / temp)
        seq.append(int(rng.choice(len(p), p=p / p.sum())))
    return seq


if __name__ == "__main__":
    Kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    T_train = int(float(sys.argv[2])) if len(sys.argv) > 2 else None  # data-matched: first T tokens only
    tag = f"ngram_T{T_train // 1000}k" if T_train else "ngram"
    arrs, meta = D.load_text()
    V = len(meta["vocab"])
    n_ctx = 16
    ev = {}
    for split, seed in (("val", 1), ("test", 2)):
        pos = D.text_eval_positions(arrs[split], n_ctx, 100000, seed=seed)
        ev[split] = D.text_windows(arrs[split], pos, n_ctx)
    train_arr = arrs["train"] if T_train is None else arrs["train"][:T_train]
    model = NGram(train_arr, V, Kmax)
    full = model.tables
    uni = np.bincount(arrs["train"], minlength=V) / len(arrs["train"])
    for K in range(1, Kmax + 1):
        model.tables = full[:K - 1]
        final = {}
        for split, (x, y) in ev.items():
            F = np.concatenate([model.predict(x[i:i + 5000].astype(np.int64)) for i in range(0, len(x), 5000)])
            m = metrics(F, y, V, kind="prob")
            bu = float(np.mean(np.sum((uni[None] - np.eye(V)[y]) ** 2, 1)))
            m.update(brier_unigram=bu, skill=1 - m["brier"] / bu)
            final[split] = m
        out = os.path.join(RESULTS, f"{tag}_K{K}")
        os.makedirs(out, exist_ok=True)
        json.dump({"cfg": {"name": f"{tag}_K{K}", "task": "text", "model": "ngram", "K": K, "T_train": T_train},
                   "n_params": model.n_params(), "final": final}, open(os.path.join(out, "result.json"), "w"))
        print(f"K={K}: val {final['val']}  params {model.n_params()}", flush=True)
    if T_train:
        sys.exit(0)
    # samples from the best-on-val order
    best = min(range(1, Kmax + 1), key=lambda K: json.load(open(os.path.join(RESULTS, f"ngram_K{K}", "result.json")))["final"]["val"]["brier"])
    model.tables = full[:best - 1]
    vocab = meta["vocab"]
    rng = np.random.default_rng(0)
    enc = {ch: i for i, ch in enumerate(vocab)}
    samples = []
    for prompt in ["Once upon a time", "The little dog", "Lily wanted to"]:
        ids = [enc.get(ch, 1) for ch in prompt.encode("utf-8").decode("latin-1")]
        s = sample(model, meta, ids, n_ctx, 300, rng)
        txt = bytes([meta["bytes"][i - 2] if i >= 2 else 10 for i in s]).decode("utf-8", "replace")
        samples.append({"prompt": prompt, "text": txt})
    json.dump({"best_K": best, "samples": samples}, open(os.path.join(RESULTS, "ngram_samples.json"), "w"))
    print("best K", best)
