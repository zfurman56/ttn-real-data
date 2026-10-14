"""How much of the TinyStories val/test text occurs verbatim in our training bytes?
Writes results/dedup.json: exact duplicate stories, and the fraction of L-byte windows found in train."""
import json
import os

import numpy as np

import data as D

L = 64


def window_hashes(a, L):
    a = a.astype(np.uint64)
    h = np.zeros(len(a) - L + 1, np.uint64)
    B = np.uint64(1099511628211)
    for j in range(L):
        h = h * B + a[j:j + len(h)]
    return h


def stories(a):
    cut = np.where(a == 0)[0]
    return [a[s + 1:e].tobytes() for s, e in zip(np.r_[-1, cut[:-1]], cut) if e - s > 1]


arrs, _ = D.load_text()
tr = arrs["train"]
H = np.unique(window_hashes(tr, L))
train_stories = set(stories(tr))
out = {"window_bytes": L}
for split in ("val", "test"):
    a = arrs[split]
    h = window_hashes(a, L)
    found = H[np.minimum(np.searchsorted(H, h), len(H) - 1)] == h
    st = stories(a)
    out[split] = {"frac_windows_in_train": float(found.mean()), "n_stories": len(st),
                  "frac_stories_exact_dup": float(np.mean([s in train_stories for s in st]))}
    print(split, out[split], flush=True)
json.dump(out, open(os.path.join("results", "dedup.json"), "w"), indent=1)
