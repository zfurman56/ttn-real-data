"""Late-gain accounting (2026-10-26; Fable/Astra 'what sets the late rate' consult, test 1): where does the 100k -> 400k loss drop
of the TinyStories tied-MPS runs live? Uses only the per-checkpoint metrics already in _dyn/ladder/m (ladder.py ckpts) plus n-gram
statistics of the source pool. python report3/lateacct.py -> data/lateacct.json

Endpoints are time-averaged over windows of checkpoints (E = [80k, 125k], L = [320k, 400k]) because the per-checkpoint loss at
constant lr jitters by up to ~0.05 bits.
  pos:   drop of CE at window position j (= prediction from exactly j symbols of real context), j = 1..16, and the model's excess
         over the n-gram entropy H_j (j <= 3; plug-in on the 8M-window train pool = optimistic, held-out add-k on the val probes =
         pessimistic).
  conf:  drop at the last position (16 symbols of context, 3000 contexts) split by how confident the model was at E. Binning by the
         run's own E loss builds in regression to the mean, so contexts are also binned by an independent twin run's E loss.
  gain:  value of context older than k symbols (ladder gain_k, valid substitute contexts) at E and L, k = 4, 6, 8 (small k is
         biased by the finite R = 16 mixture as the model sharpens).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np

M = os.path.join(HERE, "data", "_dyn", "ladder", "m")
SRC = os.path.join(HERE, "data", "_dyn", "ladder", "src", "TS_n16")
RUNS = {"chi64": ("r3_a2_chi64_eps0.1_lr0.02", "r3_a2_chi64_eps0.03_lr0.02"), "chi32": ("r3_TS_chi32_s0", "r3_TS_chi32_s1"),
        "chi16": ("r3_TS_chi16_s0", "r3_TS_chi16_s1"), "chi8": ("r3_TS_chi8_s0", "r3_TS_chi8_s1")}
E, L = (80000, 125000), (320000, 400000)
V, LN2, KS = 73, np.log(2), (1, 2, 3, 4, 6, 8)


def steps(run):
    return sorted(int(f[1:-4]) for f in os.listdir(os.path.join(M, run)))


def avg(run, key, win, need=None):
    S = [s for s in steps(run) if win[0] <= s <= win[1]]
    Z = [np.load(os.path.join(M, run, f"s{s}.npz")) for s in S]
    Z = [z for z in Z if key in z.files]
    return np.mean([z[key] for z in Z], 0), len(Z)


def ngram_entropies(J=3, alpha=(0.01, 0.1, 0.5)):
    P = np.load(os.path.join(SRC, "pool.npy"), mmap_mode="r")
    P = np.asarray(P[:4_000_000], np.int64)
    W = np.load(os.path.join(SRC, "probe.npz"))["W"][:4000].astype(np.int64)
    out = {}
    for j in range(1, J + 1):
        cols = [P[:, o:o + j + 1] for o in range(0, P.shape[1] - j, 3)]
        G = np.concatenate(cols)
        key = np.zeros(len(G), np.int64)
        for c in range(j + 1):
            key = key * V + G[:, c]
        u, cnt = np.unique(key, return_counts=True)
        ctx, ccnt = np.unique(u // V, return_counts=False), None
        cu, ci = np.unique(u // V, return_inverse=True)
        tot = np.bincount(ci, weights=cnt)
        p = cnt / tot[ci]
        plug = float(-(cnt * np.log2(p)).sum() / cnt.sum())
        # held-out: val probe windows, all positions with j symbols of context
        Hk = []
        for a in alpha:
            q = []
            for t in range(j, W.shape[1]):
                k = np.zeros(len(W), np.int64)
                for c in range(t - j, t + 1):
                    k = k * V + W[:, c]
                i = np.searchsorted(u, k)
                i = np.minimum(i, len(u) - 1)
                hit = u[i] == k
                ck = np.searchsorted(cu, k // V)
                ck = np.minimum(ck, len(cu) - 1)
                chit = cu[ck] == k // V
                num = np.where(hit, cnt[i], 0) + a
                den = np.where(chit, tot[ck], 0) + a * V
                q.append(-np.log2(num / den))
            Hk.append(float(np.mean(q)))
        out[j] = dict(plugin=plug, heldout=min(Hk), alpha=alpha[int(np.argmin(Hk))])
        print("H_%d plug-in %.3f held-out %.3f" % (j, plug, min(Hk)), flush=True)
    return out


def main():
    H = ngram_entropies()
    res = dict(E=E, L=L, ngram=H, runs={})
    for tag, (run, twin) in RUNS.items():
        r = {}
        ce_e, ne = avg(run, "ce_pos", E)
        ce_l, nl = avg(run, "ce_pos", L)
        r["n_ckpt"] = [ne, nl]
        r["ce_E"], r["ce_L"] = ce_e.tolist(), ce_l.tolist()
        r["drop_pos"] = (ce_e - ce_l).tolist()
        r["excess"] = {j: dict(E_plug=float(ce_e[j - 1] - H[j]["plugin"]), L_plug=float(ce_l[j - 1] - H[j]["plugin"]),
                               E_held=float(ce_e[j - 1] - H[j]["heldout"]), L_held=float(ce_l[j - 1] - H[j]["heldout"]))
                       for j in H}
        b_e, _ = avg(run, "bits_ctx", E)
        b_l, _ = avg(run, "bits_ctx", L)
        tw, _ = avg(twin, "bits_ctx", E)
        d = b_e - b_l
        bins = [0, 0.1, 0.5, 1, 2, 4, 99]
        conf = {}
        for name, ref in (("own", b_e), ("twin", tw)):
            rows = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (ref >= lo) & (ref < hi)
                rows.append(dict(lo=lo, hi=hi, frac=float(m.mean()), drop=float(d[m].mean()) if m.any() else None,
                                 share=float(d[m].sum() / d.sum())))
            conf[name] = rows
        r["conf"] = conf
        r["drop_last"] = float(d.mean())
        r["drop_last_se"] = float(d.std() / np.sqrt(len(d)))
        g_e, _ = avg(run, "gain", E)
        g_l, _ = avg(run, "gain", L)
        r["gain_E"], r["gain_L"] = dict(zip(map(str, KS), g_e.tolist())), dict(zip(map(str, KS), g_l.tolist()))
        res["runs"][tag] = r
        print(tag, "drop by #ctx symbols", " ".join("%.3f" % x for x in r["drop_pos"]), flush=True)
        print("   excess over n-gram (plug-in, held-out) E->L:",
              "; ".join("j=%d %.3f->%.3f (%.3f->%.3f)" % (j, v["E_plug"], v["L_plug"], v["E_held"], v["L_held"])
                        for j, v in r["excess"].items()))
        for name in ("own", "twin"):
            print("   conf by %s E loss:" % name, " ".join("[%.1f,%.1f) f%.2f d%+.3f s%+.2f" % (x["lo"], x["hi"], x["frac"],
                  x["drop"] or 0, x["share"]) for x in conf[name]))
        print("   last-pos drop %.3f (se %.3f); gain_k E->L:" % (r["drop_last"], r["drop_last_se"]),
              " ".join("k%s %.3f->%.3f" % (k, r["gain_E"][k], r["gain_L"][k]) for k in map(str, KS)))
    with open(os.path.join(HERE, "data", "lateacct.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
