"""Held-out log-loss of image classifiers before/after temperature scaling (T fit on val).
Writes results/calib.json {run: {T, test_bits_raw, test_bits_T, test_acc}}."""
import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

import analysis as A
import train as T


def bits(Z, y):
    Z = Z - Z.max(1, keepdims=True)
    lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    return float(-lp[np.arange(len(y)), y].mean() / np.log(2))


out = {}
for f in sorted(glob.glob(os.path.join(T.RESULTS, "*_ce", "params.npz"))):
    name = f.split("/")[-2]
    if not (name.startswith("img_") or name.startswith("ib_")):
        continue
    run = A.load_run(name)
    pr = jax.jit(run["predict"])
    F = {}
    for split in ("val", "test"):
        X, y = run["task"]["evset"](split, 10000)
        F[split] = (np.concatenate([np.asarray(pr(run["p"], jnp.asarray(X[i:i + 2000]))) for i in range(0, len(X), 2000)]).astype(np.float64), y)
    if not np.all(np.isfinite(F["val"][0])):
        out[name] = {"diverged": True}
        continue
    Ts = np.exp(np.linspace(np.log(0.05), np.log(2000), 500))
    Tb = Ts[int(np.argmin([bits(F["val"][0] / t, F["val"][1]) for t in Ts]))]
    out[name] = {"T": float(Tb), "test_bits_raw": bits(*F["test"]), "test_bits_T": bits(F["test"][0] / Tb, F["test"][1]),
                 "test_acc": float(np.mean(F["test"][0].argmax(1) == F["test"][1]))}
    print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
json.dump(out, open(os.path.join(T.RESULTS, "calib.json"), "w"), indent=1)
