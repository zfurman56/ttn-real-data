"""Alternating least squares for the 4-byte one-hot TTN (dims [V+1, chi]).

f(x) = sum_{k,l} R[k,l,:] * hL_k * hR_l,  hL = Wa[x1', x2'], hR = Wb[x3', x4']  (x' = [const, one-hot])
With one-hot leaves the bilinear first-level node is a lookup table over byte pairs, so every
block update is an exact (ridge) least-squares solve:
  * root R given Wa, Wb: features hL (x) hR  -> one (chi^2 x chi^2) system
  * Wa given R, Wb: decouples per pair (x1, x2): w = argmin sum ||G(x34)^T w - y||^2, G = R . hR
This gives the best fit the architecture allows (up to ALS local optima), independent of SGD.

python als.py <n_train_tokens> <chi> <sweeps>
"""
import json
import os
import sys
import time

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import data as D
from train import RESULTS

jax.config.update("jax_enable_x64", False)


def main(T, chi, sweeps, seed=0, ridge=1e-6, kappa=1.0, bs=50000):
    arrs, meta = D.load_text()
    V = len(meta["vocab"])
    tr = arrs["train"][:T + 4].astype(np.int32)
    pos = np.arange(4, len(tr))
    Xtr, ytr = D.text_windows(tr, pos, 4)
    Xv, yv = D.text_windows(arrs["val"], D.text_eval_positions(arrs["val"], 4, 100000, seed=1), 4)
    Xv, yv = Xv.astype(np.int32), yv.astype(np.int32)
    # a pair (x1, x2) of one-hot leaves with constant channel: the first-level node output only depends on
    # the pair, so store first-level nodes as tables Wa[V, V, chi]. (The constant channels make the table
    # unconstrained over pairs, i.e. identical to an arbitrary pair -> R^chi map.)
    rng = np.random.default_rng(seed)
    Wa = rng.normal(size=(V, V, chi)).astype(np.float32) / np.sqrt(chi)
    Wb = rng.normal(size=(V, V, chi)).astype(np.float32) / np.sqrt(chi)
    R = np.zeros((chi, chi, V), np.float32)
    Wa, Wb, R = map(jnp.asarray, (Wa, Wb, R))
    pa_tr = jnp.asarray(Xtr[:, 0] * V + Xtr[:, 1]); pb_tr = jnp.asarray(Xtr[:, 2] * V + Xtr[:, 3])
    Y = jnp.asarray(ytr)

    def brier(Wa, Wb, R, X, y):
        hL = Wa.reshape(V * V, chi)[X[:, 0] * V + X[:, 1]]
        hR = Wb.reshape(V * V, chi)[X[:, 2] * V + X[:, 3]]
        f = jnp.einsum("bk,bl,klc->bc", hL, hR, R)
        return float(jnp.mean(jnp.sum((f - jax.nn.one_hot(y, V)) ** 2, -1))), float(jnp.mean(jnp.argmax(f, 1) == y))

    @jax.jit
    def acc_root(Wa, Wb, pa, pb, y):
        hL = Wa.reshape(V * V, chi)[pa]; hR = Wb.reshape(V * V, chi)[pb]
        phi = jnp.einsum("bk,bl->bkl", hL, hR).reshape(len(pa), chi * chi)
        return phi.T @ phi, phi.T @ jax.nn.one_hot(y, V)

    def solve_root(Wa, Wb):
        A = jnp.zeros((chi * chi, chi * chi)); B = jnp.zeros((chi * chi, V))
        for i in range(0, len(pa_tr), bs):
            a, b = acc_root(Wa, Wb, pa_tr[i:i + bs], pb_tr[i:i + bs], Y[i:i + bs])
            A, B = A + a, B + b
        lam = ridge * jnp.trace(A) / A.shape[0]
        return jnp.linalg.solve(A + lam * jnp.eye(A.shape[0]), B).reshape(chi, chi, V)

    @partial(jax.jit, static_argnums=5)
    def acc_leafpair(Wother, R, pself, pother, y, left):
        h = Wother.reshape(V * V, chi)[pother]
        G = jnp.einsum("bl,klc->bkc", h, R) if left else jnp.einsum("bk,klc->blc", h, R)  # [b, chi, V]
        A = jax.ops.segment_sum(jnp.einsum("bkc,bmc->bkm", G, G), pself, V * V)
        Bv = jax.ops.segment_sum(jnp.take_along_axis(G, y[:, None, None], 2)[..., 0], pself, V * V)
        return A, Bv

    def solve_pair(Wother, R, pself, pother, left):
        A = jnp.zeros((V * V, chi, chi)); Bv = jnp.zeros((V * V, chi))
        for i in range(0, len(pself), bs // 5):
            a, b = acc_leafpair(Wother, R, pself[i:i + bs // 5], pother[i:i + bs // 5], Y[i:i + bs // 5], left)
            A, Bv = A + a, Bv + b
        # pseudo-count ridge: shrink each pair's vector as if it had `kappa` extra observations
        lam = kappa * jnp.sum(jnp.trace(A, axis1=1, axis2=2)) / (len(pself) * chi) + 1e-8
        W = jnp.linalg.solve(A + lam * jnp.eye(chi)[None], Bv[..., None])[..., 0]
        return W.reshape(V, V, chi)

    log = []
    t0 = time.time()
    for s in range(sweeps):
        R = solve_root(Wa, Wb)
        Wa = solve_pair(Wb, R, pa_tr, pb_tr, True)
        R = solve_root(Wa, Wb)
        Wb = solve_pair(Wa, R, pb_tr, pa_tr, False)
        R = solve_root(Wa, Wb)
        tb, ta = brier(Wa, Wb, R, jnp.asarray(Xtr[:200000]), jnp.asarray(ytr[:200000]))
        vb, va = brier(Wa, Wb, R, jnp.asarray(Xv), jnp.asarray(yv))
        log.append({"sweep": s + 1, "train_brier": tb, "val_brier": vb, "val_acc": va, "time": time.time() - t0})
        print(log[-1], flush=True)
    name = f"als_n4_onehot_chi{chi}_T{T // 1000}k_kappa{kappa:g}"
    os.makedirs(os.path.join(RESULTS, name), exist_ok=True)
    json.dump({"cfg": {"name": name, "task": "text", "model": "als", "chi": chi, "T_train": T, "n": 4, "kappa": kappa},
               "log": log, "final": {"val": {"brier": log[-1]["val_brier"], "acc": log[-1]["val_acc"]}}},
              open(os.path.join(RESULTS, name, "result.json"), "w"))


if __name__ == "__main__":
    main(int(float(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]), kappa=float(sys.argv[4]) if len(sys.argv) > 4 else 1.0)
