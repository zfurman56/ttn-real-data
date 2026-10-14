"""Export trained TTNs for in-browser inference (report/ttn.js) + JAX fixtures.

python export_models.py <run_name> <out_key> [f32|f16]  ->  report/weights/<out_key>.json
"""
import base64
import json
import os
import sys

import jax.numpy as jnp
import numpy as np

import analysis as A
import models as M
import train as T

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report", "weights")


def export(name, key, dtype="f32", n_fix=16):
    run = A.load_run(name)
    p, tree, cfg = run["p"], run["tree"], run["cfg"]
    if cfg["model"] == "mpslm":
        return export_mps(run, key, dtype, n_fix)
    _, lr = M.pool_positions(tree)
    arrays, meta_t, off = [], {}, 0

    def add(a):
        nonlocal off
        a = np.asarray(a, np.float32).ravel()
        t = {"offset": off, "size": int(a.size)}
        arrays.append(a)
        off += a.size
        return t

    emb = np.asarray(p["emb"])
    meta = {"name": name, "kind": cfg["task"], "chi": cfg["chi"], "const": bool(cfg["const"]),
            "n_leaves": tree.n_leaves, "leaf_order": tree.leaf_order.tolist(),
            "stages": [s.tolist() for s in tree.stages], "lr": lr.tolist(), "dtype": dtype,
            "d_out": run["task"]["C"], "n_params": run["res"]["n_params"],
            "final": run["res"]["final"], "loss": T.out_kind(cfg)}
    meta["emb"] = {**add(emb), "shape": list(emb.shape)}
    meta["cores"] = [{**add(c), "shape": list(c.shape)} for c in p["cores"]]
    X, y = run["task"]["evset"]("val", 4000)
    H = np.concatenate([np.asarray(A.leaf_input(run, X[i:i + 1000])) for i in range(0, len(X), 1000)])
    meta["leaf_mean"] = H.mean(0).tolist()
    if cfg["task"] == "text":
        vm = run["task"]["meta"]
        meta["bytes"] = vm["bytes"]
        meta["byte_to_id"] = {str(b): i + 2 for i, b in enumerate(vm["bytes"])}
        val = D_val()
        e = np.where(val == 0)[0]
        e = e[e > 64][0]
        meta["pad_ids"] = val[e - tree.n_leaves + 1:e + 1].astype(int).tolist()
    fx = np.asarray(run["predict"](p, jnp.asarray(X[:n_fix])))
    meta["fixtures"] = {"x": np.asarray(X[:n_fix]).tolist(), "y": y[:n_fix].tolist(), "out": fx.tolist()}
    flat = np.concatenate(arrays)
    raw = flat.astype(np.float16 if dtype == "f16" else np.float32).tobytes()
    meta["b64"] = base64.b64encode(raw).decode()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{key}.json")
    json.dump(meta, open(path, "w"))
    print(f"{key}: {flat.size} params, {os.path.getsize(path) / 1e6:.2f} MB")
    return path


def export_mps(run, key, dtype, n_fix):
    p, cfg = run["p"], run["cfg"]
    arrays, off = [], 0

    def add(a):
        nonlocal off
        a = np.asarray(a, np.float32)
        t = {"offset": off, "size": int(a.size), "shape": list(a.shape)}
        arrays.append(a.ravel())
        off += a.size
        return t
    n = cfg["n"]
    meta = {"name": run["cfg"]["name"], "kind": "text", "arch": "mps", "chi": cfg["chi"], "d": cfg["d"],
            "const": True, "n_leaves": n, "leaf_order": list(range(n)), "dtype": dtype, "d_out": run["task"]["C"],
            "n_params": run["res"]["n_params"], "final": run["res"]["final"], "loss": T.out_kind(cfg),
            "emb": add(p["emb"]), "A": add(p["A"]), "h0": add(p["h0"]), "B": add(p["B"])}
    X, y = run["task"]["evset"]("val", 4000)
    E = np.concatenate([np.ones((p["emb"].shape[0], 1)), np.asarray(p["emb"])], 1)
    freq = run["task"]["unigram"]
    meta["leaf_mean"] = [(freq @ E).tolist()] * n
    vm = run["task"]["meta"]
    meta["bytes"] = vm["bytes"]
    meta["byte_to_id"] = {str(b): i + 2 for i, b in enumerate(vm["bytes"])}
    val = D_val()
    e = np.where(val == 0)[0]
    e = e[e > 64][0]
    meta["pad_ids"] = val[e - n + 1:e + 1].astype(int).tolist()
    fx = np.asarray(run["predict"](p, jnp.asarray(X[:n_fix])))
    meta["fixtures"] = {"x": np.asarray(X[:n_fix]).tolist(), "y": y[:n_fix].tolist(), "out": fx.tolist()}
    flat = np.concatenate(arrays)
    raw = flat.astype(np.float16 if dtype == "f16" else np.float32).tobytes()
    meta["b64"] = base64.b64encode(raw).decode()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{key}.json")
    json.dump(meta, open(path, "w"))
    print(f"{key}: {flat.size} params, {os.path.getsize(path) / 1e6:.2f} MB")
    return path


def D_val():
    import data as D
    return D.load_text()[0]["val"]


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "f32")
