"""Aggregate all results + structure analyses into report_data.json.

python analyze.py [--skip-struct]
"""
import glob
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

import analysis as A
import data as D
import models as M
import train as T

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "report_data.json")


def collect_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(T.RESULTS, "*", "result.json"))):
        r = json.load(open(f))
        name = r["cfg"]["name"]
        keep_cfg = {k: r["cfg"].get(k) for k in ("task", "model", "form", "chi", "n", "topo", "shared", "leaf",
                                                 "init_scale", "lr", "steps", "seed", "dataset", "const", "copy",
                                                 "d", "h", "layers", "c1", "K", "loss", "batch", "T_train")}
        runs[name] = {"cfg": keep_cfg, "n_params": r.get("n_params"), "info": {k: v for k, v in r.get("info", {}).items()
                                                                              if k != "tree"},
                      "final": r["final"], "curve": r.get("curve"), "steps_per_s": r.get("steps_per_s"),
                      "steps_done": r.get("steps_done"), "wall": r.get("wall")}
    return runs


def load_ckpt(run, path):
    z = np.load(path)
    leaves, treedef = jax.tree_util.tree_flatten(run["p"])
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)]) for i in range(len(leaves))])


def rank_over_time(name, n_stats=8000, n_eval=8000):
    run = A.load_run(name)
    X, y = run["task"]["evset"]("val", max(n_stats, n_eval))
    cps = sorted(glob.glob(os.path.join(T.RESULTS, name, "ckpt_*.npz")), key=lambda s: int(s.split("_")[-1][:-4]))
    lv = A.levels(run["tree"])
    out = []
    p_final = run["p"]
    # step 0 = init params (rebuilt deterministically from the seed)
    _, _, _, _, _ = None, None, None, None, None
    p0, *_ = T.build_model(run["cfg"], run["task"], jax.random.split(jax.random.PRNGKey(run["cfg"]["seed"]))[0])
    for step, p in [(0, p0)] + [(int(c.split("_")[-1][:-4]), load_ckpt(run, c)) for c in cps]:
        run["p"] = p
        G, E, mu = A.bond_grams(run, X[:n_stats])
        spec_c = A.bond_spectra(G - np.einsum("pi,pj->pij", mu, mu), E)
        spec = A.bond_spectra(G, E)
        er = np.array([A.eff_rank(d["s"]) for d in spec_c])
        m = A.eval_with_proj(run, X[:n_eval], y[:n_eval], None)
        tr = {}
        for k in (1, 2, 4, 8):
            if k < run["cfg"]["chi"]:
                tr[k] = A.eval_with_proj(run, X[:n_eval], y[:n_eval], A.projectors(spec, k))["brier"]
        out.append({"step": step, "brier": m["brier"], "acc": m["acc"],
                    "eff_rank_c_by_level": {int(L): float(er[lv == L].mean()) for L in sorted(set(lv))},
                    "top_s_by_level": {int(L): float(np.mean([spec_c[i]["s"][0] for i in np.where(lv == L)[0]]))
                                       for L in sorted(set(lv))},
                    "trunc": tr})
        print(f"  {name} step {step}: brier {m['brier']:.4f} effrank {np.round([out[-1]['eff_rank_c_by_level'][L] for L in sorted(set(lv))], 2)}", flush=True)
    run["p"] = p_final
    return out


def untrained_analysis(name):
    """Structure of the *initial* model of a run (random-init control)."""
    run = A.load_run(name)
    p0, *_ = T.build_model(run["cfg"], run["task"], jax.random.split(jax.random.PRNGKey(run["cfg"]["seed"]))[0])
    run["p"] = p0
    X, y = run["task"]["evset"]("val", 8000)
    G, E, mu = A.bond_grams(run, X)
    spec_c = A.bond_spectra(G - np.einsum("pi,pj->pij", mu, mu), E)
    return {"eff_rank_c": [A.eff_rank(d["s"]) for d in spec_c], "spectra_c": [d["s"].tolist() for d in spec_c],
            "level": A.levels(run["tree"]).tolist()}


def text_mi(max_k=16):
    """Plug-in I(x_{t-k}; x_t) on train, k = 1..max_k (bits)."""
    arrs, meta = D.load_text()
    a = arrs["train"][:50_000_000].astype(np.int64)
    V = len(meta["vocab"])
    py = np.bincount(a, minlength=V) / len(a)
    out = []
    for k in range(1, max_k + 1):
        J = np.bincount(a[:-k] * V + a[k:], minlength=V * V).reshape(V, V).astype(np.float64)
        J /= J.sum()
        px, pyy = J.sum(1), J.sum(0)
        nz = J > 0
        out.append(float(np.sum(J[nz] * np.log2(J[nz] / (px[:, None] * pyy[None, :])[nz]))))
    return out


def text_samples(name, prompts=("Once upon a time", "The little dog", "Lily wanted to"), length=300, temp=1.0, seed=0):
    run = A.load_run(name)
    meta = run["task"]["meta"]
    enc = {b: i + 2 for i, b in enumerate(meta["bytes"])}
    n = run["cfg"]["n"]
    arrs, _ = D.load_text()
    val = arrs["val"]
    e = np.where(val == 0)[0]
    e = e[e > 64][0]
    pad = val[e - n + 1:e + 1].astype(int).tolist()
    f = jax.jit(run["predict"])
    rng = np.random.default_rng(seed)
    out = []
    for pr in prompts:
        seq = [enc.get(b, 1) for b in pr.encode("utf-8")]
        for _ in range(length):
            ctx = np.array([(pad + seq)[-n:]], np.int32)
            F = np.asarray(f(run["p"], jnp.asarray(ctx)))[0]
            if T.out_kind(run["cfg"]) == "ce":
                F = np.exp(F - F.max())
            P = np.clip(F, 0, None) ** (1 / temp)
            P = P / P.sum() if P.sum() > 0 else np.ones_like(P) / len(P)
            seq.append(int(rng.choice(len(P), p=P)))
        bts = bytes([meta["bytes"][i - 2] if i >= 2 else 10 for i in seq])
        out.append({"prompt": pr, "text": bts.decode("utf-8", "replace")})
    return out


def image_gallery(name, k=12):
    run = A.load_run(name)
    X, y = run["task"]["evset"]("test", 10000)
    f = jax.jit(run["predict"])
    F = np.concatenate([np.asarray(f(run["p"], jnp.asarray(X[i:i + 2000]))) for i in range(0, len(X), 2000)])
    pred = F.argmax(1)
    wrong = np.where(pred != y)[0]
    conf = F[wrong, pred[wrong]]
    worst = wrong[np.argsort(-conf)[:k]]
    rng = np.random.default_rng(0)
    rand = rng.choice(len(X), k, replace=False)
    pack = lambda i: {"x": (X[i] * 255).astype(np.uint8)[2:30, 2:30].ravel().tolist(), "y": int(y[i]),
                      "pred": int(pred[i]), "scores": np.round(F[i], 3).tolist()}
    return {"errors": [pack(i) for i in worst], "random": [pack(i) for i in rand],
            "confusion": np.bincount(y * 10 + pred, minlength=100).reshape(10, 10).tolist()}


STRUCT_TEXT = ["txt_chi32_lr0.003_ce", "txt_chi8_lr0.003_ce", "txt_chi16_lr0.003_ce", "txt_chi64_lr0.003_ce",
               "txt_chain_chi32_lr0.003_ce", "txt_topo_perm_ce", "txt_topo_recency_ce", "txt_shared_ce", "txt_init_random_ce",
               "txt_chi32_lr0.003", "txt_chain_chi32_lr0.003", "txt_topo_perm", "txt_topo_recency"]
STRUCT_MPS = ["txt_mps_chi32_lr0.003_ce", "txt_mps_chi64_lr0.003_ce", "txt_mps_chi128_ce_lr0.001", "txt_mps_chi256_lr0.001_ce"]
STRUCT_IMG = ["img_mnist_sh_chi32_lr0.003", "img_fashion_sh_chi32_lr0.003", "img_mnist_sh_chi16_lr0.003",
              "img_fashion_sh_chi16_lr0.003", "img_mnist_sh_chi32_lr0.003_ce", "img_fashion_sh_chi32_lr0.003_ce",
              "img_mnist_topo_raster_ce", "img_mnist_topo_perm_ce", "img_fashion_topo_raster_ce", "img_fashion_topo_perm_ce",
              "img_mnist_un_chi32_lr0.003_ce"]
TIME_RUNS = ["txt_chi32_lr0.003_ce", "txt_init0.3_ce", "txt_init1_ce", "txt_init_random_ce", "txt_chain_chi32_lr0.003_ce",
             "txt_chi32_lr0.003", "txt_init_random", "txt_chain_chi32_lr0.003",
             "img_mnist_sh_chi32_lr0.003", "img_fashion_sh_chi32_lr0.003",
             "img_mnist_sh_chi32_lr0.003_ce", "img_mnist_init0.1_ce", "img_mnist_init1_ce", "img_fashion_sh_chi32_lr0.003_ce"]
SAMPLE_RUNS = ["txt_mps_chi32_lr0.003_ce", "txt_mps_chi64_lr0.003_ce", "txt_mps_chi128_ce_lr0.001", "txt_mps_chi256_lr0.001_ce",
               "txt_chi32_lr0.003_ce", "txt_chi32_lr0.003"]
GALLERY_RUNS = ["img_mnist_sh_chi32_lr0.003", "img_fashion_sh_chi16_lr0.003"]


def main():
    prev = json.load(open(OUT)) if os.path.exists(OUT) else {}
    data = {"runs": collect_runs()}
    exists = lambda n: os.path.exists(os.path.join(T.RESULTS, n, "params.npz"))
    if "--skip-struct" in sys.argv:
        for k in ("struct", "rank_time", "untrained", "mi", "samples", "gallery", "ngram_samples"):
            if k in prev:
                data[k] = prev[k]
    else:
        data["mi"] = prev.get("mi") or text_mi()
        data["struct"] = {}
        for nm in STRUCT_MPS:
            if exists(nm):
                print("struct (mps)", nm, flush=True)
                data["struct"][nm] = A.mps_analyze(nm)
        for nm in STRUCT_TEXT + STRUCT_IMG:
            if exists(nm):
                print("struct", nm, flush=True)
                r = A.analyze(nm, n_stats=20000 if nm.startswith("txt") else 5000,
                              n_eval=20000 if nm.startswith("txt") else 5000)
                data["struct"][nm] = r
        data["rank_time"] = {nm: rank_over_time(nm) for nm in TIME_RUNS if exists(nm)}
        data["untrained"] = {nm: untrained_analysis(nm) for nm in ("txt_chi32_lr0.003_ce", "img_mnist_sh_chi32_lr0.003")
                             if exists(nm)}
        data["samples"] = {nm: text_samples(nm) for nm in SAMPLE_RUNS if exists(nm)}
        data["gallery"] = {nm: image_gallery(nm) for nm in GALLERY_RUNS if exists(nm)}
    ng = os.path.join(T.RESULTS, "ngram_samples.json")
    if os.path.exists(ng):
        data["ngram_samples"] = json.load(open(ng))
    json.dump(data, open(OUT, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
