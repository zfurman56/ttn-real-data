"""Report 2 -- internal structure of the trained *trees* (text TTNs and (Fashion-)MNIST TTNs).

python structure_trees.py minnorm <run> [<run> ...]   # cache results/<run>/minnorm.npz (+ minnorm_step0.npz); resumable
python structure_trees.py main                        # all analyses -> report2/data/trees.json
python structure_trees.py test                        # sanity tests only

Three parameter sets per model, labelled everywhere:
  "trained"  -- the gauge training left the model in (primary object);
  "minnorm"  -- the balanced point of the gauge orbit (gauge.min_norm_tree; log-loss models first get the invisible
                softmax shift removed, i.e. the root core is centred over output classes, which is the min-norm shift);
  "step0"    -- the initial parameters (rebuilt from the seed), as initialised.
Gauge-free numbers are labelled "gauge-free".

Core layout (models.py): each stage s holds cores (n_nodes, chi_l, chi_r, c_out) or one shared (chi_l, chi_r, c_out).
Tucker spectra = singular values of the three mode unfoldings of a core: left child leg, right child leg, parent leg.
Leaf state = [1, emb part] (fixed constant channel 0); image leaf feature f = [1, 4x4 patch] / ||.|| (17-dim).
"""
import json
import os
import sys
import time

for _k, _v in (("JAX_PLATFORMS", "cpu"), ("OMP_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
               ("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")):
    os.environ.setdefault(_k, _v)

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

import analysis as A
import data as D
import gauge as GG
import models as M
import train as T

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "report2", "data", "trees.json")

TEXT_RUNS = ["txt_chi32_lr0.003_ce", "txt_chain_chi32_lr0.003_ce"]
IMG_RUNS = ["img_mnist_sh_chi32_lr0.003_ce", "img_mnist_sh_chi32_lr0.003", "img_fashion_sh_chi32_lr0.003"]
SEED_RUNS = ["img_mnist_sh_chi32_lr0.003_ce", "img_mnist_sh_chi32_lr0.003_s1_ce", "img_mnist_sh_chi32_lr0.003_s2_ce"]
ALL_RUNS = TEXT_RUNS + IMG_RUNS + SEED_RUNS[1:]
GAUGES = ("trained", "minnorm", "step0")


# ============================================================================================== io / params
def r4(x, sig=4):
    """Round floats (nested) to `sig` significant digits; NaN/inf -> None."""
    if isinstance(x, dict):
        return {str(k): r4(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v, sig) for v in x]
    if isinstance(x, np.ndarray):
        return r4(x.tolist(), sig)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not np.isfinite(x):
            return None
        return float(f"{x:.{sig}g}")
    return x


def flat(p):
    return {str(i): np.asarray(a) for i, a in enumerate(jax.tree_util.tree_leaves(p))}


def unflat(template, z, dtype=None):
    leaves, treedef = jax.tree_util.tree_flatten(template)
    arr = [np.asarray(z[str(i)]) for i in range(len(leaves))]
    if dtype is not None:
        arr = [a.astype(dtype) for a in arr]
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(a) for a in arr])


def step0_params(run):
    cfg = run["cfg"]
    p0, *_ = T.build_model(cfg, run["task"], jax.random.split(jax.random.PRNGKey(cfg["seed"]))[0])
    return p0


def centre_root(p, cfg):
    """Log-loss: adding the same tensor to every class slice of the root core is invisible under softmax; the min-norm
    choice of that shift is the class mean. (Commutes with every bond gauge.)"""
    if T.out_kind(cfg) != "ce":
        return p
    W = p["cores"][-1]
    return {**p, "cores": list(p["cores"][:-1]) + [W - W.mean(-1, keepdims=True)]}


def mn_path(name, which):
    return os.path.join(T.RESULTS, name, "minnorm.npz" if which == "trained" else "minnorm_step0.npz")


def compute_minnorm(name, which="trained", iters=4000):
    """Min-norm gauge in float64; caches params, gauge matrices S (h_minnorm = h S on every non-root bond, leaf gauge on
    the non-constant channels) and checks."""
    path = mn_path(name, which)
    if os.path.exists(path):
        print("exists", path, flush=True)
        return
    jax.config.update("jax_enable_x64", True)
    run = A.load_run(name)
    p = run["p"] if which == "trained" else step0_params(run)
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)
    pc = centre_root(p, run["cfg"])
    t0 = time.time()
    affine = run["cfg"]["task"] == "text"  # token-embedding leaves: full affine leaf gauge (leaf [1, e] -> [1, e S + c])
    pm, info = GG.min_norm_tree(pc, run["tree"], run["cfg"]["const"], iters=iters, tol=1e-12, affine=affine)
    wall = time.time() - t0
    # function check on held-out data
    X, _ = run["task"]["evset"]("test" if run["cfg"]["task"] == "image" else "val", 2000)
    f = jax.jit(run["predict"])
    F0, F1 = np.asarray(f(p, jnp.asarray(X)), np.float64), np.asarray(f(pm, jnp.asarray(X)), np.float64)
    if T.out_kind(run["cfg"]) == "ce":
        F0, F1 = F0 - F0.mean(1, keepdims=True), F1 - F1.mean(1, keepdims=True)
    rel = float(np.max(np.abs(F0 - F1)) / np.max(np.abs(F0)))
    meta = dict(name=name, which=which, norm_raw=float(GG.tree_norm(p)), norm_centred=info["norm_trained"],
                norm_min=info["norm_min"], ratio=float(GG.tree_norm(p)) / info["norm_min"], func_maxrel=rel, wall=wall,
                affine=affine)
    extra = {"leaf_shift_c": info["c"]} if info.get("c") is not None else {}
    np.savez(path, **flat(pm), **{f"S{i}": S for i, S in enumerate(info["S"])}, **extra, meta=json.dumps(meta))
    print(json.dumps(meta), flush=True)


def load_model(name):
    """dict(run, P={gauge: params (float32)}, S=[gauge matrices trained->minnorm], mn_meta, mn0_meta)."""
    run = A.load_run(name)
    P = {"trained": run["p"], "step0": step0_params(run)}
    z = np.load(mn_path(name, "trained"))
    P["minnorm"] = unflat(run["p"], z, np.float32)
    S = [z[k] for k in sorted([k for k in z.files if k.startswith("S")], key=lambda s: int(s[1:]))]
    out = dict(run=run, P=P, S=S, mn_meta=json.loads(str(z["meta"])))
    if os.path.exists(mn_path(name, "step0")):
        out["mn0_meta"] = json.loads(str(np.load(mn_path(name, "step0"))["meta"]))
    return out


# ============================================================================================== tree geometry
def node_geometry(run):
    """Per internal node: stage, height, children, input positions covered; for images also the pixel box of the region
    (rows r0:r1, cols c0:c1 of the 32x32 padded image)."""
    tree, cfg = run["tree"], run["cfg"]
    n = tree.n_leaves
    stage_of = {int(nid): (s, t) for s, idx in enumerate(tree.stages) for t, nid in enumerate(idx)}
    nodes = []
    for j, (a, b) in enumerate(tree.nodes):
        s, t = stage_of[j]
        leaves = tree.leaves_under(n + j)
        pos = [int(tree.leaf_order[l]) for l in leaves]
        d = dict(id=n + j, stage=s, index=t, height=int(tree.height[n + j]), children=[int(a), int(b)], positions=pos)
        if cfg["task"] == "image":
            r = [q // 8 for q in pos]
            c = [q % 8 for q in pos]
            d["box"] = [4 * min(r), 4 * max(r) + 4, 4 * min(c), 4 * max(c) + 4]
        nodes.append(d)
    return nodes


def core_list(p, tree):
    """[(stage, W (chi_l, chi_r, c_out) numpy f64, [internal node idx j using it])]; shared stage -> one entry."""
    out = []
    for s, idx in enumerate(tree.stages):
        W = np.asarray(p["cores"][s], np.float64)
        if W.ndim == 3:
            out.append((s, W, [int(j) for j in idx]))
        else:
            for t, j in enumerate(idx):
                out.append((s, W[t], [int(j)]))
    return out


# ============================================================================================== Tucker
def unfold(W, mode):
    return np.moveaxis(W, mode, 0).reshape(W.shape[mode], -1)


def tucker(W):
    """HOSVD: factors U_m (columns = mode-m singular vectors), spectra s_m, core S with W = S x1 U0 x2 U1 x3 U2."""
    Us, ss = [], []
    for m in range(3):
        U, s, _ = np.linalg.svd(unfold(W, m), full_matrices=False)
        Us.append(U); ss.append(s)
    S = np.einsum("abc,ai,bj,ck->ijk", W, *Us, optimize=True)
    return Us, ss, S


def from_tucker(S, Us):
    return np.einsum("ijk,ai,bj,ck->abc", S, *Us, optimize=True)


def eff_rank(s):
    return A.eff_rank(np.asarray(s))


def tucker_summary(W, interaction=False):
    _, ss, _ = tucker(W)
    d = {"s_left": ss[0], "s_right": ss[1], "s_parent": ss[2], "er_left": eff_rank(ss[0]), "er_right": eff_rank(ss[1]),
         "er_parent": eff_rank(ss[2]), "norm2": float(np.sum(W ** 2))}
    if interaction:  # height-1 cores: drop the fixed constant channel of both leaves -> pure bilinear block
        _, si, _ = tucker(W[1:, 1:, :])
        d.update({"s_left_int": si[0], "s_right_int": si[1], "s_parent_int": si[2], "er_parent_int": eff_rank(si[2])})
    return d


# ============================================================================================== bond imbalance
def gram_out(W):
    X = W.reshape(-1, W.shape[-1])
    return X.T @ X


def gram_in(W, leg):
    X = unfold(W, leg)
    return X @ X.T


def _psd_sqrt(Aa):
    w, Q = np.linalg.eigh((Aa + Aa.T) / 2)
    return (Q * np.sqrt(np.clip(w, 0, None))) @ Q.T


def bond_imbalance(p, tree, const):
    """One entry per gauge variable (gauge._tree_gauge_vars): A = Gramian of the tensor(s) on the child side of the bond
    (output leg of the child core, or emb^T emb for the leaf map), B = Gramian of the parent-side tensor(s) on that input
    leg (summed over every leg the variable acts on). d||theta||^2 / dX at X = 0 is A - B (the gradient-flow conserved
    imbalance); the min-norm gauge has A = B. removable2 = tr A + tr B - min_P [tr(P A) + tr(P^-1 B)]
    = tr A + tr B - 2 tr (A^1/2 B A^1/2)^1/2: norm^2 removed by balancing this bond alone."""
    var_of, nvar, stage_of = GG._tree_gauge_vars(tree, p)
    n = tree.n_leaves
    chi = p["cores"][0].shape[-2]
    sz = [chi - 1 if const else chi] + [chi] * (nvar - 1)
    Am = [np.zeros((s, s)) for s in sz]
    Bm = [np.zeros((s, s)) for s in sz]
    child_nodes = [[] for _ in range(nvar)]
    nlegs = np.zeros(nvar, int)  # legs of ONE core instance that the variable acts on (closed form exact only if 1)
    parents = [set() for _ in range(nvar)]
    E = np.asarray(p["emb"], np.float64)
    Am[0] += E.T @ E if E.ndim == 2 else np.einsum("nfc,nfd->cd", E, E)
    # translation charge of the affine leaf gauge (token-embedding leaves with a constant channel):
    # d/dc ||theta||^2 / 2 = E^T 1 - sum_legs W_leg[0, 1:]-row cross Gramian  (0 at the affine min-norm point)
    tvec = E.sum(0).copy() if (E.ndim == 2 and const) else None
    for s, W, js in core_list(p, tree):
        is_root = s == len(tree.stages) - 1
        a, b = tree.nodes[js[0]]
        for leg, ch in ((0, a), (1, b)):
            v = var_of[ch]
            nlegs[v] = max(nlegs[v], 1 + int(leg == 1 and var_of[a] == v))
            G = gram_in(W, leg)
            Bm[v] += G[1:, 1:] if (v == 0 and const) else G
            if v == 0 and tvec is not None:
                tvec -= G[1:, 0]
            for j in js:
                parents[v].add(n + j)
        if not is_root:
            v = var_of[n + js[0]]
            Am[v] += gram_out(W)
            child_nodes[v] += [n + j for j in js]
    out = []
    for v in range(nvar):
        Aa, Bb = Am[v], Bm[v]
        Ah = _psd_sqrt(Aa)
        best = 2 * np.trace(_psd_sqrt(Ah @ Bb @ Ah))
        out.append(dict(var=v, child_nodes=child_nodes[v] if v else "leaves", parents=sorted(parents[v]),
                        trA=float(np.trace(Aa)), trB=float(np.trace(Bb)),
                        imb_rel=float(np.linalg.norm(Aa - Bb) / (np.linalg.norm(Aa) + np.linalg.norm(Bb))),
                        log_tr_ratio=float(np.log10(np.trace(Aa) / np.trace(Bb))),
                        removable2=float(np.trace(Aa) + np.trace(Bb) - best) if nlegs[v] == 1 else None,
                        legs_per_core=int(nlegs[v]),
                        D_eig=np.linalg.eigvalsh(Aa - Bb), D_fro=float(np.linalg.norm(Aa - Bb)), D=Aa - Bb))
    if tvec is not None:
        out[0]["translation_charge"] = tvec
        out[0]["translation_charge_norm"] = float(np.linalg.norm(tvec))
    return out


# ============================================================================================== data / states / eval
def leaf_in(run, p, X):
    cfg = run["cfg"]
    if cfg["task"] == "text":
        return M.leaf_states(p, X, run["tree"], "embed", cfg["const"])
    return M.leaf_states(p, T.patch_features(X), run["tree"], "linear", cfg["const"])


_FN = {}


def _fn(run, kind):
    key = (id(run["tree"]), kind)
    if key not in _FN:
        tree = run["tree"]
        if kind == "pred":
            _FN[key] = jax.jit(run["predict"])
        else:
            _FN[key] = jax.jit(lambda p, X: M.contract(p, leaf_in(run, p, X), tree, return_states=True)[1])
    return _FN[key]


def predict(run, p, X, bs=2000):
    f = _fn(run, "pred")
    return np.concatenate([np.asarray(f(p, jnp.asarray(X[i:i + bs])), np.float64) for i in range(0, len(X), bs)])


def evaluate(run, p, X, y, refit=False):
    """acc / bpb / brier; refit=True also the metric after refitting one global output scale on the same data
    (a perturbed core changes the overall logit scale multiplicatively; this separates scale from structure)."""
    F = predict(run, p, X)
    kind = T.out_kind(run["cfg"])
    C = run["task"]["C"]
    m = T.metrics(F, y, C, kind=kind)
    out = {k: m[k] for k in ("acc", "bpb", "brier")}
    if refit:
        if kind == "ce":
            from scipy.optimize import minimize_scalar
            Fc = F - F.mean(1, keepdims=True)
            def nll(la):
                Z = np.exp(la) * Fc
                Z = Z - Z.max(1, keepdims=True)
                return -np.mean(Z[np.arange(len(y)), y] - np.log(np.exp(Z).sum(1)))
            r = minimize_scalar(nll, bounds=(-12, 8), method="bounded")
            out["bpb_refit"] = float(r.fun / np.log(2))
            out["refit_scale"] = float(np.exp(r.x))
        else:
            Y = np.eye(C)[y]
            a = float(np.sum(F * Y) / max(np.sum(F * F), 1e-300))
            out["brier_refit"] = float(np.mean(np.sum((a * F - Y) ** 2, 1)))
            out["refit_scale"] = a
    return out


def norm_match(run, H, s, js, W, Wn):
    """Scalar c such that the masked core c*Wn gives the same mean log-norm of its output states over the data as W
    (children states unchanged: only this core is modified). H: pool states of the unmodified model."""
    tree = run["tree"]
    pos, _ = M.pool_positions(tree)
    ce = T.out_kind(run["cfg"]) == "ce"
    d = []
    for j in js:
        a, b = tree.nodes[j]
        L, R = H[:, pos[a]].astype(np.float64), H[:, pos[b]].astype(np.float64)
        v0 = np.einsum("ni,nj,ijk->nk", L, R, W, optimize=True)
        v1 = np.einsum("ni,nj,ijk->nk", L, R, Wn, optimize=True)
        if ce and s == len(tree.stages) - 1:
            v0, v1 = v0 - v0.mean(1, keepdims=True), v1 - v1.mean(1, keepdims=True)
        d.append(np.mean(np.log(np.linalg.norm(v0, axis=1) + 1e-300)) - np.mean(np.log(np.linalg.norm(v1, axis=1) + 1e-300)))
    return float(np.exp(np.mean(d)))


def pool_states(run, p, X, bs=1000):
    """Normalised states [N, P, chi] of every non-root pool position (layout: models.pool_positions)."""
    f = _fn(run, "states")
    return np.concatenate([np.asarray(f(p, jnp.asarray(X[i:i + bs]))) for i in range(0, len(X), bs)])


def eval_set(run, n):
    split = "test" if run["cfg"]["task"] == "image" else "val"
    return run["task"]["evset"](split, n)


def replace_core(p, tree, s, js, Wn):
    cores = list(p["cores"])
    if cores[s].ndim == 3:
        cores[s] = jnp.asarray(Wn, cores[s].dtype)
    else:
        t = list(np.asarray(tree.stages[s])).index(js[0])
        cores[s] = cores[s].at[t].set(jnp.asarray(Wn, cores[s].dtype))
    return {**p, "cores": cores}


# ============================================================================================== 1. Tucker + gauge
def part_tucker(mod):
    run = mod["run"]
    tree, const = run["tree"], run["cfg"]["const"]
    out = {}
    for g in GAUGES:
        p = mod["P"][g]
        cores = []
        for s, W, js in core_list(p, tree):
            d = tucker_summary(W, interaction=(s == 0 and const))
            d.update(stage=s, height=s + 1, nodes=[tree.n_leaves + j for j in js])
            cores.append(d)
        E = np.asarray(p["emb"], np.float64)
        out[g] = dict(cores=cores, emb_s=np.linalg.svd(E.reshape(-1, E.shape[-1]), compute_uv=False),
                      norm2_total=float(GG.tree_norm(p)), norm2_emb=float(np.sum(E ** 2)),
                      bonds=bond_imbalance(p, tree, const))
    # conserved charge D = A - B (exactly conserved by gradient flow, not by Adam): drift from step 0 to trained
    drift = []
    for bt, b0 in zip(out["trained"]["bonds"], out["step0"]["bonds"]):
        dd = dict(var=bt["var"], D_drift_fro=float(np.linalg.norm(bt["D"] - b0["D"])), D0_fro=b0["D_fro"], Dtrained_fro=bt["D_fro"],
                  trA_trained=bt["trA"], trB_trained=bt["trB"])
        if "translation_charge" in bt:
            dd["translation_drift"] = float(np.linalg.norm(bt["translation_charge"] - b0["translation_charge"]))
        drift.append(dd)
    out["charge_drift"] = drift
    for g in GAUGES:
        for b in out[g]["bonds"]:
            b.pop("D")
            b.pop("translation_charge", None)
    mm = mod["mn_meta"]
    out["gauge_summary"] = dict(norm2_trained=mm["norm_raw"], norm2_trained_centred=mm["norm_centred"],
                                norm2_minnorm=mm["norm_min"], ratio=mm["ratio"], func_maxrel=mm["func_maxrel"])
    if "mn0_meta" in mod:
        m0 = mod["mn0_meta"]
        out["gauge_summary"].update(norm2_step0=m0["norm_raw"], norm2_step0_minnorm=m0["norm_min"], ratio_step0=m0["ratio"])
    return out


# ============================================================================================== 2a. text byte pairs
_BIGRAM = {}


def bigram_counts():
    if "J" not in _BIGRAM:
        arrs, meta = D.load_text()
        a = arrs["train"][:50_000_000].astype(np.int64)
        V = len(meta["vocab"])
        _BIGRAM["J"] = np.bincount(a[:-1] * V + a[1:], minlength=V * V).reshape(V, V).astype(np.float64)
        _BIGRAM["vocab"] = meta["vocab"]
    return _BIGRAM["J"], _BIGRAM["vocab"]


def byte_label(s):
    return {" ": "␣", "\n": "\\n", "<eos>": "¶", "<unk>": "?"}.get(s, s)


def _r2(Xf, y):
    Xf = np.concatenate([np.ones((len(y), 1)), Xf], 1)
    coef, *_ = np.linalg.lstsq(Xf, y, rcond=None)
    return float(1 - np.sum((y - Xf @ coef) ** 2) / np.sum((y - y.mean()) ** 2))


def _subspace_cos(U1, U2):
    return np.linalg.svd(U1.T @ U2, compute_uv=False)


def part_text_pairs(mod, n_freq=40, n_comp=3, n_list=8, full_maps_nodes=None):
    run = mod["run"]
    tree = run["tree"]
    J, vocab = bigram_counts()
    V = J.shape[0]
    P = J / J.sum()
    freq = np.argsort(-J.sum(1))[:n_freq]
    labels = [byte_label(vocab[i]) for i in freq]
    Ps = (J + 0.5) / (J + 0.5).sum()
    PMI = np.log(Ps) - np.log(Ps.sum(1, keepdims=True)) - np.log(Ps.sum(0, keepdims=True))
    pmiF = PMI[np.ix_(freq, freq)]
    maskF = J[np.ix_(freq, freq)] >= 20
    Up, sp, Vpt = np.linalg.svd(pmiF)
    frequent_pair = P >= 1e-4
    Aa, Bb = np.meshgrid(np.arange(V), np.arange(V), indexing="ij")
    onehot_add = np.concatenate([np.eye(n_freq)[np.repeat(np.arange(n_freq), n_freq)],
                                 np.eye(n_freq)[np.tile(np.arange(n_freq), n_freq)]], 1)[maskF.ravel()]
    res = dict(bytes=labels, pmi=pmiF, pmi_mask=maskF.astype(int).ravel().tolist(),
               pmi_svd=dict(s=sp[:8], u=Up[:, :n_comp].T, v=Vpt[:n_comp]),
               r2_additive_baseline=_r2(onehot_add, pmiF[maskF]), nodes=[])
    geo = {d["id"]: d for d in node_geometry(run)}
    for s, W0, js in core_list(mod["P"]["trained"], tree):
        if s != 0:
            continue
        j = js[0]
        nd = dict(node=tree.n_leaves + j, positions=geo[tree.n_leaves + j]["positions"], gauges={})
        for g in GAUGES:
            p = mod["P"][g]
            W = [w for (ss, w, jj) in core_list(p, tree) if ss == 0 and jj[0] == j][0]
            E = np.asarray(p["emb"], np.float64)
            Lm = np.concatenate([np.ones((V, 1)), E], 1)
            Tab = np.einsum("ai,bj,ijk->abk", Lm, Lm, W, optimize=True)
            m = np.einsum("ab,abk->k", P, Tab)
            Zc = (Tab - m)
            U, sv, Vt = np.linalg.svd((np.sqrt(P)[..., None] * Zc).reshape(V * V, -1), full_matrices=False)
            score = np.einsum("abk,rk->rab", Zc, Vt[:n_comp])
            gd = dict(var_frac=(sv ** 2 / np.sum(sv ** 2))[:8])
            # gauge-free: PMI as a linear readout of the full state; gauge-dependent: of the top-k components
            TabF = Tab[np.ix_(freq, freq)][maskF]
            gd["r2_pmi_state"] = _r2(TabF, pmiF[maskF])
            gd["r2_pmi_state_normalised"] = _r2(TabF / np.linalg.norm(TabF, axis=1, keepdims=True), pmiF[maskF])
            scoreF_all = np.einsum("abk,rk->rab", Zc, Vt[:8])[:, freq][:, :, freq][:, maskF].T
            gd["r2_pmi_topk"] = {k: _r2(scoreF_all[:, :k], pmiF[maskF]) for k in (1, 2, 4, 8)}
            # first-/second-byte subspaces of the table vs PMI singular subspaces (40 frequent bytes)
            ZF = Zc[np.ix_(freq, freq)]
            U1 = np.linalg.svd(ZF.reshape(n_freq, -1), full_matrices=False)[0][:, :4]
            U2 = np.linalg.svd(ZF.transpose(1, 0, 2).reshape(n_freq, -1), full_matrices=False)[0][:, :4]
            gd["cos_first_byte_vs_pmi_left"] = _subspace_cos(U1, Up[:, :4])
            gd["cos_second_byte_vs_pmi_right"] = _subspace_cos(U2, Vpt[:4].T)
            if g != "step0":
                comps = []
                for r in range(n_comp):
                    sc = score[r]
                    sgn = 1.0
                    order = np.argsort(np.where(frequent_pair, -sc, np.inf).ravel())
                    order_b = np.argsort(np.where(frequent_pair, sc, np.inf).ravel())
                    pair = lambda f: byte_label(vocab[f // V]) + byte_label(vocab[f % V])
                    mapF = sc[np.ix_(freq, freq)]
                    c = dict(map=mapF / np.max(np.abs(mapF)), scale=float(np.max(np.abs(mapF))),
                             top=[pair(f) for f in order[:n_list]], bottom=[pair(f) for f in order_b[:n_list]],
                             corr_pmi=float(np.corrcoef(mapF[maskF], pmiF[maskF])[0, 1]))
                    if full_maps_nodes is not None and (tree.n_leaves + j) not in full_maps_nodes and g == "minnorm":
                        c.pop("map")
                    comps.append(c)
                gd["components"] = comps
            nd["gauges"][g] = gd
        res["nodes"].append(nd)
    return res


def check_text_table(mod, n=500):
    """Sanity: the byte-pair table reproduces the height-1 node states of contract (cosine)."""
    run = mod["run"]
    p, tree = mod["P"]["trained"], run["tree"]
    X, _ = eval_set(run, n)
    H = pool_states(run, p, X)
    pos, _ = M.pool_positions(tree)
    E = np.asarray(p["emb"], np.float64)
    Lm = np.concatenate([np.ones((E.shape[0], 1)), E], 1)
    worst = 1.0
    for s, W, js in core_list(p, tree):
        if s != 0:
            continue
        a, b = tree.nodes[js[0]]
        xa, xb = X[:, tree.leaf_order[a]], X[:, tree.leaf_order[b]]
        v = np.einsum("ni,nj,ijk->nk", Lm[xa], Lm[xb], W, optimize=True)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        worst = min(worst, float(np.min(np.sum(v * H[:, pos[tree.n_leaves + js[0]]], 1))))
    return worst


# ============================================================================================== 2b/2c/2d. image templates
def _sign_fix(u):
    return u * (1.0 if u[np.argmax(np.abs(u))] >= 0 else -1.0)


def part_leaf_templates(mod, k=12):
    out = {}
    for g in GAUGES:
        E = np.asarray(mod["P"][g]["emb"], np.float64)  # [17, chi-1]
        U, s, _ = np.linalg.svd(E, full_matrices=False)
        T_ = np.stack([_sign_fix(U[:, r]) for r in range(min(k, U.shape[1]))])
        out[g] = dict(s=s, const=T_[:, 0], templates=T_[:, 1:], U=U)
    return out


def ext_leafmap(E):
    """[1, f] (18) -> leaf state [1, f E] (chi)."""
    d, c = E.shape
    Et = np.zeros((d + 1, c + 1))
    Et[0, 0] = 1.0
    Et[1:, 1:] = E
    return Et


def pulled_back_level1(p):
    E = np.asarray(p["emb"], np.float64)
    W = np.asarray(p["cores"][0], np.float64)
    Et = ext_leafmap(E)
    return np.einsum("ai,bj,ijk->abk", Et, Et, W, optimize=True)  # [18, 18, chi]: over [1, f_left] x [1, f_right]


def part_level1(mod, n_dir=6, n_pair=2):
    out = {}
    for g in ("trained", "minnorm", "step0"):
        Q = pulled_back_level1(mod["P"][g])
        Uo, so, _ = np.linalg.svd(unfold(Q, 2), full_matrices=False)
        dirs = []
        for m in range(n_dir):
            Mm = np.einsum("abk,k->ab", Q, Uo[:, m])
            pix = Mm[2:, 2:]
            Ul, sl, Vrt = np.linalg.svd(pix)
            pairs = []
            for r in range(n_pair):
                l, rr = Ul[:, r], Vrt[r]
                sg = 1.0 if l[np.argmax(np.abs(l))] >= 0 else -1.0
                pairs.append(dict(sigma=float(sl[r]), left=sg * l, right=sg * rr))
            dirs.append(dict(s_parent=float(so[m]), frac_pixel_block=float(np.sum(pix ** 2) / np.sum(Mm ** 2)),
                             pix_sv=sl[:6], pairs=pairs, lin_left=Mm[2:, 0], lin_right=Mm[0, 2:], bias=float(Mm[0, 0])))
        # input-side subspaces in the fixed pixel basis (comparable across seeds): mode-0/1 of the pixel block
        Qp = Q[2:, 2:, :]
        out[g] = dict(s_parent=so, dirs=dirs,
                      U_left=np.linalg.svd(unfold(Qp, 0), full_matrices=False)[0][:, :8],
                      U_right=np.linalg.svd(unfold(Qp, 1), full_matrices=False)[0][:, :8])
    return out


def check_level1(mod, n=200):
    """Sanity: [1,f_L]^T Q [1,f_R] reproduces the level-1 states of contract (cosine)."""
    run = mod["run"]
    p, tree = mod["P"]["trained"], run["tree"]
    X, _ = eval_set(run, n)
    H = pool_states(run, p, X)
    pos, _ = M.pool_positions(tree)
    Q = pulled_back_level1(p)
    F = np.asarray(T.patch_features(X), np.float64)  # [N, 64, 17] in raster patch order
    g = np.concatenate([np.ones(F.shape[:2] + (1,)), F], -1)
    worst = 1.0
    for j in tree.stages[0][:8]:
        a, b = tree.nodes[int(j)]
        v = np.einsum("na,nb,abk->nk", g[:, tree.leaf_order[a]], g[:, tree.leaf_order[b]], Q, optimize=True)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        worst = min(worst, float(np.min(np.sum(v * H[:, pos[tree.n_leaves + int(j)]], 1))))
    return worst


def part_extremes(mod, states, X, heights=(1, 2, 3, 4, 5), patch=27, n_dir=3, k=5, gauges=("trained", "minnorm")):
    run = mod["run"]
    tree = run["tree"]
    pos, _ = M.pool_positions(tree)
    geo = node_geometry(run)
    out = {}
    for g in gauges:
        H = states[g]
        res = []
        for h in heights:
            nd = [d for d in geo if d["height"] == h and patch in d["positions"]][0]
            W = np.asarray(mod["P"][g]["cores"][nd["stage"]], np.float64)
            W = W if W.ndim == 3 else W[nd["index"]]
            Uo, so, _ = np.linalg.svd(unfold(W, 2), full_matrices=False)
            r0, r1, c0, c1 = nd["box"]
            hs = H[:, pos[nd["id"]]].astype(np.float64)
            dirs = []
            for r in range(n_dir):
                u = _sign_fix(Uo[:, r])
                sc = hs @ u
                o = np.argsort(sc)
                crop = lambda ii: [(X[i, r0:r1, c0:c1] * 255).round().astype(np.uint8).ravel().tolist() for i in ii]
                dirs.append(dict(r=r, s=float(so[r]), top=crop(o[::-1][:k]), bottom=crop(o[:k]),
                                 top_scores=sc[o[::-1][:k]], bottom_scores=sc[o[:k]],
                                 score_q=np.quantile(sc, [0.01, 0.25, 0.5, 0.75, 0.99])))
            res.append(dict(node=nd["id"], height=h, box=nd["box"], shape=[r1 - r0, c1 - c0], dirs=dirs))
        out[g] = res
    return out


# ============================================================================================== 3. class structure (images)
def _overlap(Us, r):
    C = len(Us)
    O = np.zeros((C, C))
    for a in range(C):
        for b in range(C):
            O[a, b] = np.sum((Us[a][:, :r].T @ Us[b][:, :r]) ** 2) / r
    return O


def _psd_pow(Aa, pw, floor=1e-10):
    w, Q = np.linalg.eigh((Aa + Aa.T) / 2)
    keep = w > floor * w.max()
    wp = np.where(keep, np.clip(w, 1e-300, None) ** pw, 0.0)
    return (Q * wp) @ Q.T


def root_class_analysis(W, r=4):
    C = W.shape[-1]
    chi = W.shape[0]
    s, Ur, Uc, er, e4 = [], [], [], [], []
    for c in range(C):
        U, sv, Vt = np.linalg.svd(W[:, :, c])
        s.append(sv); Ur.append(U); Uc.append(Vt.T); er.append(eff_rank(sv)); e4.append(float(np.sum(sv[:r] ** 2) / np.sum(sv ** 2)))
    Or, Oc = _overlap(Ur, r), _overlap(Uc, r)
    off = ~np.eye(C, dtype=bool)
    joint_l = eff_rank(np.linalg.svd(unfold(W, 0), compute_uv=False))
    joint_r = eff_rank(np.linalg.svd(unfold(W, 1), compute_uv=False))
    return dict(s=np.array(s), er=er, energy_top4=e4, overlap_rows=Or, overlap_cols=Oc,
                mean_off_overlap_rows=float(Or[off].mean()), mean_off_overlap_cols=float(Oc[off].mean()),
                random_baseline=r / chi, er_joint_left=joint_l, er_joint_right=joint_r, er_sum_classes=float(np.sum(er)))


def part_root_classes(mod, states):
    run = mod["run"]
    tree, cfg = run["tree"], run["cfg"]
    pos, _ = M.pool_positions(tree)
    a, b = tree.nodes[-1]
    out = {}
    ce = T.out_kind(cfg) == "ce"
    Wt = np.asarray(mod["P"]["trained"]["cores"][-1][0], np.float64)
    out["trained"] = root_class_analysis(Wt)
    if ce:
        out["trained_centred"] = root_class_analysis(Wt - Wt.mean(-1, keepdims=True))
    out["minnorm"] = root_class_analysis(np.asarray(mod["P"]["minnorm"]["cores"][-1][0], np.float64))
    out["step0"] = root_class_analysis(np.asarray(mod["P"]["step0"]["cores"][-1][0], np.float64))
    # gauge-free (data metric): G_L^1/2 W_c G_R^1/2 with G = E[h h^T] of the (trained-gauge normalised) child states
    H = states["trained"]
    hl, hr = H[:, pos[a]].astype(np.float64), H[:, pos[b]].astype(np.float64)
    GL, GR = hl.T @ hl / len(hl), hr.T @ hr / len(hr)
    Wc = Wt - Wt.mean(-1, keepdims=True) if ce else Wt
    out["gauge_free"] = root_class_analysis(np.einsum("ia,abc,bj->ijc", _psd_pow(GL, 0.5), Wc, _psd_pow(GR, 0.5), optimize=True))
    # same with the child-state covariances (mean state removed from the metric)
    CL, CR = np.cov(hl.T, bias=True), np.cov(hr.T, bias=True)
    out["gauge_free_cov"] = root_class_analysis(np.einsum("ia,abc,bj->ijc", _psd_pow(CL, 0.5), Wc, _psd_pow(CR, 0.5), optimize=True))
    return out


def part_class_means(mod, states, y):
    """Class-mean (normalised) states per pool position, centred over classes. sep = between-class variance / total
    variance (trained/minnorm/step0 gauge); *_gf = after whitening by the total covariance (gauge-free; sep_gf =
    tr(St^+ Sb)/(C-1)). Positions whose state is constant on the data (all-padding patches) are excluded (None)."""
    run = mod["run"]
    tree = run["tree"]
    lv = A.levels(tree)
    C = 10
    out = {}
    for g in states:
        H = states[g].astype(np.float64)
        per = dict(er=[], sep=[], er_gf=[], sep_gf=[])
        cos_h, cos_h_gf = {}, {}
        for q in range(H.shape[1]):
            h = H[:, q]
            mu = np.stack([h[y == c].mean(0) for c in range(C)])
            Mc = mu - mu.mean(0)
            hc = h - h.mean(0)
            St = hc.T @ hc / len(h)
            if np.trace(St) < 1e-10:
                for k in per:
                    per[k].append(np.nan)
                continue
            sv = np.linalg.svd(Mc, compute_uv=False)
            per["er"].append(eff_rank(sv))
            per["sep"].append(float(np.sum(Mc ** 2) / C / np.trace(St)))
            Mw = Mc @ _psd_pow(St, -0.5, floor=1e-8)
            per["er_gf"].append(eff_rank(np.linalg.svd(Mw, compute_uv=False)))
            per["sep_gf"].append(float(np.sum(Mw ** 2) / C / (C - 1)))
            for dct, Mx in ((cos_h, Mc), (cos_h_gf, Mw)):
                Nn = Mx / np.linalg.norm(Mx, axis=1, keepdims=True)
                dct.setdefault(int(lv[q]), []).append(Nn @ Nn.T)
        byh = []
        for L in sorted(cos_h):
            idx = lv == L
            mean = lambda k: float(np.nanmean(np.array(per[k])[idx]))
            byh.append(dict(height=L, er=mean("er"), sep=mean("sep"), er_gf=mean("er_gf"), sep_gf=mean("sep_gf"),
                            n_nodes=int(np.sum(np.isfinite(np.array(per["er"])[idx]))),
                            cos=np.mean(cos_h[L], 0), cos_gf=np.mean(cos_h_gf[L], 0)))
        out[g] = dict(per_pos=per, by_height=byh)
    out["pool_level"] = lv.tolist()
    return out


# ============================================================================================== 4. block structure
def block_cluster(S2, K, rng, restarts=10, iters=50):
    """Balanced assignment of every index of every mode to K blocks maximising the squared mass in the K diagonal
    blocks {i, j, k all in block q}. Alternating exact balanced assignment per mode (Hungarian); best of restarts."""
    sizes = [np.repeat(np.arange(K), [len(a) for a in np.array_split(np.arange(d), K)]) for d in S2.shape]
    tot = S2.sum()
    best = (-1, None)
    for rs in range(restarts):
        lab = [sz.copy() if rs == 0 else rng.permutation(sz) for sz in sizes]
        for _ in range(iters):
            changed = False
            for m in range(3):
                o = [x for x in range(3) if x != m]
                Tm = np.moveaxis(S2, [m] + o, [0, 1, 2])
                H1, H2 = np.eye(K)[lab[o[0]]], np.eye(K)[lab[o[1]]]
                mass = np.einsum("ijk,jq,kq->iq", Tm, H1, H2, optimize=True)
                rows, cols = linear_sum_assignment(-mass[:, sizes[m]])
                new = sizes[m][cols]
                if np.any(new != lab[m]):
                    changed, lab[m] = True, new
            if not changed:
                break
        f = block_mass(S2, lab) / tot
        if f > best[0]:
            best = (f, [l.copy() for l in lab])
    return best[1]


def block_mask(lab):
    return (lab[0][:, None, None] == lab[1][None, :, None]) & (lab[1][None, :, None] == lab[2][None, None, :])


def block_mass(S2, lab):
    return float(np.sum(S2 * block_mask(lab)))


def part_blocks(mod, X, y, gauges=("trained", "minnorm"), Ks=(2, 4), aff_nodes=None, seed=0):
    run = mod["run"]
    tree = run["tree"]
    rng = np.random.default_rng(seed)
    out = {"full": {g: evaluate(run, mod["P"][g], X, y, refit=True) for g in gauges}}
    gauss = {}
    for g in gauges:
        p = mod["P"][g]
        Hs = pool_states(run, p, X[:2000])
        res = []
        for s, W, js in core_list(p, tree):
            Us, ss, S = tucker(W)
            S2 = S ** 2
            tot = S2.sum()
            imax = np.unravel_index(np.argmax(S2), S2.shape)
            d = dict(stage=s, height=s + 1, nodes=[tree.n_leaves + j for j in js], shape=list(W.shape),
                     top_entry_frac=float(S2[imax] / tot), K={})
            assert np.allclose(from_tucker(S, Us), W, atol=1e-6 * np.abs(W).max())
            for K in Ks:
                lab = block_cluster(S2, K, rng)
                msk = block_mask(lab)
                f = float(np.sum(S2 * msk) / tot)
                f_ex = float((np.sum(S2 * msk) - S2[imax] * msk[imax]) / (tot - S2[imax]))
                for _ in range(500):  # random control: same block sizes, but keep the dominant entry on-block like the fit
                    rl = [rng.permutation(l) for l in lab]
                    if block_mask(rl)[imax]:
                        break
                frand = float(np.mean([block_mass(S2, [rng.permutation(l) for l in lab]) / tot for _ in range(20)]))
                gk = (tuple(W.shape), K)
                if gk not in gauss:
                    Z = rng.normal(size=W.shape) ** 2
                    gauss[gk] = block_mass(Z, block_cluster(Z, K, rng, restarts=4)) / Z.sum()
                Wb = from_tucker(S * msk, Us)
                Wr = from_tucker(S * block_mask(rl), Us)
                cb, cr = norm_match(run, Hs, s, js, W, Wb), norm_match(run, Hs, s, js, W, Wr)
                d["K"][K] = dict(mass=f, mass_excl_top=f_ex, mass_random_assign=frand, mass_gaussian_optimised=gauss[gk],
                                 kept_entries=float(msk.mean()), labels=lab, norm_match_scale=[cb, cr],
                                 metric_block=evaluate(run, replace_core(p, tree, s, js, cb * Wb), X, y, refit=True),
                                 metric_random_block=evaluate(run, replace_core(p, tree, s, js, cr * Wr), X, y, refit=True))
            if aff_nodes is None or any((tree.n_leaves + j) in aff_nodes for j in js):
                lab = d["K"][max(Ks)]["labels"]
                o = [np.lexsort((np.arange(len(l)), l)) for l in lab]
                S2o = S2[np.ix_(o[0], o[1], o[2])]
                d["affinity"] = dict(order=o, lr=np.log10(S2o.sum(2) / tot + 1e-12), lp=np.log10(S2o.sum(1) / tot + 1e-12),
                                     rp=np.log10(S2o.sum(0) / tot + 1e-12))
            res.append(d)
            print(f"   blocks {run['cfg']['name']} {g} stage {s} nodes {d['nodes'][:2]} "
                  f"K2 {d['K'][2]['mass']:.3f} {d['K'][2]['metric_block']} | rand {d['K'][2]['metric_random_block']}", flush=True)
        out[g] = res
    return out


# ============================================================================================== per-model driver
CACHE = os.path.join(ROOT, "report2", "data", ".cache_trees")


def _nodes_on_path(run, pos_target, heights):
    geo = node_geometry(run)
    return [d["id"] for d in geo if d["height"] in heights and pos_target in d["positions"]]


def redo_parts(name, parts):
    """Recompute selected image/text parts of an existing cache entry (parts: subset of class_means, root_classes,
    blocks, extremes, pairs)."""
    path = os.path.join(CACHE, name + ".json")
    out = json.load(open(path))
    mod = load_model(name)
    run = mod["run"]
    X, y = eval_set(run, 10000) if set(parts) - {"tucker"} else (None, None)
    if run["cfg"]["task"] == "image" and set(parts) & {"class_means", "root_classes", "extremes"}:
        states = {g: pool_states(run, mod["P"][g], X) for g in GAUGES}
        if "class_means" in parts:
            out["class_means"] = part_class_means(mod, states, y)
        if "root_classes" in parts:
            out["root_classes"] = part_root_classes(mod, states)
        if "extremes" in parts:
            out["extremes"] = part_extremes(mod, states, X)
        del states
    if "tucker" in parts:
        out["tucker"] = part_tucker(mod)
        out["checks"]["minnorm_max_bond_imb_rel"] = max(b["imb_rel"] for b in out["tucker"]["minnorm"]["bonds"])
    if "pairs" in parts:
        out["pairs"] = part_text_pairs(mod, full_maps_nodes=set(_nodes_on_path(run, 15, {1}) + _nodes_on_path(run, 0, {1})))
    if "blocks" in parts:
        aff = None
        if run["cfg"]["task"] == "text":
            hs = {1, 2, 3, 4} if run["cfg"]["topo"] == "balanced" else {1, 4, 8, 12, 15}
            aff = set(_nodes_on_path(run, 15, hs) + _nodes_on_path(run, 0, hs))
        out["blocks"] = part_blocks(mod, X, y, aff_nodes=aff)
    json.dump(r4(out), open(path, "w"))
    print(name, "redone", parts, flush=True)


def analyse_model(name, light=False):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name + ".json")
    if os.path.exists(path):
        print("cached", path, flush=True)
        return
    t0 = time.time()
    mod = load_model(name)
    run = mod["run"]
    cfg, tree = run["cfg"], run["tree"]
    pos, _ = M.pool_positions(tree)
    out = dict(name=name, cfg={k: cfg.get(k) for k in ("task", "dataset", "topo", "chi", "n", "shared", "loss", "seed", "const")},
               loss=T.out_kind(cfg), geometry=node_geometry(run), n_leaves=tree.n_leaves,
               leaf_order=tree.leaf_order.tolist(), pool_pos=pos.tolist(), pool_level=A.levels(tree).tolist())
    out["tucker"] = part_tucker(mod)
    print(name, "tucker done", round(time.time() - t0), flush=True)
    checks = {"minnorm_func_maxrel": mod["mn_meta"]["func_maxrel"],
              "minnorm_max_bond_imb_rel": max(b["imb_rel"] for b in out["tucker"]["minnorm"]["bonds"])}
    W = np.asarray(mod["P"]["trained"]["cores"][0], np.float64)
    W = W if W.ndim == 3 else W[0]
    Us, _, S = tucker(W)
    checks["tucker_reconstruct_relerr"] = float(np.linalg.norm(from_tucker(S, Us) - W) / np.linalg.norm(W))
    if cfg["task"] == "image":
        out["leaf_templates"] = part_leaf_templates(mod)
        out["level1"] = part_level1(mod)
        checks["level1_pullback_min_cos"] = check_level1(mod)
        if light:
            out["checks"] = checks
            json.dump(r4(out), open(path, "w"))
            return
        X, y = eval_set(run, 10000)
        states = {g: pool_states(run, mod["P"][g], X) for g in GAUGES}
        print(name, "states done", round(time.time() - t0), flush=True)
        out["extremes"] = part_extremes(mod, states, X)
        out["root_classes"] = part_root_classes(mod, states)
        out["class_means"] = part_class_means(mod, states, y)
        del states
        print(name, "class parts done", round(time.time() - t0), flush=True)
        out["blocks"] = part_blocks(mod, X, y)
    else:
        X, y = eval_set(run, 10000)
        out["pairs"] = part_text_pairs(mod, full_maps_nodes=set(_nodes_on_path(run, 15, {1}) + _nodes_on_path(run, 0, {1})))
        checks["pair_table_min_cos"] = check_text_table(mod)
        print(name, "pairs done", round(time.time() - t0), flush=True)
        hs = {1, 2, 3, 4} if cfg["topo"] == "balanced" else {1, 4, 8, 12, 15}
        aff = set(_nodes_on_path(run, 15, hs) + _nodes_on_path(run, 0, hs))
        out["blocks"] = part_blocks(mod, X, y, aff_nodes=aff)
    # sanity: K=1 "block" (everything kept) reproduces the model
    s, W, js = core_list(mod["P"]["trained"], tree)[0]
    Us, _, S = tucker(W)
    X, y = eval_set(run, 2000)
    m0 = evaluate(run, mod["P"]["trained"], X, y)
    m1 = evaluate(run, replace_core(mod["P"]["trained"], tree, s, js, from_tucker(S, Us)), X, y)
    checks["full_rank_reconstruct_metric_diff"] = abs(m0["bpb"] - m1["bpb"])
    out["checks"] = checks
    out["wall"] = time.time() - t0
    json.dump(r4(out), open(path, "w"))
    print(name, "done", round(time.time() - t0), json.dumps(r4(checks)), flush=True)


# ============================================================================================== 5. seeds + merge
def _mean_cos2(Ua, Ub, k):
    return float(np.sum((Ua[:, :k].T @ Ub[:, :k]) ** 2) / k)


def part_seeds(C):
    names = [n for n in SEED_RUNS if n in C]
    out = dict(runs=names, levels=[])
    nst = len(C[names[0]]["tucker"]["minnorm"]["cores"])
    for g in ("minnorm", "trained"):
        lev = []
        for s in range(nst):
            e = dict(stage=s, height=s + 1)
            for mode in ("s_left", "s_right", "s_parent"):
                sp = [np.array(C[n]["tucker"][g]["cores"][s][mode]) for n in names]
                spn = [x / np.linalg.norm(x) for x in sp]
                d = [float(np.linalg.norm(spn[a] - spn[b])) for a in range(len(sp)) for b in range(a + 1, len(sp))]
                e[mode] = sp
                e[mode + "_pair_dist"] = d
                e[mode.replace("s_", "er_")] = [eff_rank(x) for x in sp]
            e["norm2"] = [C[n]["tucker"][g]["cores"][s]["norm2"] for n in names]
            lev.append(e)
        out["levels" if g == "minnorm" else "levels_trained"] = lev
    sub = {}
    for g in ("trained", "minnorm"):
        U = {n: np.array(C[n]["leaf_templates"][g]["U"]) for n in names}
        Ql = {n: np.array(C[n]["level1"][g]["U_left"]) for n in names}
        Qr = {n: np.array(C[n]["level1"][g]["U_right"]) for n in names}
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
        sub[g] = dict(
            leaf_map={k: [_mean_cos2(U[a], U[b], k) for a, b in pairs] for k in (1, 2, 4, 8, 12)},
            leaf_map_cos={k: [_subspace_cos(U[a][:, :k], U[b][:, :k]) for a, b in pairs] for k in (4, 8)},
            level1_left={k: [_mean_cos2(Ql[a], Ql[b], k) for a, b in pairs] for k in (1, 2, 4, 8)},
            level1_right={k: [_mean_cos2(Qr[a], Qr[b], k) for a, b in pairs] for k in (1, 2, 4, 8)},
            pairs=pairs, baseline_leaf={k: k / 17 for k in (1, 2, 4, 8, 12)}, baseline_pixel={k: k / 16 for k in (1, 2, 4, 8)})
        sub[g]["templates"] = {n: C[n]["leaf_templates"][g]["templates"][:8] for n in names}
    out["subspaces"] = sub
    # cross-model leaf-map subspaces (same 17-dim feature basis)
    others = [n for n in IMG_RUNS if n in C]
    U = {n: np.array(C[n]["leaf_templates"]["minnorm"]["U"]) for n in others}
    out["cross_model_leaf_map_minnorm"] = {f"{a}|{b}": {k: _mean_cos2(U[a], U[b], k) for k in (2, 4, 8)}
                                           for i, a in enumerate(others) for b in others[i + 1:]}
    return out


def strip(d, keys):
    if isinstance(d, dict):
        return {k: strip(v, keys) for k, v in d.items() if k not in keys}
    if isinstance(d, list):
        return [strip(v, keys) for v in d]
    return d


def main():
    C = {}
    for n in ALL_RUNS:
        pth = os.path.join(CACHE, n + ".json")
        if os.path.exists(pth):
            C[n] = json.load(open(pth))
        else:
            print("missing", n, flush=True)
    data = {"_meta": dict(
        runs=ALL_RUNS, text_runs=TEXT_RUNS, image_runs=IMG_RUNS, seed_runs=SEED_RUNS, gauges=list(GAUGES),
        gauge_labels={"trained": "trained gauge (as training left it)",
                      "minnorm": "min-norm (balanced) gauge; log-loss root centred over classes first",
                      "step0": "initial parameters", "gauge_free": "gauge-free (data metric)"},
        settings=dict(eval_text="val, 10000 windows", eval_image="test, 10000 images", minnorm="gauge.min_norm_tree, float64, "
                      "L-BFGS tol 1e-12, max 4000 iters", tucker="SVD of mode unfoldings (left child, right child, parent)",
                      eff_rank="exp(entropy of s^2 / sum s^2)", bigram="first 50M train bytes; PMI add-0.5 smoothed; "
                      "regressions over pairs of the 40 most frequent bytes with count >= 20",
                      blocks="balanced K-block clustering of squared HOSVD core entries (Hungarian alternating, 10 restarts); "
                      "leakage = held-out metric after zeroing off-block HOSVD entries of ONE core",
                      extremes="node containing patch 27 (row 3, col 3) at each height; parent-leg Tucker directions; "
                      "images = uint8 crops of the node's region, row-major"),
        image_layout="32x32 padded images, 8x8 grid of 4x4 patches (patch q = row q//8, col q%8); box = [r0, r1, c0, c1] px",
        text_layout="positions 0..15 in the context window, 15 = most recent byte"),
        "_notes": []}
    data["models"] = {n: {k: C[n][k] for k in ("cfg", "loss", "geometry", "n_leaves", "leaf_order", "pool_pos", "pool_level",
                                                "tucker", "checks") if k in C[n]} for n in C}
    for n in C:
        if "blocks" in C[n]:
            data["models"][n]["metric"] = C[n]["blocks"]["full"]
    data["text_pairs"] = {n: C[n]["pairs"] for n in TEXT_RUNS if n in C}
    data["leaf_templates"] = {n: strip(C[n]["leaf_templates"], {"U"}) for n in IMG_RUNS if n in C}
    data["level1"] = {n: strip(C[n]["level1"], {"U_left", "U_right"}) for n in IMG_RUNS if n in C}
    data["extremes"] = {n: C[n]["extremes"] for n in IMG_RUNS if n in C and "extremes" in C[n]}
    data["root_classes"] = {n: C[n]["root_classes"] for n in IMG_RUNS if n in C and "root_classes" in C[n]}
    data["class_means"] = {n: C[n]["class_means"] for n in IMG_RUNS if n in C and "class_means" in C[n]}
    data["blocks"] = {n: strip(C[n]["blocks"], {"labels"}) for n in TEXT_RUNS + IMG_RUNS if n in C and "blocks" in C[n]}
    if all(n in C for n in SEED_RUNS):
        data["seeds"] = part_seeds(C)
    data["dead_leaf_directions"] = {n: dead_leaf_directions(n) for n in IMG_RUNS if n in C}
    data["_notes"] = make_notes(data, C)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(r4(data), open(OUT, "w"), separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB", flush=True)
    for k in data:
        print(f"  {k}: {len(json.dumps(r4(data[k]), separators=(',', ':'))) // 1024} KB")


def dead_leaf_directions(name):
    """Image trees: the leaf states [1, f E] span <= 18 of the chi = 32 channels. Fraction of the height-1 core's norm^2
    on input directions no input can reach (orthogonal complement of the leaf-state span, either leg), per gauge."""
    run = A.load_run(name)
    P = {"trained": run["p"], "step0": step0_params(run),
         "minnorm": unflat(run["p"], np.load(mn_path(name, "trained")), np.float32)}
    out = {}
    for g, p in P.items():
        Et = ext_leafmap(np.asarray(p["emb"], np.float64))       # [18, chi]
        Q = np.linalg.svd(Et.T, full_matrices=False)[0]           # chi x 18 basis of the leaf-state span
        W = np.asarray(p["cores"][0], np.float64)
        Wl = np.einsum("ia,ajk->ijk", Q @ Q.T, W)
        Wlr = np.einsum("jb,ibk->ijk", Q @ Q.T, Wl)
        out[g] = dict(frac_live_both=float(np.sum(Wlr ** 2) / np.sum(W ** 2)), span_dim=int(Q.shape[1]))
    return out


def make_notes(d, C):
    N = []
    Mo = d["models"]
    f = lambda x, k=3: "nan" if x is None else f"{x:.{k}g}"
    rng_ = lambda xs: f"{f(min(xs))}-{f(max(xs))}"
    # ---------------------------------------------------------------- gauge
    for n in TEXT_RUNS + IMG_RUNS:
        gs = Mo[n]["tucker"]["gauge_summary"]
        N.append(f"[gauge] {n}: norm^2 trained / min-norm = {f(gs['ratio'])} (at step 0 the init is already {f(gs['ratio_step0'])}x "
                 f"off balance){' (affine leaf gauge)' if n.startswith('txt') else ''}")
    for n in (IMG_RUNS[0], TEXT_RUNS[0]):
        b, b0 = Mo[n]["tucker"]["trained"]["bonds"][0], Mo[n]["tucker"]["step0"]["bonds"][0]
        N.append(f"[gauge] {n}: the leaf bond is the most unbalanced: tr(E^T E) / tr(parent-in Gramian) = 10^{f(b['log_tr_ratio'])} "
                 f"trained vs 10^{f(b0['log_tr_ratio'])} at step 0 (internal bonds: {rng_([x['log_tr_ratio'] for x in Mo[n]['tucker']['trained']['bonds'][1:]])} in log10)")
        dr = Mo[n]["tucker"]["charge_drift"]
        rel = [x["D_drift_fro"] / max(x["D0_fro"], 1e-12) for x in dr]
        N.append(f"[gauge] {n}: the gradient-flow charge D = A - B is not conserved by Adam: ||D_trained - D_0||_F / ||D_0||_F = "
                 f"{rng_(rel)} over bonds (leaf bond {f(rel[0])})")
    for n in TEXT_RUNS:
        b, b0 = Mo[n]["tucker"]["trained"]["bonds"][0], Mo[n]["tucker"]["step0"]["bonds"][0]
        N.append(f"[gauge] {n}: translation charge of the affine leaf gauge |E^T 1 - sum W[0,1:]-cross| = {f(b['translation_charge_norm'])} "
                 f"trained vs {f(b0['translation_charge_norm'])} at step 0")
    mx = max(Mo[n]["checks"]["minnorm_max_bond_imb_rel"] for n in Mo)
    N.append(f"[sanity] min-norm stationarity A = B holds to rel. error <= {f(mx)} on every bond; its trace identities force equal "
             "core norms along unshared text trees and exact halving of the shared image core norms per level -- identities, not findings")
    n = IMG_RUNS[0]
    dl = d["dead_leaf_directions"][n]
    N.append(f"[trained] {n}: leaf states [1, f E] span only 18 of 32 channels; only {f(dl['trained']['frac_live_both'])} of the height-1 "
             f"core norm^2 acts on reachable inputs (step 0: {f(dl['step0']['frac_live_both'])}); the min-norm gauge removes the rest "
             f"(Tucker left-leg eff. rank {f(Mo[n]['tucker']['trained']['cores'][0]['er_left'])} trained -> "
             f"{f(Mo[n]['tucker']['minnorm']['cores'][0]['er_left'])} min-norm, 14 singular values ~1e-2)")
    # ---------------------------------------------------------------- Tucker
    for n in TEXT_RUNS:
        tr, mn = Mo[n]["tucker"]["trained"]["cores"], Mo[n]["tucker"]["minnorm"]["cores"]
        hide = " -- the trained gauge hides most of the root's rank" if tr[-1]["er_left"] < 0.5 * mn[-1]["er_left"] else ""
        N.append(f"[tucker] {n}: root core left/right/parent eff. rank {f(tr[-1]['er_left'])}/{f(tr[-1]['er_right'])}/{f(tr[-1]['er_parent'])} "
                 f"trained vs {f(mn[-1]['er_left'])}/{f(mn[-1]['er_right'])}/{f(mn[-1]['er_parent'])} min-norm (of 32/32/73){hide}")
        seq = [c for c in tr if c["height"] == 1] if Mo[n]["cfg"]["topo"] == "balanced" else tr[:-1]
        what = "height-1 nodes, oldest -> newest byte pair" if Mo[n]["cfg"]["topo"] == "balanced" else "chain cores, first -> last before root"
        N.append(f"[tucker] {n}: internal cores are near full Tucker rank in both gauges (parent-leg eff. rank {rng_([c['er_parent'] for c in tr[:-1]])} "
                 f"trained of 32); trained core norm^2 grows toward the recent bytes ({f(seq[0]['norm2'])} -> {f(seq[-1]['norm2'])}, {what})")
    for n in IMG_RUNS:
        tr, mn = Mo[n]["tucker"]["trained"]["cores"], Mo[n]["tucker"]["minnorm"]["cores"]
        N.append(f"[tucker] {n}: parent-leg eff. rank per level {[round(c['er_parent'], 1) for c in tr]} trained, "
                 f"{[round(c['er_parent'], 1) for c in mn]} min-norm (step 0 ~31.6)")
    # ---------------------------------------------------------------- text pairs
    for n in TEXT_RUNS:
        P = d["text_pairs"][n]
        nd = P["nodes"]
        r2 = [x["gauges"]["trained"]["r2_pmi_state"] for x in nd]
        r2n = [x["gauges"]["trained"]["r2_pmi_state_normalised"] for x in nd]
        r20 = [x["gauges"]["step0"]["r2_pmi_state"] for x in nd]
        r20n = [x["gauges"]["step0"]["r2_pmi_state_normalised"] for x in nd]
        c2 = [x["gauges"]["trained"]["cos_first_byte_vs_pmi_left"][1] for x in nd]
        c20 = [x["gauges"]["step0"]["cos_first_byte_vs_pmi_left"][1] for x in nd]
        N.append(f"[gauge-free] {n}: bigram PMI as a linear readout of height-1 byte-pair states: R^2 {rng_(r2)} (normalised states {rng_(r2n)}) "
                 f"vs {rng_(r20)} ({rng_(r20n)}) at step 0 and {f(P['r2_additive_baseline'])} for an additive a+b model -- PMI is at most "
                 "weakly linearly readable from the pair states")
        N.append(f"[trained] {n}: but the first-byte 4-dim subspace of each height-1 table aligns with PMI's top-4 left singular subspace: "
                 f"2nd principal cosine {rng_(c2)} vs {rng_(c20)} at step 0")
        last = nd[-1]["gauges"]["trained"]
        N.append(f"[trained] {n}: node over bytes {nd[-1]['positions']}: top centred component explains {f(last['var_frac'][0])} of the "
                 f"(frequency-weighted) variance; + pairs {' '.join(last['components'][0]['top'][:5])} / - pairs "
                 f"{' '.join(last['components'][0]['bottom'][:5])}")
    # ---------------------------------------------------------------- images
    for n in IMG_RUNS:
        lt = d["leaf_templates"][n]
        l1 = d["level1"][n]
        fp = [x["frac_pixel_block"] for x in l1["trained"]["dirs"]]
        fp0 = [x["frac_pixel_block"] for x in l1["step0"]["dirs"]]
        N.append(f"[trained] {n}: leaf-map singular values {f(lt['trained']['s'][0])} ... {f(lt['trained']['s'][-2])}, {f(lt['trained']['s'][-1])} "
                 f"(min-norm {f(lt['minnorm']['s'][0])} ... {f(lt['minnorm']['s'][-1])}); level-1 quadratic forms of the top 6 output directions "
                 f"put {rng_(fp)} of their mass on the pixel x pixel block (step 0: {rng_(fp0)})")
        rc = d["root_classes"][n]
        N.append(f"[root] {n}: per-class root slices W[:,:,c] are not block-diagonal: mean top-4 row-space overlap between classes "
                 f"{f(rc['trained']['mean_off_overlap_rows'])} trained / {f(rc['minnorm']['mean_off_overlap_rows'])} min-norm / "
                 f"{f(rc['gauge_free_cov']['mean_off_overlap_rows'])} gauge-free(cov) vs {f(rc['trained']['random_baseline'])} random, "
                 f"{f(rc['step0']['mean_off_overlap_rows'])} at step 0; per-class eff. ranks sum to {f(rc['trained']['er_sum_classes'])} > 32")
        cm = d["class_means"][n]
        hs = cm["trained"]["by_height"]
        h0 = cm["step0"]["by_height"]
        N.append(f"[gauge-free] {n}: class separation of node states rises with height: Fisher ratio tr(St^-1 Sb)/9 "
                 f"{' '.join(f(x['sep_gf'], 2) for x in hs)} (heights 0-5; step 0: {' '.join(f(x['sep_gf'], 2) for x in h0)}); "
                 f"class-mean eff. rank {f(hs[0]['er_gf'], 2)} -> {f(hs[-1]['er_gf'], 2)} of 9")
        for g in ("trained", "minnorm"):
            bl = d["blocks"][n][g]
            full = d["blocks"][n]["full"][g]["acc"]
            accb = [c["K"]["2"]["metric_block"]["acc"] for c in bl]
            accr = [c["K"]["2"]["metric_random_block"]["acc"] for c in bl]
            mass = [c["K"]["2"]["mass"] for c in bl]
            N.append(f"[blocks/{g}] {n}: best K=2 block-diagonal HOSVD mass per level {' '.join(f(m, 2) for m in mass)} "
                     f"(optimised Gaussian {f(bl[0]['K']['2']['mass_gaussian_optimised'], 2)}); zeroing off-block entries of one core: "
                     f"acc {' '.join(f(a, 3) for a in accb)} vs random blocks {' '.join(f(a, 2) for a in accr)} (full {f(full, 4)})")
    for n in TEXT_RUNS:
        for g in ("trained",):
            bl = d["blocks"][n][g]
            full = d["blocks"][n]["full"][g]["bpb"]
            db = [c["K"]["2"]["metric_block"]["bpb"] - full for c in bl]
            dr_ = [c["K"]["2"]["metric_random_block"]["bpb"] - full for c in bl]
            N.append(f"[blocks/{g}] {n}: K=2 block masks cost +{f(min(db), 2)} to +{f(max(db), 2)} bpb per core (random blocks "
                     f"+{f(min(dr_), 2)} to +{f(max(dr_), 2)}); cheap only for cores far from the recent bytes, root +{f(db[-1], 2)}")
    # ---------------------------------------------------------------- seeds
    if "seeds" in d:
        S = d["seeds"]
        dist = [x for e in S["levels"] for m in ("s_left", "s_right", "s_parent") for x in e[m + "_pair_dist"]]
        erd = [max(e["er_parent"]) - min(e["er_parent"]) for e in S["levels"]]
        N.append(f"[seeds/min-norm] 3 MNIST log-loss seeds: per-level Tucker spectra agree (normalised spectrum distance <= {f(max(dist), 2)}, "
                 f"parent-leg eff. rank spread <= {f(max(erd), 2)})")
        sub = S["subspaces"]["minnorm"]
        cross = S["cross_model_leaf_map_minnorm"]
        same = [v[4] for k, v in cross.items()]
        N.append(f"[seeds/min-norm] leaf-map top-4 template subspaces across seeds: mean cos^2 {rng_(sub['leaf_map'][4])} (random 0.235); "
                 f"across seed-0 models with different loss/data {rng_(same)}: the leaf subspace is partly inherited from the init")
        U0 = {n: np.array(C[n]["leaf_templates"]["step0"]["U"]) for n in SEED_RUNS}
        Ut = {n: np.array(C[n]["leaf_templates"]["minnorm"]["U"]) for n in SEED_RUNS}
        own = [_mean_cos2(U0[n], Ut[n], 4) for n in SEED_RUNS]
        N.append(f"[seeds/min-norm] overlap of each model's top-4 leaf subspace with its own step-0 leaf map: {rng_(own)}; level-1 pixel "
                 f"subspaces (pulled back, top 4) across seeds {rng_(sub['level1_left'][4])} (random 0.25)")
    return N


def run_tests():
    """Planted-structure tests of the pure-numpy pieces + the per-model checks stored in the caches."""
    rng = np.random.default_rng(0)
    # 1. Tucker round trip
    W = rng.normal(size=(8, 9, 10))
    Us, ss, S = tucker(W)
    assert np.allclose(from_tucker(S, Us), W)
    # 2. block clustering recovers a planted, permuted K=2 block-diagonal tensor
    for K in (2, 4):
        lab = [rng.permutation(np.repeat(np.arange(K), 32 // K)) for _ in range(3)]
        Z = rng.normal(size=(32, 32, 32)) ** 2 * block_mask(lab)
        fit = block_cluster(Z, K, rng)
        assert block_mass(Z, fit) / Z.sum() > 0.999, (K, block_mass(Z, fit) / Z.sum())
    # 3. single-bond closed form: min_P tr(PA) + tr(P^-1 B) = 2 tr (A^1/2 B A^1/2)^1/2, checked against P = I and random P
    A_ = rng.normal(size=(5, 5)); A_ = A_ @ A_.T + np.eye(5)
    B_ = rng.normal(size=(5, 5)); B_ = B_ @ B_.T + np.eye(5)
    Ah = _psd_sqrt(A_)
    best = 2 * np.trace(_psd_sqrt(Ah @ B_ @ Ah))
    Ai = np.linalg.inv(Ah)
    Popt = Ai @ _psd_sqrt(Ah @ B_ @ Ah) @ Ai
    assert abs(np.trace(Popt @ A_) + np.trace(np.linalg.inv(Popt) @ B_) - best) < 1e-8
    for _ in range(20):
        X = rng.normal(size=(5, 5)); P_ = X @ X.T + 0.1 * np.eye(5)
        assert np.trace(P_ @ A_) + np.trace(np.linalg.inv(P_) @ B_) >= best - 1e-9
    print("numpy tests passed")
    for n in ALL_RUNS:
        pth = os.path.join(CACHE, n + ".json")
        if os.path.exists(pth):
            print(n, json.load(open(pth)).get("checks"))


# ============================================================================================== CLI
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "minnorm":
        for nm in sys.argv[2:]:
            for which in ("trained", "step0"):
                compute_minnorm(nm, which)
    elif cmd == "model":
        for nm in sys.argv[2:]:
            analyse_model(nm, light=nm in SEED_RUNS[1:])
    elif cmd == "redo":
        redo_parts(sys.argv[2], sys.argv[3].split(","))
    elif cmd == "test":
        run_tests()
    elif cmd == "main":
        main()
