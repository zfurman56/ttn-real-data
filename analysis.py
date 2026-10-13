"""Structure analysis of trained TTNs.

For every bond (the output edge of each non-root node, leaves included):
  G_u = E_x[h_u h_u^T]            (true, unnormalised subtree state)
  E_u = E_x[J_u^T J_u]            (J_u = d f / d h_u, the environment)
The singular values of G_u^{1/2} E_u^{1/2} are gauge invariant; they are the Schmidt
spectrum of f across the cut under the *product of marginals* of the two sides.
Because inputs are dependent, the main measure of "how much bond dimension is used" is
the truncation test: project every bond onto its top-k directions (balanced
truncation P_k = G^{1/2} U_k U_k^T G^{-1/2}) and measure the held-out loss on real data.
"""
import json
import os

import jax
import jax.numpy as jnp
import numpy as np

import models as M
import train as T


def load_run(name):
    res = json.load(open(os.path.join(T.RESULTS, name, "result.json")))
    cfg = {**T.DEFAULTS, **res["cfg"]}
    task = T.text_task(cfg) if cfg["task"] == "text" else T.image_task(cfg)
    p, loss, predict, info, tree = T.build_model(cfg, task, jax.random.PRNGKey(0))
    z = np.load(os.path.join(T.RESULTS, name, "params.npz"))
    leaves, treedef = jax.tree_util.tree_flatten(p)
    p = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)]) for i in range(len(leaves))])
    return dict(res=res, cfg=cfg, task=task, p=p, predict=predict, tree=tree)


def leaf_input(run, X):
    cfg = run["cfg"]
    if cfg["task"] == "text":
        return M.leaf_states(run["p"], X, run["tree"], "embed", cfg["const"])
    feat = T.patch_features if cfg["leaf"] == "patch" else T.pixel_features
    return M.leaf_states(run["p"], feat(X), run["tree"], "linear", cfg["const"])


def bond_grams(run, X, bs=2048, n_z=2, seed=0):
    """Returns G, E: [P, chi, chi] and state means mu [P, chi] for all non-root pool positions."""
    p, tree = run["p"], run["tree"]
    C = run["task"]["C"]

    @jax.jit
    def stats(H, key):
        out, pool, logs = M.contract(p, H, tree, return_states=True)
        h = pool * jnp.exp(jnp.clip(logs, -60, 60))[..., None]
        G = jnp.einsum("bpi,bpj->pij", h, h)
        mu = jnp.sum(h, 0)
        delta0 = jnp.zeros_like(h)
        f = lambda d: M.contract_ext(p, H, tree, delta=d)
        _, vjp = jax.vjp(f, delta0)
        Eacc = jnp.zeros_like(G)
        for k in jax.random.split(key, n_z):
            zz = jax.random.normal(k, (H.shape[0], C))
            (J,) = vjp(zz)
            Eacc = Eacc + jnp.einsum("bpi,bpj->pij", J, J) / n_z
        return G, Eacc, mu

    G = E = mu = 0.0
    key = jax.random.PRNGKey(seed)
    for i in range(0, len(X), bs):
        key, k = jax.random.split(key)
        g, e, m = stats(leaf_input(run, X[i:i + bs]), k)
        G, E, mu = G + np.asarray(g, np.float64), E + np.asarray(e, np.float64), mu + np.asarray(m, np.float64)
    G, E, mu = G / len(X), E / len(X), mu / len(X)
    return G, E, mu


def _sqrt_psd(A, floor=1e-12):
    w, Q = np.linalg.eigh((A + A.T) / 2)
    w = np.clip(w, 0, None)
    keep = w > floor * max(w.max(), 1e-300)
    s = np.sqrt(w)
    inv = np.where(keep, 1 / np.where(keep, s, 1), 0.0)
    return (Q * s) @ Q.T, (Q * inv) @ Q.T


def bond_spectra(G, E):
    """Per bond: singular values s (desc), and the balanced-truncation basis."""
    out = []
    for g, e in zip(G, E):
        gh, ghi = _sqrt_psd(g)
        eh, _ = _sqrt_psd(e)
        U, s, _ = np.linalg.svd(gh @ eh)
        out.append(dict(s=s, U=U, gh=gh, ghi=ghi))
    return out


def eff_rank(s):
    w = s ** 2 / max(np.sum(s ** 2), 1e-300)
    w = w[w > 0]
    return float(np.exp(-np.sum(w * np.log(w))))


def projectors(spec, k, which=None):
    """[P, chi, chi] balanced-truncation projectors (identity where not in `which`)."""
    P = []
    for i, d in enumerate(spec):
        chi = d["U"].shape[0]
        if (which is not None and i not in which) or k >= chi:
            P.append(np.eye(chi))
        else:
            Uk = d["U"][:, :k]
            P.append(d["gh"] @ Uk @ Uk.T @ d["ghi"])
    return jnp.asarray(np.stack(P), jnp.float32)


def eval_with_proj(run, X, y, proj, bs=4096):
    p, tree = run["p"], run["tree"]
    C = run["task"]["C"]
    f = jax.jit(lambda H, P: M.contract_ext(p, H, tree, proj=P))
    F = np.concatenate([np.asarray(f(leaf_input(run, X[i:i + bs]), proj)) for i in range(0, len(X), bs)])
    return T.metrics(F, y, C)


def levels(tree):
    """Pool position -> height (0 = leaf) for non-root positions."""
    pos, _ = M.pool_positions(tree)
    n = tree.n_leaves
    P = n + len(tree.nodes) - 1
    h = np.zeros(P, int)
    for nid in range(n + len(tree.nodes) - 1):
        h[pos[nid]] = tree.height[nid]
    return h


def leaf_ablation(run, X, y, bs=4096):
    """Brier increase when each input position's leaf state is replaced by its data mean."""
    p, tree = run["p"], run["tree"]
    C = run["task"]["C"]
    H_all = np.concatenate([np.asarray(leaf_input(run, X[i:i + bs])) for i in range(0, len(X), bs)])
    mean = H_all.mean(0)  # [n, chi] per tree leaf
    f = jax.jit(lambda H: M.contract(p, H, tree))
    base = T.metrics(np.concatenate([np.asarray(f(H_all[i:i + bs])) for i in range(0, len(X), bs)]), y, C)["brier"]
    out = np.zeros(tree.n_leaves)
    for leaf in range(tree.n_leaves):
        H2 = H_all.copy()
        H2[:, leaf] = mean[leaf]
        F = np.concatenate([np.asarray(f(H2[i:i + bs])) for i in range(0, len(X), bs)])
        out[tree.leaf_order[leaf]] = T.metrics(F, y, C)["brier"] - base  # indexed by input position
    return out


def analyze(name, n_stats=20000, n_eval=20000, ks=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)):
    run = load_run(name)
    X, y = run["task"]["evset"]("val", max(n_stats, n_eval))
    G, E, mu = bond_grams(run, X[:n_stats])
    spec = bond_spectra(G, E)
    spec_c = bond_spectra(G - np.einsum("pi,pj->pij", mu, mu), E)  # centred: rank beyond the mean state
    lv = levels(run["tree"])
    chi = run["cfg"]["chi"]
    full = eval_with_proj(run, X[:n_eval], y[:n_eval], None)
    trunc_all, trunc_level = [], {}
    for k in [k for k in ks if k < chi] + [chi]:
        trunc_all.append({"k": k, **eval_with_proj(run, X[:n_eval], y[:n_eval], projectors(spec, k))})
    for L in sorted(set(lv)):
        which = set(np.where(lv == L)[0])
        trunc_level[int(L)] = [{"k": k, **eval_with_proj(run, X[:n_eval], y[:n_eval], projectors(spec, k, which))}
                               for k in [k for k in ks if k < chi]]
    abl = leaf_ablation(run, X[:n_eval], y[:n_eval])
    pos, _ = M.pool_positions(run["tree"])
    return dict(name=name, full=full, pool_pos=pos.tolist(), nodes=[list(map(int, nd)) for nd in run["tree"].nodes],
                leaf_order=run["tree"].leaf_order.tolist(), n_leaves=run["tree"].n_leaves, spectra=[d["s"].tolist() for d in spec],
                eff_rank=[eff_rank(d["s"]) for d in spec], level=lv.tolist(),
                spectra_c=[d["s"].tolist() for d in spec_c], eff_rank_c=[eff_rank(d["s"]) for d in spec_c],
                trunc_all=trunc_all, trunc_level=trunc_level, ablation=abl.tolist(),
                leaf_coords=leaf_coords(run, spec))


def leaf_coords(run, spec, k=3):
    """Gauge-invariant 2-3D coordinates of each symbol's leaf state (text, shared embedding):
    z_x = diag(s_k) U_k^T G^{-1/2} e_x, averaged over leaf positions' bases is not meaningful,
    so use the leaf nearest the root's prediction (the most recent byte)."""
    cfg = run["cfg"]
    if cfg["task"] != "text":
        return None
    tree = run["tree"]
    leaf = int(np.where(tree.leaf_order == tree.n_leaves - 1)[0][0])  # most recent byte
    E = np.asarray(run["p"]["emb"])
    if cfg["const"]:
        E = np.concatenate([np.ones((E.shape[0], 1)), E], 1)
    d = spec[leaf]
    Z = (E @ d["ghi"].T @ d["U"][:, :k]) * d["s"][:k]
    return Z.tolist()


if __name__ == "__main__":
    import sys
    r = analyze(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("full", "trunc_all", "eff_rank")}, indent=0)[:3000])
