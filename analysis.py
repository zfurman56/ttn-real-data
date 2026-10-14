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


_JIT = {}


def _jit_for(key, make):
    """One compiled function per (kind, tree object): params are passed as arguments, never baked in as constants."""
    if key not in _JIT:
        _JIT[key] = make()
    return _JIT[key]


def eval_with_proj(run, X, y, proj, bs=4096):
    p, tree = run["p"], run["tree"]
    C = run["task"]["C"]
    g = _jit_for(("proj", id(tree)), lambda: jax.jit(lambda p, H, P: M.contract_ext(p, H, tree, proj=P)))
    f = lambda H, P: g(p, H, P)
    F = np.concatenate([np.asarray(f(leaf_input(run, X[i:i + bs]), proj)) for i in range(0, len(X), bs)])
    return T.metrics(F, y, C, kind=T.out_kind(run["cfg"]))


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
    kind = T.out_kind(run["cfg"])
    g = _jit_for(("contract", id(tree)), lambda: jax.jit(lambda p, H: M.contract(p, H, tree)))
    f = lambda H: g(p, H)
    base = T.metrics(np.concatenate([np.asarray(f(H_all[i:i + bs])) for i in range(0, len(X), bs)]), y, C, kind=kind)
    out, out_bpb = np.zeros(tree.n_leaves), np.zeros(tree.n_leaves)
    for leaf in range(tree.n_leaves):
        H2 = H_all.copy()
        H2[:, leaf] = mean[leaf]
        F = np.concatenate([np.asarray(f(H2[i:i + bs])) for i in range(0, len(X), bs)])
        m = T.metrics(F, y, C, kind=kind)
        out[tree.leaf_order[leaf]] = m["brier"] - base["brier"]  # indexed by input position
        out_bpb[tree.leaf_order[leaf]] = m["bpb"] - base["bpb"]
    return out, out_bpb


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
    abl, abl_bpb = leaf_ablation(run, X[:n_eval], y[:n_eval])
    pos, _ = M.pool_positions(run["tree"])
    return dict(name=name, full=full, pool_pos=pos.tolist(), nodes=[list(map(int, nd)) for nd in run["tree"].nodes],
                leaf_order=run["tree"].leaf_order.tolist(), n_leaves=run["tree"].n_leaves, spectra=[d["s"].tolist() for d in spec],
                eff_rank=[eff_rank(d["s"]) for d in spec], level=lv.tolist(),
                spectra_c=[d["s"].tolist() for d in spec_c], eff_rank_c=[eff_rank(d["s"]) for d in spec_c],
                trunc_all=trunc_all, trunc_level=trunc_level, ablation=abl.tolist(), ablation_bpb=abl_bpb.tolist(),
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



# ---------------------------------------------------------------- shared-core chain (MPS-LM)
def _mps_leaves(p, x):
    leaf = jnp.concatenate([jnp.ones(x.shape + (1,)), p["emb"][x]], -1)          # [B, n, d]
    ln = jnp.log(jnp.linalg.norm(leaf, axis=-1))
    return leaf / jnp.exp(ln)[..., None], ln


def _mps_forward(p, leafn, ln, proj=None):
    """Last-position outputs; proj [n, chi, chi] applied to the state after each step (None = identity).
    Also returns normalised states hn [B, n, chi] and true log-scales [B, n]."""
    h = jnp.broadcast_to(p["h0"], (leafn.shape[0], p["h0"].shape[0]))
    lg = jnp.zeros(leafn.shape[0])
    P = jnp.broadcast_to(jnp.eye(h.shape[1]), (leafn.shape[1],) + (h.shape[1],) * 2) if proj is None else proj

    def step(c, inp):
        h, lg = c
        lt, lnt, Pt = inp
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, p["A"]) @ Pt.T
        nv = jnp.linalg.norm(v, axis=-1) + 1e-30
        h, lg = v / nv[:, None], lg + jnp.log(nv) + lnt
        return (h, lg), (h, lg)
    (h, lg), (H, LG) = jax.lax.scan(step, (h, lg), (jnp.swapaxes(leafn, 0, 1), ln.T, P))
    out = (h @ p["B"]) * jnp.exp(jnp.clip(lg, -80, 80))[:, None]
    return out, jnp.swapaxes(H, 0, 1), LG.T


def mps_bond_grams(run, X, bs=2048, n_z=2, seed=0, scale_on="state"):
    """Bond t (t = 1..n) sits after input t: prefix x_1..t | suffix x_t+1..n (+ readout).
    G_t = E[h_t h_t^T] (true states), E_t = E[L_t^T L_t] with f = L_t h_t."""
    p = run["p"]
    V = p["B"].shape[1]
    n = X.shape[1]

    def suffix_out(v, leafn, ln, t):  # output given true state v after step t (linear in v)
        h, lg = v, jnp.zeros(v.shape[0])
        for s in range(t + 1, n):
            w = jnp.einsum("bi,bj,ijk->bk", h, leafn[:, s], p["A"])
            nw = jnp.linalg.norm(w, axis=-1) + 1e-30
            h, lg = w / nw[:, None], lg + jnp.log(nw) + ln[:, s]
        return (h @ p["B"]) * jnp.exp(jnp.clip(lg, -80, 80))[:, None]

    @jax.jit
    def stats(x, key):
        leafn, ln = _mps_leaves(p, x)
        _, H, LG = _mps_forward(p, leafn, ln)
        Js = []
        for t in range(n):
            _, vjp = jax.vjp(lambda v: suffix_out(v, leafn, ln, t), H[:, t])
            acc = []
            for k in jax.random.split(jax.random.fold_in(key, t), n_z):
                (J,) = vjp(jax.random.normal(k, (x.shape[0], V)))
                acc.append(J)
            Js.append(jnp.stack(acc))
        return H, LG, jnp.stack(Js, 1)  # J: [n_z, n, B, chi]

    chi = p["A"].shape[0]
    G = np.zeros((n, chi, chi)); E = np.zeros((n, chi, chi)); mu = np.zeros((n, chi))
    key = jax.random.PRNGKey(seed)
    for i in range(0, len(X), bs):
        key, k = jax.random.split(key)
        H, LG, J = (np.asarray(a, np.float64) for a in stats(jnp.asarray(X[i:i + bs]), k))
        sc = np.exp(np.clip(LG, -300, 300))  # per-sample scale of the true state: f = L h = (sc L) hn
        if scale_on == "state":  # G on true states, E on the suffix map
            h = H * sc[..., None]
        else:                    # G on normalised states, E on sc * L (the Jacobian w.r.t. the normalised state)
            h = H; J = J * sc.T[None, :, :, None]
        G += np.einsum("bti,btj->tij", h, h); mu += h.sum(0)
        E += np.einsum("ztbi,ztbj->tij", J, J) / J.shape[0]
    return G / len(X), E / len(X), mu / len(X)


def mps_eval(run, X, y, proj=None, leaf_override=None, bs=4096):
    p = run["p"]
    n, chi = X.shape[1], p["A"].shape[0]
    P = jnp.broadcast_to(jnp.eye(chi), (n, chi, chi)) if proj is None else proj
    t, mean = leaf_override if leaf_override is not None else (-1, jnp.ones(p["emb"].shape[1] + 1))
    g = _jit_for(("mps",), lambda: jax.jit(lambda p, x, P, t, mean: _mps_forward(p, *_override_t(_mps_leaves(p, x), t, mean), P)[0]))
    f = lambda xb: g(p, xb, P, t, mean)
    F = np.concatenate([np.asarray(f(jnp.asarray(X[i:i + bs]))) for i in range(0, len(X), bs)])
    return T.metrics(F, y, run["task"]["C"], kind=T.out_kind(run["cfg"]))


def _override_t(lv, t, mean):
    """Replace input t's leaf state by `mean` (t = -1: no replacement); t is traced, so one compile serves all t."""
    leafn, ln = lv
    m = mean / jnp.linalg.norm(mean)
    sel = (jnp.arange(leafn.shape[1]) == t)[None, :]
    leafn = jnp.where(sel[..., None], m[None, None], leafn)
    ln = jnp.where(sel, jnp.log(jnp.linalg.norm(mean)), ln)
    return leafn, ln


def _override(lv, lo):
    leafn, ln = lv
    if lo is None:
        return leafn, ln
    t, mean = lo  # replace input t's leaf state by the mean leaf state
    m = mean / jnp.linalg.norm(mean)
    leafn = leafn.at[:, t].set(m)
    ln = ln.at[:, t].set(jnp.log(jnp.linalg.norm(mean)))
    return leafn, ln


def mps_analyze(name, n_stats=20000, n_eval=20000, ks=(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192)):
    run = load_run(name)
    X, y = run["task"]["evset"]("val", max(n_stats, n_eval))
    p, chi, n = run["p"], run["cfg"]["chi"], X.shape[1]
    G, E, mu = mps_bond_grams(run, X[:n_stats], scale_on="env")  # (truncates better than scale_on="state")
    spec = bond_spectra(G, E)
    leafn, ln = _mps_leaves(p, jnp.asarray(X[:n_stats // 4]))
    Hn = np.asarray(_mps_forward(p, leafn, ln)[1], np.float64)
    pca_er = [eff_rank(np.sqrt(np.clip(np.linalg.eigvalsh(np.cov(Hn[:, t].T)), 0, None))) for t in range(n)]
    spec_c = bond_spectra(G - np.einsum("pi,pj->pij", mu, mu), E)
    full = mps_eval(run, X[:n_eval], y[:n_eval])
    trunc_all = [{"k": k, **mps_eval(run, X[:n_eval], y[:n_eval], projectors(spec, k))} for k in ks if k < chi]
    trunc_all.append({"k": chi, **full})
    Emb = np.concatenate([np.ones((p["emb"].shape[0], 1)), np.asarray(p["emb"])], 1)
    mean = jnp.asarray(np.asarray(Emb)[np.asarray(X[:n_eval]).ravel()].mean(0), jnp.float32)
    abl, abl_bpb = [], []
    for t in range(n):
        m = mps_eval(run, X[:n_eval], y[:n_eval], None, (t, mean))
        abl.append(m["brier"] - full["brier"]); abl_bpb.append(m["bpb"] - full["bpb"])
    return dict(name=name, arch="mps", n_leaves=n, full=full, spectra=[d["s"].tolist() for d in spec],
                eff_rank=[eff_rank(d["s"]) for d in spec], spectra_c=[d["s"].tolist() for d in spec_c],
                eff_rank_c=[eff_rank(d["s"]) for d in spec_c], pca_eff_rank=pca_er, trunc_all=trunc_all,
                ablation=abl, ablation_bpb=abl_bpb)

if __name__ == "__main__":
    import sys
    r = analyze(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("full", "trunc_all", "eff_rank")}, indent=0)[:3000])
