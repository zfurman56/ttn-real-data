"""Gauge transformations and the minimum-norm (balanced) point of a model's gauge orbit.

Every internal bond of a tensor network can be re-expressed with an invertible S: the tensor on one side of the bond picks up S,
the other S^{-1}, and the network computes the same function. The *balanced* gauge is the point of the orbit with the smallest total
parameter norm; there the Gramians of the two tensors meeting at each bond agree (the conserved "imbalance" of gradient flow is 0).

The parameter norm only depends on P = S S^T, so we parametrise each gauge as S = expm(X/2) with X symmetric (the remaining orthogonal
freedom does not change any norm or Tucker spectrum) and minimise the norm with L-BFGS; the objective is geodesically convex in X.

Model layouts (see models.py):
  chain (uniform MPS LM): p = {emb [V, d-1], A [chi, d, chi], h0 [chi], B [chi, V]}; state update h <- h M_x with
      M_x = sum_j leaf_j(x) A[:, j, :], leaf = [1, emb(x)], output = h B.
      Gauges: state S (A_j -> S^-1 A_j S, h0 -> h0 S, B -> S^-1 B) and input leg T on the non-constant leaf channels
      (emb -> emb T, A[:, 1:, :] -> T^-1 along j).
  tree: p = {emb, cores: [per stage: (n_nodes, chi, chi, c_out) or shared (chi, chi, c_out)]}; leaf state = [1, emb part] if const.
      Gauges: one per non-root node output bond (shared per stage when cores are shared) and one for the leaf map T
      (on the non-constant channels when const).
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

import models as M


def _expm_sym(X, sign=1.0):
    """S = exp(X/2) (sign=+1) or S^-1 (sign=-1). Pade expm, not eigh: eigh has NaN gradients at degenerate X (e.g. X = 0)."""
    return jax.scipy.linalg.expm(sign * 0.25 * (X + X.T))


def _sym_from_vec(v, n):
    X = jnp.zeros((n, n)).at[jnp.triu_indices(n)].set(v)
    return X + X.T - jnp.diag(jnp.diag(X))


def _nsym(n):
    return n * (n + 1) // 2


# ---------------------------------------------------------------------------------------------- chain
def chain_apply(p, S, Si, T, Ti):
    A = p["A"]
    A = jnp.concatenate([A[:, :1], jnp.einsum("jl,ilk->ijk", Ti, A[:, 1:])], 1)  # input leg: emb' = emb T
    A = jnp.einsum("ai,ijk,kb->ajb", Si, A, S)
    return {**p, "emb": p["emb"] @ T, "A": A, "h0": p["h0"] @ S, "B": Si @ p["B"]}


def chain_norm(p):
    return sum(jnp.sum(p[k] ** 2) for k in ("emb", "A", "h0", "B"))


def min_norm_chain(p, iters=500, tol=1e-9):
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64 if jax.config.jax_enable_x64 else jnp.float32), p)
    chi, d1 = p["A"].shape[0], p["emb"].shape[1]

    def unpack(v):
        X = _sym_from_vec(v[:_nsym(chi)], chi)
        Y = _sym_from_vec(v[_nsym(chi):], d1)
        return _expm_sym(X), _expm_sym(X, -1), _expm_sym(Y), _expm_sym(Y, -1)

    f = lambda v: chain_norm(chain_apply(p, *unpack(v)))
    v = _lbfgs(f, jnp.zeros(_nsym(chi) + _nsym(d1)), iters, tol)
    S, Si, T, Ti = unpack(v)
    return chain_apply(p, S, Si, T, Ti), {"norm_trained": float(chain_norm(p)), "norm_min": float(f(v)),
                                         "S": np.asarray(S), "T": np.asarray(T)}


# ---------------------------------------------------------------------------------------------- tree
def _tree_gauge_vars(tree, p):
    """Gauge variable index for every non-root pool element: leaves share the leaf-map gauge (var 0); internal bonds get one
    variable each, or one per stage if that stage's core is shared."""
    n = tree.n_leaves
    stage_of = {}
    for s, idx in enumerate(tree.stages):
        for t, nid in enumerate(idx):
            stage_of[int(nid)] = (s, t)
    var_of, nvar = {}, 1
    shared_stage = {}
    for nid in range(len(tree.nodes)):
        s, t = stage_of[nid]
        if s == len(tree.stages) - 1:
            continue  # root: output leg is not a bond
        if p["cores"][s].ndim == 3:  # shared core at this stage -> one gauge for the stage
            if s not in shared_stage:
                shared_stage[s] = nvar
                nvar += 1
            var_of[n + nid] = shared_stage[s]
        else:
            var_of[n + nid] = nvar
            nvar += 1
    for leaf in range(n):
        var_of[leaf] = 0
    return var_of, nvar, stage_of


def tree_apply(p, tree, Ss, Sis, const):
    """Ss/Sis: lists of gauge matrices (index 0 = leaf map, acting on the non-constant channels when const)."""
    var_of, nvar, stage_of = _tree_gauge_vars(tree, p)
    n = tree.n_leaves
    chi = p["cores"][0].shape[-2]

    def full(i, inv):  # chi x chi gauge for a child/own bond (leaf gauge padded with the fixed constant channel)
        G = (Sis if inv else Ss)[i]
        if i == 0 and const:
            G = jax.scipy.linalg.block_diag(jnp.ones((1, 1)), G)
        return G

    E = p["emb"]
    E = E @ Ss[0] if E.ndim == 2 else jnp.einsum("nfc,cd->nfd", E, Ss[0])
    cores = []
    for s, idx in enumerate(tree.stages):
        W = p["cores"][s]
        is_root = s == len(tree.stages) - 1
        if W.ndim == 3:  # shared: all nodes of this stage have the same child/own gauges
            a, b = tree.nodes[int(idx[0])]
            Wn = jnp.einsum("ia,jb,abk->ijk", full(var_of[a], True), full(var_of[b], True), W)
            if not is_root:
                Wn = jnp.einsum("ijk,kl->ijl", Wn, full(var_of[n + int(idx[0])], False))
            cores.append(Wn)
        else:
            Wl = []
            for t, nid in enumerate(idx):
                a, b = tree.nodes[int(nid)]
                Wt = jnp.einsum("ia,jb,abk->ijk", full(var_of[a], True), full(var_of[b], True), W[t])
                if not is_root:
                    Wt = jnp.einsum("ijk,kl->ijl", Wt, full(var_of[n + int(nid)], False))
                Wl.append(Wt)
            cores.append(jnp.stack(Wl))
    return {**p, "emb": E, "cores": cores}


def tree_norm(p):
    return jnp.sum(p["emb"] ** 2) + sum(jnp.sum(W ** 2) for W in p["cores"])


def min_norm_tree(p, tree, const, iters=500, tol=1e-9):
    p = jax.tree_util.tree_map(jnp.asarray, p)
    var_of, nvar, _ = _tree_gauge_vars(tree, p)
    chi = p["cores"][0].shape[-2]
    sizes = [chi - 1 if const else chi] + [chi] * (nvar - 1)
    offs = np.cumsum([0] + [_nsym(s) for s in sizes])

    def unpack(v):
        Xs = [_sym_from_vec(v[offs[i]:offs[i + 1]], s) for i, s in enumerate(sizes)]
        return [_expm_sym(X) for X in Xs], [_expm_sym(X, -1) for X in Xs]

    f = lambda v: tree_norm(tree_apply(p, tree, *unpack(v), const))
    v = _lbfgs(f, jnp.zeros(int(offs[-1])), iters, tol)
    Ss, Sis = unpack(v)
    return tree_apply(p, tree, Ss, Sis, const), {"norm_trained": float(tree_norm(p)), "norm_min": float(f(v)),
                                                 "S": [np.asarray(S) for S in Ss]}


# ---------------------------------------------------------------------------------------------- shared
def _lbfgs(f, v0, iters, tol):
    opt = optax.lbfgs()
    vg = optax.value_and_grad_from_state(f)

    @jax.jit
    def step(v, state):
        val, g = vg(v, state=state)
        upd, state = opt.update(g, state, v, value=val, grad=g, value_fn=f)
        return optax.apply_updates(v, upd), state, val, jnp.linalg.norm(g)

    v, state = v0, opt.init(v0)
    prev = None
    for _ in range(iters):
        v, state, val, gn = step(v, state)
        val = float(val)
        if prev is not None and abs(prev - val) <= tol * max(1.0, abs(val)) and float(gn) < 1e-5 * max(1.0, abs(val)):
            break
        prev = val
    return v
