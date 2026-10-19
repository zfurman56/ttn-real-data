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
def chain_apply(p, S, Si, T, Ti, c=None):
    """State gauge S; input-leg gauge = the affine map e -> e T + c on the embedding (leaf [1, e] -> [1, e T + c]). The leaf's
    constant channel absorbs the translation: A_0 -> A_0 - (c T^-1) . A_{1:}. With c = None (or 0) the input-leg gauge is linear."""
    A = p["A"]
    A_rest = jnp.einsum("jl,ilk->ijk", Ti, A[:, 1:])
    A0 = A[:, :1] if c is None else A[:, :1] - jnp.einsum("l,ilk->ik", c @ Ti, A[:, 1:])[:, None]
    A = jnp.concatenate([A0, A_rest], 1)
    A = jnp.einsum("ai,ijk,kb->ajb", Si, A, S)
    emb = p["emb"] @ T if c is None else p["emb"] @ T + c
    return {**p, "emb": emb, "A": A, "h0": p["h0"] @ S, "B": Si @ p["B"]}


def chain_norm(p):
    return sum(jnp.sum(p[k] ** 2) for k in ("emb", "A", "h0", "B"))


def min_norm_chain(p, iters=500, tol=1e-9, affine=False):
    """Minimum total parameter norm over the gauge orbit. affine=True also allows translating the embedding (the full input-leg
    gauge group for leaves of the form [1, e(x)]); affine=False restricts the input leg to linear maps (earlier behaviour)."""
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64 if jax.config.jax_enable_x64 else jnp.float32), p)
    chi, d1 = p["A"].shape[0], p["emb"].shape[1]
    n1, n2 = _nsym(chi), _nsym(d1)

    def unpack(v):
        X = _sym_from_vec(v[:n1], chi)
        Y = _sym_from_vec(v[n1:n1 + n2], d1)
        c = v[n1 + n2:] if affine else None
        return _expm_sym(X), _expm_sym(X, -1), _expm_sym(Y), _expm_sym(Y, -1), c

    f = lambda v: chain_norm(chain_apply(p, *unpack(v)))
    v = _lbfgs(f, jnp.zeros(n1 + n2 + (d1 if affine else 0)), iters, tol)
    S, Si, T, Ti, c = unpack(v)
    return chain_apply(p, S, Si, T, Ti, c), {"norm_trained": float(chain_norm(p)), "norm_min": float(f(v)),
                                            "S": np.asarray(S), "T": np.asarray(T),
                                            "c": None if c is None else np.asarray(c), "affine": affine}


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


def tree_apply(p, tree, Ss, Sis, const, c=None):
    """Ss/Sis: lists of gauge matrices (index 0 = leaf map, acting on the non-constant channels when const).
    c: optional translation of a token embedding (leaf [1, e] -> [1, e S + c]); only valid for embedding leaves with a constant
    channel, where the parent cores absorb it through the constant row (not for image leaves, whose constant is not a free row)."""
    var_of, nvar, stage_of = _tree_gauge_vars(tree, p)
    n = tree.n_leaves
    chi = p["cores"][0].shape[-2]

    def full(i, inv):  # chi x chi gauge for a child/own bond (leaf gauge padded with the fixed constant channel)
        G = (Sis if inv else Ss)[i]
        if i == 0 and const:
            G = jax.scipy.linalg.block_diag(jnp.ones((1, 1)), G)
            if c is not None:  # F = [[1, c], [0, S]]; F^-1 = [[1, -c S^-1], [0, S^-1]]
                G = G.at[0, 1:].set(-(c @ Sis[0]) if inv else c)
        return G

    E = p["emb"]
    E = E @ Ss[0] if E.ndim == 2 else jnp.einsum("nfc,cd->nfd", E, Ss[0])
    if c is not None:
        E = E + c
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


def min_norm_tree(p, tree, const, iters=500, tol=1e-9, affine=False):
    """affine=True (token-embedding leaves with a constant channel only) also allows translating the embedding."""
    p = jax.tree_util.tree_map(jnp.asarray, p)
    assert not affine or (const and p["emb"].ndim == 2), "affine leaf gauge needs embedding leaves with a constant channel"
    var_of, nvar, _ = _tree_gauge_vars(tree, p)
    chi = p["cores"][0].shape[-2]
    sizes = [chi - 1 if const else chi] + [chi] * (nvar - 1)
    offs = np.cumsum([0] + [_nsym(s) for s in sizes])

    nc = sizes[0] if affine else 0

    def unpack(v):
        Xs = [_sym_from_vec(v[offs[i]:offs[i + 1]], s) for i, s in enumerate(sizes)]
        return [_expm_sym(X) for X in Xs], [_expm_sym(X, -1) for X in Xs], (v[int(offs[-1]):] if affine else None)

    f = lambda v: tree_norm(tree_apply(p, tree, *unpack(v)[:2], const, unpack(v)[2]))
    v = _lbfgs(f, jnp.zeros(int(offs[-1]) + nc), iters, tol)
    Ss, Sis, c = unpack(v)
    return tree_apply(p, tree, Ss, Sis, const, c), {"norm_trained": float(tree_norm(p)), "norm_min": float(f(v)),
                                                    "S": [np.asarray(S) for S in Ss],
                                                    "c": None if c is None else np.asarray(c), "affine": affine}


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


# ---------------------------------------------------------------------------------------------- untied chain (report 3)
def chain_untied_apply(p, Ss, Sis, Ts, Tis, cs=None):
    """Untied MPS LM (models.mpslm_untied_apply): state-bond gauges S_k, k = 0..T (bond 0 = h0 | A[0] in-leg; bond k = A[k-1]
    out-leg | A[k] in-leg and B[k-1]; bond T = A[T-1] out-leg | B[T-1]); per-position affine input-leg gauges (T_t, c_t)
    acting like chain_apply's: A[t] -> S_t^-1 A[t] S_{t+1}, h0 -> h0 S_0, B[t] -> S_{t+1}^-1 B[t], emb[t] -> emb[t] T_t + c_t."""
    A, E, Bm = p["A"], p["emb"], p["B"]
    Tn = A.shape[0]
    As, Es, Bs = [], [], []
    for t in range(Tn):
        At = jnp.einsum("jl,ilk->ijk", Tis[t], A[t][:, 1:])
        A0 = A[t][:, :1] if cs is None else A[t][:, :1] - jnp.einsum("l,ilk->ik", cs[t] @ Tis[t], A[t][:, 1:])[:, None]
        At = jnp.concatenate([A0, At], 1)
        As.append(jnp.einsum("ai,ijk,kb->ajb", Sis[t], At, Ss[t + 1]))
        Es.append(E[t] @ Ts[t] if cs is None else E[t] @ Ts[t] + cs[t])
        Bs.append(Sis[t + 1] @ Bm[t])
    return {**p, "A": jnp.stack(As), "emb": jnp.stack(Es), "B": jnp.stack(Bs), "h0": p["h0"] @ Ss[0]}


def min_norm_chain_untied(p, iters=2000, tol=1e-9, affine=True):
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64 if jax.config.jax_enable_x64 else jnp.float32), p)
    Tn, chi, d1 = p["A"].shape[0], p["A"].shape[1], p["emb"].shape[2]
    n1, n2 = _nsym(chi), _nsym(d1)
    nS, nT = (Tn + 1) * n1, Tn * n2

    def unpack(v):
        Xs = [_sym_from_vec(v[k * n1:(k + 1) * n1], chi) for k in range(Tn + 1)]
        Ys = [_sym_from_vec(v[nS + t * n2:nS + (t + 1) * n2], d1) for t in range(Tn)]
        cs = v[nS + nT:].reshape(Tn, d1) if affine else None
        return ([_expm_sym(X) for X in Xs], [_expm_sym(X, -1) for X in Xs], [_expm_sym(Y) for Y in Ys],
                [_expm_sym(Y, -1) for Y in Ys], cs)

    f = lambda v: chain_norm(chain_untied_apply(p, *unpack(v)))
    v = _lbfgs(f, jnp.zeros(nS + nT + (Tn * d1 if affine else 0)), iters, tol)
    return chain_untied_apply(p, *unpack(v)), {"norm_trained": float(chain_norm(p)), "norm_min": float(f(v)), "affine": affine}
