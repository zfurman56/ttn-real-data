"""Batched tree tensor networks (pure multilinear in leaf features).

A tree is a list of internal nodes (left child, right child) over leaves
0..n-1; internal node j gets id n+j, and the last node is the root. Nodes are
grouped into *stages* by height so that every stage is one batched einsum.

Contraction runs in the log domain: every non-root state is normalised and its
log-norm carried along, which computes exactly the same multilinear function
while avoiding f32 under/overflow in deep trees.
"""
from dataclasses import dataclass, field
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import digamma


# --------------------------------------------------------------------------- trees
@dataclass
class Tree:
    n_leaves: int
    nodes: List[Tuple[int, int]]           # internal nodes (left id, right id)
    leaf_order: np.ndarray = None          # tree leaf i reads input position leaf_order[i]
    stages: List[np.ndarray] = field(default_factory=list)  # internal-node indices per stage

    def __post_init__(self):
        if self.leaf_order is None:
            self.leaf_order = np.arange(self.n_leaves)
        n = self.n_leaves
        h = np.zeros(n + len(self.nodes), int)
        for j, (a, b) in enumerate(self.nodes):
            h[n + j] = 1 + max(h[a], h[b])
        hs = h[n:]
        assert hs[-1] == hs.max() and (hs == hs.max()).sum() == 1, "root must be unique top"
        self.stages = [np.where(hs == s)[0] for s in range(1, hs.max() + 1)]
        self.height = h

    def leaves_under(self, node_id):
        n = self.n_leaves
        if node_id < n:
            return [node_id]
        a, b = self.nodes[node_id - n]
        return self.leaves_under(a) + self.leaves_under(b)


def _build(leaf_ids, nodes, n):
    """Balanced split of a contiguous list of leaf ids; returns node id."""
    if len(leaf_ids) == 1:
        return leaf_ids[0]
    m = (len(leaf_ids) + 1) // 2
    a = _build(leaf_ids[:m], nodes, n)
    b = _build(leaf_ids[m:], nodes, n)
    nodes.append((a, b))
    return n + len(nodes) - 1


def balanced_tree(n, leaf_order=None):
    nodes = []
    _build(list(range(n)), nodes, n)
    return Tree(n, nodes, leaf_order)


def chain_tree(n):
    """MPS-like caterpillar: ((((x1 x2) x3) ...) xn); the last input is nearest the root."""
    nodes = [(0, 1)]
    for i in range(2, n):
        nodes.append((n + len(nodes) - 1, i))
    return Tree(n, nodes)


def recency_tree(n):
    """Balanced tree re-rooted at a target leaf placed next to the most recent
    input: a caterpillar over balanced blocks of sizes 1, 1, 2, 4, ... counted
    back from the most recent position (n must be a power of two)."""
    nodes = []
    blocks, end, size = [], n, 1
    blocks.append([n - 1]); end = n - 1
    while end > 0:
        blocks.append(list(range(end - size, end))); end -= size; size *= 2
    cur = None
    for blk in blocks:
        r = _build(blk, nodes, n)
        if cur is None:
            cur = r
        else:
            nodes.append((cur, r)); cur = n + len(nodes) - 1
    return Tree(n, nodes)


# --------------------------------------------------------------------------- TTN params
def median_preserving_std(chi_in_l, chi_in_r, chi_out):
    """Std of i.i.d. Gaussian core entries such that, for unit-norm children,
    the *median* (in log) of ||h'|| is 1: ||h'||^2 = s^2 chi^2_{chi_out}."""
    e_log = digamma(chi_out / 2) + np.log(2)  # E log chi^2_k
    return float(np.exp(-0.5 * e_log))


def init_ttn(key, tree: Tree, chi, d_out, *, leaf, vocab=None, d_feat=None,
             shared=False, init_scale=1.0, out_scale=0.1, const=False, copy=False):
    """leaf: 'embed' (shared token embedding [vocab, chi]) or 'linear'
    (per-leaf, or shared, linear map from a fixed feature of size d_feat)."""
    keys = jax.random.split(key, len(tree.stages) + 2)
    p = {}
    ce = chi - 1 if const else chi  # with const, leaf state = [1, learned part]
    if leaf == "embed":
        E = jax.random.normal(keys[0], (vocab, ce))
        p["emb"] = E / jnp.linalg.norm(E, axis=1, keepdims=True)
    else:
        shape = (d_feat, ce) if shared else (tree.n_leaves, d_feat, ce)
        A = jax.random.normal(keys[0], shape)
        p["emb"] = A / jnp.sqrt(chi)  # unit-norm features -> ~unit-norm leaf states
    cores = []
    for s, idx in enumerate(tree.stages):
        is_root = s == len(tree.stages) - 1
        c_out = d_out if is_root else chi
        std = (out_scale / np.sqrt(d_out)) if is_root else median_preserving_std(chi, chi, c_out) * init_scale
        shape = (chi, chi, c_out) if (shared and not is_root) else (len(idx), chi, chi, c_out)
        W = jax.random.normal(keys[s + 1], shape) * std
        if copy and not is_root:
            # parent = [L0*R0, L0*R_k + L_k*R0]: passes the constant and the sum of children up
            C = np.zeros((chi, chi, chi), np.float32)
            C[0, 0, 0] = 1.0
            for k in range(1, chi):
                C[0, k, k] = C[k, 0, k] = 1.0
            W = W + (C if W.ndim == 3 else C[None])
        cores.append(W)
    p["cores"] = cores
    return p


def leaf_states(p, x, tree: Tree, leaf, const=False):
    """x: int tokens [B, n] (embed) or features [B, n, d_feat] (linear).
    Returns [B, n_leaves, chi] in tree-leaf order (per-leaf maps follow tree leaves).
    const: prepend a fixed 1 channel (so lower-order interactions are representable)."""
    x = x[:, tree.leaf_order]
    if leaf == "embed":
        H = p["emb"][x]
    else:
        A = p["emb"]
        H = jnp.einsum("bnf,fc->bnc", x, A) if A.ndim == 2 else jnp.einsum("bnf,nfc->bnc", x, A)
    if const:
        H = jnp.concatenate([jnp.ones(H.shape[:2] + (1,), H.dtype), H], -1)
    return H


def pool_positions(tree: Tree):
    """Pool layout is [leaves, stage-1 nodes, stage-2 nodes, ...]; map node id -> pool index."""
    if not hasattr(tree, "_pos"):
        n = tree.n_leaves
        order = np.concatenate(tree.stages)
        pos = np.empty(n + len(tree.nodes), int)
        pos[:n] = np.arange(n)
        pos[n + order] = n + np.arange(len(order))
        tree._pos = pos
        tree._lr = np.array([(pos[a], pos[b]) for a, b in tree.nodes])
    return tree._pos, tree._lr


def contract(p, H, tree: Tree, return_states=False):
    """H: leaf states [B, n, chi]. Returns root output [B, d_out]; with
    return_states also the normalised pool states [B, P, chi] and log-norms [B, P]
    (pool layout: see pool_positions)."""
    _, lr = pool_positions(tree)
    nrm = jnp.linalg.norm(H, axis=-1, keepdims=True) + 1e-30
    pool = H / nrm
    logs = jnp.log(nrm[..., 0])
    for s, idx in enumerate(tree.stages):
        li, ri = lr[idx, 0], lr[idx, 1]
        L, R = pool[:, li], pool[:, ri]
        W = p["cores"][s]
        v = (jnp.einsum("bki,bkj,ijc->bkc", L, R, W) if W.ndim == 3
             else jnp.einsum("bki,bkj,kijc->bkc", L, R, W))
        lg = logs[:, li] + logs[:, ri]
        if s == len(tree.stages) - 1:
            out = v[:, 0] * jnp.exp(jnp.clip(lg[:, :1], -60.0, 60.0))
            return (out, pool, logs) if return_states else out
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        pool = jnp.concatenate([pool, v / vn], axis=1)
        logs = jnp.concatenate([logs, lg + jnp.log(vn[..., 0])], axis=1)


def ttn_apply(p, x, tree: Tree, leaf, const=False):
    return contract(p, leaf_states(p, x, tree, leaf, const), tree)


def gram_norm_sq(p, tree: Tree, G_leaf):
    """sum_x q(x)^2 for a scalar-output TTN whose leaves all use the same
    embedding with Gram G_leaf = E^T E (chi x chi). Exact; O(chi^4) per node."""
    _, nodes = pool_positions(tree)
    grams = [G_leaf] * tree.n_leaves
    for s, idx in enumerate(tree.stages):
        W = p["cores"][s]
        new = []
        for t, j in enumerate(idx):
            Wj = W if W.ndim == 3 else W[t]
            GL, GR = grams[nodes[j, 0]], grams[nodes[j, 1]]
            new.append(jnp.einsum("ijc,ia,jb,abd->cd", Wj, GL, GR, Wj))
        grams = grams + new
    return grams[-1][0, 0]


def contract_ext(p, H, tree: Tree, proj=None, delta=None):
    """Like `contract`, but with an optional linear map proj[pos] (chi x chi) applied to,
    and an additive perturbation delta[:, pos] added to, the (unnormalised) state of every
    non-root pool position. Used for bond truncation and environment Jacobians."""
    _, lr = pool_positions(tree)
    n = tree.n_leaves

    def tweak(v, pos):
        if delta is not None:
            v = v + delta[:, pos]
        if proj is not None:
            v = jnp.einsum("bki,kji->bkj", v, proj[pos])
        return v

    H = tweak(H, np.arange(n))
    nrm = jnp.linalg.norm(H, axis=-1, keepdims=True) + 1e-30
    pool, logs = H / nrm, jnp.log(nrm[..., 0])
    start = n
    for s, idx in enumerate(tree.stages):
        li, ri = lr[idx, 0], lr[idx, 1]
        L, R = pool[:, li], pool[:, ri]
        W = p["cores"][s]
        v = (jnp.einsum("bki,bkj,ijc->bkc", L, R, W) if W.ndim == 3
             else jnp.einsum("bki,bkj,kijc->bkc", L, R, W))
        lg = logs[:, li] + logs[:, ri]
        if s == len(tree.stages) - 1:
            return v[:, 0] * jnp.exp(jnp.clip(lg[:, :1], -60.0, 60.0))
        pos = np.arange(start, start + len(idx))
        start += len(idx)
        # undo the carried scale so tweaks act on the true state, then renormalise
        sc = jnp.exp(jnp.clip(lg, -60.0, 60.0))[..., None]
        v = tweak(v * sc, pos)
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        pool = jnp.concatenate([pool, v / vn], axis=1)
        logs = jnp.concatenate([logs, jnp.log(vn[..., 0])], axis=1)


# --------------------------------------------------------------------------- level-wise TTN (balanced, n = 2^L)
# Allows a different bond dimension per level, one-hot leaves, and a *fixed* constant channel on
# every internal bond ("const_internal"): each internal state is [1, v], so every node's tensor
# contains a bias, two pass-through (residual-like) linear maps and the bilinear interaction.
def init_lttn(key, n, V, C, dims, *, leaf="embed", const_internal=False, copy=True, init_scale=0.1,
              out_scale=0.1, shared=False):
    """dims: bond dims [d_leaf, d_1, ..., d_{L-1}] (state sizes incl. constant channels).
    leaf='onehot' forces d_leaf = V + 1."""
    L = int(np.log2(n))
    assert 2 ** L == n and len(dims) == L, (n, dims)
    keys = jax.random.split(key, L + 1)
    p = {}
    if leaf == "embed":
        E = jax.random.normal(keys[0], (V, dims[0] - 1))
        p["emb"] = E / jnp.linalg.norm(E, axis=1, keepdims=True)
    cores = []
    for l in range(1, L + 1):
        din = dims[l - 1]
        root = l == L
        out = C if root else (dims[l] - 1 if const_internal else dims[l])
        std = out_scale / np.sqrt(C) if root else median_preserving_std(din, din, out) * init_scale
        k = 1 if shared and not root else n // 2 ** l
        W = jax.random.normal(keys[l], (k, din, din, out)) * std
        if copy and not root:
            Cp = np.zeros((din, din, out), np.float32)
            if const_internal:
                for j in range(1, min(din, out + 1)):
                    Cp[0, j, j - 1] = Cp[j, 0, j - 1] = 1.0
            else:
                Cp[0, 0, 0] = 1.0
                for j in range(1, min(din, out)):
                    Cp[0, j, j] = Cp[j, 0, j] = 1.0
            W = W + Cp[None]
        cores.append(W)
    p["cores"] = cores
    return p


def lttn_leaves(p, x, V, leaf):
    if leaf == "onehot":
        H = jax.nn.one_hot(x, V)
    else:
        H = p["emb"][x]
    return jnp.concatenate([jnp.ones(H.shape[:2] + (1,), H.dtype), H], -1)


def lttn_contract(p, H, const_internal=False, return_states=False):
    nrm = jnp.linalg.norm(H, axis=-1, keepdims=True)
    h, lg = H / nrm, jnp.log(nrm[..., 0])
    states = [(h, lg)]
    L = len(p["cores"])
    for l, W in enumerate(p["cores"], start=1):
        hl, hr = h[:, 0::2], h[:, 1::2]
        lsum = lg[:, 0::2] + lg[:, 1::2]
        v = (jnp.einsum("bki,bkj,ijc->bkc", hl, hr, W[0]) if W.shape[0] == 1 and hl.shape[1] > 1
             else jnp.einsum("bki,bkj,kijc->bkc", hl, hr, W))
        if l == L:
            out = v[:, 0] * jnp.exp(jnp.clip(lsum[:, :1], -60.0, 60.0))
            return (out, states) if return_states else out
        if const_internal:  # true state [1, v e^{lsum}] = e^{lsum} [e^{-lsum}, v]
            v = jnp.concatenate([jnp.exp(-jnp.clip(lsum, -60.0, 60.0))[..., None], v], -1)
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        h, lg = v / vn, lsum + jnp.log(vn[..., 0])
        states.append((h, lg))


# --------------------------------------------------------------------------- MPS language model
# A chain (degenerate tree) with ONE shared core and an output at every position:
#   h_t = A(h_{t-1}, [1, e(x_t)]),  f_t = B h_t  (prediction of x_{t+1}).
# Pure multilinear in the leaf states for every output; a multiplicative RNN with no nonlinearity.
def init_mpslm(key, V, chi, d, *, init_scale=0.1, out_scale=0.1, copy=True):
    k = jax.random.split(key, 3)
    E = jax.random.normal(k[0], (V, d - 1))
    A = jax.random.normal(k[1], (chi, d, chi)) * median_preserving_std(chi, d, chi) * init_scale
    if copy:  # constant passes, state passes when leaf is constant, embedding is added into the state
        Cp = np.zeros((chi, d, chi), np.float32)
        Cp[0, 0, 0] = 1.0
        for i in range(1, chi):
            Cp[i, 0, i] = 1.0
        for j in range(1, min(d, chi)):
            Cp[0, j, j] = 1.0
        A = A + Cp
    h0 = jnp.zeros(chi).at[0].set(1.0)
    return {"emb": E / jnp.linalg.norm(E, axis=1, keepdims=True), "A": A, "h0": h0,
            "B": jax.random.normal(k[2], (chi, V)) * out_scale / np.sqrt(chi)}


def mpslm_apply(p, x, all_positions=True):
    """x [B, T] tokens -> outputs [B, T, V] (prediction after each prefix) or [B, V] (last)."""
    Bsz = x.shape[0]
    leaf = jnp.concatenate([jnp.ones(x.shape + (1,)), p["emb"][x]], -1)  # [B, T, d]
    h = jnp.broadcast_to(p["h0"], (Bsz, p["h0"].shape[0]))
    lg = jnp.zeros(Bsz)

    def step(carry, lt):
        h, lg = carry
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, p["A"])
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        h, lg = v / vn, lg + jnp.log(vn[:, 0])
        out = (h @ p["B"]) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]
        return (h, lg), out

    leafn = leaf / jnp.linalg.norm(leaf, axis=-1, keepdims=True)
    (_, _), outs = jax.lax.scan(lambda c, lt: step(c, lt * 1.0), (h, lg), jnp.swapaxes(leafn, 0, 1))
    outs = jnp.swapaxes(outs, 0, 1)
    # leaves were normalised; restore their norms (multilinear: product of leaf norms)
    scale = jnp.exp(jnp.cumsum(jnp.log(jnp.linalg.norm(leaf, axis=-1)), axis=1))[..., None]
    outs = outs * scale
    return outs if all_positions else outs[:, -1]


# --------------------------------------------------------------------------- untied MPS language model (report 3)
# Same as the MPS LM above but with per-position weights: A[t] [chi, d, chi], B[t] [chi, V], emb[t] [V, d-1] for t = 0..T-1
# (T = window length), one h0. h_t = A[t](h_{t-1}, [1, emb[t](x_t)]), f_t = B[t] h_t. Every state bond t has its own gauge.
def untie_mpslm(p, T):
    """Replicate a tied MPS LM's parameters per position (same function on windows of length <= T)."""
    rep = lambda a: jnp.broadcast_to(a, (T,) + a.shape)
    return {"A": rep(p["A"]), "B": rep(p["B"]), "emb": rep(p["emb"]), "h0": p["h0"]}


def mpslm_untied_apply(p, x, all_positions=True):
    """x [B, T'] tokens (T' <= number of positions) -> outputs [B, T', V] or [B, V] (last)."""
    Bsz, Tn = x.shape
    A, Bm, E = p["A"][:Tn], p["B"][:Tn], p["emb"][:Tn]
    leafE = E[jnp.arange(Tn)[None, :], x]  # [B, T', d-1]: position t uses emb[t]
    leaf = jnp.concatenate([jnp.ones(x.shape + (1,)), leafE], -1)
    h = jnp.broadcast_to(p["h0"], (Bsz, p["h0"].shape[0]))
    lg = jnp.zeros(Bsz)

    def step(carry, inp):
        h, lg = carry
        lt, At, Bt = inp
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, At)
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        h, lg = v / vn, lg + jnp.log(vn[:, 0])
        out = (h @ Bt) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]
        return (h, lg), out

    leafn = leaf / jnp.linalg.norm(leaf, axis=-1, keepdims=True)
    (_, _), outs = jax.lax.scan(step, (h, lg), (jnp.swapaxes(leafn, 0, 1), A, Bm))
    outs = jnp.swapaxes(outs, 0, 1)
    scale = jnp.exp(jnp.cumsum(jnp.log(jnp.linalg.norm(leaf, axis=-1)), axis=1))[..., None]
    outs = outs * scale
    return outs if all_positions else outs[:, -1]


def mpslm_sample(p, key, B, T, x1_logits, temp=1.0, return_lp=False):
    """Sample B windows of T+1 bytes from a tied MPS LM (report 3 student-teacher): x_1 ~ softmax(x1_logits) (a fixed
    first-byte law: the model never predicts the first byte of a window), then x_{t+1} ~ softmax(z_t / temp), where z_t are
    the model's logits after consuming x_1..x_t, computed exactly as in mpslm_apply (normalised state, carried log-norm,
    restored leaf norms). Returns tokens [B, T+1] int32 and, with return_lp, the log-probs [B, T, V] of every step's
    sampling distribution (row t = the law of x_{t+1})."""
    k0, k1 = jax.random.split(key)
    x1 = jax.random.categorical(k0, x1_logits, shape=(B,))
    h = jnp.broadcast_to(p["h0"], (B, p["h0"].shape[0]))
    z0 = jnp.zeros(B)

    def step(carry, k):
        h, lg, ls, x = carry
        leaf = jnp.concatenate([jnp.ones((B, 1)), p["emb"][x]], -1)
        nl = jnp.linalg.norm(leaf, axis=-1)
        v = jnp.einsum("bi,bj,ijk->bk", h, leaf / nl[:, None], p["A"])
        vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
        h, lg, ls = v / vn, lg + jnp.log(vn[:, 0]), ls + jnp.log(nl)
        z = ((h @ p["B"]) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]) * jnp.exp(ls)[:, None]
        z = z / temp
        xn = jax.random.categorical(k, z).astype(jnp.int32)
        return (h, lg, ls, xn), ((xn, jax.nn.log_softmax(z, -1)) if return_lp else xn)

    _, out = jax.lax.scan(step, (h, z0, z0, x1.astype(jnp.int32)), jax.random.split(k1, T))
    xs, lp = out if return_lp else (out, None)
    w = jnp.concatenate([x1[:, None].astype(jnp.int32), xs.T], 1)
    return (w, jnp.swapaxes(lp, 0, 1)) if return_lp else w


def mpslm_sample_markov(p, key, B, T, x1_logits, m, temp=1.0, return_lp=False):
    """Like mpslm_sample, but every conditional uses only the last m bytes: x_{t+1} ~ softmax(z(x_{t-m+1..t}) / temp), where
    z(.) is the teacher's logits after reading that (shorter) window from h0 (its law at window position min(t, m)). The window
    law then has no dependence beyond lag m (a controlled-memory teacher)."""
    k0, k1 = jax.random.split(key)
    x1 = jax.random.categorical(k0, x1_logits, shape=(B,)).astype(jnp.int32)
    chi = p["h0"].shape[0]

    def logits(buf, cnt):  # buf [B, m] (most recent last), cnt = number of valid bytes (<= m), same for every row
        h = jnp.broadcast_to(p["h0"], (B, chi))
        lg = jnp.zeros(B)
        ls = jnp.zeros(B)

        def st(c, j):
            h, lg, ls = c
            x = buf[:, j]
            leaf = jnp.concatenate([jnp.ones((B, 1)), p["emb"][x]], -1)
            nl = jnp.linalg.norm(leaf, axis=-1)
            v = jnp.einsum("bi,bj,ijk->bk", h, leaf / nl[:, None], p["A"])
            vn = jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30
            ok = j >= m - cnt
            return (jnp.where(ok, v / vn, h), jnp.where(ok, lg + jnp.log(vn[:, 0]), lg), jnp.where(ok, ls + jnp.log(nl), ls)), None

        (h, lg, ls), _ = jax.lax.scan(st, (h, lg, ls), jnp.arange(m))
        return ((h @ p["B"]) * jnp.exp(jnp.clip(lg, -60.0, 60.0))[:, None]) * jnp.exp(ls)[:, None] / temp

    def step(carry, inp):
        buf, cnt = carry
        k, t = inp
        z = logits(buf, cnt)
        xn = jax.random.categorical(k, z).astype(jnp.int32)
        buf = jnp.concatenate([buf[:, 1:], xn[:, None]], 1)
        return (buf, jnp.minimum(cnt + 1, m)), ((xn, jax.nn.log_softmax(z, -1)) if return_lp else xn)

    buf0 = jnp.zeros((B, m), jnp.int32).at[:, -1].set(x1)
    _, out = jax.lax.scan(step, (buf0, jnp.int32(1)), (jax.random.split(k1, T), jnp.arange(T)))
    xs, lp = out if return_lp else (out, None)
    w = jnp.concatenate([x1[:, None], xs.T], 1)
    return (w, jnp.swapaxes(lp, 0, 1)) if return_lp else w
