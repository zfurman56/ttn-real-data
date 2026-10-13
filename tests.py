"""Correctness checks for models.py (run in float64)."""
import itertools

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import models as M


def dense_eval(p, x_tokens, tree, chi):
    """Independent recursive contraction (no log domain) for one input."""
    n = tree.n_leaves
    pos_in_stage = {}
    for s, idx in enumerate(tree.stages):
        for t, j in enumerate(idx):
            pos_in_stage[j] = (s, t)
    xs = np.asarray(x_tokens)[tree.leaf_order]

    def ev(node):
        if node < n:
            return p["emb"][xs[node]]
        j = node - n
        a, b = tree.nodes[j]
        s, t = pos_in_stage[j]
        W = p["cores"][s]
        W = W if W.ndim == 3 else W[t]
        return jnp.einsum("i,j,ijc->c", ev(a), ev(b), W)
    return ev(n + len(tree.nodes) - 1)


def check_trees():
    V, chi, d_out = 3, 3, 2
    cases = [("balanced4", M.balanced_tree(4)), ("balanced5", M.balanced_tree(5)),
             ("perm4", M.balanced_tree(4, np.array([2, 0, 3, 1]))),
             ("chain5", M.chain_tree(5)), ("recency4", M.recency_tree(4)),
             ("recency8", M.recency_tree(8))]
    for name, tree in cases:
        for shared in (False, True):
            p = M.init_ttn(jax.random.PRNGKey(1), tree, chi, d_out, leaf="embed", vocab=V,
                           shared=shared, out_scale=1.0)
            n = tree.n_leaves
            X = np.array(list(itertools.product(range(V), repeat=n)))
            if len(X) > 300:
                X = X[np.random.default_rng(0).choice(len(X), 300, replace=False)]
            got = M.ttn_apply(p, jnp.array(X), tree, "embed")
            ref = jnp.stack([dense_eval(p, x, tree, chi) for x in X])
            err = float(jnp.max(jnp.abs(got - ref)) / jnp.max(jnp.abs(ref)))
            assert err < 1e-10, (name, shared, err)
            print(f"  dense match {name:10s} shared={shared}: rel err {err:.1e}")


def check_gram():
    V, chi = 4, 3
    for n in (4, 5):
        tree = M.balanced_tree(n)
        p = M.init_ttn(jax.random.PRNGKey(2), tree, chi, 1, leaf="embed", vocab=V, out_scale=1.0)
        X = jnp.array(list(itertools.product(range(V), repeat=n)))
        brute = float(jnp.sum(M.ttn_apply(p, X, tree, "embed") ** 2))
        G = p["emb"].T @ p["emb"]
        exact = float(M.gram_norm_sq(p, tree, G))
        assert abs(brute - exact) / brute < 1e-10, (brute, exact)
        print(f"  gram norm n={n}: brute {brute:.6e} exact {exact:.6e}")


def check_grad():
    tree = M.balanced_tree(8)
    p = M.init_ttn(jax.random.PRNGKey(3), tree, 4, 5, leaf="embed", vocab=6, out_scale=1.0)
    X = jax.random.randint(jax.random.PRNGKey(4), (32, 8), 0, 6)
    Y = jax.random.normal(jax.random.PRNGKey(5), (32, 5))
    loss = lambda q: 0.5 * jnp.mean(jnp.sum((M.ttn_apply(q, X, tree, "embed") - Y) ** 2, -1))
    g = jax.grad(loss)(p)
    flat, unravel = jax.flatten_util.ravel_pytree(p)
    gflat, _ = jax.flatten_util.ravel_pytree(g)
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in rng.choice(len(flat), 20, replace=False):
        e = jnp.zeros_like(flat).at[i].set(1e-6)
        fd = (loss(unravel(flat + e)) - loss(unravel(flat - e))) / 2e-6
        worst = max(worst, abs(float(fd) - float(gflat[i])) / (abs(float(fd)) + 1e-8))
    assert worst < 1e-5, worst
    print(f"  grad check: worst rel err {worst:.1e}")


if __name__ == "__main__":
    import jax.flatten_util  # noqa
    print("trees"); check_trees()
    print("gram"); check_gram()
    print("grad"); check_grad()
    print("ALL OK")
