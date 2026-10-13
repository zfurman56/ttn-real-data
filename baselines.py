"""Baseline models (all trained with the same squared loss as the TTNs)."""
import jax
import jax.numpy as jnp
import numpy as np


def _dense(key, i, o, scale=1.0):
    return {"w": jax.random.normal(key, (i, o)) * scale / np.sqrt(i), "b": jnp.zeros(o)}


def _apply_dense(p, x):
    return x @ p["w"] + p["b"]


# --------------------------------------------------------------------------- text
def init_text_linear(key, n, V):
    return {"w": jnp.zeros((n, V, V)), "b": jnp.zeros(V)}


def text_linear(p, x):  # x [B, n] tokens
    return jnp.sum(jax.vmap(lambda w, t: w[t], in_axes=(0, 1), out_axes=1)(p["w"], x), 1) + p["b"]


def init_text_mlp(key, n, V, d, h):
    k = jax.random.split(key, 3)
    return {"emb": jax.random.normal(k[0], (n, V, d)) / np.sqrt(d),
            "l1": _dense(k[1], n * d, h, np.sqrt(2)), "l2": _dense(k[2], h, V, 0.1)}


def text_mlp(p, x):
    e = jax.vmap(lambda E, t: E[t], in_axes=(0, 1), out_axes=1)(p["emb"], x)  # [B, n, d]
    z = jax.nn.relu(_apply_dense(p["l1"], e.reshape(e.shape[0], -1)))
    return _apply_dense(p["l2"], z)


def init_transformer(key, n, V, d, layers, heads=4):
    ks = jax.random.split(key, 3 + layers)
    p = {"tok": jax.random.normal(ks[0], (V, d)) * 0.02, "pos": jax.random.normal(ks[1], (n, d)) * 0.02,
         "out": _dense(ks[2], d, V, 0.1), "lnf": jnp.ones(d), "blocks": []}
    for l in range(layers):
        k = jax.random.split(ks[3 + l], 4)
        p["blocks"].append({"ln1": jnp.ones(d), "ln2": jnp.ones(d),
                            "qkv": _dense(k[0], d, 3 * d), "proj": _dense(k[1], d, d, 1 / np.sqrt(2 * layers)),
                            "fc1": _dense(k[2], d, 4 * d, np.sqrt(2)),
                            "fc2": _dense(k[3], 4 * d, d, 1 / np.sqrt(2 * layers))})
    return p


def _ln(x, g):
    x = x - x.mean(-1, keepdims=True)
    return g * x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5)


def transformer_all(p, x, heads):
    """Causal transformer; returns outputs at every position [B, n, V]."""
    B, n = x.shape
    h = p["tok"][x] + p["pos"][None, :n]
    d = h.shape[-1]
    mask = jnp.tril(jnp.ones((n, n), bool))
    for blk in p["blocks"]:
        q, k, v = jnp.split(_apply_dense(blk["qkv"], _ln(h, blk["ln1"])), 3, -1)
        sh = lambda t: t.reshape(B, n, heads, d // heads).transpose(0, 2, 1, 3)
        q, k, v = sh(q), sh(k), sh(v)
        a = jnp.where(mask, q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // heads), -1e9)
        o = (jax.nn.softmax(a, -1) @ v).transpose(0, 2, 1, 3).reshape(B, n, d)
        h = h + _apply_dense(blk["proj"], o)
        h = h + _apply_dense(blk["fc2"], jax.nn.gelu(_apply_dense(blk["fc1"], _ln(h, blk["ln2"]))))
    return _apply_dense(p["out"], _ln(h, p["lnf"]))


# --------------------------------------------------------------------------- images
def init_img_linear(key, C=10):
    return {"l": {"w": jnp.zeros((1024, C)), "b": jnp.zeros(C)}}


def img_linear(p, X):
    return _apply_dense(p["l"], X.reshape(X.shape[0], -1))


def init_img_mlp(key, h, C=10):
    k = jax.random.split(key, 2)
    return {"l1": _dense(k[0], 1024, h, np.sqrt(2)), "l2": _dense(k[1], h, C, 0.1)}


def img_mlp(p, X):
    return _apply_dense(p["l2"], jax.nn.relu(_apply_dense(p["l1"], X.reshape(X.shape[0], -1))))


def init_cnn(key, c1, c2, h, C=10):
    k = jax.random.split(key, 4)
    conv = lambda kk, ci, co: jax.random.normal(kk, (3, 3, ci, co)) * np.sqrt(2 / (9 * ci))
    return {"c1": conv(k[0], 1, c1), "b1": jnp.zeros(c1), "c2": conv(k[1], c1, c2), "b2": jnp.zeros(c2),
            "l1": _dense(k[2], 8 * 8 * c2, h, np.sqrt(2)), "l2": _dense(k[3], h, C, 0.1)}


def _conv_pool(x, w, b):
    # 3x3 SAME conv as shifted copies + one matmul, 2x2 max-pool as a reshape: the same function as
    # lax.conv_general_dilated + reduce_window, but ~an order of magnitude faster on XLA CPU (fwd + bwd)
    B, H, W, Ci = x.shape
    xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = jnp.concatenate([xp[:, dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], -1)
    y = jax.nn.relu(cols @ w.reshape(9 * Ci, -1) + b)
    return y.reshape(B, H // 2, 2, W // 2, 2, -1).max((2, 4))


def _conv_pool_ref(x, w, b):
    y = jax.lax.conv_general_dilated(x, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + b
    y = jax.nn.relu(y)
    return jax.lax.reduce_window(y, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")


def cnn(p, X):
    x = X[..., None]
    x = _conv_pool(x, p["c1"], p["b1"])
    x = _conv_pool(x, p["c2"], p["b2"])
    z = jax.nn.relu(_apply_dense(p["l1"], x.reshape(x.shape[0], -1)))
    return _apply_dense(p["l2"], z)
