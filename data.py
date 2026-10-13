"""Data loading: TinyStories bytes and (Fashion-)MNIST.

Text is stored as uint8 symbol ids (train-only vocab + EOS + UNK); windows are
gathered on the fly. Images are padded to 32x32 float32 in [0, 1].
"""
import gzip
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
EOT = b"<|endoftext|>"
MIN_COUNT = 200  # bytes rarer than this in train map to UNK


# --------------------------------------------------------------------------- text
def _stories(path):
    with open(path, "rb") as f:
        raw = f.read()
    parts = [s.strip() for s in raw.split(EOT)]
    return [s for s in parts if s]


def build_text_cache():
    d = os.path.join(ROOT, "tinystories")
    train = _stories(os.path.join(d, "train_head.txt"))[:-1]  # last story is cut by the range request
    valid = _stories(os.path.join(d, "valid.txt"))
    counts = np.bincount(np.frombuffer(b"".join(train), np.uint8), minlength=256)
    keep = [b for b in range(256) if counts[b] >= MIN_COUNT]
    # ids: 0 = EOS, 1 = UNK, 2.. = kept bytes
    lut = np.ones(256, np.uint8)
    for i, b in enumerate(keep):
        lut[b] = i + 2
    vocab = ["<eos>", "<unk>"] + [bytes([b]).decode("latin-1") for b in keep]

    def encode(stories):
        out = []
        for s in stories:
            out.append(lut[np.frombuffer(s, np.uint8)])
            out.append(np.zeros(1, np.uint8))
        return np.concatenate(out)

    half = len(valid) // 2
    np.save(os.path.join(d, "train.npy"), encode(train))
    np.save(os.path.join(d, "val.npy"), encode(valid[:half]))
    np.save(os.path.join(d, "test.npy"), encode(valid[half:]))
    with open(os.path.join(d, "vocab.json"), "w") as f:
        json.dump({"bytes": keep, "vocab": vocab}, f)


def load_text():
    d = os.path.join(ROOT, "tinystories")
    if not os.path.exists(os.path.join(d, "train.npy")):
        build_text_cache()
    with open(os.path.join(d, "vocab.json")) as f:
        meta = json.load(f)
    arrs = {s: np.load(os.path.join(d, f"{s}.npy")) for s in ("train", "val", "test")}
    return arrs, meta


def text_windows(arr, pos, n):
    """Contexts arr[t-n:t] and targets arr[t] for positions t (t >= n)."""
    idx = pos[:, None] + np.arange(-n, 0)[None, :]
    return arr[idx], arr[pos]


def text_eval_positions(arr, n, count, seed=0):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(np.arange(n, len(arr)), size=count, replace=False))


# --------------------------------------------------------------------------- images
def _idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_images(name, n_val=5000):
    """Returns dict split -> (X [N,32,32] float32 in [0,1], y [N] int32)."""
    d = os.path.join(ROOT, name)
    cache = os.path.join(d, "cache.npz")
    if not os.path.exists(cache):
        Xtr = _idx(os.path.join(d, "train-images-idx3-ubyte.gz"))
        ytr = _idx(os.path.join(d, "train-labels-idx1-ubyte.gz"))
        Xte = _idx(os.path.join(d, "t10k-images-idx3-ubyte.gz"))
        yte = _idx(os.path.join(d, "t10k-labels-idx1-ubyte.gz"))
        np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    z = np.load(cache)
    pad = lambda X: np.pad(X, ((0, 0), (2, 2), (2, 2))).astype(np.float32) / 255.0
    Xtr, ytr = pad(z["Xtr"]), z["ytr"].astype(np.int32)
    return {
        "train": (Xtr[:-n_val], ytr[:-n_val]),
        "val": (Xtr[-n_val:], ytr[-n_val:]),
        "test": (pad(z["Xte"]), z["yte"].astype(np.int32)),
    }


def morton_order(side):
    """Leaf order for a side x side grid such that consecutive pairs merge
    horizontally, then vertically, alternating (Z-order)."""
    def key(r, c):
        k = 0
        for b in range(side.bit_length()):
            k |= ((c >> b) & 1) << (2 * b) | ((r >> b) & 1) << (2 * b + 1)
        return k
    cells = [(r, c) for r in range(side) for c in range(side)]
    return np.array([r * side + c for r, c in sorted(cells, key=lambda rc: key(*rc))])


def patches(X, p=4):
    """[N,32,32] -> [N, (32/p)^2, p*p] in row-major patch order."""
    N, H, W = X.shape
    g = H // p
    return X.reshape(N, g, p, g, p).transpose(0, 1, 3, 2, 4).reshape(N, g * g, p * p)


if __name__ == "__main__":
    arrs, meta = load_text()
    print({k: len(v) for k, v in arrs.items()}, "vocab", len(meta["vocab"]))
    print("unk rate train", float(np.mean(arrs["train"] == 1)), "val", float(np.mean(arrs["val"] == 1)))
    for nm in ("mnist", "fashion"):
        ds = load_images(nm)
        print(nm, {k: v[0].shape for k, v in ds.items()})
    print(morton_order(4).reshape(4, 4))
