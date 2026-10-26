"""Swap test (2026-10-26): is the late (30k -> 400k) space reset / loss gain carried by singular values or by singular vectors?
python report3/swaptest.py RUN [t_early] [t_late] -> data/swap/<RUN>.json

Trained gauge. For each object we swap the spectrum of one checkpoint onto the singular vectors of the other:
  A: both state unfoldings at once (out: chi x (chi d), in: chi x (d chi)), by alternating out/in spectrum replacement (20 sweeps);
  B: the readout, row-centred over symbols (the per-state constant is softmax-invariant);
  E: the embedding, centred over symbols (the mean embedding is kept from the vector donor).
Variants (V = vectors from, S = values from): late, early, V=late S=early ('vec_late'), V=early S=late ('vec_early'),
the same with the swapped spectra rescaled to the vector donor's Frobenius norm ('_nm': shape of the spectrum only), and
single-object swaps (A only / B only / E only) for vec_late. Metrics: ladder.metrics_of (ce at position 16, space reset, gains).
"""
import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", JAX_PLATFORMS="cpu",
                  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
if os.environ.get("SWAP_CORE"):
    os.sched_setaffinity(0, {int(os.environ["SWAP_CORE"])})
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

import ladder as L


def nearest(run, t):
    st = np.array(L.ckpt_steps(run))
    return int(st[np.argmin(abs(np.log(st) - np.log(t)))])


def _svd(M):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U, s, Vt


def put(M, s_new):
    U, _, Vt = _svd(M)
    return (U * s_new) @ Vt


def swap_A(Av, Ae_s_out, Ae_s_in, sweeps=20):
    """Av [chi, d, chi]; replace its out- and in-unfolding spectra by the given ones, keeping its singular vectors (alternating)."""
    A = Av.copy()
    c, d, _ = A.shape
    for _ in range(sweeps):
        A = put(A.transpose(2, 0, 1).reshape(c, -1), Ae_s_out).reshape(c, c, d).transpose(1, 2, 0)
        A = put(A.reshape(c, -1), Ae_s_in).reshape(c, d, c)
    return A


def spectra(p):
    A, B, E = p["A"], p["B"], p["emb"]
    c = A.shape[0]
    sv = lambda M: np.linalg.svd(M, compute_uv=False)
    return dict(A_out=sv(A.transpose(2, 0, 1).reshape(c, -1)), A_in=sv(A.reshape(c, -1)),
                B=sv(B - B.mean(1, keepdims=True)), E=sv(E - E.mean(0, keepdims=True)))


def make(pv, ps, objs=("A", "B", "E"), norm_match=False):
    """Vectors from pv, values from ps."""
    q = {k: v.copy() for k, v in pv.items()}
    Sv, Ss = spectra(pv), spectra(ps)
    f = lambda k: (np.linalg.norm(Sv[k]) / np.linalg.norm(Ss[k])) if norm_match else 1.0
    if "A" in objs:
        q["A"] = swap_A(pv["A"], Ss["A_out"] * f("A_out"), Ss["A_in"] * f("A_in"))
    if "B" in objs:
        Bc = pv["B"] - pv["B"].mean(1, keepdims=True)
        q["B"] = put(Bc, Ss["B"] * f("B"))
    if "E" in objs:
        mu = pv["emb"].mean(0, keepdims=True)
        q["emb"] = put(pv["emb"] - mu, Ss["E"][:min(pv["emb"].shape)] * f("E")) + mu
    return q


def main():
    run = sys.argv[1]
    te = nearest(run, float(sys.argv[2]) if len(sys.argv) > 2 else 30000)
    tl = nearest(run, float(sys.argv[3]) if len(sys.argv) > 3 else 4e5)
    cfg = L.run_cfg(run)
    src = L.src_of_cfg(cfg)
    D = L.load_src(src)
    S = L.parse_src(src)
    n, V = S["n"], L.src_V(S)
    sp = L.space_symbol(S)
    model = L.Model(cfg)
    pe, pl = L.load_params(run, te), L.load_params(run, tl)
    variants = {"early": pe, "late": pl,
                "vec_late": make(pl, pe), "vec_early": make(pe, pl),
                "vec_late_nm": make(pl, pe, norm_match=True), "vec_early_nm": make(pe, pl, norm_match=True),
                "vec_late_Aonly": make(pl, pe, ("A",)), "vec_late_Bonly": make(pl, pe, ("B",)), "vec_late_Eonly": make(pl, pe, ("E",)),
                "vec_late_Aonly_nm": make(pl, pe, ("A",), True)}
    out = dict(run=run, t_early=te, t_late=tl, variants={})
    for k, p in variants.items():
        m = L.metrics_of(p, model, D, n, V, with_gain=True)
        sp_ = spectra(p)
        r = dict(ce16=float(m["ce_pos"][-1]), ce_mean=float(np.mean(m["ce_pos"])),
                 reset_space=float(-m["reset_sum"][sp] / max(m["reset_cnt"][sp], 1)),
                 gain=[float(x) for x in m["gain"]], spectra={a: [float(x) for x in b] for a, b in sp_.items()},
                 norm={a: float(np.linalg.norm(b)) for a, b in sp_.items()})
        out["variants"][k] = r
        L.log(run, k, "ce16 %.3f reset %.3f" % (r["ce16"], r["reset_space"]), "gain", np.round(m["gain"], 3))
    os.makedirs(os.path.join(HERE, "data", "swap"), exist_ok=True)
    L.jdump(out, os.path.join(HERE, "data", "swap", run + ".json"))


if __name__ == "__main__":
    main()
