"""Direction vectors for the live views of report2 (structure report) -> report2/data/live.json.

For the main chain (txt_mps_chi64_lr0.003_ce):
  dirs.trained.{in,out}[k]  top-12 in-state / out-state Tucker vectors of A (trained gauge), signed so the mean activation over
                            val states (t >= 8) is positive -- exactly as the direction cards in chain_params.json.
  dirs.minnorm.{in,out}[k]  the same for the min-norm core, expressed as functionals on *trained* states: the min-norm state is
                            h_mn = normalise(h S) (S = state gauge, h0_mn = h0 S), so h_mn . u = (h . S u) / ||h S||.
                            We store w = S u; the page divides by ||h S|| using the stored S.
  pca                       mean + top-3 components of trained-gauge states used for chain_behaviour.json's atlas (pc_trained),
                            recomputed on the same 4000 sampled states, signs matched to the atlas.
  fixture                   ids -> Python projections (f64 from the f32 weights) for report2/check_live.js.

  state_pca                 top-10 principal directions of trained-gauge states exactly as interp_chain.py's direction cards
                            ("trained/state PCA/k": eigenvectors of the state covariance over the 20000 eval windows, t >= 8,
                            sign = positive skew; projection = h . w, uncentred) with activation mean / q01 / q99.

Usage: python report2/export_dirs.py               (single-threaded CPU; ~ a few minutes)
       python report2/export_dirs.py --state-pca   (only add/refresh state_pca in the existing live.json)
"""
import json
import os
import sys

for _k, _v in dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
    os.environ.setdefault(_k, _v)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

import structure_chain_params as CP  # noqa: E402
import data as D  # noqa: E402

OUT = os.path.join(HERE, "data", "live.json")
N_DIRS = 12


def sig(x, n=6):
    if isinstance(x, dict):
        return {k: sig(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sig(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return sig(x.tolist(), n)
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


def transfer_all(p):
    L = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
    return np.einsum("xj,ijk->xik", L, p["A"])


def solve_gauge(pc, q, xs=(3, 45, 41, 60, 55)):
    """State gauge S with h0_q = h0 S, B_q = S^-1 B_c and M_x^q = S^-1 M_x S (M_x = sum_j leaf_j(x) A[:, j, :]), by least squares.
    This holds for the linear and for the affine input-leg gauge (e -> e T + c), which only re-mixes the leg index."""
    chi = pc["A"].shape[0]
    I = np.eye(chi)
    Mp, Mq = transfer_all(pc), transfer_all(q)
    # vec(S) row-major: (S X)_{ab} = sum_c S_ac X_cb ; (X S)_{ab} = sum_c X_ac S_cb
    rows = [np.kron(I, q["B"].T)] + [np.kron(I, Mq[x].T) - np.kron(Mp[x], I) for x in xs] + [np.kron(pc["h0"][None, :], I)]
    rhs = [pc["B"].ravel()] + [np.zeros(chi * chi)] * len(xs) + [q["h0"]]
    s, *_ = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)
    return s.reshape(chi, chi)


def gauge_errors(pc, q, S):
    Si = np.linalg.inv(S)
    Mp, Mq = transfer_all(pc), transfer_all(q)
    return {"M_x (all bytes)": float(np.abs(np.einsum("ai,xij,jb->xab", Si, Mp, S) - Mq).max() / np.abs(Mq).max()),
            "h0": float(np.abs(pc["h0"] @ S - q["h0"]).max() / np.abs(q["h0"]).max()),
            "B": float(np.abs(Si @ pc["B"] - q["B"]).max() / np.abs(q["B"]).max())}


def states_np(p, ids):
    """Normalised states after each byte (f64 numpy, independent of the JAX code)."""
    L = np.concatenate([np.ones((p["emb"].shape[0], 1)), p["emb"]], 1)
    h, out = p["h0"].copy(), []
    for x in ids:
        v = np.einsum("i,j,ijk->k", h, L[x], p["A"])
        h = v / np.linalg.norm(v)
        out.append(h)
    return np.array(out)


def main():
    run, p, _ = CP.load(CP.MAIN)
    q, _ = CP.min_norm(CP.MAIN, p)
    pc = CP.centre_B(p)
    S = solve_gauge(pc, q)
    gerr = gauge_errors(pc, q, S)
    print("gauge solve rel err", gerr, "S symmetric err", float(np.abs(S - S.T).max() / np.abs(S).max()), flush=True)
    assert max(gerr.values()) < 1e-5, gerr

    X, Y, pos, val = CP.eval_windows(run["task"])
    _, H = CP.forward(p, X, Y, states=True)
    _, Hq = CP.forward(q, X, Y, states=True)
    Hs, Hqs = H[:, CP.T_MIN:].reshape(-1, H.shape[-1]).astype(np.float64), Hq[:, CP.T_MIN:].reshape(-1, H.shape[-1]).astype(np.float64)
    # min-norm states are normalise(h S)
    HS = Hs @ S
    hn = np.linalg.norm(HS, axis=1)
    st_err = float(np.abs(HS / hn[:, None] - Hqs).max())
    print("h_mn = normalise(h S) max abs err", st_err, flush=True)

    cards = {(c["gauge"], c["mode"], c["k"]): c for c in json.load(open(os.path.join(HERE, "data", "chain_params.json")))
             ["models"][CP.MAIN]["cards"]}
    dirs, checks = {"trained": {}, "minnorm": {}}, []
    for g, par in (("trained", p), ("minnorm", q)):
        U, Sv, _ = CP.hosvd(par["A"])
        for mode in ("in", "out"):
            lst = []
            for k in range(N_DIRS):
                u = U[mode][:, k].copy()
                a = (Hs if g == "trained" else Hqs) @ u
                if a.mean() < 0:
                    u, a = -u, -a
                w = u if g == "trained" else S @ u
                a2 = (Hs @ w) / (1.0 if g == "trained" else hn)
                c = cards.get((g, mode, k))
                checks.append(dict(g=g, mode=mode, k=k, act_mean=float(a.mean()), card_act_mean=c and c["act_mean"],
                                   act_std=float(a.std()), functional_err=float(np.abs(a2 - a).max())))
                lst.append({"k": k, "sv": float(Sv[mode][k]), "w": w, "act_mean": float(a.mean()), "act_std": float(a.std()),
                            "q01": float(np.quantile(a, 0.01)), "q99": float(np.quantile(a, 0.99))})
            dirs[g][mode] = lst
    worst = max(abs(c["act_mean"] - c["card_act_mean"]) / (abs(c["card_act_mean"]) + 1e-3) for c in checks if c["card_act_mean"] is not None)
    print("act_mean vs cards worst rel diff", worst, "functional err", max(c["functional_err"] for c in checks), flush=True)

    # ---- atlas PCA (same sampling as structure_chain_behaviour.atlas); importing it switches JAX to x64, so do it last
    import structure_chain_behaviour as CB
    Tx = CB.Text()
    ch = CB.Chain(p)
    rng = np.random.default_rng(31)
    vv = Tx.arrs["val"]
    n_pts, n = 4000, 16
    apos = np.sort(rng.choice(np.arange(n + 24, len(vv) - 1), n_pts, replace=False))
    Xa, _ = D.text_windows(vv, apos, n)
    tpos = rng.integers(8, n, n_pts)
    Ha, _, _ = ch.run(Xa)
    h = Ha[np.arange(n_pts), tpos]
    mu = h.mean(0)
    _, sv, Vt = np.linalg.svd(h - mu, full_matrices=False)
    comps = Vt[:3].copy()
    beh = json.load(open(os.path.join(HERE, "data", "chain_behaviour.json")))
    ref = np.array(beh["atlas"]["points"]["pc_trained"])
    Z = (h - mu) @ comps.T
    for j in range(3):
        if np.dot(Z[:, j], ref[:, j]) < 0:
            comps[j] *= -1
            Z[:, j] *= -1
    pca_err = float(np.abs(Z - ref).max())
    print("atlas pc_trained reproduction max abs err", pca_err, "(atlas rounded to 4 s.f.)", flush=True)

    # ---- fixture for the JS check
    voc = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
    idx = {c: i for i, c in enumerate(voc)}
    txt = "Once upon a time, there was a little girl named Lily. She liked to play outside."
    fx_ids = [[idx.get(ch_, 1) for ch_ in txt[-64:]], [int(x) for x in vv[apos[0] - 40:apos[0] + 1]], [int(x) for x in vv[apos[7]:apos[7] + 12]]]
    fix = {"ids": fx_ids, "text0": txt[-64:], "proj": [], "pca": []}
    for ids in fx_ids:
        Hf = states_np(p, ids)
        HSf = Hf @ S
        nrm = np.linalg.norm(HSf, axis=1)
        pr = {}
        for g in dirs:
            for mode in dirs[g]:
                W = np.array([d["w"] for d in dirs[g][mode]]).T
                pr[f"{g}_{mode}"] = (Hf @ W) / (1.0 if g == "trained" else nrm[:, None])
        fix["proj"].append(pr)
        fix["pca"].append((Hf - mu) @ comps.T)

    out = {"_meta": {"run": CP.MAIN, "chi": int(p["A"].shape[0]), "n_dirs": N_DIRS, "positions": "val states t>=8, 20000 windows",
                     "minnorm": "min-norm gauge as in chain_params.json (state S + affine input leg)", "minnorm_functional": "h_mn . u = (h . w) / ||h S||, w = S u, h = trained normalised state",
                     "gauges": {"trained": "trained gauge", "minnorm": "min-norm gauge"},
                     "checks": {"gauge_solve_rel_err": gerr, "minnorm_state_err": st_err, "act_mean_vs_cards_rel": worst,
                                "functional_err": max(c["functional_err"] for c in checks), "atlas_pca_err": pca_err}},
           "S": S, "dirs": dirs, "pca": {"mean": mu, "comps": comps, "explained": (sv ** 2 / np.sum(sv ** 2))[:3]},
           "fixture": fix}
    json.dump(sig(out), open(OUT, "w"), separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


def state_pca(n=10):
    """Add live["state_pca"]: the interp_chain.py state-PCA directions (same windows, same sign rule)."""
    import structure_chain_behaviour as CB
    live = json.load(open(OUT))
    run, p, _ = CP.load(CP.MAIN)
    X, _ = run["task"]["evset"]("val", CP.N_EVAL)
    ch = CB.Chain({k: np.asarray(p[k], np.float64) for k in ("emb", "A", "h0", "B")})
    H = ch.run(X)[0][:, CP.T_MIN:]
    flat = H.reshape(-1, H.shape[-1])
    w, V = np.linalg.eigh(np.cov(flat.T))
    w, V = w[::-1], V[:, ::-1]
    out = []
    for k in range(n):
        u = V[:, k].copy()
        a = flat @ u
        if np.mean((a - a.mean()) ** 3) < 0:
            u, a = -u, -a
        out.append({"k": k, "w": u, "var_frac": float(w[k] / w.sum()), "act_mean": float(a.mean()), "act_std": float(a.std()),
                    "q01": float(np.quantile(a, 0.01)), "q99": float(np.quantile(a, 0.99))})
    live["state_pca"] = sig(out)
    live["_meta"]["state_pca"] = "trained-gauge state PCA as interp_chain.py ('trained/state PCA/k'); projection h . w (uncentred)"
    json.dump(live, open(OUT, "w"), separators=(",", ":"))
    print("state_pca var_frac", [round(o["var_frac"], 4) for o in out], "->", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    state_pca() if "--state-pca" in sys.argv else main()
