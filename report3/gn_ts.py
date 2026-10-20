"""Item 5: damped Gauss-Newton (natural gradient) on the TinyStories tied MPS LM (chi 64, 138k params) from a checkpoint of
results/r3_a2_chi64_eps0.1_lr0.02, Hessian-free CG on exact GN-vector products J^T F J v (softmax Fisher, every-position
CE), a FRESH batch of train windows every step, Levenberg-Marquardt damping (accept/reject on a separate fresh batch).
Metrics with report3/slow.py's Evaluator (held-out val bpb, reset, gain4, prime) + QR-Lyapunov memory length l = 1/g.

python report3/gn_ts.py run <ckpt_step> <n_steps> <batch> <cg_iters> [tag]   (GPU: JAX_PLATFORMS=cuda under flock)
python report3/gn_ts.py test                                              (CPU smoke test, tiny batch)
"""
import json
import os
import sys
import time

if os.environ.get("JAX_PLATFORMS", "cpu") == "cpu":
    for k, v in dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                     XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").items():
        os.environ[k] = v
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {int(os.environ.get("MINIMAL_CORE", "25"))})
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import models as M  # noqa: E402
import data as D  # noqa: E402
import slow as SL  # noqa: E402

RUN = "r3_a2_chi64_eps0.1_lr0.02"
FIXED_LAM = float(os.environ["GN_FIXED_LAM"]) if os.environ.get("GN_FIXED_LAM") else None
OUTD = os.path.join(HERE, "data", "_gn_ts")
os.makedirs(OUTD, exist_ok=True)
KEYS = ("A", "B", "emb", "h0")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tree_dot(a, b):
    return sum(jnp.vdot(a[k], b[k]) for k in KEYS)


def tree_axpy(alpha, x, y):
    return {k: alpha * x[k] + y[k] for k in KEYS}


def make_ops():
    def loss(p, X):  # X [N, 17]: mean CE over all 16 positions (the run's objective)
        z = M.mpslm_apply(p, X[:, :16])
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z, -1), X[:, 1:, None], -1))

    def gnvp(p, X, v):
        f = lambda q: M.mpslm_apply(q, X[:, :16])
        z, jv = jax.jvp(f, (p,), (v,))
        pr = jax.nn.softmax(z, -1)
        u = (pr * jv - pr * jnp.sum(pr * jv, -1, keepdims=True)) / (z.shape[0] * z.shape[1])
        _, vjp = jax.vjp(f, p)
        return vjp(u)[0]
    CH = int(os.environ.get("GN_CHUNK", "16384"))
    lj, gj, vj = jax.jit(loss), jax.jit(jax.grad(loss)), jax.jit(gnvp)

    def chunks(X):
        return [X[i:i + CH] for i in range(0, X.shape[0], CH)]

    def loss_c(p, X):  # equal-size chunks: the mean of chunk means is the batch mean
        cs = chunks(X)
        return sum(lj(p, c) for c in cs) / len(cs)

    def grad_c(p, X):
        cs = chunks(X)
        out = None
        for c in cs:
            g = gj(p, c)
            out = g if out is None else {k: out[k] + g[k] for k in KEYS}
        return {k: v / len(cs) for k, v in out.items()}

    def gnvp_c(p, X, v):
        cs = chunks(X)
        out = None
        for c in cs:
            g = vj(p, c, v)
            out = g if out is None else {k: out[k] + g[k] for k in KEYS}
        return {k: w / len(cs) for k, w in out.items()}
    return loss_c, grad_c, gnvp_c


def cg(Av, b, iters, lam):
    x = {k: jnp.zeros_like(v) for k, v in b.items()}
    r = b
    pdir = r
    rs = tree_dot(r, r)
    b2 = rs
    for _ in range(iters):
        Ap = tree_axpy(lam, pdir, Av(pdir))
        a = rs / tree_dot(pdir, Ap)
        x = tree_axpy(a, pdir, x)
        r = tree_axpy(-a, Ap, r)
        rs2 = tree_dot(r, r)
        pdir = tree_axpy(rs2 / rs, pdir, r)
        rs = rs2
    return x, float(jnp.sqrt(rs / b2))


def memory_length(p, seq):
    A, emb = np.asarray(p["A"], np.float64), np.asarray(p["emb"], np.float64)
    L = np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    Ms = np.einsum("xj,ijk->xik", L, A)
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((Ms.shape[1], 2)))[0]
    acc = np.zeros(2)
    for x in seq[:200]:
        Q, _ = np.linalg.qr(Ms[x].T @ Q)
    for x in seq[200:]:
        Q, R = np.linalg.qr(Ms[x].T @ Q)
        acc += np.log(np.abs(np.diag(R)) + 1e-300)
    ly = acc / (len(seq) - 200)
    return float(1.0 / (ly[0] - ly[1]))


def run(ckpt, n_steps, batch, cg_iters, tag=None, eta=1.0, lam_rel=1.0, eval_every=10, test=False):
    tag = tag or f"gn_ts_{ckpt}_b{batch}_cg{cg_iters}"
    fn = os.path.join(OUTD, tag + ".json")
    p = SL.load_params(RUN, ckpt)
    if test:
        p = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), p)
    arrs, meta = D.load_text()
    train = arrs["train"]
    seq = arrs["val"][100000:100000 + (1200 if test else 8200)].astype(np.int64)
    S = SL.sets()
    if test:
        S = {**S, "VX": S["VX"][:400], "VY": S["VY"][:400]}
    ev = SL.Evaluator(S, bs=400 if test else 2000)
    zj = jax.jit(lambda q, x: M.mpslm_apply(q, x))
    loss, gL, gnvp = make_ops()
    rng = np.random.default_rng(1234)
    draw = lambda: jnp.asarray(np.stack([train[i:i + 17] for i in rng.integers(0, len(train) - 17, batch)]).astype(np.int32))
    X = draw()
    v_ = jax.tree_util.tree_map(lambda a: jnp.asarray(rng.choice([-1.0, 1.0], size=a.shape), a.dtype), p)
    tr = float(tree_dot(v_, gnvp(p, X, v_))) / sum(a.size for a in jax.tree_util.tree_leaves(p))
    lam = lam_rel * tr if FIXED_LAM is None else FIXED_LAM * tr
    lam_floor = 1e-3 * tr
    rec = dict(cfg=dict(ckpt=ckpt, batch=batch, cg_iters=cg_iters, eta=eta, lam_rel=lam_rel, trace_over_P=tr), steps=[])

    def evaluate(s):
        m = ev.metrics(lambda Xe: zj(p, jnp.asarray(Xe)))
        row = dict(step=s, bpb=m["bpb"], reset=m["reset"], gain4=m["gain4"], prime=m["prime"], ell=memory_length(p, seq), lam=lam)
        rec["steps"].append(row)
        log(tag, row)
        json.dump(rec, open(fn, "w"))
    evaluate(0)
    lam_cap = 1e3 * tr
    rec["accept"] = []
    for s in range(1, n_steps + 1):
        X = draw()
        g = gL(p, X)
        Xc = draw()  # independent batch: actual reduction measured off the step batch (guards against fitting it)
        x, res = cg(lambda v: gnvp(p, X, v), g, cg_iters, lam)
        dx = {k: -eta * x[k] for k in KEYS}
        pred = -(float(tree_dot(g, dx)) + 0.5 * float(tree_dot(dx, gnvp(p, X, dx))))  # GN-model predicted reduction
        pn = tree_axpy(1.0, dx, p)
        actual = float(loss(p, Xc) - loss(pn, Xc))
        rho = actual / pred if pred > 0 else -1.0
        if FIXED_LAM is not None:  # fixed damping, every step taken (comparison with the minimal-model finite-batch test)
            p = pn
        else:
            if np.isfinite(rho) and rho > 0:
                p = pn
            # Levenberg-Marquardt on the ratio, bounded: no runaway damping
            lam = min(lam * 2.0, lam_cap) if rho < 0.25 else (max(lam / 1.5, lam_floor) if rho > 0.75 else lam)
        rec["accept"].append(dict(step=s, rho=float(rho), pred=pred, actual=actual, lam=lam, cg_res=res))
        if s % eval_every == 0 or s == n_steps:
            evaluate(s)
    return fn


if __name__ == "__main__":
    if sys.argv[1] == "test":
        run(31800, 2, 64, 3, tag="gn_ts_test", eval_every=1, test=True)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)


def gd_reference():
    import glob
    met = {}
    for f in glob.glob(os.path.join(HERE, "data", "_dyn", "slow", "real", f"{RUN}.part*.json")):
        met.update(json.load(open(f)))
    st = np.array(sorted(int(k) for k in met))
    ly = {x["step"]: 1 / x["g"] for x in json.load(open(os.path.join(HERE, "data", "_dyn", "slow", "lyap", f"{RUN}.json")))}
    out = {k: np.array([met[str(s)][k] for s in st]) for k in ("bpb", "reset", "gain4", "prime")}
    out["steps"] = st
    ls = np.array(sorted(ly)); out["ell_steps"] = ls; out["ell"] = np.array([ly[s] for s in ls])
    return out


def analyse():
    ref = gd_reference()
    res = {}
    for tagx in ("gn_ts_31800_v2", "gn_ts_100700_v2", "gn_ts_31800_b16384_cg40", "gn_ts_31800_fixed1e-2_b65536", "gn_ts_31800_fixed1e-4_b65536", "gn_ts_31800_fixed1e-2_b131072", "gn_ts_100700_fixed1e-2_b65536"):
        fn = os.path.join(OUTD, tagx + ".json")
        if not os.path.exists(fn):
            continue
        d = json.load(open(fn))
        ck = d["cfg"]["ckpt"]
        rows = d["steps"]
        first, last = rows[0], rows[-1]
        # GD-equivalent step: the GD checkpoint step at which each metric first reaches the GN end value
        eq = {}
        for k in ("bpb", "gain4", "prime", "reset"):
            y = ref[k]; st = ref["steps"]
            better = (y <= last[k]) if k == "bpb" else (y >= last[k])
            idx = np.where(better & (st >= ck))[0]
            eq[k] = int(st[idx[0]]) if len(idx) else f"> {int(st[-1])} (not reached by GD)"
        y = ref["ell"]; st = ref["ell_steps"]; idx = np.where((y >= last["ell"]) & (st >= ck))[0]
        eq["ell"] = int(st[idx[0]]) if len(idx) else f"> {int(st[-1])}"
        acc = d.get("accept", [])
        res[tagx] = dict(ckpt=ck, batch=d["cfg"]["batch"], gn_start=first, gn_end=last, gd_equivalent_step_for_gn_end_value=eq, n_gn_steps=last["step"],
                            n_accepted=int(sum(1 for a in acc if a["rho"] > 0)), median_rho=float(np.median([a["rho"] for a in acc])) if acc else None,
                            median_lam_over_trace=float(np.median([a["lam"] for a in acc]) / d["cfg"]["trace_over_P"]) if acc else None,
                            gd_at_400k={k: float(ref[k][-1]) for k in ("bpb", "gain4", "prime", "reset")},
                            trajectory=rows)
        log(tagx, json.dumps({k: v for k, v in res[tagx].items() if k != "trajectory"}, default=str))
    sys.path.insert(0, HERE)
    import minimal as MNL
    MNL.save("item5_tinystories_gauss_newton", res)
    return res


if __name__ == "__main__" and sys.argv[1] == "analyse":
    analyse()
