"""The 'slow' regime (report 3): is late training (space reset, previous-word use, name priming; t50 30-200k) a kernel /
linearised regime?  Hypothesis 1 of the slow-regime theory programme.

python report3/slow.py prep                         CPU: context sets -> _dyn/slow/sets.npz
python report3/slow.py kernel RUN STEP [STEP ...]   GPU: Gauss-Newton / NTK on the kernel context set -> _dyn/slow/K/<run>_<step>.npz
python report3/slow.py traj RUN MODE T0 TEND [--budget S] [--seed K]
                                                    GPU: train from checkpoint T0 to TEND, evaluating at the run's checkpoints;
                                                    MODE = lin (first-order Taylor model at T0, log-softmax on top),
                                                           nl (the real nonlinear model; same SGD batches as the run: replay check),
                                                           fresh (nonlinear, different batches: SGD-noise floor).
                                                    Resumable; stops after --budget seconds (default 1100) -> _dyn/slow/traj/
python report3/slow.py real RUN [STEP ...]          GPU: the same metrics on the run's own checkpoints -> _dyn/slow/real/<run>.npz
python report3/slow.py lyap [RUN ...]               CPU: Lyapunov gap g(t) at every checkpoint (T2) -> _dyn/slow/lyap/
python report3/slow.py t1 RUN                       CPU/GPU: gate law G_d(t) by distance (T1) -> _dyn/slow/t1/
python report3/slow.py m2 RUN                       CPU: annealed contraction + gate split by h / log-norm channel (M2) -> _dyn/slow/m2/
python report3/slow.py gaugebasis RUN STEP          CPU: exact gauge-orbit tangent basis (3072 dims) for lanczos
python report3/slow.py lanczos RUN STEP [N]         GPU: Lanczos on the full-objective Gauss-Newton matrix, gauge projected out (T3)
python report3/slow.py hess RUN STEP [STEP ...]     GPU: power iteration, full-objective Hessian and GN lambda_max
python report3/slow.py gauge RUN S0 S1              CPU: share of theta(S1) - theta(S0) on the gauge tangent (T4)
python report3/slow.py traj ... --lr LR --save NAME --evals a,b,.. --freeze A,emb --until STEP --tag X
                                                    (lr-scaling replays M1; nudge / clamp runs M3; checkpoints saved to results/NAME)
python report3/slow.py analyse                      CPU -> report3/data/slow.json (eigendecompositions cached in _dyn/slow/E/, modes in _dyn/slow/modes/)
GPU jobs were run through report3/slow_queue.py (flock /tmp/r3_gpu.lock; SLOW_NOLOCK=1 for short jobs as allowed by the coordinator).

DEFINITIONS
Model: uniform MPS byte LM (models.mpslm_apply); theta = (A, B, emb, h0), 138,071 parameters; loss = mean CE over all 16 positions of
512 random 16-byte train windows; plain SGD lr 0.02 (cfg opt 'gd': no momentum / clip / schedule).
SGD batch replay: train.py draws kinit, kdata = split(PRNGKey(seed)); every 50-step chunk splits kdata -> (kdata, kk) and step i of
the chunk uses split(kk, 50)[i] in sample(): randint(key, (512,), 16, len(train)). Replaying these keys from checkpoint T0 gives the
run's own batches ('lin' and 'nl' modes); 'fresh' folds a seed into kk.
Kernel context set (rows = (16-byte window, position); the model's logits z at that position):
  G  1000 generic val contexts (random subset of report3/nonlocal.py's 5,000 contexts; last position),
  P  300 name-copy contexts (nonlocal 'PX': last byte a word-initial capital whose letter also began a word >= 4 bytes earlier) and
     the same 300 with the earlier capital replaced ('PXb'),
  S  200 cross-space pairs from the reset measurement (dyn_measure memory pairs: one letter changed at j; the row is the position
     of the first space after j, i.e. the state that has just consumed the space; original and modified window).
Gauss-Newton (Fisher) metric: per row, H = diag(p) - p p^T = U S U^T; the M = 10 leading eigen-directions are kept (captured share of
tr H is recorded); whitened Jacobian rows Jhat = S^1/2 U^T dz/dtheta. Kernel Khat = Jhat Jhat^T. 'own' = metric of the same
checkpoint (the operator that governs the dynamics there); 'ref' = one fixed metric (eps 0.1 run at ~120k) for every checkpoint and
run (pure Jacobian drift, comparable across runs). On the generic block, the eigenvalues mu of Khat_GG / N_G are those of the sample
Gauss-Newton matrix (1/N) sum_c J_c^T H_c J_c; linearised dynamics relax mode i on the time scale tau_i = 1 / (lr mu_i) steps.
Trajectory metrics (same definitions as dyn_measure / nonlocal.py / copymech, smaller sets):
  bpb    val bits/byte at positions 8..15 of dyn_measure's 8,000 val windows,
  reset  log(f_letter / f_space): per-step shrink factor of the centred-logit difference after a one-letter change (dyn pairs),
  gain4  non-local gain: bits(mixture of the model over the 16 matched windows sharing the last 4 bytes) - bits(model), on G,
  prime  name-priming cost: bits(true next byte | earlier capital replaced) - bits(| original), 2,000 nonlocal 'P' contexts,
  plus the log-probabilities on the kernel context set (for function-space distances).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(HERE, "data", "_dyn", "slow")
NLCACHE = os.path.join(HERE, "data", "_dyn", "nonlocal")
OUT = os.path.join(HERE, "data", "slow.json")
LN2 = np.log(2.0)
NG, NP, NS, MDIR = 1000, 300, 200, 10
LR, BATCH, CH = 0.02, 512, 50
RUNS = {e: f"r3_a2_chi64_eps{e}_lr0.02" for e in ("0.1", "0.03", "0.01")}
REF_RUN, REF_STEP = RUNS["0.1"], 119250


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ckpt_steps(run):
    d = os.path.join(RESULTS, run)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def nearest_ckpt(run, t):
    st = np.array(ckpt_steps(run))
    return int(st[np.argmin(np.abs(np.log(np.maximum(st, 1)) - np.log(t)))])


# ============================================================================ prep (CPU)
def prep():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import structure_chain_behaviour as SB
    import data as D
    os.makedirs(CACHE, exist_ok=True)
    Tx = SB.Text()
    S = dict(np.load(os.path.join(NLCACHE, "sets.npz")))
    rng = np.random.default_rng(0)
    gi = np.sort(rng.choice(len(S["X"]), NG, replace=False))
    pi = np.sort(rng.choice(len(S["PX"]), NP, replace=False))
    Xo, Xm, J, _ = SB.memory_pairs(Tx, n_win=2000)  # = dyn_measure's reset pairs
    sp = Tx.ids[" "]
    cand = []
    for b in range(len(J)):
        s = [t for t in range(J[b] + 1, 16) if Xo[b, t] == sp]
        if s:
            cand.append((b, s[0]))
    sel = rng.choice(len(cand), NS, replace=False)
    sb = np.array([cand[i][0] for i in sel])
    spos = np.array([cand[i][1] for i in sel])
    KX = np.concatenate([S["X"][gi], S["PX"][pi], S["PXb"][pi], Xo[sb], Xm[sb]]).astype(np.int32)
    Kpos = np.concatenate([np.full(NG + 2 * NP, 15), spos, spos]).astype(np.int32)
    Ky = np.concatenate([S["Y"][gi], S["PY"][pi], S["PY"][pi], Xo[sb, spos + 1] if False else np.full(2 * NS, -1)])
    # (the byte after the space is the target for S rows when it exists inside the window)
    tgtS = np.array([Xo[b, s + 1] if s + 1 < 16 else -1 for b, s in zip(sb, spos)])
    Ky[NG + 2 * NP:] = np.concatenate([tgtS, tgtS])
    val = Tx.arrs["val"]
    pos = D.text_eval_positions(val, 16, 8000, seed=1)  # = dyn_measure val windows
    VX, VY = D.text_windows(val, pos, 16)
    cls_names = np.array(["letter", "other", "space", "comma", "quote", "sentence", "newline"])
    cls_id = np.array([list(cls_names).index(c) for c in Tx.cls])
    # T1 previous-word pair set: one letter changed at j, a space between j and the prediction point (cross-word memory)
    Xo8, Xm8, J8, pos8 = SB.memory_pairs(Tx, n_win=12000, seed=31)
    cross = np.array([(Xo8[b, J8[b] + 1:] == sp).any() for b in range(len(J8))])
    np.savez(os.path.join(CACHE, "pw_sets.npz"), X=Xo8[cross], Xb=Xm8[cross], J=J8[cross], Y=val[pos8[cross]].astype(np.int32))
    np.savez(os.path.join(CACHE, "sets.npz"), gi=gi, pi=pi, KX=KX, Kpos=Kpos, Ky=Ky.astype(np.int32),
             VX=VX.astype(np.int32), VY=VY.astype(np.int32), Xo=Xo.astype(np.int32), Xm=Xm.astype(np.int32), J=J,
             GW4=S["W_4"][gi].astype(np.int32), GX=S["X"][gi].astype(np.int32), GY=S["Y"][gi].astype(np.int32),
             PX=S["PX"].astype(np.int32), PXb=S["PXb"].astype(np.int32), PY=S["PY"].astype(np.int32),
             cls_id=cls_id, cls_names=cls_names, vocab=np.array(Tx.vocab, dtype=object), sb=sb, spos=spos)
    log("prep done", KX.shape, "S candidates", len(cand))


# ============================================================================ GPU helpers
def gpu_env():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)


def load_params(run, step):
    import jax.numpy as jnp
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
    return {k: jnp.asarray(z[str(i)], jnp.float32) for i, k in enumerate(("A", "B", "emb", "h0"))}


def sets():
    return dict(np.load(os.path.join(CACHE, "sets.npz"), allow_pickle=True))


class Evaluator:
    """All trajectory metrics from a logits function zf(X) -> [B, 16, V] (jitted, called on fixed-size batches)."""

    def __init__(self, S, bs=2000):
        self.S, self.bs = S, bs

    def run(self, zf, X):
        out = []
        for i in range(0, len(X), self.bs):
            xb = X[i:i + self.bs]
            n = len(xb)
            if n < self.bs:
                xb = np.concatenate([xb, np.repeat(xb[:1], self.bs - n, 0)])
            out.append(np.asarray(zf(xb))[:n])
        return np.concatenate(out)

    @staticmethod
    def lsm(Z):
        Z = Z - Z.max(-1, keepdims=True)
        return Z - np.log(np.exp(Z).sum(-1, keepdims=True))

    def metrics(self, zf):
        S = self.S
        m = {}
        Z = self.run(zf, S["VX"])
        nxt = np.concatenate([S["VX"][:, 1:], S["VY"][:, None]], 1)[:, 8:]
        lp = self.lsm(Z[:, 8:].astype(np.float64))
        m["bpb"] = float(-np.take_along_axis(lp, nxt[..., None], -1).mean() / LN2)
        # reset
        Zo, Zm = self.run(zf, S["Xo"]).astype(np.float64), self.run(zf, S["Xm"]).astype(np.float64)
        Zo -= Zo.mean(-1, keepdims=True)
        Zm -= Zm.mean(-1, keepdims=True)
        l2 = np.linalg.norm(Zo - Zm, axis=-1)
        lr = np.log(l2[:, 1:] + 1e-12) - np.log(l2[:, :-1] + 1e-12)  # step consuming byte at position t (t=1..15)
        J = S["J"]
        tt = np.arange(1, 16)[None, :]
        ok = tt > J[:, None]
        cls = S["cls_id"][S["Xo"][:, 1:]]
        fac = {}
        for ci, c in enumerate(S["cls_names"]):
            mk = ok & (cls == ci)
            fac[str(c)] = float(lr[mk].mean()) if mk.sum() >= 20 else np.nan
        m["logf"] = fac
        m["reset"] = fac["letter"] - fac["space"]
        m["reset_newline"] = fac["letter"] - fac["newline"]
        # non-local gain (k = 4, mixture) on G
        G, W4 = S["GX"], S["GW4"]
        lpf = self.lsm(self.run(zf, G)[:, -1].astype(np.float64))
        R = W4.shape[1]
        lpw = self.lsm(self.run(zf, W4.reshape(-1, 16))[:, -1].astype(np.float64)).reshape(len(G), R, -1)
        mx = lpw.max(1, keepdims=True)
        mix = (mx[:, 0] + np.log(np.exp(lpw - mx).mean(1)))
        ar = np.arange(len(G))
        bf, bm = -lpf[ar, S["GY"]] / LN2, -mix[ar, S["GY"]] / LN2
        m["gain4"] = float((bm - bf).mean())
        m["bits_G"] = float(bf.mean())
        m["gain4_ctx"] = (bm - bf).astype(np.float32)
        # name priming
        ar = np.arange(len(S["PY"]))
        lo = self.lsm(self.run(zf, S["PX"])[:, -1].astype(np.float64))
        lb = self.lsm(self.run(zf, S["PXb"])[:, -1].astype(np.float64))
        m["prime"] = float(((lo[ar, S["PY"]] - lb[ar, S["PY"]]) / LN2).mean())
        # kernel-set log-probs
        ZK = self.run(zf, S["KX"])
        m["lpK"] = self.lsm(ZK[np.arange(len(ZK)), S["Kpos"]].astype(np.float64)).astype(np.float32)
        return m


def flat_metrics(ms):
    """list of metric dicts -> dict of arrays."""
    out = {}
    for k in ms[0]:
        if k == "logf":
            for c in ms[0][k]:
                out[f"logf_{c}"] = np.array([m[k][c] for m in ms])
        else:
            out[k] = np.array([m[k] for m in ms])
    return out


# ============================================================================ kernel (GPU)
def kernel(run, steps, ref=False):
    gpu_env()
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import models as M
    S = sets()
    KX, Kpos = jnp.asarray(S["KX"]), jnp.asarray(S["Kpos"])
    NK = len(KX)
    od = os.path.join(CACHE, "K")
    os.makedirs(od, exist_ok=True)

    def zrow(p, x, pos):
        return M.mpslm_apply(p, x[None])[0, pos]

    @jax.jit
    def metric(p):
        Z = M.mpslm_apply(p, KX)[jnp.arange(NK), Kpos]
        P = jax.nn.softmax(Z.astype(jnp.float64) if False else Z, -1)
        H = jax.vmap(jnp.diag)(P) - P[:, :, None] * P[:, None, :]
        s, U = jnp.linalg.eigh(H)
        s, U = s[:, ::-1][:, :MDIR], U[:, :, ::-1][:, :, :MDIR]
        tr = jnp.trace(H, axis1=1, axis2=2)
        return jnp.clip(s, 0, None), U, tr, Z

    def rows_fn(p, unrav):
        def one(q0, x, pos, C):  # C [MDIR, V] cotangents -> [MDIR, P]
            _, vjp = jax.vjp(lambda q: zrow(unrav(q), x, pos), q0)
            return jax.vmap(lambda c: vjp(c)[0])(C)
        return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))

    ref_metric = None
    if not ref:
        rf = os.path.join(od, f"refmetric.npz")
        if not os.path.exists(rf):
            s, U, tr, _ = metric(load_params(REF_RUN, REF_STEP))
            np.savez(rf, s=np.asarray(s), U=np.asarray(U), tr=np.asarray(tr))
        ref_metric = dict(np.load(rf))
    CB = 100  # contexts per Jacobian block
    for st in steps:
        fn = os.path.join(od, f"{run}_{st}.npz")
        if os.path.exists(fn):
            log("exists", fn)
            continue
        t0 = time.time()
        p = load_params(run, st)
        flat, unrav = ravel_pytree(p)
        P = flat.shape[0]
        s, U, tr, Z = metric(p)
        s, U = np.asarray(s), np.asarray(U)
        res = dict(step=st, s=s, U=U.astype(np.float32), tr=np.asarray(tr), Z=np.asarray(Z))
        rows = rows_fn(flat, unrav)
        for tag, (ss, UU) in (("own", (s, U)), ("ref", (ref_metric["s"], ref_metric["U"]))):
            C = (np.sqrt(ss)[:, None, :] * UU).transpose(0, 2, 1).astype(np.float32)  # [NK, MDIR, V]
            Jb = []
            for i in range(0, NK, CB):
                Jb.append(rows(flat, KX[i:i + CB], Kpos[i:i + CB], jnp.asarray(C[i:i + CB])).reshape(-1, P))
            # K in float64, blockwise
            K = np.zeros((NK * MDIR, NK * MDIR))
            nb = len(Jb)
            for a in range(nb):
                Ja = Jb[a].astype(jnp.float64)
                for b in range(a, nb):
                    blk = np.asarray(Ja @ Jb[b].astype(jnp.float64).T)
                    ra, rb = slice(a * CB * MDIR, (a + 1) * CB * MDIR), slice(b * CB * MDIR, (b + 1) * CB * MDIR)
                    K[ra, rb] = blk
                    K[rb, ra] = blk.T
            # parameter-block share of the kernel trace (A, B, emb, h0)
            sizes = [int(np.prod(p[k].shape)) for k in ("A", "B", "emb", "h0")]
            edges = np.cumsum([0] + sizes)
            res[f"blk_{tag}"] = np.array([[float(jnp.sum(Jb[a][:, edges[i]:edges[i + 1]] ** 2)) for i in range(4)] for a in range(nb)]).sum(0)
            res[f"K_{tag}"] = K.astype(np.float32) if tag == "ref" else K
            del Jb
        np.savez(fn, **res)
        log(run, st, f"kernel done {time.time() - t0:.0f}s", "trK own", float(np.trace(res["K_own"])), "ref", float(np.trace(res["K_ref"])))


# ============================================================================ trajectories (GPU)
def traj(run, mode, T0, TEND, budget=1100.0, seed=1, lr=LR, save=None, extra_evals=(), freeze=(), until=0, tagx=""):
    gpu_env()
    import jax
    import jax.numpy as jnp
    import models as M
    import data as D
    t_start = time.time()
    S = sets()
    ev = Evaluator(S)
    od = os.path.join(CACHE, "traj")
    os.makedirs(od, exist_ok=True)
    tag = f"{run}_{mode}{'' if mode != 'fresh' else seed}_{T0}_{TEND}" + ("" if lr == LR else f"_lr{lr:g}") + tagx
    fstate, fmet = os.path.join(od, tag + "_state.npz"), os.path.join(od, tag + "_met.json")
    cfg = json.load(open(os.path.join(RESULTS, run, "result.json")))["cfg"] if os.path.exists(os.path.join(RESULTS, run, "result.json")) \
        else json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))
    assert cfg["opt"] == "gd" and not cfg.get("clip") and cfg["batch"] == BATCH and abs(cfg["lr"] - LR) < 1e-12
    arrs, _ = D.load_text()
    tr = jnp.asarray(arrs["train"])
    n = 16
    offs = jnp.arange(-n, 0)
    V = 73

    def sample(key):
        pos = jax.random.randint(key, (BATCH,), n, tr.shape[0])
        return tr[pos[:, None] + offs].astype(jnp.int32), tr[pos].astype(jnp.int32)

    p0 = load_params(run, T0)

    def ce(Z, x, y):
        tgt = jnp.concatenate([x[:, 1:], y[:, None]], 1).reshape(-1)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z.reshape(-1, V), -1), tgt[:, None], 1))

    if mode == "lin":
        def zfun(d, x):
            z0, dz = jax.jvp(lambda q: M.mpslm_apply(q, x), (p0,), (d,))
            return z0 + dz
    else:
        def zfun(d, x):
            return M.mpslm_apply(jax.tree_util.tree_map(lambda a, b: a + b, p0, d), x)

    def loss(d, x, y):
        return ce(zfun(d, x), x, y)

    fmask = {k: (0.0 if k in freeze else 1.0) for k in ("A", "B", "emb", "h0")}

    @jax.jit
    def chunk(d, kk, frozen):
        def body(d, k):
            x, y = sample(k)
            l, g = jax.value_and_grad(loss)(d, x, y)
            g = {k_: g[k_] * jnp.where(frozen, fmask[k_], 1.0) for k_ in g}
            return jax.tree_util.tree_map(lambda a, b: a - lr * b, d, g), l
        return jax.lax.scan(body, d, jax.random.split(kk, CH))

    zj = jax.jit(zfun)
    # key replay: kdata after T0/50 chunk splits
    key = jax.random.PRNGKey(cfg["seed"])
    _, kdata = jax.random.split(key)
    evs = [s for s in ckpt_steps(run) if T0 < s <= TEND]
    # thin to ~16 log-spaced eval points (+ the end)
    if len(evs) > 16:
        lg = np.log(np.array(evs) - T0)
        pick = sorted({int(np.argmin(np.abs(lg - v))) for v in np.linspace(lg[0], lg[-1], 16)})
        evs = [evs[i] for i in pick]
    if save and T0 > 0 and extra_evals:
        evs = sorted({int(e) for e in extra_evals if T0 < e <= TEND} | {TEND})
        sd = os.path.join(RESULTS, save)
        os.makedirs(sd, exist_ok=True)
        json.dump({**cfg, "name": save, "note": f"slow.py from {run}@{T0} freeze={freeze} until={until}"}, open(os.path.join(sd, "run_cfg.json"), "w"))
        np.savez(os.path.join(sd, f"ckpt_{T0}.npz"), **{str(i): np.asarray(p0[k]) for i, k in enumerate(("A", "B", "emb", "h0"))})
    elif save:  # lr-scaling runs: ~80 log-spaced + every 20k steps + requested, all saved as checkpoints of a new run
        evs = sorted({int(round(x / CH)) * CH for x in np.geomspace(500, TEND, 80)} | set(range(20000, TEND + 1, 20000))
                     | {int(e) for e in extra_evals} | {TEND})
        sd = os.path.join(RESULTS, save)
        os.makedirs(sd, exist_ok=True)
        json.dump({**cfg, "lr": lr, "steps": TEND, "name": save, "note": f"slow.py replay of {run} batches/init at lr {lr}"},
                  open(os.path.join(sd, "run_cfg.json"), "w"))
        if not os.path.exists(os.path.join(sd, "ckpt_0.npz")):
            np.savez(os.path.join(sd, "ckpt_0.npz"), **{str(i): np.asarray(p0[k]) for i, k in enumerate(("A", "B", "emb", "h0"))})
    if os.path.exists(fstate):
        z = np.load(fstate)
        step = int(z["step"])
        d = {k: jnp.asarray(z[k]) for k in ("A", "B", "emb", "h0")}
        met = json.load(open(fmet))
    else:
        step = T0
        d = jax.tree_util.tree_map(jnp.zeros_like, p0)
        met = []
    if step >= TEND:
        log(tag, "already done")
        return True
    kd = kdata
    for _ in range(step // CH):
        kd, _ = jax.random.split(kd)
    losses = []
    while step < TEND:
        kd, kk = jax.random.split(kd)
        if mode == "fresh":
            kk = jax.random.fold_in(kk, 1000 + seed)
        d, ls = chunk(d, kk, jnp.asarray(step < until))
        step += CH
        losses.append(float(np.asarray(ls).mean()))
        if not np.isfinite(losses[-1]):
            log(tag, "non-finite loss at", step)
            break
        if step in evs:
            m = ev.metrics(lambda X: zj(d, jnp.asarray(X)))
            dn = float(np.sqrt(sum(float(jnp.sum(a ** 2)) for a in jax.tree_util.tree_leaves(d))))
            rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
            rec.update(step=step, dnorm=dn, train_loss=float(np.mean(losses[-CH:])))
            met.append(rec)
            log(tag, step, f"bpb {m['bpb']:.4f} reset {m['reset']:.3f} gain4 {m['gain4']:.3f} prime {m['prime']:.3f} |d| {dn:.3f}")
            np.savez(fstate, step=step, **{k: np.asarray(v) for k, v in d.items()})
            json.dump(met, open(fmet, "w"))
            if save:
                np.savez(os.path.join(RESULTS, save, f"ckpt_{step}.npz"),
                         **{str(i): np.asarray(p0[k] + d[k]) for i, k in enumerate(("A", "B", "emb", "h0"))})
            if time.time() - t_start > budget:
                log(tag, "budget reached at", step)
                return False
    np.savez(fstate, step=step, **{k: np.asarray(v) for k, v in d.items()})
    json.dump(met, open(fmet, "w"))
    if mode == "nl" and lr == LR and not freeze and os.path.exists(os.path.join(RESULTS, run, f"ckpt_{step}.npz")) and not save:
        pr = load_params(run, step)
        rel = float(np.sqrt(sum(float(jnp.sum((p0[k] + d[k] - pr[k]) ** 2)) for k in pr))
                    / np.sqrt(sum(float(jnp.sum((pr[k] - p0[k]) ** 2)) for k in pr)))
        log(tag, "replay check |theta_replay - theta_ckpt| / |theta_ckpt - theta_T0| =", rel)
        json.dump(dict(rel=rel, step=step), open(os.path.join(od, tag + "_replay.json"), "w"))
    return step >= TEND


def real(run, steps):
    gpu_env()
    import jax
    import jax.numpy as jnp
    import models as M
    S = sets()
    ev = Evaluator(S)
    od = os.path.join(CACHE, "real")
    os.makedirs(od, exist_ok=True)
    part = os.environ.get("SLOW_PART")
    fn = os.path.join(od, f"{run}.json" if not part else f"{run}.part{part}.json")
    met = json.load(open(fn)) if os.path.exists(fn) else {}
    zj = jax.jit(lambda p, x: M.mpslm_apply(p, x))
    t0 = time.time()
    for st in steps:
        if str(st) in met:
            continue
        p = load_params(run, st)
        m = ev.metrics(lambda X: zj(p, jnp.asarray(X)))
        met[str(st)] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()}
        log(run, st, f"bpb {m['bpb']:.4f} reset {m['reset']:.3f} gain4 {m['gain4']:.3f} prime {m['prime']:.3f}")
        if time.time() - t0 > 60:
            json.dump(met, open(fn, "w"))
            t0 = time.time()
    json.dump(met, open(fn, "w"))


# ============================================================================ T2: Lyapunov gap g(t) (CPU)
LYAP_RUNS = list(RUNS.values()) + ["r3_c_base", "r3_c_randnames", "r3_c_fixednames", "r3_c_rankrot22k", "r3_c_rankfix22k",
                                   "r3_c_rankfree22k"]


def _lyap_one(args):
    run, st, nseq = args
    import data as D
    z = np.load(os.path.join(RESULTS, run, f"ckpt_{st}.npz"))
    A, emb = np.asarray(z["0"], np.float64), np.asarray(z["2"], np.float64)
    L = np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    Ms = np.einsum("xj,ijk->xik", L, A)
    global _SEQ, _UNI
    if "_SEQ" not in globals():
        arrs, _ = D.load_text()
        _SEQ = arrs["val"][100000:100000 + 20000].astype(np.int64)
        _UNI = np.bincount(arrs["train"], minlength=Ms.shape[0]) / len(arrs["train"])
    seq = _SEQ[:nseq]
    k = 6
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((Ms.shape[1], k)))[0]
    acc = np.zeros(k)
    for x in seq[:200]:  # burn-in
        Q, _ = np.linalg.qr(Ms[x].T @ Q)
    for x in seq[200:]:
        Q, R = np.linalg.qr(Ms[x].T @ Q)
        acc += np.log(np.abs(np.diag(R)) + 1e-300)
    ly = acc / (len(seq) - 200)
    Mbar = np.einsum("x,xij->ij", _UNI, Ms)
    w = np.sort(np.abs(np.linalg.eigvals(Mbar)))[::-1]
    sp = np.sort(np.abs(np.linalg.eigvals(Ms[_space_id()])))[::-1]
    return dict(step=st, lyap=ly.tolist(), g=float(ly[0] - ly[1]), mbar_rel2=float(w[1] / w[0]), mspace_rel2=float(sp[1] / sp[0]))


def _space_id():
    voc = json.load(open(os.path.join(ROOT, "data", "tinystories", "vocab.json")))["vocab"]
    return voc.index(" ")


def lyap_all(runs, nseq=8200, workers=8):
    from multiprocessing import Pool
    od = os.path.join(CACHE, "lyap")
    os.makedirs(od, exist_ok=True)
    for run in runs:
        fn = os.path.join(od, f"{run}.json")
        if os.path.exists(fn):
            continue
        st = ckpt_steps(run)
        st = [s for s in st if s >= 2000]
        with Pool(workers) as pool:
            rows = pool.map(_lyap_one, [(run, s, nseq) for s in st], chunksize=4)
        json.dump(rows, open(fn, "w"))
        log(run, len(rows), "ckpts; final g", rows[-1]["g"])


# ============================================================================ T1: gate law G_d(t) (GPU)
T1_RUNS = list(RUNS.values()) + ["r3_c_base", "r3_c_randnames", "r3_c_fixednames"]


def t1_sets(nmax=500):
    cm = np.load(os.path.join(HERE, "data", "_dyn", "copymech", "sets.npz"))
    pw = np.load(os.path.join(CACHE, "pw_sets.npz"))
    rng = np.random.default_rng(5)
    out = {}
    for nm, X, Xb, Y, d in (("copy", cm["P_X"], cm["Pb_X"], cm["P_Y"], 15 - cm["P_i"]),
                            ("prevword", pw["X"], pw["Xb"], pw["Y"], 15 - pw["J"])):
        for dd in np.unique(d):
            idx = np.where(d == dd)[0]
            if len(idx) < 60:
                continue
            idx = np.sort(rng.choice(idx, min(nmax, len(idx)), replace=False))
            out[(nm, int(dd))] = (X[idx].astype(np.int32), Xb[idx].astype(np.int32), Y[idx].astype(np.int32))
    return out


def t1(runs, n_ck=28):
    gpu_env()
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import models as M
    sets_ = t1_sets()
    od = os.path.join(CACHE, "t1")
    os.makedirs(od, exist_ok=True)

    def dl(p, x, xb, y):  # bits(y | broken) - bits(y | orig) for one context
        lo = jax.nn.log_softmax(M.mpslm_apply(p, x[None], all_positions=False)[0])
        lb = jax.nn.log_softmax(M.mpslm_apply(p, xb[None], all_positions=False)[0])
        return (lo[y] - lb[y]) / LN2

    for run in runs:
        fn = os.path.join(od, f"{run}.json")
        res = json.load(open(fn)) if os.path.exists(fn) else {}
        st = [s for s in ckpt_steps(run) if s >= 6000]
        lt = np.log(st)
        pick = sorted({int(np.argmin(np.abs(lt - v))) for v in np.linspace(lt[0], lt[-1], n_ck)})
        t0 = time.time()
        for i in pick:
            s = st[i]
            if str(s) in res:
                continue
            p = load_params(run, s)
            flat, unrav = ravel_pytree(p)
            f = lambda q, x, xb, y: dl(unrav(q), x, xb, y)
            pe = jax.jit(jax.vmap(jax.value_and_grad(f), in_axes=(None, 0, 0, 0)))
            row = {}
            for (nm, dd), (X, Xb, Y) in sets_.items():
                vals, gs = [], []
                for a in range(0, len(X), 250):
                    v, g = pe(flat, jnp.asarray(X[a:a + 250]), jnp.asarray(Xb[a:a + 250]), jnp.asarray(Y[a:a + 250]))
                    vals.append(np.asarray(v))
                    gs.append(g)
                G = jnp.concatenate(gs)
                gm = G.mean(0)
                row[f"{nm}_{dd}"] = dict(n=len(X), cost=float(np.concatenate(vals).mean()), G_coh=float(jnp.sum(gm ** 2)),
                                         G_ind=float(jnp.mean(jnp.sum(G ** 2, 1))),
                                         G_coh_A=float(jnp.sum(gm[:131072] ** 2)))
            res[str(s)] = row
            json.dump(res, open(fn, "w"))
            log(run, s, f"{time.time() - t0:.0f}s", {k: round(v["cost"], 3) for k, v in list(row.items())[:4]})

# ============================================================================ T3/T4/T5b: Lanczos on the Gauss-Newton matrix, gauge, Hessian
def gauge_basis(p):
    """Orthonormal basis (columns, flattened like ravel_pytree of {A, B, emb, h0}) of the tangent space of the exact symmetry orbit
    at p: state-bond orthogonal gauge (Omega antisymmetric 64x64: dA_j = A_j Om - Om A_j, dB = -Om B, dh0 = h0 Om; the per-step state
    normalisation is invariant only under orthogonal maps), input-leg gauge (Om_in 32x32 with zero first column, any entries:
    leaf' = leaf (1 + Om_in), dA[:, j, :] = -sum_l Om_in[j, l] A[:, l, :]; the leaf normalisation is undone exactly, so this is a
    general-linear symmetry fixing the constant channel), and the softmax shift dB = b 1^T (64)."""
    import jax.numpy as jnp
    A, B, emb, h0 = (np.asarray(p[k], np.float64) for k in ("A", "B", "emb", "h0"))
    chi, d, _ = A.shape
    V = B.shape[1]
    leaf = np.concatenate([np.ones((emb.shape[0], 1)), emb], 1)
    cols = []

    def flat(dA, dB, dE, dh):
        return np.concatenate([dA.ravel(), dB.ravel(), dE.ravel(), dh.ravel()])
    zA, zB, zE, zh = np.zeros_like(A), np.zeros_like(B), np.zeros_like(emb), np.zeros_like(h0)
    for a in range(chi):
        for b in range(a + 1, chi):
            Om = np.zeros((chi, chi))
            Om[a, b], Om[b, a] = 1, -1
            dA = np.einsum("ijk,kl->ijl", A, Om) - np.einsum("li,ijk->ljk", Om, A)
            cols.append(flat(dA, -Om @ B, zE, h0 @ Om))
    for j in range(d):
        for l in range(1, d):
            Om = np.zeros((d, d))
            Om[j, l] = 1
            dA = -np.einsum("jl,ilk->ijk", Om, A)
            dE = (leaf @ Om)[:, 1:]
            cols.append(flat(dA, zB, dE, zh))
    for a in range(chi):
        dB = np.zeros_like(B)
        dB[a, :] = 1
        cols.append(flat(zA, dB, zE, zh))
    T = np.stack(cols, 1)
    Q, R = np.linalg.qr(T)
    keep = np.abs(np.diag(R)) > 1e-8 * np.abs(np.diag(R)).max()
    return Q[:, keep]


def lanczos_run(run, step, n_iter=400, nwin=8192, seed=0, tag="", hess_steps=()):
    gpu_env()
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    import models as M
    import data as D
    od = os.path.join(CACHE, "lanczos")
    os.makedirs(od, exist_ok=True)
    arrs, _ = D.load_text()
    rng = np.random.default_rng(seed)
    pos = rng.integers(16, len(arrs["train"]), nwin)
    X = jnp.asarray(arrs["train"][pos[:, None] + np.arange(-16, 0)].astype(np.int32))
    Y = jnp.asarray(arrs["train"][pos].astype(np.int32))
    tgt = jnp.concatenate([X[:, 1:], Y[:, None]], 1)
    V = 73

    def model(p, x):
        return M.mpslm_apply(p, x)

    def loss_f(p, x, t):
        Z = model(p, x)
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(Z, -1), t[..., None], -1))

    if hess_steps:
        hf = os.path.join(od, f"hess_{run}.json")
        out = json.load(open(hf)) if os.path.exists(hf) else {}
        for st in hess_steps:
            p = load_params(run, st)
            flat, unrav = ravel_pytree(p)
            CB = 2048

            @jax.jit
            def hvp(v):
                tot = jnp.zeros_like(v)
                for a in range(0, nwin, CB):
                    g = lambda q: jax.grad(lambda r: loss_f(unrav(r), X[a:a + CB], tgt[a:a + CB]))(q)
                    tot = tot + jax.jvp(g, (flat,), (v,))[1]
                return tot / (nwin // CB)
            @jax.jit
            def gnv(v):
                tot = jnp.zeros_like(v)
                for a in range(0, nwin, CB):
                    f = lambda q: model(unrav(q), X[a:a + CB])
                    Z, jv = jax.jvp(f, (flat,), (v,))
                    P = jax.nn.softmax(Z, -1)
                    hjv = P * jv - P * jnp.sum(P * jv, -1, keepdims=True)
                    tot = tot + jax.vjp(f, flat)[1](hjv)[0]
                return tot / (nwin * 16)
            res = {}
            for nm, op in (("hess", hvp), ("gn", gnv)):
                v = jax.random.normal(jax.random.PRNGKey(1), flat.shape)
                v = v / jnp.linalg.norm(v)
                lam = []
                for it in range(60):
                    w = op(v)
                    lam.append(float(v @ w))
                    v = w / jnp.linalg.norm(w)
                res[nm] = lam
            cfg_lr = json.load(open(os.path.join(RESULTS, run, "run_cfg.json")))["lr"] if os.path.exists(os.path.join(RESULTS, run, "run_cfg.json")) else LR
            out[str(st)] = dict(lr=cfg_lr, lam_max=res["hess"][-1], eta_lam=cfg_lr * res["hess"][-1], trace=res["hess"],
                                gn_lam_max=res["gn"][-1], eta_gn_lam=cfg_lr * res["gn"][-1], gn_trace=res["gn"])
            log(run, st, "Hessian lam_max", res["hess"][-1], "GN", res["gn"][-1], "lr", cfg_lr)
        json.dump(out, open(os.path.join(od, f"hess_{run}.json"), "w"))
        return

    p = load_params(run, step)
    flat, unrav = ravel_pytree(p)
    Pn = flat.shape[0]
    t0 = time.time()
    gfn = os.path.join(od, f"gauge_{run}_{step}.npy")
    if not os.path.exists(gfn):  # (precompute on CPU with `slow.py gaugebasis RUN STEP` so the GPU lock is not held for it)
        np.save(gfn, gauge_basis(p).astype(np.float32))
    Qg = jnp.asarray(np.load(gfn))
    log("gauge basis", Qg.shape, f"{time.time() - t0:.0f}s")
    CB = 2048

    @jax.jit
    def gnvp(v):
        tot = jnp.zeros_like(v)
        for a in range(0, nwin, CB):
            x, t = X[a:a + CB], tgt[a:a + CB]
            f = lambda q: model(unrav(q), x)
            Z, jv = jax.jvp(f, (flat,), (v,))
            P = jax.nn.softmax(Z, -1)
            hjv = P * jv - P * jnp.sum(P * jv, -1, keepdims=True)
            _, vjp = jax.vjp(f, flat)
            tot = tot + vjp(hjv)[0]
        return tot / (nwin * 16)

    @jax.jit
    def grad_full(q):
        tot = jnp.zeros_like(q)
        for a in range(0, nwin, CB):
            tot = tot + jax.grad(lambda r: loss_f(unrav(r), X[a:a + CB], tgt[a:a + CB]))(q)
        return tot / (nwin // CB)

    proj = jax.jit(lambda v: v - Qg @ (Qg.T @ v))
    # check: gauge directions are (near) null for the GN matrix
    gchk = []
    for i in range(5):
        u = Qg[:, i * 600]
        gchk.append(float(u @ gnvp(u)))
    r = jax.random.normal(jax.random.PRNGKey(seed + 3), (Pn,))
    rchk = float(proj(r) @ gnvp(proj(r)) / (proj(r) @ proj(r)))
    log("gauge null check: u^T F u (gauge) =", gchk, " random Rayleigh =", rchk)
    # Lanczos with full reorthogonalisation, in the gauge-complement
    Vs = jnp.zeros((n_iter + 1, Pn), jnp.float32)
    v = proj(r)
    v = v / jnp.linalg.norm(v)
    Vs = Vs.at[0].set(v)
    al, be = [], []
    reorth = jax.jit(lambda w, Vs, k: w - Vs.T @ ((Vs @ w) * (jnp.arange(Vs.shape[0]) <= k)))
    for k in range(n_iter):
        w = proj(gnvp(Vs[k]))
        a = float(w @ Vs[k])
        w = reorth(w, Vs, k)
        w = reorth(w, Vs, k)
        b = float(jnp.linalg.norm(w))
        al.append(a)
        be.append(b)
        Vs = Vs.at[k + 1].set(w / b)
        if k % 50 == 0:
            log("lanczos", k, a, b, f"{time.time() - t0:.0f}s")
    Tm = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    lam, S = np.linalg.eigh(Tm)
    order = np.argsort(-lam)
    lam, S = lam[order], S[:, order]
    Rz = np.asarray(jnp.asarray(S.T, jnp.float32) @ Vs[:n_iter])  # Ritz vectors [n_iter, P]
    # residual norms (convergence) for each Ritz pair
    resid = np.abs(be[-1] * S[-1, :])
    g = grad_full(flat)
    gp = np.asarray(proj(g))
    res = dict(run=run, step=step, nwin=nwin, lam=lam, resid=resid, g_proj=Rz @ gp, g_norm2=float(gp @ gp),
               g_gauge_norm2=float(np.sum(np.asarray(Qg.T @ g) ** 2)), gauge_dim=Qg.shape[1], gauge_chk=np.array(gchk), rand_rayleigh=rchk)
    # function-space reading of the top Ritz vectors on the kernel context set
    S_ = sets()
    KX, Kpos = jnp.asarray(S_["KX"]), jnp.asarray(S_["Kpos"])
    zK = lambda q: model(unrav(q), KX)[jnp.arange(len(KX)), Kpos]
    ZK, _ = jax.jvp(zK, (flat,), (jnp.zeros_like(flat),))
    PK = jax.nn.softmax(ZK, -1)
    jv_f = jax.jit(lambda v: jax.jvp(zK, (flat,), (v,))[1])
    fis = []
    for k in range(min(n_iter, 400)):
        jv = jv_f(jnp.asarray(Rz[k]))
        fis.append(np.asarray(jnp.sum(PK * jv ** 2, -1) - jnp.sum(PK * jv, -1) ** 2))  # per-context Fisher norm of the change
    res["fisher_ctx"] = np.array(fis, np.float32)
    # Tucker bands of A at this step: in-state leg (mode 0), out-state leg (mode 2)
    A = np.asarray(p["A"], np.float64)
    Uin = np.linalg.svd(A.reshape(64, -1), full_matrices=False)[0]
    Uout = np.linalg.svd(A.transpose(2, 0, 1).reshape(64, -1), full_matrices=False)[0]
    RA = Rz[:, :131072].reshape(-1, 64, 32, 64)
    res["frac_A"] = np.sum(RA.reshape(len(RA), -1) ** 2, 1)
    for r_ in (16, 32):
        Pi, Po = Uin[:, :r_] @ Uin[:, :r_].T, Uout[:, :r_] @ Uout[:, :r_].T
        inside = np.einsum("kijb,bc->kijc", np.einsum("ai,kijb->kajb", Pi, RA, optimize=True), Po, optimize=True)
        res[f"frac_A_inside{r_}"] = np.sum(inside.reshape(len(RA), -1) ** 2, 1) / np.maximum(res["frac_A"], 1e-30)
    np.savez(os.path.join(od, f"{run}_{step}{tag}.npz"), Rz=Rz.astype(np.float32), **{k: v for k, v in res.items() if k not in ("run",)})
    log("lanczos done", f"{time.time() - t0:.0f}s", "top lam", lam[:5], "lam_300", lam[min(299, len(lam) - 1)])


def gauge_fit(run, s0, s1):
    """T4: least-squares fit of theta(s1) - theta(s0) onto the gauge-orbit tangent at s0, at s1 and at the midpoint ckpt (CPU)."""
    out = {}
    p0, p1 = (np.load(os.path.join(RESULTS, run, f"ckpt_{s}.npz")) for s in (s0, s1))
    P0 = {k: p0[str(i)].astype(np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}
    P1 = {k: p1[str(i)].astype(np.float64) for i, k in enumerate(("A", "B", "emb", "h0"))}
    fl = lambda P: np.concatenate([P[k].ravel() for k in ("A", "B", "emb", "h0")])
    d = fl(P1) - fl(P0)
    for nm, P in (("at_s0", P0), ("at_s1", P1)):
        Q = gauge_basis(P)
        c = Q.T @ d
        out[nm] = dict(frac=float(c @ c / (d @ d)))
        # by part
        Qs = gauge_basis(P)
    out["dnorm"] = float(np.linalg.norm(d))
    out["rel_change"] = float(np.linalg.norm(d) / np.linalg.norm(fl(P0)))
    return out

# ============================================================================ analysis (CPU)
def _curve(run):
    fn = os.path.join(RESULTS, run, "result.json")
    c = json.load(open(fn))["curve"]
    return np.array([x["step"] for x in c], float), np.array([x["bpb"] for x in c], float)


def an_lyap():
    """T2: memory length l = 1/g(t), g = lambda1 - lambda2 (QR Lyapunov exponents of h <- h M_x on 8k val bytes)."""
    od = os.path.join(CACHE, "lyap")
    R, out = {}, {}
    for fn in sorted(os.listdir(od)):
        run = fn[:-5]
        rows = json.load(open(os.path.join(od, fn)))
        st = np.array([r["step"] for r in rows], float)
        g = np.array([r["g"] for r in rows])
        R[run] = dict(st=st, l=1 / g, g=g, mbar=np.array([r["mbar_rel2"] for r in rows]),
                      lyap=np.array([r["lyap"] for r in rows]))
    for run, r in R.items():
        st, l = r["st"], r["l"]
        o = dict(steps=st.tolist(), ell=np.round(l, 4).tolist(), mbar_rel2=np.round(r["mbar"], 4).tolist())
        early = st < 60000
        if "rank" not in run:
            i = int(np.argmin(np.where(early, l, np.inf)))
            o["t_escape_minell"] = float(st[i])
            o["ell_min"] = float(l[i])
        o["ell_at"] = {f"{int(t / 1000)}k": float(np.interp(np.log(t), np.log(st), l)) for t in (15e3, 30e3, 60e3, 100e3, 200e3, 400e3, 1.2e6)
                       if st[0] <= t <= st[-1]}
        # growth law on the late window (t >= 40k): l^k linear in t (best k), vs l linear in log t
        m = st >= 40000
        if m.sum() > 10:
            ts, ls = st[m], l[m]
            fits = {}
            for k in (1, 2, 3, 4, 6):
                y = ls ** k
                A = np.stack([np.ones_like(ts), ts], 1)
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                fits[f"pow{k}_R2"] = float(1 - np.sum((A @ c - y) ** 2) / np.sum((y - y.mean()) ** 2))
            A = np.stack([np.ones_like(ts), np.log10(ts)], 1)
            c, *_ = np.linalg.lstsq(A, ls, rcond=None)
            fits["log_R2"] = float(1 - np.sum((A @ c - ls) ** 2) / np.sum((ls - ls.mean()) ** 2))
            fits["log_slope_bytes_per_decade"] = float(c[1])
            # free power law l = a (t - t0)^b... report b for l^k ~ t through log-log slope of l vs t
            fits["dlogl_dlogt"] = float(np.polyfit(np.log(ts), np.log(ls), 1)[0])
            o["growth_fits_t_ge_40k"] = fits
        out[run] = o
    # eps collapse: absolute shift vs multiplicative rescale (relative to eps 0.1)
    ref = R[RUNS["0.1"]]
    col = {}
    for e in ("0.03", "0.01"):
        r = R[RUNS[e]]
        tesc = out[RUNS[e]]["t_escape_minell"]
        m = (r["st"] >= tesc + 15000) & (r["st"] <= 400000)
        ts, ls = r["st"][m], r["l"][m]
        f_ref = lambda t: np.interp(np.log(t), np.log(ref["st"]), ref["l"])
        shifts = np.arange(-5000, 30001, 250)
        rs = [np.sqrt(np.mean((ls - f_ref(np.maximum(ts - D_, 1000))) ** 2)) for D_ in shifts]
        facs = np.exp(np.linspace(np.log(0.7), np.log(3), 200))
        rf = [np.sqrt(np.mean((ls - f_ref(ts / k_)) ** 2)) for k_ in facs]
        col[e] = dict(best_shift=float(shifts[int(np.argmin(rs))]), rms_shift=float(min(rs)), rms_noshift=float(rs[int(np.argmin(np.abs(shifts)))]),
                      best_factor=float(facs[int(np.argmin(rf))]), rms_factor=float(min(rf)),
                      factor_log1eps_pred={"0.03": 1.52, "0.01": 2.0}[e],
                      rms_at_log1eps_factor=float(np.sqrt(np.mean((ls - f_ref(ts / {"0.03": 1.52, "0.01": 2.0}[e])) ** 2))),
                      escape_shift=float(tesc - out[RUNS["0.1"]]["t_escape_minell"]),
                      rms_at_escape_shift=float(np.sqrt(np.mean((ls - f_ref(np.maximum(ts - (tesc - out[RUNS["0.1"]]["t_escape_minell"]), 1000))) ** 2))))
    return dict(runs=out, eps_collapse=col)


def _lyap_interp(run):
    fn = os.path.join(CACHE, "lyap", f"{run}.json")
    rows = json.load(open(fn))
    st = np.array([r["step"] for r in rows], float)
    g = np.array([r["g"] for r in rows])
    return lambda t: float(np.interp(np.log(t), np.log(st), g))


def an_t1():
    """T1 gate law: G_d(t) = |grad_theta mean_c(bits_broken - bits_orig)|^2 per distance bin d (debiased: (n G_coh - G_ind)/(n-1)),
    G_ind = mean_c |grad_c|^2. Prediction: d log G_d / d d = -2 g(t) + 1/d, i.e. slope of log(G_d / d) vs d = -2 g(t)."""
    od = os.path.join(CACHE, "t1")
    out = {}
    for fn in sorted(os.listdir(od)):
        run = fn[:-5]
        R = json.load(open(os.path.join(od, fn)))
        gl = _lyap_interp(run)
        steps = sorted(int(k) for k in R)
        rows = []
        for st in steps:
            row = dict(step=st, g=gl(st))
            for nm, drange in (("copy", range(4, 13)), ("prevword", range(3, 15))):
                ds, Gc, Gi, cost = [], [], [], []
                for d in drange:
                    k = f"{nm}_{d}"
                    if k not in R[str(st)]:
                        continue
                    r = R[str(st)][k]
                    n = r["n"]
                    ds.append(d)
                    Gc.append((n * r["G_coh"] - r["G_ind"]) / (n - 1))
                    Gi.append(r["G_ind"])
                    cost.append(r["cost"])
                ds, Gc, Gi, cost = map(np.array, (ds, Gc, Gi, cost))
                ok = Gc > 0
                row[nm] = dict(d=ds.tolist(), G_coh=Gc.tolist(), G_ind=Gi.tolist(), cost=cost.tolist())
                if ok.sum() >= 4:
                    row[nm]["slope_logGcoh_over_d"] = float(np.polyfit(ds[ok], np.log(Gc[ok] / ds[ok]), 1)[0])
                row[nm]["slope_logGind_over_d"] = float(np.polyfit(ds, np.log(Gi / ds), 1)[0])
                row[nm]["pred_slope"] = -2 * row["g"]
            rows.append(row)
        o = dict(rows=rows)
        for nm in ("copy", "prevword"):
            pr = np.array([r["g"] * -2 for r in rows])
            sc = np.array([r[nm].get("slope_logGcoh_over_d", np.nan) for r in rows])
            si = np.array([r[nm]["slope_logGind_over_d"] for r in rows])
            st = np.array([r["step"] for r in rows], float)
            late = st >= 30000
            o[f"{nm}_summary"] = dict(
                late_median_slope_coh=float(np.nanmedian(sc[late])), late_median_slope_ind=float(np.nanmedian(si[late])),
                late_median_pred=float(np.median(pr[late])),
                corr_slope_coh_vs_pred=float(np.corrcoef(sc[late & np.isfinite(sc)], pr[late & np.isfinite(sc)])[0, 1]) if (late & np.isfinite(sc)).sum() > 3 else None,
                corr_slope_ind_vs_pred=float(np.corrcoef(si[late], pr[late])[0, 1]) if late.sum() > 3 else None)
            # onset vs cumulative eta * G_d
            ds = rows[-1][nm]["d"]
            cum = {}
            for j, d in enumerate(ds):
                Gd = np.array([r[nm]["G_ind"][j] if j < len(r[nm]["G_ind"]) else np.nan for r in rows])
                Gcd = np.array([r[nm]["G_coh"][j] if j < len(r[nm]["G_coh"]) else np.nan for r in rows])
                cd = np.array([r[nm]["cost"][j] if j < len(r[nm]["cost"]) else np.nan for r in rows])
                I = np.concatenate([[0], np.cumsum(LR * 0.5 * (np.clip(Gcd[1:], 0, None) + np.clip(Gcd[:-1], 0, None)) * np.diff(st))])
                t01 = next((st[i] for i in range(len(st)) if cd[i] >= 0.1 and st[i] > 9000), None)
                cum[int(d)] = dict(t_cost_0p1=t01, I_coh_at_t01=float(np.interp(t01, st, I)) if t01 else None,
                                   final_cost=float(cd[-1]))
            o[f"{nm}_onsets"] = cum
        out[run] = o
    return out


def load_real(run):
    od = os.path.join(CACHE, "real")
    met = {}
    for fn in os.listdir(od):
        if fn.startswith(run + "."):
            met.update(json.load(open(os.path.join(od, fn))))
    st = sorted(int(k) for k in met)
    R = {k: np.array([met[str(s)][k] for s in st]) for k in met[str(st[0])] if k != "logf"}
    for c in met[str(st[0])]["logf"]:
        R["logf_" + c] = np.array([met[str(s)]["logf"][c] for s in st], float)
    R["steps"] = np.array(st, float)
    return R


def _expfit(t, Y, taus):
    """Y [n_series, T]; model c + sum_k a_k exp(-t / tau_k); returns R2 per series, amplitudes."""
    A = np.stack([np.ones_like(t)] + [np.exp(-t / tk) for tk in taus], 1)
    C, *_ = np.linalg.lstsq(A, Y.T, rcond=None)
    res = Y.T - A @ C
    r2 = 1 - (res ** 2).sum(0) / (((Y.T - Y.T.mean(0)) ** 2).sum(0) + 1e-30)
    return r2, C


def an_t5(run=None, t_lo=20000, t_hi=400000):
    """T5: sum-of-exponentials with SHARED time constants across observables (reset, non-local gain, name priming, val loss) vs
    free per-observable time constants; then the per-context loss curves of the 1,000 generic contexts with the shared taus."""
    import itertools
    run = run or RUNS["0.1"]
    R = load_real(run)
    st = R["steps"]
    m = (st >= t_lo) & (st <= t_hi)
    t = st[m] - t_lo
    obs = {k: R[k][m] for k in ("bpb", "reset", "gain4", "prime")}
    Y = np.stack([(v - v.mean()) / v.std() for v in obs.values()])
    grid = np.exp(np.linspace(np.log(2e3), np.log(3e6), 36))
    out = dict(run=run, window=[t_lo, t_hi], observables=list(obs))
    for K in (1, 2, 3):
        best = None
        for combo in itertools.combinations(grid, K):
            r2, _ = _expfit(t, Y, combo)
            sc = r2.mean()
            if best is None or sc > best[0]:
                best = (sc, combo, r2)
        out[f"shared_K{K}"] = dict(taus=[float(x) for x in best[1]], r2=dict(zip(obs, np.round(best[2], 4).tolist())), mean_r2=float(best[0]))
        free = {}
        for j, k in enumerate(obs):
            bb = None
            for combo in itertools.combinations(grid, K):
                r2, _ = _expfit(t, Y[j:j + 1], combo)
                if bb is None or r2[0] > bb[0]:
                    bb = (r2[0], combo)
            free[k] = dict(r2=float(bb[0]), taus=[float(x) for x in bb[1]])
        out[f"free_K{K}"] = free
    # continuum alternative: linear / quadratic in log t (no time constant at all)
    lt = np.log(st[m])
    out["log_t_fits"] = {}
    for k, v in obs.items():
        r = {}
        for deg in (1, 2):
            c = np.polyfit(lt, v, deg)
            r[f"deg{deg}_r2"] = float(1 - np.sum((np.polyval(c, lt) - v) ** 2) / np.sum((v - v.mean()) ** 2))
        out["log_t_fits"][k] = r
    # per-context loss (generic block of the kernel set)
    S = sets()
    lpK = R["lpK"][:, :NG]  # [T, NG, V]
    bits = -np.take_along_axis(lpK, S["Ky"][None, :NG, None], -1)[..., 0] / LN2
    B = bits[m].T
    B = B - B.mean(1, keepdims=True)
    tot = (B ** 2).sum(1)
    big = tot > np.percentile(tot, 50)  # contexts that move
    taus3 = out["shared_K3"]["taus"]
    r2c, C = _expfit(t, B, taus3)
    r2c1 = np.array([max(_expfit(t, B[i:i + 1], [tk])[0][0] for tk in grid) for i in range(len(B))])
    sm = np.array([np.convolve(b, np.ones(5) / 5, "valid") for b in B])  # light smoothing for the noise ceiling
    out["contexts"] = dict(n=int(len(B)), median_r2_shared3=float(np.median(r2c[big])), median_r2_best_single_free=float(np.median(r2c1[big])),
                           frac_opposite_sign_amplitudes=float(np.mean(np.sign(C[1, big]) != np.sign(C[2, big]))))
    # noise floor: checkpoint-to-checkpoint jitter of each observable vs its late trend
    out["jitter_rel"] = {k: float(np.std(np.diff(v)) / (np.ptp(v) + 1e-12)) for k, v in obs.items()}
    return out


BANDS = np.array([0, 1e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 1e7, np.inf])
GROUPS = dict(G=(0, NG), P=(NG, NG + NP), Pb=(NG + NP, NG + 2 * NP), So=(NG + 2 * NP, NG + 2 * NP + NS), Sm=(NG + 2 * NP + NS, NG + 2 * NP + 2 * NS))


def _kfiles():
    od = os.path.join(CACHE, "K")
    out = {}
    for fn in os.listdir(od):
        if fn.startswith("r3_") and fn.endswith(".npz"):
            run, st = fn[:-4].rsplit("_", 1)
            out.setdefault(run, []).append(int(st))
    return {k: sorted(v) for k, v in out.items()}


def _kload(run, st):
    return np.load(os.path.join(CACHE, "K", f"{run}_{st}.npz"))


_EIG = {}


def _eigG(run, st, which="own"):
    key = (run, st, which)
    if key not in _EIG:
        fn = os.path.join(CACHE, "E", f"{run}_{st}_{which}.npz")
        if os.path.exists(fn):
            z = np.load(fn)
            _EIG[key] = (z["mu"], z["V"])
        else:
            K = _kload(run, st)[f"K_{which}"].astype(np.float64)
            n = NG * MDIR
            w, V = np.linalg.eigh(K[:n, :n] / NG)
            mu, V = w[::-1].copy(), V[:, ::-1].copy()
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            np.savez(fn, mu=mu, V=V.astype(np.float32))
            _EIG[key] = (mu, V.astype(np.float32))
    return _EIG[key]


def _kdrift(K0, K1, V0, V1):
    n = NG * MDIR
    A, B = K0[:n, :n], K1[:n, :n]
    o = dict(rel_fro=float(np.linalg.norm(B - A) / np.linalg.norm(A)),
             align=float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B))), trace_ratio=float(np.trace(B) / np.trace(A)))
    for k in (10, 100, 1000):
        o[f"overlap_top{k}"] = float(np.sum((V0[:, :k].T @ V1[:, :k]) ** 2) / k)
    return o


def an_kernel():
    """(1) kernel drift within each run (fixed 'ref' metric and own metric), (4) cross-eps similarity at equal steps; spectra."""
    kf = _kfiles()
    out = dict(spectra={}, drift={}, cross_eps={})
    for run, sts in kf.items():
        for st in sts:
            z = _kload(run, st)
            mu, _ = _eigG(run, st, "own")
            tau = 1 / (LR * np.clip(mu, 1e-30, None))
            cnt = np.histogram(tau, BANDS)[0]
            out["spectra"][f"{run}@{st}"] = dict(
                mu_top=mu[:5].round(3).tolist(), eta_mu_max=float(LR * mu[0]), mu_q=[float(np.quantile(mu, q)) for q in (0.5, 0.9, 0.99)],
                n_modes_by_tau_band=dict(zip([f"{a:g}-{b:g}" for a, b in zip(BANDS[:-1], BANDS[1:])], cnt.tolist())),
                trace_share_captured=float(np.mean(z["s"].sum(1) / z["tr"])),
                param_block_share_own=dict(zip(("A", "B", "emb", "h0"), (z["blk_own"] / z["blk_own"].sum()).round(4).tolist())),
                trK_own_G=float(np.trace(z["K_own"][:NG * MDIR, :NG * MDIR]) / NG))
        for which in ("ref", "own"):
            rows = []
            for a, b in zip(sts[:-1], sts[1:]):
                K0 = _kload(run, a)[f"K_{which}"].astype(np.float64)
                K1 = _kload(run, b)[f"K_{which}"].astype(np.float64)
                rows.append(dict(t0=a, t1=b, **_kdrift(K0, K1, _eigG(run, a, which)[1], _eigG(run, b, which)[1])))
            out["drift"][f"{run}:{which}"] = rows
    # cross-eps at equal (nominal) steps
    e1 = RUNS["0.1"]
    for e in ("0.03", "0.01"):
        r = RUNS[e]
        if r not in kf or e1 not in kf:
            continue
        rows = []
        for st in kf[r]:
            s1 = min(kf[e1], key=lambda x: abs(np.log(x / st)))
            K0 = _kload(e1, s1)["K_ref"].astype(np.float64)
            K1 = _kload(r, st)["K_ref"].astype(np.float64)
            rows.append(dict(step_eps01=s1, step=st, **_kdrift(K0, K1, _eigG(e1, s1, "ref")[1], _eigG(r, st, "ref")[1])))
        out["cross_eps"][e] = rows
    return out


def _whiten(lp, s, U):
    return np.einsum("cv,cvr->cr", lp, U) * np.sqrt(s)


def an_modes(run, t0, t_end=None, tau_cut=1e7):
    """(3) mode decomposition of the observed function change from t0 on the kernel context set, in the eigenbasis of the
    Gauss-Newton operator Khat_GG / N_G at t0. Special rows (name P/Pb, cross-space So/Sm) via the Nystrom extension
    phi_i(x) = K_xG v_i / (N_G mu_i): under a frozen kernel, dw_x(t) = sum_i phi_i(x) a_i(t) exactly."""
    S = sets()
    z = _kload(run, t0)
    s_, U = z["s"].astype(np.float64), z["U"].astype(np.float64)
    K = z["K_own"]
    mu, V = _eigG(run, t0, "own")
    V = V.astype(np.float64)
    tau = 1 / (LR * np.clip(mu, 1e-30, None))
    R = load_real(run)
    st = R["steps"]
    i0 = int(np.argmin(np.abs(st - t0)))
    t_end = t_end or st[-1]
    idx = [i for i in range(len(st)) if st[i] > st[i0] and st[i] <= t_end]
    lp0 = R["lpK"][i0].astype(np.float64)
    w0 = _whiten(lp0, s_, U)
    n = NG * MDIR
    keep = tau < tau_cut
    KV = K[n:, :n] @ V
    phi_all = KV / (NG * np.where(keep, mu, np.inf))  # [rows_special, modes]; modes with tau >= tau_cut dropped
    phi = phi_all[:, keep]
    P0 = np.exp(lp0)
    y = S["Ky"]
    band_of = np.digitize(tau, BANDS) - 1
    nb = len(BANDS) - 1
    out = dict(run=run, t0=int(st[i0]), steps=[], band_energy=[], band_tau=[f"{a:g}-{b:g}" for a, b in zip(BANDS[:-1], BANDS[1:])],
               n_modes_band=np.bincount(band_of, minlength=nb).tolist())
    # linear maps whitened -> bits change (first order): dbits = (p - e_y)^T U S^-1/2 dw / ln2
    sinv = 1 / np.sqrt(np.clip(s_, 1e-8, None))
    gvec = np.einsum("cv,cvr->cr", P0 - np.eye(73)[np.clip(y, 0, None)], U) * sinv / LN2  # [NK, MDIR]
    gvec[y < 0] = 0
    feats = dict(copy_obs=[], copy_pred_band=[], copy_pred_total=[], cross_obs=[], cross_pred_band=[], gen_bits_obs=[],
                 gen_bits_lin_band=[], nys_r2={k: [] for k in ("P", "Pb", "So", "Sm")})
    zo0 = (U[GROUPS["So"][0]:GROUPS["So"][1]] * 0)  # placeholder
    for i in idx:
        lp = R["lpK"][i].astype(np.float64)
        dw = _whiten(lp, s_, U) - w0  # [NK, MDIR]
        a = V.T @ dw[:NG].ravel()
        E = np.bincount(band_of, weights=a ** 2, minlength=nb)
        out["steps"].append(int(st[i]))
        out["band_energy"].append(E.tolist())
        # generic loss change by band (first order) vs observed
        dwG_band = np.stack([(V[:, band_of == b] @ a[band_of == b]).reshape(NG, MDIR) for b in range(nb)])  # [nb, NG, MDIR]
        feats["gen_bits_lin_band"].append(np.einsum("bcr,cr->b", dwG_band, gvec[:NG]).tolist())
        feats["gen_bits_obs"].append(float(((lp0[np.arange(NG), y[:NG]] - lp[np.arange(NG), y[:NG]]) / LN2).sum()))
        # Nystrom prediction for special rows
        pred = (phi @ a[keep]).reshape(-1, MDIR)
        obs = dw[NG:]
        for g in ("P", "Pb", "So", "Sm"):
            lo, hi = GROUPS[g][0] - NG, GROUPS[g][1] - NG
            feats["nys_r2"][g].append(float(1 - np.sum((pred[lo:hi] - obs[lo:hi]) ** 2) / np.sum(obs[lo:hi] ** 2)))
        # copy cost (bits(y|Pb) - bits(y|P)), first order, by band
        pa = phi_all * a[None, :]
        pb = np.stack([pa[:, band_of == b].sum(1).reshape(-1, MDIR) for b in range(nb)])
        gP, gPb = gvec[GROUPS["P"][0]:GROUPS["P"][1]], gvec[GROUPS["Pb"][0]:GROUPS["Pb"][1]]
        oP, oPb = GROUPS["P"][0] - NG, GROUPS["Pb"][0] - NG
        cb = [float((np.sum(pb[b, oPb:oPb + NP] * gPb) - np.sum(pb[b, oP:oP + NP] * gP)) / NP) for b in range(nb)]
        feats["copy_pred_band"].append(cb)
        cobs = ((lp[GROUPS["P"][0]:GROUPS["P"][1]][np.arange(NP), y[NG:NG + NP]] - lp[GROUPS["Pb"][0]:GROUPS["Pb"][1]][np.arange(NP), y[NG:NG + NP]])
                - (lp0[GROUPS["P"][0]:GROUPS["P"][1]][np.arange(NP), y[NG:NG + NP]] - lp0[GROUPS["Pb"][0]:GROUPS["Pb"][1]][np.arange(NP), y[NG:NG + NP]])) / LN2
        feats["copy_obs"].append(float(cobs.mean()))
        # cross-space difference |zc(So) - zc(Sm)|: d log D, first order, by band; observed
        so, sm = slice(GROUPS["So"][0], GROUPS["So"][1]), slice(GROUPS["Sm"][0], GROUPS["Sm"][1])
        zc = lambda L: L - L.mean(-1, keepdims=True)
        D0 = zc(lp0[so]) - zc(lp0[sm])
        D1 = zc(lp[so]) - zc(lp[sm])
        feats["cross_obs"].append(float(np.mean(np.log(np.linalg.norm(D1, axis=1) / np.linalg.norm(D0, axis=1)))))
        Uso, Usm = U[so] * sinv[so][:, None, :], U[sm] * sinv[sm][:, None, :]
        cr = []
        for b in range(nb):
            dzo = np.einsum("cvr,cr->cv", Uso, pb[b, GROUPS["So"][0] - NG:GROUPS["So"][1] - NG])
            dzm = np.einsum("cvr,cr->cv", Usm, pb[b, GROUPS["Sm"][0] - NG:GROUPS["Sm"][1] - NG])
            cr.append(float(np.mean(np.sum(D0 * (dzo - dzm), 1) / np.sum(D0 ** 2, 1))))
        feats["cross_pred_band"].append(cr)
    out["features"] = feats
    # timescale test per band: observed t50 of sqrt(E_b) vs predicted tau ln 2
    E = np.array(out["band_energy"])
    ts = np.array(out["steps"]) - out["t0"]
    t50 = []
    for b in range(nb):
        e = np.sqrt(E[:, b])
        if e[-1] <= 0 or out["n_modes_band"][b] == 0:
            t50.append(None)
            continue
        j = next((k for k in range(len(e)) if e[k] >= 0.5 * e.max()), None)
        t50.append(float(ts[j]) if j is not None else None)
    out["band_t50_obs"] = t50
    out["band_tau_median"] = [float(np.median(tau[band_of == b])) if (band_of == b).any() else None for b in range(nb)]
    out["band_share_final"] = (E[-1] / E[-1].sum()).round(4).tolist() if len(E) else None
    # top-loading contexts of the slow bands at the end (where the change in tau >= 3e4 bands concentrates)
    a_end = V.T @ (_whiten(R["lpK"][idx[-1]].astype(np.float64), s_, U) - w0)[:NG].ravel()
    vocab = list(S["vocab"])
    disp = lambda xs: "".join({"\n": "↵", "<eos>": "¶"}.get(vocab[int(x)], vocab[int(x)]) for x in xs)
    tops = {}
    for lo in (3e4, 1e5):
        sel = tau >= lo
        dwb = (V[:, sel] @ a_end[sel]).reshape(NG, MDIR)
        en = np.sum(dwb ** 2, 1)
        top = np.argsort(-en)[:12]
        tops[f"tau>={lo:g}"] = dict(share_of_contexts_top10pct=float(np.sort(en)[::-1][:NG // 10].sum() / en.sum()),
                                    top=[f"{disp(S['KX'][c])}|→{disp([y[c]])} ({en[c] / en.sum():.3f})" for c in top])
    out["slow_band_top_contexts"] = tops
    return out


def _kl(lp, lq):
    return np.sum(np.exp(lp) * (lp - lq), -1) / LN2


def an_traj():
    """(2) linearised (and replayed / fresh-batch nonlinear) training from checkpoints vs the real run."""
    od = os.path.join(CACHE, "traj")
    out = {}
    reals = {}
    for fn in sorted(os.listdir(od)):
        if not fn.endswith("_met.json"):
            continue
        tag = fn[:-9]
        if "_lr0.02_" not in tag:
            continue
        run, rest = tag.split("_lr0.02_")
        run = run + "_lr0.02"
        parts = rest.split("_")
        if len(parts) != 3:  # lr-scaling / M3 runs: see an_lr, an_m3
            continue
        mode, T0, TEND = parts
        met = json.load(open(os.path.join(od, fn)))
        if not met:
            continue
        if run not in reals:
            reals[run] = load_real(run)
        R = reals[run]
        rs = list(R["steps"].astype(int))
        i0 = rs.index(int(T0))
        lp0 = R["lpK"][i0]
        rows = []
        for m in met:
            if m["step"] not in rs:
                continue
            i = rs.index(m["step"])
            lpr, lpm = R["lpK"][i], np.array(m["lpK"])
            row = dict(step=m["step"], dnorm=m["dnorm"])
            for k in ("bpb", "reset", "gain4", "prime"):
                row[k] = m[k]
                row[k + "_real"] = float(R[k][i])
                d_real = R[k][i] - R[k][i0]
                row[k + "_frac_of_real_change"] = float((m[k] - R[k][i0]) / d_real) if abs(d_real) > 1e-9 else None
            g = slice(0, NG)
            row["kl_real_model_G"] = float(_kl(lpr[g], lpm[g]).mean())
            row["kl_real_realT0_G"] = float(_kl(lpr[g], lp0[g]).mean())
            row["func_err_rel"] = row["kl_real_model_G"] / max(row["kl_real_realT0_G"], 1e-12)
            for gname in ("P", "Pb", "So", "Sm"):
                a, b = GROUPS[gname]
                row[f"func_err_rel_{gname}"] = float(_kl(lpr[a:b], lpm[a:b]).mean() / max(_kl(lpr[a:b], lp0[a:b]).mean(), 1e-12))
            rows.append(row)
        out[f"{run}:{mode}:{T0}->{TEND}"] = rows
    return out


def an_lanczos():
    od = os.path.join(CACHE, "lanczos")
    out = {}
    for fn in sorted(os.listdir(od)):
        if fn.startswith("hess_"):
            out[fn[:-5]] = json.load(open(os.path.join(od, fn)))
            continue
        if not (fn.startswith("r3_") and fn.endswith(".npz")):
            continue
        z = np.load(os.path.join(od, fn))
        run, step = fn[:-4].rsplit("_", 1)
        lam = z["lam"]
        tau = 1 / (LR * np.clip(lam, 1e-30, None))
        conv = z["resid"] < 1e-2 * np.abs(lam)
        o = dict(lam_top=lam[:10].round(3).tolist(), eta_lam_max=float(LR * lam[0]), n_converged=int(conv.sum()),
                 lam_last_converged=float(lam[conv][-1]) if conv.any() else None,
                 tau_last_converged=float(tau[conv][-1]) if conv.any() else None,
                 gauge_dim=int(z["gauge_dim"]), gauge_null_check=z["gauge_chk"].tolist(), rand_rayleigh=float(z["rand_rayleigh"]),
                 grad_share_in_gauge=float(z["g_gauge_norm2"] / (z["g_gauge_norm2"] + z["g_norm2"])),
                 grad_share_top_ritz=float(np.sum(z["g_proj"][conv] ** 2) / z["g_norm2"]),
                 frac_A_inside32_median=float(np.median(z["frac_A_inside32"][conv])) if conv.any() else None,
                 frac_A_inside16_median=float(np.median(z["frac_A_inside16"][conv])) if conv.any() else None)
        # (i) projections of theta(t) - theta(step) onto the converged Ritz vectors, frozen-kernel prediction from the gradient:
        #     a_k(t) = -(g_k / lam_k)(1 - exp(-eta lam_k (t - step)))
        Rz = z["Rz"][conv]
        Qg = np.load(os.path.join(od, f"gauge_{run}_{step}.npy"))
        p0 = np.load(os.path.join(RESULTS, run, f"ckpt_{step}.npz"))
        fl = lambda P: np.concatenate([P[str(i)].ravel() for i in range(4)]).astype(np.float64)
        th0 = fl(p0)
        rows = []
        for t in [s for s in ckpt_steps(run) if s > int(step)][::6]:
            d = fl(np.load(os.path.join(RESULTS, run, f"ckpt_{t}.npz"))) - th0
            dg = Qg.T.astype(np.float64) @ d
            dp = d - Qg.astype(np.float64) @ dg
            a = Rz.astype(np.float64) @ dp
            pred = -(z["g_proj"][conv] / lam[conv]) * (1 - np.exp(-LR * lam[conv] * (t - int(step))))
            rows.append(dict(step=t, dnorm2=float(d @ d), gauge_share=float(dg @ dg / (d @ d)), ritz_share=float(a @ a / (d @ d)),
                             pred_norm2=float(pred @ pred), cos_pred_obs=float(pred @ a / (np.linalg.norm(pred) * np.linalg.norm(a) + 1e-30))))
        o["projections"] = rows
        out[f"{run}@{step}"] = o
    return out


def analyse():
    res = {}
    for nm, fn in (("T2_lyapunov", an_lyap), ("T1_gate", an_t1), ("T5_shared_tau", lambda: {e: an_t5(RUNS[e]) for e in RUNS}),
                   ("kernel", an_kernel), ("linearised", an_traj), ("T3_lanczos_hessian", an_lanczos), ("M2ab_annealed_channels", an_m2),
                   ("M2c_reward_decay", an_m2c), ("M1_lr_scaling", an_lr), ("M3_nudge_clamp", an_m3)):
        try:
            res[nm] = fn()
            log("analysed", nm)
        except Exception as ex:  # keep going: partial results
            import traceback
            traceback.print_exc()
            res[nm] = dict(error=repr(ex))
    res["T4_gauge_fit"] = json.load(open(os.path.join(CACHE, "gauge_fit.json")))
    modes = {}
    for run, sts in _kfiles().items():
        for st in sts:
            try:
                import pickle
                pk = os.path.join(CACHE, "modes", f"modes_{run}_{st}.pkl")
                if os.path.exists(pk):
                    o = pickle.load(open(pk, "rb"))
                else:
                    o = an_modes(run, st)
                    os.makedirs(os.path.dirname(pk), exist_ok=True)
                    pickle.dump(o, open(pk, "wb"))
                o = dict(o)
                o.pop("band_energy", None)
                modes[f"{run}@{st}"] = o
            except Exception as ex:
                modes[f"{run}@{st}"] = dict(error=repr(ex))
    res["modes"] = modes
    notes = list(NOTES)
    try:
        L = res["M1_lr_scaling"]
        parts = []
        for lr in ("lr0.01", "lr0.005"):
            o = L[lr]
            pts = "; ".join(f"eta*t {p}: " + ", ".join(f"{k} {v[0]:.3f}->{v[1]:.3f}" for k, v in d.items()) for p, d in o["at_eta_t"].items())
            parts.append(f"{lr} (to eta*t {o['eta_t_max']:.0f}): l rms diff vs lr 0.02 in eta*t {o.get('none_ell_rms_diff', float('nan')):.3f} bytes "
                         f"(max {o.get('none_ell_max_absdiff', float('nan')):.3f}); mean diff bpb {o['none_bpb_mean_diff']:+.3f}, reset "
                         f"{o['none_reset_mean_diff']:+.3f}, gain4 {o['none_gain4_mean_diff']:+.3f}, priming {o['none_prime_mean_diff']:+.3f} "
                         f"[lr 0.02 -> {lr}] {pts}")
        sh = "; ".join(f"{r_.replace('r3_slow_', '').replace('r3_a2_chi64_eps0.1_lr0.02', 'lr0.02')}: " +
                       ", ".join(f"eta*t {v['eta_t']:.0f} eta*lam {v['eta_lam_hess']:.2f}" for v in d.values()) for r_, d in L["sharpness"].items())
        notes.append("[M1 lr scaling] eps 0.1 init and the SAME batch sequence at lr 0.01 and 0.005 (r3_slow_lr*_eps0.1). Escape at eta*t "
                     f"{L['escape_eta_t']} (gradient-flow-like). " + " | ".join(parts) + f". Full-Hessian sharpness: {sh}. Reading: l(t) collapses "
                     "in eta*t (rms 0.05-0.06 bytes), as do loss (within 0.01-0.05 bits) and reset (+-0.02-0.06). But the non-local gain (+0.03) and "
                     "especially priming (+0.05 on average; 0.273 vs 0.187 at eta*t 4000) run AHEAD at lower lr: finite lr / edge of stability slows "
                     "the cross-word and name features. The slow regime itself persists at lower lr and is a gradient-flow phenomenon. Sharpness rises as lr falls (lambda_max x1.9 / x3.4) with "
                     "eta*lambda 1.7-2.0 early, i.e. near the edge at every lr, not 4-6.")
    except Exception as ex:
        notes.append(f"[M1 lr scaling] analysis failed: {ex!r}")
    res["_notes"] = notes
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    json.dump(conv(res), open(OUT, "w"))
    log("wrote", OUT)


NOTES = [
    "[setup] eps 0.1 / 0.03 / 0.01 plain-SGD regime runs (lr 0.02, batch 512x16). SGD batches are replayed exactly from train.py's "
    "key chain: replaying 15k->29.15k reproduces the checkpoint to |theta_replay - theta_ckpt| / |dtheta| = 0.0013. Kernel context set: "
    "1000 generic val contexts + 300 name-copy contexts with their broken twins + 200 cross-space letter-change pairs; Gauss-Newton "
    "(Fisher) whitening keeps the top 10 directions per context (92-97% of tr H). Metrics re-implemented on small sets agree with "
    "dyn/nonlocal/copymech at the final checkpoint (reset 0.584 vs 0.58, gain4 0.31 vs 0.32, priming 0.27 vs 0.26).",
    # ---- (1) kernel drift
    "[kernel drift] the NTK keeps changing; it never freezes. In a fixed metric (eps 0.1 @119k), the relative Frobenius change of the "
    "generic-block kernel per doubling of t is 0.78/0.57/0.38/0.27 (eps 0.1: 15-29k/29-61k/61-119k/119-241k) and 0.99/0.61/0.41/0.34 "
    "(eps 0.03); alignment 0.74/0.88/0.95/0.97; top-1000 eigenspace overlap 0.76/0.85/0.91/0.92. The drift per doubling falls only slowly. "
    "In the operator that drives the dynamics (own Fisher metric) the change per doubling stays ~1.0 Frobenius (alignment 0.09->0.41, "
    "top-10 overlap 0.04-0.17): the predictions' curvature keeps moving.",
    "[kernel drift vs 1/l^2] normalised to 30-60k, observed drift per doubling (eps 0.03) 1 : 0.66 : 0.55 vs 1/l^2 prediction 1 : 0.76 : 0.58 "
    "(eps 0.1: 1 : 0.66 vs 1 : 0.85). Same direction, rough agreement only.",
    "[eps] kernels at equal absolute steps (>= 60k) are similar across eps (alignment 0.89-0.91, top-1000 overlap 0.84-0.86) but less "
    "similar than successive doublings within a run (0.95-0.97). The eigenvalue band counts at 60k-240k agree to within ~10%.",
    # ---- (2) linearisation
    "[linearised training, same batches] the frozen-Jacobian model f(theta0) + J(theta0) dtheta (log-softmax on top) reproduces about half "
    "of the slow regime. Fraction of the real change after ~2x t0 (bpb/reset/gain4/priming): from 29k 0.59/0.45/0.63/0.45 at 119k; from "
    "61k 0.65/0.63/0.87/0.70 at 114k and 0.54/0.57/0.39/0.51 at 241k; from 119k 0.55/0.73/0.12/0.71 at 215k; from 241k 0.59/1.07/0.36/0.91 at 363k. "
    "Relative function error KL(real||lin)/KL(real||real_t0) on generic contexts after one doubling: 0.45 (29k), 0.33-0.57 (61k), 0.39 (119k), "
    "0.30 (241k at 1.5x). The SGD-noise floor (same start, fresh batches, 29k->119k) is 0.06-0.10, with every feature within a few %. From "
    "15k (at the edge of stability) the linear model is unstable and captures <= 60%. The frozen kernel holds for only ~5k steps (Nystrom "
    "R^2 0.66-0.94 for name/cross-space rows 5k after t0, < 0 by the end). Least kernel-like: the non-local gain (late 12-36%). Most kernel-like "
    "late: reset and priming (71-107% from 119k/241k).",
    # ---- (3) modes
    "[modes] the Gauss-Newton spectrum on the generic contexts is broad: time constants tau = 1/(eta mu) from < 100 steps to > 1e7, ~600-1000 "
    "modes per half-decade between 1e3 and 1e7 (eps- and t-stable after 60k). But most of the Fisher norm of the observed function change "
    "from t0 (30k, 61k, 119k) to the end lies in modes with tau < 100 steps (66-78%), and 91-95% in tau < 1000 (27% expected for a random direction). "
    "Modes with tau >= 30k carry 0.3-0.6%. Observed t50 of the fast bands is 13k-40k steps after t0 (predicted 30-350); slow bands arrive far "
    "earlier than predicted (t50 33-96k vs tau 0.17M-400M). So the slow change runs ALONG fast directions that track a moving equilibrium "
    "(quasi-static/adiabatic). It is not the relaxation of slow modes of a frozen kernel.",
    "[modes: what moves slowly] the contexts with the most slow-band (tau >= 1e5) change are word starts after a subject or name ('e friends. "
    "They |d', 'ving room. They |w', 'small town. The |s', 'n the tree. Tim |t', ' named Tim. Tim |l', 'a cat named |F'): previous-word "
    "-> next-word prediction and name priming. Top 10% of contexts hold 48-57% of that change.",
    "[Lanczos, parameter side, eps 0.1 @25k] full-objective Gauss-Newton on 8192 train windows (all 16 positions), with the 3072-dim exact "
    "gauge orbit projected out (O(64) state gauge + GL input leg fixing the constant channel + softmax B-shift; u^T F u ~ 1e-16 on the gauge, "
    "gradient share in the gauge 2e-15). lambda_max 107 (eta lambda 2.15); 205 converged Ritz pairs down to lambda 2.3 (tau 22 steps). "
    "These hold 97% of the gradient but only 0.01-0.04% of the later displacement theta(t) - theta(25k). The frozen-kernel prediction "
    "a_k(t) has cos 0.02-0.09 with the observed projections. The top modes' A component lies 67% inside the top-32 Tucker bands of both "
    "state legs (36% inside 16; random 25%/6%). That matches the ~2/3 of copying kept by the rank-32 freeze.",
    # ---- EoS
    "[sharpness] the full-objective Hessian lambda_max (power iteration, 8192 windows) gives eta lambda = 1.97 (29k), 1.78 (101k), 1.56 (400k) "
    "at lr 0.02; GN agrees (2.22/1.80/1.54). At lr 0.01 at matched eta*t (58.3k) lambda_max is 187, eta lambda 1.87: sharpness doubles "
    "when lr halves (progressive sharpening to the edge of stability, sharpness adapts). The 4-6 quoted in the interim was the last-position-"
    "only GN, which over-weights the longest products; it is not the EoS test.",
    # ---- T2
    "[T2 memory length] g(t) = lambda1 - lambda2 (QR Lyapunov, 8k val bytes) at all checkpoints of 9 runs; l = 1/g. After the escape "
    "minimum (l 0.46 at 8k) l = 2.5 (30k), 3.15 (100k), 3.45 (200k), 3.83 (400k), 4.29 (1.2M, base). l grows LOGARITHMICALLY: 1.15-1.25 "
    "bytes per decade, R^2 0.97-0.98, vs R^2 0.88-0.95 for l^3 linear in t; d log l / d log t = 0.15 (l^3 law: 0.33). l^3 ~ t is refuted. "
    "eps collapse: an ABSOLUTE time shift collapses eps 0.03/0.01 onto 0.1 (rms 0.062/0.075 bytes, best shift 7k/15.5k; the escape-time shift "
    "4.5k/7.75k gives 0.071/0.095), whereas log(1/eps) rescaling fails (0.21/0.34). Rank-32 freezes (fix/rot) saturate at l = 2.6 "
    "(0.27 bytes/decade); rankfree tracks the free run (3.9 at 400k). Corpora: randnames/fixednames grow slower late (0.83-0.90 bytes/decade; "
    "l 3.55-3.57 at 400k vs 3.85).",
    # ---- T1 / M2
    "[T1 gate law] G_d = |grad_theta mean_c(bits_broken - bits_orig)|^2 (squared norm; debiased coherent part, and the per-context mean "
    "G_ind) for name-copy sets (d = 4-12) and previous-word letter-change sets (d = 3-14), ~28 checkpoints x 6 runs. Prediction: slope of "
    "log(G_d/d) vs d = -2g(t). Late it roughly holds for previous-word G_ind with no free parameter (base 668k -0.53 vs -0.49; randnames -0.52 vs -0.53; "
    "eps 0.03 305k -0.53 vs -0.55). The copy set is shallower (-0.3 to -0.5). But the time trend is OPPOSITE: as g falls the slope steepens "
    "(corr over time -0.88 to -0.99). At 20-60k the slopes are -0.2 to -0.4 vs predicted -0.9 to -1.3.",
    "[M2a annealed vs quenched] contraction of a one-letter state difference: -2g_ann = slope of ln E|dh_d|^2/|dh_0|^2 is shallower than the "
    "quenched slope (eps 0.1 400k: -0.50 vs -0.60) and close to -2g_lyap late (-0.50 vs -0.52). Early, though, g_ann is steep (-0.87 at 24k, "
    "-1.0 at 13-18k) while the gate slope is -0.37: the annealed exponent does NOT explain the flat early gate (refuted).",
    "[M2b scale channel] G_d split by stop-gradient: the h-channel (through the normalised state only) has slope -0.40 (18k) -> -0.58 (late), "
    "and the lg-channel (through the accumulated log-norm scale only) -0.24 -> -0.42. The lg channel is NOT d-flat, and its magnitude GROWS "
    "(~1.6e3 -> 5.7e3, ~30% of the h channel late) instead of shrinking >= 1 decade: the scale-channel explanation is refuted. Neither channel "
    "has slope -2g_ann early.",
    "[M2c reward-decay law] kappa from n-gram conditional-entropy decrements (k = 3-9 bytes) = 0.53 nats/byte. kappa*a from the l law "
    "l = l0 + ln(t - t_esc)/(kappa a): 2.03-2.13 (4 runs); from log(dl/dt) vs l: 2.25-2.68 (R^2 0.92-0.96: log(dl/dt) IS linear in l). But the "
    "measured exploited depth a = d_half / l (largest d where previous-word cost >= half its max) is 1.26-1.49, so kappa*a = 0.67-0.80, a "
    "factor ~3 short of 2.0. The functional form holds; the constant built from data entropy and exploited depth does not (partial refutation).",
    # ---- T4/T5
    "[T4 gauge] theta(400k) - theta(100.7k) projected on the exact gauge tangent: 3.0% (tangent at 100.7k) / 10.8% (at 400k) of |dtheta|^2. "
    "The Lanczos projections show the same thing (gauge share 3-7% of theta(t) - theta(25k)). The late Gramian rotation is real motion, not orbit drift.",
    "[T5 shared rates] post-cascade window 20k-400k: three SHARED time constants fit bpb/reset/gain4/priming as well as free ones (eps 0.1 "
    "taus 8.6k/37k/460k: R^2 0.999/0.999/0.996/0.971; eps 0.03 and 0.01 similar, with the slowest tau 0.1-0.4M). One shared tau does not "
    "fit (free single taus differ: bpb 25k, reset 57k, gain 46k, priming 300k). A quadratic in log t fits equally well (0.97-0.999): a continuum "
    "of rates, as the GN spectrum shows, not a few modes. Per-context loss curves (1000 contexts): shared-3-tau median R^2 0.76-0.86. "
    "Opposite-signed fast/slow amplitudes in 56-68% of contexts (harm-then-recover-like).",
    # ---- M3
    "[M3 nudge] at 100.7k, A's in-state leg was multiplied by 1 + 0.04 (I - m m^T) (m = mean state): g 0.317 -> 0.286 (l 3.16 -> 3.50, the free "
    "run's ~300k value). Then trained with the same batches as a dense free replay. Prediction F = F*(g): gain4/priming jump to the 200k "
    "values (0.278/0.187) within 2-5k steps. Observed: gain4 and loss unchanged (diff 0.000 +- 0.001), priming +0.005 +- 0.01 (noise), "
    "reset +0.045 at once (mechanical) decaying to +0.015 by 20k. The extra memory is ERASED by training: l 3.50 -> 3.30 (1k) -> 3.19 (3k), "
    "back to the free value by ~4k. So g/l is a FAST, slaved coordinate here, not the slow variable that gates the function (refuted).",
    "[M3 clamp] A and emb frozen 100.7k -> 110.7k (transfer dynamics fixed, so l is fixed exactly), B and h0 train, then released to 120.7k. "
    "Loss flattens within 250 steps (1.315 -> 1.312, flat; the free run reaches 1.309 at 110.7k). Reset is frozen (by construction); gain4 "
    "-0.002 and priming within noise vs free (the free run itself moves little in 10k steps at 100k: low power). After release the gap does not "
    "close in 10k steps (bpb +0.006). Consistent with the readout being fast and at equilibrium, and all slow change living in A/emb; "
    "it does not discriminate between slow variables.",
]


# ============================================================================ M2: annealed contraction, gate split by channel (CPU)
def _fwd_split(p, X, mode):
    """logits at the last position; mode 'full' | 'h' (stop-gradient through the accumulated log-norm scale s) |
    'lg' (stop-gradient through the final normalised state h_T; gradient flows only via the scale s = sum log-norms)."""
    import jax
    import jax.numpy as jnp
    leaf = jnp.concatenate([jnp.ones(X.shape + (1,)), p["emb"][X]], -1)
    ln = jnp.linalg.norm(leaf, axis=-1)
    leafn = leaf / ln[..., None]
    h = jnp.broadcast_to(p["h0"], (X.shape[0], p["h0"].shape[0]))
    lg = jnp.zeros(X.shape[0])

    def step(c, lt):
        h, lg = c
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, p["A"])
        vn = jnp.linalg.norm(v, axis=-1) + 1e-30
        return (v / vn[:, None], lg + jnp.log(vn)), h

    (h, lg), Hs = jax.lax.scan(step, (h, lg), jnp.swapaxes(leafn, 0, 1))
    s_ = jnp.clip(lg, -60.0, 60.0) + jnp.sum(jnp.log(ln), 1)
    if mode == "h":
        s_ = jax.lax.stop_gradient(s_)
    if mode == "lg":
        h = jax.lax.stop_gradient(h)
    return (h @ p["B"]) * jnp.exp(s_)[:, None]


def _states(p, X):
    import jax
    import jax.numpy as jnp
    leaf = jnp.concatenate([jnp.ones(X.shape + (1,)), p["emb"][X]], -1)
    leafn = leaf / jnp.linalg.norm(leaf, axis=-1, keepdims=True)
    h = jnp.broadcast_to(p["h0"], (X.shape[0], p["h0"].shape[0]))

    def step(h, lt):
        v = jnp.einsum("bi,bj,ijk->bk", h, lt, p["A"])
        h = v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-30)
        return h, h
    _, Hs = jax.lax.scan(step, h, jnp.swapaxes(leafn, 0, 1))
    return jnp.swapaxes(Hs, 0, 1)  # [B, T, chi]: state after consuming byte t


def m2(run, n_ck=14):
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    od = os.path.join(CACHE, "m2")
    os.makedirs(od, exist_ok=True)
    fn = os.path.join(od, f"{run}.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    pw = np.load(os.path.join(CACHE, "pw_sets.npz"))
    rng = np.random.default_rng(9)
    sel = np.sort(rng.choice(len(pw["J"]), 4000, replace=False))
    PX, PXb, PJ = pw["X"][sel], pw["Xb"][sel], pw["J"][sel]
    sets_ = {k: v for k, v in t1_sets(nmax=300).items() if k[0] == "prevword"}
    st = [s for s in ckpt_steps(run) if s >= 6000]  # same picks as t1(), every other one
    lt = np.log(st)
    pick = sorted({int(np.argmin(np.abs(lt - v))) for v in np.linspace(lt[0], lt[-1], 28)})[1::2]
    for i in pick:
        s = st[i]
        if str(s) in res:
            continue
        t0 = time.time()
        p = load_params(run, s)
        row = {}
        # (a) annealed vs quenched contraction of the state difference after a one-letter change
        Ho = np.asarray(_states(p, jnp.asarray(PX)), np.float64)
        Hb = np.asarray(_states(p, jnp.asarray(PXb)), np.float64)
        dn = np.linalg.norm(Ho - Hb, axis=-1)  # [N, 16]
        lnr = {d: [] for d in range(1, 15)}
        for b in range(len(PJ)):
            j = PJ[b]
            for d in range(1, 16 - j):
                lnr[d].append(2 * (np.log(dn[b, j + d] + 1e-30) - np.log(dn[b, j] + 1e-30)))
        row["lnE_ratio"] = {d: float(np.log(np.mean(np.exp(np.array(v))))) for d, v in lnr.items() if len(v) >= 50}
        row["E_lnratio"] = {d: float(np.mean(v)) for d, v in lnr.items() if len(v) >= 50}
        # (b) gate G_d split by channel
        flat, unrav = ravel_pytree(p)
        for mode in ("h", "lg"):
            def dl(q, x, xb, y):
                pp = unrav(q)
                lo = jax.nn.log_softmax(_fwd_split(pp, x[None], mode)[0])
                lb = jax.nn.log_softmax(_fwd_split(pp, xb[None], mode)[0])
                return (lo[y] - lb[y]) / LN2
            pe = jax.jit(jax.vmap(jax.grad(dl), in_axes=(None, 0, 0, 0)))
            for (nm, dd), (X, Xb, Y) in sets_.items():
                G = jnp.concatenate([pe(flat, jnp.asarray(X[a:a + 150]), jnp.asarray(Xb[a:a + 150]), jnp.asarray(Y[a:a + 150]))
                                     for a in range(0, len(X), 150)])
                gm = G.mean(0)
                n = len(X)
                row[f"{mode}_{dd}"] = dict(n=n, G_coh=float(jnp.sum(gm ** 2)), G_ind=float(jnp.mean(jnp.sum(G ** 2, 1))))
        res[str(s)] = row
        json.dump(res, open(fn, "w"))
        log(run, s, f"m2 {time.time() - t0:.0f}s")


def an_m2():
    od = os.path.join(CACHE, "m2")
    t1d = os.path.join(CACHE, "t1")
    out = {}
    for fn in sorted(os.listdir(od)):
        run = fn[:-5]
        R = json.load(open(os.path.join(od, fn)))
        T1 = json.load(open(os.path.join(t1d, fn))) if os.path.exists(os.path.join(t1d, fn)) else {}
        gl = _lyap_interp(run)
        rows = []
        for s in sorted(R, key=int):
            r = R[s]
            ds = np.array(sorted(int(d) for d in r["lnE_ratio"]))
            lE = np.array([r["lnE_ratio"][str(d)] for d in ds])
            El = np.array([r["E_lnratio"][str(d)] for d in ds])
            m = (ds >= 3)
            row = dict(step=int(s), g_lyap=gl(int(s)),
                       slope_lnE_ratio=float(np.polyfit(ds[m], lE[m], 1)[0]),  # = -2 g_ann
                       slope_E_lnratio=float(np.polyfit(ds[m], El[m], 1)[0]),  # = -2 g_quenched
                       g_ann_d={int(d): float(-v / (2 * d)) for d, v in zip(ds, lE)})
            for mode in ("h", "lg"):
                dd, Gc, Gi = [], [], []
                for d in range(3, 15):
                    k = f"{mode}_{d}"
                    if k in r:
                        n = r[k]["n"]
                        dd.append(d)
                        Gc.append((n * r[k]["G_coh"] - r[k]["G_ind"]) / (n - 1))
                        Gi.append(r[k]["G_ind"])
                dd, Gc, Gi = map(np.array, (dd, Gc, Gi))
                ok = Gc > 0
                row[f"{mode}_slope_logGind_over_d"] = float(np.polyfit(dd, np.log(Gi / dd), 1)[0])
                row[f"{mode}_slope_logGcoh_over_d"] = float(np.polyfit(dd[ok], np.log(Gc[ok] / dd[ok]), 1)[0]) if ok.sum() >= 4 else None
                row[f"{mode}_Gind_mean"] = float(Gi.mean())
                row[f"{mode}_Gind_d3_d14"] = [float(Gi[0]), float(Gi[-1])]
            if s in T1:
                row["full_slope_logGind_over_d"] = float(np.polyfit(np.arange(3, 15), np.log(np.array([T1[s][f"prevword_{d}"]["G_ind"] for d in range(3, 15)]) / np.arange(3, 15)), 1)[0])
            rows.append(row)
        out[run] = rows
    return out


def an_m2c():
    """M2(c): kappa from n-gram conditional-entropy decrements; kappa*a from the l(t) law and from log(dl/dt) vs l; exploited
    depth a = d_half / l from the previous-word cost profile (T1); kernel drift per doubling vs 1/l^2."""
    z = np.load(os.path.join(NLCACHE, "data_side.npz"))
    H = z["ngbits_main"].mean(1)
    dH = H[:-1] - H[1:]  # decrement from k-1 -> k bytes, k = 1..9
    k = np.arange(1, 10)
    m = k >= 3
    kappa = float(-np.polyfit(k[m], np.log(dH[m]), 1)[0])
    out = dict(ngram_bits_k=H.round(4).tolist(), dH=dH.round(4).tolist(), kappa_nats_per_byte_k3to9=kappa,
               kappa_k4to9=float(-np.polyfit(k[k >= 4], np.log(dH[k >= 4]), 1)[0]))
    L = an_lyap()["runs"]
    for run in (RUNS["0.1"], RUNS["0.03"], RUNS["0.01"], "r3_c_base"):
        r = L[run]
        st, l = np.array(r["steps"]), np.array(r["ell"])
        te = r["t_escape_minell"]
        mm = st >= max(30000, te + 15000)
        x = np.log(st[mm] - te)
        c = np.polyfit(x, l[mm], 1)
        # dl/dt on a smoothed log grid
        grid = np.exp(np.linspace(np.log(st[mm][0]), np.log(st[mm][-1]), 25))
        ls = np.array([np.mean(l[(st > g / 1.25) & (st < g * 1.25)]) for g in grid])
        dl = np.gradient(ls, grid)
        ok = dl > 0
        c2 = np.polyfit(ls[ok], np.log(dl[ok]), 1)
        o = dict(kappa_a_from_l_law=float(1 / c[0]), bytes_per_efold=float(c[0]),
                 kappa_a_from_log_dldt_vs_l=float(-c2[0]),
                 log_dldt_vs_l_r2=float(np.corrcoef(ls[ok], np.log(dl[ok]))[0, 1] ** 2), n_pos=int(ok.sum()))
        # exploited depth from T1 previous-word cost profile
        t1f = os.path.join(CACHE, "t1", f"{run}.json")
        if os.path.exists(t1f):
            T1 = json.load(open(t1f))
            aa = []
            for s_ in sorted(T1, key=int):
                if int(s_) < 30000:
                    continue
                cost = np.array([T1[s_].get(f"prevword_{d}", {}).get("cost", np.nan) for d in range(3, 15)])
                mx = np.nanmax(cost)
                dh = max([d for d, cc in zip(range(3, 15), cost) if cc >= 0.5 * mx] or [np.nan])
                le = float(np.interp(np.log(int(s_)), np.log(st), l))
                aa.append(dict(step=int(s_), d_half=dh, ell=le, a=dh / le))
            o["exploited_depth"] = aa
            o["a_median"] = float(np.nanmedian([x["a"] for x in aa]))
            o["kappa_times_a"] = kappa * o["a_median"]
        out[run] = o
    # kernel drift per doubling vs 1/l^2 (geometric mid-time of each interval)
    try:
        K = an_kernel_drift_only()
        for key, rows in K.items():
            run = key.split(":")[0]
            r = L[run]
            st, l = np.array(r["steps"]), np.array(r["ell"])
            pr = [1 / np.interp(np.log(np.sqrt(x["t0"] * x["t1"])), np.log(st), l) ** 2 for x in rows]
            out.setdefault("drift_vs_inv_l2", {})[key] = dict(
                obs_rel=[x["rel_fro"] / rows[0]["rel_fro"] for x in rows], pred_rel=[p / pr[0] for p in pr],
                t=[(x["t0"], x["t1"]) for x in rows])
    except Exception as ex:
        out["drift_vs_inv_l2"] = repr(ex)
    return out


def an_kernel_drift_only():
    out = {}
    for run, sts in _kfiles().items():
        rows = []
        for a, b in zip(sts[:-1], sts[1:]):
            K0 = _kload(run, a)["K_ref"].astype(np.float64)
            K1 = _kload(run, b)["K_ref"].astype(np.float64)
            n = NG * MDIR
            rows.append(dict(t0=a, t1=b, rel_fro=float(np.linalg.norm(K1[:n, :n] - K0[:n, :n]) / np.linalg.norm(K0[:n, :n]))))
        out[f"{run}:ref"] = rows
    return out


def _trajmet(pattern):
    od = os.path.join(CACHE, "traj")
    fns = [fn for fn in os.listdir(od) if fn.endswith("_met.json") and pattern in fn]
    if not fns:
        return None
    met = json.load(open(os.path.join(od, fns[0])))
    R = {k: np.array([m[k] for m in met]) for k in ("step", "bpb", "reset", "gain4", "prime")}
    return R


def _lyap_series(run):
    fn = os.path.join(CACHE, "lyap", f"{run}.json")
    if not os.path.exists(fn):
        return None
    rows = json.load(open(fn))
    return np.array([r["step"] for r in rows], float), 1 / np.array([r["g"] for r in rows])


def an_lr():
    """M1: lr-scaling (same init and batch sequence as the eps 0.1 run, lr 0.02 / 0.01 / 0.005): collapse in eta*t?"""
    R02 = load_real(RUNS["0.1"])
    series = {0.02: dict(step=R02["steps"], **{k: R02[k] for k in ("bpb", "reset", "gain4", "prime")})}
    for lr in (0.01, 0.005):
        m = _trajmet(f"_nl_0_480000_lr{lr:g}_met")
        if m is not None:
            series[lr] = m
    out = dict(available=[str(k) for k in series])
    ell = {0.02: _lyap_series(RUNS["0.1"])}
    for lr in (0.01, 0.005):
        ell[lr] = _lyap_series(f"r3_slow_lr{lr:g}_eps0.1")
    # escape time in eta*t: first eval with bpb < 6.0
    esc = {}
    for lr, S_ in series.items():
        i = next((j for j in range(len(S_["bpb"])) if S_["bpb"][j] < 6.0), None)
        esc[lr] = float(S_["step"][i] * lr) if i is not None else None
    out["escape_eta_t"] = {str(k): v for k, v in esc.items()}
    ref = series[0.02]
    for lr, S_ in series.items():
        if lr == 0.02:
            continue
        o = {}
        et = S_["step"] * lr
        for shift in ("none", "escape"):
            dsh = (esc[lr] - esc[0.02]) if shift == "escape" and esc[lr] and esc[0.02] else 0.0
            x = et - dsh
            m = (x >= 0.02 * 25000) & (x <= ref["step"][-1] * 0.02)
            for k in ("bpb", "reset", "gain4", "prime"):
                yr = np.interp(np.log(x[m]), np.log(ref["step"] * 0.02), ref[k])
                o[f"{shift}_{k}_rms_diff"] = float(np.sqrt(np.mean((S_[k][m] - yr) ** 2)))
                o[f"{shift}_{k}_mean_diff"] = float(np.mean(S_[k][m] - yr))
            if ell.get(lr) is not None and m.sum() > 0:
                st, l = ell[lr]
                xl = st * lr - dsh
                ml = (xl >= 0.02 * 25000) & (xl <= ell[0.02][0][-1] * 0.02)
                if ml.sum() == 0:
                    continue
                lr_ = np.interp(np.log(xl[ml]), np.log(ell[0.02][0] * 0.02), ell[0.02][1])
                o[f"{shift}_ell_rms_diff"] = float(np.sqrt(np.mean((l[ml] - lr_) ** 2)))
                o[f"{shift}_ell_max_absdiff"] = float(np.max(np.abs(l[ml] - lr_)))
                o[f"{shift}_ell_mean_diff"] = float(np.mean(l[ml] - lr_))
        o["eta_t_max"] = float(et[-1])
        # values at matched eta*t points
        pts = [0.02 * t for t in (29150, 60950, 100700, 200000, 400000) if 0.02 * t <= et[-1]]
        o["at_eta_t"] = {f"{p:g}": {k: [float(np.interp(p, ref["step"] * 0.02, ref[k])), float(np.interp(p, et, S_[k]))]
                                    for k in ("bpb", "reset", "gain4", "prime")} for p in pts}
        if ell.get(lr) is not None:
            for p in pts:
                o["at_eta_t"][f"{p:g}"]["ell"] = [float(np.interp(p, ell[0.02][0] * 0.02, ell[0.02][1])),
                                                  float(np.interp(p, ell[lr][0] * lr, ell[lr][1]))]
        out[f"lr{lr:g}"] = o
    hs = {}
    for run in (RUNS["0.1"], "r3_slow_lr0.01_eps0.1", "r3_slow_lr0.005_eps0.1"):
        fn = os.path.join(CACHE, "lanczos", f"hess_{run}.json")
        if os.path.exists(fn):
            h = json.load(open(fn))
            hs[run] = {st: dict(eta_t=float(int(st) * v.get("lr", LR)), eta_lam_hess=v["eta_lam"], eta_lam_gn=v.get("eta_gn_lam")) for st, v in h.items()}
    out["sharpness"] = hs
    return out


def an_m3():
    """M3: nudge (g lowered by 0.031 at 100.7k) and clamp (A, emb frozen 100.7k -> 110.7k, then released) vs a dense free replay."""
    free = _trajmet("_nl_100700_120700_dense_met")
    nud = _trajmet("r3_slow_nudge100k_nl_100700_120700_met")
    cl = _trajmet("_nl_100700_120700_clampAemb_met")
    R = load_real(RUNS["0.1"])
    ref200 = {k: float(np.interp(200000, R["steps"], R[k])) for k in ("bpb", "reset", "gain4", "prime")}
    ref100 = {k: float(np.interp(100700, R["steps"], R[k])) for k in ("bpb", "reset", "gain4", "prime")}
    out = dict(real_at_100k=ref100, real_at_200k=ref200)
    for nm, S_ in (("nudge", nud), ("clamp", cl), ("free", free)):
        if S_ is None:
            continue
        o = dict(steps=S_["step"].tolist(), **{k: np.round(S_[k], 4).tolist() for k in ("bpb", "reset", "gain4", "prime")})
        L = _lyap_series({"nudge": "r3_slow_nudge100k", "clamp": "r3_slow_clamp100k", "free": "r3_slow_free100k"}[nm])
        if L is not None:
            o["ell_steps"], o["ell"] = L[0].tolist(), np.round(L[1], 4).tolist()
        if free is not None and nm != "free":
            for k in ("bpb", "reset", "gain4", "prime"):
                o[f"minus_free_{k}"] = np.round(S_[k] - np.interp(S_["step"], free["step"], free[k]), 4).tolist()
        out[nm] = o
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep()
    elif cmd == "kernel":
        kernel(sys.argv[2], [int(s) for s in sys.argv[3:]])
    elif cmd == "traj":
        a = sys.argv[2:]
        budget = float(a[a.index("--budget") + 1]) if "--budget" in a else 1100.0
        seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
        lr = float(a[a.index("--lr") + 1]) if "--lr" in a else LR
        save = a[a.index("--save") + 1] if "--save" in a else None
        extra = [int(x) for x in a[a.index("--evals") + 1].split(",")] if "--evals" in a else []
        freeze = a[a.index("--freeze") + 1].split(",") if "--freeze" in a else ()
        until = int(a[a.index("--until") + 1]) if "--until" in a else 0
        tagx = a[a.index("--tag") + 1] if "--tag" in a else ""
        done = traj(a[0], a[1], int(a[2]), int(a[3]), budget, seed, lr, save, extra, freeze, until, tagx)
        sys.exit(0 if done else 3)
    elif cmd == "real":
        run = sys.argv[2]
        steps = [int(s) for s in sys.argv[3:]] or ckpt_steps(run)
        real(run, steps)
    elif cmd == "analyse":
        analyse()
    elif cmd == "m2":
        m2(sys.argv[2])
    elif cmd == "lyap":
        lyap_all(sys.argv[2:] or LYAP_RUNS)
    elif cmd == "t1":
        t1(sys.argv[2:] or T1_RUNS)
    elif cmd == "lanczos":
        a = sys.argv[2:]
        lanczos_run(a[0], int(a[1]), n_iter=int(a[2]) if len(a) > 2 else 400)
    elif cmd == "hess":
        lanczos_run(sys.argv[2], 0, hess_steps=[int(s) for s in sys.argv[3:]])
    elif cmd == "gaugebasis":
        os.makedirs(os.path.join(CACHE, "lanczos"), exist_ok=True)
        np.save(os.path.join(CACHE, "lanczos", f"gauge_{sys.argv[2]}_{sys.argv[3]}.npy"),
                gauge_basis({k: np.load(os.path.join(RESULTS, sys.argv[2], f"ckpt_{sys.argv[3]}.npz"))[str(i)] for i, k in enumerate(("A", "B", "emb", "h0"))}).astype(np.float32))
    elif cmd == "gauge":
        print(json.dumps(gauge_fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))))
    else:
        raise SystemExit(__doc__)
