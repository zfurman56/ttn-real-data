"""How structure emerges over training, under two optimisers (report 2, part "emergence").

Runs (see run_sweeps.py:g_emg_final): the chi=64 uniform-MPS log-loss LM and the chi=16 shared-per-level MNIST tree, each trained
(A) with Adam from the copy init (report 1's recipe) and (B) with plain SGD from a small random init moved to the min-norm gauge.
Per checkpoint we measure, labelled by gauge:
  trained gauge : Tucker (mode-n unfolding) spectra of every core; input-leg Tucker byte scores (chain)
  min-norm gauge: total norm at the min-norm point (warm-started from the previous checkpoint's gauge), its Tucker spectra
                  (every ~4th checkpoint); per-bond imbalance Gramians Q (Q = 0 exactly at the min-norm point; Q is conserved
                  by gradient flow, so it is the conservation check for SGD)
  gauge-free    : val loss, per-target-byte loss / per-class accuracy, eigenvalues of M_x, Hankel singular values (chain)

python structure_emergence.py [run_key ...] [--test]   -> report2/data/emergence.json  (per-run caches in report2/data/_emg/)
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import analysis as A
import gauge as GA
import models as M
import train as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report2", "data", "emergence.json")
CACHE = os.path.join(HERE, "report2", "data", "_emg")
RUNS = {"chain_adam": "emg_chain_adam", "chain_sgd": "emg_chain_sgd", "img_adam": "emg_img_adam", "img_sgd": "emg_img_sgd",
        # controls for the optimiser-vs-init confound: Adam from the SGD runs' small balanced init; SGD from the copy init
        "chain_adam_bal": "emg_chain_adam_bal", "img_adam_bal": "emg_img_adam_bal", "chain_sgd_copy": "emg_chain_sgd_copy"}
SGD_RUNS = ("chain_sgd", "img_sgd", "chain_sgd_copy")
N_VAL_TXT, N_VAL_IMG, N_PREFIX, N_EIG_BYTES, N_LOSS_BYTES, N_DIRS = 20000, 5000, 1000, 15, 30, 4
CHAIN_AFFINE = True  # chain min-norm uses the affine input-leg gauge (the SGD init was balanced with the linear one)
MIN_EVERY = 4  # Tucker spectra in the min-norm gauge every MIN_EVERY-th checkpoint (+ the last)


# ---------------------------------------------------------------------------------------------- small helpers
def ckpt_steps(name):
    d = os.path.join(T.RESULTS, name)
    return sorted(int(f[5:-4]) for f in os.listdir(d) if f.startswith("ckpt_") and f.endswith(".npz"))


def load_ckpt(run, step):
    z = np.load(os.path.join(T.RESULTS, run["cfg"]["name"], f"ckpt_{step}.npz"))
    leaves, treedef = jax.tree_util.tree_flatten(run["p"])
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)]) for i in range(len(leaves))])


def tucker(W):
    """Mode-n unfolding singular values and left singular vectors of a 3-tensor."""
    W = np.asarray(W, np.float64)
    out = []
    for m in range(3):
        U, s, _ = np.linalg.svd(np.moveaxis(W, m, 0).reshape(W.shape[m], -1), full_matrices=False)
        out.append((s, U))
    return out


def tucker_reconstruct(W, Us):
    G = np.einsum("abc,ai,bj,ck->ijk", W, *Us)
    return np.einsum("ijk,ai,bj,ck->abc", G, *Us)


def sv(Mx):
    return np.linalg.svd(np.asarray(Mx, np.float64), compute_uv=False)


def rnd(x):
    """Plain lists, 4 significant digits, no NaN/inf (-> None)."""
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    if isinstance(x, np.ndarray):
        return rnd(x.tolist())
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return float(f"{x:.4g}") if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


# ---------------------------------------------------------------------------------------------- gauge pieces
def centre_B(p):
    """Remove the softmax-invisible row means of B (log-loss chain): part of the min-norm point."""
    return {**p, "B": p["B"] - jnp.mean(p["B"], 1, keepdims=True)}


def chain_Q(p):
    """Imbalance Gramians of the chain (dN/dX at X = 0 for the gauge S = exp(X/2): dN = tr(X Q)).
    state bond: Q_S = sum_j (A_j^T A_j - A_j A_j^T) + h0^T h0 - B B^T ; input leg: Q_T = emb^T emb - G_A[1:, 1:]."""
    A_, h0, B, E = (np.asarray(p[k], np.float64) for k in ("A", "h0", "B", "emb"))
    P = np.einsum("ijk,ijl->kl", A_, A_) + np.outer(h0, h0)  # terms that grow with S
    N = np.einsum("ijk,ljk->il", A_, A_) + B @ B.T  # terms that shrink
    GA_ = np.einsum("ijk,ilk->jl", A_, A_)[1:, 1:]
    return [("state", P - N, P, N), ("input", E.T @ E - GA_, E.T @ E, GA_)]


def chain_Dc(p):
    """Charge of the embedding translation e -> e + c (affine input-leg gauge): D_c = sum_x e_x - sum_ik A[i,0,k] A[i,1:,k]."""
    A_, E = np.asarray(p["A"], np.float64), np.asarray(p["emb"], np.float64)
    return E.sum(0) - np.einsum("ik,ilk->l", A_[:, 0], A_[:, 1:])


def tree_Q(p, tree, const):
    """Per-bond imbalance Gramians of a balanced tree with cores shared per stage (one gauge per stage output + leaf map):
    Q_s = Gram_out(W_s) - Gram_in_left(W_{s+1}) - Gram_in_right(W_{s+1}); Q_leaf = emb^T emb - [Gram_in(W_0)] on the
    non-constant channels."""
    Ws = [np.asarray(W, np.float64) for W in p["cores"]]
    Ws = [W[0] if W.ndim == 4 else W for W in Ws]
    for W in p["cores"][:-1]:
        assert W.ndim == 3, "tree_Q assumes cores shared per stage"
    E = np.asarray(p["emb"], np.float64)
    gin = lambda W: np.einsum("ajc,bjc->ab", W, W) + np.einsum("iac,ibc->ab", W, W)
    gout = lambda W: np.einsum("ijc,ijd->cd", W, W)
    c0 = 1 if const else 0
    out = [("leaf", E.T @ E - gin(Ws[0])[c0:, c0:], E.T @ E, gin(Ws[0])[c0:, c0:])]
    for s in range(len(Ws) - 1):
        out.append((f"stage{s}", gout(Ws[s]) - gin(Ws[s + 1]), gout(Ws[s]), gin(Ws[s + 1])))
    return out


def q_autodiff_chain(p):
    """Same Q via autodiff of the parameter norm along gauge.chain_apply (sanity test)."""
    chi, d1 = p["A"].shape[0], p["emb"].shape[1]

    def f(X, Y):
        return GA.chain_norm(GA.chain_apply(p, GA._expm_sym(X), GA._expm_sym(X, -1), GA._expm_sym(Y), GA._expm_sym(Y, -1)))
    gX, gY = jax.grad(f, argnums=(0, 1))(jnp.zeros((chi, chi)), jnp.zeros((d1, d1)))
    return np.asarray(gX), np.asarray(gY)


def q_autodiff_tree(p, tree, const):
    var_of, nvar, _ = GA._tree_gauge_vars(tree, p)
    chi = p["cores"][0].shape[-2]
    sizes = [chi - 1 if const else chi] + [chi] * (nvar - 1)

    def f(Xs):
        return GA.tree_norm(GA.tree_apply(p, tree, [GA._expm_sym(X) for X in Xs], [GA._expm_sym(X, -1) for X in Xs], const))
    return [np.asarray(g) for g in jax.grad(f)([jnp.zeros((s, s)) for s in sizes])]


class MinNorm:
    """gauge.min_norm_chain / min_norm_tree with the same objective, parametrisation (S = exp(X/2), X symmetric; affine input
    leg for the chain) and stopping rule as gauge._lbfgs, but with the model passed as a jit argument, so the L-BFGS step is
    compiled once per run instead of once per checkpoint (gauge.py closes over p)."""

    def __init__(self, kind, p, tree=None, const=True, affine=False, iters=2000, tol=1e-9):
        import optax
        self.kind, self.tree, self.const, self.affine, self.iters, self.tol = kind, tree, const, affine, iters, tol
        if kind == "chain":
            chi, d1 = p["A"].shape[0], p["emb"].shape[1]
            n1, n2 = GA._nsym(chi), GA._nsym(d1)
            self.nv = n1 + n2 + (d1 if affine else 0)

            def unpack(v):
                X, Y = GA._sym_from_vec(v[:n1], chi), GA._sym_from_vec(v[n1:n1 + n2], d1)
                return GA._expm_sym(X), GA._expm_sym(X, -1), GA._expm_sym(Y), GA._expm_sym(Y, -1), (v[n1 + n2:] if affine else None)
            self.apply = lambda p, v: GA.chain_apply(p, *unpack(v))
            self.norm = GA.chain_norm
        else:
            var_of, nvar, _ = GA._tree_gauge_vars(tree, p)
            chi = p["cores"][0].shape[-2]
            sizes = [chi - 1 if const else chi] + [chi] * (nvar - 1)
            offs = np.cumsum([0] + [GA._nsym(z) for z in sizes])
            self.nv = int(offs[-1])
            assert not affine

            def unpack(v):
                Xs = [GA._sym_from_vec(v[offs[i]:offs[i + 1]], z) for i, z in enumerate(sizes)]
                return [GA._expm_sym(X) for X in Xs], [GA._expm_sym(X, -1) for X in Xs]
            self.apply = lambda p, v: GA.tree_apply(p, tree, *unpack(v), const)
            self.norm = GA.tree_norm
        self.unpack = unpack
        opt = optax.lbfgs()

        @jax.jit
        def step(v, state, p):
            fv = lambda v: self.norm(self.apply(p, v))
            val, g = optax.value_and_grad_from_state(fv)(v, state=state)
            upd, state = opt.update(g, state, v, value=val, grad=g, value_fn=fv)
            return optax.apply_updates(v, upd), state, val, jnp.linalg.norm(g)
        self.step, self.opt = step, opt
        self.fin = jax.jit(lambda p, v: (self.apply(p, v), self.norm(self.apply(p, v))))

    def __call__(self, p):
        v = jnp.zeros(self.nv)
        state, prev = self.opt.init(v), None
        for _ in range(self.iters):
            v, state, val, gn = self.step(v, state, p)
            val = float(val)
            if prev is not None and abs(prev - val) <= self.tol * max(1.0, abs(val)) and float(gn) < 1e-5 * max(1.0, abs(val)):
                break
            prev = val
        pm, nm = self.fin(p, v)
        u = self.unpack(v)
        if self.kind == "chain":
            g = [np.asarray(u[0]), np.asarray(u[2]), np.asarray(u[4]) if self.affine else np.zeros(u[2].shape[0])]
        else:
            g = [np.asarray(S) for S in u[0]]
        return pm, float(nm), g


def min_norm_warm(p, prev, solver):
    """Min-norm gauge started from the previous checkpoint's gauge (prev = list of gauge matrices or None).
    Returns (p_min, norm_min, gauges relative to p)."""
    if solver.kind == "chain":  # affine input-leg gauge (e -> e T + c); composite of (T1, c1) then (T2, c2) is (T1 T2, c1 T2 + c2)
        if prev is not None:
            S, T_, c_ = prev
            p = GA.chain_apply(p, jnp.asarray(S), jnp.asarray(np.linalg.inv(S)), jnp.asarray(T_), jnp.asarray(np.linalg.inv(T_)),
                               jnp.asarray(c_))
        pm, nmin, g = solver(p)
        if prev is not None:
            g = [prev[0] @ g[0], prev[1] @ g[1], prev[2] @ g[1] + g[2]]
        return pm, nmin, g
    if prev is not None:
        p = GA.tree_apply(p, solver.tree, [jnp.asarray(S) for S in prev], [jnp.asarray(np.linalg.inv(S)) for S in prev], solver.const)
    pm, nmin, g = solver(p)
    if prev is not None:
        g = [a @ b for a, b in zip(prev, g)]
    return pm, nmin, g


# ---------------------------------------------------------------------------------------------- per-checkpoint measures
def core_spectra(p, kind):
    """Tucker spectra of every core (+ singular values of the leaf map / output map) -> {name: {mode: s}}."""
    out = {}
    if kind == "chain":
        tk = tucker(p["A"])
        out["A"] = {"left": tk[0][0], "input": tk[1][0], "right": tk[2][0]}
        out["emb"] = {"sv": sv(p["emb"])}
        out["B"] = {"sv": sv(p["B"] - jnp.mean(p["B"], 1, keepdims=True))}  # centred over output bytes
        return out, tk
    for s, W in enumerate(p["cores"]):
        W = W[0] if W.ndim == 4 else W
        tk = tucker(W)
        out[f"stage{s}"] = {"left": tk[0][0], "right": tk[1][0], "out": tk[2][0]}
    out["emb"] = {"sv": sv(p["emb"])}
    return out, None


def frequent_ngrams(arr, k, count):
    a = arr[:20_000_000].astype(np.int64)
    V = int(a.max()) + 1
    code = np.zeros(len(a) - k + 1, np.int64)
    for i in range(k):
        code = code * V + a[i:len(a) - k + 1 + i]
    u, c = np.unique(code, return_counts=True)
    top = u[np.argsort(-c)[:count]]
    out = np.zeros((len(top), k), np.int32)
    for i in range(k - 1, -1, -1):
        out[:, i] = top % V
        top = top // V
    return out


class ChainProbe:
    def __init__(self, run):
        self.run = run
        task = run["task"]
        arrs, meta = T.D.load_text()
        self.vocab = meta["vocab"]
        self.X, self.y = task["evset"]("val", N_VAL_TXT)
        uni = task["unigram"]
        self.freq = uni
        self.loss_bytes = np.argsort(-uni)[:N_LOSS_BYTES]
        self.eig_bytes = np.argsort(-uni)[:N_EIG_BYTES]
        self.prefixes = frequent_ngrams(arrs["train"], 8, N_PREFIX)
        self.pred = jax.jit(lambda p, x: M.mpslm_apply(p, x, all_positions=False))

    def predict(self, p, X, bs=5000):
        return np.concatenate([np.asarray(self.pred(p, X[i:i + bs])) for i in range(0, len(X), bs)])

    def measure(self, p, tk):
        F = self.predict(p, self.X)
        m = T.metrics(F, self.y, len(self.vocab), kind="ce")
        Z = F - F.max(1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        nll = -lp[np.arange(len(self.y)), self.y] / np.log(2)
        byte_bits = [float(nll[self.y == b].mean()) if np.any(self.y == b) else None for b in self.loss_bytes]
        # eigenvalues of the per-byte transfer matrices (gauge-free), normalised by the spectral radius
        A_, E = np.asarray(p["A"], np.float64), np.asarray(p["emb"], np.float64)
        eig_re, eig_im, rad = [], [], []
        for b in self.eig_bytes:
            leaf = np.concatenate([[1.0], E[b]])
            ev = np.linalg.eigvals(np.einsum("j,ijk->ik", leaf, A_))
            ev = ev[np.argsort(-np.abs(ev))]
            r = np.abs(ev[0])
            rad.append(r)
            eig_re.append(ev.real / r)
            eig_im.append(ev.imag / r)
        # input-leg Tucker directions (trained gauge) -> per-byte scores leaf(x) . u_k
        U1 = tk[1][1][:, :N_DIRS]
        leaves = np.concatenate([np.ones((E.shape[0], 1)), E], 1)
        scores = (leaves @ U1).T  # [N_DIRS, V]
        # Hankel: centred logits after each frequent 8-byte prefix (gauge-free)
        H = self.predict(p, self.prefixes)
        H = H - H.mean(1, keepdims=True)
        hs = sv(H)
        hs_dc = sv(H - H.mean(0, keepdims=True))
        return dict(val_bpb=m["bpb"], val_acc=m["acc"], byte_bits=byte_bits, eig_re=np.array(eig_re), eig_im=np.array(eig_im),
                    eig_radius=np.array(rad), byte_scores=scores, hankel_sv=hs, hankel_sv_dc=hs_dc)


class ImgProbe:
    def __init__(self, run):
        self.run = run
        task = run["task"]
        self.Xv, self.yv = task["evset"]("val", N_VAL_IMG)
        self.Xt, self.yt = task["evset"]("test", 10000)
        self.pred = jax.jit(run["predict"])

    def predict(self, p, X, bs=2500):
        return np.concatenate([np.asarray(self.pred(p, X[i:i + bs])) for i in range(0, len(X), bs)])

    def measure(self, p, tk):
        Fv = self.predict(p, self.Xv)
        mv = T.metrics(Fv, self.yv, 10)
        Ft = self.predict(p, self.Xt)
        pt = Ft.argmax(1)
        cls = [float(np.mean(pt[self.yt == c] == c)) for c in range(10)]
        return dict(val_loss=0.5 * mv["brier"], val_brier=mv["brier"], val_acc=mv["acc"], test_acc=float(np.mean(pt == self.yt)),
                    class_acc=cls)


# ---------------------------------------------------------------------------------------------- per run
def analyse_run(key):
    name = RUNS[key]
    kind = "chain" if key.startswith("chain") else "img"
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, f"{key}.json")
    gcache = os.path.join(CACHE, f"{key}_gauges.npz")
    done = json.load(open(cache)) if os.path.exists(cache) else {"per": {}}
    run = A.load_run(name)
    tree, const = run["tree"], run["cfg"]["const"]
    probe = ChainProbe(run) if kind == "chain" else ImgProbe(run)
    steps = ckpt_steps(name)
    solver = MinNorm(kind, run["p"], tree, const, affine=CHAIN_AFFINE and kind == "chain")
    prev = None
    if os.path.exists(gcache):
        z = np.load(gcache)
        prev = [z[k] for k in sorted(z.files, key=lambda s: int(s[1:]))]
    q0 = None
    for i, st in enumerate(steps):
        do_min_spec = (i % MIN_EVERY == 0) or i == len(steps) - 1
        if str(st) in done["per"]:
            continue
        t0 = time.time()
        p = load_ckpt(run, st)
        pc = centre_B(p) if kind == "chain" else p  # shift-reduced model (log-loss chain); identical function
        spec, tk = core_spectra(p, kind)
        Qs = chain_Q(pc) if kind == "chain" else tree_Q(pc, tree, const)
        pm, nmin, prev = min_norm_warm(pc, prev, solver)
        rec = dict(step=st, norm2_trained=float(GA.chain_norm(p) if kind == "chain" else GA.tree_norm(p)),
                   norm2_trained_c=float(GA.chain_norm(pc) if kind == "chain" else GA.tree_norm(pc)), norm2_min=nmin,
                   q_names=[q[0] for q in Qs], q_fro=[float(np.linalg.norm(q[1])) for q in Qs],
                   q_rel=[float(np.linalg.norm(q[1]) / (np.linalg.norm(q[2]) + np.linalg.norm(q[3]))) for q in Qs],
                   q_tr_pos=[float(np.trace(q[2])) for q in Qs], q_tr_neg=[float(np.trace(q[3])) for q in Qs],
                   spec_trained={k: {m: v.tolist() for m, v in d.items()} for k, d in spec.items()})
        if do_min_spec:
            smin, _ = core_spectra(pm, kind)
            rec["spec_min"] = {k: {m: v.tolist() for m, v in d.items()} for k, d in smin.items()}
            Qm = chain_Q(pm) if kind == "chain" else tree_Q(pm, tree, const)
            rec["q_rel_at_min"] = [float(np.linalg.norm(q[1]) / (np.linalg.norm(q[2]) + np.linalg.norm(q[3]))) for q in Qm]
        meas = probe.measure(p, tk)
        rec.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in meas.items()})
        done["per"][str(st)] = rec
        json.dump(done, open(cache + ".tmp", "w"))
        os.replace(cache + ".tmp", cache)
        np.savez(gcache, **{f"g{j}": g for j, g in enumerate(prev)})
        print(f"[{key}] step {st}: {time.time() - t0:.1f}s  norm2 {rec['norm2_trained']:.4g} min {nmin:.4g} "
              f"q_rel {np.round(rec['q_rel'], 4).tolist()}", flush=True)
    meta = dict(steps=steps, vocab=probe.vocab if kind == "chain" else None)
    if kind == "chain":
        meta.update(loss_bytes=probe.loss_bytes.tolist(), eig_bytes=probe.eig_bytes.tolist(),
                    unigram=probe.freq.tolist())
    done["meta"] = meta
    json.dump(done, open(cache, "w"))
    return done


# ---------------------------------------------------------------------------------------------- export
def stack(per, steps, key):
    return [per[str(s)][key] for s in steps]


def export_run(key, done):
    name = RUNS[key]
    kind = "chain" if key.startswith("chain") else "img"
    res = json.load(open(os.path.join(T.RESULTS, name, "result.json")))
    steps = done["meta"]["steps"]
    per = done["per"]
    steps = [s for s in steps if str(s) in per]
    d = dict(run=name, cfg={k: res["cfg"][k] for k in ("opt", "init", "lr", "init_scale", "copy", "steps", "chi", "loss")
                           if k in res["cfg"]},
             steps=steps, curve={"step": [c["step"] for c in res["curve"]],
                                 ("bpb" if kind == "chain" else "brier"): [c["bpb" if kind == "chain" else "brier"]
                                                                            for c in res["curve"]]},
             train_loss=res["train_loss"][::max(1, len(res["train_loss"]) // 400)])
    d["norm2_trained"] = stack(per, steps, "norm2_trained")
    d["norm2_trained_centredB" if kind == "chain" else "norm2_trained_same"] = stack(per, steps, "norm2_trained_c")
    d["norm2_min"] = stack(per, steps, "norm2_min")
    d["norm_ratio"] = [a / b for a, b in zip(stack(per, steps, "norm2_trained_c"), d["norm2_min"])]
    d["imbalance"] = dict(bonds=per[str(steps[0])]["q_names"], q_fro=stack(per, steps, "q_fro"), q_rel=stack(per, steps, "q_rel"),
                          gram_trace_pos=stack(per, steps, "q_tr_pos"), gram_trace_neg=stack(per, steps, "q_tr_neg"))
    cores = list(per[str(steps[0])]["spec_trained"].keys())
    d["tucker_trained"] = {c: {m: stack_spec(per, steps, "spec_trained", c, m) for m in per[str(steps[0])]["spec_trained"][c]}
                           for c in cores}
    ms = [s for s in steps if "spec_min" in per[str(s)]]
    d["tucker_min"] = {"steps": ms, **{c: {m: stack_spec(per, ms, "spec_min", c, m) for m in per[str(ms[0])]["spec_min"][c]}
                                       for c in cores}}
    d["q_rel_at_min"] = {"steps": ms, "q_rel": [per[str(s)]["q_rel_at_min"] for s in ms]}
    d["eff_rank_trained"] = {c: {m: [A.eff_rank(np.array(v)) for v in d["tucker_trained"][c][m]] for m in d["tucker_trained"][c]}
                             for c in cores}
    if kind == "chain":
        vocab = done["meta"]["vocab"]
        d["val_bpb"] = stack(per, steps, "val_bpb")
        d["val_acc"] = stack(per, steps, "val_acc")
        lb = done["meta"]["loss_bytes"]
        d["byte_loss"] = dict(bytes=[vocab[b] for b in lb], freq=[done["meta"]["unigram"][b] for b in lb],
                              bits=stack(per, steps, "byte_bits"))
        eb = done["meta"]["eig_bytes"]
        d["eig"] = dict(bytes=[vocab[b] for b in eb], re=stack(per, steps, "eig_re"), im=stack(per, steps, "eig_im"),
                        radius=stack(per, steps, "eig_radius"))
        sc = np.array(stack(per, steps, "byte_scores"))  # [K, dirs, V]
        for k in range(1, len(sc)):  # sign-align each direction with the previous checkpoint
            for j in range(sc.shape[1]):
                if np.dot(sc[k, j], sc[k - 1, j]) < 0:
                    sc[k, j] *= -1
        d["byte_scores"] = dict(bytes=vocab, freq=done["meta"]["unigram"], scores=sc)
        d["hankel"] = dict(n_prefixes=N_PREFIX, prefix_len=8, sv=stack(per, steps, "hankel_sv"),
                           sv_double_centred=stack(per, steps, "hankel_sv_dc"))
    else:
        for k in ("val_loss", "val_brier", "val_acc", "test_acc", "class_acc"):
            d[k] = stack(per, steps, k)
    return d


def stack_spec(per, steps, which, c, m):
    return [per[str(s)][which][c][m] for s in steps]


def q_drift(key):
    """Conserved charges D per bond (D = Q, the imbalance Gramian; chain B row-centred) at every checkpoint, recomputed from the
    checkpoints (cheap: no gauge fixing): absolute drift ||D(t) - D(0)||_F, relative drift, eigenvalues of D, ||D||_F; for the
    chain also the embedding-translation charge D_c (vector)."""
    name = RUNS[key]
    kind = "chain" if key.startswith("chain") else "img"
    run = A.load_run(name)
    out = dict(dq_fro=[], dq_rel=[], d_fro=[], d_eig=[], dc=[], dc_drift=[])
    Q0 = c0 = None
    for st in ckpt_steps(name):
        p = load_ckpt(run, st)
        pc = centre_B(p) if kind == "chain" else p
        Qs = chain_Q(pc) if kind == "chain" else tree_Q(pc, run["tree"], run["cfg"]["const"])
        if Q0 is None:
            Q0 = [q[1] for q in Qs]
        out["dq_fro"].append([float(np.linalg.norm(q[1] - q0)) for q, q0 in zip(Qs, Q0)])
        out["dq_rel"].append([float(np.linalg.norm(q[1] - q0) / (np.linalg.norm(q[2]) + np.linalg.norm(q[3]))) for q, q0 in zip(Qs, Q0)])
        out["d_fro"].append([float(np.linalg.norm(q[1])) for q in Qs])
        out["d_eig"].append([np.sort(np.linalg.eigvalsh(q[1]))[::-1] for q in Qs])
        if kind == "chain":
            dc = chain_Dc(pc)
            c0 = dc if c0 is None else c0
            out["dc"].append(float(np.linalg.norm(dc)))
            out["dc_drift"].append(float(np.linalg.norm(dc - c0)))
    if kind != "chain":
        out.pop("dc"), out.pop("dc_drift")
    return out


def q_forms(p, kind, tree, const):
    return [q[1] for q in (chain_Q(p) if kind == "chain" else tree_Q(p, tree, const))]


def drift_budget(key, n_batches=8, seg_steps=100, seg_idx=None):
    """Where SGD's imbalance drift comes from. Every charge D is a quadratic form with no first-order change along the gradient
    (gauge symmetry of each minibatch loss), so one SGD step changes it by exactly eta^2 D(g) (g = clipped minibatch gradient).
    (1) exact check: re-run seg_steps SGD steps from a mid-training checkpoint (float64) and compare D(end) - D(start) with
        sum_t eta_t^2 D(g_t);
    (2) budget: at every checkpoint estimate E[D(g)] over n_batches minibatches and integrate eta(t)^2 E[D(g)] over steps
        (trapezoid between checkpoints) -> predicted D(t) - D(0), compared with the measured drift."""
    import optax
    jax.config.update("jax_enable_x64", True)
    name = RUNS[key]
    kind = "chain" if key.startswith("chain") else "img"
    run = A.load_run(name)
    cfg, task, tree, const = run["cfg"], run["task"], run["tree"], run["cfg"]["const"]
    _, loss, *_ = T.build_model(cfg, task, jax.random.PRNGKey(0))
    sched = optax.warmup_cosine_decay_schedule(0.0, cfg["lr"], max(1, int(cfg["warmup"] * cfg["steps"])), cfg["steps"],
                                               cfg["lr"] * 1e-3)
    to64 = lambda p: jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), p)

    @jax.jit
    def cgrad(p, key):
        x, y = task["sample"](key, cfg["batch"])
        g = jax.grad(loss)(p, x, y)
        gn = jnp.sqrt(sum(jnp.sum(a ** 2) for a in jax.tree_util.tree_leaves(g)))
        return jax.tree_util.tree_map(lambda a: a * jnp.minimum(1.0, 1.0 / gn), g)

    steps = ckpt_steps(name)
    Dg, key0 = [], jax.random.PRNGKey(123)
    for i, st in enumerate(steps):
        p = to64(load_ckpt(run, st))
        acc = None
        for b in range(n_batches):
            q = q_forms(cgrad(p, jax.random.fold_in(key0, i * 1000 + b)), kind, tree, const)
            acc = q if acc is None else [a + c for a, c in zip(acc, q)]
        Dg.append([a / n_batches for a in acc])
    eta2 = np.array([float(sched(st)) ** 2 for st in steps])
    pred = [[np.zeros_like(m) for m in Dg[0]]]
    for i in range(1, len(steps)):
        dt = steps[i] - steps[i - 1]
        # eta^2 changes fast in warmup: integrate eta^2 exactly on the step grid, D(g) linearly between checkpoints
        ts = np.arange(steps[i - 1], steps[i])
        e2 = np.array([float(v) for v in jax.vmap(sched)(jnp.asarray(ts))]) ** 2
        w1 = (ts - steps[i - 1]) / dt
        pred.append([pp + np.sum(e2 * (1 - w1)) * a + np.sum(e2 * w1) * b for pp, a, b in zip(pred[-1], Dg[i - 1], Dg[i])])
    Q0 = q_forms(to64(centre_B(load_ckpt(run, steps[0])) if kind == "chain" else load_ckpt(run, steps[0])), kind, tree, const)
    meas = [[m - m0 for m, m0 in zip(q_forms(to64(centre_B(load_ckpt(run, st)) if kind == "chain" else load_ckpt(run, st)),
                                              kind, tree, const), Q0)] for st in steps]
    cos = lambda a, b: float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
    out = dict(steps=steps, pred_fro=[[float(np.linalg.norm(m)) for m in r] for r in pred],
               meas_fro=[[float(np.linalg.norm(m)) for m in r] for r in meas],
               cos=[[cos(a, b) for a, b in zip(r1, r2)] for r1, r2 in zip(pred, meas)],
               dg_fro=[[float(np.linalg.norm(m)) for m in r] for r in Dg], eta2=eta2.tolist())
    # (1) exact one-segment check
    si = seg_idx if seg_idx is not None else len(steps) * 2 // 3
    p = to64(load_ckpt(run, steps[si]))
    if kind == "chain":
        p = centre_B(p)
    q_start, budget = q_forms(p, kind, tree, const), None
    for t in range(seg_steps):
        g = cgrad(p, jax.random.fold_in(key0, 10 ** 7 + t))
        eta = float(sched(steps[si] + t))
        qg = q_forms(g, kind, tree, const)
        budget = [eta ** 2 * a for a in qg] if budget is None else [b + eta ** 2 * a for b, a in zip(budget, qg)]
        p = jax.tree_util.tree_map(lambda a, b: a - eta * b, p, g)
    dq = [a - b for a, b in zip(q_forms(p, kind, tree, const), q_start)]
    out["exact_check"] = dict(step=steps[si], n_steps=seg_steps, dq_fro=[float(np.linalg.norm(a)) for a in dq],
                              budget_fro=[float(np.linalg.norm(a)) for a in budget],
                              rel_err=[float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-300)) for a, b in zip(dq, budget)])
    json.dump(out, open(os.path.join(CACHE, f"{key}_drift.json"), "w"))
    print(f"[{key}] drift budget: exact check {out['exact_check']}; end pred/meas "
          f"{[round(a / max(b, 1e-300), 3) for a, b in zip(out['pred_fro'][-1], out['meas_fro'][-1])]} cos {np.round(out['cos'][-1], 3).tolist()}",
          flush=True)
    return out


# ---------------------------------------------------------------------------------------------- tests
def test():
    """Q formulas vs autodiff of the norm along the gauge orbit; Q = 0 at the min-norm point; Tucker reconstruction;
    min-norm warm start leaves the function unchanged."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(0)
    chi, d, V = 6, 4, 7
    p = {"emb": jnp.asarray(rng.normal(size=(V, d - 1))), "A": jnp.asarray(rng.normal(size=(chi, d, chi)) * 0.5),
         "h0": jnp.asarray(rng.normal(size=chi)), "B": jnp.asarray(rng.normal(size=(chi, V)))}
    gX, gY = q_autodiff_chain(p)
    Qs = chain_Q(p)
    eS = np.abs(gX - Qs[0][1]).max() / np.abs(Qs[0][1]).max()
    eT = np.abs(gY - Qs[1][1]).max() / np.abs(Qs[1][1]).max()
    print("chain Q vs autodiff (rel max err)", eS, eT)
    assert eS < 1e-8 and eT < 1e-8
    I_, Id = jnp.eye(chi), jnp.eye(d - 1)
    gc = np.asarray(jax.grad(lambda c: GA.chain_norm(GA.chain_apply(p, I_, I_, Id, Id, c)))(jnp.zeros(d - 1)))
    ec = np.abs(gc / 2 - chain_Dc(p)).max() / np.abs(chain_Dc(p)).max()
    print("translation charge vs autodiff (rel max err)", ec)
    assert ec < 1e-8
    sol = MinNorm("chain", p, affine=True)
    pm, nmin, g = min_norm_warm(p, None, sol)
    pr, ir = GA.min_norm_chain(p, iters=2000, affine=True)
    print("MinNorm vs gauge.min_norm_chain(affine):", nmin, ir["norm_min"])
    assert abs(nmin - ir["norm_min"]) < 1e-6 * nmin
    print("chain translation charge at affine min-norm", float(np.linalg.norm(chain_Dc(pm))), "(before", float(np.linalg.norm(chain_Dc(p))), ")")
    print("chain q_rel at min-norm", [float(np.linalg.norm(q[1]) / (np.linalg.norm(q[2]) + np.linalg.norm(q[3]))) for q in chain_Q(pm)])
    x = jnp.asarray(rng.integers(0, V, size=(5, 9)))
    f0, f1 = M.mpslm_apply(p, x), M.mpslm_apply(pm, x)
    print("chain function change at min-norm", float(jnp.abs(f0 - f1).max() / jnp.abs(f0).max()))
    # warm start: re-gauge p by a random gauge, then warm-start from the previous solution's gauge (expressed relative to p2)
    S0, T0 = np.eye(chi) + 0.2 * rng.normal(size=(chi, chi)), np.eye(d - 1) + 0.2 * rng.normal(size=(d - 1, d - 1))
    p2 = GA.chain_apply(p, *(jnp.asarray(m) for m in (S0, np.linalg.inv(S0), T0, np.linalg.inv(T0))))
    pm2, nmin2, _ = min_norm_warm(p2, [np.linalg.inv(S0) @ g[0], np.linalg.inv(T0) @ g[1], g[2]], sol)
    pm3, nmin3, _ = min_norm_warm(p2, None, sol)
    print("min norm: cold from p", nmin, "| warm from p2", nmin2, "| cold from p2", nmin3)
    assert abs(nmin2 - nmin) < 1e-6 * nmin and abs(nmin3 - nmin) < 1e-6 * nmin
    # tree
    tree = M.balanced_tree(8)
    kp = M.init_ttn(jax.random.PRNGKey(0), tree, 5, 3, leaf="linear", d_feat=4, shared=True, const=True, init_scale=0.9)
    kp = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64) + 0.3 * jnp.asarray(rng.normal(size=a.shape)), kp)
    gs = q_autodiff_tree(kp, tree, True)
    Qt = tree_Q(kp, tree, True)
    errs = [float(np.abs(g_ - q[1]).max() / np.abs(q[1]).max()) for g_, q in zip(gs, Qt)]
    print("tree Q vs autodiff (rel max err per bond)", errs)
    assert max(errs) < 1e-8
    solt = MinNorm("img", kp, tree, True)
    pmt, nmt, _ = min_norm_warm(kp, None, solt)
    print("MinNorm vs gauge.min_norm_tree:", nmt, GA.min_norm_tree(kp, tree, True, iters=2000)[1]["norm_min"])
    print("tree q_rel at min-norm", [float(np.linalg.norm(q[1]) / (np.linalg.norm(q[2]) + np.linalg.norm(q[3]))) for q in tree_Q(pmt, tree, True)])
    W = rng.normal(size=(5, 6, 7))
    print("Tucker reconstruction err", float(np.abs(tucker_reconstruct(W, [t[1] for t in tucker(W)]) - W).max()))


# ---------------------------------------------------------------------------------------------- comparisons / notes
LEVELS = {"chain": [5.0, 4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.4, 1.3], "img": [0.4, 0.3, 0.2, 0.1, 0.07, 0.05, 0.04, 0.03]}


def first_reach(vals, level):
    for i, v in enumerate(vals):
        if v is not None and v <= level:
            return i
    return None


def matched_loss(data):
    """All runs of a model at matched val loss: for each level, the first checkpoint of each run at or below it."""
    out = {}
    for kind, lk in (("chain", "val_bpb"), ("img", "val_loss")):
        keys = [k for k in RUNS if k.startswith(kind) and k in data]
        rows = []
        for L in LEVELS[kind]:
            row = {"level": L, "runs": {}}
            for k in keys:
                d = data[k]
                i = first_reach(d[lk], L)
                if i is None:
                    continue
                core = "A" if kind == "chain" else "stage0"
                r = dict(idx=i, step=d["steps"][i], loss=d[lk][i], norm_ratio=d["norm_ratio"][i], q_rel=d["imbalance"]["q_rel"][i],
                         dq_fro=d["imbalance"]["dq_fro"][i], dq_rel=d["imbalance"]["dq_rel"][i],
                         eff_rank={m: d["eff_rank_trained"][core][m][i] for m in d["eff_rank_trained"][core]})
                if kind == "chain":
                    r["hankel_rank"] = num_rank(d["hankel"]["sv"][i])
                else:
                    r["class_acc"] = d["class_acc"][i]
                row["runs"][k] = r
            if len(row["runs"]) >= 2:
                rows.append(row)
        out[kind] = {"loss": lk, "runs": keys, "rows": rows}
    return out


def num_rank(s, rel=1e-2):
    s = np.asarray(s, float)
    return int(np.sum(s > rel * s.max())) if s.max() > 0 else 0


def half_rise(series, steps, frac=0.5):
    """First step at which a (non-negative) series reaches frac x its final value."""
    v = np.asarray(series, float)
    fin = v[-1]
    i = np.argmax(v >= frac * fin) if fin > 0 else 0
    return steps[int(i)]


def auto_notes(data):
    N = []
    f = lambda x: f"{x:.3g}"
    for kind in ("chain", "img"):
        for key in [k for k in RUNS if k.startswith(kind)]:
            d = data.get(key)
            if not d:
                continue
            tag = f"{key} ({d['cfg'].get('opt')}, {d['cfg'].get('init')}{' copy' if d['cfg'].get('copy') else ''} init, lr {d['cfg'].get('lr')})"
            lk = "val_bpb" if kind == "chain" else "val_loss"
            N.append(f"{tag}: val {lk} {f(d[lk][0])} -> {f(d[lk][-1])} over {d['steps'][-1]} steps; trained/min-norm norm^2 ratio "
                     f"{f(d['norm_ratio'][0])} at step 0 -> {f(d['norm_ratio'][-1])} at the end (max {f(max(d['norm_ratio']))}) [min-norm gauge]")
            im = d["imbalance"]
            fin_scale = [a + b for a, b in zip(im["gram_trace_pos"][-1], im["gram_trace_neg"][-1])]
            N.append(f"{tag}: conserved charge D per bond {im['bonds']}: |D(0)|_F = {[f(x) for x in im['d_fro'][0]]}, "
                     f"|D(end)-D(0)|_F = {[f(x) for x in im['dq_fro'][-1]]}, i.e. {[f(x / y) for x, y in zip(im['dq_fro'][-1], fin_scale)]} of the "
                     f"final bond Gram trace (tr G+ + tr G-); relative to the bond Gramians (||D(end)-D(0)||_F / (||G+||_F + ||G-||_F)) "
                     f"{[f(x) for x in im['dq_rel'][-1]]}; q_rel = ||D(end)||_F / (||G+|| + ||G-||) {[f(x) for x in im['q_rel'][-1]]} [trained gauge]")
            if kind == "chain":
                A_in = np.array(d["tucker_trained"]["A"]["input"])  # [K, 32]
                hr = [half_rise(A_in[:, k], d["steps"]) for k in range(1, 9)]
                N.append(f"{tag}: steps at which A's input-leg Tucker singular values s2..s9 reach half their final value: {hr} [trained gauge]")
                er = d["eff_rank_trained"]["A"]
                N.append(f"{tag}: A effective ranks (left/input/right) step 0 {[f(er[m][0]) for m in er]}, min "
                         f"{[f(min(er[m])) for m in er]} (at steps {[d['steps'][int(np.argmin(er[m]))] for m in er]}), end {[f(er[m][-1]) for m in er]} [trained gauge]")
                hk = [num_rank(s) if max(s) > 1e-3 else None for s in d["hankel"]["sv"]]
                N.append(f"{tag}: Hankel numerical rank (sv > 1% of max; None while logits < 1e-3, i.e. still on the init plateau) over "
                         f"checkpoints {hk} [gauge-free]")
                H = np.array(d["hankel"]["sv"])
                N.append(f"{tag}: steps at which Hankel singular values 1..12 first reach half their final value: "
                         f"{[half_rise(H[:, k], d['steps']) for k in range(12)]} [gauge-free]")
                rad = np.array(d["eig"]["radius"])
                N.append(f"{tag}: spectral radius of M_x (median over {rad.shape[1]} frequent bytes) {f(np.median(rad[0]))} -> {f(np.median(rad[-1]))} [gauge-free]")
                bits = np.array([[np.nan if v is None else v for v in r] for r in d["byte_loss"]["bits"]])
                b0 = bits[0]
                t_half = []
                for j in range(bits.shape[1]):
                    tgt = b0[j] - 0.5 * (b0[j] - bits[-1, j])
                    t_half.append(d["steps"][int(np.argmax(bits[:, j] <= tgt))])
                order = np.argsort(t_half, kind="stable")
                show = lambda js: ", ".join(f"{d['byte_loss']['bytes'][j]!r}@{t_half[j]}" for j in js)
                N.append(f"{tag}: per-byte loss half-way time, first: {show(order[:5])}; last: {show(order[-5:])} [gauge-free]")
            else:
                ca = np.array(d["class_acc"])
                t50 = [d["steps"][int(np.argmax(ca[:, c] >= 0.5))] if ca[:, c].max() >= 0.5 else None for c in range(10)]
                N.append(f"{tag}: step at which each class first reaches 50% test acc (digits 0-9): {t50}; final acc {[f(x) for x in ca[-1]]} [gauge-free]")
                er = d["eff_rank_trained"]
                N.append(f"{tag}: out-leg effective rank per stage, step 0 {[f(er[c]['out'][0]) for c in er if c.startswith('stage')]} -> end "
                         f"{[f(er[c]['out'][-1]) for c in er if c.startswith('stage')]} [trained gauge]")
    for key in SGD_RUNS:
        b = data.get(key, {}).get("sgd_drift_budget")
        if b:
            ec = b["exact_check"]
            N.append(f"{key} charge drift is the eta^2 term: over {ec['n_steps']} re-run SGD steps from step {ec['step']}, "
                     f"D(end)-D(start) = sum eta^2 D(g_t) to rel. err {f(max(ec['rel_err']))} (float64); the integrated budget "
                     f"sum eta(t)^2 E[D(g)] predicts the measured end drift to ratios "
                     f"{[f(a / max(c, 1e-300)) for a, c in zip(b['pred_fro'][-1], b['meas_fro'][-1])]} with cosine {[f(x) for x in b['cos'][-1]]}")
    for kind, m in data.get("matched", {}).items():
        for r in m["rows"]:
            N.append(f"{kind} matched {m['loss']} {r['level']}: " + "; ".join(
                f"{k} step {v['step']} norm ratio {f(v['norm_ratio'])} dq_rel {[f(x) for x in v['dq_rel']]}" for k, v in r["runs"].items()))
    return N


# ---------------------------------------------------------------------------------------------- main
def notes(data):
    return data.get("_notes", [])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--test" in sys.argv:
        return test()
    if "--drift" in sys.argv:
        for k in args:
            drift_budget(k)
        return
    keys = args or list(RUNS)
    if "--export" not in sys.argv:
        for k in keys:
            analyse_run(k)
        if args:
            return
    data = {"_meta": {"runs": RUNS, "training": {"chain": "uniform MPS LM chi=64 d=32 n=16 log-loss; Adam: copy init 0.1, lr 3e-3, 40k "
                      "steps; SGD: small_balanced init 0.1, lr 0.1, 160k steps", "img": "MNIST tree chi=16 morton shared per level, "
                      "squared loss; Adam: copy init 0.3, lr 3e-3, 20k steps; SGD: small_balanced init 0.8, lr 0.03, 80k steps",
                      "controls": "chain_adam_bal / img_adam_bal: Adam lr 3e-3 from the SGD runs' small_balanced init (40k / 20k steps); "
                      "chain_sgd_copy: SGD lr 0.03 from the copy init 0.1, 160k steps", "common": "batch 256, warmup 2% + cosine to 1e-3 lr, grad-norm clip 1, seed 0; 30 log-spaced checkpoints + step 0"},
                      "chain_min_norm_affine": CHAIN_AFFINE, "min_norm_spectra_every": MIN_EVERY, "n_val_text": N_VAL_TXT, "n_val_img": N_VAL_IMG, "hankel_prefixes": f"{N_PREFIX} most frequent "
                      "8-byte strings of train, logits after reading them from h0, centred over output bytes",
                      "gauges": "trained gauge = as saved (chain B shown centred over output bytes); min-norm gauge = gauge.min_norm_* "
                                "of the shift-reduced model, warm-started from the previous checkpoint; gauge-free = losses, "
                                "eigenvalues of M_x (normalised by spectral radius), Hankel singular values",
                      "imbalance": "Q per bond = Gram terms that grow minus those that shrink under the bond gauge (dN = tr(X Q)); "
                                   "q_rel = ||Q||_F / (||G+||_F + ||G-||_F); dq = ||Q(t) - Q(0)||_F (conserved by gradient flow)"}}
    for k in RUNS:
        cache = os.path.join(CACHE, f"{k}.json")
        if not os.path.exists(cache):
            continue
        done = json.load(open(cache))
        d = export_run(k, done)
        d["imbalance"].update(q_drift(k))
        dfile = os.path.join(CACHE, f"{k}_drift.json")
        if os.path.exists(dfile):
            d["sgd_drift_budget"] = json.load(open(dfile))
        data[k] = d
    data["matched"] = matched_loss(data)
    nfile = os.path.join(CACHE, "notes.json")
    data["_notes"] = auto_notes(data) + (json.load(open(nfile)) if os.path.exists(nfile) else [])
    data = rnd(data)
    json.dump(data, open(OUT, "w"), separators=(",", ":"))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
