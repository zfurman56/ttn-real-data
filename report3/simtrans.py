"""Astra 3: change the GD geometry without changing the function. Exact state-bond similarity A_j -> S^-1 A_j S,
h0 -> h0 S, B -> S^-1 B (logits invariant), S = expm(X) chosen PROSPECTIVELY by gradient ascent on the Euclidean mobility of
the lag-8 probe until it is 4x larger; then GD (and Gauss-Newton) branches from the original and the transformed point.
MINIMAL_CORE=<24-29> python report3/simtrans.py run"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal import *  # noqa
import gn as GN


def gauge(q, S, Si):
    A = jnp.einsum("ai,ijk,kb->ajb", Si, q["A"], S)
    return {**q, "A": A, "h0": q["h0"] @ S, "B": Si @ q["B"]}


def run(at=20000, factor=4.0, gd_steps=3000, gn_steps=6):
    r, cfg, Pm, like, v0 = GN.setup(str(at))
    V, n, chi, lr = cfg["V"], cfg["n"], cfg["chi"], cfg["lr"]
    modes = [tuple(x) for x in cfg["modes"]]
    probe = [k for k, m in enumerate(modes) if m[0] == 8]
    afn = a_lin_fn(cfg)
    aprobe = lambda v: afn(unflat_j(v, like))[jnp.asarray(probe), -1]
    Kp = lambda v: jnp.sum(jax.jacrev(aprobe)(v) ** 2)  # Euclidean mobility of the probe (trace over lag-8 modes)
    q0 = unflat_j(v0, like)
    flatq = lambda q: jnp.concatenate([q[k].ravel() for k in KEYS])
    def KX(X):
        S = jax.scipy.linalg.expm(X); Si = jax.scipy.linalg.expm(-X)
        return Kp(flatq(gauge(q0, S, Si)))
    K0 = float(Kp(v0))
    gK = jax.jit(jax.grad(lambda X: jnp.log(KX(X))))
    X = jnp.zeros((chi, chi))
    for it in range(400):  # prospective choice: ascend log K_probe over the gauge group until x factor
        k = float(KX(X))
        if k >= factor * K0:
            break
        g = gK(X)
        X = X + 0.05 * g / (jnp.linalg.norm(g) + 1e-12)
    S = jax.scipy.linalg.expm(X); Si = jax.scipy.linalg.expm(-X)
    v1 = flatq(gauge(q0, S, Si))
    K1 = float(Kp(v1))
    f0 = prefix_logits(unflat_j(v0, like), n)[-1]; f1 = prefix_logits(unflat_j(v1, like), n)[-1]
    func_diff = float(jnp.max(jnp.abs(f0 - f1)))
    log("gauge found", it, "K ratio", K1 / K0, "max logit diff", func_diff, "|X|", float(jnp.linalg.norm(X)))
    L, gL, gnvp = GN.make_ops(Pm, like, n)
    out = dict(K_ratio=K1 / K0, logit_invariance=func_diff, X_norm=float(jnp.linalg.norm(X)), ascent_iters=it)
    # predicted initial probe velocity ratio from the kernel: adot = -J_probe grad L
    for name, v in (("orig", v0), ("trans", v1)):
        out[f"adot0_{name}"] = np.asarray(-jax.jacrev(aprobe)(v) @ gL(v)).tolist()
    # GD branches
    step = jax.jit(lambda v: jax.lax.fori_loop(0, 50, lambda i, x: x - lr * gL(x), v))
    traj = {}
    for name, v in (("orig", v0), ("trans", v1)):
        A_, Lg = [np.asarray(aprobe(v))], [float(L(v))]
        for c in range(gd_steps // 50):
            v = step(v); A_.append(np.asarray(aprobe(v))); Lg.append(float(L(v)))
        traj[name] = dict(a=np.array(A_), loss=np.array(Lg))
    da_o = traj["orig"]["a"] - traj["orig"]["a"][0]; da_t = traj["trans"]["a"] - traj["trans"]["a"][0]
    out["gd_probe_change_ratio_trans_over_orig"] = {str(50 * j): float(np.linalg.norm(da_t[j]) / max(np.linalg.norm(da_o[j]), 1e-30)) for j in (1, 2, 4, 10, 20, 40, len(da_o) - 1) if j < len(da_o)}
    out["gd_loss_after"] = dict(orig=float(traj["orig"]["loss"][-1]), trans=float(traj["trans"]["loss"][-1]))
    # Gauss-Newton branches: the function-space path should be (nearly) invariant
    gtraj = {}
    for name, v in (("orig", v0), ("trans", v1)):
        lam = 1e-4 * float(jnp.vdot(jnp.ones_like(v), gnvp(v, jnp.ones_like(v)))) / v.shape[0]
        A_ = [np.asarray(aprobe(v))]
        for s_ in range(gn_steps):
            x, res = GN.cg(lambda y: gnvp(v, y), gL(v), jnp.zeros_like(v), 60, abs(lam))
            v = v - 0.3 * x
            A_.append(np.asarray(aprobe(v)))
        gtraj[name] = np.array(A_)
    out["gn_probe_paths"] = {k: v.tolist() for k, v in gtraj.items()}
    out["gn_path_rel_diff"] = float(np.linalg.norm(gtraj["trans"] - gtraj["orig"]) / np.linalg.norm(gtraj["orig"] - gtraj["orig"][0]))
    out["gd_probe_paths"] = {k: v["a"].tolist() for k, v in traj.items()}
    save("similarity_transform_test", out)
    log({k: v for k, v in out.items() if "paths" not in k})
    return out


if __name__ == "__main__" and sys.argv[1] == "run":
    run()
