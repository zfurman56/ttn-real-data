"""Measure the TinyStories-mixture positive-control runs (report3/planted.py make_ts_mixture):
python report3/planted_tsmeasure.py <run> [every]  -> report3/data/_planted/<run>_ts.json
  a(t): planted log-odds contrast on counterfactual held-out contexts (natural val text with an episode written in, all 16
        sources substituted), per X position and averaged;
  bpb_clean(t): bits/byte on clean TinyStories val windows (no episodes), positions 8..15, the same windows for every run, and
        the same quantity for the main run r3_a2_chi64_eps0.1_lr0.02 at its nearest checkpoint (background check)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import planted as P
import jax, jax.numpy as jnp
import data as D

run = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cfg, meta, z = P.load_run(run)
tp = P.TSProbe(meta, z) if meta["rho"] else P.TSProbe({**meta, "rho": [0.0], "phi_S": [7], "psi_S": [11]}, z)
arrs, _ = D.load_text(); val = np.asarray(arrs["val"]); rng = np.random.default_rng(5)
w = rng.integers(0, len(val) - 17, 2000); Xc = jnp.asarray(val[w[:, None] + np.arange(16)].astype(np.int32)); Yc = val[w[:, None] + np.arange(1, 17)]
logits = jax.jit(lambda p, X: P.Probe.logits(p, X, False))
def bpb(p):
    Z = np.asarray(logits(p, Xc), np.float64); Z = Z - Z.max(-1, keepdims=True); L = Z - np.log(np.exp(Z).sum(-1, keepdims=True))
    return float(-np.mean(np.take_along_axis(L, Yc[..., None], -1)[:, 8:, 0]) / np.log(2))
main = "r3_a2_chi64_eps0.1_lr0.02"; mcfg = json.load(open(os.path.join(P.RESULTS, main, "run_cfg.json"))); msteps = P.ckpt_steps_of(main)
out_path = os.path.join(P.CACHE, f"{run}_ts.json")
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
for st in P.ckpt_steps_of(run)[::every]:
    if str(st) in res: continue
    p = P.load_params(run, st, cfg)
    a = tp.amps(p)
    ms = min(msteps, key=lambda s: abs(s - st)); pm = P.load_params(main, ms, mcfg)
    res[str(st)] = {"a": float(a[0].mean()), "a_i": a[0].tolist(), "bpb_clean": bpb(p), "main_step": ms, "bpb_clean_main": bpb(pm)}
    json.dump(res, open(out_path, "w"))
    print(st, "a %.3e" % res[str(st)]["a"], "bpb %.4f main %.4f" % (res[str(st)]["bpb_clean"], res[str(st)]["bpb_clean_main"]), flush=True)
