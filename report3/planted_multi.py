"""Vmapped multi-run trainer for the planted benchmark: N same-shaped runs (same model kind, chi, d, n, batch, lr, steps,
checkpoint schedule) trained in ONE GPU job, each with its own corpus, seed, init scale and (optionally) init_params.

python report3/planted_multi.py '<json: {"common": {...train.py cfg keys...}, "runs": [{"name":..., "corpus":..., ...}, ...]}>'

Per run this reproduces train.run exactly up to batching round-off: same build_model / balance_init, the same data-key sequence
(key = PRNGKey(seed); kinit, kdata = split(key); per 50-step chunk kdata, kk = split(kdata); per step split(kk, 50)), the same
window sampling (uniform over the train stream), plain SGD (opt "gd" only). Writes results/<name>/run_cfg.json, ckpt_<step>.npz
(same leaf order), result.json (cfg, curve with charge_rel at every checkpoint, train_loss) and partial.json (resume: the job
restarts from the last common checkpoint). Validation bpb curves are not computed (planted.py measure does the evaluation).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import train as T  # noqa: E402

CH = 50


def run_group(spec):
    common = spec["common"]
    cfgs = [{**T.DEFAULTS, **common, **r} for r in spec["runs"]]
    for c in cfgs:
        assert c["opt"] == "gd" and c["model"] in ("mpslm", "mpslm_untied") and not c.get("clip")
        for k in ("model", "chi", "d", "n", "batch", "lr", "steps", "loss"):
            assert c[k] == cfgs[0][k], k
    c0 = cfgs[0]
    N, n, B = len(cfgs), c0["n"], c0["batch"]
    ps, kdatas, trs, lens, D0s, out_dirs, cfns = [], [], [], [], [], [], []
    loss_fn = None
    for c in cfgs:
        out_dir = os.path.join(T.RESULTS, c["name"])
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "run_cfg.json"), "w") as f:
            json.dump(c, f)
        task = T.text_task(c)
        key = jax.random.PRNGKey(c["seed"])
        kinit, kdata = jax.random.split(key)
        p, loss, _, _, tree = T.build_model(c, task, kinit)
        if c["init"] == "small_balanced":
            p = T.balance_init(p, c, tree)
        if c.get("init_params"):
            z = np.load(c["init_params"])
            leaves, treedef = jax.tree_util.tree_flatten(p)
            p = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)], a.dtype) for i, a in enumerate(leaves)])
        loss_fn = loss
        arrs, _ = T.load_corpus(c["corpus"])
        trs.append(np.asarray(arrs["train"]))
        lens.append(len(arrs["train"]))
        cfn = T.chain_untied_charges if c["model"] == "mpslm_untied" else T.chain_charges
        cfns.append(cfn)
        D0s.append([d_[0] for d_ in cfn(p, T.out_kind(c) == "ce")])
        ps.append(p)
        kdatas.append(kdata)
        out_dirs.append(out_dir)
    Lmax = max(lens)
    tr = jnp.asarray(np.stack([np.pad(a, (0, Lmax - len(a))) for a in trs]))
    lens_j = jnp.asarray(lens)
    P = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *ps)
    offs = jnp.arange(-n, 0)
    lr = c0["lr"]

    def sample(k, trr, ln):  # = train.text_task.sample with this run's stream (randint(k, (B,), n, len))
        pos = jax.random.randint(k, (B,), n, ln)
        return trr[pos[:, None] + offs], trr[pos]

    # opt-in "train_mask": {param name: 0/1} per run (default all 1): frozen tensors get no update (freeze controls)
    masks = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *[
        {k: jnp.asarray(float(c.get("train_mask", {}).get(k, 1.0)), jnp.float32) for k in ps[0]} for c in cfgs])

    def chunk_one(p, kk, trr, ln, mk):
        def body(p, k):
            x, y = sample(k, trr, ln)
            l, g = jax.value_and_grad(loss_fn)(p, x, y)
            return {n_: p[n_] - lr * mk[n_] * g[n_] for n_ in p}, l
        return jax.lax.scan(body, p, jax.random.split(kk, CH))

    chunk = jax.jit(jax.vmap(chunk_one))
    starts = [int(c.get("start_step", 0)) for c in cfgs]
    if len(set(starts)) > 1:  # relative mode: each run starts at its own step and runs for common "duration" steps
        return run_relative(cfgs, c0, P, lambda P_, k_, t_, l_: chunk(P_, k_, t_, l_, masks), kdatas, tr, lens_j, out_dirs, D0s, cfns, starts)
    # checkpoint marks (same rules as train.run)
    marks = set()
    if c0.get("ckpt_every"):
        K = max(CH, int(round(c0["ckpt_every"] / CH)) * CH)
        marks |= set(range(K, c0["steps"] + 1, K)) | {int(np.ceil(c0["steps"] / CH)) * CH}
    if c0.get("ckpt_dense"):
        K, Tend = max(CH, int(round(c0["ckpt_dense"][0] / CH)) * CH), min(int(c0["ckpt_dense"][1]), c0["steps"])
        marks |= set(range(K, Tend + 1, K))
    marks = sorted(m for m in marks if m > int(c0.get("start_step", 0)))
    curves = [[] for _ in cfgs]
    tls = [[] for _ in cfgs]
    step = int(c0.get("start_step", 0))  # with init_params: begin at this step (data-key sequence replayed below)
    assert step % CH == 0
    # resume from the last common checkpoint
    parts = [os.path.join(d, "partial.json") for d in out_dirs]
    if all(os.path.exists(f) for f in parts):
        pj = [json.load(open(f)) for f in parts]
        st = min(q["step"] for q in pj)
        if all(os.path.exists(os.path.join(d, f"ckpt_{st}.npz")) for d in out_dirs):
            new = []
            for p, d in zip(ps, out_dirs):
                z = np.load(os.path.join(d, f"ckpt_{st}.npz"))
                leaves, treedef = jax.tree_util.tree_flatten(p)
                new.append(jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[str(i)], a.dtype) for i, a in enumerate(leaves)]))
            P = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *new)
            for r, q in enumerate(pj):
                curves[r] = [e for e in q["curve"] if e["step"] <= st]
                tls[r] = [e for e in q["train_loss"] if e[0] <= st]
            step = st
            print(f"resuming group at step {st}", flush=True)
    for _ in range(step // CH):
        kdatas = [jax.random.split(k)[0] for k in kdatas]

    def save(step, P):
        for r, (c, d) in enumerate(zip(cfgs, out_dirs)):
            p = jax.tree_util.tree_map(lambda a: a[r], P)
            leaves = jax.tree_util.tree_leaves(p)
            np.savez(os.path.join(d, f"ckpt_{step}.npz"), **{str(i): np.asarray(a) for i, a in enumerate(leaves)})
            if step not in [e["step"] for e in curves[r]]:
                curves[r].append({"step": step, "charge_rel": T.charge_rel_drift(p, D0s[r], T.out_kind(c) == "ce", cfns[r])})
            with open(os.path.join(d, "partial.json.tmp"), "w") as f:
                json.dump({"step": step, "curve": curves[r], "train_loss": tls[r]}, f)
            os.replace(os.path.join(d, "partial.json.tmp"), os.path.join(d, "partial.json"))

    if not all(os.path.exists(f) for f in parts) or step == int(c0.get("start_step", 0)):
        if not os.path.exists(os.path.join(out_dirs[0], f"ckpt_{step}.npz")):
            save(step, P)
    t0 = time.time()
    while step < c0["steps"]:
        kks = []
        for r in range(N):
            kdatas[r], kk = jax.random.split(kdatas[r])
            kks.append(kk)
        P, ls = chunk(P, jnp.stack(kks), tr, lens_j, masks)
        step += CH
        ls = np.asarray(ls).mean(1)
        for r in range(N):
            tls[r].append([step, float(ls[r])])
        if step in marks:
            if not np.all(np.isfinite(ls)):
                print("non-finite loss in", [c["name"] for c, l in zip(cfgs, ls) if not np.isfinite(l)], flush=True)
            save(step, P)
            print(f"step {step} loss {np.round(ls, 5).tolist()} {step / (time.time() - t0):.0f} steps/s", flush=True)
    for r, (c, d) in enumerate(zip(cfgs, out_dirs)):
        res = {"cfg": c, "curve": curves[r], "train_loss": tls[r], "steps_done": step, "multi": [x["name"] for x in cfgs],
               "wall": time.time() - t0}
        with open(os.path.join(d, "result.json"), "w") as f:
            json.dump(res, f)
    print("group done", [c["name"] for c in cfgs], flush=True)


def run_relative(cfgs, c0, P, chunk, kdatas, tr, lens_j, out_dirs, D0s, cfns, starts):
    """Runs with different start steps (each with its own exact data-key replay), trained side by side for c0['duration'] steps;
    checkpoints every c0['ckpt_every_rel'] steps of the group clock (named by each run's own absolute step). No resume."""
    N, dur, K = len(cfgs), int(c0["duration"]), int(c0.get("ckpt_every_rel", 500))
    assert all(s_ % CH == 0 for s_ in starts) and dur % CH == 0 and K % CH == 0
    kdatas = list(kdatas)
    for r in range(N):
        for _ in range(starts[r] // CH):
            kdatas[r] = jax.random.split(kdatas[r])[0]
    curves = [[] for _ in cfgs]
    tls = [[] for _ in cfgs]

    def save(g, P):
        for r, (c, d) in enumerate(zip(cfgs, out_dirs)):
            p = jax.tree_util.tree_map(lambda a: a[r], P)
            st = starts[r] + g
            np.savez(os.path.join(d, f"ckpt_{st}.npz"), **{str(i): np.asarray(a) for i, a in enumerate(jax.tree_util.tree_leaves(p))})
            curves[r].append({"step": st, "charge_rel": T.charge_rel_drift(p, D0s[r], T.out_kind(c) == "ce", cfns[r])})
    save(0, P)
    t0 = time.time()
    g = 0
    while g < dur:
        kks = []
        for r in range(N):
            kdatas[r], kk = jax.random.split(kdatas[r])
            kks.append(kk)
        P, ls = chunk(P, jnp.stack(kks), tr, lens_j)
        g += CH
        ls = np.asarray(ls).mean(1)
        for r in range(N):
            tls[r].append([starts[r] + g, float(ls[r])])
        if g % K == 0 or g == dur:
            save(g, P)
            print(f"group step {g} loss {np.round(ls, 5).tolist()} {g / (time.time() - t0):.0f} steps/s", flush=True)
    for r, (c, d) in enumerate(zip(cfgs, out_dirs)):
        with open(os.path.join(d, "result.json"), "w") as f:
            json.dump({"cfg": c, "curve": curves[r], "train_loss": tls[r], "steps_done": starts[r] + g,
                       "multi": [x["name"] for x in cfgs], "wall": time.time() - t0}, f)
    print("group done", [c["name"] for c in cfgs], flush=True)


if __name__ == "__main__":
    run_group(json.loads(sys.argv[1]))
