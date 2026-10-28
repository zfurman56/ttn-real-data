"""Phase L run table (report3/ladder.py): python report3/ladder_runs.py NAME -> the train.py json spec of that run."""
import json
import sys

R = "/home/ubuntu/work/ttn-real-data/report3/data/_dyn"
TD, ST, CM = f"{R}/ladder/teachers", f"{R}/stuteach/teachers", f"{R}/ladder/classmaps"
BASE = dict(task="text", model="mpslm", d=32, n=16, chi=64, const=True, copy=False, loss="ce", opt="gd", lr=0.02, batch=512,
            init="small_balanced", balance_affine=True, log_charge=True, seed=0, ckpts=60, ckpt_dense=[250, 25000], n_eval_curve=5000,
            resume=True, steps=400000, ckpt_every=2650)
TBASE = dict(task="text", model="mpslm", form="cond", n=16, topo="balanced", shared=False, leaf="patch", init_scale=0.1, lr=0.001,
             steps=40000, batch=256, seed=0, warmup=0.02, d=32, h=256, const=True, copy=True, n_eval_curve=5000, n_eval=100000,
             save_params=True, ckpts=0, adam_eps=1e-08, loss="ce")


def tpath(t):
    import os
    return f"{TD}/{t}.npz" if os.path.exists(f"{TD}/{t}.npz") else f"{ST}/{t}.npz"


def spec(name):
    if name.startswith("r3_L_teach_chi"):
        return {**TBASE, "chi": int(name.split("chi")[1]), "name": name}
    c = dict(BASE)
    # r3_L2_T2_eps0.03: the eps twin of the L2 student (T2 = chi-128 Adam teacher)
    if name == "r3_L2_T2_eps0.03":
        c.update(teacher=f"{ST}/T2.npz", init_scale=0.03)
    elif name == "r3_L3_T1_eps0.03_s1":  # eps twin of the honest L3 student r3_st_T1_eps0.1_s1
        c.update(teacher=f"{ST}/T1.npz", init_scale=0.03, seed=1)
    # L4 lockstep: r3_L4_A<tchi>c<schi>_eps<e>[_s<seed>]
    elif name.startswith("r3_L4_"):
        tag = name[6:]
        t, rest = tag.split("c", 1)
        schi, eps = rest.split("_eps")
        eps, seed = (eps.split("_s") + ["0"])[:2]
        c.update(teacher=f"{TD}/{t}.npz", chi=int(schi), init_scale=float(eps), seed=int(seed))
    # L5 alphabet: r3_L5_<teacher>c<schi>_K<K>_eps<e>[_s<seed>]; L6 window 8: r3_L6_..._n8
    elif name.startswith(("r3_L5_", "r3_L6_")):
        parts = name[6:].split("_")
        t, schi = parts[0].split("c")
        K = int(parts[1][1:])
        eps = float(parts[2][3:])
        extra = {p[0]: p[1:] for p in parts[3:]}
        c.update(teacher=tpath(t), chi=int(schi), init_scale=eps, teacher_classes=f"{CM}/A16K{K}.npz",  # one byte->class map for every teacher (Ward on A16 transfer matrices)
                
                 seed=int(extra.get("s", 0)), n=int(extra.get("n", 16)))
    # L7: r3_L7_<enumname>_c<schi>_<sgd|gd>_eps<e>[_s<seed>]
    elif name.startswith("r3_L7_"):
        parts = name[6:].split("_")
        en, schi, mode, eps = parts[0], int(parts[1][1:]), parts[2], float(parts[3][3:])
        extra = {p[0]: p[1:] for p in parts[4:]}
        c.update(enum_dist=f"{R}/ladder/enum/{en}.npz", chi=schi, init_scale=eps, n=8, seed=int(extra.get("s", 0)))
        if mode == "gd":
            c["exact_gd"] = True
    # L8 (switches at the bottom rung, sampled SGD on the enumerated law): r3_L8_<enum>_c<schi>_<untied|mse|definit>_eps<e>
    elif name.startswith("r3_L8_"):
        parts = name[6:].split("_")
        en, schi, sw, eps = parts[0], int(parts[1][1:]), parts[2], float(parts[3][3:])
        c.update(enum_dist=f"{R}/ladder/enum/{en}.npz", chi=schi, init_scale=eps, n=8)
        c.update({"untied": dict(model="mpslm_untied"), "mse": dict(loss="mse"), "definit": dict(init="default")}[sw])
    # L9 (simplified planted teachers, exact GD): r3_L9_<law>_c<schi>_gd_eps<e>, law in enum/<law>.npz
    elif name.startswith("r3_L9_"):
        parts = name[6:].split("_")
        en, schi, eps = parts[0], int(parts[1][1:]), float(parts[3][3:])
        c.update(enum_dist=f"{R}/ladder/enum/{en}.npz", chi=schi, init_scale=eps, n=8, exact_gd=True)
        extra = {p[0]: p[1:] for p in parts[4:]}
        if "s" in extra:
            c["seed"] = int(extra["s"])
        if "C" in extra:  # C<c>: global-norm clipping (reset-ladder bottom rung BW*, 2026-10-26: deterministic transitions)
            c["clip"] = float(extra["C"])
            c["balance_cpu"] = True
        if "U" in extra:  # U: untied student (exact GD on the untied MPS LM; realizable-teacher study, 2026-10-27)
            c["model"] = "mpslm_untied"
        if "D" in extra:  # D<d>: leaf dimension (d = V = 4: no redundant input-leg directions)
            c["d"] = int(extra["D"])
        if "W" in extra:  # W<sigma>: warm start at the gauge-fixed teacher plus relative noise sigma (report3/realiz.py warm)
            c["init_params"] = f"{R}/ladder/enum/{en}_warm{extra['W']}{'_U' if 'U' in extra else ''}_s{c.get('seed', 0)}.npz"
        if "T" in extra:  # T<k>: steps in thousands (checkpoint spacing scaled)
            c["steps"] = int(extra["T"]) * 1000
            c["ckpt_every"] = int(2650 * c["steps"] / 400000)
    # stepping-stone study: r3_SS_<law>_eps<e> (exact GD, chi 32, 600k steps)
    elif name.startswith("r3_SS_"):
        law, eps = name[6:].rsplit("_eps", 1)
        c.update(enum_dist=f"{R}/ladder/enum/{law}.npz", chi=32, init_scale=float(eps), n=8, exact_gd=True, steps=600000,
                 ckpt_every=3975)
    # reset ladder (2026-10-26): r3_W<chi>_<corpus>_s<seed>[_eps<e>] = the r3_a2 recipe on data/corpora/<corpus>.npz
    elif name.startswith("r3_W"):
        chi, rest = name[4:].split("_", 1)
        corpus, rest = rest.rsplit("_s", 1)
        seed, *opt = rest.split("_")
        opt = {o[:3] if o.startswith("eps") else o[:2]: o[3:] if o.startswith("eps") else o[2:] for o in opt}
        c.update(corpus=corpus, chi=int(chi), seed=int(seed), init_scale=float(opt.get("eps", 0.1)), balance_cpu=True)
        if "lr" in opt:  # _lr<x>: lower lr with lr*steps (and the checkpoint grid) held at the r3_a2 values
            f = 0.02 / float(opt["lr"])
            c.update(lr=float(opt["lr"]), steps=int(400000 * f), ckpt_every=int(2650 * f), ckpt_dense=[int(250 * f), int(25000 * f)])
        if "cl" in opt:  # _clip<c>: global-norm gradient clipping at c (the K=10 corpus diverges at its first escape without it)
            c["clip"] = float(opt["cl"][2:])
    # same-size TinyStories twins: r3_TS_chi<chi>_s<seed>[_eps<e>] (r3_a2 recipe exactly, eps 0.1 unless given)
    elif name.startswith("r3_TS_chi"):
        chi, rest = name[9:].split("_s", 1)
        seed, eps = (rest.split("_eps") + ["0.1"])[:2]
        c.update(chi=int(chi), seed=int(seed), init_scale=float(eps))
    elif name == "r3_Ls_T1_untied_s1":
        c.update(teacher=f"{ST}/T1.npz", model="mpslm_untied", seed=1, init_scale=0.1)
    elif name == "r3_Ls_T1_mse_s1":
        c.update(teacher=f"{ST}/T1.npz", loss="mse", seed=1, init_scale=0.1)
    else:
        raise SystemExit(f"unknown run {name}")
    c["name"] = name
    return c


if __name__ == "__main__":
    print(json.dumps(spec(sys.argv[1])))
