"""Sequential, resumable sweep driver: python run_sweeps.py <group> [--dry]"""
import json
import os
import subprocess
import sys

from train import RESULTS

PY = os.environ.get("TTN_PY", os.path.expanduser("~/jax-metal/bin/python"))  # python with jax
HERE = os.path.dirname(os.path.abspath(__file__))


def g_pilot_text():
    out = []
    variants = {"const": dict(const=True), "copy1": dict(const=True, copy=True),
                "copy03": dict(const=True, copy=True, init_scale=0.3),
                "copy01": dict(const=True, copy=True, init_scale=0.1)}
    for vn, v in variants.items():
        for lr in (1e-3, 3e-3, 1e-2):
            out.append(dict(name=f"pilot_text_{vn}_lr{lr:g}", task="text", chi=32, n=16, steps=10000,
                            lr=lr, save_params=False, **v))
    return out


def g_pilot_img():
    out = []
    variants = {"plain": dict(), "const": dict(const=True), "copy03": dict(const=True, copy=True, init_scale=0.3)}
    for vn, v in variants.items():
        for lr in (1e-4, 3e-4, 1e-3, 3e-3):
            out.append(dict(name=f"pilot_img_{vn}_lr{lr:g}", task="image", dataset="mnist", chi=16,
                            topo="morton", shared=True, steps=10000, lr=lr, save_params=False,
                            n_eval=5000, n_eval_curve=2000, **v))
    return out


TXT = dict(task="text", const=True, copy=True, init_scale=0.1, steps=40000)
IMG = dict(task="image", const=True, copy=True, init_scale=0.3, steps=20000, n_eval=10000, n_eval_curve=2000)


def g_joint_fix():
    """T3 with the Adam-eps / normalised-loss fix (Fable's diagnosis)."""
    out = []
    for n in (3, 7):
        for lr in (3e-4, 1e-3, 3e-3):
            out.append(dict(name=f"jointfix_n{n}_lr{lr:g}", task="text", form="joint", chi=16, n=n, steps=10000,
                            lr=lr, const=True, copy=True, init_scale=0.1, adam_eps=1e-16, save_params=False,
                            n_eval=20000, n_eval_curve=5000))
    return out


def g_bake_text():
    """T1 (conditional) vs T3 (joint least-squares density) at windows of 4 and 8 symbols."""
    out = []
    for n in (3, 7):
        for chi in (16, 32):
            out.append(dict(TXT, name=f"bake_T1_n{n}_chi{chi}", chi=chi, n=n, lr=3e-3, steps=20000))
            out.append(dict(TXT, name=f"bake_T3_n{n}_chi{chi}", form="joint", chi=chi, n=n, lr=JOINT_LR,
                            steps=20000, adam_eps=1e-16))
    return out


JOINT_LR = 3e-3


def g_joint_warm():
    return [dict(TXT, name=f"bake_T3_n7_chi16_warm_lr{lr:g}", form="joint", chi=16, n=7, lr=lr, steps=20000,
                 adam_eps=1e-16, warm_from="bake_T3_n3_chi16") for lr in (3e-4, 1e-3)]


def g_text_scale():
    out = []
    for chi in (4, 8, 16, 32, 64):
        for lr in (1e-3, 3e-3):
            out.append(dict(TXT, name=f"txt_chi{chi}_lr{lr:g}", chi=chi, n=16, lr=lr,
                            ckpts=12 if (chi == 32 and lr == 3e-3) else 0))
    for n in (8, 32):
        out.append(dict(TXT, name=f"txt_n{n}_chi32", chi=32, n=n, lr=3e-3))
    for seed in (1, 2):
        out.append(dict(TXT, name=f"txt_chi32_lr0.003_s{seed}", chi=32, n=16, lr=3e-3, seed=seed))
    return out


def g_text_struct():
    out = []
    for topo in ("perm", "recency"):
        out.append(dict(TXT, name=f"txt_topo_{topo}", chi=32, n=16, lr=3e-3, topo=topo))
    out.append(dict(TXT, name="txt_shared", chi=32, n=16, lr=3e-3, shared=True))
    for sc in (0.3, 1.0):
        out.append(dict(TXT, name=f"txt_init{sc:g}", chi=32, n=16, lr=3e-3, init_scale=sc, ckpts=12))
    out.append(dict(TXT, name="txt_init_random", chi=32, n=16, lr=3e-3, copy=False, init_scale=1.0, ckpts=12))
    return out


def g_text_long():
    return [dict(TXT, name="txt_chi64_long", chi=64, n=16, lr=1e-3, steps=100000)]


def g_text_base():
    out = []
    B = dict(task="text", n=16, steps=40000)
    for lr in (1e-3, 3e-3, 1e-2):
        out.append(dict(B, name=f"tb_linear_lr{lr:g}", model="linear", lr=lr))
    for h in (256, 1024, 4096):
        for lr in (1e-3, 3e-3):
            out.append(dict(B, name=f"tb_mlp_h{h}_lr{lr:g}", model="mlp", d=32, h=h, lr=lr))
    for d, L in ((64, 2), (128, 2), (128, 4)):
        for lr in (1e-3, 3e-3):
            out.append(dict(B, name=f"tb_tf_d{d}_L{L}_lr{lr:g}", model="transformer", d=d, layers=L, lr=lr))
    return out


def g_img_scale():
    out = []
    for ds in ("mnist", "fashion"):
        for chi in (4, 8, 16, 32, 64):
            for lr in ((3e-3,) if chi == 64 else (3e-3, 1e-2)):
                out.append(dict(IMG, name=f"img_{ds}_sh_chi{chi}_lr{lr:g}", dataset=ds, chi=chi, topo="morton",
                                shared=True, lr=lr, ckpts=12 if (chi == 32 and lr == 3e-3) else 0))
        for chi in (8, 16, 32):
            out.append(dict(IMG, name=f"img_{ds}_un_chi{chi}_lr0.003", dataset=ds, chi=chi, topo="morton",
                            shared=False, lr=3e-3))
        for seed in (1, 2):
            out.append(dict(IMG, name=f"img_{ds}_sh_chi32_lr0.003_s{seed}", dataset=ds, chi=32, topo="morton",
                            shared=True, lr=3e-3, seed=seed))
    return out


def g_img_struct():
    out = []
    for ds in ("mnist", "fashion"):
        for topo in ("raster", "perm"):
            out.append(dict(IMG, name=f"img_{ds}_topo_{topo}", dataset=ds, chi=16, topo=topo, shared=True, lr=3e-3))
    out.append(dict(IMG, name="img_mnist_pixel_chi8", dataset="mnist", leaf="pixel", chi=8, topo="morton",
                    shared=True, lr=3e-3, steps=10000))
    for sc in (0.1, 1.0):
        out.append(dict(IMG, name=f"img_mnist_init{sc:g}", dataset="mnist", chi=32, topo="morton", shared=True,
                        lr=3e-3, init_scale=sc, ckpts=12))
    return out


def g_img_base():
    out = []
    for ds in ("mnist", "fashion"):
        B = dict(task="image", dataset=ds, steps=20000, n_eval=10000, n_eval_curve=2000)
        for lr in (1e-3, 3e-3):
            out.append(dict(B, name=f"ib_{ds}_linear_lr{lr:g}", model="linear", lr=lr))
            for h in (128, 512, 2048):
                out.append(dict(B, name=f"ib_{ds}_mlp_h{h}_lr{lr:g}", model="mlp", h=h, lr=lr))
            for c1, c2, h in ((8, 16, 64), (16, 32, 128), (32, 64, 256)):
                out.append(dict(B, name=f"ib_{ds}_cnn_c{c1}_lr{lr:g}", model="cnn", c1=c1, c2=c2, h=h, lr=lr))
    return out


EX = dict(task="text", model="lttn", steps=10000, n_eval=20000, n_eval_curve=5000, save_params=False,
          copy=True, init_scale=0.1, leaf="embed")


def g_explore1():
    out = []
    for lr in (3e-3, 1e-2):
        out.append(dict(EX, name=f"ex_n2_onehot_lr{lr:g}", n=2, leaf="onehot", dims=[74], lr=lr))
    for d1 in (64, 128):
        for ci in (False, True):
            out.append(dict(EX, name=f"ex_n4_onehot_d{d1}_ci{int(ci)}", n=4, leaf="onehot", dims=[74, d1], const_internal=ci, lr=3e-3))
    var = {"base": dict(dims=[32, 32, 32]), "ci": dict(dims=[32, 32, 32], const_internal=True),
           "oh": dict(leaf="onehot", dims=[74, 32, 32]), "oh_ci": dict(leaf="onehot", dims=[74, 32, 32], const_internal=True),
           "oh_ci_wide": dict(leaf="onehot", dims=[74, 48, 48], const_internal=True)}
    for vn, v in var.items():
        for lr in (1e-3, 3e-3):
            out.append(dict(EX, name=f"ex_n8_{vn}_lr{lr:g}", n=8, lr=lr, **v))
    return out


def g_explore2():
    T = dict(task="text", const=True, copy=True, init_scale=0.1, n_eval=20000, n_eval_curve=5000, save_params=False, lr=3e-3)
    out = [dict(T, name="ex2_mps_chi64", model="mpslm", chi=64, d=32, n=16, steps=40000),
           dict(T, name="ex2_n8_chi32_160k", chi=32, n=8, steps=160000),
           dict(T, name="ex2_n8_chi32_B1024", chi=32, n=8, steps=40000, batch=1024),
           dict(T, name="ex2_n8_chi40", chi=40, n=8, steps=40000),
           dict(T, name="ex2_n16_recency", chi=32, n=16, topo="recency", steps=40000),
           dict(T, name="ex2_n16_chain", chi=32, n=16, topo="chain", steps=40000),
           dict(T, name="ex2_mps_chi128", model="mpslm", chi=128, d=32, n=16, steps=40000),
           dict(T, name="ex2_mps_chi64_lr1e-3", model="mpslm", chi=64, d=32, n=16, steps=40000, lr=1e-3),
           dict(T, name="ex2_n16_chi32_160k", chi=32, n=16, steps=160000)]
    return out


def g_als_cmp():
    """SGD on the same 10.24M tokens as the ALS fits (n=4, one-hot leaves)."""
    T = dict(task="text", model="lttn", leaf="onehot", n=4, copy=True, init_scale=0.1, n_eval=100000,
             n_eval_curve=5000, save_params=False, steps=40000, n_train=10240004)
    return [dict(T, name=f"sgd_n4_onehot_chi{c}_lr{lr:g}", dims=[74, c], lr=lr) for c in (32, 64) for lr in (1e-3, 3e-3)]


def g_mps256():
    return [dict(task="text", model="mpslm", chi=256, d=32, n=16, steps=40000, lr=3e-3, const=True, copy=True,
                 init_scale=0.1, n_eval=100000, n_eval_curve=5000, name="ex2_mps_chi256")]


def g_mps_ce():
    B = dict(task="text", model="mpslm", chi=128, d=32, n=16, steps=40000, const=True, copy=True,
             init_scale=0.1, n_eval=100000, n_eval_curve=5000)
    return [dict(B, name="txt_mps_chi128", lr=3e-3),
            dict(B, name="txt_mps_chi128_ce_lr0.003", lr=3e-3, loss="ce"),
            dict(B, name="txt_mps_chi128_ce_lr0.001", lr=1e-3, loss="ce")]


def g_text_chain():
    return [dict(TXT, name=f"txt_chain_chi{c}_lr0.003", chi=c, n=16, lr=3e-3, topo="chain",
                 ckpts=12 if c == 32 else 0) for c in (8, 16, 32, 64)]


def g_text_mps():
    return [dict(task="text", model="mpslm", chi=c, d=32, n=16, steps=40000, lr=3e-3, const=True, copy=True,
                 init_scale=0.1, n_eval=100000, n_eval_curve=5000, name=f"txt_mps_chi{c}") for c in (32, 64)]


# ---- log-loss (softmax cross-entropy) versions: same configs, names suffixed _ce
def ce(cfgs):
    return [dict(c, name=c["name"] + "_ce", loss="ce") for c in cfgs]


def g_ce_text_head():
    M = dict(task="text", model="mpslm", d=32, n=16, steps=40000, const=True, copy=True, init_scale=0.1,
             n_eval=100000, n_eval_curve=5000, loss="ce")
    out = [dict(M, name=f"txt_mps_chi{c}_lr{lr:g}_ce", chi=c, lr=lr) for c in (32, 64) for lr in (1e-3, 3e-3)]
    out += [dict(M, name=f"txt_mps_chi128_ce_lr0.001_s{s}", chi=128, lr=1e-3, seed=s) for s in (1, 2)]
    out += [dict(M, name="txt_mps_chi256_lr0.001_ce", chi=256, lr=1e-3)]
    # balanced tree: one lr, no context-length variants (both were null under squared loss)
    scale = [c for c in g_text_scale() if c["lr"] == 3e-3 and c.get("n") == 16]
    return out + ce(g_text_chain()) + ce(scale)


def g_ce_text_base():
    return ce([c for c in g_text_base() if c.get("layers") != 4])


def g_img_check_mse():
    keep = {f"img_{ds}_sh_chi{chi}_lr0.003" for ds in ("mnist", "fashion") for chi in (16, 32)}
    return [c for c in g_img_scale() if c["name"] in keep]


def g_ce_img_scale():
    return ce(g_img_scale())


def g_ce_img_struct():
    return ce(g_img_struct())


def g_ce_img_base():
    return ce(g_img_base())


def g_ce_text_struct():
    return ce(g_text_struct())


def g_ce_img_short():
    """log-loss image TTNs memorise the training set (train CE -> 0, held-out log-loss blows up after ~3k steps):
    the same configs with a 4k-step schedule, i.e. early stopping by schedule length"""
    return [dict(c, name=c["name"].replace("_ce", "_4k_ce"), steps=4000, ckpts=0) for c in g_ce_img_scale()
            if "_s" not in c["name"].split("lr")[-1] and c["lr"] == 3e-3]


def g_checks():
    """Follow-up checks suggested in review: loss parametrisation, context length, stronger transformers."""
    M = dict(task="text", model="mpslm", d=32, steps=40000, const=True, copy=True, init_scale=0.1,
             n_eval=100000, n_eval_curve=5000, chi=128)
    out = [dict(M, name=f"txt_mps_chi128_lr{lr:g}_brier_sm", n=16, lr=lr, loss="brier_sm") for lr in (1e-3, 3e-3)]
    out += [dict(M, name=f"txt_mps_chi128_n{n}_lr0.001_ce", n=n, lr=1e-3, loss="ce") for n in (8, 32, 64)]
    TF = dict(task="text", model="transformer", steps=40000, loss="ce", n_eval=100000, n_eval_curve=5000)
    out += [dict(TF, name=f"tb_tf_d128_L2_n{n}_lr0.003_ce", n=n, d=128, layers=2, lr=3e-3) for n in (8, 32, 64)]
    out += [dict(TF, name=f"tb_tf_d256_L4_lr{lr:g}_ce", n=16, d=256, layers=4, lr=lr) for lr in (1e-3, 3e-4)]
    out += [dict(TF, name="tb_tf_d128_L2_lr0.003_160k_ce", n=16, d=128, layers=2, lr=3e-3, steps=160000)]
    return out


# ---- report 2: emergence of structure over training, Adam (copy init) vs plain SGD (small balanced init)
EMG_CHAIN = dict(task="text", model="mpslm", d=32, n=16, chi=64, steps=40000, const=True, n_eval=100000,
                 n_eval_curve=5000, loss="ce")
EMG_IMG = dict(IMG, dataset="mnist", chi=16, topo="morton", shared=True)
EMG_SGD = dict(opt="sgd", init="small_balanced", copy=False)
EMG_CHAIN_SCALE, EMG_IMG_SCALE = 0.1, 0.8  # 'small': img output ~6e-5 at 0.8 (0.5 gives 1e-17, a dead saddle)


def g_emg_pilot():
    out = [dict(EMG_CHAIN, **EMG_SGD, name=f"emg_pilot_chain_sgd_lr{lr:g}", init_scale=EMG_CHAIN_SCALE, lr=lr, steps=3000,
                n_eval=5000, n_eval_curve=2000, save_params=False) for lr in (0.3, 1.0, 3.0, 10.0)]
    out += [dict(EMG_IMG, **EMG_SGD, name=f"emg_pilot_img_sgd_lr{lr:g}", init_scale=EMG_IMG_SCALE, lr=lr, steps=3000,
                 n_eval=5000, n_eval_curve=2000, save_params=False) for lr in (0.1, 0.3, 1.0, 3.0)]
    # round 2: every lr above overshoots when the output escapes the small-init saddle (loss spikes of 10-1e9x) -> smaller
    # lrs, 6k steps since the plateau scales ~1/lr
    out += [dict(EMG_CHAIN, **EMG_SGD, name=f"emg_pilot_chain_sgd_lr{lr:g}_6k", init_scale=EMG_CHAIN_SCALE, lr=lr, steps=6000,
                 n_eval=5000, n_eval_curve=2000, save_params=False) for lr in (0.03, 0.1)]
    out += [dict(EMG_IMG, **EMG_SGD, name=f"emg_pilot_img_sgd_lr{lr:g}_6k", init_scale=EMG_IMG_SCALE, lr=lr, steps=6000,
                 n_eval=5000, n_eval_curve=2000, save_params=False) for lr in (0.01, 0.03)]
    # round 3: lr0.1 (chain) and lr0.03 (img) are smooth, 0.3 / 0.1 spike -> try the midpoints
    out += [dict(EMG_CHAIN, **EMG_SGD, name="emg_pilot_chain_sgd_lr0.2_6k", init_scale=EMG_CHAIN_SCALE, lr=0.2, steps=6000,
                 n_eval=5000, n_eval_curve=2000, save_params=False),
            dict(EMG_IMG, **EMG_SGD, name="emg_pilot_img_sgd_lr0.05_6k", init_scale=EMG_IMG_SCALE, lr=0.05, steps=6000,
                 n_eval=5000, n_eval_curve=2000, save_params=False)]
    return out



# from the pilots: the largest lr without a loss excursion when the output escapes the small-init saddle
# (chain 0.2 and img 0.05 overshoot by ~10-70%, larger lrs by up to 1e9x); 4x the Adam steps since SGD is much slower
EMG_CHAIN_SGD_LR, EMG_IMG_SGD_LR, EMG_CHAIN_SGD_STEPS, EMG_IMG_SGD_STEPS = 0.1, 0.03, 160000, 80000


def g_emg_final():
    out = [dict(EMG_CHAIN, name="emg_chain_adam", copy=True, init_scale=0.1, lr=3e-3, ckpts=30),  # = txt_mps_chi64_lr0.003_ce
           dict(EMG_IMG, name="emg_img_adam", lr=3e-3, ckpts=30)]  # = img_mnist_sh_chi16_lr0.003
    if EMG_CHAIN_SGD_LR:
        out.append(dict(EMG_CHAIN, **EMG_SGD, name="emg_chain_sgd", init_scale=EMG_CHAIN_SCALE, lr=EMG_CHAIN_SGD_LR,
                        steps=EMG_CHAIN_SGD_STEPS, ckpts=30))
    if EMG_IMG_SGD_LR:
        out.append(dict(EMG_IMG, **EMG_SGD, name="emg_img_sgd", init_scale=EMG_IMG_SCALE, lr=EMG_IMG_SGD_LR,
                        steps=EMG_IMG_SGD_STEPS, ckpts=30))
    return out



# pilots (3k steps): lr 0.3 train-loss spike (5.3 > log 73) and val bpb 31; lr 0.1 smooth train loss but last-position val bpb
# 4.8 -> 8.5 excursion; lr 0.03 monotone (val 3.57 at 3k) -> 0.03, same 160k steps as emg_chain_sgd
EMG_CHAIN_SGD_COPY_LR = 0.03


def g_emg_ctrl():
    """Controls for the optimiser-vs-init confound: Adam from the SAME small balanced inits as the SGD runs, and SGD from the
    copy init (pilot lrs first)."""
    out = [dict(EMG_CHAIN, **EMG_SGD, name="emg_chain_adam_bal", init_scale=EMG_CHAIN_SCALE, ckpts=30) | dict(opt="adam", lr=3e-3),
           dict(EMG_IMG, **EMG_SGD, name="emg_img_adam_bal", init_scale=EMG_IMG_SCALE, ckpts=30) | dict(opt="adam", lr=3e-3)]
    out += [dict(EMG_CHAIN, name=f"emg_pilot_chain_sgdcopy_lr{lr:g}", copy=True, init_scale=0.1, opt="sgd", lr=lr, steps=3000,
                 n_eval=5000, n_eval_curve=2000, save_params=False) for lr in (0.03, 0.1, 0.3)]
    if EMG_CHAIN_SGD_COPY_LR:
        out.append(dict(EMG_CHAIN, name="emg_chain_sgd_copy", copy=True, init_scale=0.1, opt="sgd", lr=EMG_CHAIN_SGD_COPY_LR,
                        steps=EMG_CHAIN_SGD_STEPS, ckpts=30))
    return out


GROUPS = {k[2:]: v for k, v in globals().items() if k.startswith("g_")}

def run_one(cfg):
    r = subprocess.run([PY, os.path.join(HERE, "train.py"), json.dumps(cfg)], cwd=HERE,
                       env={"JAX_PLATFORMS": "cpu", **os.environ}, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    print("\n".join(out[-1:] if r.returncode == 0 else [f"[{cfg['name']}] FAILED"] + out[-15:]), flush=True)


if __name__ == "__main__":
    # python run_sweeps.py <group>[,<group>...] [--workers N] [--dry]
    from concurrent.futures import ThreadPoolExecutor
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
    todo = []
    for group in sys.argv[1].split(","):
        for cfg in GROUPS[group]():
            if not os.path.exists(os.path.join(RESULTS, cfg["name"], "result.json")) and cfg not in todo:
                todo.append(cfg)
    for cfg in todo:
        print(">>", cfg["name"], flush=True)
    if "--dry" not in sys.argv:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(run_one, todo))
