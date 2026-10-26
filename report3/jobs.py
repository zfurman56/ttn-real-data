"""Report-3 job lists (phase A). Nothing here runs on import; run_when_free.sh launches groups.

python report3/jobs.py --list [group,...]          print jobs (name, device, est. minutes, done?) and group totals
python report3/jobs.py --run group[,group] [--workers N] [--no-measure]
        groups run in the given order (launch CPU and GPU groups as two separate processes to overlap them); train every job whose results/<name>/result.json is missing (GPU jobs one at a time, CPU jobs on a pool of
        <= N single-threaded processes), then run its dyn_measure post-step unless report3/data/dyn/<name>.json exists.
        Logs: logs/r3_<name>.log, logs/r3_dyn_<name>.log.

Groups (the user's guidance: the saddle-to-saddle regime may only hold for SGD from small balanced init; lrs are chosen for
stability / speed and the charge drift is REPORTED, not gated on; Adam / copy-init runs are descriptive comparisons only):
  A0_strata    CPU  stratum-invariance test: is a fixed-Tucker-rank stratum of the TIED chain core invariant under small-lr GD
                    from a balanced init? chain chi=8, rank 3 on the state legs, "aligned" (in = out state subspace, containing h0
                    and the support of B: expected invariant) and "independent" (different in / out subspaces); positive control:
                    untied text tree (n=8, chi=8, every internal bond rank 3, aligned). float32 and float64 each: under exact
                    invariance s_3/s_0 tracks the precision floor (1e-7 vs 1e-16); a first-order leak is precision independent.
                    Smoke (1000 steps, x64): aligned chain and tree stay at 1e-16..1e-15; independent chain leaks to 3e-2.
  A1_ladder    CPU  chi-ladder chi in {1,2,3,4,6,8,12,16,24,32} with the published chi=64 recipe (Adam + warmup/cosine + clip,
                    copy init 0.1, log-loss, 40k steps, batch 256 = txt_mps_chi64_lr0.003_ce), seed duplicates for chi <= 8;
                    chi=64 reuses txt_mps_chi64_lr0.003_ce. Post: dyn_measure --final.
  A2_pilot     GPU  lr pilot for the regime runs: chi=64, plain constant-lr minibatch SGD (opt="gd": no warmup / decay / clip),
                    small balanced init (affine), eps=0.1, batch 512, lr in {0.1, 0.05, 0.02}, 30k steps, 100 checkpoints.
                    (CPU smoke at chi=4: lr 0.3 and 0.1 diverge to NaN at the first escape without clipping, lr 0.03 survives;
                    its one escape moves the charge by ~20-40% of the Gramians.)
  A2_main      GPU  regime runs: chi=64, opt="gd", small balanced init eps in {0.1, 0.03, 0.01} (descriptive ladder), batch 512,
                    lr = pick_lr() (largest finite / spike-free A2_pilot lr; A2_LR_DEFAULT if no pilot results), ~8000 units of
                    gradient-flow time (lr x steps; the report-2 SGD run had ~8000), +25% / +50% for the smaller eps;
                    checkpoints: 150 uniform + every 250 steps up to 25k + a 60-point log grid (~260). Post: dyn_measure (all).
  A2_main32    GPU  the same at chi=32 (fallback).
  A2_fullbatch GPU  optional check: true full-batch GD on a fixed set of 8192 windows (batch = 8192), chi=64, eps=0.1,
                    ~2000 units of GF time.
  A2_adam      GPU  descriptive comparisons with the same dense checkpoints: Adam copy init (= published recipe) and Adam from the
                    small balanced init.
  A3_pairs     GPU  cross-space utility corpora (data/corpora, built by corpora.py): pairs_indep0 (utility 0), pairs_indep (w1 tells
                    only len(w2)), pairs_rep50 (0.5), pairs_rep100 (1) x seeds 0,1,2, small-balanced SGD with the existing
                    report-2 recipe (emg_chain_sgd: SGD lr 0.1, warmup/cosine, clip 1, 160k steps, 30 log checkpoints).
Estimated minutes: GPU from the report-2 A10 runs (chi=64 chain, batch 256: ~440 steps/s for both Adam and SGD; batch 512 assumed
~300 steps/s; each eval / checkpoint ~0.3 s); CPU from a single-thread smoke on this (loaded) machine (chi=16, d=16, batch 256:
116 steps/s; cost ~ chi^2 d). dyn_measure: ~85 s per chi=64 checkpoint on one CPU thread (61 s of it the lag probe; 18 s cold
min-norm); on the GPU assumed ~5 s (UNVERIFIED).
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
DYN = os.path.join(HERE, "data", "dyn")
LOGS = os.path.join(ROOT, "logs")
PY = os.environ.get("TTN_PY", os.path.expanduser("~/venvs/ttnrd/bin/python"))
CPU_ENV = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
GPU_ENV = dict(XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="4")

# ------------------------------------------------------------------------------------------------ recipes
CHAIN = dict(task="text", model="mpslm", d=32, n=16, chi=64, const=True, loss="ce", n_eval=100000, n_eval_curve=5000)
PUBLISHED = dict(CHAIN, steps=40000, lr=3e-3, copy=True, init_scale=0.1)          # = txt_mps_chi64_lr0.003_ce (Adam default)
SMALL_BAL = dict(init="small_balanced", balance_affine=True, copy=False)
GD = dict(opt="gd", log_charge=True)
EMG_SGD = dict(CHAIN, opt="sgd", init="small_balanced", copy=False, init_scale=0.1, lr=0.1, steps=160000, ckpts=30)  # emg_chain_sgd
A2_LRS = (0.1, 0.05, 0.02)
A2_LR_DEFAULT = 0.03     # used by A2_main until A2_pilot results exist (stable in the chi=4 CPU smoke)
A2_GF_TIME = 8000.0
A2_EPS = (0.1, 0.03, 0.01)
A2_BATCH = 512


def gpu_min(steps, sps=300.0, n_ckpt=0, n_eval=0):
    return round(steps / sps / 60 + 0.3 * (n_ckpt + n_eval) / 60 + 0.5, 1)


def cpu_min(steps, chi, d, batch=256, n_win=16):
    sps = min(200.0, 116.0 * (16 * 16 * 16) / (chi * chi * d) * (256 / batch) * (16 / n_win))
    return round(steps / sps / 60 + 0.5, 1)


def job(cfg, device, est, measure=None, note=""):
    return dict(cfg=cfg, device=device, est_min=est, measure=measure, note=note)


# ------------------------------------------------------------------------------------------------ groups
def g_A0_strata():
    out = []
    base = dict(task="text", n=16, steps=6000, lr=0.03, const=True, copy=False, init="small_balanced", init_scale=0.1, opt="gd",
                batch=128, ckpt_every=100, n_eval=5000, n_eval_curve=1000, loss="ce", save_params=False, init_rank=3)
    for prec in ("f32", "f64"):
        x64 = prec == "f64"
        for mode in ("aligned", "independent"):
            cfg = dict(base, name=f"r3_a0_chain_{mode}_{prec}", model="mpslm", chi=8, d=8, balance_affine=True, init_rank_mode=mode,
                       x64=x64, log_charge=True)
            out.append(job(cfg, "cpu", round(cpu_min(6000, 8, 8, 128) * (2.4 if x64 else 1), 1), ["--sections", "tucker,charge,loss"]))
        cfg = dict(base, name=f"r3_a0_tree_{prec}", model="ttn", n=8, chi=8, topo="balanced", shared=False, init_scale=0.5, x64=x64)
        out.append(job(cfg, "cpu", 6.5 if x64 else 3.0, ["--sections", "tucker"], "smoke: 63 s / 1000 steps in x64"))
    return out


def g_A1_ladder():
    out = []
    for chi in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        for seed in ((0, 1) if chi <= 8 else (0,)):
            name = f"r3_a1_chain_chi{chi}" + (f"_s{seed}" if seed else "")
            out.append(job(dict(PUBLISHED, name=name, chi=chi, seed=seed), "cpu", cpu_min(40000, chi, 32), ["--final"]))
    return out


def a2_name(chi, eps, lr, tag=""):
    return f"r3_a2_chi{chi}_eps{eps:g}_lr{lr:g}{tag}"


def g_A2_pilot():
    out = []
    for lr in A2_LRS:
        cfg = dict(CHAIN, **SMALL_BAL, **GD, name=f"r3_a2pilot_chi64_lr{lr:g}", init_scale=0.1, lr=lr, batch=A2_BATCH, steps=30000,
                   ckpt_every=300, save_params=False)
        out.append(job(cfg, "gpu", gpu_min(30000, n_ckpt=100), ["--sections", "tucker,charge,loss,output", "--every", "2"]))
    return out


def pick_lr(spike=0.10):
    """Largest A2_pilot lr whose run finished with finite losses and no train-loss excursion > `spike` (relative) above the
    running minimum; A2_LR_DEFAULT if no pilot finished."""
    ok = []
    for lr in A2_LRS:
        fn = os.path.join(RESULTS, f"r3_a2pilot_chi64_lr{lr:g}", "result.json")
        if not os.path.exists(fn):
            continue
        r = json.load(open(fn))
        tl = [v for _, v in r["train_loss"]]
        finite = r["steps_done"] >= r["cfg"]["steps"] and all(v == v and abs(v) < 1e30 for v in tl)
        runmin, worst = float("inf"), 0.0
        for v in tl:
            runmin = min(runmin, v)
            worst = max(worst, v / runmin - 1)
        if finite and worst <= spike:
            ok.append(lr)
    return max(ok) if ok else A2_LR_DEFAULT


def a2_cfg(chi, eps, lr, tag=""):
    steps = int(round(A2_GF_TIME / lr * {0.1: 1.0, 0.03: 1.25, 0.01: 1.5}.get(eps, 1.5) / 1000)) * 1000
    every = max(50, int(round(steps / 150 / 50)) * 50)
    cfg = dict(CHAIN, **SMALL_BAL, **GD, name=a2_name(chi, eps, lr, tag), chi=chi, init_scale=eps, lr=lr, batch=A2_BATCH,
               steps=steps, ckpt_every=every, ckpt_dense=[250, 25000], ckpts=60)
    return cfg, steps


def g_A2_main(chi=64):
    lr = pick_lr()
    out = []
    for eps in A2_EPS:
        cfg, steps = a2_cfg(chi, eps, lr)
        out.append(job(cfg, "gpu", gpu_min(steps, sps=300 if chi == 64 else 400, n_ckpt=260), [],
                       f"lr={lr:g} from pick_lr(); dyn_measure ~260 ckpts x ~5 s GPU (unverified) = ~22 min extra"))
    return out


def g_A2_main32():
    return g_A2_main(32)


def g_A2_fullbatch():
    lr = pick_lr()
    steps = int(round(2000 / lr / 1000)) * 1000
    cfg = dict(CHAIN, **SMALL_BAL, **GD, name=f"r3_a2fb_chi64_eps0.1_lr{lr:g}", init_scale=0.1, lr=lr, fixed_windows=8192,
               batch=8192, steps=steps, ckpt_every=max(50, int(round(steps / 150 / 50)) * 50), ckpt_dense=[250, 25000], ckpts=60)
    return [job(cfg, "gpu", gpu_min(steps, sps=40, n_ckpt=260), [], "optional; ~16x the per-step cost of batch 512 (assumed)")]


def g_A2_adam():
    dense = dict(ckpt_every=200, ckpts=60)
    return [job(dict(PUBLISHED, **dense, name="r3_a2adam_copy", log_charge=True), "gpu", gpu_min(40000, sps=440, n_ckpt=260), [],
                "descriptive comparison (published recipe)"),
            job(dict(PUBLISHED, **SMALL_BAL, **dense, name="r3_a2adam_bal", log_charge=True), "gpu",
                gpu_min(40000, sps=440, n_ckpt=260), [], "descriptive comparison (Adam from the small balanced init)")]


A3_CORPORA = ("pairs_indep0", "pairs_indep", "pairs_rep50", "pairs_rep100")


def g_A3_pairs():
    out = []
    for corpus in A3_CORPORA:
        for seed in (0, 1, 2):
            cfg = dict(EMG_SGD, name=f"r3_a3_{corpus}_s{seed}", corpus=corpus, seed=seed)
            out.append(job(cfg, "gpu", gpu_min(160000, sps=420, n_ckpt=31), ["--minnorm-every", "1"],
                           "corpus from data/corpora (other agent); skipped if missing"))
    return out


def g_A3_pairs_smallchi():
    """chi-ladder fingerprint (2026-10-25): the A3 word-pair dose-response at chi 16 and 8 (seeds 0, 1), same recipe."""
    out = []
    for chi in (16, 8):
        for corpus in A3_CORPORA:
            for seed in (0, 1):
                cfg = dict(EMG_SGD, name=f"r3_a3_{corpus}_c{chi}_s{seed}", corpus=corpus, seed=seed, chi=chi, balance_cpu=True)
                out.append(job(cfg, "gpu", gpu_min(160000, sps=420, n_ckpt=31), ["--minnorm-every", "1"], ""))
    return out


GROUPS = {k[2:]: v for k, v in dict(globals()).items() if k.startswith("g_")}


# ------------------------------------------------------------------------------------------------ runner
def done(j):
    return os.path.exists(os.path.join(RESULTS, j["cfg"]["name"], "result.json"))


def measured(j):
    return os.path.exists(os.path.join(DYN, j["cfg"]["name"] + ".json"))


def _sh(cmd, env, logf):
    with open(logf, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def train_job(j):
    name, env = j["cfg"]["name"], (CPU_ENV if j["device"] == "cpu" else GPU_ENV)
    if j["cfg"].get("corpus") and not os.path.exists(os.path.join(ROOT, "data", "corpora", j["cfg"]["corpus"] + ".npz")):
        print(f"[skip] {name}: corpus {j['cfg']['corpus']} missing", flush=True)
        return False
    if not done(j):
        t0 = time.time()
        rc = _sh([PY, "train.py", json.dumps(j["cfg"])], env, os.path.join(LOGS, f"r3_{name}.log"))
        print(f"[{'ok' if rc == 0 else 'FAILED rc=%d' % rc}] train {name} ({(time.time() - t0) / 60:.1f} min, est {j['est_min']})",
              flush=True)
        return rc == 0
    return True


def measure_job(j, device=None):
    name = j["cfg"]["name"]
    env = CPU_ENV if (device or j["device"]) == "cpu" else GPU_ENV
    if j["measure"] is not None and not measured(j):
        t0 = time.time()
        rc = _sh([PY, "dyn_measure.py", name] + list(j["measure"]), env, os.path.join(LOGS, f"r3_dyn_{name}.log"))
        print(f"[{'ok' if rc == 0 else 'FAILED rc=%d' % rc}] dyn_measure {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_job(j, measure=True):
    if train_job(j) and measure:
        measure_job(j)


def jobs_of(groups):
    out, seen = [], set()
    for g in groups.split(","):
        for j in GROUPS[g]():
            if j["cfg"]["name"] not in seen:
                seen.add(j["cfg"]["name"])
                out.append(j)
    return out


def main():
    a = sys.argv[1:]
    if not a or "--list" in a:
        groups = next((x for x in a if not x.startswith("--")), ",".join(GROUPS))
        for g in groups.split(","):
            js = GROUPS[g]()
            tot = {"cpu": 0.0, "gpu": 0.0}
            print(f"== {g}")
            for j in js:
                tot[j["device"]] += j["est_min"]
                print(f"  {j['cfg']['name']:42s} {j['device']} {j['est_min']:6.1f} min  {'done' if done(j) else '    '}"
                      f"{' measured' if measured(j) else ''}  {j['note']}")
            print(f"  total: GPU {tot['gpu']:.0f} min, CPU {tot['cpu']:.0f} CPU-min")
        return
    groups = a[a.index("--run") + 1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 24
    measure = "--no-measure" not in a
    gpu_par = int(a[a.index("--gpu-par") + 1]) if "--gpu-par" in a else 1      # concurrent GPU trainings
    meas_par = int(a[a.index("--meas-par") + 1]) if "--meas-par" in a else 1    # concurrent measurements (overlap training)
    meas_dev = a[a.index("--meas-dev") + 1] if "--meas-dev" in a else None      # "cpu" / "gpu" (default: the job's device)
    os.makedirs(LOGS, exist_ok=True)
    mex = ThreadPoolExecutor(meas_par)          # measurements run in the background while the next jobs train
    mfuts = []
    for g in groups.split(","):  # groups in order (A2_main's lr is picked only after A2_pilot has finished)
        js = jobs_of(g)
        gpu = [j for j in js if j["device"] == "gpu"]
        cpu = [j for j in js if j["device"] == "cpu"]
        print(f"{time.strftime('%F %T')} group {g}: {len(cpu)} CPU jobs (<= {workers} workers), {len(gpu)} GPU jobs "
              f"({gpu_par} at a time), measurement overlapped ({meas_par} at a time)", flush=True)

        def tr_then_queue(j):
            if train_job(j) and measure:
                mfuts.append(mex.submit(measure_job, j, meas_dev))
        with ThreadPoolExecutor(max(1, min(workers, len(cpu) or 1))) as ex, ThreadPoolExecutor(gpu_par) as gx:
            futs = [ex.submit(tr_then_queue, j) for j in cpu] + [gx.submit(tr_then_queue, j) for j in gpu]
            for f in futs:
                f.result()
        if g == "A2_pilot":  # A2_main picks its lr from the pilot's measurements
            for f in mfuts:
                f.result()
        print(f"{time.strftime('%F %T')} group {g}: trained", flush=True)
    for f in mfuts:
        f.result()
    mex.shutdown()
    print(f"{time.strftime('%F %T')} all groups trained and measured", flush=True)


if __name__ == "__main__":
    main()
