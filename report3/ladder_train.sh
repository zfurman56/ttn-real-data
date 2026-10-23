#!/bin/bash
# Phase L (SLOW_PLAN.md) trainings, one at a time under the GPU lock. Usage: report3/ladder_train.sh RUN [RUN ...]
# A run with results/RUN/result.json is skipped; every run is resumable (cfg resume). Teachers are copied to
# report3/data/_dyn/ladder/teachers/<name>.npz (leaf order of ckpt_*.npz) once trained.
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_COMPILATION_CACHE_DIR
PY=~/venvs/ttnrd/bin/python
TD=/home/ubuntu/work/ttn-real-data/report3/data/_dyn/ladder/teachers
ST=/home/ubuntu/work/ttn-real-data/report3/data/_dyn/stuteach/teachers
CM=/home/ubuntu/work/ttn-real-data/report3/data/_dyn/ladder/classmaps
mkdir -p $TD logs/ladder
# student recipe = r3_a2 (plain SGD lr 0.02, batch 512, small balanced init, every-position CE, 400k steps, dense checkpoints)
BASE='{"task":"text","model":"mpslm","d":32,"n":16,"chi":64,"const":true,"copy":false,"loss":"ce","opt":"gd","lr":0.02,"batch":512,"init":"small_balanced","balance_affine":true,"log_charge":true,"seed":0,"ckpts":60,"ckpt_dense":[250,25000],"n_eval_curve":5000,"resume":true,"steps":400000,"ckpt_every":2650}'
# teacher recipe = T2's teacher txt_mps_chi128_ce_lr0.001 (Adam lr 1e-3, warmup 2% + cosine, batch 256, 40k steps, copy init, CE)
TBASE='{"task":"text","model":"mpslm","form":"cond","n":16,"topo":"balanced","shared":false,"leaf":"patch","init_scale":0.1,"lr":0.001,"steps":40000,"batch":256,"seed":0,"warmup":0.02,"d":32,"h":256,"const":true,"copy":true,"n_eval_curve":5000,"n_eval":100000,"save_params":true,"ckpts":0,"adam_eps":1e-08,"loss":"ce"}'
cfg() {  # name -> json overrides (merged over BASE, or over TBASE for teachers)
  case $1 in
    r3_L_teach_chi16) echo '{"chi":16}';;
    # L4 lockstep shrink (teacher chi / student chi), teachers A64 = txt_mps_chi64_lr0.001_ce, A32 = txt_mps_chi32_lr0.001_ce, A16 = r3_L_teach_chi16
    r3_L4_A64c32_eps0.1)  echo "{\"teacher\":\"$TD/A64.npz\",\"chi\":32,\"init_scale\":0.1}";;
    r3_L4_A64c32_eps0.03) echo "{\"teacher\":\"$TD/A64.npz\",\"chi\":32,\"init_scale\":0.03}";;
    r3_L4_A32c16_eps0.1)  echo "{\"teacher\":\"$TD/A32.npz\",\"chi\":16,\"init_scale\":0.1}";;
    r3_L4_A32c16_eps0.03) echo "{\"teacher\":\"$TD/A32.npz\",\"chi\":16,\"init_scale\":0.03}";;
    r3_L4_A16c8_eps0.1)   echo "{\"teacher\":\"$TD/A16.npz\",\"chi\":8,\"init_scale\":0.1}";;
    r3_L4_A16c8_eps0.03)  echo "{\"teacher\":\"$TD/A16.npz\",\"chi\":8,\"init_scale\":0.03}";;
    r3_L4_A64c32_eps0.1_s1)  echo "{\"teacher\":\"$TD/A64.npz\",\"chi\":32,\"init_scale\":0.1,\"seed\":1}";;
    r3_L4_A32c16_eps0.1_s1)  echo "{\"teacher\":\"$TD/A32.npz\",\"chi\":16,\"init_scale\":0.1,\"seed\":1}";;
    r3_L4_A16c8_eps0.1_s1)   echo "{\"teacher\":\"$TD/A16.npz\",\"chi\":8,\"init_scale\":0.1,\"seed\":1}";;
    # side branch at L3 scale (student of the realisable chi-64 teacher T1, seed 1 = the honest L3 run r3_st_T1_eps0.1_s1)
    r3_Ls_T1_untied_s1) echo "{\"teacher\":\"$ST/T1.npz\",\"model\":\"mpslm_untied\",\"seed\":1,\"init_scale\":0.1}";;
    r3_Ls_T1_mse_s1)    echo "{\"teacher\":\"$ST/T1.npz\",\"loss\":\"mse\",\"seed\":1,\"init_scale\":0.1}";;
    *) echo "unknown run $1" >&2; exit 1;;
  esac
}
for run in "$@"; do
  [ -f results/$run/result.json ] && { echo "skip $run"; continue; }
  case $run in r3_L_teach_*) base=$TBASE;; *) base=$BASE;; esac
  spec=$($PY -c "import json,sys; c={**json.loads(sys.argv[1]), **json.loads(sys.argv[2])}; c['name']=sys.argv[3]; print(json.dumps(c))" "$base" "$(cfg $run)" "$run") || exit 1
  echo "$(date +%T) wait $run" >> logs/ladder/driver.log
  flock /tmp/r3_gpu.lock bash -c "echo \"\$(date +%T) start $run\" >> logs/ladder/driver.log; $PY train.py '$spec' >> logs/ladder/$run.log 2>&1"
  echo "$(date +%T) end $run rc=$?" >> logs/ladder/driver.log
  case $run in r3_L_teach_chi16) cp results/$run/params.npz $TD/A16.npz;; esac
done
