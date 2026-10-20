#!/bin/bash
# Student-teacher trainings (report3/stuteach.py) under the GPU lock, one at a time, after the planted chain.
# Usage: report3/stuteach_train.sh RUN [RUN ...]   (RUN keys defined below; a run with result.json is skipped; resumable)
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_COMPILATION_CACHE_DIR
PY=~/venvs/ttnrd/bin/python
TD=/home/ubuntu/work/ttn-real-data/report3/data/_dyn/stuteach/teachers
BASE='{"task":"text","model":"mpslm","d":32,"n":16,"chi":64,"const":true,"copy":false,"loss":"ce","opt":"gd","lr":0.02,"batch":512,"init":"small_balanced","balance_affine":true,"log_charge":true,"seed":0,"ckpts":60,"ckpt_dense":[250,25000],"n_eval_curve":5000,"resume":true}'
cfg() {  # name -> json overrides
  case $1 in
    r3_st_T1_eps0.1)  echo "{\"teacher\":\"$TD/T1.npz\",\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650}";;
    r3_st_T1_eps0.03) echo "{\"teacher\":\"$TD/T1.npz\",\"init_scale\":0.03,\"steps\":500000,\"ckpt_every\":3350}";;
    r3_st_T1_eps0.01) echo "{\"teacher\":\"$TD/T1.npz\",\"init_scale\":0.01,\"steps\":600000,\"ckpt_every\":4000}";;
    r3_st_T2_eps0.1)  echo "{\"teacher\":\"$TD/T2.npz\",\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650}";;
    r3_st_T1_eps0.1_s1) echo "{\"teacher\":\"$TD/T1.npz\",\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650,\"seed\":1}";;
    r3_st_T1_eps0.1_lr0.005) echo "{\"teacher\":\"$TD/T1.npz\",\"init_scale\":0.1,\"lr\":0.005,\"steps\":800000,\"ckpt_every\":10600,\"ckpt_dense\":[1000,100000]}";;
    r3_st_T2_eps0.1_s1) echo "{\"teacher\":\"$TD/T2.npz\",\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650,\"seed\":1}";;
    r3_st_T1m4_eps0.1) echo "{\"teacher\":\"$TD/T1.npz\",\"teacher_markov\":4,\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650}";;
    r3_st_T1m8_eps0.1) echo "{\"teacher\":\"$TD/T1.npz\",\"teacher_markov\":8,\"init_scale\":0.1,\"steps\":400000,\"ckpt_every\":2650}";;
    *) echo "unknown run $1" >&2; exit 1;;
  esac
}
for run in "$@"; do
  [ -f results/$run/result.json ] && { echo "skip $run"; continue; }
  spec=$($PY -c "import json,sys; c={**json.loads(sys.argv[1]), **json.loads(sys.argv[2])}; c['name']=sys.argv[3]; print(json.dumps(c))" "$BASE" "$(cfg $run)" "$run")
  echo "$(date +%T) wait $run" >> logs/stuteach/driver.log
  flock /tmp/r3_gpu.lock bash -c "echo \"\$(date +%T) start $run\" >> logs/stuteach/driver.log; $PY train.py '$spec' >> logs/stuteach/$run.log 2>&1"
  echo "$(date +%T) end $run rc=$?" >> logs/stuteach/driver.log
done
