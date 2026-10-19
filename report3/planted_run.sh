#!/bin/bash
# Planted benchmark trainings (report3/planted.py). Usage: planted_run.sh <name> '<extra json>' [<name> '<json>' ...]
# Base = the main-run regime (mpslm chi 64, d 32, 16-byte windows, every-position CE, opt gd lr 0.02, batch 512, small_balanced
# + balance_affine, log_charge, resumable). Each training takes /tmp/r3_gpu.lock; finished runs (result.json) are skipped.
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_PLATFORMS  # GPU training (a caller shell may have JAX_PLATFORMS=cpu for CPU work)
PY=~/venvs/ttnrd/bin/python
BASE='{"task":"text","model":"mpslm","d":32,"n":16,"chi":64,"const":true,"copy":false,"loss":"ce","opt":"gd","lr":0.02,"batch":512,"init":"small_balanced","balance_affine":true,"init_scale":0.1,"log_charge":true,"n_eval":20000,"n_eval_curve":2000,"seed":0,"resume":true}'
while [ $# -ge 2 ]; do
  name=$1; extra=$2; shift 2
  [ -f "results/$name/result.json" ] && { echo "skip $name"; continue; }
  cfg=$($PY -c "import json,sys; c=json.loads(sys.argv[1]); c.update(json.loads(sys.argv[2])); c['name']=sys.argv[3]; print(json.dumps(c))" "$BASE" "$extra" "$name")
  echo "$(date +%T) start $name" >> logs/r3_p_driver.log
  flock /tmp/r3_gpu.lock $PY train.py "$cfg" >> logs/$name.log 2>&1
  echo "$(date +%T) end $name rc=$?" >> logs/r3_p_driver.log
done
