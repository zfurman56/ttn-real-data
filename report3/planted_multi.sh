#!/bin/bash
# Vmapped group trainings (report3/planted_multi.py) under the GPU lock. Usage: planted_multi.sh <tag> '<group json>' [...]
# The common block is merged over the main-run regime BASE below. A group whose runs all have result.json is skipped.
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_PLATFORMS  # GPU training (a caller shell may have JAX_PLATFORMS=cpu for CPU work)
PY=~/venvs/ttnrd/bin/python
BASE='{"task":"text","model":"mpslm","d":32,"n":16,"chi":64,"const":true,"copy":false,"loss":"ce","opt":"gd","lr":0.02,"batch":512,"init":"small_balanced","balance_affine":true,"init_scale":0.1,"log_charge":true,"seed":0}'
while [ $# -ge 2 ]; do
  tag=$1; g=$2; shift 2
  spec=$($PY -c "import json,sys; b=json.loads(sys.argv[1]); g=json.loads(sys.argv[2]); g['common']={**b, **g.get('common',{})}; print(json.dumps(g))" "$BASE" "$g")
  todo=$($PY -c "import json,sys,os; g=json.loads(sys.argv[1]); print(sum(not os.path.exists('results/%s/result.json'%r['name']) for r in g['runs']))" "$spec")
  [ "$todo" = "0" ] && { echo "skip $tag"; continue; }
  echo "$(date +%T) start group $tag" >> logs/r3_p_driver.log
  flock /tmp/r3_gpu.lock $PY report3/planted_multi.py "$spec" >> logs/r3_p_multi_$tag.log 2>&1
  echo "$(date +%T) end group $tag rc=$?" >> logs/r3_p_driver.log
done
