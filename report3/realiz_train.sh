#!/bin/bash
# realizable-teacher study (report3/realiz.py): train a list of runs sequentially under lock $1 (several chains share the A10)
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_COMPILATION_CACHE_DIR
PY=~/venvs/ttnrd/bin/python
mkdir -p logs/realiz
lock=$1; shift
for run in "$@"; do
  [ -f results/$run/result.json ] && { echo "skip $run"; continue; }
  spec=$($PY report3/ladder_runs.py $run) || exit 1
  flock /tmp/rz_$lock.lock bash -c "echo \"\$(date +%T) start $run\" >> logs/realiz/driver.log; taskset -c 0-7 $PY train.py '$spec' >> logs/realiz/$run.log 2>&1"
  echo "$(date +%T) end $run rc=$?" >> logs/realiz/driver.log
done
