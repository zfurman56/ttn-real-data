#!/bin/bash
# Phase L trainings, one at a time under the GPU lock (run table: report3/ladder_runs.py). Usage: report3/ladder_train2.sh RUN [RUN ...]
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_COMPILATION_CACHE_DIR
PY=~/venvs/ttnrd/bin/python
mkdir -p logs/ladder
for run in "$@"; do
  [ -f results/$run/result.json ] && { echo "skip $run"; continue; }
  spec=$($PY report3/ladder_runs.py $run) || exit 1
  echo "$(date +%T) wait $run" >> logs/ladder/driver.log
  flock ${LADDER_LOCK:-/tmp/r3_gpu.lock} bash -c "echo \"\$(date +%T) start $run\" >> logs/ladder/driver.log; taskset -c 0-19 $PY train.py '$spec' >> logs/ladder/$run.log 2>&1"
  echo "$(date +%T) end $run rc=$?" >> logs/ladder/driver.log
done
