#!/bin/bash
# Phase L trainings on CPU (tiny chi; the GPU min-norm init hangs at chi 4). Usage: CORES=a-b report3/ladder_train_cpu.sh RUN [RUN ...]
cd /home/ubuntu/work/ttn-real-data
export JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest
unset JAX_COMPILATION_CACHE_DIR
PY=~/venvs/ttnrd/bin/python
for run in "$@"; do
  [ -f results/$run/result.json ] && { echo "skip $run"; continue; }
  spec=$($PY report3/ladder_runs.py $run) || exit 1
  echo "$(date +%T) start(cpu $CORES) $run" >> logs/ladder/driver.log
  taskset -c $CORES $PY train.py "$spec" >> logs/ladder/$run.log 2>&1
  echo "$(date +%T) end $run rc=$?" >> logs/ladder/driver.log
done
