#!/bin/bash
# usage: run_emg_analysis.sh <core> <cpu|cuda> <run_key> [<run_key> ...]  -- sequential, pinned to one core, resumable
cd /home/ubuntu/work/ttn-real-data
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export JAX_PLATFORMS=$2 JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
core=$1; shift; shift
declare -A RUN=([chain_adam]=emg_chain_adam [chain_sgd]=emg_chain_sgd [img_adam]=emg_img_adam [img_sgd]=emg_img_sgd [chain_adam_bal]=emg_chain_adam_bal [img_adam_bal]=emg_img_adam_bal [chain_sgd_copy]=emg_chain_sgd_copy)
for k in "$@"; do
  until [ -f results/${RUN[$k]}/result.json ]; do sleep 30; done
  taskset -c $core $HOME/venvs/ttnrd/bin/python structure_emergence.py "$k"
done
