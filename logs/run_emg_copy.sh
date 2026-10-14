#!/bin/bash
cd /home/ubuntu/work/ttn-real-data
logs/run_emg_analysis.sh 4 cpu chain_sgd_copy
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
taskset -c 4 $HOME/venvs/ttnrd/bin/python structure_emergence.py chain_sgd_copy --drift
