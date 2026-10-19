#!/bin/bash
# Run one stuteach.py CPU subcommand single-threaded and pinned to one core: report3/stuteach_cpu.sh CORE LOG args...
cd /home/ubuntu/work/ttn-real-data
core=$1; logf=$2; shift 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
unset JAX_COMPILATION_CACHE_DIR
exec taskset -c $core ~/venvs/ttnrd/bin/python report3/stuteach.py "$@" > $logf 2>&1
