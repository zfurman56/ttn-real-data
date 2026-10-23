#!/bin/bash
# report3/ladder_job.sh CORE LOGNAME [GPU] -- ladder.py args...   (CPU job pinned to CORE; GPU=1 -> lock-free GPU measurement job)
cd /home/ubuntu/work/ttn-real-data
core=$1; name=$2; shift 2
if [ "$1" = "GPU" ]; then export LADDER_GPU=1; shift; fi
[ "$1" = "--" ] && shift
export LADDER_CORE=$core JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
unset JAX_COMPILATION_CACHE_DIR
exec taskset -c $core ~/venvs/ttnrd/bin/python report3/ladder.py "$@" >> logs/ladder/$name.log 2>&1
