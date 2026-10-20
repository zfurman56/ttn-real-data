#!/bin/bash
# Repeatedly measure the TinyStories-mixture runs while they train (one single-core process per run; resumable cache).
cd /home/ubuntu/work/ttn-real-data
export JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
runs="${TSRUNS:-r3_p_ts_p0.03_r0.875 r3_p_ts_p0.03_r0.5 r3_p_ts_p0.01_r0.875 r3_p_ts_p0.03_r0 r3_p_ts_p0.01_r0}"
while true; do
  n=0; for r in $runs; do taskset -c $((24+n)) ~/venvs/ttnrd/bin/python report3/planted_tsmeasure.py $r 2 >> logs/r3_p_tsmeasure_$r.log 2>/dev/null & n=$((n+1)); done; wait
  all=1; for r in $runs; do [ -f results/$r/result.json ] || all=0; done
  [ $all = 1 ] && { n=0; for r in $runs; do taskset -c $((24+n)) ~/venvs/ttnrd/bin/python report3/planted_tsmeasure.py $r 1 >> logs/r3_p_tsmeasure_$r.log 2>/dev/null & n=$((n+1)); done; wait; break; }
  sleep 600
done
