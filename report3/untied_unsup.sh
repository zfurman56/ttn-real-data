#!/bin/bash
# unsup_quanta caches (GPU, short, per-run lock) + function-side analysis (CPU, 1 thread) for each untied run
cd /home/ubuntu/work/ttn-real-data
PY=~/venvs/ttnrd/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for r in r3_u_chi64_eps0.1_lr0.02 r3_u_chi64_eps0.03_lr0.02 r3_u_chi64_eps0.01_lr0.02 r3_u_chi64_eps0.1_lr0.02_s1; do
  until [ -f results/$r/result.json ]; do sleep 60; done
  flock /tmp/r3_gpu.lock $PY report3/untied.py unsup_eval $r >> logs/r3_u_unsup.log 2>&1
  JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 $PY report3/untied.py unsup_fn $r >> logs/r3_u_unsup.log 2>&1
  echo "UNSUP $r $(date)" >> logs/r3_u_unsup.log
done
