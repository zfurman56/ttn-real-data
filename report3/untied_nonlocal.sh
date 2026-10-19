#!/bin/bash
# non-local / name-priming lite eval (GPU, per-run lock) for tied and untied runs once the untied trainings are done
cd /home/ubuntu/work/ttn-real-data
PY=~/venvs/ttnrd/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
flock /tmp/r3_gpu.lock $PY report3/untied.py nonlocal r3_a2_chi64_eps0.1_lr0.02 r3_a2_chi64_eps0.03_lr0.02 r3_a2_chi64_eps0.01_lr0.02 >> logs/r3_u_nonlocal.log 2>&1
for r in r3_u_chi64_eps0.1_lr0.02 r3_u_chi64_eps0.03_lr0.02 r3_u_chi64_eps0.01_lr0.02 r3_u_chi64_eps0.1_lr0.02_s1; do
  until [ -f results/$r/result.json ]; do sleep 60; done
  flock /tmp/r3_gpu.lock $PY report3/untied.py nonlocal $r >> logs/r3_u_nonlocal.log 2>&1
done
echo NONLOCAL_DONE >> logs/r3_u_nonlocal.log
