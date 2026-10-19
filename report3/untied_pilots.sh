#!/bin/bash
# lr 0.005 pilots (below the edge of stability at the escape) for tied and untied chains, eps 0.1; per-run GPU lock
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
until [ -f results/r3_u_chi64_eps0.01_lr0.02/result.json ]; do sleep 60; done
for spec in "mpslm_untied r3_u_chi64_eps0.1_lr0.005" "mpslm r3_u_tiedref_chi64_eps0.1_lr0.005"; do
  set -- $spec
  [ -f results/$2/result.json ] && continue
  cfg=$($PY -c "import json; c=json.load(open('results/r3_a2_chi64_eps0.1_lr0.02/run_cfg.json')); c.update(model='$1', name='$2', lr=0.005, steps=120000, ckpt_every=1000, ckpt_dense=[250, 60000], ckpts=0); print(json.dumps(c))")
  flock /tmp/r3_gpu.lock $PY train.py "$cfg" >> logs/r3_u_$2.log 2>&1
done
echo PILOTS_DONE >> logs/r3_u_main.log
