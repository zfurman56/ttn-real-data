#!/bin/bash
# Untied MPS LM (model mpslm_untied) regime runs, matched to the tied A2 runs results/r3_a2_chi64_eps*_lr0.02 except for the
# model name (opt gd, lr 0.02, batch 512, small_balanced affine init = tied init replicated per position, same checkpoint
# schedule, same steps). Each training takes /tmp/r3_gpu.lock individually; finished runs (result.json) are skipped.
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
run() {  # $1 = tied reference run, $2 = new name, $3 = extra json (may be empty)
  [ -f "results/$2/result.json" ] && return
  cfg=$($PY -c "import json,sys; c=json.load(open('results/$1/run_cfg.json')); c.update(model='mpslm_untied', name='$2'); c.update(json.loads(sys.argv[1] or '{}')); print(json.dumps(c))" "$3")
  flock /tmp/r3_gpu.lock $PY train.py "$cfg" >> logs/r3_u_$2.log 2>&1
}
run r3_a2_chi64_eps0.1_lr0.02 r3_u_chi64_eps0.1_lr0.02 ''
run r3_a2_chi64_eps0.03_lr0.02 r3_u_chi64_eps0.03_lr0.02 ''
run r3_a2_chi64_eps0.01_lr0.02 r3_u_chi64_eps0.01_lr0.02 ''
run r3_a2_chi64_eps0.1_lr0.02 r3_u_chi64_eps0.1_lr0.02_s1 '{"seed": 1}'
echo UNTIED_MAIN_DONE >> logs/r3_u_main.log
