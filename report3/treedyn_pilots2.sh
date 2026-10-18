#!/bin/bash
# backbone-init pilots (report3/treedyn.py); one GPU job at a time via flock
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
run() { flock /tmp/r3_gpu.lock $PY report3/treedyn.py train "$1" >> logs/r3_t_pilots2.log 2>&1; }
run '{"name":"r3_t_pbb_e0.1_lr0.05","init":"backbone","eps":0.1,"lr":0.05,"steps":15000,"ckpt_every":100}'
run '{"name":"r3_t_pbb_e0.1_lr0.02","init":"backbone","eps":0.1,"lr":0.02,"steps":30000,"ckpt_every":200}'
run '{"name":"r3_t_pbb_e0.05_lr0.05","init":"backbone","eps":0.05,"lr":0.05,"steps":40000,"ckpt_every":250}'
echo PILOTS2_DONE >> logs/r3_t_pilots2.log
