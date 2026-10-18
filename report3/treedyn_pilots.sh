#!/bin/bash
# lr pilots for the tree regime runs (report3/treedyn.py); one GPU job at a time via flock
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
run() { flock /tmp/r3_gpu.lock $PY report3/treedyn.py train "$1" >> logs/r3_t_pilots.log 2>&1; }
run '{"name":"r3_t_pilot_e0.1_lr0.02","eps":0.1,"lr":0.02,"steps":10000,"ckpt_every":100,"ckpt_dense":[50,2000]}'
run '{"name":"r3_t_pilot_e0.1_lr0.01","eps":0.1,"lr":0.01,"steps":20000,"ckpt_every":200,"ckpt_dense":[50,4000]}'
run '{"name":"r3_t_pilot_e0.1_lr0.005","eps":0.1,"lr":0.005,"steps":40000,"ckpt_every":400,"ckpt_dense":[100,8000]}'
run '{"name":"r3_t_pilot_e0.01_lr0.01","eps":0.01,"lr":0.01,"steps":40000,"ckpt_every":400,"ckpt_dense":[100,10000]}'
echo PILOTS_DONE >> logs/r3_t_pilots.log
