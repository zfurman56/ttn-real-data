#!/bin/bash
# lr convergence (escape time in GF units vs lr) for the backbone init; one GPU job at a time via flock
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
run() { flock /tmp/r3_gpu.lock $PY report3/treedyn.py train "$1" >> logs/r3_t_pilots3.log 2>&1; }
run '{"name":"r3_t_pbb_e0.1_lr0.01","init":"backbone","eps":0.1,"lr":0.01,"steps":40000,"ckpt_every":400,"ckpt_dense":[100,20000]}'
run '{"name":"r3_t_pbb_e0.1_lr0.005","init":"backbone","eps":0.1,"lr":0.005,"steps":60000,"ckpt_every":400,"ckpt_dense":[200,40000]}'
run '{"name":"r3_t_pbb_e0.1_lr0.0025","init":"backbone","eps":0.1,"lr":0.0025,"steps":100000,"ckpt_every":1000,"ckpt_dense":[400,80000]}'
run '{"name":"r3_t_pbb_e0.05_lr0.01","init":"backbone","eps":0.05,"lr":0.01,"steps":150000,"ckpt_every":1000}'
echo PILOTS3_DONE >> logs/r3_t_pilots3.log
