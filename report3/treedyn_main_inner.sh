#!/bin/bash
# main tree-dynamics runs (report3/treedyn.py): each training takes /tmp/r3_gpu.lock individually (lock fairness);
# resumable: finished runs are skipped (result.json), an interrupted run resumes from its last checkpoint.
# Launch: nohup report3/treedyn_main_inner.sh &   (no outer flock)
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
PY=~/venvs/ttnrd/bin/python
run() {
  local name; name=$(echo "$1" | sed -E 's/.*"name":"([^"]+)".*/\1/')
  [ -f "results/$name/result.json" ] && return
  flock /tmp/r3_gpu.lock $PY report3/treedyn.py train "$1" >> logs/r3_t_main.log 2>&1
}
# r3_t_bb_e0.05 was started by the earlier whole-batch driver and still holds the lock until it exits: wait for it
until [ -f results/r3_t_bb_e0.05/result.json ] || ! pgrep -f '"name":"r3_t_bb_e0.05"' > /dev/null; do sleep 30; done
run '{"name":"r3_t_bb_e0.1","init":"backbone","eps":0.1,"lr":0.005,"steps":300000,"ckpt_every":2000,"ckpt_dense":[100,60000]}'
run '{"name":"r3_t_fn_e0.1","init":"small_balanced_fn","eps":0.1,"lr":0.01,"steps":150000,"ckpt_every":1000,"ckpt_dense":[50,15000]}'
run '{"name":"r3_t_fn_e0.01","init":"small_balanced_fn","eps":0.01,"lr":0.01,"steps":150000,"ckpt_every":1000,"ckpt_dense":[50,20000]}'
run '{"name":"r3_t_pbb_e0.1_lr0.005","init":"backbone","eps":0.1,"lr":0.005,"steps":60000,"ckpt_every":400,"ckpt_dense":[200,40000]}'
run '{"name":"r3_t_bb_e0.05","init":"backbone","eps":0.05,"lr":0.005,"steps":500000,"ckpt_every":2000,"ckpt_dense":[250,200000]}'
run '{"name":"r3_t_fn_e0.03","init":"small_balanced_fn","eps":0.03,"lr":0.01,"steps":150000,"ckpt_every":1000,"ckpt_dense":[50,15000]}'
run '{"name":"r3_t_bb_e0.03","init":"backbone","eps":0.03,"lr":0.005,"steps":400000,"ckpt_every":2000,"ckpt_dense":[500,250000]}'
echo MAIN_DONE >> logs/r3_t_main.log
