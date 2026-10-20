#!/bin/bash
# Help the GPU dyn_measure of RUN with 3 pinned CPU chunk workers (cores 18-20) on checkpoints >= TMIN, once the run's post stage 1
# (eval / slowreal / pair) is done; stop them when the GPU dyn ends.  Usage: stuteach_dynhelp.sh RUN TMAX TMIN
cd /home/ubuntu/work/ttn-real-data
R=$1; L=logs/stuteach
until grep -q "done" $L/post_eval_$R.log 2>/dev/null && grep -q slowreal $L/post_slow_$R.log 2>/dev/null && grep -q pair $L/post_pair_$R.log 2>/dev/null; do sleep 30; done
until grep -q "$R dyn start" $L/measure.log; do sleep 30; done
pids=""
for w in 0 1 2; do report3/stuteach_cpu.sh $((18+w)) $L/dyncpu_${R}_$w.log dyncpu $R 3 $w $2 $3 & pids="$pids $!"; done
until grep -q "$R dyn end" $L/measure.log; do sleep 30; done
pkill -P $$ -f "stuteach.py dyncpu" 2>/dev/null
for p in $(ps -eo pid,args | awk -v r="$R" '$0 ~ "python report3/stuteach.py dyncpu "r" " {print $1}'); do kill $p; done
