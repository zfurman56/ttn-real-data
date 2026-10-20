#!/bin/bash
# CPU post-processing of a student run (pinned to cores 18-21): after training -> eval / slowreal / pair; after its GPU measurement
# battery -> quanta pair, unsup pair, nonlocal analyse, HM (+ exact), step5, copymech fside.  Usage: stuteach_post.sh RUN TWIN TEACHER
cd /home/ubuntu/work/ttn-real-data
R=$1; TW=$2; T=$3; L=logs/stuteach
C=report3/stuteach_cpu.sh
until [ -f results/$R/result.json ]; do sleep 60; done
$C 18 $L/post_eval_$R.log eval $R $T 1 0 & $C 19 $L/post_slow_$R.log slowreal $R & $C 20 $L/post_pair_$R.log pair $TW $R & wait
until grep -q "$R unsup end" $L/measure.log; do sleep 60; done
$C 18 $L/post_quanta_$R.log quanta pair_$R $TW $R & $C 19 $L/post_hm_$R.log hmany $R $R & $C 20 $L/post_step5_$R.log step5 $R $T 30000 $TW &
(taskset -c 21 env OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu ~/venvs/ttnrd/bin/python report3/copymech.py fside $R > $L/post_fside_$R.log 2>&1) & wait
$C 18 $L/post_unsup_$R.log unsup pair_$R $TW,$R $TW:$R & $C 19 $L/post_hmx_$R.log hmexact $R $R $T & wait
$C 18 $L/post_nl_$R.log nonlocal $R $R
echo "$(date +%T) post done $R" >> $L/driver.log
