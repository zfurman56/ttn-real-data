#!/bin/bash
# Post-processing worker pinned to CORE: for every run listed in _dyn/ladder/post_queue.txt whose training has finished
# (result.json), claim it (mkdir) and run ladder.py ckpts + d3. When idle, help an unfinished claimed run (ckpts walked from the
# other end). Loops forever (sleep 60 when idle).
cd /home/ubuntu/work/ttn-real-data
core=$1
Q=report3/data/_dyn/ladder/post_queue.txt
CL=report3/data/_dyn/ladder/claims
mkdir -p $CL; touch $Q
while true; do
  did=0
  for run in $(cat $Q); do
    [ -f results/$run/result.json ] || continue
    mkdir $CL/$run 2>/dev/null || continue
    report3/ladder_job.sh $core post_$run -- ckpts $run 1 0
    report3/ladder_job.sh $core post_$run -- d3 $run
    touch $CL/$run/done
    did=1
  done
  if [ $did = 0 ]; then
    for run in $(cat $Q); do
      if [ -d $CL/$run ] && [ ! -f $CL/$run/done ] && [ ! -f $CL/$run/helped ]; then
        touch $CL/$run/helped
        report3/ladder_job.sh $core help_$run -- ckpts $run 1 -1
        did=1
        break
      fi
    done
  fi
  [ $did = 0 ] && sleep 60
done
