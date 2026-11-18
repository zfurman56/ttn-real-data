#!/bin/bash
# stepping-stone post-processing on CORE: ss_modes for every finished r3_SS_* run (claim by mkdir)
cd /home/ubuntu/work/ttn-real-data
core=$1; CL=report3/data/_dyn/ladder/ssclaims; mkdir -p $CL
while true; do
  did=0
  for d in results/r3_SS_*; do
    run=$(basename $d)
    [ -f $d/result.json ] || continue
    mkdir $CL/$run 2>/dev/null || continue
    report3/ladder_job.sh $core ss_$run -- ssmodes $run
    did=1
  done
  [ $did = 0 ] && sleep 60
done
