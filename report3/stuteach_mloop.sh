#!/bin/bash
# Sequential measurement loop: wait for PID $1 (a running measurement) to exit, then for each RUN wait for its result.json and run
# report3/stuteach_measure.sh RUN (one GPU measurement job at a time, no lock).
cd /home/ubuntu/work/ttn-real-data
while kill -0 $1 2>/dev/null; do sleep 30; done
shift
for R in "$@"; do
  until [ -f results/$R/result.json ]; do sleep 60; done
  report3/stuteach_measure.sh $R
done
