#!/bin/bash
# Measure planted runs sequentially on CPU (8 single-core workers, cores 22-29). Usage: planted_measure.sh <hess_every> run1 run2 ...
cd /home/ubuntu/work/ttn-real-data
HE=$1; shift
for r in "$@"; do
  until [ -f results/$r/result.json ]; do sleep 30; done
  ~/venvs/ttnrd/bin/python report3/planted.py measure $r --hess-every $HE --workers 8 >> logs/r3_p_measure.log 2>&1
done
