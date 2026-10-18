#!/bin/bash
# measure each main run (CPU, 8 single-threaded workers) once its training has finished; resumable
cd /home/ubuntu/work/ttn-real-data
PY=~/venvs/ttnrd/bin/python
for r in r3_t_bb_e0.1 r3_t_fn_e0.1 r3_t_fn_e0.01 r3_t_bb_e0.05 r3_t_fn_e0.03 r3_t_bb_e0.03; do
  until [ -f results/$r/result.json ]; do sleep 30; done
  $PY report3/treedyn.py measure $r --workers 8 --every 2 >> logs/r3_t_measure_main.log 2>&1
  echo "MEASURED $r $(date)" >> logs/r3_t_measure_main.log
done
