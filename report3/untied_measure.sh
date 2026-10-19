#!/bin/bash
# measure each untied run (dyn_measure suite via report3/untied.py, 8 CPU workers) once its training has finished
cd /home/ubuntu/work/ttn-real-data
PY=~/venvs/ttnrd/bin/python
while pgrep -f "untied.py measure r3_u_chi64_eps0.1_lr0.02 --workers" >/dev/null; do sleep 60; done
for r in r3_u_chi64_eps0.1_lr0.02 r3_u_chi64_eps0.03_lr0.02 r3_u_chi64_eps0.01_lr0.02 r3_u_chi64_eps0.1_lr0.02_s1; do
  until [ -f results/$r/result.json ]; do sleep 60; done
  $PY report3/untied.py measure $r --workers 8 >> logs/r3_u_measure.log 2>&1
  echo "MEASURED $r $(date)" >> logs/r3_u_measure.log
done
