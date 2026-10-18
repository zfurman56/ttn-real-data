#!/bin/bash
# re-run the analysis (report3/data/treedyn.json) every time another main run has been measured
cd /home/ubuntu/work/ttn-real-data
PY=~/venvs/ttnrd/bin/python
seen=0
while true; do
  n=$(grep -c "^MEASURED" logs/r3_t_measure_main.log 2>/dev/null || echo 0)
  if [ "$n" -gt "$seen" ]; then
    JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 $PY report3/treedyn.py analyse >> logs/r3_t_analyse.log 2>&1
    echo "ANALYSED after $n runs $(date)" >> logs/r3_t_analyse.log; seen=$n
  fi
  [ "$n" -ge 6 ] && break
  sleep 60
done
