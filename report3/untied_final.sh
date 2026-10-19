#!/bin/bash
# rerun the untied analysis once the seed-1 run has been measured
cd /home/ubuntu/work/ttn-real-data
until grep -q "MEASURED r3_u_chi64_eps0.1_lr0.02_s1" logs/r3_u_measure.log 2>/dev/null; do sleep 60; done
sleep 600
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 ~/venvs/ttnrd/bin/python report3/untied.py analyse >> logs/r3_u_analyse.log 2>&1
