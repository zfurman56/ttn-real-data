#!/bin/bash
cd /home/ubuntu/work/ttn-real-data
export TTN_PY=$HOME/venvs/ttnrd/bin/python JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
while pgrep -f "run_sweeps.py emg_pilot,emg_final" > /dev/null; do sleep 20; done
python3 run_sweeps.py emg_final
