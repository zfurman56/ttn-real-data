#!/bin/bash
# GPU measurement battery for a finished student run (report3/stuteach.py), one job at a time WITHOUT the GPU lock (coordinator, as SLOW_NOLOCK; trainings keep the lock):
# dyn_measure (Tucker / balanced gauge / loss / per-byte / reset / charges), nonlocal eval (non-local gain, priming, quotes),
# copymech sweep / traj / mech (copy cost by distance, survival, Lyapunov), unsup_quanta eval (label-free quanta inputs).
# Usage: report3/stuteach_measure.sh RUN [RUN ...]
cd /home/ubuntu/work/ttn-real-data
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=4
unset JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS
PY=~/venvs/ttnrd/bin/python
L=logs/stuteach
for R in "$@"; do
  step() { echo "$(date +%T) $R $1 wait" >> $L/measure.log; bash -c "echo \"\$(date +%T) $R $1 start\" >> $L/measure.log; $2 >> $L/m_$1_$R.log 2>&1"; echo "$(date +%T) $R $1 end rc=$?" >> $L/measure.log; }
  step dyn "$PY dyn_measure.py $R"
  step nonlocal "$PY report3/nonlocal.py eval $R"
  step cmsweep "$PY report3/copymech.py sweep $R"
  step cmtraj "$PY report3/copymech.py traj $R"
  step cmmech "$PY report3/copymech.py mech $R"
  step unsup "$PY report3/unsup_quanta.py eval $R"
done
