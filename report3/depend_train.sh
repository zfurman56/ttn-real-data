#!/usr/bin/env bash
# r3_d_ init-steering runs (report3/depend.py): one GPU training at a time; before each run wait until no other training is
# running or queued (train.py, copymech.py train/rank_train/synth_train, and their waiting queue scripts) for 2 checks 60 s apart.
# Resumable: runs with results/<name>/result.json are skipped.  Never sets JAX_COMPILATION_CACHE_DIR.
cd "$(dirname "$0")/.." || exit 1
unset JAX_COMPILATION_CACHE_DIR
PY=$HOME/venvs/ttnrd/bin/python
busy() {
  pgrep -f "python train.py" >/dev/null && return 0
  pgrep -f "copymech.py (train|rank_train|synth_train)" >/dev/null && return 0
  pgrep -f "scratchpad/queue[23].sh" >/dev/null && return 0
  return 1
}
for name in $($PY report3/depend.py cfgs --names); do
  [ -f results/$name/result.json ] && { echo "$(date -u '+%F %T') skip $name"; continue; }
  free=0
  while [ $free -lt 2 ]; do
    if busy; then free=0; else free=$((free+1)); fi
    [ $free -lt 2 ] && sleep 60
  done
  echo "$(date -u '+%F %T') start $name"
  cfg=$($PY report3/depend.py cfgs --one $name)
  XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=4 $PY train.py "$cfg" > logs/$name.log 2>&1
  echo "$(date -u '+%F %T') done $name rc $?"
done
