#!/usr/bin/env bash
# Follows report3/depend_train.sh: sweeps (6 single-core CPU workers) every r3_d_ run's checkpoints as they appear, and after each
# finished run re-runs the causal comparison + assemble (report3/data/depend.json). Exits when every run is done and swept.
cd "$(dirname "$0")/.." || exit 1
unset JAX_COMPILATION_CACHE_DIR
PY=$HOME/venvs/ttnrd/bin/python
names=$($PY report3/depend.py cfgs --names)
ndone_prev=-1
while true; do
  ndone=0; nall=0
  for n in $names; do
    nall=$((nall+1))
    [ -d results/$n ] || continue
    $PY report3/depend.py sweep $n 6 >> logs/depend_post_sweep.log 2>&1
    if [ -f results/$n/result.json ]; then
      nck=$(ls results/$n | grep -c '^ckpt_'); nsw=$(ls report3/data/_dyn/depend/$n 2>/dev/null | grep -c '^ck_')
      [ "$nsw" -ge "$nck" ] && ndone=$((ndone+1))
    fi
  done
  if [ $ndone -ne $ndone_prev ] && [ $ndone -gt 0 ]; then
    echo "$(date -u '+%F %T') $ndone/$nall runs done+swept: causal + assemble"
    $PY report3/depend.py causal >> logs/depend_post.log 2>&1 && $PY report3/depend.py assemble >> logs/depend_post.log 2>&1
    ndone_prev=$ndone
  fi
  [ $ndone -ge $nall ] && { echo "$(date -u '+%F %T') all done"; break; }
  sleep 300
done
