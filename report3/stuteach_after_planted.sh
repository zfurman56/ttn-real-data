#!/bin/bash
# Resume student trainings only after a planted_multi.py group has started AND the planted chain has then ended (coordinator).
cd /home/ubuntu/work/ttn-real-data
until pgrep -f "^/home/ubuntu/venvs/ttnrd/bin/python report3/planted_multi.py" >/dev/null; do sleep 30; done
echo "$(date +%T) planted group running" >> logs/stuteach/driver.log
n=0
while [ $n -lt 4 ]; do  # 4 consecutive checks (2 min) with no planted process at all
  if pgrep -f "planted_multi" >/dev/null; then n=0; else n=$((n+1)); fi
  sleep 30
done
echo "$(date +%T) planted chain ended; resuming" >> logs/stuteach/driver.log
report3/stuteach_train.sh "$@"
