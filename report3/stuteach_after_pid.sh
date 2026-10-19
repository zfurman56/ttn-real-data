#!/bin/bash
# Wait for PID $1 (a planted group) to exit, then train the given runs (each under the GPU lock).
cd /home/ubuntu/work/ttn-real-data
while kill -0 $1 2>/dev/null; do sleep 5; done
echo "$(date +%T) planted group $1 ended; taking the lock" >> logs/stuteach/driver.log
shift
report3/stuteach_train.sh "$@"
