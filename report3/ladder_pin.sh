#!/bin/bash
# keep GPU-training host processes (train.py) off the measurement cores 20-27
while true; do
  for p in $(ps -eo pid,cmd | grep "bin/python train.py" | grep -v grep | grep -v "bash -c" | awk '{print $1}'); do taskset -acp 0-19 $p > /dev/null 2>&1; done
  sleep 60
done
