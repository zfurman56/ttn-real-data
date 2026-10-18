#!/bin/bash
# main tree-dynamics runs: per-run GPU locking lives in treedyn_main_inner.sh (no whole-batch lock)
exec bash /home/ubuntu/work/ttn-real-data/report3/treedyn_main_inner.sh
