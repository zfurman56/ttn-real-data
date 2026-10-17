#!/usr/bin/env bash
# Wait until the machine is free of the other project, then run report-3 job groups (resumable: jobs with
# results/<name>/result.json are skipped, dyn_measure post-steps with report3/data/dyn/<name>.json are skipped).
#
#   nohup report3/run_when_free.sh A0_strata,A1_ladder --workers 24 > logs/r3_free_cpu.log 2>&1 &
#   nohup report3/run_when_free.sh A2_pilot,A2_main,A2_adam,A3_pairs > logs/r3_free_gpu.log 2>&1 &
#
# "Free" = no process whose command line matches any of WAIT_PATTERNS (default: nn-quanta, ttnrm) for 2 consecutive checks
# CHECK_SECS (default 60) apart; with REQUIRE_GPU_IDLE=1 also no compute process on the GPU. Groups run in the given order
# (report3/jobs.py: GPU jobs one at a time, CPU jobs on a pool of <= --workers single-threaded processes). Groups:
# python report3/jobs.py --list.  Never sets JAX_COMPILATION_CACHE_DIR.
set -u
cd "$(dirname "$0")/.." || exit 1
GROUPS_ARG="${1:?usage: run_when_free.sh group[,group...] [--workers N] [--no-measure]}"
shift
PY="${TTN_PY:-$HOME/venvs/ttnrd/bin/python}"
WAIT_PATTERNS="${WAIT_PATTERNS:-nn-quanta ttnrm}"
CHECK_SECS="${CHECK_SECS:-60}"
REQUIRE_GPU_IDLE="${REQUIRE_GPU_IDLE:-0}"
unset JAX_COMPILATION_CACHE_DIR

busy() {
    local p
    for p in $WAIT_PATTERNS; do
        # exclude this script's own process tree (its argv may contain a pattern) and pgrep itself
        if pgrep -f -- "$p" | grep -v -w -e "$$" -e "$PPID" >/dev/null 2>&1; then
            echo "busy: '$p' running"; return 0
        fi
    done
    if [ "$REQUIRE_GPU_IDLE" = "1" ] && command -v nvidia-smi >/dev/null; then
        if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then
            echo "busy: GPU compute process present"; return 0
        fi
    fi
    return 1
}

echo "$(date '+%F %T') waiting for a free machine (patterns: $WAIT_PATTERNS; gpu idle required: $REQUIRE_GPU_IDLE); groups $GROUPS_ARG"
free_count=0
last_msg=""
while [ "$free_count" -lt 2 ]; do
    if msg=$(busy); then
        free_count=0
        if [ "$msg" != "$last_msg" ]; then echo "$(date '+%F %T') $msg"; last_msg="$msg"; fi
    else
        free_count=$((free_count + 1))
        echo "$(date '+%F %T') free check $free_count/2"
        last_msg=""
    fi
    [ "$free_count" -lt 2 ] && sleep "$CHECK_SECS"
done
echo "$(date '+%F %T') machine free: running $GROUPS_ARG $*"
"$PY" report3/jobs.py --run "$GROUPS_ARG" "$@"
echo "$(date '+%F %T') run_when_free: done (exit $?)"
