#!/bin/bash
# report3/quadfc.py jobs as run on 2026-10-26 (GPU, shared; several streams at once). Launch one stream:
#   nohup bash report3/quadfc_jobs.sh <stream> > logs/quadfc/<stream>.log 2>&1 &
# then: JAX_PLATFORMS=cpu python3 report3/quadfc.py assemble
# Notes: chi64 Lanczos runs in f32 (f64 at 138k params: 15-60 s per HVP on the shared A10); f32 vs f64 agree on a 16k-window panel (C1).
# The real-model controls reproduced the original checkpoints (rel. distance 3e-6 chi16, 7e-5 chi64) and were stopped early where
# redundant (chi64 t0=100k at 270k; chi16 t0=50k at 55.6k). m = 300-400 does not resolve the spectral measure near lambda = 0 beyond
# horizons of ~3k steps (CMS bounds), hence the m = 2000 runs at t0 = 100k (L16, L64).
cd "$(dirname "$0")/.." || exit 1
PY=python3 Q=report3/quadfc.py C16=r3_TS_chi16_s0 C64=r3_a2_chi64_eps0.1_lr0.02
case $1 in
curve) export QF_CORE=22; $PY $Q curve $C16; $PY $Q curve $C64 ;;
L16) export QF_CORE=27; QF_X64=1 $PY $Q lanczos $C16 100700 2000 ;;
L64) export QF_CORE=28; $PY $Q lanczos $C64 100700 2000 ;;
C1) export QF_CORE=29; for r in $C64 $C16; do QF_X64=1 $PY $Q lanczos $r 100700 200 16384; $PY $Q lanczos $r 100700 200 16384; done ;;
Q2) export QF_CORE=23
    QF_PANEL_ALT=1 $PY $Q lanczos $C16 100700 400; QF_X64=1 $PY $Q lanczos $C16 50350 400
    $PY $Q lanczos $C64 50350 400; QF_PANEL_ALT=1 $PY $Q lanczos $C64 100700 400 ;;
T16) export QF_CORE=24; for t in 100700 50350; do $PY $Q train $C16 $t control; $PY $Q train $C16 $t tangent; done ;;
T64) export QF_CORE=26; $PY $Q train $C64 100700 control; $PY $Q train $C64 100700 tangent ;;
esac
