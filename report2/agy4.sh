#!/bin/bash
# Usage: agy4.sh <prompt-file> <out-file>
# Runs Gemini 4 Argon (High) via the agy CLI, headless, in an empty temp dir.
# The key lives on line 127 of ~/.bashrc, after the non-interactive early return, so only that line is evaluated.
set -e
eval "$(grep -m1 '^export GEMINI_API_KEY=' ~/.bashrc)"
P="$(readlink -f "$1")"; O="$(readlink -f "$2")"
W=$(mktemp -d /tmp/agy_XXXX); cd "$W"
agy --model gemini-4-argon-high --print-timeout 0 -p "$(cat "$P")" < /dev/null > "$O" 2> "$W/err.txt" || { tail -5 "$W/err.txt"; exit 1; }
echo "ok $(wc -w < "$O") words"
