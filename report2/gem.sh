#!/bin/bash
# Usage: gem.sh <prompt-file> <out-file> [files to copy into the work dir, referable as @name in the prompt].
# Runs Gemini 3.1 Pro headless in an empty temp dir; fails if any other model answered.
set -e
export PATH=$(ls -d ~/.nvm/versions/node/*/bin | tail -1):$PATH
P="$(readlink -f "$1")"; O="$(readlink -f "$2")"; shift 2
W=$(mktemp -d /tmp/gem_XXXX); for f in "$@"; do cp "$f" "$W/"; done; cd "$W"
gemini --skip-trust -m gemini-3.1-pro-preview -o json -p "$(cat "$P")" < /dev/null > "$W/out.json" 2> "$W/err.txt" || { tail -5 "$W/err.txt"; exit 1; }
python3 - "$W/out.json" "$O" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
models = list((d.get("stats") or {}).get("models", {}).keys())
assert models and all(m.startswith("gemini-3.1-pro") for m in models), f"unexpected models: {models}"
open(sys.argv[2], "w").write(d["response"])
print("ok", models)
PY
