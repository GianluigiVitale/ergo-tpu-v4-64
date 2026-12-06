#!/usr/bin/env bash
# Controller-side wrapper (operator machine, Git Bash or Linux): runs the ergo-tpu CLI from this checkout.
#   scripts/ergo.sh launch --dry-run                 # per-host plan for your-tpu-w0..7
#   scripts/ergo.sh launch --mesh 8x4 --mode serve   # stage HEAD + preflight + start
#   scripts/ergo.sh status --run-id <id> ; scripts/ergo.sh logs --run-id <id> --rank 0 --tail 50
#   scripts/ergo.sh stop --run-id <id>
# Hosts: ERGO_HOSTS=ssh:your-tpu-w{0..7} (default) or gcloud:YOUR_TPU_NAME:YOUR_ZONE
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="${ERGO_PYTHON:-}"
if [ -z "$py" ]; then
  if [ -x "$here/.venv/Scripts/python" ]; then py="$here/.venv/Scripts/python";
  elif [ -x "$here/.venv/bin/python" ]; then py="$here/.venv/bin/python";
  else py=python3; fi
fi
cd "$here"
exec "$py" -m ergo_tpu "$@"
