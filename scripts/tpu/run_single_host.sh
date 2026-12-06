#!/usr/bin/env bash
# Run one single-host bring-up script (L1a / L1 rungs) on ONE pod host, detached in tmux, using only that host's
# 4 chips. Without the env pin below a lone host on the v4-64 slice waits for the whole slice and hangs in TPU init
# (tpu-playbook incidents/multihost-launch-runtime/001). Controller side (Git Bash):
#   scripts/tpu/run_single_host.sh <ssh-alias> <tag> <script.py> [args...]
#   e.g. scripts/tpu/run_single_host.sh your-tpu-w0 l1a scripts/tpu/aot_compile_kernels.py --out OUT
# The literal string OUT in args is replaced by /dev/shm/ergo/runs/<tag>/<tag>.json. Code must already be staged at
# /dev/shm/ergo/src/current. Log: /dev/shm/ergo/runs/<tag>/<tag>.log, last line "EXIT <rc>".
# Checks before the start (PF-OPS; each refusal prints "REFUSE: ..." and exits non-zero):
#   1. host check (ssh, read-only: `python3 - --op hostcheck < ergo_tpu/launcher/remote/preflight.py`): user.slice cgroup
#      headroom - ERGO_PLANNED_SHM_GB >= 60 GB and MemAvailable - ERGO_PLANNED_SHM_GB >= 120 GB, TMPDIR/TPU_LOG_DIR
#      under /dev/shm/ergo; '/' < 2 GB free only warns. Refusal: exit 8. Report: <run_dir>/hostcheck.json.
#   2. optional pause file (only with ERGO_PAUSE_CHECK=1, for slices shared with other tenants' jobs): on the
#      workers listed in ERGO_PAUSE_WORKERS (comma list, default all 8; worker index from the remote hostname
#      "...-w-N", else from the alias "...wN"; unknown counts as listed) `~/pause/STOP` must exist, else exit 4
#      (as the fuser check). Every outcome is appended to <run_dir>/checks.log and echoed as "CHECK pause_file ...".
#   3. `sudo -n fuser /dev/accel*` must show no holder, else exit 4.
# Env: ERGO_PAUSE_CHECK (1 = check 2 on), ERGO_PAUSE_WORKERS (default 0,1,2,3,4,5,6,7), ERGO_TIMEOUT (s, default 3600), ERGO_PLANNED_SHM_GB (default 0), ERGO_ROOT (default /dev/shm/ergo; tests only).
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: $0 <ssh-alias> <tag> <script.py> [args...]" >&2; exit 64; }
host=$1; tag=$2; shift 2
[[ $tag =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad tag: $tag" >&2; exit 64; }
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
root=${ERGO_ROOT:-/dev/shm/ergo}
planned=${ERGO_PLANNED_SHM_GB:-0}
pause=${ERGO_PAUSE_CHECK:-0}
pworkers=" $(echo "${ERGO_PAUSE_WORKERS:-0,1,2,3,4,5,6,7}" | tr ',' ' ') "
d=$root/runs/$tag
alias_w=""
if [[ $host =~ w-?([0-9]+)$ ]]; then alias_w=${BASH_REMATCH[1]}; fi
args=()
for a in "$@"; do args+=("${a//OUT/$d/$tag.json}"); done

# 1. host RAM / dirs check (read-only; the helper is piped over stdin, nothing is staged)
[[ $planned =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "bad ERGO_PLANNED_SHM_GB: $planned" >&2; exit 64; }
hrc=0
hc=$(ssh -o BatchMode=yes "$host" "mkdir -p $d || exit 9; python3 - --op hostcheck --root $root --planned-shm-gb $planned \
--tmpdir $root/tmp --tpu-log-dir $root/tpu_logs > $d/hostcheck.json; rc=\$?; tail -n 1 $d/hostcheck.json; exit \$rc" \
  < "$here/ergo_tpu/launcher/remote/preflight.py") || hrc=$?
echo "$hc" | tail -n 1 | cut -c1-600
if [ "$hrc" -ne 0 ]; then echo "REFUSE: host check failed on $host (rc=$hrc; RAM rule / worker dirs, see above)"; exit 8; fi

cmd="cd $root/src/current && env -i HOME=\$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TMPDIR=$root/tmp \
TPU_LOG_DIR=$root/tpu_logs JAX_PLATFORMS=tpu PYTHONPATH=$root/src/current PYTHONUNBUFFERED=1 \
JAX_COMPILATION_CACHE_DIR=$root/jax-cache-1host \
TPU_SKIP_MDS_QUERY=1 TPU_ACCELERATOR_TYPE=v4-8 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 \
TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0 \
timeout ${ERGO_TIMEOUT:-3600} $root/venv/bin/python -u ${args[*]} > $d/$tag.log 2>&1; echo EXIT \\\$? >> $d/$tag.log"
# 2 + 3 + start (remote). Worker index: remote hostname first (authoritative), then the alias.
ssh -o BatchMode=yes "$host" "set -e; mkdir -p $d;
  w=\$(hostname 2>/dev/null | sed -n 's/.*-w-\([0-9][0-9]*\)\$/\1/p'); [ -n \"\$w\" ] || w='$alias_w';
  if [ '$pause' != 1 ]; then echo \"CHECK pause_file worker=\${w:-?} skipped (ERGO_PAUSE_CHECK off) \$(date -u +%FT%TZ)\" | tee -a $d/checks.log;
  elif [ -z \"\$w\" ] || case '$pworkers' in *\" \$w \"*) true;; *) false;; esac; then
    if [ -e \"\$HOME/pause/STOP\" ]; then echo \"CHECK pause_file worker=\${w:-?} present=yes \$(date -u +%FT%TZ)\" | tee -a $d/checks.log;
    else echo \"CHECK pause_file worker=\${w:-?} present=no \$(date -u +%FT%TZ)\" | tee -a $d/checks.log;
      echo \"REFUSE: other-tenant TPU jobs not paused (~/pause/STOP missing on worker \${w:-?})\"; exit 4; fi;
  else echo \"CHECK pause_file worker=\$w skipped (worker not in ERGO_PAUSE_WORKERS) \$(date -u +%FT%TZ)\" | tee -a $d/checks.log; fi;
  if sudo -n fuser /dev/accel* 2>/dev/null | grep -q '[0-9]'; then echo 'REFUSE: /dev/accel* busy'; exit 4; fi;
  mkdir -p $root/tmp $root/tpu_logs; tmux new-session -d -s ergo-$tag \"$cmd\"; echo STARTED $tag on $host"
