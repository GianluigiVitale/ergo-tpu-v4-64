#!/bin/sh
# Auto-resume wrapper for one oracle shard (LC3 v3 operator chain, notes/lc3-handover.md (unpublished)).
# usage: oracle_shard_loop.sh <log> <max_tries> <command> [args...]
# Runs the command (stdout+stderr appended to <log>) and reruns it, resuming from its layer checkpoint, at most
# <max_tries> attempts, ORACLE_LOOP_SLEEP seconds apart (default 300), when it exits:
#   75 (oracle_precompute RAM watchdog) or 137 (SIGKILL: the kernel OOM killer, oom_score_adj 1000);
#   1 (failed shard), except after a second consecutive attempt whose output has a Python "Traceback" (a
#     deterministic crash is tried twice, not max_tries times).
# Anything else stops. Appends "EXIT <rc>" after every attempt and "FINAL <rc>" once at the end (waiters grep
# '^FINAL'). Exit code = the last attempt's.
set -u
LOG=${1:?log}; TRIES=${2:?max tries}; shift 2
[ "$#" -ge 1 ] || { echo "no command" >&2; exit 2; }
n=0; rc=0; prev_tb=0
while :; do
  n=$((n + 1))
  off=0; [ -f "$LOG" ] && off=$(wc -c < "$LOG")
  "$@" >> "$LOG" 2>&1
  rc=$?
  tb=0
  tail -c +$((off + 1)) "$LOG" | grep -q '^Traceback' && tb=1
  echo "EXIT $rc" >> "$LOG"
  case $rc in
    75|137) ;;
    1) [ "$tb" -eq 1 ] && [ "$prev_tb" -eq 1 ] && break ;;
    *) break ;;
  esac
  [ "$n" -lt "$TRIES" ] || break
  prev_tb=$tb
  sleep "${ORACLE_LOOP_SLEEP:-300}"
done
echo "FINAL $rc" >> "$LOG"
exit $rc
