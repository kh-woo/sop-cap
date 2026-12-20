#!/usr/bin/env bash
SOPCAP_ROOT="${SOPCAP_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # repository root (release edit)
# Tier 3 (descriptive, user request 2026-11-28): corrected SOP proxy table. Waits for TIER2_FINISHED; never runs alongside Tier 2.
set -uo pipefail
R=$SOPCAP_ROOT/journal_v5; cd $R
exec 8>locks/tier3.orch; flock -n 8 || { echo "already running"; exit 0; }
L(){ echo "[$(date -u '+%F %T')] $*" >> logs/tier3.log; }
L TIER3_WAIT
until grep -q TIER2_FINISHED logs/tier2.log 2>/dev/null; do
  grep -qE "aborted|STOP" logs/tier2.log 2>/dev/null && { L "Tier 2 aborted/stopped -> Tier 3 not started"; exit 3; }
  sleep 300
done
[[ -e STOP ]] && { L STOP; exit 0; }
L TIER3_START
python3 code/queue_runner.py jobs/3_proxy.jsonl || { L "queue 3_proxy aborted"; exit 3; }
L TIER3_FINISHED
