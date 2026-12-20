#!/usr/bin/env bash
SOPCAP_ROOT="${SOPCAP_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # repository root (release edit)
# Tier 2 orchestrator (descriptive): 2e -> 2f -> 2g_bntt -> 2h (if its job file exists). Same GPU, same ledger_run.py.
set -uo pipefail
R=$SOPCAP_ROOT/journal_v5; cd $R
[[ $(hostname) == server3 ]] || { echo wrong host; exit 3; }
grep -q TIER1_FINISHED logs/tier1.log || { echo "Tier 1 not finished"; exit 4; }
exec 8>locks/tier2.orch; flock -n 8 || { echo "already running"; exit 0; }
L(){ echo "[$(date -u '+%F %T')] $*" >> logs/tier2.log; }
q(){ python3 code/queue_runner.py jobs/$1.jsonl || { L "queue $1 aborted"; exit 3; }; [[ -e STOP ]] && { L STOP; exit 0; }; L "$1_done"; }
L TIER2_START
q 2e; q 2f; q 2g_bntt
[[ -f jobs/2h.jsonl ]] && q 2h || L "2h job file missing at this point"
L TIER2_FINISHED
