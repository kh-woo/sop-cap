#!/usr/bin/env bash
SOPCAP_ROOT="${SOPCAP_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # repository root (release edit)
# Tier 1 orchestrator (3090 Ti): 1a -> reuse check (+rerun) -> SPACE original -> 1b -> 1c accuracy -> 1c timing -> BNTT gate -> BNTT.
# Refuses to start unless the sha256 of the rules file and of every code file used is recorded in the ledger (RULES_HASH).
set -uo pipefail
R=$SOPCAP_ROOT/journal_v5; cd $R
[[ $(hostname) == server3 ]] || { echo wrong host; exit 3; }
H=$(sha256sum RULES_PRE_RESULTS_v5_journal.md | cut -d' ' -f1)
python3 - "$H" <<'PY' || { echo "RULES_HASH check failed"; exit 4; }
import json,sys,hashlib
R="$SOPCAP_ROOT/journal_v5/"
e=[r for r in map(json.loads,open(R+"ledger.jsonl")) if r["status"]=="RULES_HASH"]
ok=bool(e) and e[-1]["sha256"]==sys.argv[1] and all(hashlib.sha256(open(R+k,"rb").read()).hexdigest()==v for k,v in e[-1]["code_sha256"].items())
sys.exit(0 if ok else 1)
PY
exec 8>locks/tier1.orch; flock -n 8 || { echo "already running"; exit 0; }
q(){ python3 code/queue_runner.py jobs/$1.jsonl || { echo "queue $1 aborted"; exit 3; }; [[ -e STOP ]] && { echo STOP; exit 0; }; return 0; }
L(){ echo "[$(date -u '+%F %T')] $*" >> logs/tier1.log; }
L TIER1_START
q 1a; L 1a_done
python3 code/check_reuse45.py >> logs/tier1.log 2>&1 || { L "REUSE_CHECK_ERROR -> treated as not identical"; echo '{"all_identical": false}' > runs/reuse45.json; }
if [[ $(python3 -c "import json;print(json.load(open('runs/reuse45.json'))['all_identical'])") != True ]]; then L "reuse rejected -> rerun"; q 1a_rerun; fi
q space_orig; L space_orig_done
q 1b; L 1b_done
q 1c_acc; L 1c_acc_done
q 1c_timing; L 1c_timing_done
q bntt_gate
if python3 code/bntt_gate.py >> logs/tier1.log 2>&1; then L "BNTT gate passed"; q 1d_bntt; L 1d_done; else L "BNTT_GATE_FAILED: stop condition (self-reproducibility), BNTT not started"; fi
L TIER1_FINISHED
