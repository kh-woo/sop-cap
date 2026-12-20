#!/usr/bin/env bash
SOPCAP_ROOT="${SOPCAP_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # repository root (release edit)
# Phase 0 checks 3 and 4: existing v3s4 runner, unchanged, on the RTX 3090 Ti.
set -uo pipefail
V5=$SOPCAP_ROOT/journal_v5
R=$SOPCAP_ROOT/journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py
R11=$SOPCAP_ROOT/SPACE/cifar10/r11
P10=$R11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0
PY=python
run() { # corruption tag
  o=$V5/phase0/$2; mkdir -p "$o"
  cd "$R11"
  python3 $V5/code/ledger_run.py --gpu r11_3090ti --label phase0/$2_$1 --out-done "$o/$1.csv" --code $R --code $V5/code/ledger_run.py \
   --meta "{\"phase\":0,\"corruption\":\"$1\",\"seed\":0,\"method\":\"rank_ensemble_sop_cap_0p20\",\"rep\":\"$2\"}" -- \
   $PY $R --data-root $SOPCAP_ROOT/data/CIFAR-10-C --corruption $1 --severity 5 --num-samples 1000 --seed 0 \
   --method-name rank_ensemble_sop_cap_0p20 --stream-order original --warmup-min-samples 64 \
   --warmup-thresholds 0.5807385772,1.2338459194,1.8426620960 --sop-log-csv $P10/phase10b_sop_proxy_sample_log.csv \
   --output-json "$o/$1.json" --output-sample-log "$o/$1.csv"
}
run gaussian_noise self_a
run gaussian_noise self_b
run contrast self_a
echo PHASE0_DONE
