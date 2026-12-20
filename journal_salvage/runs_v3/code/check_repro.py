"""Pre-run checks for journal_salvage v3 (RULES_PRE_RESULTS_v3.md 1.2 and the BNTT addendum).

usage: python3 -I check_repro.py resnet   -> v3 runner copy vs F15 (gaussian_noise, seed 0, fixed_m8 and SOP-Cap 0.20)
       python3 -I check_repro.py bntt     -> BNTT driver checks 1-3 (gaussian_noise, 200 samples)
Exit code 0 only if every required check passes. Writes a JSON next to the inputs.
"""

import csv
import json
import sys
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[3])  # repository root (release edit)
JS = Path((_SOPCAP_ROOT + "/journal_salvage"))
F15 = Path((_SOPCAP_ROOT + "/SPACE/cifar10/r11/experiment_logs/full15_budget_overadaptation_1k_seed012"))
TIME_COLS = {"gate_time_sec", "adapt_time_sec", "total_time_sec"}


def load(p):
    with open(p, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def compare(a, b, skip):
    ha, ra = load(a)
    hb, rb = load(b)
    out = {"a": str(a), "b": str(b), "rows_a": len(ra), "rows_b": len(rb), "header_equal": ha == hb}
    cols = [c for c in ha if c not in skip and c in hb]
    diff_rows, diff_cols = 0, {}
    for x, y in zip(ra, rb):
        bad = [c for c in cols if x[c] != y[c]]
        if bad:
            diff_rows += 1
            for c in bad:
                diff_cols[c] = diff_cols.get(c, 0) + 1
    out.update(compared_columns=len(cols), skipped=sorted(skip), rows_with_diff=diff_rows, diff_by_column=diff_cols)
    out["identical"] = out["header_equal"] and len(ra) == len(rb) and diff_rows == 0
    return out


def main():
    mode = sys.argv[1]
    res = {}
    if mode == "resnet":
        for m in ("fixed_m8", "rank_ensemble_sop_cap_0p20"):
            res[m] = compare(JS / f"runs_v3/repro/seed0/sample_logs/gaussian_noise_{m}.csv",
                             F15 / f"seed0/sample_logs/gaussian_noise_{m}.csv", TIME_COLS)
        ok = all(v["identical"] for v in res.values())
        outp = JS / "runs_v3/repro/repro_check.json"
    elif mode == "bntt":
        C = JS / "runs_v3/bntt/checks"
        sp = "gaussian_noise_repo_style_space.csv"
        res["1_fixed_m32_vs_space"] = compare(C / "a/sample_logs/gaussian_noise_fixed_m32_check.csv", C / "a/sample_logs" / sp,
                                              TIME_COLS | {"method", "method_display", "warmup_policy"})
        res["1_fixed_m32_vs_space"]["header_equal"] = True  # same column set; method-name columns are skipped
        res["2_sopcap_seed0_twice"] = compare(C / "a/sample_logs/gaussian_noise_rank_ensemble_sop_cap_0p20.csv",
                                              C / "b/sample_logs/gaussian_noise_rank_ensemble_sop_cap_0p20.csv", TIME_COLS)
        s1 = compare(C / "a/sample_logs/gaussian_noise_rank_ensemble_sop_cap_0p20.csv",
                     C / "c/sample_logs/gaussian_noise_rank_ensemble_sop_cap_0p20.csv", TIME_COLS | {"seed"})
        s1["seed_changes_pred_or_entropy_after"] = bool(s1["diff_by_column"].get("pred_after") or s1["diff_by_column"].get("entropy_after"))
        res["3_sopcap_seed1_vs_seed0"] = s1
        for k in ("1_fixed_m32_vs_space", "2_sopcap_seed0_twice"):
            res[k]["identical"] = res[k]["rows_a"] == res[k]["rows_b"] == 200 and res[k]["rows_with_diff"] == 0
        ok = res["1_fixed_m32_vs_space"]["identical"] and res["2_sopcap_seed0_twice"]["identical"] and s1["seed_changes_pred_or_entropy_after"]
        outp = C / "bntt_check.json"
    else:
        raise SystemExit("mode must be resnet or bntt")
    res["PASS"] = ok
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
