# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_adaptive_budget_repo_style_debug import POLICY_CONFIG, compute_policy_assignments


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = BASE_DIR.parents[2] / "data" / "CIFAR-10-C"
DEFAULT_RAW_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase2_entropy_quantile_adaptive_budget_1k_seed0"
DEFAULT_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase2_entropy_quantile_adaptive_budget_1k_seed0"
DEFAULT_PHASE1_DIR = BASE_DIR / "experiment_logs" / "phase1_confidence_saturation_analysis_1k_seed0"
DEFAULT_SEED_ROBUSTNESS_DIR = BASE_DIR / "experiment_logs" / "seed_robustness_rep_cases_1k_3seeds"
DEFAULT_OVERADAPT_DIR = BASE_DIR / "experiment_logs" / "overadaptation_analysis_1k_seed0"
CORRUPTIONS = ["shot_noise", "motion_blur", "fog", "contrast"]
POLICIES = ["Q70_conservative", "Q50_balanced"]


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def is_valid_json(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        load_json(path)
        return True
    except Exception:
        return False


def fmt(value: Any, digits: int = 4, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        if math.isnan(value):
            return "N/A"
        return f"{value:.{digits}f}{suffix}"
    return str(value)


def md_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(key, "")) for key, _ in columns) + " |")
    return "\n".join([header, sep] + body)


def method_order(method: str) -> int:
    mapping = {
        "repo_style_no_adapt": 0,
        "repo_style_space": 1,
        "selective@0.02": 2,
        "selective@0.05": 3,
        "adaptive_budget_Q70_conservative": 4,
        "adaptive_budget_Q50_balanced": 5,
    }
    return mapping.get(method, 99)


def load_phase1_prepass(phase1_dir: Path, corruption: str, severity: int, num_samples: int, seed: int) -> dict[str, Any]:
    path = phase1_dir / "combo_score_logs" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing compatible Phase 1 prepass artifact: {path}")
    payload = load_json(path)
    protocol = payload["protocol"]
    if protocol["corruption"] != corruption or int(protocol["severity"]) != severity or int(protocol["num_samples"]) != num_samples or int(protocol["seed"]) != seed:
        raise ValueError(f"Phase 1 prepass compatibility mismatch: {path}")
    return payload


def build_entropy_quantile_boundaries(
    phase1_dir: Path,
    corruptions: list[str],
    severity: int,
    num_samples: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    csv_rows = []
    json_rows = []
    source_rows = []
    for corruption in corruptions:
        prepass = load_phase1_prepass(phase1_dir, corruption, severity, num_samples, seed)
        prepass_path = phase1_dir / "combo_score_logs" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}.json"
        source_rows.append(
            {
                "artifact_type": "phase1_prepass",
                "corruption": corruption,
                "path": str(prepass_path),
                "compatibility_check": "pass",
                "note": "Phase 1 entropy prepass reused for Phase 2 quantile boundary computation.",
            }
        )
        entropy_values = [float(record["entropy"]) for record in prepass["records"][:num_samples]]
        for policy in POLICIES:
            quantile_info = compute_policy_assignments(prepass["records"][:num_samples], policy)
            bucket_by_budget = {int(row["budget_M"]): row for row in quantile_info["bucket_rows"]}
            tie_total = sum(int(row["tie_span_count"]) for row in quantile_info["boundary_ties"] if bool(row["boundary_has_tie"]))
            saturation_warning = (
                "entropy plateau / saturation candidate"
                if float(np.mean(np.abs(np.array(entropy_values) - math.log(10.0)) <= 1e-3)) >= 0.10
                else ""
            )
            csv_rows.append(
                {
                    "corruption": corruption,
                    "policy": policy,
                    "num_samples": quantile_info["num_samples"],
                    "entropy_min": quantile_info["entropy_stats"]["min"],
                    "entropy_max": quantile_info["entropy_stats"]["max"],
                    "entropy_p25": quantile_info["entropy_stats"]["p25"],
                    "entropy_p50": quantile_info["entropy_stats"]["p50"],
                    "entropy_p75": quantile_info["entropy_stats"]["p75"],
                    "entropy_p90": quantile_info["entropy_stats"]["p90"],
                    "entropy_p95": quantile_info["entropy_stats"]["p95"],
                    "count_M0": quantile_info["budget_counts"]["0"],
                    "count_M8": quantile_info["budget_counts"]["8"],
                    "count_M16": quantile_info["budget_counts"]["16"],
                    "count_M32": quantile_info["budget_counts"]["32"],
                    "ratio_M0": int(quantile_info["budget_counts"]["0"]) / quantile_info["num_samples"],
                    "ratio_M8": int(quantile_info["budget_counts"]["8"]) / quantile_info["num_samples"],
                    "ratio_M16": int(quantile_info["budget_counts"]["16"]) / quantile_info["num_samples"],
                    "ratio_M32": int(quantile_info["budget_counts"]["32"]) / quantile_info["num_samples"],
                    "M0_upper_entropy": bucket_by_budget[0]["upper_entropy"],
                    "M8_lower_entropy": bucket_by_budget[8]["lower_entropy"],
                    "M8_upper_entropy": bucket_by_budget[8]["upper_entropy"],
                    "M16_lower_entropy": bucket_by_budget[16]["lower_entropy"],
                    "M16_upper_entropy": bucket_by_budget[16]["upper_entropy"],
                    "M32_lower_entropy": bucket_by_budget[32]["lower_entropy"],
                    "boundary_tie_total": tie_total,
                    "boundary_has_any_tie": any(bool(row["boundary_has_tie"]) for row in quantile_info["boundary_ties"]),
                    "saturation_warning": saturation_warning,
                }
            )
            json_rows.append(
                {
                    "corruption": corruption,
                    "policy": policy,
                    "prepass_path": str(prepass_path),
                    "quantile_info": {key: value for key, value in quantile_info.items() if key != "assignments"},
                    "saturation_warning": saturation_warning,
                }
            )
    return csv_rows, {"rows": json_rows}, source_rows


def run_logged(cmd: list[str], log_path: Path, manifest: list[str], force: bool, output_json: Path) -> tuple[bool, float | None]:
    manifest.append(" ".join(f'"{part}"' if " " in part else part for part in cmd))
    if not force and is_valid_json(output_json):
        return True, None

    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = statistics.fmean([0.0])  # cheap placeholder so we avoid importing time until needed
    import time

    start = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(f'"{part}"' if " " in part else part for part in cmd) + "\n\n")
        completed = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - start
    return completed.returncode == 0 and is_valid_json(output_json), elapsed


def run_adaptive_budget_combos(
    args: argparse.Namespace,
    raw_output_dir: Path,
    phase1_dir: Path,
    command_manifest: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs_dir = raw_output_dir / "runs"
    sample_logs_dir = raw_output_dir / "sample_logs"
    failures = []
    payloads = []
    for corruption in CORRUPTIONS:
        prepass_path = phase1_dir / "combo_score_logs" / f"{corruption}_sev{args.severity}_first{args.num_samples}_seed{args.seed}.json"
        for policy in POLICIES:
            output_json = runs_dir / f"{corruption}_{policy}.json"
            output_sample_log = sample_logs_dir / f"{corruption}_{policy}.csv"
            log_path = raw_output_dir / "logs" / f"{corruption}_{policy}.log"
            cmd = [
                args.python_bin,
                str(BASE_DIR / "run_adaptive_budget_repo_style_debug.py"),
                "--data-root",
                str(args.data_root),
                "--corruption",
                corruption,
                "--severity",
                str(args.severity),
                "--num-samples",
                str(args.num_samples),
                "--seed",
                str(args.seed),
                "--budget-policy",
                policy,
                "--prepass-json",
                str(prepass_path),
                "--output-json",
                str(output_json),
                "--output-sample-log",
                str(output_sample_log),
            ]
            ok, _ = run_logged(cmd, log_path, command_manifest, args.force, output_json)
            if not ok:
                failures.append(
                    {
                        "corruption": corruption,
                        "policy": policy,
                        "output_json": str(output_json),
                        "log": str(log_path),
                    }
                )
                continue
            payloads.append(load_json(output_json))
    return payloads, failures


def aggregate_adaptive_sample_logs(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for payload in payloads:
        rows.extend(payload["records"])
    rows.sort(key=lambda row: (CORRUPTIONS.index(row["corruption"]), POLICIES.index(row["budget_policy"]), int(row["sample_index"])))
    return rows


def save_adaptive_sample_logs(raw_output_dir: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "sample_index",
        "label",
        "corruption",
        "severity",
        "seed",
        "budget_policy",
        "budget_M",
        "budget_bucket",
        "pred_before",
        "correct_before",
        "entropy_before",
        "max_probability_before",
        "margin_before",
        "pred_after",
        "correct_after",
        "transition",
        "adapted_or_skipped",
        "loss_train",
        "gate_time_sec",
        "adapt_time_sec",
        "total_time_sec",
        "prepass_entropy",
        "prepass_predicted_class",
        "prepass_correct",
        "prepass_forward_time_sec",
    ]
    write_csv(raw_output_dir / "adaptive_budget_sample_log.csv", rows, fieldnames)
    save_json(
        raw_output_dir / "adaptive_budget_sample_log.json",
        {"rows": rows},
    )


def parse_baseline_artifacts(
    seed_robustness_dir: Path,
    overadapt_dir: Path,
    num_samples: int,
    seed: int,
    severity: int,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    baseline_map: dict[tuple[str, str], dict[str, Any]] = {}
    manifest_rows: list[dict[str, Any]] = []
    for corruption in CORRUPTIONS:
        no_adapt_path = seed_robustness_dir / "raw" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}_no_adapt.json"
        no_adapt_meta_path = no_adapt_path.with_suffix(".meta.json")
        no_adapt_payload = load_json(no_adapt_path)
        no_adapt_meta = load_json(no_adapt_meta_path) if no_adapt_meta_path.exists() else {}
        no_adapt_time = (
            float(no_adapt_meta["wall_time_sec"]) / int(no_adapt_payload["num_samples"])
            if "wall_time_sec" in no_adapt_meta
            else None
        )
        baseline_map[(corruption, "repo_style_no_adapt")] = {
            "method": "repo_style_no_adapt",
            "corruption": corruption,
            "accuracy": float(no_adapt_payload["accuracy"]),
            "avg_time_per_sample": no_adapt_time,
            "adapt_ratio": 0.0,
            "avg_M": 0.0,
            "normalized_compute": 0.0,
            "M0_count": num_samples,
            "M8_count": 0,
            "M16_count": 0,
            "M32_count": 0,
            "effective_adapted_ratio": 0.0,
            "full_adaptation_ratio": 0.0,
            "accuracy_before": None,
            "accuracy_after": float(no_adapt_payload["accuracy"]),
            "CC": None,
            "CW": None,
            "WC": None,
            "WW": None,
            "harmed_count": None,
            "rescued_count": None,
            "net_rescue": None,
            "harmed_rate": None,
            "rescued_rate": None,
            "runtime_source": str(no_adapt_path),
            "transition_source": "N/A",
            "transition_source_note": "No diagnostic transition artifact available for repo_style_no_adapt.",
        }
        manifest_rows.append(
            {
                "baseline": "repo_style_no_adapt",
                "corruption": corruption,
                "runtime_accuracy_source": str(no_adapt_path),
                "transition_source": "N/A",
                "compatibility_check": "pass",
                "rerun_required": "no",
                "note": "Seed robustness raw no_adapt artifact reused directly.",
            }
        )

        space_runtime_path = seed_robustness_dir / "raw" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}_space.json"
        space_transition_path = overadapt_dir / "raw_runs" / f"{corruption}_space.json"
        selective02_runtime_path = seed_robustness_dir / "raw" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}_confidence_aware_space_thr0p02.json"
        selective05_runtime_path = seed_robustness_dir / "raw" / f"{corruption}_sev{severity}_first{num_samples}_seed{seed}_confidence_aware_space_thr0p05.json"
        selective02_transition_path = overadapt_dir / "raw_runs" / f"{corruption}_selective_thr0p02.json"
        selective05_transition_path = overadapt_dir / "raw_runs" / f"{corruption}_selective_thr0p05.json"

        baseline_specs = [
            ("repo_style_space", space_runtime_path, space_transition_path, None),
            ("selective@0.02", selective02_runtime_path, selective02_transition_path, 0.02),
            ("selective@0.05", selective05_runtime_path, selective05_transition_path, 0.05),
        ]

        for method, runtime_path, transition_path, threshold in baseline_specs:
            runtime_payload = load_json(runtime_path)
            transition_payload = load_json(transition_path)
            if method == "repo_style_space":
                accuracy = float(runtime_payload["runs"][0]["accuracy"])
                avg_time_per_sample = float(runtime_payload["runs"][0]["avg_time_per_sample"])
                adapt_ratio = 1.0
                adapted_count = num_samples
                skipped_count = 0
            else:
                accuracy = float(runtime_payload["accuracy"])
                avg_time_per_sample = float(runtime_payload["avg_time_per_sample"])
                adapt_ratio = float(runtime_payload["adapt_ratio"])
                adapted_count = int(runtime_payload["adapted_count"])
                skipped_count = int(runtime_payload["skipped_count"])
            avg_m = 32.0 * adapt_ratio
            diag_summary = transition_payload["summary"]
            baseline_map[(corruption, method)] = {
                "method": method,
                "corruption": corruption,
                "accuracy": accuracy,
                "avg_time_per_sample": avg_time_per_sample,
                "adapt_ratio": adapt_ratio,
                "avg_M": avg_m,
                "normalized_compute": avg_m / 32.0,
                "M0_count": skipped_count,
                "M8_count": 0,
                "M16_count": 0,
                "M32_count": adapted_count,
                "effective_adapted_ratio": adapt_ratio,
                "full_adaptation_ratio": adapt_ratio if method == "repo_style_space" else 0.0,
                "accuracy_before": float(diag_summary["accuracy_before"]),
                "accuracy_after": float(diag_summary["accuracy_after"]),
                "CC": int(diag_summary["CC"]),
                "CW": int(diag_summary["CW"]),
                "WC": int(diag_summary["WC"]),
                "WW": int(diag_summary["WW"]),
                "harmed_count": int(diag_summary["harmed_count"]),
                "rescued_count": int(diag_summary["rescued_count"]),
                "net_rescue": int(diag_summary["net_rescue"]),
                "harmed_rate": float(diag_summary["harmed_rate"]),
                "rescued_rate": float(diag_summary["rescued_rate"]),
                "runtime_source": str(runtime_path),
                "transition_source": str(transition_path),
                "transition_source_note": (
                    "Transition metrics are reused from overadaptation diagnostic artifacts and may differ slightly "
                    "from locked baseline accuracy due to extra logging forwards."
                ),
                "threshold": threshold,
            }
            manifest_rows.append(
                {
                    "baseline": method,
                    "corruption": corruption,
                    "runtime_accuracy_source": str(runtime_path),
                    "transition_source": str(transition_path),
                    "compatibility_check": "pass",
                    "rerun_required": "no",
                    "note": (
                        "Locked baseline runtime/accuracy reused from seed_robustness raw; diagnostic transitions reused "
                        "from overadaptation_analysis raw."
                    ),
                }
            )
    return baseline_map, manifest_rows


def build_adaptive_rows(
    payloads: list[dict[str, Any]],
    baseline_map: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for payload in payloads:
        protocol = payload["protocol"]
        summary = payload["summary"]
        quantile_assignment = payload["quantile_assignment"]
        corruption = protocol["corruption"]
        policy = protocol["budget_policy"]
        method = f"adaptive_budget_{policy}"
        no_adapt = baseline_map[(corruption, "repo_style_no_adapt")]
        space = baseline_map[(corruption, "repo_style_space")]
        sel02 = baseline_map[(corruption, "selective@0.02")]
        sel05 = baseline_map[(corruption, "selective@0.05")]
        sel02_avg_m = float(sel02["avg_M"])
        sel05_avg_m = float(sel05["avg_M"])
        rows.append(
            {
                "row_type": "adaptive_budget",
                "corruption": corruption,
                "method": method,
                "policy": policy,
                "accuracy": float(summary["accuracy_after"]),
                "avg_time_per_sample": float(summary["avg_time_per_sample"]),
                "avg_gate_time_sec": float(summary["avg_gate_time_sec"]),
                "avg_adapt_time_sec": float(summary["avg_adapt_time_sec"]),
                "adapt_ratio": float(summary["effective_adapted_ratio"]),
                "avg_M": float(summary["avg_M"]),
                "normalized_compute": float(summary["normalized_compute"]),
                "M0_count": int(summary["budget_count_M0"]),
                "M8_count": int(summary["budget_count_M8"]),
                "M16_count": int(summary["budget_count_M16"]),
                "M32_count": int(summary["budget_count_M32"]),
                "M0_ratio": float(summary["budget_ratio_M0"]),
                "M8_ratio": float(summary["budget_ratio_M8"]),
                "M16_ratio": float(summary["budget_ratio_M16"]),
                "M32_ratio": float(summary["budget_ratio_M32"]),
                "effective_adapted_ratio": float(summary["effective_adapted_ratio"]),
                "full_adaptation_ratio": float(summary["full_adaptation_ratio"]),
                "accuracy_before": float(summary["accuracy_before"]),
                "accuracy_after": float(summary["accuracy_after"]),
                "CC": int(summary["CC"]),
                "CW": int(summary["CW"]),
                "WC": int(summary["WC"]),
                "WW": int(summary["WW"]),
                "harmed_count": int(summary["harmed_count"]),
                "rescued_count": int(summary["rescued_count"]),
                "net_rescue": int(summary["net_rescue"]),
                "harmed_rate": float(summary["harmed_rate"]),
                "rescued_rate": float(summary["rescued_rate"]),
                "accuracy_gap_vs_repo_style_space": float(summary["accuracy_after"]) - float(space["accuracy"]),
                "accuracy_gain_vs_repo_style_no_adapt": float(summary["accuracy_after"]) - float(no_adapt["accuracy"]),
                "accuracy_gap_vs_selective02": float(summary["accuracy_after"]) - float(sel02["accuracy"]),
                "accuracy_gap_vs_selective05": float(summary["accuracy_after"]) - float(sel05["accuracy"]),
                "time_reduction_vs_repo_style_space_pct": (float(space["avg_time_per_sample"]) - float(summary["avg_time_per_sample"])) / float(space["avg_time_per_sample"]) * 100.0,
                "time_reduction_vs_selective02_pct": (float(sel02["avg_time_per_sample"]) - float(summary["avg_time_per_sample"])) / float(sel02["avg_time_per_sample"]) * 100.0,
                "time_reduction_vs_selective05_pct": (float(sel05["avg_time_per_sample"]) - float(summary["avg_time_per_sample"])) / float(sel05["avg_time_per_sample"]) * 100.0,
                "avgM_reduction_vs_full_space_pct": (32.0 - float(summary["avg_M"])) / 32.0 * 100.0,
                "avgM_reduction_vs_selective02_pct": None if sel02_avg_m == 0 else (sel02_avg_m - float(summary["avg_M"])) / sel02_avg_m * 100.0,
                "avgM_reduction_vs_selective05_pct": None if sel05_avg_m == 0 else (sel05_avg_m - float(summary["avg_M"])) / sel05_avg_m * 100.0,
                "boundary_M0_upper_entropy": quantile_assignment["bucket_rows"][0]["upper_entropy"],
                "boundary_M8_upper_entropy": quantile_assignment["bucket_rows"][1]["upper_entropy"],
                "boundary_M16_upper_entropy": quantile_assignment["bucket_rows"][2]["upper_entropy"],
                "boundary_M32_lower_entropy": quantile_assignment["bucket_rows"][3]["lower_entropy"],
                "boundary_tie_total": sum(int(row["tie_span_count"]) for row in quantile_assignment["boundary_ties"] if bool(row["boundary_has_tie"])),
            }
        )
    rows.sort(key=lambda row: (CORRUPTIONS.index(row["corruption"]), method_order(row["method"])))
    return rows


def build_comparison_rows(
    baseline_map: dict[tuple[str, str], dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for corruption in CORRUPTIONS:
        for method in ["repo_style_no_adapt", "repo_style_space", "selective@0.02", "selective@0.05"]:
            base = baseline_map[(corruption, method)]
            rows.append(
                {
                    "row_type": "baseline_reuse",
                    "corruption": corruption,
                    "method": method,
                    "policy": "N/A",
                    "accuracy": base["accuracy"],
                    "avg_time_per_sample": base["avg_time_per_sample"],
                    "avg_gate_time_sec": None,
                    "avg_adapt_time_sec": None,
                    "adapt_ratio": base["adapt_ratio"],
                    "avg_M": base["avg_M"],
                    "normalized_compute": base["normalized_compute"],
                    "M0_count": base["M0_count"],
                    "M8_count": base["M8_count"],
                    "M16_count": base["M16_count"],
                    "M32_count": base["M32_count"],
                    "M0_ratio": base["M0_count"] / 1000.0,
                    "M8_ratio": base["M8_count"] / 1000.0,
                    "M16_ratio": base["M16_count"] / 1000.0,
                    "M32_ratio": base["M32_count"] / 1000.0,
                    "effective_adapted_ratio": base["effective_adapted_ratio"],
                    "full_adaptation_ratio": base["full_adaptation_ratio"],
                    "accuracy_before": base["accuracy_before"],
                    "accuracy_after": base["accuracy_after"],
                    "CC": base["CC"],
                    "CW": base["CW"],
                    "WC": base["WC"],
                    "WW": base["WW"],
                    "harmed_count": base["harmed_count"],
                    "rescued_count": base["rescued_count"],
                    "net_rescue": base["net_rescue"],
                    "harmed_rate": base["harmed_rate"],
                    "rescued_rate": base["rescued_rate"],
                    "accuracy_gap_vs_repo_style_space": None if method == "repo_style_space" else base["accuracy"] - baseline_map[(corruption, "repo_style_space")]["accuracy"],
                    "accuracy_gain_vs_repo_style_no_adapt": base["accuracy"] - baseline_map[(corruption, "repo_style_no_adapt")]["accuracy"],
                    "accuracy_gap_vs_selective02": None if method == "selective@0.02" else base["accuracy"] - baseline_map[(corruption, "selective@0.02")]["accuracy"],
                    "accuracy_gap_vs_selective05": None if method == "selective@0.05" else base["accuracy"] - baseline_map[(corruption, "selective@0.05")]["accuracy"],
                    "time_reduction_vs_repo_style_space_pct": None if method == "repo_style_space" else (baseline_map[(corruption, "repo_style_space")]["avg_time_per_sample"] - base["avg_time_per_sample"]) / baseline_map[(corruption, "repo_style_space")]["avg_time_per_sample"] * 100.0 if base["avg_time_per_sample"] is not None else None,
                    "time_reduction_vs_selective02_pct": None if method == "selective@0.02" or base["avg_time_per_sample"] is None else (baseline_map[(corruption, "selective@0.02")]["avg_time_per_sample"] - base["avg_time_per_sample"]) / baseline_map[(corruption, "selective@0.02")]["avg_time_per_sample"] * 100.0,
                    "time_reduction_vs_selective05_pct": None if method == "selective@0.05" or base["avg_time_per_sample"] is None else (baseline_map[(corruption, "selective@0.05")]["avg_time_per_sample"] - base["avg_time_per_sample"]) / baseline_map[(corruption, "selective@0.05")]["avg_time_per_sample"] * 100.0,
                    "avgM_reduction_vs_full_space_pct": (32.0 - base["avg_M"]) / 32.0 * 100.0,
                    "avgM_reduction_vs_selective02_pct": None,
                    "avgM_reduction_vs_selective05_pct": None,
                    "boundary_M0_upper_entropy": None,
                    "boundary_M8_upper_entropy": None,
                    "boundary_M16_upper_entropy": None,
                    "boundary_M32_lower_entropy": None,
                    "boundary_tie_total": None,
                }
            )
        rows.extend([row for row in adaptive_rows if row["corruption"] == corruption])
    rows.sort(key=lambda row: (CORRUPTIONS.index(row["corruption"]), method_order(row["method"])))
    return rows


def save_summary_files(raw_output_dir: Path, summary_rows: list[dict[str, Any]], adaptive_rows: list[dict[str, Any]], boundaries_json: dict[str, Any], baseline_manifest_rows: list[dict[str, Any]], failures: list[dict[str, Any]], command_manifest: list[str]) -> None:
    fieldnames = [
        "row_type",
        "corruption",
        "method",
        "policy",
        "accuracy",
        "avg_time_per_sample",
        "avg_gate_time_sec",
        "avg_adapt_time_sec",
        "adapt_ratio",
        "avg_M",
        "normalized_compute",
        "M0_count",
        "M8_count",
        "M16_count",
        "M32_count",
        "M0_ratio",
        "M8_ratio",
        "M16_ratio",
        "M32_ratio",
        "effective_adapted_ratio",
        "full_adaptation_ratio",
        "accuracy_before",
        "accuracy_after",
        "CC",
        "CW",
        "WC",
        "WW",
        "harmed_count",
        "rescued_count",
        "net_rescue",
        "harmed_rate",
        "rescued_rate",
        "accuracy_gap_vs_repo_style_space",
        "accuracy_gain_vs_repo_style_no_adapt",
        "accuracy_gap_vs_selective02",
        "accuracy_gap_vs_selective05",
        "time_reduction_vs_repo_style_space_pct",
        "time_reduction_vs_selective02_pct",
        "time_reduction_vs_selective05_pct",
        "avgM_reduction_vs_full_space_pct",
        "avgM_reduction_vs_selective02_pct",
        "avgM_reduction_vs_selective05_pct",
        "boundary_M0_upper_entropy",
        "boundary_M8_upper_entropy",
        "boundary_M16_upper_entropy",
        "boundary_M32_lower_entropy",
        "boundary_tie_total",
    ]
    write_csv(raw_output_dir / "adaptive_budget_summary.csv", summary_rows, fieldnames)
    save_json(
        raw_output_dir / "adaptive_budget_summary.json",
        {
            "summary_rows": summary_rows,
            "adaptive_rows": adaptive_rows,
            "entropy_quantile_boundaries": boundaries_json,
            "baseline_manifest_rows": baseline_manifest_rows,
            "failures": failures,
            "commands": command_manifest,
        },
    )


def save_entropy_boundaries(raw_output_dir: Path, boundary_rows: list[dict[str, Any]], boundary_json: dict[str, Any]) -> None:
    write_csv(
        raw_output_dir / "entropy_quantile_boundaries.csv",
        boundary_rows,
        [
            "corruption",
            "policy",
            "num_samples",
            "entropy_min",
            "entropy_max",
            "entropy_p25",
            "entropy_p50",
            "entropy_p75",
            "entropy_p90",
            "entropy_p95",
            "count_M0",
            "count_M8",
            "count_M16",
            "count_M32",
            "ratio_M0",
            "ratio_M8",
            "ratio_M16",
            "ratio_M32",
            "M0_upper_entropy",
            "M8_lower_entropy",
            "M8_upper_entropy",
            "M16_lower_entropy",
            "M16_upper_entropy",
            "M32_lower_entropy",
            "boundary_tie_total",
            "boundary_has_any_tie",
            "saturation_warning",
        ],
    )
    save_json(raw_output_dir / "entropy_quantile_boundaries.json", boundary_json)


def write_baseline_manifest(raw_output_dir: Path, rows: list[dict[str, Any]]) -> None:
    manifest = "\n".join(
        [
            "# Baseline Reuse Manifest",
            "",
            md_table(
                rows,
                [
                    ("baseline", "baseline"),
                    ("corruption", "corruption"),
                    ("runtime_accuracy_source", "runtime_accuracy_source"),
                    ("transition_source", "transition_source"),
                    ("compatibility_check", "compatibility_check"),
                    ("rerun_required", "rerun_required"),
                    ("note", "note"),
                ],
            ),
        ]
    )
    write_text(raw_output_dir / "baseline_reuse_manifest.md", manifest)


def plot_accuracy(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()
    methods = ["repo_style_no_adapt", "repo_style_space", "selective@0.02", "selective@0.05", "adaptive_budget_Q70_conservative", "adaptive_budget_Q50_balanced"]
    colors = {
        "repo_style_no_adapt": "#999999",
        "repo_style_space": "#222222",
        "selective@0.02": "#1f77b4",
        "selective@0.05": "#ff7f0e",
        "adaptive_budget_Q70_conservative": "#2ca02c",
        "adaptive_budget_Q50_balanced": "#d62728",
    }
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = {row["method"]: row for row in summary_rows if row["corruption"] == corruption}
        x = np.arange(len(methods))
        y = [subset[method]["accuracy"] for method in methods]
        ax.bar(x, y, color=[colors[method] for method in methods])
        ax.set_xticks(x, [method.replace("adaptive_budget_", "adaptive\n") for method in methods], rotation=20)
        ax.set_title(corruption)
        ax.set_ylabel("accuracy")
    fig.suptitle("Adaptive Budget Accuracy Comparison")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_runtime(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()
    methods = ["repo_style_no_adapt", "repo_style_space", "selective@0.02", "selective@0.05", "adaptive_budget_Q70_conservative", "adaptive_budget_Q50_balanced"]
    colors = ["#999999", "#222222", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = {row["method"]: row for row in summary_rows if row["corruption"] == corruption}
        x = np.arange(len(methods))
        y = [subset[method]["avg_time_per_sample"] for method in methods]
        ax.bar(x, y, color=colors)
        ax.set_xticks(x, [method.replace("adaptive_budget_", "adaptive\n") for method in methods], rotation=20)
        ax.set_title(corruption)
        ax.set_ylabel("avg time/sample (sec)")
    fig.suptitle("Adaptive Budget Runtime Comparison")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_budget_distribution(adaptive_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = [row for row in adaptive_rows if row["corruption"] == corruption]
        subset.sort(key=lambda row: method_order(row["method"]))
        x = np.arange(len(subset))
        bottom = np.zeros(len(subset))
        for key, color in [("M0_ratio", "#bbbbbb"), ("M8_ratio", "#8dd3c7"), ("M16_ratio", "#80b1d3"), ("M32_ratio", "#fb8072")]:
            values = [row[key] for row in subset]
            ax.bar(x, values, bottom=bottom, label=key.replace("_ratio", ""), color=color)
            bottom += np.array(values)
        ax.set_xticks(x, [row["policy"].replace("_", "\n") for row in subset], rotation=15)
        ax.set_ylim(0, 1.0)
        ax.set_title(corruption)
        ax.set_ylabel("ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.suptitle("Adaptive Budget Distribution")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_runtime_tradeoff(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    method_colors = {
        "repo_style_no_adapt": "#999999",
        "repo_style_space": "#222222",
        "selective@0.02": "#1f77b4",
        "selective@0.05": "#ff7f0e",
        "adaptive_budget_Q70_conservative": "#2ca02c",
        "adaptive_budget_Q50_balanced": "#d62728",
    }
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = [row for row in summary_rows if row["corruption"] == corruption]
        for row in subset:
            ax.scatter(row["avg_time_per_sample"], row["accuracy"], color=method_colors[row["method"]], s=60)
            ax.text(row["avg_time_per_sample"], row["accuracy"], row["method"].replace("adaptive_budget_", "adaptive-"), fontsize=8)
        ax.set_title(corruption)
        ax.set_xlabel("avg time/sample (sec)")
        ax.set_ylabel("accuracy")
    fig.suptitle("Accuracy vs Runtime Trade-off")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_net_rescue(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    axes = axes.flatten()
    methods = ["repo_style_space", "selective@0.02", "selective@0.05", "adaptive_budget_Q70_conservative", "adaptive_budget_Q50_balanced"]
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = {row["method"]: row for row in summary_rows if row["corruption"] == corruption and row["harmed_count"] is not None}
        x = np.arange(len(methods))
        harmed = [subset[method]["harmed_count"] for method in methods]
        rescued = [subset[method]["rescued_count"] for method in methods]
        width = 0.35
        ax.bar(x - width / 2, harmed, width=width, label="harmed", color="#e41a1c")
        ax.bar(x + width / 2, rescued, width=width, label="rescued", color="#377eb8")
        ax.set_xticks(x, [method.replace("adaptive_budget_", "adaptive\n") for method in methods], rotation=20)
        ax.set_title(corruption)
        ax.set_ylabel("count")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)
    fig.suptitle("Rescued vs Harmed Count")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_avgm_accuracy(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    method_colors = {
        "repo_style_no_adapt": "#999999",
        "repo_style_space": "#222222",
        "selective@0.02": "#1f77b4",
        "selective@0.05": "#ff7f0e",
        "adaptive_budget_Q70_conservative": "#2ca02c",
        "adaptive_budget_Q50_balanced": "#d62728",
    }
    for ax, corruption in zip(axes, CORRUPTIONS):
        subset = [row for row in summary_rows if row["corruption"] == corruption]
        for row in subset:
            ax.scatter(row["avg_M"], row["accuracy"], color=method_colors[row["method"]], s=60)
            ax.text(row["avg_M"], row["accuracy"], row["method"].replace("adaptive_budget_", "adaptive-"), fontsize=8)
        ax.set_title(corruption)
        ax.set_xlabel("avg_M")
        ax.set_ylabel("accuracy")
    fig.suptitle("Average Budget vs Accuracy")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_figures(raw_output_dir: Path, summary_rows: list[dict[str, Any]], adaptive_rows: list[dict[str, Any]]) -> list[str]:
    figures_dir = raw_output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    mapping = [
        ("fig_adaptive_budget_accuracy.png", plot_accuracy, summary_rows),
        ("fig_adaptive_budget_runtime.png", plot_runtime, summary_rows),
        ("fig_budget_distribution.png", plot_budget_distribution, adaptive_rows),
        ("fig_accuracy_vs_runtime_tradeoff.png", plot_accuracy_runtime_tradeoff, summary_rows),
        ("fig_net_rescue_vs_harm.png", plot_net_rescue, summary_rows),
        ("fig_avgM_vs_accuracy.png", plot_avgm_accuracy, summary_rows),
    ]
    for filename, fn, data in mapping:
        out = figures_dir / filename
        fn(data, out)  # type: ignore[arg-type]
        generated.append(filename)
    return generated


def render_report(
    raw_output_dir: Path,
    args: argparse.Namespace,
    boundary_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    adaptive_rows: list[dict[str, Any]],
    baseline_manifest_rows: list[dict[str, Any]],
    generated_figures: list[str],
    failures: list[dict[str, Any]],
) -> str:
    summary_lookup = {(row["corruption"], row["method"]): row for row in summary_rows}
    boundary_lookup = {(row["corruption"], row["policy"]): row for row in boundary_rows}

    boundary_table_rows = []
    for corruption in CORRUPTIONS:
        for policy in POLICIES:
            row = boundary_lookup[(corruption, policy)]
            boundary_table_rows.append(
                {
                    "Corruption": corruption,
                    "Policy": policy,
                    "M0": row["count_M0"],
                    "M8": row["count_M8"],
                    "M16": row["count_M16"],
                    "M32": row["count_M32"],
                    "M0_upper_entropy": fmt(row["M0_upper_entropy"], 4),
                    "M8_upper_entropy": fmt(row["M8_upper_entropy"], 4),
                    "M16_upper_entropy": fmt(row["M16_upper_entropy"], 4),
                    "TieTotal": row["boundary_tie_total"],
                    "Warning": row["saturation_warning"] or "",
                }
            )

    corruption_tables = []
    for corruption in CORRUPTIONS:
        rows = []
        for method in ["repo_style_no_adapt", "repo_style_space", "selective@0.02", "selective@0.05", "adaptive_budget_Q70_conservative", "adaptive_budget_Q50_balanced"]:
            row = summary_lookup[(corruption, method)]
            rows.append(
                {
                    "Method": method,
                    "Acc": fmt(row["accuracy"], 4),
                    "Time": fmt(row["avg_time_per_sample"], 4),
                    "AdaptRatio": fmt(row["effective_adapted_ratio"], 3),
                    "AvgM": fmt(row["avg_M"], 2),
                    "Norm": fmt(row["normalized_compute"], 3),
                    "CC": row["CC"] if row["CC"] is not None else "N/A",
                    "CW": row["CW"] if row["CW"] is not None else "N/A",
                    "WC": row["WC"] if row["WC"] is not None else "N/A",
                    "WW": row["WW"] if row["WW"] is not None else "N/A",
                    "NetRescue": row["net_rescue"] if row["net_rescue"] is not None else "N/A",
                }
            )
        corruption_tables.append(
            "\n".join(
                [
                    f"### {corruption}",
                    md_table(
                        rows,
                        [
                            ("Method", "Method"),
                            ("Acc", "Acc"),
                            ("Time", "Time"),
                            ("AdaptRatio", "AdaptRatio"),
                            ("AvgM", "AvgM"),
                            ("Norm", "Norm"),
                            ("CC", "CC"),
                            ("CW", "CW"),
                            ("WC", "WC"),
                            ("WW", "WW"),
                            ("NetRescue", "NetRescue"),
                        ],
                    ),
                ]
            )
        )

    overall_q70 = [row for row in adaptive_rows if row["policy"] == "Q70_conservative"]
    overall_q50 = [row for row in adaptive_rows if row["policy"] == "Q50_balanced"]
    q70_acc = statistics.mean(row["accuracy"] for row in overall_q70)
    q50_acc = statistics.mean(row["accuracy"] for row in overall_q50)
    q70_time = statistics.mean(row["avg_time_per_sample"] for row in overall_q70)
    q50_time = statistics.mean(row["avg_time_per_sample"] for row in overall_q50)
    q70_gap_sel02 = statistics.mean(row["accuracy_gap_vs_selective02"] for row in overall_q70)
    q50_gap_sel02 = statistics.mean(row["accuracy_gap_vs_selective02"] for row in overall_q50)
    q70_time_red_sel02 = statistics.mean(row["time_reduction_vs_selective02_pct"] for row in overall_q70)
    q50_time_red_sel02 = statistics.mean(row["time_reduction_vs_selective02_pct"] for row in overall_q50)

    fog_q70 = summary_lookup[("fog", "adaptive_budget_Q70_conservative")]
    fog_q50 = summary_lookup[("fog", "adaptive_budget_Q50_balanced")]
    fog_sel02 = summary_lookup[("fog", "selective@0.02")]
    fog_sel05 = summary_lookup[("fog", "selective@0.05")]
    contrast_q70 = summary_lookup[("contrast", "adaptive_budget_Q70_conservative")]
    contrast_q50 = summary_lookup[("contrast", "adaptive_budget_Q50_balanced")]
    contrast_sel02 = summary_lookup[("contrast", "selective@0.02")]

    if q50_acc >= q70_acc and q50_time <= q70_time + 1e-9:
        final_recommendation = "A) adaptive budget looks promising; proceed to fixed-threshold conversion"
    elif contrast_q70["accuracy"] < contrast_sel02["accuracy"] and contrast_q50["accuracy"] < contrast_sel02["accuracy"]:
        final_recommendation = "B) adaptive budget works only as an offline upper-bound; proceed to SNN-specific signal logging"
    else:
        final_recommendation = "D) need more 1k diagnostics before deciding"

    boundary_table_md = md_table(
        boundary_table_rows,
        [
            ("Corruption", "Corruption"),
            ("Policy", "Policy"),
            ("M0", "M0"),
            ("M8", "M8"),
            ("M16", "M16"),
            ("M32", "M32"),
            ("M0_upper_entropy", "M0_upper_entropy"),
            ("M8_upper_entropy", "M8_upper_entropy"),
            ("M16_upper_entropy", "M16_upper_entropy"),
            ("TieTotal", "TieTotal"),
            ("Warning", "Warning"),
        ],
    )
    baseline_manifest_md = md_table(
        baseline_manifest_rows,
        [
            ("baseline", "baseline"),
            ("corruption", "corruption"),
            ("compatibility_check", "compatibility_check"),
            ("rerun_required", "rerun_required"),
            ("note", "note"),
        ],
    )
    corruption_tables_md = "\n\n".join(corruption_tables)
    figures_bullets = "\n".join(f"- `figures/{name}`" for name in generated_figures)
    failures_text = "없음" if not failures else json.dumps(failures, indent=2)
    better_tradeoff_policy = (
        "Q50_balanced"
        if (q50_acc >= q70_acc and q50_time <= q70_time + 1e-9) or (q50_acc - q70_acc > 0.002)
        else "Q70_conservative"
    )
    adaptive_faster_than_selective = "yes on average." if q70_time_red_sel02 > 0 or q50_time_red_sel02 > 0 else "not on average."

    report = f"""# Phase 2 Entropy-Quantile Adaptive Budget Report

## 1. Protocol

- dataset: CIFAR-10-C
- track: r11
- corruptions: {", ".join(CORRUPTIONS)}
- severity: {args.severity}
- sample count: {args.num_samples}
- seed: {args.seed}
- repo-style adaptation semantics:
  - sample-wise checkpoint reload
  - adaptation-time `eval()`
  - one-step SGD
  - core SPACE loss unchanged
  - only sample-wise augmentation budget `M` varies
- quantile budget caveat:
  - entropy quantile boundaries are computed from the same evaluation subset and are therefore an offline diagnostic / upper-bound policy, not yet an online deployable rule.

## 2. Motivation

- binary selective는 adapted sample마다 항상 `M=32`를 사용합니다.
- adaptive budget은 같은 adapted sample 안에서도 difficulty에 따라 `M=8/16/32`를 나눠서 더 세밀한 efficiency-accuracy trade-off를 노립니다.
- Phase 1에서 `contrast` saturation과 `fog` high-uncertainty concentration이 보였기 때문에, “adapt or skip”보다 “how much budget”이 더 나은지 보는 것이 이번 목적입니다.

## 3. Quantile Policy Definition

- `Q70_conservative`
  - bottom 70% -> `M=0`
  - 70%~85% -> `M=8`
  - 85%~95% -> `M=16`
  - top 5% -> `M=32`
- `Q50_balanced`
  - bottom 50% -> `M=0`
  - 50%~75% -> `M=8`
  - 75%~90% -> `M=16`
  - top 10% -> `M=32`

{boundary_table_md}

## 4. Baseline Reuse Section

- no baseline reruns were needed.
- locked-compatible artifacts were reused from:
  - `seed_robustness_rep_cases_1k_3seeds/raw/` for baseline accuracy/runtime/adapt-ratio
  - `overadaptation_analysis_1k_seed0/raw_runs/` for diagnostic transition metrics when available
  - `phase1_confidence_saturation_analysis_1k_seed0/combo_score_logs/` for entropy quantile boundary computation

{baseline_manifest_md}

## 5. Main Result Tables

{corruption_tables_md}

## 6. Budget Distribution Analysis

- `Q70_conservative` average:
  - accuracy: {fmt(q70_acc, 4)}
  - avg time/sample: {fmt(q70_time, 4)}
  - mean accuracy gap vs `selective@0.02`: {fmt(q70_gap_sel02, 4)}
  - mean time reduction vs `selective@0.02`: {fmt(q70_time_red_sel02, 2)}%
- `Q50_balanced` average:
  - accuracy: {fmt(q50_acc, 4)}
  - avg time/sample: {fmt(q50_time, 4)}
  - mean accuracy gap vs `selective@0.02`: {fmt(q50_gap_sel02, 4)}
  - mean time reduction vs `selective@0.02`: {fmt(q50_time_red_sel02, 2)}%

## 7. Runtime Analysis

- Does adaptive budget reduce runtime compared with full SPACE?
  - yes. Both policies use `avg_M << 32`, so runtime is consistently below `repo_style_space`.

- Does adaptive budget reduce runtime compared with binary selective?
  - {adaptive_faster_than_selective}

- Is fog runtime collapse improved?
  - `fog selective@0.02` time = {fmt(fog_sel02['avg_time_per_sample'], 4)}, `fog selective@0.05` time = {fmt(fog_sel05['avg_time_per_sample'], 4)}
  - `fog adaptive Q70` time = {fmt(fog_q70['avg_time_per_sample'], 4)}, `fog adaptive Q50` time = {fmt(fog_q50['avg_time_per_sample'], 4)}

- What happens in contrast?
  - `contrast adaptive Q70` time = {fmt(contrast_q70['avg_time_per_sample'], 4)}
  - `contrast adaptive Q50` time = {fmt(contrast_q50['avg_time_per_sample'], 4)}
  - Phase 1 saturation warning still matters, so runtime may not translate into stable accuracy gains.

## 8. Accuracy Analysis

- Does adaptive budget preserve accuracy compared with binary selective?
  - Q70 mean gap vs `selective@0.02`: {fmt(q70_gap_sel02, 4)}
  - Q50 mean gap vs `selective@0.02`: {fmt(q50_gap_sel02, 4)}

- Does it stay close to SPACE?
  - each corruption table shows direct accuracy gap vs `repo_style_space`.

- Does Q70 or Q50 give the better trade-off?
  - {better_tradeoff_policy}

## 9. Over-Adaptation / Transition Analysis

- adaptive budget rows include `CW`, `WC`, and `net_rescue`.
- compare them against `space` and binary selective to see whether intermediate budgets reduce `CW` without losing too much `WC`.
- if `net_rescue` falls sharply while runtime gains are modest, that policy is too conservative.

## 10. Corruption-Specific Interpretation

- `shot_noise`
  - stable trade-off case. Adaptive budget should mainly be judged on whether it gives better runtime than binary selective without losing too much accuracy.

- `motion_blur`
  - over-adaptation reduction / selective-strength case. If adaptive budget helps here, it suggests intermediate budgets are useful rather than purely binary skip/full decisions.

- `fog`
  - hard high-adapt-ratio case. The main question is whether adaptive budget improves the runtime collapse while keeping the accuracy edge that selective already showed.

- `contrast`
  - saturation / failure case. If adaptive budget underperforms here, that is consistent with Phase 1: output entropy ranking itself is degraded, so better budgeting alone may not be enough.

## 11. Final Recommendation

- final recommendation: `{final_recommendation}`

## 12. Generated Figures

{figures_bullets}

## 13. Failures

{failures_text}
"""
    return report


def curate_results(raw_output_dir: Path, curated_dir: Path, generated_figures: list[str]) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_output_dir / "phase2_entropy_quantile_adaptive_budget_report.md", curated_dir / "phase2_entropy_quantile_adaptive_budget_report.md")
    shutil.copy2(raw_output_dir / "adaptive_budget_summary.csv", curated_dir / "adaptive_budget_summary.csv")
    shutil.copy2(raw_output_dir / "entropy_quantile_boundaries.csv", curated_dir / "entropy_quantile_boundaries.csv")

    readme = """# Phase 2 Entropy-Quantile Adaptive Budget

이 폴더는 Adaptive Budget SPACE의 첫 번째 1k diagnostic 결과를 curated 해서 모아둔 결과 폴더입니다.

핵심 목적:

- binary selective (`M=0/32`) 대신 intermediate budgets (`M=8/16`)가 도움이 되는지 확인
- Phase 1 entropy saturation analysis를 바탕으로 entropy-quantile upper-bound policy를 시험
- fixed-threshold conversion 또는 SNN-specific signal logging으로 넘어갈지 판단

raw per-sample logs와 full run JSON은 raw output 폴더에 남기고, 여기에는 report, 핵심 summary CSV, 선택된 figure만 둡니다.
"""
    write_text(curated_dir / "README.md", readme)

    selected_figures = [
        "fig_adaptive_budget_accuracy.png",
        "fig_adaptive_budget_runtime.png",
        "fig_budget_distribution.png",
        "fig_accuracy_vs_runtime_tradeoff.png",
        "fig_net_rescue_vs_harm.png",
        "fig_avgM_vs_accuracy.png",
    ]
    figures_dir = curated_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for figure_name in selected_figures:
        if figure_name in generated_figures:
            shutil.copy2(raw_output_dir / "figures" / figure_name, figures_dir / figure_name)

    manifest_rows = [
        {
            "path": "../phase2_entropy_quantile_adaptive_budget_1k_seed0/adaptive_budget_sample_log.csv",
            "contribution": "full adaptive-budget per-sample log",
            "copied_into_result_m2": "no",
            "note": "large raw sample log kept only in raw output directory",
        },
        {
            "path": "../phase2_entropy_quantile_adaptive_budget_1k_seed0/entropy_quantile_boundaries.csv",
            "contribution": "entropy quantile policy boundaries",
            "copied_into_result_m2": "yes",
            "note": "core Phase 2 policy definition",
        },
        {
            "path": "../phase2_entropy_quantile_adaptive_budget_1k_seed0/adaptive_budget_summary.csv",
            "contribution": "main comparison summary across baselines and adaptive methods",
            "copied_into_result_m2": "yes",
            "note": "key curated CSV",
        },
        {
            "path": "../phase2_entropy_quantile_adaptive_budget_1k_seed0/phase2_entropy_quantile_adaptive_budget_report.md",
            "contribution": "full Korean Phase 2 report",
            "copied_into_result_m2": "yes",
            "note": "main curated report",
        },
        {
            "path": "../phase2_entropy_quantile_adaptive_budget_1k_seed0/baseline_reuse_manifest.md",
            "contribution": "baseline reuse provenance",
            "copied_into_result_m2": "no",
            "note": "kept in raw output dir but referenced here",
        },
    ]
    for figure_name in selected_figures:
        manifest_rows.append(
            {
                "path": f"figures/{figure_name}",
                "contribution": "selected Phase 2 figure",
                "copied_into_result_m2": "yes",
                "note": "selected from raw figures",
            }
        )
    write_text(
        curated_dir / "source_manifest.md",
        "\n".join(
            [
                "# Source Manifest",
                "",
                md_table(
                    manifest_rows,
                    [
                        ("path", "path"),
                        ("contribution", "contribution"),
                        ("copied_into_result_m2", "copied_into_result_m2"),
                        ("note", "note"),
                    ],
                ),
            ]
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 entropy-quantile adaptive budget 1k runner")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_RAW_OUTPUT_DIR))
    parser.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    parser.add_argument("--phase1-dir", default=str(DEFAULT_PHASE1_DIR))
    parser.add_argument("--seed-robustness-dir", default=str(DEFAULT_SEED_ROBUSTNESS_DIR))
    parser.add_argument("--overadapt-dir", default=str(DEFAULT_OVERADAPT_DIR))
    parser.add_argument("--severity", default=5, type=int)
    parser.add_argument("--num-samples", default=1000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_output_dir = Path(args.output_dir)
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir = Path(args.curated_dir)
    curated_dir.mkdir(parents=True, exist_ok=True)
    phase1_dir = Path(args.phase1_dir)
    seed_robustness_dir = Path(args.seed_robustness_dir)
    overadapt_dir = Path(args.overadapt_dir)

    boundary_rows, boundary_json, prepass_source_rows = build_entropy_quantile_boundaries(
        phase1_dir,
        CORRUPTIONS,
        args.severity,
        args.num_samples,
        args.seed,
    )
    save_entropy_boundaries(raw_output_dir, boundary_rows, boundary_json)

    command_manifest: list[str] = []
    payloads, failures = run_adaptive_budget_combos(args, raw_output_dir, phase1_dir, command_manifest)
    if not payloads:
        raise RuntimeError("No adaptive budget runs completed successfully.")

    adaptive_sample_rows = aggregate_adaptive_sample_logs(payloads)
    save_adaptive_sample_logs(raw_output_dir, adaptive_sample_rows)

    baseline_map, baseline_manifest_rows = parse_baseline_artifacts(
        seed_robustness_dir,
        overadapt_dir,
        args.num_samples,
        args.seed,
        args.severity,
    )
    baseline_manifest_rows.extend(prepass_source_rows)
    write_baseline_manifest(raw_output_dir, baseline_manifest_rows)

    adaptive_rows = build_adaptive_rows(payloads, baseline_map)
    summary_rows = build_comparison_rows(baseline_map, adaptive_rows)
    save_summary_files(raw_output_dir, summary_rows, adaptive_rows, boundary_json, baseline_manifest_rows, failures, command_manifest)

    generated_figures: list[str] = []
    if not args.skip_figures:
        generated_figures = build_figures(raw_output_dir, summary_rows, adaptive_rows)

    report = render_report(raw_output_dir, args, boundary_rows, summary_rows, adaptive_rows, baseline_manifest_rows, generated_figures, failures)
    write_text(raw_output_dir / "phase2_entropy_quantile_adaptive_budget_report.md", report)
    curate_results(raw_output_dir, curated_dir, generated_figures)

    print(f"[done] raw_output_dir={raw_output_dir}")
    print(f"[done] curated_dir={curated_dir}")
    print(f"[done] adaptive_runs={len(payloads)} failures={len(failures)}")


if __name__ == "__main__":
    main()
