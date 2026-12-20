# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dataprocess import test_transform
from run_online_q50_refinement_repo_style_debug import (
    ONLINE_Q50_RANK_ENSEMBLE,
    RANK_ENSEMBLE_SOP_CAP_0P20,
    RANK_ENSEMBLE_SOP_CAP_0P30,
)
from run_phase2_entropy_quantile_adaptive_budget_1k import (
    fmt,
    load_json,
    md_table,
    save_json,
    write_csv,
    write_text,
)
from run_phase8_sop_variance_audit_1k import (
    ActivityHookRecorder,
    build_layer_proxy_weights,
    build_model as build_sop_model,
    load_cifar10c,
    log_sop_for_sample,
)
from run_temporal_adaptive_budget_repo_style_debug import DEFAULT_CHECKPOINT, set_seed


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = BASE_DIR.parents[2] / "data" / "CIFAR-10-C"
DEFAULT_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase10b_15corruption_sev5_10k_sopcap_seed0"
DEFAULT_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase10b_15corruption_sev5_10k_sopcap_seed0"
DEFAULT_PHASE10A_DIR = BASE_DIR / "experiment_logs" / "phase10a_15corruption_sev5_1k_sopcap_seed0"
DEFAULT_BASELINE_10K_DIR = BASE_DIR / "experiment_logs" / "confidence_aware_repo_style_10k_multicorruption_sev3_5_seed0"
DEFAULT_PHASE7D_DIR = BASE_DIR / "experiment_logs" / "phase7_online_q50_refinement" / "phase7d_online_q50_rank_aggregation_1k"
DEFAULT_PHASE8_DIR = BASE_DIR / "experiment_logs" / "phase8_sop_variance_audit_1k_seed0"
DEFAULT_PHASE9_DIR = BASE_DIR / "experiment_logs" / "phase9_sop_constrained_online_budget_1k_seed0"
DEFAULT_PHASE9D_DIR = BASE_DIR / "experiment_logs" / "phase9d_fog_sop_cap_sweep_1k_seed0"
DEFAULT_PHASE9E_DIR = BASE_DIR / "experiment_logs" / "phase9e_per_corruption_sop_cap_sensitivity_1k_seed0"
DEFAULT_OVERADAPT_DIR = BASE_DIR / "experiment_logs" / "overadaptation_analysis_1k_seed0"
DEFAULT_PYTHON_BIN = Path(r"C:\anaconda3\envs\snn\python.exe")

EXPECTED_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "fog",
    "frost",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]
FAMILY_MAP = {
    "gaussian_noise": "noise",
    "shot_noise": "noise",
    "impulse_noise": "noise",
    "defocus_blur": "blur",
    "glass_blur": "blur",
    "motion_blur": "blur",
    "zoom_blur": "blur",
    "snow": "weather",
    "fog": "weather",
    "frost": "weather",
    "brightness": "weather",
    "contrast": "digital",
    "elastic_transform": "digital",
    "pixelate": "digital",
    "jpeg_compression": "digital",
}
REPRESENTATIVE_REUSE: set[str] = set()
METHODS = [
    "repo_style_no_adapt",
    "repo_style_space",
    ONLINE_Q50_RANK_ENSEMBLE,
    RANK_ENSEMBLE_SOP_CAP_0P20,
    RANK_ENSEMBLE_SOP_CAP_0P30,
]
ONLINE_METHODS = [ONLINE_Q50_RANK_ENSEMBLE, RANK_ENSEMBLE_SOP_CAP_0P20, RANK_ENSEMBLE_SOP_CAP_0P30]
DISPLAY_NAME = {
    "repo_style_no_adapt": "No Adapt",
    "repo_style_space": "SPACE",
    ONLINE_Q50_RANK_ENSEMBLE: "Online Q50 Rank Ensemble",
    RANK_ENSEMBLE_SOP_CAP_0P20: "SOP-Cap Rank Ensemble @0.20",
    RANK_ENSEMBLE_SOP_CAP_0P30: "SOP-Cap Rank Ensemble @0.30",
}
METHOD_ORDER = {
    "repo_style_no_adapt": 0,
    "repo_style_space": 1,
    ONLINE_Q50_RANK_ENSEMBLE: 2,
    RANK_ENSEMBLE_SOP_CAP_0P20: 3,
    RANK_ENSEMBLE_SOP_CAP_0P30: 4,
}
TARGET_SOP_RATIOS = {
    "repo_style_no_adapt": None,
    "repo_style_space": None,
    ONLINE_Q50_RANK_ENSEMBLE: None,
    RANK_ENSEMBLE_SOP_CAP_0P20: 0.20,
    RANK_ENSEMBLE_SOP_CAP_0P30: 0.30,
}
METHOD_COLORS = {
    "repo_style_no_adapt": "#9e9e9e",
    "repo_style_space": "#1f77b4",
    ONLINE_Q50_RANK_ENSEMBLE: "#2ca02c",
    RANK_ENSEMBLE_SOP_CAP_0P20: "#d62728",
    RANK_ENSEMBLE_SOP_CAP_0P30: "#ff7f0e",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 10B 15-corruption 10k SOP-cap expansion")
    parser.add_argument("--python-bin", default=str(DEFAULT_PYTHON_BIN))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--phase10a-dir", default=str(DEFAULT_PHASE10A_DIR))
    parser.add_argument("--baseline-10k-dir", default=str(DEFAULT_BASELINE_10K_DIR))
    parser.add_argument("--phase7d-dir", default=str(DEFAULT_PHASE7D_DIR))
    parser.add_argument("--phase8-dir", default=str(DEFAULT_PHASE8_DIR))
    parser.add_argument("--phase9-dir", default=str(DEFAULT_PHASE9_DIR))
    parser.add_argument("--phase9d-dir", default=str(DEFAULT_PHASE9D_DIR))
    parser.add_argument("--phase9e-dir", default=str(DEFAULT_PHASE9E_DIR))
    parser.add_argument("--overadapt-dir", default=str(DEFAULT_OVERADAPT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=30)
    parser.add_argument("--warmup-min-samples", type=int, default=64)
    parser.add_argument("--warmup-thresholds", default="0.5807385772,1.2338459194,1.8426620960")
    parser.add_argument("--corruptions", nargs="*", default=EXPECTED_CORRUPTIONS)
    parser.add_argument("--execute-runs", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def as_bash_path(path_value: str | Path) -> str:
    return str(path_value).replace("\\", "/").replace("C:", "/c")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: Any) -> float | None:
    if value in (None, "", "N/A", "None", "nan"):
        return None
    return float(value)


def to_int(value: Any) -> int | None:
    if value in (None, "", "N/A", "None", "nan"):
        return None
    return int(float(value))


def to_bool(value: Any) -> bool | None:
    if value in (None, "", "N/A", "None", "nan"):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    return str(value).strip().lower() in {"1", "true", "yes"}


def safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def std_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    return statistics.pstdev(values)


def method_sort_key(method: str) -> int:
    return METHOD_ORDER.get(method, 99)


def display_method_name(method: str) -> str:
    return DISPLAY_NAME.get(method, method)


def merged_fieldnames(rows: list[dict[str, Any]], preferred: list[str]) -> list[str]:
    extras = sorted({key for row in rows for key in row.keys() if key not in preferred})
    return preferred + extras


def progress_paths(output_dir: Path) -> tuple[Path, Path]:
    return output_dir / "phase10b_progress.json", output_dir / "phase10b_progress.log"


def job_key(corruption: str, method: str) -> str:
    return f"{corruption}::{method}"


def all_job_keys(corruptions: list[str]) -> list[str]:
    return [job_key(corruption, method) for corruption in corruptions for method in METHODS]


def init_progress_state(corruptions: list[str]) -> dict[str, Any]:
    jobs = all_job_keys(corruptions)
    return {
        "total_jobs": len(jobs),
        "completed_jobs": 0,
        "executed_jobs": 0,
        "reused_jobs": 0,
        "failed_jobs": 0,
        "skipped_jobs": 0,
        "percent_complete": 0.0,
        "current_corruption": None,
        "current_method": None,
        "running_job": None,
        "completed_job_keys": [],
        "failed_job_keys": [],
        "skipped_job_keys": [],
        "pending_job_keys": jobs,
        "last_updated_time": None,
    }


def refresh_progress_state(progress: dict[str, Any], corruptions: list[str]) -> None:
    all_keys = all_job_keys(corruptions)
    completed = list(dict.fromkeys(str(key) for key in progress.get("completed_job_keys", [])))
    failed = list(dict.fromkeys(str(key) for key in progress.get("failed_job_keys", [])))
    skipped = list(dict.fromkeys(str(key) for key in progress.get("skipped_job_keys", [])))
    completed_set = set(completed)
    failed_set = set(failed)
    skipped_set = set(skipped)
    progress["completed_job_keys"] = completed
    progress["failed_job_keys"] = failed
    progress["skipped_job_keys"] = skipped
    progress["completed_jobs"] = len(completed)
    progress["failed_jobs"] = len(failed)
    progress["skipped_jobs"] = len(skipped)
    progress["pending_job_keys"] = [
        key for key in all_keys if key not in completed_set and key not in failed_set and key not in skipped_set
    ]
    done = len(completed_set) + len(failed_set)
    progress["total_jobs"] = len(all_keys)
    progress["percent_complete"] = (100.0 * done / len(all_keys)) if all_keys else 100.0
    progress["last_updated_time"] = time.strftime("%Y-%m-%d %H:%M:%S")


def write_progress_files(progress: dict[str, Any], output_dir: Path, corruptions: list[str], log_message: str | None = None) -> None:
    progress_json, progress_log = progress_paths(output_dir)
    refresh_progress_state(progress, corruptions)
    save_json(progress_json, progress)
    if log_message:
        with open(progress_log, "a", encoding="utf-8") as f:
            f.write(f"[{progress['last_updated_time']}] {log_message}\n")


def set_running_job(progress: dict[str, Any], output_dir: Path, corruptions: list[str], corruption: str | None, method: str | None, note: str | None = None) -> None:
    progress["current_corruption"] = corruption
    progress["current_method"] = method
    progress["running_job"] = {"corruption": corruption, "method": method} if corruption and method else None
    write_progress_files(progress, output_dir, corruptions, note)


def mark_job_status(
    progress: dict[str, Any],
    output_dir: Path,
    corruptions: list[str],
    corruption: str,
    method: str,
    status: str,
    note: str,
) -> None:
    key = job_key(corruption, method)
    if status in {"executed", "reused"}:
        if key not in progress["completed_job_keys"]:
            progress["completed_job_keys"].append(key)
        if status == "executed":
            progress["executed_jobs"] = int(progress.get("executed_jobs", 0)) + 1
        else:
            progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1
    elif status == "failed":
        if key not in progress["failed_job_keys"]:
            progress["failed_job_keys"].append(key)
    elif status == "skipped":
        if key not in progress["skipped_job_keys"]:
            progress["skipped_job_keys"].append(key)
    progress["current_corruption"] = corruption
    progress["current_method"] = method
    progress["running_job"] = None
    write_progress_files(progress, output_dir, corruptions, note)


def transition_label_local(correct_before: bool | None, correct_after: bool | None) -> str | None:
    if correct_before is None or correct_after is None:
        return None
    if correct_before and correct_after:
        return "CC"
    if correct_before and not correct_after:
        return "CW"
    if (not correct_before) and correct_after:
        return "WC"
    return "WW"


def standard_record(
    *,
    method: str,
    corruption: str,
    severity: int,
    seed: int,
    sample_index: int,
    label: int | None,
    base_m: int,
    final_m: int,
    pred_before: int | None,
    correct_before: bool | None,
    entropy_before: float | None,
    max_probability_before: float | None,
    margin_before: float | None,
    pred_after: int | None,
    correct_after: bool | None,
    entropy_after: float | None,
    max_probability_after: float | None,
    margin_after: float | None,
    transition: str | None,
    gate_time_sec: float | None,
    adapt_time_sec: float | None,
    total_time_sec: float | None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "method": method,
        "method_display": display_method_name(method),
        "corruption": corruption,
        "family": FAMILY_MAP.get(corruption, corruption),
        "severity": severity,
        "seed": seed,
        "sample_index": sample_index,
        "label": label,
        "base_M": base_m,
        "final_M": final_m,
        "assigned_M": final_m,
        "pred_before": pred_before,
        "correct_before": correct_before,
        "entropy_before": entropy_before,
        "max_probability_before": max_probability_before,
        "margin_before": margin_before,
        "pred_after": pred_after,
        "correct_after": correct_after,
        "entropy_after": entropy_after,
        "max_probability_after": max_probability_after,
        "margin_after": margin_after,
        "transition": transition,
        "gate_time_sec": gate_time_sec,
        "adapt_time_sec": adapt_time_sec,
        "total_time_sec": total_time_sec,
    }
    if extras:
        row.update(extras)
    return row


def detect_corruption_mapping(data_root: Path, corruptions: list[str]) -> tuple[dict[str, str], list[str]]:
    actual_keys = {path.stem for path in data_root.glob("*.npy") if path.stem != "labels"}
    mapping: dict[str, str] = {}
    extras = sorted(actual_keys.difference(corruptions))
    for corruption in corruptions:
        if corruption not in actual_keys:
            raise KeyError(f"Expected CIFAR-10-C corruption key not found: {corruption}")
        mapping[corruption] = corruption
    return mapping, extras


def load_phase10a_prefix_rows(phase10a_dir: Path, severity: int, seed: int, num_samples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sop_path = phase10a_dir / "phase10a_sop_proxy_sample_log.csv"
    if not sop_path.exists():
        return rows
    for row in read_csv_rows(sop_path):
        if (
            row["corruption"] in EXPECTED_CORRUPTIONS
            and int(row["severity"]) == severity
            and int(row["seed"]) == seed
            and int(row["sample_index"]) < num_samples
        ):
            converted: dict[str, Any] = {}
            for key, value in row.items():
                if value in ("", "None", "nan"):
                    converted[key] = None
                else:
                    try:
                        if key in {"corruption", "family", "sop_proxy_type", "transition"}:
                            raise ValueError
                        converted[key] = float(value)
                        if converted[key].is_integer():
                            converted[key] = int(converted[key])
                    except ValueError:
                        converted[key] = value
            rows.append(converted)
    rows.sort(key=lambda row: (EXPECTED_CORRUPTIONS.index(str(row["corruption"])), int(row["sample_index"])))
    return rows


def compute_sop_rows_for_corruptions(
    args: argparse.Namespace,
    corruptions: list[str],
    start_index_by_corruption: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    if not corruptions:
        return []
    start_index_by_corruption = start_index_by_corruption or {}
    model = build_sop_model(args.checkpoint)
    fanout_weights, _proxy_notes = build_layer_proxy_weights(model)
    recorder = ActivityHookRecorder(model, args.timesteps, fanout_weights)
    generated_rows: list[dict[str, Any]] = []
    try:
        for corruption in corruptions:
            start_index = int(start_index_by_corruption.get(corruption, 0))
            images_np, labels = load_cifar10c(args.data_root, corruption, args.severity)
            images_np = images_np[start_index : args.num_samples]
            labels = labels[start_index : args.num_samples]
            start_time = time.perf_counter()
            for offset, (img_np, label) in enumerate(zip(images_np, labels)):
                sample_index = start_index + offset
                img_tensor = test_transform(Image.fromarray(img_np)).unsqueeze(0)
                sample_start = time.perf_counter()
                signal_row = log_sop_for_sample(model, recorder, img_tensor, int(label), args.timesteps)
                total_time_sec = time.perf_counter() - sample_start
                generated_rows.append(
                    {
                        "sample_index": int(sample_index),
                        "corruption": corruption,
                        "family": FAMILY_MAP[corruption],
                        "severity": int(args.severity),
                        "seed": int(args.seed),
                        "label": int(label),
                        "predicted_class": int(signal_row["predicted_class"]),
                        "correct": int(signal_row["correct"]),
                        "total_time_sec": float(total_time_sec),
                        **signal_row,
                    }
                )
                if (sample_index + 1) % 100 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
            print(
                f"phase10b sop proxy logged {corruption} severity {args.severity}: {len(labels)} samples in {time.perf_counter() - start_time:.2f}s"
            )
            torch.cuda.empty_cache()
            gc.collect()
    finally:
        recorder.remove()
        del model
        torch.cuda.empty_cache()
        gc.collect()
    generated_rows.sort(key=lambda row: (EXPECTED_CORRUPTIONS.index(str(row["corruption"])), int(row["sample_index"])))
    return generated_rows


def prepare_combined_sop_rows(
    args: argparse.Namespace,
    output_dir: Path,
    corruptions: list[str],
    reuse_rows: list[dict[str, Any]],
    progress: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], Path, dict[str, int]]:
    combined_path = output_dir / "phase10b_sop_proxy_sample_log.csv"
    rows_by_key: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    status = {"executed": 0, "reused": 0, "pending": 0}

    for row in load_phase10a_prefix_rows(Path(args.phase10a_dir), args.severity, args.seed, min(args.num_samples, 1000)):
        key = (str(row["corruption"]), int(row["severity"]), int(row["seed"]), int(row["sample_index"]))
        rows_by_key[key] = row

    if combined_path.exists() and not args.force:
        for row in read_csv_rows(combined_path):
            if (
                int(row["severity"]) == args.severity
                and int(row["seed"]) == args.seed
                and int(row["sample_index"]) < args.num_samples
                and row["corruption"] in corruptions
            ):
                key = (str(row["corruption"]), int(row["severity"]), int(row["seed"]), int(row["sample_index"]))
                rows_by_key[key] = dict(row)

    available_counts: dict[str, int] = {}
    missing_corruptions: list[str] = []
    for corruption in corruptions:
        count = sum(
            1
            for key in rows_by_key
            if key[0] == corruption and key[1] == args.severity and key[2] == args.seed and key[3] < args.num_samples
        )
        available_counts[corruption] = count
        if count < args.num_samples:
            missing_corruptions.append(corruption)

    for corruption in corruptions:
        available_count = available_counts[corruption]
        if available_count >= args.num_samples:
            reuse_rows.append(
                {
                    "component": "sop_proxy_and_no_adapt",
                    "corruption": corruption,
                    "method": "repo_style_no_adapt",
                    "status": "reused",
                    "source_path": str(combined_path.resolve()),
                    "note": "Reused existing full-10k Phase 10B SOP/no-adapt rows.",
                }
            )
            status["reused"] += 1
            if progress is not None:
                mark_job_status(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    "repo_style_no_adapt",
                    "reused",
                    f"reused no-adapt/SOP proxy rows for {corruption} ({args.num_samples} samples)",
                )
        elif args.execute_runs:
            if progress is not None:
                set_running_job(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    "repo_style_no_adapt",
                    f"computing SOP/no-adapt rows for {corruption} from sample {available_count} to {args.num_samples - 1}",
                )
            computed_rows = compute_sop_rows_for_corruptions(args, [corruption], {corruption: available_count})
            for row in computed_rows:
                key = (str(row["corruption"]), int(row["severity"]), int(row["seed"]), int(row["sample_index"]))
                rows_by_key[key] = row
            reuse_rows.append(
                {
                    "component": "sop_proxy_and_no_adapt",
                    "corruption": corruption,
                    "method": "repo_style_no_adapt",
                    "status": "executed",
                    "source_path": str(combined_path.resolve()),
                    "note": (
                        "Computed missing full-10k Phase 10B SOP/no-adapt rows with Phase 8 proxy definition."
                        if available_count == 0
                        else f"Extended Phase 10A/Phase 10B SOP/no-adapt rows from {available_count} to {args.num_samples} samples."
                    ),
                }
            )
            status["executed"] += 1
            if progress is not None:
                mark_job_status(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    "repo_style_no_adapt",
                    "executed",
                    f"completed SOP/no-adapt rows for {corruption} ({args.num_samples} samples)",
                )
        else:
            reuse_rows.append(
                {
                    "component": "sop_proxy_and_no_adapt",
                    "corruption": corruption,
                    "method": "repo_style_no_adapt",
                    "status": "planned_execution",
                    "source_path": str((Path(args.phase10a_dir) / "phase10a_sop_proxy_sample_log.csv").resolve()),
                    "note": (
                        f"Full-10k SOP/no-adapt rows missing ({available_count}/{args.num_samples} available). "
                        "Will compute remaining rows during Phase 10B execution."
                    ),
                }
            )
            status["pending"] += 1

    combined_rows = [
        row
        for row in rows_by_key.values()
        if str(row["corruption"]) in corruptions
        and int(row["severity"]) == args.severity
        and int(row["seed"]) == args.seed
        and int(row["sample_index"]) < args.num_samples
    ]
    combined_rows.sort(key=lambda row: (EXPECTED_CORRUPTIONS.index(str(row["corruption"])), int(row["sample_index"])))
    if combined_rows:
        fieldnames = merged_fieldnames(
            combined_rows,
            [
                "sample_index",
                "corruption",
                "family",
                "severity",
                "seed",
                "label",
                "predicted_class",
                "correct",
                "entropy",
                "entropy_norm",
                "max_probability",
                "margin",
                "sop_proxy_total",
                "sop_proxy_type",
                "total_spike_count",
                "spike_activity_mean",
                "spike_activity_std",
                "spike_sparsity_ratio",
                "active_unit_ratio",
                "layer1_sop_proxy",
                "layer1_spike_count",
                "layer1_sparsity_ratio",
                "layer1_spike_activity_mean",
                "middle_layer_sop_proxy",
                "middle_layer_spike_count",
                "middle_layer_sparsity_ratio",
                "middle_layer_spike_activity_mean",
                "last_layer_sop_proxy",
                "last_layer_spike_count",
                "last_layer_sparsity_ratio",
                "last_layer_spike_activity_mean",
                "spike_activity_temporal_mean",
                "spike_activity_temporal_std",
                "early_spike_ratio",
                "late_spike_ratio",
                "temporal_pred_flip_rate",
                "temporal_entropy_std",
                "temporal_margin_std",
                "transition",
                "pred_before",
                "pred_after",
                "correct_before",
                "correct_after",
                "total_time_sec",
            ],
        )
        write_csv(combined_path, combined_rows, fieldnames)
        save_json(output_dir / "phase10b_sop_proxy_sample_log.json", combined_rows)
    return combined_rows, combined_path, status


def build_sop_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        lookup[(str(row["corruption"]), int(row["sample_index"]))] = {
            "sop_proxy_total": float(row["sop_proxy_total"]),
            "temporal_pred_flip_rate": to_float(row.get("temporal_pred_flip_rate")),
            "entropy": float(row["entropy"]),
            "max_probability": to_float(row.get("max_probability")),
            "margin": to_float(row.get("margin")),
            "predicted_class": to_int(row.get("predicted_class")),
            "correct": to_bool(row.get("correct")),
            "label": to_int(row.get("label")),
            "total_time_sec": to_float(row.get("total_time_sec")),
        }
    return lookup


def attach_sop(records: list[dict[str, Any]], sop_lookup: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    attached: list[dict[str, Any]] = []
    for record in records:
        key = (str(record["corruption"]), int(record["sample_index"]))
        if key not in sop_lookup:
            continue
        new_record = dict(record)
        sop_row = sop_lookup[key]
        if new_record.get("sop_proxy_total") is None:
            new_record["sop_proxy_total"] = float(sop_row["sop_proxy_total"])
        new_record["estimated_adaptation_sop"] = float(new_record["final_M"]) * float(new_record["sop_proxy_total"])
        if new_record.get("temporal_pred_flip_rate") is None:
            new_record["temporal_pred_flip_rate"] = sop_row.get("temporal_pred_flip_rate")
        attached.append(new_record)
    return attached


def load_no_adapt_records(sop_rows: list[dict[str, Any]], corruption: str, severity: int, seed: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in sop_rows:
        if str(row["corruption"]) != corruption:
            continue
        predicted_class = to_int(row.get("predicted_class"))
        correct = to_bool(row.get("correct"))
        entropy = to_float(row.get("entropy"))
        max_probability = to_float(row.get("max_probability"))
        margin = to_float(row.get("margin"))
        records.append(
            standard_record(
                method="repo_style_no_adapt",
                corruption=corruption,
                severity=severity,
                seed=seed,
                sample_index=int(row["sample_index"]),
                label=to_int(row.get("label")),
                base_m=0,
                final_m=0,
                pred_before=predicted_class,
                correct_before=correct,
                entropy_before=entropy,
                max_probability_before=max_probability,
                margin_before=margin,
                pred_after=predicted_class,
                correct_after=correct,
                entropy_after=entropy,
                max_probability_after=max_probability,
                margin_after=margin,
                transition=transition_label_local(correct, correct) or ("CC" if correct else "WW"),
                gate_time_sec=to_float(row.get("total_time_sec")),
                adapt_time_sec=0.0,
                total_time_sec=to_float(row.get("total_time_sec")),
            )
        )
    return records


def load_overadapt_space_records(overadapt_dir: Path, corruption: str, severity: int, seed: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in read_csv_rows(overadapt_dir / "overadaptation_sample_log.csv"):
        if (
            row["corruption"] != corruption
            or int(row["severity"]) != severity
            or int(row["seed"]) != seed
            or row["method"] != "repo_style_space"
        ):
            continue
        records.append(
            standard_record(
                method="repo_style_space",
                corruption=corruption,
                severity=severity,
                seed=seed,
                sample_index=int(row["sample_index"]),
                label=to_int(row.get("label")),
                base_m=32,
                final_m=32,
                pred_before=to_int(row.get("pred_before")),
                correct_before=to_bool(row.get("correct_before")),
                entropy_before=to_float(row.get("entropy_before")),
                max_probability_before=to_float(row.get("max_prob_before")),
                margin_before=to_float(row.get("margin_before")),
                pred_after=to_int(row.get("pred_after")),
                correct_after=to_bool(row.get("correct_after")),
                entropy_after=to_float(row.get("entropy_after")),
                max_probability_after=to_float(row.get("max_prob_after")),
                margin_after=to_float(row.get("margin_after")),
                transition=row.get("transition"),
                gate_time_sec=to_float(row.get("gate_time_sec")),
                adapt_time_sec=to_float(row.get("adapt_time_sec")),
                total_time_sec=to_float(row.get("total_time_sec")),
                extras={
                    "adapted_or_skipped": row.get("adapted_or_skipped"),
                    "gate_decision": row.get("gate_decision"),
                },
            )
        )
    return records


def load_phase10b_space_sample_log_records(
    path: Path,
    corruption: str,
    severity: int,
    seed: int,
    sop_lookup: dict[tuple[str, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in read_csv_rows(path):
        sample_index = int(row["sample_index"])
        sop_row = sop_lookup[(corruption, sample_index)]
        pred_before = to_int(sop_row.get("predicted_class"))
        correct_before = to_bool(sop_row.get("correct"))
        pred_after = to_int(row.get("pred_after"))
        correct_after = to_bool(row.get("correct_after"))
        records.append(
            standard_record(
                method="repo_style_space",
                corruption=corruption,
                severity=severity,
                seed=seed,
                sample_index=sample_index,
                label=to_int(row.get("label")) or to_int(sop_row.get("label")),
                base_m=32,
                final_m=32,
                pred_before=pred_before,
                correct_before=correct_before,
                entropy_before=to_float(sop_row.get("entropy")),
                max_probability_before=to_float(sop_row.get("max_probability")),
                margin_before=to_float(sop_row.get("margin")),
                pred_after=pred_after,
                correct_after=correct_after,
                entropy_after=None,
                max_probability_after=None,
                margin_after=None,
                transition=transition_label_local(correct_before, correct_after),
                gate_time_sec=to_float(row.get("gate_time_sec")),
                adapt_time_sec=to_float(row.get("adapt_time_sec")),
                total_time_sec=to_float(row.get("total_time_sec")),
                extras={"loss_train": to_float(row.get("loss_train"))},
            )
        )
    return records


def load_json_run_records_local(path: Path, method_name: str, corruption: str, severity: int, seed: int) -> list[dict[str, Any]]:
    payload = load_json(path)
    records: list[dict[str, Any]] = []
    for row in payload.get("records", []):
        if int(row["severity"]) != severity or int(row["seed"]) != seed or row["corruption"] != corruption:
            continue
        sample_index = int(row.get("original_sample_index", row["sample_index"]))
        records.append(
            standard_record(
                method=method_name,
                corruption=corruption,
                severity=severity,
                seed=seed,
                sample_index=sample_index,
                label=to_int(row.get("label")),
                base_m=to_int(row.get("base_M")) or 0,
                final_m=to_int(row.get("final_M")) or 0,
                pred_before=to_int(row.get("pred_before")),
                correct_before=to_bool(row.get("correct_before")),
                entropy_before=to_float(row.get("entropy_before")),
                max_probability_before=to_float(row.get("max_probability_before")),
                margin_before=to_float(row.get("margin_before")),
                pred_after=to_int(row.get("pred_after")),
                correct_after=to_bool(row.get("correct_after")),
                entropy_after=to_float(row.get("entropy_after")),
                max_probability_after=to_float(row.get("max_probability_after")),
                margin_after=to_float(row.get("margin_after")),
                transition=row.get("transition"),
                gate_time_sec=to_float(row.get("gate_time_sec")),
                adapt_time_sec=to_float(row.get("adapt_time_sec")),
                total_time_sec=to_float(row.get("total_time_sec")),
                extras={
                    "rank128": to_float(row.get("rank128")),
                    "rank256": to_float(row.get("rank256")),
                    "rankcum": to_float(row.get("rankcum")),
                    "rank_ensemble": to_float(row.get("rank_ensemble")),
                    "was_capped": to_bool(row.get("was_capped")),
                    "cap_steps": to_int(row.get("cap_steps")),
                    "budget_pressure": to_float(row.get("budget_pressure")),
                    "projected_base_cost": to_float(row.get("projected_base_cost")),
                    "final_cost": to_float(row.get("final_cost")),
                    "cumulative_allowed_sop": to_float(row.get("cumulative_allowed_sop")),
                    "cumulative_spent_sop_before": to_float(row.get("cumulative_spent_sop_before")),
                    "cumulative_spent_sop_after": to_float(row.get("cumulative_spent_sop_after")),
                    "target_sop_ratio": to_float(row.get("target_sop_ratio")),
                    "sop_proxy_total": to_float(row.get("sop_proxy_total")),
                    "estimated_adaptation_sop": to_float(row.get("estimated_adaptation_sop")),
                },
            )
        )
    return records


def compute_method_summary(
    records: list[dict[str, Any]],
    *,
    method: str,
    corruption: str,
    full_space_total_sop: float,
) -> dict[str, Any]:
    num_samples = len(records)
    sop_values = [float(record["sop_proxy_total"]) for record in records if record.get("sop_proxy_total") is not None]
    estimated_sop_values = [float(record["estimated_adaptation_sop"]) for record in records if record.get("estimated_adaptation_sop") is not None]
    final_ms = [int(record["final_M"]) for record in records]
    base_ms = [int(record.get("base_M", record["final_M"])) for record in records]
    total_times = [float(record["total_time_sec"]) for record in records if record.get("total_time_sec") is not None]
    gate_times = [float(record["gate_time_sec"]) for record in records if record.get("gate_time_sec") is not None]
    adapt_times = [float(record["adapt_time_sec"]) for record in records if record.get("adapt_time_sec") is not None]
    correct_afters = [1 if bool(record["correct_after"]) else 0 for record in records if record.get("correct_after") is not None]
    transitions = [str(record["transition"]) for record in records if record.get("transition")]
    counts = {key: transitions.count(key) for key in ["CC", "CW", "WC", "WW"]}
    budget_counts = {m: final_ms.count(m) for m in [0, 8, 16, 32]}
    base_counts = {m: base_ms.count(m) for m in [0, 8, 16, 32]}
    pressure_values = [float(record["budget_pressure"]) for record in records if record.get("budget_pressure") is not None]
    cap_steps_values = [float(record["cap_steps"]) for record in records if record.get("cap_steps") is not None]
    cap_count = sum(1 for record in records if bool(record.get("was_capped", False)))
    normalized_sop = safe_div(sum(estimated_sop_values), full_space_total_sop) if estimated_sop_values else None
    row = {
        "method": method,
        "method_display": display_method_name(method),
        "corruption": corruption,
        "family": FAMILY_MAP.get(corruption, corruption),
        "num_samples": num_samples,
        "accuracy": mean_or_none(correct_afters),
        "avg_M": mean_or_none([float(v) for v in final_ms]),
        "adapt_ratio": safe_div(sum(1 for value in final_ms if value > 0), num_samples),
        "avg_time_per_sample": mean_or_none(total_times),
        "avg_gate_time": mean_or_none(gate_times),
        "avg_adapt_time": mean_or_none(adapt_times),
        "avg_sop_proxy_total": mean_or_none(sop_values),
        "avg_estimated_adaptation_sop": mean_or_none(estimated_sop_values),
        "total_estimated_adaptation_sop": sum(estimated_sop_values) if estimated_sop_values else None,
        "normalized_sop_vs_space": normalized_sop,
        "sop_reduction_vs_space": None if normalized_sop is None else 1.0 - normalized_sop,
        "M0_count": budget_counts[0],
        "M8_count": budget_counts[8],
        "M16_count": budget_counts[16],
        "M32_count": budget_counts[32],
        "M0_ratio": safe_div(budget_counts[0], num_samples),
        "M8_ratio": safe_div(budget_counts[8], num_samples),
        "M16_ratio": safe_div(budget_counts[16], num_samples),
        "M32_ratio": safe_div(budget_counts[32], num_samples),
        "base_M0_count": base_counts[0],
        "base_M8_count": base_counts[8],
        "base_M16_count": base_counts[16],
        "base_M32_count": base_counts[32],
        "CC": counts["CC"],
        "CW": counts["CW"],
        "WC": counts["WC"],
        "WW": counts["WW"],
        "harmed_count": counts["CW"],
        "rescued_count": counts["WC"],
        "net_rescue": counts["WC"] - counts["CW"],
        "cap_count": cap_count,
        "cap_ratio_observed": safe_div(cap_count, num_samples),
        "cap_steps_mean": mean_or_none(cap_steps_values),
        "budget_pressure_mean": mean_or_none(pressure_values),
        "budget_pressure_final": pressure_values[-1] if pressure_values else None,
        "target_sop_ratio": records[0].get("target_sop_ratio") if records else None,
        "achieved_sop_ratio": normalized_sop,
    }
    return row


def build_helper_command(
    args: argparse.Namespace,
    helper_path: Path,
    corruption: str,
    method: str,
    sop_csv_path: Path,
    output_json: Path,
    output_sample_log: Path,
) -> list[str]:
    return [
        str(Path(args.python_bin)),
        str(helper_path),
        "--data-root",
        str(Path(args.data_root)),
        "--corruption",
        corruption,
        "--severity",
        str(args.severity),
        "--num-samples",
        str(args.num_samples),
        "--seed",
        str(args.seed),
        "--method-name",
        method,
        "--stream-order",
        "original",
        "--warmup-min-samples",
        str(args.warmup_min_samples),
        "--warmup-thresholds",
        args.warmup_thresholds,
        "--sop-log-csv",
        str(sop_csv_path),
        "--output-json",
        str(output_json),
        "--output-sample-log",
        str(output_sample_log),
    ]


def build_space_command(
    args: argparse.Namespace,
    helper_path: Path,
    corruption: str,
    output_json: Path,
    output_sample_log: Path,
) -> list[str]:
    return [
        str(Path(args.python_bin)),
        str(helper_path),
        "--data-root",
        str(Path(args.data_root)),
        "--corruption",
        corruption,
        "--severity",
        str(args.severity),
        "--num-samples",
        str(args.num_samples),
        "--seed",
        str(args.seed),
        "--mode",
        "repo_style",
        "--output-json",
        str(output_json),
        "--output-sample-log",
        str(output_sample_log),
    ]


def run_missing_space_methods(
    args: argparse.Namespace,
    output_dir: Path,
    corruptions: list[str],
    reuse_rows: list[dict[str, Any]],
    progress: dict[str, Any] | None = None,
) -> dict[str, int]:
    helper_path = BASE_DIR / "run_space_repo_style_debug.py"
    runs_dir = output_dir / "space_runs"
    sample_logs_dir = output_dir / "space_sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_logs_dir.mkdir(parents=True, exist_ok=True)
    status = {"executed": 0, "reused": 0, "skipped": 0, "failures": 0}

    for corruption in corruptions:
        output_json = runs_dir / f"{corruption}_sev{args.severity}_full{args.num_samples}_seed{args.seed}_repo_style_space.json"
        output_sample_log = sample_logs_dir / f"{corruption}_repo_style_space.csv"
        baseline_json = Path(args.baseline_10k_dir) / f"{corruption}_sev{args.severity}_full{args.num_samples}_seed{args.seed}_repo_style_space.json"
        if output_json.exists() and output_sample_log.exists() and not args.force:
            status["reused"] += 1
            reuse_rows.append(
                {
                    "component": "repo_style_space",
                    "corruption": corruption,
                    "method": "repo_style_space",
                    "status": "reused",
                    "source_path": str(output_json.resolve()),
                    "note": "Reused existing Phase 10B SPACE run.",
                }
            )
            if progress is not None:
                mark_job_status(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    "repo_style_space",
                    "reused",
                    f"reused Phase 10B SPACE sample log for {corruption}",
                )
            continue
        if not args.execute_runs:
            status["skipped"] += 1
            reuse_rows.append(
                {
                    "component": "repo_style_space",
                    "corruption": corruption,
                    "method": "repo_style_space",
                    "status": "planned_execution",
                    "source_path": str(baseline_json.resolve()) if baseline_json.exists() else str(output_json.resolve()),
                    "note": (
                        "Existing full-10k SPACE summary artifact found, but Phase 10B still needs a sample-level SPACE log for transition/SOP accounting."
                        if baseline_json.exists()
                        else "No reusable full-10k SPACE sample log found. Phase 10B will run SPACE helper for this corruption."
                    ),
                }
            )
            continue
        if progress is not None:
            set_running_job(progress, output_dir, corruptions, corruption, "repo_style_space", f"running SPACE helper for {corruption}")
        cmd = build_space_command(args, helper_path, corruption, output_json, output_sample_log)
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            status["failures"] += 1
            if progress is not None:
                mark_job_status(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    "repo_style_space",
                    "failed",
                    f"SPACE helper failed for {corruption}",
                )
            raise RuntimeError(f"Phase 10B SPACE run failed: {' '.join(cmd)}")
        status["executed"] += 1
        reuse_rows.append(
            {
                "component": "repo_style_space",
                "corruption": corruption,
                "method": "repo_style_space",
                "status": "executed",
                "source_path": str(output_json.resolve()),
                "note": "New Phase 10B SPACE run with sample-level log.",
            }
        )
        if progress is not None:
            mark_job_status(
                progress,
                output_dir,
                corruptions,
                corruption,
                "repo_style_space",
                "executed",
                f"completed SPACE helper run for {corruption}",
            )
    return status


def run_online_methods(
    args: argparse.Namespace,
    output_dir: Path,
    corruptions: list[str],
    sop_csv_path: Path,
    reuse_rows: list[dict[str, Any]],
    progress: dict[str, Any] | None = None,
) -> dict[str, int]:
    helper_path = BASE_DIR / "run_online_q50_refinement_repo_style_debug.py"
    runs_dir = output_dir / "runs"
    sample_logs_dir = output_dir / "sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_logs_dir.mkdir(parents=True, exist_ok=True)
    status = {"executed": 0, "reused": 0, "skipped": 0, "failures": 0}

    for corruption in corruptions:
        for method in ONLINE_METHODS:
            output_json = runs_dir / f"{corruption}_{method}_seed{args.seed}_original.json"
            output_sample_log = sample_logs_dir / f"{corruption}_{method}.csv"
            if output_json.exists() and output_sample_log.exists() and not args.force:
                status["reused"] += 1
                reuse_rows.append(
                    {
                        "component": "online_q50_or_sopcap",
                        "corruption": corruption,
                        "method": method,
                        "status": "reused",
                        "source_path": str(output_json.resolve()),
                        "note": "Reused existing Phase 10B online/SOP-cap run.",
                    }
                )
                if progress is not None:
                    mark_job_status(
                        progress,
                        output_dir,
                        corruptions,
                        corruption,
                        method,
                        "reused",
                        f"reused Phase 10B {method} run for {corruption}",
                    )
                continue
            if not args.execute_runs:
                status["skipped"] += 1
                reuse_rows.append(
                    {
                        "component": "online_q50_or_sopcap",
                        "corruption": corruption,
                        "method": method,
                        "status": "planned_execution",
                        "source_path": str(output_json.resolve()),
                        "note": "No compatible full-10k online/SOP-cap artifact detected. Phase 10B will execute this job.",
                    }
                )
                continue
            if progress is not None:
                set_running_job(progress, output_dir, corruptions, corruption, method, f"running {method} for {corruption}")
            cmd = build_helper_command(args, helper_path, corruption, method, sop_csv_path, output_json, output_sample_log)
            completed = subprocess.run(cmd, check=False)
            if completed.returncode != 0:
                status["failures"] += 1
                if progress is not None:
                    mark_job_status(
                        progress,
                        output_dir,
                        corruptions,
                        corruption,
                        method,
                        "failed",
                        f"{method} failed for {corruption}",
                    )
                raise RuntimeError(f"Phase 10B helper run failed: {' '.join(cmd)}")
            status["executed"] += 1
            reuse_rows.append(
                {
                    "component": "online_q50_or_sopcap",
                    "corruption": corruption,
                    "method": method,
                    "status": "executed",
                    "source_path": str(output_json.resolve()),
                    "note": "New Phase 10B online/SOP-cap run.",
                }
            )
            if progress is not None:
                mark_job_status(
                    progress,
                    output_dir,
                    corruptions,
                    corruption,
                    method,
                    "executed",
                    f"completed {method} for {corruption}",
                )
    return status


def build_records_map(
    args: argparse.Namespace,
    output_dir: Path,
    corruptions: list[str],
    sop_rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[str, float]]:
    sop_lookup = build_sop_lookup(sop_rows)
    full_space_total_by_corruption: dict[str, float] = defaultdict(float)
    for row in sop_rows:
        full_space_total_by_corruption[str(row["corruption"])] += 32.0 * float(row["sop_proxy_total"])

    records_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for corruption in corruptions:
        noadapt_records = load_no_adapt_records(sop_rows, corruption, args.severity, args.seed)
        records_map[(corruption, "repo_style_no_adapt")] = attach_sop(noadapt_records, sop_lookup)

        space_records = load_phase10b_space_sample_log_records(
            output_dir / "space_sample_logs" / f"{corruption}_repo_style_space.csv",
            corruption,
            args.severity,
            args.seed,
            sop_lookup,
        )
        records_map[(corruption, "repo_style_space")] = attach_sop(space_records, sop_lookup)

        rank_path = output_dir / "runs" / f"{corruption}_{ONLINE_Q50_RANK_ENSEMBLE}_seed{args.seed}_original.json"
        rank_records = attach_sop(
            load_json_run_records_local(rank_path, ONLINE_Q50_RANK_ENSEMBLE, corruption, args.severity, args.seed),
            sop_lookup,
        )
        records_map[(corruption, ONLINE_Q50_RANK_ENSEMBLE)] = rank_records

        cap20_path = output_dir / "runs" / f"{corruption}_{RANK_ENSEMBLE_SOP_CAP_0P20}_seed{args.seed}_original.json"
        cap20_records = attach_sop(
            load_json_run_records_local(cap20_path, RANK_ENSEMBLE_SOP_CAP_0P20, corruption, args.severity, args.seed),
            sop_lookup,
        )
        records_map[(corruption, RANK_ENSEMBLE_SOP_CAP_0P20)] = cap20_records

        cap30_path = output_dir / "runs" / f"{corruption}_{RANK_ENSEMBLE_SOP_CAP_0P30}_seed{args.seed}_original.json"
        cap30_records = attach_sop(
            load_json_run_records_local(cap30_path, RANK_ENSEMBLE_SOP_CAP_0P30, corruption, args.severity, args.seed),
            sop_lookup,
        )
        records_map[(corruption, RANK_ENSEMBLE_SOP_CAP_0P30)] = cap30_records

    return records_map, dict(full_space_total_by_corruption)


def summarize_all(
    records_map: dict[tuple[str, str], list[dict[str, Any]]],
    full_space_total_by_corruption: dict[str, float],
    corruptions: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []

    for corruption in corruptions:
        for method in METHODS:
            records = records_map[(corruption, method)]
            sample_records.extend(records)
            summary = compute_method_summary(
                records,
                method=method,
                corruption=corruption,
                full_space_total_sop=full_space_total_by_corruption[corruption],
            )
            counts: dict[tuple[int, int], int] = defaultdict(int)
            base_totals: dict[int, int] = defaultdict(int)
            for record in records:
                base_m = int(record.get("base_M", record["final_M"]))
                final_m = int(record["final_M"])
                counts[(base_m, final_m)] += 1
                base_totals[base_m] += 1
            for base_m in [0, 8, 16, 32]:
                for final_m in [0, 8, 16, 32]:
                    count = counts[(base_m, final_m)]
                    transition_rows.append(
                        {
                            "corruption": corruption,
                            "family": FAMILY_MAP[corruption],
                            "method": method,
                            "method_display": display_method_name(method),
                            "target_sop_ratio": TARGET_SOP_RATIOS[method],
                            "base_M": base_m,
                            "final_M": final_m,
                            "count": count,
                            "ratio_of_all": count / len(records),
                            "ratio_within_base_M": safe_div(count, base_totals[base_m]),
                        }
                    )
            summary_rows.append(summary)

    summary_map = {(row["corruption"], row["method"]): row for row in summary_rows}
    for corruption in corruptions:
        space_row = summary_map[(corruption, "repo_style_space")]
        noadapt_row = summary_map[(corruption, "repo_style_no_adapt")]
        rank_row = summary_map[(corruption, ONLINE_Q50_RANK_ENSEMBLE)]
        for method in METHODS:
            row = summary_map[(corruption, method)]
            row["accuracy_gap_vs_SPACE"] = (
                row["accuracy"] - space_row["accuracy"] if row.get("accuracy") is not None and space_row.get("accuracy") is not None else None
            )
            row["accuracy_gap_vs_NoAdapt"] = (
                row["accuracy"] - noadapt_row["accuracy"]
                if row.get("accuracy") is not None and noadapt_row.get("accuracy") is not None
                else None
            )
            row["normalized_sop_gap_vs_SPACE"] = (
                row["normalized_sop_vs_space"] - 1.0 if row.get("normalized_sop_vs_space") is not None else None
            )
            row["runtime_reduction_vs_SPACE"] = (
                1.0 - (row["avg_time_per_sample"] / space_row["avg_time_per_sample"])
                if row.get("avg_time_per_sample") is not None and space_row.get("avg_time_per_sample") not in (None, 0)
                else None
            )
            row["avg_M_reduction_vs_SPACE"] = (
                1.0 - (row["avg_M"] / space_row["avg_M"])
                if row.get("avg_M") is not None and space_row.get("avg_M") not in (None, 0)
                else None
            )
            row["accuracy_gap_vs_rank_ensemble"] = (
                row["accuracy"] - rank_row["accuracy"]
                if row.get("accuracy") is not None and rank_row.get("accuracy") is not None
                else None
            )
            row["net_rescue_gap_vs_rank_ensemble"] = row["net_rescue"] - rank_row["net_rescue"]
            row["WC_drop_vs_rank_ensemble"] = rank_row["WC"] - row["WC"]
            row["CW_drop_vs_rank_ensemble"] = rank_row["CW"] - row["CW"]
            row["method_display"] = display_method_name(str(row["method"]))
            row["target_sop_ratio_defined"] = TARGET_SOP_RATIOS[str(row["method"])]

    summary_rows.sort(key=lambda row: (corruptions.index(str(row["corruption"])), method_sort_key(str(row["method"]))))
    sample_records.sort(key=lambda row: (corruptions.index(str(row["corruption"])), method_sort_key(str(row["method"])), int(row["sample_index"])))
    transition_rows.sort(key=lambda row: (corruptions.index(str(row["corruption"])), method_sort_key(str(row["method"])), int(row["base_M"]), int(row["final_M"])))
    return summary_rows, sample_records, transition_rows


def build_per_corruption_table(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    acc_best_by_corruption: dict[str, float] = {}
    adaptive_lowest_sop_by_corruption: dict[str, float] = {}
    for corruption in sorted({str(row["corruption"]) for row in summary_rows}, key=EXPECTED_CORRUPTIONS.index):
        scoped = [row for row in summary_rows if row["corruption"] == corruption]
        acc_best_by_corruption[corruption] = max(row["accuracy"] for row in scoped if row.get("accuracy") is not None)
        adaptive = [row for row in scoped if row["method"] not in {"repo_style_no_adapt", "repo_style_space"} and row.get("normalized_sop_vs_space") is not None]
        adaptive_lowest_sop_by_corruption[corruption] = min(row["normalized_sop_vs_space"] for row in adaptive)
    for row in summary_rows:
        rows.append(
            {
                "corruption": row["corruption"],
                "family": row["family"],
                "method": row["method"],
                "method_display": row["method_display"],
                "accuracy": row["accuracy"],
                "accuracy_gap_vs_SPACE": row["accuracy_gap_vs_SPACE"],
                "avg_M": row["avg_M"],
                "normalized_sop_vs_space": row["normalized_sop_vs_space"],
                "sop_reduction_vs_space": row["sop_reduction_vs_space"],
                "avg_time_per_sample": row["avg_time_per_sample"],
                "net_rescue": row["net_rescue"],
                "best_accuracy_flag": bool(row.get("accuracy") == acc_best_by_corruption[row["corruption"]]),
                "lowest_sop_flag": bool(
                    row["method"] not in {"repo_style_no_adapt", "repo_style_space"}
                    and row.get("normalized_sop_vs_space") == adaptive_lowest_sop_by_corruption[row["corruption"]]
                ),
            }
        )
    return rows


def build_group_summary(summary_rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(str(row[group_key]), str(row["method"]))].append(row)

    output: list[dict[str, Any]] = []
    group_order = sorted({str(row[group_key]) for row in summary_rows}, key=(lambda x: ["noise", "blur", "weather", "digital", "overall"].index(x) if x in ["noise", "blur", "weather", "digital", "overall"] else x))
    for group_value in group_order:
        for method in METHODS:
            scoped = grouped.get((group_value, method), [])
            if not scoped:
                continue
            output.append(
                {
                    group_key: group_value,
                    "method": method,
                    "method_display": display_method_name(method),
                    "num_corruptions": len(scoped),
                    "mean_accuracy": mean_or_none([row["accuracy"] for row in scoped if row.get("accuracy") is not None]),
                    "std_accuracy": std_or_none([row["accuracy"] for row in scoped if row.get("accuracy") is not None]),
                    "mean_accuracy_gap_vs_SPACE": mean_or_none([row["accuracy_gap_vs_SPACE"] for row in scoped if row.get("accuracy_gap_vs_SPACE") is not None]),
                    "mean_normalized_sop_vs_space": mean_or_none([row["normalized_sop_vs_space"] for row in scoped if row.get("normalized_sop_vs_space") is not None]),
                    "std_normalized_sop_vs_space": std_or_none([row["normalized_sop_vs_space"] for row in scoped if row.get("normalized_sop_vs_space") is not None]),
                    "mean_sop_reduction_vs_space": mean_or_none([row["sop_reduction_vs_space"] for row in scoped if row.get("sop_reduction_vs_space") is not None]),
                    "mean_avg_M": mean_or_none([row["avg_M"] for row in scoped if row.get("avg_M") is not None]),
                    "mean_runtime": mean_or_none([row["avg_time_per_sample"] for row in scoped if row.get("avg_time_per_sample") is not None]),
                    "mean_net_rescue": mean_or_none([float(row["net_rescue"]) for row in scoped]),
                    "num_ge_space": sum(1 for row in scoped if row.get("accuracy_gap_vs_SPACE") is not None and row["accuracy_gap_vs_SPACE"] >= 0.0),
                    "num_lt_space": sum(1 for row in scoped if row.get("accuracy_gap_vs_SPACE") is not None and row["accuracy_gap_vs_SPACE"] < 0.0),
                }
            )
    output.sort(key=lambda row: (group_order.index(str(row[group_key])), method_sort_key(str(row["method"]))))
    return output


def build_overall_summary(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded_rows = [dict(row, overall="overall") for row in summary_rows]
    return build_group_summary(expanded_rows, "overall")


def build_space_comparison_summary(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary_rows:
        rows.append(
            {
                "corruption": row["corruption"],
                "family": row["family"],
                "method": row["method"],
                "method_display": row["method_display"],
                "accuracy": row["accuracy"],
                "space_accuracy": row["accuracy"] - row["accuracy_gap_vs_SPACE"] if row.get("accuracy_gap_vs_SPACE") is not None else None,
                "noadapt_accuracy": row["accuracy"] - row["accuracy_gap_vs_NoAdapt"] if row.get("accuracy_gap_vs_NoAdapt") is not None else None,
                "accuracy_gap_vs_SPACE": row["accuracy_gap_vs_SPACE"],
                "accuracy_gap_vs_NoAdapt": row["accuracy_gap_vs_NoAdapt"],
                "normalized_sop_vs_space": row["normalized_sop_vs_space"],
                "sop_reduction_vs_space": row["sop_reduction_vs_space"],
                "runtime_reduction_vs_SPACE": row["runtime_reduction_vs_SPACE"],
                "avg_M": row["avg_M"],
                "avg_M_reduction_vs_SPACE": row["avg_M_reduction_vs_SPACE"],
                "net_rescue": row["net_rescue"],
            }
        )
    return rows


def build_sop_summary(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary_rows:
        rows.append(
            {
                "corruption": row["corruption"],
                "family": row["family"],
                "method": row["method"],
                "method_display": row["method_display"],
                "target_sop_ratio": row["target_sop_ratio_defined"],
                "achieved_sop_ratio": row["achieved_sop_ratio"],
                "normalized_sop_vs_space": row["normalized_sop_vs_space"],
                "sop_reduction_vs_space": row["sop_reduction_vs_space"],
                "avg_estimated_adaptation_sop": row["avg_estimated_adaptation_sop"],
                "total_estimated_adaptation_sop": row["total_estimated_adaptation_sop"],
                "budget_pressure_mean": row["budget_pressure_mean"],
                "budget_pressure_final": row["budget_pressure_final"],
                "cap_count": row["cap_count"],
                "cap_ratio_observed": row["cap_ratio_observed"],
                "cap_steps_mean": row["cap_steps_mean"],
            }
        )
    return rows


def generate_figures(
    output_dir: Path,
    per_table_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    transition_rows: list[dict[str, Any]],
    corruptions: list[str],
) -> list[Path]:
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def save(name: str) -> None:
        path = figures_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        paths.append(path)

    x = np.arange(len(corruptions))
    width = 0.15

    plt.figure(figsize=(16, 5))
    for idx, method in enumerate(METHODS):
        rows = [next(row for row in per_table_rows if row["corruption"] == corruption and row["method"] == method) for corruption in corruptions]
        plt.bar(x + (idx - 2) * width, [row["accuracy"] for row in rows], width=width, label=display_method_name(method), color=METHOD_COLORS[method])
    plt.xticks(x, corruptions, rotation=45, ha="right")
    plt.ylabel("accuracy")
    plt.title("Phase 10B accuracy by corruption")
    plt.legend(ncol=3, fontsize=8)
    save("fig_phase10b_accuracy_by_corruption.png")

    plt.figure(figsize=(16, 5))
    for idx, method in enumerate(METHODS):
        rows = [next(row for row in per_table_rows if row["corruption"] == corruption and row["method"] == method) for corruption in corruptions]
        plt.bar(
            x + (idx - 2) * width,
            [row["normalized_sop_vs_space"] for row in rows],
            width=width,
            label=display_method_name(method),
            color=METHOD_COLORS[method],
        )
    plt.xticks(x, corruptions, rotation=45, ha="right")
    plt.ylabel("normalized SOP vs SPACE")
    plt.title("Phase 10B normalized SOP by corruption")
    plt.legend(ncol=3, fontsize=8)
    save("fig_phase10b_normalized_sop_by_corruption.png")

    plt.figure(figsize=(8, 5))
    for method in METHODS:
        rows = [row for row in per_table_rows if row["method"] == method]
        plt.scatter(
            [row["normalized_sop_vs_space"] for row in rows],
            [row["accuracy"] for row in rows],
            label=display_method_name(method),
            color=METHOD_COLORS[method],
            alpha=0.8,
        )
    plt.xlabel("normalized SOP vs SPACE")
    plt.ylabel("accuracy")
    plt.title("Phase 10B accuracy-SOP trade-off")
    plt.legend(fontsize=8)
    save("fig_phase10b_accuracy_sop_tradeoff.png")

    families = [family for family in ["noise", "blur", "weather", "digital"] if any(row["family"] == family for row in family_rows)]
    x_family = np.arange(len(families))
    plt.figure(figsize=(12, 5))
    if families:
        for idx, method in enumerate(METHODS):
            rows = [next(row for row in family_rows if row["family"] == family and row["method"] == method) for family in families]
            plt.bar(x_family + (idx - 2) * width, [row["mean_accuracy"] for row in rows], width=width, label=display_method_name(method), color=METHOD_COLORS[method])
        plt.xticks(x_family, families)
        plt.ylabel("mean accuracy")
        plt.title("Phase 10B family accuracy")
        plt.legend(ncol=3, fontsize=8)
    else:
        plt.text(0.5, 0.5, "No family summary rows available", ha="center", va="center")
        plt.xticks([])
        plt.yticks([])
    save("fig_phase10b_family_accuracy.png")

    plt.figure(figsize=(12, 5))
    if families:
        for idx, method in enumerate(METHODS):
            rows = [next(row for row in family_rows if row["family"] == family and row["method"] == method) for family in families]
            plt.bar(
                x_family + (idx - 2) * width,
                [row["mean_sop_reduction_vs_space"] for row in rows],
                width=width,
                label=display_method_name(method),
                color=METHOD_COLORS[method],
            )
        plt.xticks(x_family, families)
        plt.ylabel("mean SOP reduction vs SPACE")
        plt.title("Phase 10B family SOP reduction")
        plt.legend(ncol=3, fontsize=8)
    else:
        plt.text(0.5, 0.5, "No family summary rows available", ha="center", va="center")
        plt.xticks([])
        plt.yticks([])
    save("fig_phase10b_family_sop_reduction.png")

    compare_methods = [method for method in METHODS if method != "repo_style_space"]
    plt.figure(figsize=(16, 5))
    width_gap = 0.18
    for idx, method in enumerate(compare_methods):
        rows = [next(row for row in per_table_rows if row["corruption"] == corruption and row["method"] == method) for corruption in corruptions]
        plt.bar(
            x + (idx - 1.5) * width_gap,
            [row["accuracy_gap_vs_SPACE"] for row in rows],
            width=width_gap,
            label=display_method_name(method),
            color=METHOD_COLORS[method],
        )
    plt.axhline(0.0, color="black", linewidth=1.0)
    plt.xticks(x, corruptions, rotation=45, ha="right")
    plt.ylabel("accuracy gap vs SPACE")
    plt.title("Phase 10B accuracy gap vs SPACE by corruption")
    plt.legend(ncol=2, fontsize=8)
    save("fig_phase10b_space_gap_by_corruption.png")

    cap20_fail_rows = [
        row
        for row in per_table_rows
        if row["method"] == RANK_ENSEMBLE_SOP_CAP_0P20 and row.get("accuracy_gap_vs_SPACE") is not None and row["accuracy_gap_vs_SPACE"] < 0.0
    ]
    plt.figure(figsize=(12, 4))
    if cap20_fail_rows:
        idxs = np.arange(len(cap20_fail_rows))
        gap_vs_rank = [
            next(r for r in per_table_rows if r["corruption"] == row["corruption"] and r["method"] == RANK_ENSEMBLE_SOP_CAP_0P20)["accuracy"]
            - next(r for r in per_table_rows if r["corruption"] == row["corruption"] and r["method"] == ONLINE_Q50_RANK_ENSEMBLE)["accuracy"]
            for row in cap20_fail_rows
        ]
        plt.bar(idxs - 0.15, [row["accuracy_gap_vs_SPACE"] for row in cap20_fail_rows], width=0.3, label="gap vs SPACE", color="#d62728")
        plt.bar(idxs + 0.15, gap_vs_rank, width=0.3, label="gap vs Rank Ensemble", color="#9467bd")
        plt.xticks(idxs, [row["corruption"] for row in cap20_fail_rows], rotation=45, ha="right")
        plt.axhline(0.0, color="black", linewidth=1.0)
        plt.legend(fontsize=8)
    else:
        plt.text(0.5, 0.5, "No cap_0p20 failure cases found", ha="center", va="center")
        plt.xticks([])
        plt.yticks([])
    plt.ylabel("accuracy gap")
    plt.title("Phase 10B cap_0p20 failure cases")
    save("fig_phase10b_sopcap20_failure_cases.png")

    weather_corruptions = [corruption for corruption in ["snow", "fog", "frost", "brightness"] if corruption in corruptions]
    x_weather = np.arange(len(weather_corruptions))
    plt.figure(figsize=(10, 4))
    if weather_corruptions:
        cap20_rows = [next(row for row in per_table_rows if row["corruption"] == corruption and row["method"] == RANK_ENSEMBLE_SOP_CAP_0P20) for corruption in weather_corruptions]
        cap30_rows = [next(row for row in per_table_rows if row["corruption"] == corruption and row["method"] == RANK_ENSEMBLE_SOP_CAP_0P30) for corruption in weather_corruptions]
        plt.plot(x_weather, [row["accuracy"] for row in cap20_rows], marker="o", label=display_method_name(RANK_ENSEMBLE_SOP_CAP_0P20), color=METHOD_COLORS[RANK_ENSEMBLE_SOP_CAP_0P20])
        plt.plot(x_weather, [row["accuracy"] for row in cap30_rows], marker="o", label=display_method_name(RANK_ENSEMBLE_SOP_CAP_0P30), color=METHOD_COLORS[RANK_ENSEMBLE_SOP_CAP_0P30])
        plt.xticks(x_weather, weather_corruptions, rotation=45, ha="right")
        plt.ylabel("accuracy")
        plt.title("Phase 10B weather sensitivity")
        plt.legend()
    else:
        plt.text(0.5, 0.5, "No weather corruptions in this run", ha="center", va="center")
        plt.xticks([])
        plt.yticks([])
    save("fig_phase10b_weather_sensitivity.png")

    cap_methods = [RANK_ENSEMBLE_SOP_CAP_0P20, RANK_ENSEMBLE_SOP_CAP_0P30]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, method in zip(axes, cap_methods):
        matrix = np.zeros((4, 4), dtype=np.float64)
        for row in transition_rows:
            if row["method"] != method:
                continue
            i = [0, 8, 16, 32].index(int(row["base_M"]))
            j = [0, 8, 16, 32].index(int(row["final_M"]))
            matrix[i, j] += float(row["count"])
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_title(display_method_name(method))
        ax.set_xticks(range(4), ["0", "8", "16", "32"])
        ax.set_yticks(range(4), ["0", "8", "16", "32"])
        ax.set_xlabel("final_M")
        ax.set_ylabel("base_M")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
    save("fig_phase10b_base_to_final_M_transition_summary.png")

    return paths


def build_reuse_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    rows_sorted = sorted(rows, key=lambda row: (str(row["component"]), EXPECTED_CORRUPTIONS.index(str(row["corruption"])), method_sort_key(str(row["method"]))))
    text = "\n".join(
        [
            "# Phase 10B Reuse Manifest",
            "",
            md_table(
                rows_sorted,
                [
                    ("component", "component"),
                    ("corruption", "corruption"),
                    ("method", "method"),
                    ("status", "status"),
                    ("source_path", "source_path"),
                    ("note", "note"),
                ],
            ),
        ]
    )
    write_text(path, text)


def build_report(
    output_dir: Path,
    corruption_mapping: dict[str, str],
    extra_repo_keys: list[str],
    per_table_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
) -> str:
    present_corruptions = sorted({str(row["corruption"]) for row in per_table_rows}, key=EXPECTED_CORRUPTIONS.index)
    summary_map = {(row["corruption"], row["method"]): row for row in per_table_rows}
    cap20_fail_space = [row["corruption"] for row in per_table_rows if row["method"] == RANK_ENSEMBLE_SOP_CAP_0P20 and row.get("accuracy_gap_vs_SPACE") is not None and row["accuracy_gap_vs_SPACE"] < 0.0]
    cap20_fail_rank = [
        row["corruption"]
        for row in per_table_rows
        if row["method"] == RANK_ENSEMBLE_SOP_CAP_0P20
        and (
            row["accuracy"]
            - summary_map[(row["corruption"], ONLINE_Q50_RANK_ENSEMBLE)]["accuracy"]
        )
        < 0.0
    ]
    cap30_helps = [
        corruption
        for corruption in present_corruptions
        if summary_map[(corruption, RANK_ENSEMBLE_SOP_CAP_0P30)]["accuracy"] > summary_map[(corruption, RANK_ENSEMBLE_SOP_CAP_0P20)]["accuracy"]
    ]
    weather_corruptions = [corruption for corruption in ["snow", "fog", "frost", "brightness"] if corruption in present_corruptions]
    overall_cap20 = next(row for row in overall_rows if row["method"] == RANK_ENSEMBLE_SOP_CAP_0P20)
    overall_cap30 = next(row for row in overall_rows if row["method"] == RANK_ENSEMBLE_SOP_CAP_0P30)
    overall_rank = next(row for row in overall_rows if row["method"] == ONLINE_Q50_RANK_ENSEMBLE)

    lines = [
        "# Phase 10B 15-Corruption Severity-5 Full-10k SOP-Cap Expansion Report",
        "",
        "## Protocol",
        "",
        "- Dataset: CIFAR-10-C",
        "- Track: r11",
        "- Severity: 5",
        "- Samples: full 10000 per corruption",
        "- Seed: 0",
        "- Stream order: original",
        "- Warm-up: 64 prior samples with fixed conservative thresholds",
        "- Repo-style semantics unchanged",
        "",
        "## Corruption Key Mapping",
        "",
        md_table(
            [{"expected_key": key, "repo_valid_key_used": corruption_mapping[key]} for key in present_corruptions],
            [("expected_key", "expected key"), ("repo_valid_key_used", "repo-valid key used")],
        ),
        "",
        f"- Additional repo-valid CIFAR-10-C keys not used in Phase 10B: `{', '.join(extra_repo_keys) if extra_repo_keys else 'N/A'}`",
        "",
        "## Method Definitions",
        "",
        "- No Adapt: `M=0` for every sample.",
        "- SPACE: `M=32` for every sample.",
        "- Online Q50 Rank Ensemble: online entropy-rank budgets from rank128/rank256/rankcum.",
        "- SOP-Cap @0.20 / @0.30: Rank Ensemble base budget with running SOP budget cap.",
        "",
        "### SOP-Constrained Formulation",
        "",
        "We view SNN TTA as online budgeted adaptation with sample-wise budgets:",
        "",
        "- `M_t in {0, 8, 16, 32}`",
        "",
        "under an estimated spike-operation constraint:",
        "",
        "- `(1/T) * sum_t M_t * SOP(x_t) <= B`",
        "",
        "where:",
        "",
        "- `B = target_ratio * (1/T) * sum_t 32 * SOP(x_t)`",
        "",
        "SPACE corresponds to `M_t = 32` for all samples and normalized SOP = 1.0.",
        "",
        "The SOP proxy reused in this phase is `spike_count_x_downstream_fanout_proxy`.",
        "",
        "## Execution / Reuse Section",
        "",
        "- Phase 10A first-1000 SOP proxy rows can be reused as a prefix when Phase 10B extends to the full 10000 samples.",
        "- Existing repo-style full-10k baseline summaries can be reused when compatible, but Phase 10B still records sample-level outputs needed for unified SOP/transition accounting.",
        "- Online Q50 Rank Ensemble and SOP-cap runs are executed only when a compatible full-10k Phase 10B artifact is missing.",
        "- The detailed job-level reuse/execution plan is recorded in `phase10b_reuse_manifest.md`.",
        "",
        "## Per-Corruption Table",
        "",
        md_table(
            [
                {
                    "corruption": row["corruption"],
                    "family": row["family"],
                    "method": row["method_display"],
                    "accuracy": fmt(row["accuracy"], 4),
                    "gap_vs_space": fmt(row["accuracy_gap_vs_SPACE"], 4),
                    "avg_M": fmt(row["avg_M"], 3),
                    "norm_sop": fmt(row["normalized_sop_vs_space"], 4),
                    "sop_reduction": fmt(None if row["sop_reduction_vs_space"] is None else 100.0 * row["sop_reduction_vs_space"], 1),
                    "runtime": fmt(row["avg_time_per_sample"], 4),
                    "net_rescue": row["net_rescue"],
                }
                for row in per_table_rows
            ],
            [
                ("corruption", "corruption"),
                ("family", "family"),
                ("method", "method"),
                ("accuracy", "accuracy"),
                ("gap_vs_space", "accuracy gap vs SPACE"),
                ("avg_M", "avg_M"),
                ("norm_sop", "normalized SOP"),
                ("sop_reduction", "SOP reduction vs SPACE (%)"),
                ("runtime", "runtime"),
                ("net_rescue", "net_rescue"),
            ],
        ),
        "",
        "## Family Summary",
        "",
        md_table(
            [
                {
                    "family": row["family"],
                    "method": row["method_display"],
                    "mean_acc": fmt(row["mean_accuracy"], 4),
                    "mean_gap": fmt(row["mean_accuracy_gap_vs_SPACE"], 4),
                    "mean_norm_sop": fmt(row["mean_normalized_sop_vs_space"], 4),
                    "mean_sop_red": fmt(None if row["mean_sop_reduction_vs_space"] is None else 100.0 * row["mean_sop_reduction_vs_space"], 1),
                    "mean_avg_M": fmt(row["mean_avg_M"], 3),
                    "mean_runtime": fmt(row["mean_runtime"], 4),
                    "mean_net_rescue": fmt(row["mean_net_rescue"], 3),
                    ">=SPACE": row["num_ge_space"],
                    "<SPACE": row["num_lt_space"],
                }
                for row in family_rows
            ],
            [
                ("family", "family"),
                ("method", "method"),
                ("mean_acc", "mean accuracy"),
                ("mean_gap", "mean accuracy gap vs SPACE"),
                ("mean_norm_sop", "mean normalized SOP"),
                ("mean_sop_red", "mean SOP reduction vs SPACE (%)"),
                ("mean_avg_M", "mean avg_M"),
                ("mean_runtime", "mean runtime"),
                ("mean_net_rescue", "mean net_rescue"),
                (">=SPACE", "num >= SPACE"),
                ("<SPACE", "num < SPACE"),
            ],
        ),
        "",
        "## Overall Summary",
        "",
        md_table(
            [
                {
                    "method": row["method_display"],
                    "mean_acc": fmt(row["mean_accuracy"], 4),
                    "std_acc": fmt(row["std_accuracy"], 4),
                    "mean_gap": fmt(row["mean_accuracy_gap_vs_SPACE"], 4),
                    "mean_norm_sop": fmt(row["mean_normalized_sop_vs_space"], 4),
                    "mean_sop_red": fmt(None if row["mean_sop_reduction_vs_space"] is None else 100.0 * row["mean_sop_reduction_vs_space"], 1),
                    "mean_avg_M": fmt(row["mean_avg_M"], 3),
                    "mean_runtime": fmt(row["mean_runtime"], 4),
                    "mean_net_rescue": fmt(row["mean_net_rescue"], 3),
                    ">=SPACE": row["num_ge_space"],
                    "<SPACE": row["num_lt_space"],
                }
                for row in overall_rows
            ],
            [
                ("method", "method"),
                ("mean_acc", "mean accuracy"),
                ("std_acc", "std accuracy"),
                ("mean_gap", "mean accuracy gap vs SPACE"),
                ("mean_norm_sop", "mean normalized SOP"),
                ("mean_sop_red", "mean SOP reduction vs SPACE (%)"),
                ("mean_avg_M", "mean avg_M"),
                ("mean_runtime", "mean runtime"),
                ("mean_net_rescue", "mean net_rescue"),
                (">=SPACE", "num >= SPACE"),
                ("<SPACE", "num < SPACE"),
            ],
        ),
        "",
        "## Failure-Case Analysis",
        "",
        f"- Corruptions where SOP-Cap @0.20 underperforms SPACE: `{', '.join(cap20_fail_space) if cap20_fail_space else 'none'}`",
        f"- Corruptions where SOP-Cap @0.20 underperforms Online Q50 Rank Ensemble: `{', '.join(cap20_fail_rank) if cap20_fail_rank else 'none'}`",
        f"- Corruptions where SOP-Cap @0.30 improves over @0.20: `{', '.join(cap30_helps) if cap30_helps else 'none'}`",
        f"- Weather corruptions evaluated for cap sensitivity: `{', '.join(weather_corruptions)}`",
        "",
        "## Notes For Paper Writing",
        "",
        f"- Overall mean accuracy gap vs SPACE for SOP-Cap @0.20: `{fmt(overall_cap20['mean_accuracy_gap_vs_SPACE'], 4)}`",
        f"- Overall mean normalized SOP for SOP-Cap @0.20: `{fmt(overall_cap20['mean_normalized_sop_vs_space'], 4)}`",
        f"- Overall mean SOP reduction vs SPACE for SOP-Cap @0.20: `{fmt(100.0 * overall_cap20['mean_sop_reduction_vs_space'], 1)}%`",
        f"- Overall mean accuracy gap vs SPACE for SOP-Cap @0.30: `{fmt(overall_cap30['mean_accuracy_gap_vs_SPACE'], 4)}`",
        f"- Overall mean normalized SOP for SOP-Cap @0.30: `{fmt(overall_cap30['mean_normalized_sop_vs_space'], 4)}`",
        f"- Online Q50 Rank Ensemble overall mean normalized SOP: `{fmt(overall_rank['mean_normalized_sop_vs_space'], 4)}`",
        "- Weather-family sensitivity can be compared directly in `fig_phase10b_weather_sensitivity.png`.",
        "",
        "## Result Summary For Human Review",
        "",
        f"- SOP-Cap @0.20 mean accuracy gap vs SPACE over 15 corruptions: `{fmt(overall_cap20['mean_accuracy_gap_vs_SPACE'], 4)}`",
        f"- SOP-Cap @0.20 mean normalized SOP vs SPACE over 15 corruptions: `{fmt(overall_cap20['mean_normalized_sop_vs_space'], 4)}`",
        f"- SOP-Cap @0.20 matches/exceeds SPACE on `{overall_cap20['num_ge_space']}` / `{overall_cap20['num_corruptions']}` corruptions.",
        f"- SOP-Cap @0.30 mean accuracy gap vs SPACE over 15 corruptions: `{fmt(overall_cap30['mean_accuracy_gap_vs_SPACE'], 4)}`",
        f"- SOP-Cap @0.30 helps over @0.20 on: `{', '.join(cap30_helps) if cap30_helps else 'none'}`",
        "- Per-corruption failures and family-level differences remain visible and are not hidden in the average summary.",
    ]
    text = "\n".join(lines).rstrip() + "\n"
    write_text(output_dir / "phase10b_15corruption_10k_report.md", text)
    return text


def write_outputs(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    per_table_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    space_comparison_rows: list[dict[str, Any]],
    sop_rows_summary: list[dict[str, Any]],
    transition_rows: list[dict[str, Any]],
    sample_records: list[dict[str, Any]],
) -> None:
    write_csv(
        output_dir / "phase10b_run_summary.csv",
        summary_rows,
        merged_fieldnames(
            summary_rows,
            [
                "corruption",
                "family",
                "method",
                "method_display",
                "num_samples",
                "accuracy",
                "accuracy_gap_vs_SPACE",
                "accuracy_gap_vs_NoAdapt",
                "accuracy_gap_vs_rank_ensemble",
                "avg_time_per_sample",
                "avg_gate_time",
                "avg_adapt_time",
                "avg_M",
                "adapt_ratio",
                "normalized_sop_vs_space",
                "sop_reduction_vs_space",
                "avg_estimated_adaptation_sop",
                "total_estimated_adaptation_sop",
                "target_sop_ratio",
                "achieved_sop_ratio",
                "budget_pressure_mean",
                "budget_pressure_final",
                "cap_count",
                "cap_ratio_observed",
                "cap_steps_mean",
                "M0_count",
                "M8_count",
                "M16_count",
                "M32_count",
                "base_M0_count",
                "base_M8_count",
                "base_M16_count",
                "base_M32_count",
                "CC",
                "CW",
                "WC",
                "WW",
                "harmed_count",
                "rescued_count",
                "net_rescue",
                "net_rescue_gap_vs_rank_ensemble",
                "WC_drop_vs_rank_ensemble",
                "CW_drop_vs_rank_ensemble",
                "runtime_reduction_vs_SPACE",
                "avg_M_reduction_vs_SPACE",
                "normalized_sop_gap_vs_SPACE",
            ],
        ),
    )
    save_json(output_dir / "phase10b_run_summary.json", {"rows": summary_rows})
    write_csv(output_dir / "phase10b_per_corruption_table.csv", per_table_rows, list(per_table_rows[0].keys()))
    write_csv(output_dir / "phase10b_family_summary.csv", family_rows, list(family_rows[0].keys()))
    write_csv(output_dir / "phase10b_overall_summary.csv", overall_rows, list(overall_rows[0].keys()))
    write_csv(output_dir / "phase10b_space_comparison_summary.csv", space_comparison_rows, list(space_comparison_rows[0].keys()))
    write_csv(output_dir / "phase10b_sop_summary.csv", sop_rows_summary, list(sop_rows_summary[0].keys()))
    write_csv(output_dir / "phase10b_base_to_final_transition.csv", transition_rows, list(transition_rows[0].keys()))
    write_csv(output_dir / "phase10b_sample_log.csv", sample_records, merged_fieldnames(sample_records, list(sample_records[0].keys())))


def write_command_files(args: argparse.Namespace, output_dir: Path, script_path: Path) -> dict[str, Path]:
    command_md_path = output_dir / "commands_phase10b_15corruption_10k_sopcap.md"
    shell_script_path = output_dir / "run_phase10b_15corruption_10k_sopcap.sh"
    progress_script_path = output_dir / "check_phase10b_progress.sh"
    smoke_output = output_dir.parent / "phase10b_15corruption_10k_sopcap_smoke"
    smoke_curated = output_dir.parent / "result_m2" / "phase10b_15corruption_10k_sopcap_smoke"

    bash_python = as_bash_path(args.python_bin)
    bash_script = as_bash_path(script_path)
    bash_data_root = as_bash_path(args.data_root)
    bash_phase10a = as_bash_path(args.phase10a_dir)
    bash_baseline10k = as_bash_path(args.baseline_10k_dir)
    bash_phase7d = as_bash_path(args.phase7d_dir)
    bash_phase8 = as_bash_path(args.phase8_dir)
    bash_phase9 = as_bash_path(args.phase9_dir)
    bash_phase9d = as_bash_path(args.phase9d_dir)
    bash_phase9e = as_bash_path(args.phase9e_dir)
    bash_overadapt = as_bash_path(args.overadapt_dir)
    bash_output = as_bash_path(args.output_dir)
    bash_curated = as_bash_path(args.curated_dir)
    bash_smoke_output = as_bash_path(smoke_output)
    bash_smoke_curated = as_bash_path(smoke_curated)

    smoke_cmd = "\n".join(
        [
            f"{bash_python} {bash_script} \\",
            f"  --python-bin {bash_python} \\",
            f"  --data-root {bash_data_root} \\",
            f"  --phase10a-dir {bash_phase10a} \\",
            f"  --baseline-10k-dir {bash_baseline10k} \\",
            f"  --phase7d-dir {bash_phase7d} \\",
            f"  --phase8-dir {bash_phase8} \\",
            f"  --phase9-dir {bash_phase9} \\",
            f"  --phase9d-dir {bash_phase9d} \\",
            f"  --phase9e-dir {bash_phase9e} \\",
            f"  --overadapt-dir {bash_overadapt} \\",
            f"  --output-dir {bash_smoke_output} \\",
            f"  --curated-dir {bash_smoke_curated} \\",
            "  --severity 5 \\",
            "  --num-samples 20 \\",
            "  --seed 0 \\",
            f"  --warmup-min-samples {args.warmup_min_samples} \\",
            f"  --warmup-thresholds {args.warmup_thresholds} \\",
            "  --corruptions gaussian_noise \\",
            "  --force \\",
            "  --execute-runs",
        ]
    )

    full_cmd = "\n".join(
        [
            f"{bash_python} {bash_script} \\",
            f"  --python-bin {bash_python} \\",
            f"  --data-root {bash_data_root} \\",
            f"  --phase10a-dir {bash_phase10a} \\",
            f"  --baseline-10k-dir {bash_baseline10k} \\",
            f"  --phase7d-dir {bash_phase7d} \\",
            f"  --phase8-dir {bash_phase8} \\",
            f"  --phase9-dir {bash_phase9} \\",
            f"  --phase9d-dir {bash_phase9d} \\",
            f"  --phase9e-dir {bash_phase9e} \\",
            f"  --overadapt-dir {bash_overadapt} \\",
            f"  --output-dir {bash_output} \\",
            f"  --curated-dir {bash_curated} \\",
            "  --severity 5 \\",
            "  --num-samples 10000 \\",
            "  --seed 0 \\",
            f"  --warmup-min-samples {args.warmup_min_samples} \\",
            f"  --warmup-thresholds {args.warmup_thresholds} \\",
            "  --execute-runs",
        ]
    )
    resume_cmd = full_cmd
    force_cmd = full_cmd + " \\\n  --force"

    raw_rel = bash_output
    progress_json_rel = f"{raw_rel}/phase10b_progress.json"
    progress_log_rel = f"{raw_rel}/phase10b_progress.log"
    run_summary_rel = f"{raw_rel}/phase10b_run_summary.csv"
    gpu_watch_cmd = "watch -n 5 nvidia-smi"
    gpu_fallback_cmd = "while true; do nvidia-smi; sleep 5; done"

    command_md = "\n".join(
        [
            "# Phase 10B Commands",
            "",
            "## py_compile",
            "",
            "```bash",
            f"{bash_python} -m py_compile {as_bash_path(BASE_DIR / 'run_space_repo_style_debug.py')}",
            f"{bash_python} -m py_compile {as_bash_path(BASE_DIR / 'run_online_q50_refinement_repo_style_debug.py')}",
            f"{bash_python} -m py_compile {bash_script}",
            "```",
            "",
            "## Optional 20-sample smoke test",
            "",
            "```bash",
            smoke_cmd,
            "```",
            "",
            "## Full Phase 10B full-10k run",
            "",
            "```bash",
            full_cmd,
            "```",
            "",
            "## Resume command",
            "",
            "```bash",
            resume_cmd,
            "```",
            "",
            "## Optional force rerun",
            "",
            "```bash",
            force_cmd,
            "```",
            "",
            "## Progress checks",
            "",
            "```bash",
            f"tail -f {raw_rel}/phase10b_progress.log",
            f"cat {progress_json_rel}",
            f"{bash_python} -m json.tool {progress_json_rel}",
            f"[ -f {run_summary_rel} ] && awk 'END{{print NR-1}}' {run_summary_rel} || echo 0",
            f"{bash_python} -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {{}}; print('\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" {progress_json_rel}",
            f"du -sh {raw_rel}",
            "```",
            "",
            "## GPU monitoring",
            "",
            "```bash",
            gpu_watch_cmd,
            "# If `watch` is unavailable in Git Bash, use:",
            gpu_fallback_cmd,
            "```",
        ]
    )
    write_text(command_md_path, command_md)
    write_text(shell_script_path, "#!/usr/bin/env bash\nset -euo pipefail\n\n" + full_cmd + "\n")
    write_text(
        progress_script_path,
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "",
                f"RAW_DIR=\"{raw_rel}\"",
                "echo \"== progress log tail (Ctrl+C to stop) ==\"",
                "tail -n 20 \"$RAW_DIR/phase10b_progress.log\" || true",
                "echo",
                "echo \"== progress json ==\"",
                "cat \"$RAW_DIR/phase10b_progress.json\" || true",
                "echo",
                "echo \"== pretty progress json ==\"",
                f"{bash_python} -m json.tool \"$RAW_DIR/phase10b_progress.json\" || true",
                "echo",
                "echo \"== completed rows in run summary ==\"",
                "if [ -f \"$RAW_DIR/phase10b_run_summary.csv\" ]; then awk 'END{print NR-1}' \"$RAW_DIR/phase10b_run_summary.csv\"; else echo 0; fi",
                "echo",
                "echo \"== failed jobs ==\"",
                f"{bash_python} -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {{}}; print('\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" \"$RAW_DIR/phase10b_progress.json\"",
                "echo",
                "echo \"== output dir size ==\"",
                "du -sh \"$RAW_DIR\" || true",
                "echo",
                "echo \"== gpu ==\"",
                "nvidia-smi || true",
                "",
            ]
        ),
    )
    return {
        "command_md": command_md_path,
        "run_sh": shell_script_path,
        "progress_sh": progress_script_path,
    }


def write_curated(
    args: argparse.Namespace,
    output_dir: Path,
    curated_dir: Path,
    figure_paths: list[Path],
) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "phase10b_15corruption_10k_report.md",
        "phase10b_per_corruption_table.csv",
        "phase10b_family_summary.csv",
        "phase10b_overall_summary.csv",
        "phase10b_space_comparison_summary.csv",
        "commands_phase10b_15corruption_10k_sopcap.md",
    ]:
        shutil.copy2(output_dir / name, curated_dir / name)

    figures_dir = curated_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path in figure_paths:
        shutil.copy2(path, figures_dir / path.name)

    write_text(
        curated_dir / "README.md",
        "\n".join(
            [
                "# Phase 10B 15-Corruption Full-10k SOP-Cap Expansion",
                "",
                f"- Raw folder: `{output_dir.resolve()}`",
                "- Main report: `phase10b_15corruption_10k_report.md`",
            ]
        ),
    )
    write_text(
        curated_dir / "source_manifest.md",
        "\n".join(
            [
                "# Source Manifest",
                "",
                f"- Raw Phase 10B folder: `{output_dir.resolve()}`",
                f"- Phase 10A first-1000 source folder: `{Path(args.phase10a_dir).resolve()}`",
                f"- Full-10k baseline bundle: `{Path(args.baseline_10k_dir).resolve()}`",
                f"- Phase 7D representative online-Q50 folder: `{Path(args.phase7d_dir).resolve()}`",
                f"- Phase 9 full-10k seed0 folder: `{Path(args.phase9_dir).resolve()}`",
                f"- Phase 9D fog sweep folder: `{Path(args.phase9d_dir).resolve()}`",
                f"- Phase 9E sensitivity folder: `{Path(args.phase9e_dir).resolve()}`",
                f"- Phase 8 SOP audit folder: `{Path(args.phase8_dir).resolve()}`",
                "",
                "- Large sample logs remain in the raw folder only.",
            ]
        ),
    )


def scan_existing_phase10b_completions(args: argparse.Namespace, output_dir: Path, corruptions: list[str]) -> dict[str, Any]:
    progress = init_progress_state(corruptions)
    if args.force:
        write_progress_files(progress, output_dir, corruptions, "initialized progress state with --force; existing outputs will be ignored")
        return progress

    sop_csv_path = output_dir / "phase10b_sop_proxy_sample_log.csv"
    counts_by_corruption: dict[str, int] = defaultdict(int)
    if sop_csv_path.exists():
        for row in read_csv_rows(sop_csv_path):
            if (
                row["corruption"] in corruptions
                and int(row["severity"]) == args.severity
                and int(row["seed"]) == args.seed
                and int(row["sample_index"]) < args.num_samples
            ):
                counts_by_corruption[row["corruption"]] += 1
    for corruption in corruptions:
        if counts_by_corruption.get(corruption, 0) >= args.num_samples:
            if job_key(corruption, "repo_style_no_adapt") not in progress["completed_job_keys"]:
                progress["completed_job_keys"].append(job_key(corruption, "repo_style_no_adapt"))
                progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1

    for corruption in corruptions:
        space_json = output_dir / "space_runs" / f"{corruption}_sev{args.severity}_full{args.num_samples}_seed{args.seed}_repo_style_space.json"
        space_csv = output_dir / "space_sample_logs" / f"{corruption}_repo_style_space.csv"
        if space_json.exists() and space_csv.exists():
            if job_key(corruption, "repo_style_space") not in progress["completed_job_keys"]:
                progress["completed_job_keys"].append(job_key(corruption, "repo_style_space"))
                progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1
        for method in ONLINE_METHODS:
            run_json = output_dir / "runs" / f"{corruption}_{method}_seed{args.seed}_original.json"
            run_csv = output_dir / "sample_logs" / f"{corruption}_{method}.csv"
            if run_json.exists() and run_csv.exists():
                if job_key(corruption, method) not in progress["completed_job_keys"]:
                    progress["completed_job_keys"].append(job_key(corruption, method))
                    progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1

    write_progress_files(progress, output_dir, corruptions, "initialized Phase 10B progress state from existing outputs")
    return progress


def main() -> None:
    args = parse_args()
    if args.execute_runs and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the released r11 code hardcodes .cuda() calls.")

    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    corruptions = list(args.corruptions)

    corruption_mapping, extra_repo_keys = detect_corruption_mapping(Path(args.data_root), corruptions)
    progress = scan_existing_phase10b_completions(args, output_dir, corruptions)
    command_files = write_command_files(args, output_dir, Path(__file__).resolve())

    reuse_rows: list[dict[str, Any]] = []
    sop_rows, sop_csv_path, sop_status = prepare_combined_sop_rows(
        args,
        output_dir,
        corruptions,
        reuse_rows,
        progress if args.execute_runs else None,
    )
    space_status = run_missing_space_methods(
        args,
        output_dir,
        corruptions,
        reuse_rows,
        progress if args.execute_runs else None,
    )
    online_status = run_online_methods(
        args,
        output_dir,
        corruptions,
        sop_csv_path,
        reuse_rows,
        progress if args.execute_runs else None,
    )
    build_reuse_manifest(output_dir / "phase10b_reuse_manifest.md", reuse_rows)

    if not args.execute_runs:
        write_progress_files(progress, output_dir, corruptions, "prepared Phase 10B command files and reuse plan; no experiment launched")
        print(
            json.dumps(
                {
                    "prepared_only": True,
                    "output_dir": str(output_dir),
                    "curated_dir": str(curated_dir),
                    "command_files": {key: str(path) for key, path in command_files.items()},
                    "corruptions": corruptions,
                    "sop_status": sop_status,
                    "space_status": space_status,
                    "online_status": online_status,
                    "progress_json": str((output_dir / "phase10b_progress.json").resolve()),
                    "reuse_manifest": str((output_dir / "phase10b_reuse_manifest.md").resolve()),
                },
                indent=2,
            )
        )
        return

    set_running_job(progress, output_dir, corruptions, None, None, "all Phase 10B jobs complete; generating summaries and reports")
    records_map, full_space_total_by_corruption = build_records_map(args, output_dir, corruptions, sop_rows)
    summary_rows, sample_records, transition_rows = summarize_all(records_map, full_space_total_by_corruption, corruptions)
    per_table_rows = build_per_corruption_table(summary_rows)
    family_rows = build_group_summary(summary_rows, "family")
    overall_rows = build_overall_summary(summary_rows)
    space_comparison_rows = build_space_comparison_summary(summary_rows)
    sop_rows_summary = build_sop_summary(summary_rows)

    write_outputs(
        output_dir,
        summary_rows,
        per_table_rows,
        family_rows,
        overall_rows,
        space_comparison_rows,
        sop_rows_summary,
        transition_rows,
        sample_records,
    )
    build_report(output_dir, corruption_mapping, extra_repo_keys, per_table_rows, family_rows, overall_rows)
    figure_paths = generate_figures(output_dir, per_table_rows, family_rows, overall_rows, transition_rows, corruptions)
    write_curated(args, output_dir, curated_dir, figure_paths)
    write_progress_files(progress, output_dir, corruptions, "Phase 10B summaries, report, and curated artifacts generated")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "curated_dir": str(curated_dir),
                "sop_status": sop_status,
                "space_status": space_status,
                "online_status": online_status,
                "summary_rows": len(summary_rows),
                "command_files": {key: str(path) for key, path in command_files.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

