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
import os
import statistics
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import sys

# journal_salvage v3 copy: import the unchanged r11 modules from their original directory.
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[3])  # repository root (release edit)
R11_DIR = (_SOPCAP_ROOT + "/SPACE/cifar10/r11")
if R11_DIR not in sys.path:
    sys.path.insert(0, R11_DIR)

import numpy as np
import torch
from PIL import Image

from dataprocess import test_transform
from model import ResNet11, net_forward
from run_temporal_adaptive_budget_repo_style_debug import (
    DEFAULT_CHECKPOINT,
    compute_output_statistics,
    entropy_fixed_budget,
    load_cifar10c,
    mean,
    normalize_summary,
    parse_float_triplet,
    save_json,
    set_seed,
    std,
    transition_label,
    write_csv,
)
from tta_utils import augmix, einsum


ONLINE_Q50_BUFFER128 = "online_q50_buffer128"
ONLINE_Q50_BUFFER256 = "online_q50_buffer256"
ONLINE_Q50_CUMULATIVE = "online_q50_cumulative"
ONLINE_Q50_ADAPTIVE_BUFFER_DRIFT = "online_q50_adaptive_buffer_drift"
ONLINE_Q50_RANK_ENSEMBLE = "online_q50_rank_ensemble"
ONLINE_Q50_BUDGET_MEDIAN = "online_q50_budget_median"
RANK_ENSEMBLE_SOP_CAP_0P25 = "rank_ensemble_sop_cap_0p25"
RANK_ENSEMBLE_SOP_CAP_0P20 = "rank_ensemble_sop_cap_0p20"
RANK_ENSEMBLE_SOP_CAP_0P30 = "rank_ensemble_sop_cap_0p30"
RANK_ENSEMBLE_SOP_CAP_0P40 = "rank_ensemble_sop_cap_0p40"
RANK_ENSEMBLE_SOP_CAP_0P50 = "rank_ensemble_sop_cap_0p50"
# Reviewer baselines: budget is fixed or randomly assigned, never entropy-driven.
FIXED_M8 = "fixed_m8"
FIXED_M16 = "fixed_m16"
RANDOM_BUDGET_SOPCAP020_MATCHED = "random_budget_sopcap020_matched"
NON_ADAPTIVE_BUDGET_METHODS = [FIXED_M8, FIXED_M16, RANDOM_BUDGET_SOPCAP020_MATCHED]
# Follow-up: same rank ensemble and 0.50/0.75/0.90 boundaries, different per-tier budgets, no SOP cap.
FIXED_M12 = "fixed_m12"
TIER_LEVEL_METHODS = {
    "rank_ensemble_tiers_8_16_24_32": (8, 16, 24, 32),  # Config A
    "rank_ensemble_tiers_4_8_16_32": (4, 8, 16, 32),    # Config B
    "rank_ensemble_tiers_8_8_16_32": (8, 8, 16, 32),    # Config C
}
STANDARD_TIERS = (0, 8, 16, 32)
# Budget sweep below 8. M=1 is excluded: the SPACE loss divides by M*(M-1), so a single view gives inf.
SMALL_FIXED_BUDGETS = {"fixed_m2": 2, "fixed_m4": 4, "fixed_m6": 6}
# journal_salvage v3: EATA-style binary gate baselines. Adapt with a fixed M or skip (M=0), decided only by the
# online entropy rank (same rank ensemble over 128/256/cumulative buffers as SOP-Cap; cumulative rank while the
# buffers hold fewer than warmup_min_samples values; rank 0.5 for the very first sample). No SOP cap.
# (mode, M, q): "low" adapts iff rank <= q (EATA: low-entropy samples), "high" adapts iff rank > 1 - q.
GATE_METHODS = {
    "gate_low_entropy_m8": ("low", 8, 0.7917),
    "gate_high_entropy_m8": ("high", 8, 0.8172),
}

# journal_salvage v3 server4 (D-3): same controller as SOP-Cap 0.20, but the cap counts views (C_t = M_t) instead of
# SOP (C_t = M_t * proxy_t); budget = 0.20 * 32 views per sample, cumulative. final_cost is still logged in SOP units
# (final_M * proxy) for NormSOP; the cumulative_* columns of this method are in view units.
RANK_ENSEMBLE_VIEW_CAP_0P20 = "rank_ensemble_view_cap_0p20"

SUPPORTED_METHODS = [
    RANK_ENSEMBLE_VIEW_CAP_0P20,
    ONLINE_Q50_BUFFER128,
    ONLINE_Q50_BUFFER256,
    ONLINE_Q50_CUMULATIVE,
    ONLINE_Q50_ADAPTIVE_BUFFER_DRIFT,
    ONLINE_Q50_RANK_ENSEMBLE,
    ONLINE_Q50_BUDGET_MEDIAN,
    RANK_ENSEMBLE_SOP_CAP_0P25,
    RANK_ENSEMBLE_SOP_CAP_0P20,
    RANK_ENSEMBLE_SOP_CAP_0P30,
    RANK_ENSEMBLE_SOP_CAP_0P40,
    RANK_ENSEMBLE_SOP_CAP_0P50,
    *NON_ADAPTIVE_BUDGET_METHODS,
    FIXED_M12,
    *TIER_LEVEL_METHODS,
    *SMALL_FIXED_BUDGETS,
    *GATE_METHODS,
]


def infer_method_config(method_name: str) -> dict[str, Any]:
    if method_name == ONLINE_Q50_BUFFER128:
        return {
            "online_mode": "rolling",
            "online_buffer_size": 128,
            "adaptive_buffer_mode": "none",
        }
    if method_name == ONLINE_Q50_BUFFER256:
        return {
            "online_mode": "rolling",
            "online_buffer_size": 256,
            "adaptive_buffer_mode": "none",
        }
    if method_name == ONLINE_Q50_CUMULATIVE:
        return {
            "online_mode": "cumulative",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
        }
    if method_name == ONLINE_Q50_ADAPTIVE_BUFFER_DRIFT:
        return {
            "online_mode": "rolling",
            "online_buffer_size": 256,
            "adaptive_buffer_mode": "drift",
            "aggregation_mode": "none",
        }
    if method_name == ONLINE_Q50_RANK_ENSEMBLE:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
        }
    if method_name == ONLINE_Q50_BUDGET_MEDIAN:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "budget_median",
        }
    if method_name == RANK_ENSEMBLE_SOP_CAP_0P25:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.25,
        }
    if method_name == RANK_ENSEMBLE_SOP_CAP_0P20:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.20,
        }
    if method_name == RANK_ENSEMBLE_SOP_CAP_0P30:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.30,
        }
    if method_name == RANK_ENSEMBLE_SOP_CAP_0P40:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.40,
        }
    if method_name == RANK_ENSEMBLE_SOP_CAP_0P50:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.50,
        }
    if method_name == RANK_ENSEMBLE_VIEW_CAP_0P20:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "sop_cap_enabled": True,
            "target_sop_ratio": 0.20,
            "cap_unit": "view",
        }
    if method_name in (FIXED_M8, FIXED_M16):
        return {
            "online_mode": "fixed",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "budget_policy": "fixed",
            "fixed_M": 8 if method_name == FIXED_M8 else 16,
        }
    if method_name == RANDOM_BUDGET_SOPCAP020_MATCHED:
        return {
            "online_mode": "fixed",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "budget_policy": "random_permutation",
        }
    if method_name == FIXED_M12:
        return {
            "online_mode": "fixed",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "budget_policy": "fixed",
            "fixed_M": 12,
        }
    if method_name in SMALL_FIXED_BUDGETS:
        return {
            "online_mode": "fixed",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "budget_policy": "fixed",
            "fixed_M": SMALL_FIXED_BUDGETS[method_name],
        }
    if method_name in GATE_METHODS:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "gate": GATE_METHODS[method_name],
        }
    if method_name in TIER_LEVEL_METHODS:
        return {
            "online_mode": "aggregation",
            "online_buffer_size": None,
            "adaptive_buffer_mode": "none",
            "aggregation_mode": "rank_ensemble",
            "tier_levels": TIER_LEVEL_METHODS[method_name],
        }
    raise ValueError(f"Unsupported method_name: {method_name}")


def physical_device_info() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": getattr(props, "pci_bus_id", None),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "CUDA_DEVICE_ORDER": os.environ.get("CUDA_DEVICE_ORDER"),
    }


def build_random_budget_schedule(
    source_sample_log: str,
    num_samples: int,
    corruption: str,
    assignment_seed: int,
) -> list[int]:
    """Randomly permute the per-sample budgets SOP-Cap produced on this stream.

    The multiset of budgets (hence the M-distribution and average M) is identical
    to the source run; only the sample-to-budget assignment is random. A private
    Generator is used so the global numpy RNG that drives AugMix is untouched.
    """
    with open(source_sample_log, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < num_samples:
        raise ValueError(f"{source_sample_log} has {len(rows)} rows, need {num_samples}")
    rows = rows[:num_samples]
    if any(str(row["corruption"]) != corruption for row in rows):
        raise ValueError(f"{source_sample_log} is not a {corruption} log")
    if [int(row["original_sample_index"]) for row in rows] != list(range(num_samples)):
        raise ValueError(f"{source_sample_log} is not in original stream order")
    budgets = np.asarray([int(row["final_M"]) for row in rows], dtype=np.int64)
    rng = np.random.default_rng([int(assignment_seed), zlib.crc32(corruption.encode("utf-8"))])
    return [int(m) for m in rng.permutation(budgets)]


def fixed_budget_decision(final_m: int) -> dict[str, Any]:
    nan = float("nan")
    decision: dict[str, Any] = {
        key: None
        for key in [
            "entropy_rank_estimate", "tau0_128", "tau1_128", "tau2_128", "tau0_256", "tau1_256", "tau2_256",
            "tau0_cum", "tau1_cum", "tau2_cum", "mean_entropy_128", "std_entropy_128", "mean_entropy_256",
            "std_entropy_256", "mean_entropy_cum", "std_entropy_cum", "drift_z", "rank128", "rank256", "rankcum",
            "rank_ensemble", "M128", "M256", "Mcum",
        ]
    }
    decision.update(
        {
            "warmup": False,
            "buffer_size_current": 0,
            "online_tau0": nan,
            "online_tau1": nan,
            "online_tau2": nan,
            "selected_tau0": nan,
            "selected_tau1": nan,
            "selected_tau2": nan,
            "final_M": int(final_m),
            "base_M": int(final_m),
            "selected_buffer_size": "fixed",
            "disagreement_flag": False,
            "pair_disagree_128_256": False,
            "pair_disagree_128_cum": False,
            "pair_disagree_256_cum": False,
        }
    )
    return decision


@torch.no_grad()
def forward_output_stats(model: ResNet11, img_tensor: torch.Tensor, timesteps: int) -> dict[str, float | int]:
    model.eval()
    output, _ = net_forward(model, img_tensor.cuda(), timesteps, phase="test")
    stats = compute_output_statistics(output)
    model.reset_()
    return stats


def load_permutation_indices(
    num_samples: int,
    stream_order: str,
    permutation_file: str | None,
) -> tuple[np.ndarray, str | None]:
    if stream_order == "original":
        return np.arange(num_samples, dtype=np.int64), None
    if not permutation_file:
        raise ValueError("Non-original stream order requires --permutation-file")
    path = Path(permutation_file)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        indices = payload.get("indices")
    else:
        indices = payload
    if indices is None:
        raise ValueError(f"Permutation file missing indices: {path}")
    perm = np.asarray(indices, dtype=np.int64)
    if perm.shape[0] != num_samples:
        raise ValueError(f"Permutation length mismatch: expected {num_samples}, got {perm.shape[0]}")
    if sorted(perm.tolist()) != list(range(num_samples)):
        raise ValueError(f"Permutation is not a valid reordering of 0..{num_samples-1}: {path}")
    return perm, str(path.resolve())


def percentile_thresholds(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 75)),
        float(np.percentile(arr, 90)),
    )


def compute_drift_z(short_values: list[float], long_values: list[float], eps: float = 1e-8) -> float:
    short_arr = np.asarray(short_values, dtype=np.float64)
    long_arr = np.asarray(long_values, dtype=np.float64)
    return float(abs(short_arr.mean() - long_arr.mean()) / (long_arr.std() + eps))


def percentile_rank(values: list[float], value: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr <= float(value)))


def rank_to_budget(rank_value: float) -> int:
    if rank_value < 0.50:
        return 0
    if rank_value < 0.75:
        return 8
    if rank_value < 0.90:
        return 16
    return 32


def load_sop_lookup(path: str | None) -> dict[tuple[str, int, int, int], float]:
    if not path:
        return {}
    lookup: dict[tuple[str, int, int, int], float] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (
                str(row["corruption"]),
                int(row["severity"]),
                int(row["seed"]),
                int(row["sample_index"]),
            )
            lookup[key] = float(row["sop_proxy_total"])
    return lookup


def apply_sop_budget_cap(
    base_m: int,
    sop_proxy_total: float,
    target_sop_ratio: float,
    cumulative_full_space_sop: float,
    cumulative_spent_before: float,
) -> dict[str, Any]:
    cumulative_allowed_sop = float(target_sop_ratio) * float(cumulative_full_space_sop)
    projected_base_cost = float(base_m) * float(sop_proxy_total)
    candidate_ms = [0, 8, 16, 32]
    candidate_ms = [m for m in candidate_ms if m <= int(base_m)]
    candidate_ms.sort(reverse=True)
    final_m = 0
    for candidate_m in candidate_ms:
        candidate_cost = float(candidate_m) * float(sop_proxy_total)
        if cumulative_spent_before + candidate_cost <= cumulative_allowed_sop + 1e-9:
            final_m = int(candidate_m)
            break
    final_cost = float(final_m) * float(sop_proxy_total)
    cumulative_spent_after = cumulative_spent_before + final_cost
    cap_steps = max((int(base_m) - int(final_m)) // 8, 0)
    return {
        "final_M": int(final_m),
        "projected_base_cost": projected_base_cost,
        "final_cost": final_cost,
        "cumulative_allowed_sop": cumulative_allowed_sop,
        "cumulative_spent_sop_before": cumulative_spent_before,
        "cumulative_spent_sop_after": cumulative_spent_after,
        "budget_pressure": (cumulative_spent_after / cumulative_allowed_sop) if cumulative_allowed_sop > 0 else None,
        "was_capped": bool(final_m != int(base_m)),
        "cap_steps": cap_steps,
    }


def compute_budget_decision(
    entropy_before: float,
    warmup_thresholds: tuple[float, float, float],
    warmup_min_samples: int,
    method_info: dict[str, Any],
    rolling_buffer: deque[float] | None,
    cumulative_values: list[float] | None,
    short_buffer: deque[float] | None,
    long_buffer: deque[float] | None,
    adaptive_drift_threshold: float,
) -> dict[str, Any]:
    adaptive_buffer_mode = str(method_info["adaptive_buffer_mode"])
    online_mode = str(method_info["online_mode"])
    aggregation_mode = str(method_info.get("aggregation_mode", "none"))
    mean_entropy_128 = None
    std_entropy_128 = None
    mean_entropy_256 = None
    std_entropy_256 = None
    mean_entropy_cum = None
    std_entropy_cum = None

    rank128 = None
    rank256 = None
    rankcum = None
    rank_ensemble = None
    M128 = None
    M256 = None
    Mcum = None
    disagreement_flag = False
    pair_disagree_128_256 = False
    pair_disagree_128_cum = False
    pair_disagree_256_cum = False
    tau0_cum = None
    tau1_cum = None
    tau2_cum = None

    if aggregation_mode != "none":
        assert short_buffer is not None and long_buffer is not None and cumulative_values is not None
        short_values = list(short_buffer)
        long_values = list(long_buffer)
        cum_values = list(cumulative_values)
        if short_values:
            mean_entropy_128 = float(np.mean(np.asarray(short_values, dtype=np.float64)))
            std_entropy_128 = float(np.std(np.asarray(short_values, dtype=np.float64)))
        if long_values:
            mean_entropy_256 = float(np.mean(np.asarray(long_values, dtype=np.float64)))
            std_entropy_256 = float(np.std(np.asarray(long_values, dtype=np.float64)))
        if cum_values:
            mean_entropy_cum = float(np.mean(np.asarray(cum_values, dtype=np.float64)))
            std_entropy_cum = float(np.std(np.asarray(cum_values, dtype=np.float64)))

        warmup = len(cum_values) < warmup_min_samples
        if warmup:
            tau0, tau1, tau2 = warmup_thresholds
            tau0_128 = tau1_128 = tau2_128 = None
            tau0_256 = tau1_256 = tau2_256 = None
            drift_z = None
            selected_buffer_size = "warmup"
            buffer_values = cum_values
            final_m = entropy_fixed_budget(float(entropy_before), (float(tau0), float(tau1), float(tau2)))
        else:
            tau0_128, tau1_128, tau2_128 = percentile_thresholds(short_values)
            tau0_256, tau1_256, tau2_256 = percentile_thresholds(long_values)
            tau0_cum, tau1_cum, tau2_cum = percentile_thresholds(cum_values)
            rank128 = percentile_rank(short_values, entropy_before)
            rank256 = percentile_rank(long_values, entropy_before)
            rankcum = percentile_rank(cum_values, entropy_before)
            M128 = rank_to_budget(rank128)
            M256 = rank_to_budget(rank256)
            Mcum = rank_to_budget(rankcum)
            pair_disagree_128_256 = M128 != M256
            pair_disagree_128_cum = M128 != Mcum
            pair_disagree_256_cum = M256 != Mcum
            disagreement_flag = pair_disagree_128_256 or pair_disagree_128_cum or pair_disagree_256_cum
            selected_buffer_size = aggregation_mode
            drift_z = None
            buffer_values = cum_values

            if aggregation_mode == "rank_ensemble":
                rank_ensemble = float(np.mean(np.asarray([rank128, rank256, rankcum], dtype=np.float64)))
                final_m = rank_to_budget(rank_ensemble)
                tau0 = float(np.mean(np.asarray([tau0_128, tau0_256, tau0_cum], dtype=np.float64)))
                tau1 = float(np.mean(np.asarray([tau1_128, tau1_256, tau1_cum], dtype=np.float64)))
                tau2 = float(np.mean(np.asarray([tau2_128, tau2_256, tau2_cum], dtype=np.float64)))
            elif aggregation_mode == "budget_median":
                final_m = int(np.median(np.asarray([M128, M256, Mcum], dtype=np.float64)))
                rank_ensemble = float(np.mean(np.asarray([rank128, rank256, rankcum], dtype=np.float64)))
                tau0 = float(np.median(np.asarray([tau0_128, tau0_256, tau0_cum], dtype=np.float64)))
                tau1 = float(np.median(np.asarray([tau1_128, tau1_256, tau1_cum], dtype=np.float64)))
                tau2 = float(np.median(np.asarray([tau2_128, tau2_256, tau2_cum], dtype=np.float64)))
            else:
                raise ValueError(f"Unsupported aggregation_mode: {aggregation_mode}")

        entropy_rank_estimate = rank_ensemble if rank_ensemble is not None else (percentile_rank(buffer_values, entropy_before) if buffer_values else None)
        return {
            "warmup": bool(warmup),
            "buffer_size_current": len(buffer_values),
            "entropy_rank_estimate": entropy_rank_estimate,
            "online_tau0": float(tau0),
            "online_tau1": float(tau1),
            "online_tau2": float(tau2),
            "final_M": int(final_m),
            "base_M": int(final_m),
            "tau0_128": tau0_128,
            "tau1_128": tau1_128,
            "tau2_128": tau2_128,
            "tau0_256": tau0_256,
            "tau1_256": tau1_256,
            "tau2_256": tau2_256,
            "tau0_cum": tau0_cum,
            "tau1_cum": tau1_cum,
            "tau2_cum": tau2_cum,
            "selected_tau0": float(tau0),
            "selected_tau1": float(tau1),
            "selected_tau2": float(tau2),
            "mean_entropy_128": mean_entropy_128,
            "std_entropy_128": std_entropy_128,
            "mean_entropy_256": mean_entropy_256,
            "std_entropy_256": std_entropy_256,
            "mean_entropy_cum": mean_entropy_cum,
            "std_entropy_cum": std_entropy_cum,
            "drift_z": drift_z,
            "selected_buffer_size": selected_buffer_size,
            "rank128": rank128,
            "rank256": rank256,
            "rankcum": rankcum,
            "rank_ensemble": rank_ensemble,
            "M128": M128,
            "M256": M256,
            "Mcum": Mcum,
            "disagreement_flag": disagreement_flag,
            "pair_disagree_128_256": pair_disagree_128_256,
            "pair_disagree_128_cum": pair_disagree_128_cum,
            "pair_disagree_256_cum": pair_disagree_256_cum,
        }

    if adaptive_buffer_mode == "drift":
        assert short_buffer is not None and long_buffer is not None
        short_values = list(short_buffer)
        long_values = list(long_buffer)
        if short_values:
            mean_entropy_128 = float(np.mean(np.asarray(short_values, dtype=np.float64)))
            std_entropy_128 = float(np.std(np.asarray(short_values, dtype=np.float64)))
        if long_values:
            mean_entropy_256 = float(np.mean(np.asarray(long_values, dtype=np.float64)))
            std_entropy_256 = float(np.std(np.asarray(long_values, dtype=np.float64)))
        warmup = len(long_buffer) < warmup_min_samples
        if warmup:
            tau0, tau1, tau2 = warmup_thresholds
            tau0_128 = tau1_128 = tau2_128 = None
            tau0_256 = tau1_256 = tau2_256 = None
            drift_z = None
            selected_buffer_size = "warmup"
        else:
            tau0_128, tau1_128, tau2_128 = percentile_thresholds(short_values)
            tau0_256, tau1_256, tau2_256 = percentile_thresholds(long_values)
            drift_z = compute_drift_z(short_values, long_values)
            if drift_z >= adaptive_drift_threshold:
                tau0, tau1, tau2 = tau0_128, tau1_128, tau2_128
                selected_buffer_size = 128
            else:
                tau0, tau1, tau2 = tau0_256, tau1_256, tau2_256
                selected_buffer_size = 256
        buffer_values = long_values
    elif online_mode == "cumulative":
        assert cumulative_values is not None
        warmup = len(cumulative_values) < warmup_min_samples
        if warmup:
            tau0, tau1, tau2 = warmup_thresholds
        else:
            tau0, tau1, tau2 = percentile_thresholds(cumulative_values)
        tau0_128 = tau1_128 = tau2_128 = None
        tau0_256 = tau1_256 = tau2_256 = None
        drift_z = None
        selected_buffer_size = "cumulative"
        buffer_values = list(cumulative_values)
    else:
        assert rolling_buffer is not None
        warmup = len(rolling_buffer) < warmup_min_samples
        if warmup:
            tau0, tau1, tau2 = warmup_thresholds
        else:
            tau0, tau1, tau2 = percentile_thresholds(list(rolling_buffer))
        tau0_128 = tau1_128 = tau2_128 = None
        tau0_256 = tau1_256 = tau2_256 = None
        drift_z = None
        selected_buffer_size = int(method_info["online_buffer_size"])
        buffer_values = list(rolling_buffer)

    entropy_rank_estimate = None
    if buffer_values:
        entropy_rank_estimate = float(np.mean(np.asarray(buffer_values, dtype=np.float64) <= float(entropy_before)))
    final_m = entropy_fixed_budget(float(entropy_before), (float(tau0), float(tau1), float(tau2)))
    return {
        "warmup": bool(warmup),
        "buffer_size_current": len(buffer_values),
        "entropy_rank_estimate": entropy_rank_estimate,
        "online_tau0": float(tau0),
        "online_tau1": float(tau1),
        "online_tau2": float(tau2),
        "final_M": int(final_m),
        "base_M": int(final_m),
        "tau0_128": tau0_128,
        "tau1_128": tau1_128,
        "tau2_128": tau2_128,
        "tau0_256": tau0_256,
        "tau1_256": tau1_256,
        "tau2_256": tau2_256,
        "tau0_cum": tau0_cum,
        "tau1_cum": tau1_cum,
        "tau2_cum": tau2_cum,
        "selected_tau0": float(tau0),
        "selected_tau1": float(tau1),
        "selected_tau2": float(tau2),
        "mean_entropy_128": mean_entropy_128,
        "std_entropy_128": std_entropy_128,
        "mean_entropy_256": mean_entropy_256,
        "std_entropy_256": std_entropy_256,
        "mean_entropy_cum": mean_entropy_cum,
        "std_entropy_cum": std_entropy_cum,
        "drift_z": drift_z,
        "selected_buffer_size": selected_buffer_size,
        "rank128": rank128,
        "rank256": rank256,
        "rankcum": rankcum,
        "rank_ensemble": rank_ensemble,
        "M128": M128,
        "M256": M256,
        "Mcum": Mcum,
        "disagreement_flag": disagreement_flag,
        "pair_disagree_128_256": pair_disagree_128_256,
        "pair_disagree_128_cum": pair_disagree_128_cum,
        "pair_disagree_256_cum": pair_disagree_256_cum,
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def compute_summary(records: list[dict[str, Any]], method_info: dict[str, Any]) -> dict[str, Any]:
    counts = {"CC": 0, "CW": 0, "WC": 0, "WW": 0}
    budget_counts = {0: 0, 8: 0, 16: 0, 32: 0}
    total_times = []
    gate_times = []
    adapt_times = []
    accuracy_before_sum = 0
    accuracy_after_sum = 0
    warmup_count = 0
    tau0_values = []
    tau1_values = []
    tau2_values = []
    rank_values = []
    buffer_sizes = []
    selected_tau0_values = []
    selected_tau1_values = []
    selected_tau2_values = []
    tau0_128_values = []
    tau1_128_values = []
    tau2_128_values = []
    tau0_256_values = []
    tau1_256_values = []
    tau2_256_values = []
    tau0_cum_values = []
    tau1_cum_values = []
    tau2_cum_values = []
    drift_values = []
    rank128_values = []
    rank256_values = []
    rankcum_values = []
    rank_ensemble_values = []
    rank_spread_values = []
    m128_values = []
    m256_values = []
    mcum_values = []
    sop_values = []
    estimated_sop_values = []
    budget_pressure_values = []
    cap_steps_values = []
    base_budget_counts = {0: 0, 8: 0, 16: 0, 32: 0}
    cap_count = 0

    selected_buffer_128_count = 0
    selected_buffer_256_count = 0
    selected_buffer_cumulative_count = 0
    disagreement_count = 0
    pair_disagree_128_256_count = 0
    pair_disagree_128_cum_count = 0
    pair_disagree_256_cum_count = 0

    for record in records:
        counts[str(record["transition"])] += 1
        final_m = int(record["final_M"])
        base_m = int(record.get("base_M", final_m))
        budget_counts[final_m] = budget_counts.get(final_m, 0) + 1
        base_budget_counts[base_m] = base_budget_counts.get(base_m, 0) + 1
        accuracy_before_sum += int(bool(record["correct_before"]))
        accuracy_after_sum += int(bool(record["correct_after"]))
        total_times.append(float(record["total_time_sec"]))
        gate_times.append(float(record["gate_time_sec"]))
        adapt_times.append(float(record["adapt_time_sec"]))
        buffer_sizes.append(float(record["buffer_size_current"]))
        tau0_values.append(float(record["online_tau0"]))
        tau1_values.append(float(record["online_tau1"]))
        tau2_values.append(float(record["online_tau2"]))
        selected_tau0_values.append(float(record.get("selected_tau0", record["online_tau0"])))
        selected_tau1_values.append(float(record.get("selected_tau1", record["online_tau1"])))
        selected_tau2_values.append(float(record.get("selected_tau2", record["online_tau2"])))
        if record["entropy_rank_estimate"] is not None:
            rank_values.append(float(record["entropy_rank_estimate"]))
        if record.get("tau0_128") is not None:
            tau0_128_values.append(float(record["tau0_128"]))
            tau1_128_values.append(float(record["tau1_128"]))
            tau2_128_values.append(float(record["tau2_128"]))
        if record.get("tau0_256") is not None:
            tau0_256_values.append(float(record["tau0_256"]))
            tau1_256_values.append(float(record["tau1_256"]))
            tau2_256_values.append(float(record["tau2_256"]))
        if record.get("tau0_cum") is not None:
            tau0_cum_values.append(float(record["tau0_cum"]))
            tau1_cum_values.append(float(record["tau1_cum"]))
            tau2_cum_values.append(float(record["tau2_cum"]))
        if record.get("drift_z") is not None:
            drift_values.append(float(record["drift_z"]))
        if record.get("rank128") is not None:
            rank128_values.append(float(record["rank128"]))
        if record.get("rank256") is not None:
            rank256_values.append(float(record["rank256"]))
        if record.get("rankcum") is not None:
            rankcum_values.append(float(record["rankcum"]))
        if record.get("rank_ensemble") is not None:
            rank_ensemble_values.append(float(record["rank_ensemble"]))
        present_ranks = [record.get("rank128"), record.get("rank256"), record.get("rankcum")]
        present_ranks = [float(value) for value in present_ranks if value is not None]
        if present_ranks:
            rank_spread_values.append(max(present_ranks) - min(present_ranks))
        if record.get("M128") is not None:
            m128_values.append(float(record["M128"]))
        if record.get("M256") is not None:
            m256_values.append(float(record["M256"]))
        if record.get("Mcum") is not None:
            mcum_values.append(float(record["Mcum"]))
        if record.get("sop_proxy_total") is not None:
            sop_values.append(float(record["sop_proxy_total"]))
        if record.get("estimated_adaptation_sop") is not None:
            estimated_sop_values.append(float(record["estimated_adaptation_sop"]))
        if record.get("budget_pressure") is not None:
            budget_pressure_values.append(float(record["budget_pressure"]))
        if bool(record.get("was_capped", False)):
            cap_count += 1
        if record.get("cap_steps") is not None:
            cap_steps_values.append(float(record["cap_steps"]))
        if bool(record.get("disagreement_flag", False)):
            disagreement_count += 1
        if bool(record.get("pair_disagree_128_256", False)):
            pair_disagree_128_256_count += 1
        if bool(record.get("pair_disagree_128_cum", False)):
            pair_disagree_128_cum_count += 1
        if bool(record.get("pair_disagree_256_cum", False)):
            pair_disagree_256_cum_count += 1
        if bool(record["warmup"]):
            warmup_count += 1
        selected = record["selected_buffer_size"]
        if selected == 128:
            selected_buffer_128_count += 1
        elif selected == 256:
            selected_buffer_256_count += 1
        elif selected == "cumulative":
            selected_buffer_cumulative_count += 1

    num_samples = len(records)
    avg_m = statistics.mean(int(record["final_M"]) for record in records)
    originally_correct = counts["CC"] + counts["CW"]
    originally_wrong = counts["WC"] + counts["WW"]
    post_warmup_count = max(num_samples - warmup_count, 0)
    return {
        "num_samples": num_samples,
        "accuracy_before": accuracy_before_sum / num_samples,
        "accuracy_after": accuracy_after_sum / num_samples,
        "avg_time_per_sample": mean(total_times),
        "avg_gate_time_sec": mean(gate_times),
        "avg_adapt_time_sec": mean(adapt_times),
        "avg_M": avg_m,
        "normalized_compute": avg_m / 32.0,
        "budget_count_M0": budget_counts[0],
        "budget_count_M8": budget_counts[8],
        "budget_count_M16": budget_counts[16],
        "budget_count_M32": budget_counts[32],
        "budget_ratio_M0": budget_counts[0] / num_samples,
        "budget_ratio_M8": budget_counts[8] / num_samples,
        "budget_ratio_M16": budget_counts[16] / num_samples,
        "budget_ratio_M32": budget_counts[32] / num_samples,
        "base_count_M0": base_budget_counts[0],
        "base_count_M8": base_budget_counts[8],
        "base_count_M16": base_budget_counts[16],
        "base_count_M32": base_budget_counts[32],
        "base_ratio_M0": base_budget_counts[0] / num_samples,
        "base_ratio_M8": base_budget_counts[8] / num_samples,
        "base_ratio_M16": base_budget_counts[16] / num_samples,
        "base_ratio_M32": base_budget_counts[32] / num_samples,
        "effective_adapted_ratio": (budget_counts[8] + budget_counts[16] + budget_counts[32]) / num_samples,
        "full_adaptation_ratio": budget_counts[32] / num_samples,
        "budget_counts_all": {str(m): c for m, c in sorted(budget_counts.items())},
        "configured_buffer_size": method_info["configured_buffer_size"],
        "online_mode": method_info["online_mode"],
        "adaptive_buffer_mode": method_info["adaptive_buffer_mode"],
        "mean_buffer_size_current": mean(buffer_sizes),
        "warmup_count": warmup_count,
        "warmup_ratio": warmup_count / num_samples,
        "mean_online_tau0": mean(tau0_values),
        "std_online_tau0": std(tau0_values),
        "mean_online_tau1": mean(tau1_values),
        "std_online_tau1": std(tau1_values),
        "mean_online_tau2": mean(tau2_values),
        "std_online_tau2": std(tau2_values),
        "final_online_tau0": tau0_values[-1],
        "final_online_tau1": tau1_values[-1],
        "final_online_tau2": tau2_values[-1],
        "mean_selected_tau0": mean(selected_tau0_values),
        "std_selected_tau0": std(selected_tau0_values),
        "mean_selected_tau1": mean(selected_tau1_values),
        "std_selected_tau1": std(selected_tau1_values),
        "mean_selected_tau2": mean(selected_tau2_values),
        "std_selected_tau2": std(selected_tau2_values),
        "final_selected_tau0": selected_tau0_values[-1],
        "final_selected_tau1": selected_tau1_values[-1],
        "final_selected_tau2": selected_tau2_values[-1],
        "entropy_rank_mean": mean(rank_values),
        "entropy_rank_std": std(rank_values),
        "selected_buffer_128_count": selected_buffer_128_count,
        "selected_buffer_256_count": selected_buffer_256_count,
        "selected_buffer_cumulative_count": selected_buffer_cumulative_count,
        "selected_buffer_128_ratio": (selected_buffer_128_count / post_warmup_count) if post_warmup_count > 0 else None,
        "selected_buffer_256_ratio": (selected_buffer_256_count / post_warmup_count) if post_warmup_count > 0 else None,
        "selected_buffer_128_ratio_total": selected_buffer_128_count / num_samples,
        "selected_buffer_256_ratio_total": selected_buffer_256_count / num_samples,
        "drift_z_mean": mean(drift_values),
        "drift_z_std": std(drift_values),
        "drift_z_min": min(drift_values) if drift_values else None,
        "drift_z_max": max(drift_values) if drift_values else None,
        "drift_z_p25": float(np.percentile(np.asarray(drift_values, dtype=np.float64), 25)) if drift_values else None,
        "drift_z_p50": float(np.percentile(np.asarray(drift_values, dtype=np.float64), 50)) if drift_values else None,
        "drift_z_p75": float(np.percentile(np.asarray(drift_values, dtype=np.float64), 75)) if drift_values else None,
        "drift_z_p95": float(np.percentile(np.asarray(drift_values, dtype=np.float64), 95)) if drift_values else None,
        "rank128_mean": mean(rank128_values),
        "rank128_std": std(rank128_values),
        "rank256_mean": mean(rank256_values),
        "rank256_std": std(rank256_values),
        "rankcum_mean": mean(rankcum_values),
        "rankcum_std": std(rankcum_values),
        "rank_ensemble_mean": mean(rank_ensemble_values),
        "rank_ensemble_std": std(rank_ensemble_values),
        "rank_spread_mean": mean(rank_spread_values),
        "rank_spread_std": std(rank_spread_values),
        "M128_mean": mean(m128_values),
        "M256_mean": mean(m256_values),
        "Mcum_mean": mean(mcum_values),
        "avg_sop_proxy_total": mean(sop_values),
        "avg_estimated_adaptation_sop": mean(estimated_sop_values),
        "total_estimated_adaptation_sop": sum(estimated_sop_values) if estimated_sop_values else None,
        "target_sop_ratio": method_info.get("target_sop_ratio"),
        "achieved_sop_ratio": (
            (sum(estimated_sop_values) / sum(32.0 * value for value in sop_values))
            if sop_values and estimated_sop_values and sum(32.0 * value for value in sop_values) > 0
            else None
        ),
        "budget_pressure_mean": mean(budget_pressure_values),
        "budget_pressure_final": budget_pressure_values[-1] if budget_pressure_values else None,
        "cap_count": cap_count,
        "cap_ratio": cap_count / num_samples,
        "cap_steps_mean": mean(cap_steps_values),
        "assigned_M_mean": avg_m,
        "disagreement_count": disagreement_count,
        "disagreement_ratio": (disagreement_count / post_warmup_count) if post_warmup_count > 0 else None,
        "pair_disagree_128_256_count": pair_disagree_128_256_count,
        "pair_disagree_128_256_ratio": (pair_disagree_128_256_count / post_warmup_count) if post_warmup_count > 0 else None,
        "pair_disagree_128_cum_count": pair_disagree_128_cum_count,
        "pair_disagree_128_cum_ratio": (pair_disagree_128_cum_count / post_warmup_count) if post_warmup_count > 0 else None,
        "pair_disagree_256_cum_count": pair_disagree_256_cum_count,
        "pair_disagree_256_cum_ratio": (pair_disagree_256_cum_count / post_warmup_count) if post_warmup_count > 0 else None,
        "mean_tau0_128": mean(tau0_128_values),
        "mean_tau1_128": mean(tau1_128_values),
        "mean_tau2_128": mean(tau2_128_values),
        "mean_tau0_256": mean(tau0_256_values),
        "mean_tau1_256": mean(tau1_256_values),
        "mean_tau2_256": mean(tau2_256_values),
        "mean_tau0_cum": mean(tau0_cum_values),
        "mean_tau1_cum": mean(tau1_cum_values),
        "mean_tau2_cum": mean(tau2_cum_values),
        "CC": counts["CC"],
        "CW": counts["CW"],
        "WC": counts["WC"],
        "WW": counts["WW"],
        "harmed_count": counts["CW"],
        "rescued_count": counts["WC"],
        "net_rescue": counts["WC"] - counts["CW"],
        "harmed_rate": counts["CW"] / num_samples,
        "rescued_rate": counts["WC"] / num_samples,
        "harm_ratio_among_originally_correct": safe_ratio(counts["CW"], originally_correct),
        "rescue_ratio_among_originally_wrong": safe_ratio(counts["WC"], originally_wrong),
        "method_info": method_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repo-style online Q50 refinement helper for Phase 7")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--severity", default=5, type=int)
    parser.add_argument("--num-samples", default=1000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--method-name", required=True, choices=SUPPORTED_METHODS)
    parser.add_argument("--online-mode", choices=["rolling", "cumulative", "aggregation"], default=None)
    parser.add_argument("--online-buffer-size", type=int, default=None)
    parser.add_argument("--stream-order", choices=["original", "shuffle_order_1", "shuffle_order_2"], default="original")
    parser.add_argument("--permutation-file", default=None)
    parser.add_argument("--warmup-min-samples", type=int, default=64)
    parser.add_argument("--warmup-thresholds", default="0.5807385772,1.2338459194,1.8426620960")
    parser.add_argument("--adaptive-buffer-mode", choices=["none", "drift"], default=None)
    parser.add_argument("--online-aggregation-mode", choices=["none", "rank_ensemble", "budget_median"], default=None)
    parser.add_argument("--adaptive-drift-threshold", type=float, default=1.0)
    parser.add_argument("--short-buffer-size", type=int, default=128)
    parser.add_argument("--long-buffer-size", type=int, default=256)
    parser.add_argument("--sop-log-csv", default=None)
    parser.add_argument("--target-sop-ratio", type=float, default=None)
    parser.add_argument("--random-budget-source-log", default=None, help="SOP-Cap sample-log CSV whose final_M multiset is randomly permuted")
    parser.add_argument("--budget-assignment-seed", type=int, default=0)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-sample-log", default=None)
    parser.add_argument("--timesteps", default=30, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the released r11 code hardcodes .cuda() calls.")

    defaults = infer_method_config(args.method_name)
    online_mode = str(args.online_mode or defaults["online_mode"])
    online_buffer_size = args.online_buffer_size if args.online_buffer_size is not None else defaults["online_buffer_size"]
    adaptive_buffer_mode = str(args.adaptive_buffer_mode or defaults["adaptive_buffer_mode"])
    aggregation_mode = str(args.online_aggregation_mode or defaults.get("aggregation_mode", "none"))
    sop_cap_enabled = bool(defaults.get("sop_cap_enabled", False))
    cap_unit_view = defaults.get("cap_unit") == "view"
    target_sop_ratio = float(args.target_sop_ratio if args.target_sop_ratio is not None else defaults.get("target_sop_ratio", 0.0))
    warmup_thresholds = parse_float_triplet(args.warmup_thresholds, "--warmup-thresholds")
    sop_lookup = load_sop_lookup(args.sop_log_csv)
    budget_policy = defaults.get("budget_policy")
    tier_levels = defaults.get("tier_levels")
    tier_map = dict(zip(STANDARD_TIERS, tier_levels)) if tier_levels else None
    gate = defaults.get("gate")
    if (budget_policy or tier_map or gate) and not sop_lookup:
        raise ValueError(f"{args.method_name} requires --sop-log-csv for NormSOP accounting")
    if sop_cap_enabled and not sop_lookup:
        raise ValueError(f"{args.method_name} requires --sop-log-csv with compatible Phase 8 SOP proxy rows")

    if adaptive_buffer_mode == "drift":
        online_mode = "rolling"
        online_buffer_size = int(args.long_buffer_size)
    if aggregation_mode != "none":
        online_mode = "aggregation"
        online_buffer_size = None

    set_seed(args.seed)
    images_np, labels = load_cifar10c(args.data_root, args.corruption, args.severity)
    images_np = images_np[: args.num_samples]
    labels = labels[: args.num_samples]
    permutation, permutation_file_used = load_permutation_indices(args.num_samples, args.stream_order, args.permutation_file)
    original_indices = permutation.copy()
    images_np = images_np[permutation]
    labels = labels[permutation]

    checkpoint = torch.load(args.checkpoint, weights_only=False)
    gate_model = ResNet11().cuda()
    gate_model.load_state_dict(checkpoint["state_dict"])
    run_model = ResNet11().cuda()

    rolling_buffer: deque[float] | None = None
    cumulative_values: list[float] | None = None
    short_buffer: deque[float] | None = None
    long_buffer: deque[float] | None = None

    budget_schedule: list[int] | None = None
    if budget_policy == "fixed":
        budget_schedule = [int(defaults["fixed_M"])] * len(labels)
    elif budget_policy == "random_permutation":
        if not args.random_budget_source_log:
            raise ValueError(f"{args.method_name} requires --random-budget-source-log")
        if args.stream_order != "original":
            raise ValueError(f"{args.method_name} only supports --stream-order original")
        budget_schedule = build_random_budget_schedule(
            args.random_budget_source_log, int(args.num_samples), args.corruption, int(args.budget_assignment_seed)
        )

    if budget_policy:
        pass
    elif aggregation_mode != "none":
        short_buffer = deque(maxlen=int(args.short_buffer_size))
        long_buffer = deque(maxlen=int(args.long_buffer_size))
        cumulative_values = []
    elif adaptive_buffer_mode == "drift":
        short_buffer = deque(maxlen=int(args.short_buffer_size))
        long_buffer = deque(maxlen=int(args.long_buffer_size))
    elif online_mode == "cumulative":
        cumulative_values = []
    else:
        rolling_buffer = deque(maxlen=int(online_buffer_size))

    records: list[dict[str, Any]] = []
    threshold_trace_rows: list[dict[str, Any]] = []
    cumulative_full_space_sop = 0.0
    cumulative_spent_sop = 0.0
    for sample_index, (img_np, label, original_sample_index) in enumerate(zip(images_np, labels, original_indices)):
        total_start = time.perf_counter()
        pil_img = Image.fromarray(img_np)
        img_test = test_transform(pil_img).unsqueeze(0)

        gate_start = time.perf_counter()
        before_stats = forward_output_stats(gate_model, img_test, args.timesteps)
        entropy_before = float(before_stats["entropy"])
        if budget_schedule is not None:
            decision = fixed_budget_decision(budget_schedule[sample_index])
        else:
            decision = compute_budget_decision(
                entropy_before=entropy_before,
                warmup_thresholds=warmup_thresholds,
                warmup_min_samples=int(args.warmup_min_samples),
                method_info={
                    "online_mode": online_mode,
                    "online_buffer_size": online_buffer_size,
                    "adaptive_buffer_mode": adaptive_buffer_mode,
                    "aggregation_mode": aggregation_mode,
                },
                rolling_buffer=rolling_buffer,
                cumulative_values=cumulative_values,
                short_buffer=short_buffer,
                long_buffer=long_buffer,
                adaptive_drift_threshold=float(args.adaptive_drift_threshold),
            )
        if tier_map is not None:
            tier_m = int(decision["final_M"])
            decision["tier_M"] = tier_m
            decision["final_M"] = tier_map[tier_m]
            decision["base_M"] = tier_map[tier_m]
        if gate is not None:
            gate_mode, gate_m, gate_q = gate
            gate_rank = decision["entropy_rank_estimate"]
            gate_rank = 0.5 if gate_rank is None else float(gate_rank)
            gate_adapt = gate_rank <= gate_q if gate_mode == "low" else gate_rank > 1.0 - gate_q
            decision["final_M"] = int(gate_m) if gate_adapt else 0
            decision["base_M"] = decision["final_M"]
        gate_time_sec = time.perf_counter() - gate_start

        pred_before = int(before_stats["pred"])
        correct_before = pred_before == int(label)
        max_probability_before = float(before_stats["max_probability"])
        margin_before = float(before_stats["margin"])
        base_m = int(decision["base_M"])
        final_m = int(decision["final_M"])
        sop_proxy_total = None
        projected_base_cost = None
        final_cost = None
        cumulative_allowed_sop = None
        cumulative_spent_sop_before = None
        cumulative_spent_sop_after = None
        budget_pressure = None
        was_capped = False
        cap_steps = 0
        if sop_cap_enabled:
            sop_key = (args.corruption, int(args.severity), int(args.seed), int(original_sample_index))
            if sop_key not in sop_lookup:
                fallback_sop_key = (args.corruption, int(args.severity), 0, int(original_sample_index))
                if fallback_sop_key in sop_lookup:
                    sop_key = fallback_sop_key
                else:
                    raise KeyError(f"Missing SOP proxy row for {sop_key} in {args.sop_log_csv}")
            sop_proxy_total = float(sop_lookup[sop_key])
            cap_unit_cost = 1.0 if cap_unit_view else sop_proxy_total
            cumulative_full_space_sop += 32.0 * cap_unit_cost
            sop_cap = apply_sop_budget_cap(
                base_m=base_m,
                sop_proxy_total=cap_unit_cost,
                target_sop_ratio=target_sop_ratio,
                cumulative_full_space_sop=cumulative_full_space_sop,
                cumulative_spent_before=cumulative_spent_sop,
            )
            final_m = int(sop_cap["final_M"])
            projected_base_cost = float(base_m) * sop_proxy_total
            final_cost = float(final_m) * sop_proxy_total
            cumulative_allowed_sop = float(sop_cap["cumulative_allowed_sop"])
            cumulative_spent_sop_before = float(sop_cap["cumulative_spent_sop_before"])
            cumulative_spent_sop_after = float(sop_cap["cumulative_spent_sop_after"])
            budget_pressure = sop_cap["budget_pressure"]
            was_capped = bool(sop_cap["was_capped"])
            cap_steps = int(sop_cap["cap_steps"])
            cumulative_spent_sop = cumulative_spent_sop_after
        elif budget_policy or tier_map is not None or gate is not None or sop_lookup:
            sop_key = (args.corruption, int(args.severity), int(args.seed), int(original_sample_index))
            if sop_key not in sop_lookup:
                sop_key = (args.corruption, int(args.severity), 0, int(original_sample_index))
            sop_proxy_total = float(sop_lookup[sop_key])
            final_cost = float(final_m) * sop_proxy_total

        run_model.load_state_dict(checkpoint["state_dict"])
        if final_m > 0:
            optimizer = torch.optim.SGD(run_model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
            images = torch.stack([augmix(pil_img) for _ in range(final_m)]).cuda()
            adapt_start = time.perf_counter()
            run_model.eval()
            _, feature_map = net_forward(run_model, images, args.timesteps, phase="train")
            loss = einsum(feature_map)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run_model.reset_()
            after_stats = forward_output_stats(run_model, img_test, args.timesteps)
            adapt_time_sec = time.perf_counter() - adapt_start
            loss_train = float(loss.item())
            del optimizer
            del images
            del feature_map
            del loss
        else:
            after_stats = {
                "pred": pred_before,
                "entropy": entropy_before,
                "max_probability": max_probability_before,
                "margin": margin_before,
            }
            adapt_time_sec = 0.0
            loss_train = None

        pred_after = int(after_stats["pred"])
        correct_after = pred_after == int(label)
        entropy_after = float(after_stats["entropy"])
        max_probability_after = float(after_stats["max_probability"])
        margin_after = float(after_stats["margin"])
        total_time_sec = time.perf_counter() - total_start

        record = {
            "sample_index": sample_index,
            "original_sample_index": int(original_sample_index),
            "label": int(label),
            "corruption": args.corruption,
            "severity": int(args.severity),
            "seed": int(args.seed),
            "stream_order": args.stream_order,
            "method": args.method_name,
            "online_mode": online_mode,
            "adaptive_buffer_mode": adaptive_buffer_mode,
            "aggregation_mode": aggregation_mode,
            "buffer_size_config": online_buffer_size,
            "buffer_size_current": int(decision["buffer_size_current"]),
            "warmup": bool(decision["warmup"]),
            "warmup_min_samples": int(args.warmup_min_samples),
            "entropy_rank_estimate": decision["entropy_rank_estimate"],
            "online_tau0": float(decision["online_tau0"]),
            "online_tau1": float(decision["online_tau1"]),
            "online_tau2": float(decision["online_tau2"]),
            "tau0_128": decision["tau0_128"],
            "tau1_128": decision["tau1_128"],
            "tau2_128": decision["tau2_128"],
            "tau0_256": decision["tau0_256"],
            "tau1_256": decision["tau1_256"],
            "tau2_256": decision["tau2_256"],
            "tau0_cum": decision["tau0_cum"],
            "tau1_cum": decision["tau1_cum"],
            "tau2_cum": decision["tau2_cum"],
            "selected_tau0": decision["selected_tau0"],
            "selected_tau1": decision["selected_tau1"],
            "selected_tau2": decision["selected_tau2"],
            "mean_entropy_128": decision["mean_entropy_128"],
            "std_entropy_128": decision["std_entropy_128"],
            "mean_entropy_256": decision["mean_entropy_256"],
            "std_entropy_256": decision["std_entropy_256"],
            "mean_entropy_cum": decision["mean_entropy_cum"],
            "std_entropy_cum": decision["std_entropy_cum"],
            "drift_z": decision["drift_z"],
            "selected_buffer_size": decision["selected_buffer_size"],
            "rank128": decision["rank128"],
            "rank256": decision["rank256"],
            "rankcum": decision["rankcum"],
            "rank_ensemble": decision["rank_ensemble"],
            "M128": decision["M128"],
            "M256": decision["M256"],
            "Mcum": decision["Mcum"],
            "disagreement_flag": bool(decision["disagreement_flag"]),
            "pair_disagree_128_256": bool(decision["pair_disagree_128_256"]),
            "pair_disagree_128_cum": bool(decision["pair_disagree_128_cum"]),
            "pair_disagree_256_cum": bool(decision["pair_disagree_256_cum"]),
            "base_M": int(base_m),
            "assigned_M": int(final_m),
            "final_M": int(final_m),
            "tier_M": decision.get("tier_M"),
            "budget_bucket": f"M={final_m}",
            "sop_proxy_total": sop_proxy_total,
            "estimated_adaptation_sop": final_cost,
            "target_sop_ratio": target_sop_ratio if sop_cap_enabled else None,
            "projected_base_cost": projected_base_cost,
            "final_cost": final_cost,
            "cumulative_allowed_sop": cumulative_allowed_sop,
            "cumulative_spent_sop_before": cumulative_spent_sop_before,
            "cumulative_spent_sop_after": cumulative_spent_sop_after,
            "budget_pressure": budget_pressure,
            "was_capped": was_capped,
            "cap_steps": cap_steps,
            "pred_before": pred_before,
            "correct_before": bool(correct_before),
            "entropy_before": entropy_before,
            "max_probability_before": max_probability_before,
            "margin_before": margin_before,
            "pred_after": pred_after,
            "correct_after": bool(correct_after),
            "entropy_after": entropy_after,
            "max_probability_after": max_probability_after,
            "margin_after": margin_after,
            "transition": transition_label(bool(correct_before), bool(correct_after)),
            "adapted_or_skipped": "adapted" if final_m > 0 else "skipped",
            "loss_train": loss_train,
            "gate_time_sec": gate_time_sec,
            "adapt_time_sec": adapt_time_sec,
            "total_time_sec": total_time_sec,
        }
        records.append(record)
        threshold_trace_rows.append(
            {
                "sample_index": sample_index,
                "original_sample_index": int(original_sample_index),
                "corruption": args.corruption,
                "severity": int(args.severity),
                "seed": int(args.seed),
                "stream_order": args.stream_order,
                "method": args.method_name,
                "online_mode": online_mode,
                "adaptive_buffer_mode": adaptive_buffer_mode,
                "aggregation_mode": aggregation_mode,
                "buffer_size_config": online_buffer_size,
                "buffer_size_current": int(decision["buffer_size_current"]),
                "warmup": bool(decision["warmup"]),
                "online_tau0": float(decision["online_tau0"]),
                "online_tau1": float(decision["online_tau1"]),
                "online_tau2": float(decision["online_tau2"]),
                "tau0_128": decision["tau0_128"],
                "tau1_128": decision["tau1_128"],
                "tau2_128": decision["tau2_128"],
                "tau0_256": decision["tau0_256"],
                "tau1_256": decision["tau1_256"],
                "tau2_256": decision["tau2_256"],
                "tau0_cum": decision["tau0_cum"],
                "tau1_cum": decision["tau1_cum"],
                "tau2_cum": decision["tau2_cum"],
                "selected_tau0": decision["selected_tau0"],
                "selected_tau1": decision["selected_tau1"],
                "selected_tau2": decision["selected_tau2"],
                "mean_entropy_128": decision["mean_entropy_128"],
                "std_entropy_128": decision["std_entropy_128"],
                "mean_entropy_256": decision["mean_entropy_256"],
                "std_entropy_256": decision["std_entropy_256"],
                "mean_entropy_cum": decision["mean_entropy_cum"],
                "std_entropy_cum": decision["std_entropy_cum"],
                "drift_z": decision["drift_z"],
                "selected_buffer_size": decision["selected_buffer_size"],
                "rank128": decision["rank128"],
                "rank256": decision["rank256"],
                "rankcum": decision["rankcum"],
                "rank_ensemble": decision["rank_ensemble"],
                "M128": decision["M128"],
                "M256": decision["M256"],
                "Mcum": decision["Mcum"],
                "disagreement_flag": bool(decision["disagreement_flag"]),
                "pair_disagree_128_256": bool(decision["pair_disagree_128_256"]),
                "pair_disagree_128_cum": bool(decision["pair_disagree_128_cum"]),
                "pair_disagree_256_cum": bool(decision["pair_disagree_256_cum"]),
                "entropy_before": entropy_before,
                "entropy_rank_estimate": decision["entropy_rank_estimate"],
                "base_M": int(base_m),
                "assigned_M": int(final_m),
                "final_M": int(final_m),
                "sop_proxy_total": sop_proxy_total,
                "target_sop_ratio": target_sop_ratio if sop_cap_enabled else None,
                "projected_base_cost": projected_base_cost,
                "final_cost": final_cost,
                "cumulative_allowed_sop": cumulative_allowed_sop,
                "cumulative_spent_sop_before": cumulative_spent_sop_before,
                "cumulative_spent_sop_after": cumulative_spent_sop_after,
                "budget_pressure": budget_pressure,
                "was_capped": was_capped,
                "cap_steps": cap_steps,
            }
        )

        if budget_policy:
            pass
        elif aggregation_mode != "none":
            assert short_buffer is not None and long_buffer is not None and cumulative_values is not None
            short_buffer.append(entropy_before)
            long_buffer.append(entropy_before)
            cumulative_values.append(entropy_before)
        elif adaptive_buffer_mode == "drift":
            assert short_buffer is not None and long_buffer is not None
            short_buffer.append(entropy_before)
            long_buffer.append(entropy_before)
        elif online_mode == "cumulative":
            assert cumulative_values is not None
            cumulative_values.append(entropy_before)
        else:
            assert rolling_buffer is not None
            rolling_buffer.append(entropy_before)

        del img_test
        del pil_img
        if (sample_index + 1) % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    method_info = {
        "method_name": args.method_name,
        "online_mode": online_mode,
        "online_buffer_size": online_buffer_size,
        "configured_buffer_size": "cumulative" if online_mode == "cumulative" else ("aggregation" if online_mode == "aggregation" else online_buffer_size),
        "adaptive_buffer_mode": adaptive_buffer_mode,
        "aggregation_mode": aggregation_mode,
        "sop_cap_enabled": sop_cap_enabled,
        "target_sop_ratio": target_sop_ratio if sop_cap_enabled else None,
        "adaptive_drift_threshold": float(args.adaptive_drift_threshold),
        "short_buffer_size": int(args.short_buffer_size),
        "long_buffer_size": int(args.long_buffer_size),
        "warmup_min_samples": int(args.warmup_min_samples),
        "warmup_thresholds": {
            "tau0": float(warmup_thresholds[0]),
            "tau1": float(warmup_thresholds[1]),
            "tau2": float(warmup_thresholds[2]),
        },
        "stream_order": args.stream_order,
        "permutation_file": permutation_file_used,
        "budget_policy": budget_policy,
        "fixed_M": defaults.get("fixed_M"),
        "random_budget_source_log": str(Path(args.random_budget_source_log).resolve()) if budget_policy == "random_permutation" else None,
        "budget_assignment_seed": int(args.budget_assignment_seed) if budget_policy == "random_permutation" else None,
        "tier_levels": list(tier_levels) if tier_levels else None,
        "gate": list(gate) if gate else None,
    }
    summary = compute_summary(records, method_info)
    payload = {
        "protocol": {
            "dataset": "CIFAR-10-C",
            "track": "r11",
            "corruption": args.corruption,
            "severity": int(args.severity),
            "num_samples": int(args.num_samples),
            "seed": int(args.seed),
            "stream_order": args.stream_order,
            "method_name": args.method_name,
            "timesteps": int(args.timesteps),
            "lr": float(args.lr),
            "checkpoint_path": str(Path(args.checkpoint).resolve()),
            "device": physical_device_info(),
            "repo_style_semantics": {
                "samplewise_checkpoint_reload": True,
                "adaptation_time_eval_mode": True,
                "one_step_sgd": True,
                "core_space_loss_unchanged": True,
            },
            "preprocessing": normalize_summary(),
            "online_budget_rule": {
                "rank_to_budget": {
                    "bottom_50pct": 0,
                    "50_to_75pct": 8,
                    "75_to_90pct": 16,
                    "top_10pct": 32,
                },
                "future_samples_used": False,
            },
        },
        "summary": summary,
        "method_info": method_info,
        "threshold_trace": threshold_trace_rows,
        "records": records,
    }
    save_json(Path(args.output_json), payload)
    if args.output_sample_log:
        write_csv(
            Path(args.output_sample_log),
            records,
            [
                "sample_index",
                "original_sample_index",
                "label",
                "corruption",
                "severity",
                "seed",
                "stream_order",
                "method",
                "online_mode",
                "adaptive_buffer_mode",
                "aggregation_mode",
                "buffer_size_config",
                "buffer_size_current",
                "warmup",
                "warmup_min_samples",
                "entropy_rank_estimate",
                "online_tau0",
                "online_tau1",
                "online_tau2",
                "tau0_128",
                "tau1_128",
                "tau2_128",
                "tau0_256",
                "tau1_256",
                "tau2_256",
                "tau0_cum",
                "tau1_cum",
                "tau2_cum",
                "selected_tau0",
                "selected_tau1",
                "selected_tau2",
                "mean_entropy_128",
                "std_entropy_128",
                "mean_entropy_256",
                "std_entropy_256",
                "mean_entropy_cum",
                "std_entropy_cum",
                "drift_z",
                "selected_buffer_size",
                "rank128",
                "rank256",
                "rankcum",
                "rank_ensemble",
                "M128",
                "M256",
                "Mcum",
                "disagreement_flag",
                "pair_disagree_128_256",
                "pair_disagree_128_cum",
                "pair_disagree_256_cum",
                "base_M",
                "assigned_M",
                "final_M",
                "tier_M",
                "budget_bucket",
                "sop_proxy_total",
                "estimated_adaptation_sop",
                "target_sop_ratio",
                "projected_base_cost",
                "final_cost",
                "cumulative_allowed_sop",
                "cumulative_spent_sop_before",
                "cumulative_spent_sop_after",
                "budget_pressure",
                "was_capped",
                "cap_steps",
                "pred_before",
                "correct_before",
                "entropy_before",
                "max_probability_before",
                "margin_before",
                "pred_after",
                "correct_after",
                "entropy_after",
                "max_probability_after",
                "margin_after",
                "transition",
                "adapted_or_skipped",
                "loss_train",
                "gate_time_sec",
                "adapt_time_sec",
                "total_time_sec",
            ],
        )

    print(
        json.dumps(
            {
                "output_json": str(Path(args.output_json)),
                "accuracy_after": summary["accuracy_after"],
                "avg_M": summary["avg_M"],
                "warmup_ratio": summary["warmup_ratio"],
                "online_mode": online_mode,
                "adaptive_buffer_mode": adaptive_buffer_mode,
                "aggregation_mode": aggregation_mode,
                "target_sop_ratio": method_info.get("target_sop_ratio"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
