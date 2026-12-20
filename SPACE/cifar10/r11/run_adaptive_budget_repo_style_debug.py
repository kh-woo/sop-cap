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
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from dataprocess import test_transform
from model import ResNet11, net_forward
from tta_utils import augmix, einsum


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = BASE_DIR / "model_bestT1_cifar10_r11.pth.tar"
FIXED_ENTROPY_POLICY = "fixed_entropy"
POLICY_CONFIG = {
    "Q70_conservative": {"ratios": [0.70, 0.15, 0.10, 0.05], "budgets": [0, 8, 16, 32]},
    "Q50_balanced": {"ratios": [0.50, 0.25, 0.15, 0.10], "budgets": [0, 8, 16, 32]},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_cifar10c(data_root: str, corruption: str, severity: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(os.path.join(data_root, f"{corruption}.npy"))
    labels = np.load(os.path.join(data_root, "labels.npy"))
    start = (severity - 1) * 10000
    end = start + 10000
    return data[start:end], labels[start:end]


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def normalize_summary() -> dict[str, Any]:
    normalize = test_transform.transforms[1]
    return {
        "transform": "ToTensor + Normalize",
        "mean": list(normalize.mean),
        "std": list(normalize.std),
    }


def build_model(checkpoint_path: str) -> ResNet11:
    model = ResNet11().cuda()
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model


@torch.no_grad()
def forward_single_metrics(model: ResNet11, img_tensor: torch.Tensor, timesteps: int) -> dict[str, float | int]:
    model.eval()
    img_tensor = img_tensor.cuda()
    output, _ = net_forward(model, img_tensor, timesteps, phase="test")
    probs = torch.softmax(output, dim=1)
    top2_probs, _ = torch.topk(probs, k=2, dim=1)
    entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=1)).item())
    max_probability = float(top2_probs[:, 0].item())
    margin = float((top2_probs[:, 0] - top2_probs[:, 1]).item())
    pred = int(output.argmax(dim=1).item())
    model.reset_()
    return {
        "pred": pred,
        "entropy": entropy,
        "max_probability": max_probability,
        "margin": margin,
    }


@torch.no_grad()
def predict_single(model: ResNet11, img_tensor: torch.Tensor, timesteps: int) -> int:
    model.eval()
    output, _ = net_forward(model, img_tensor.cuda(), timesteps, phase="test")
    pred = int(output.argmax(dim=1).item())
    model.reset_()
    return pred


def compute_policy_assignments(prepass_records: list[dict[str, Any]], budget_policy: str) -> dict[str, Any]:
    config = POLICY_CONFIG[budget_policy]
    ratios = config["ratios"]
    budgets = config["budgets"]
    num_samples = len(prepass_records)
    counts = [int(math.floor(ratios[i] * num_samples)) for i in range(len(ratios) - 1)]
    counts.append(num_samples - sum(counts))

    ordered = sorted(
        (
            {
                "sample_index": int(record["sample_index"]),
                "entropy": float(record["entropy"]),
            }
            for record in prepass_records
        ),
        key=lambda row: (row["entropy"], row["sample_index"]),
    )

    assignments: dict[int, int] = {}
    bucket_rows = []
    start = 0
    for bucket_idx, (count, budget) in enumerate(zip(counts, budgets)):
        end = start + count
        bucket_items = ordered[start:end]
        sample_indices = [int(item["sample_index"]) for item in bucket_items]
        for sample_index in sample_indices:
            assignments[sample_index] = budget
        lower_entropy = None if not bucket_items else float(bucket_items[0]["entropy"])
        upper_entropy = None if not bucket_items else float(bucket_items[-1]["entropy"])
        bucket_rows.append(
            {
                "bucket_index": bucket_idx,
                "budget_M": budget,
                "count": count,
                "ratio": count / num_samples,
                "lower_entropy": lower_entropy,
                "upper_entropy": upper_entropy,
            }
        )
        start = end

    boundary_tie_rows = []
    for boundary_idx in range(len(counts) - 1):
        left_count = sum(counts[: boundary_idx + 1])
        if left_count <= 0 or left_count >= num_samples:
            continue
        left_entropy = float(ordered[left_count - 1]["entropy"])
        right_entropy = float(ordered[left_count]["entropy"])
        boundary_value = left_entropy if abs(left_entropy - right_entropy) < 1e-12 else None
        tie_span_count = 0
        if boundary_value is not None:
            tie_span_count = sum(abs(float(item["entropy"]) - boundary_value) < 1e-12 for item in ordered)
        boundary_tie_rows.append(
            {
                "boundary_index": boundary_idx,
                "left_budget_M": budgets[boundary_idx],
                "right_budget_M": budgets[boundary_idx + 1],
                "left_rank_end": left_count - 1,
                "right_rank_start": left_count,
                "left_entropy": left_entropy,
                "right_entropy": right_entropy,
                "shared_boundary_value": boundary_value,
                "tie_span_count": tie_span_count,
                "boundary_has_tie": boundary_value is not None,
            }
        )

    entropy_values = np.array([float(record["entropy"]) for record in prepass_records], dtype=np.float64)
    return {
        "budget_policy": budget_policy,
        "num_samples": num_samples,
        "budget_counts": {str(budget): int(count) for budget, count in zip(budgets, counts)},
        "bucket_rows": bucket_rows,
        "boundary_ties": boundary_tie_rows,
        "entropy_stats": {
            "min": float(entropy_values.min()),
            "max": float(entropy_values.max()),
            "p25": float(np.percentile(entropy_values, 25)),
            "p50": float(np.percentile(entropy_values, 50)),
            "p75": float(np.percentile(entropy_values, 75)),
            "p90": float(np.percentile(entropy_values, 90)),
            "p95": float(np.percentile(entropy_values, 95)),
        },
        "assignments": assignments,
    }


def parse_fixed_thresholds(text: str | None) -> tuple[float, float, float]:
    if not text:
        raise ValueError("fixed entropy mode requires --fixed-thresholds tau0,tau1,tau2")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise ValueError("--fixed-thresholds must have exactly three comma-separated floats: tau0,tau1,tau2")
    tau0, tau1, tau2 = (float(part) for part in parts)
    if not (tau0 < tau1 < tau2):
        raise ValueError(f"fixed entropy thresholds must satisfy tau0 < tau1 < tau2, got {tau0}, {tau1}, {tau2}")
    return tau0, tau1, tau2


def budget_from_entropy(entropy: float, thresholds: tuple[float, float, float]) -> int:
    tau0, tau1, tau2 = thresholds
    if entropy < tau0:
        return 0
    if entropy < tau1:
        return 8
    if entropy < tau2:
        return 16
    return 32


def build_fixed_policy_info(fixed_name: str, thresholds: tuple[float, float, float]) -> dict[str, Any]:
    tau0, tau1, tau2 = thresholds
    return {
        "budget_policy": FIXED_ENTROPY_POLICY,
        "fixed_name": fixed_name,
        "fixed_thresholds": {
            "tau0": float(tau0),
            "tau1": float(tau1),
            "tau2": float(tau2),
        },
        "bucket_rules": [
            {"budget_M": 0, "condition": f"entropy < {tau0:.10f}"},
            {"budget_M": 8, "condition": f"{tau0:.10f} <= entropy < {tau1:.10f}"},
            {"budget_M": 16, "condition": f"{tau1:.10f} <= entropy < {tau2:.10f}"},
            {"budget_M": 32, "condition": f"entropy >= {tau2:.10f}"},
        ],
    }


def transition_label(correct_before: bool, correct_after: bool) -> str:
    return ("C" if correct_before else "W") + ("C" if correct_after else "W")


def compute_summary(records: list[dict[str, Any]], policy_info: dict[str, Any]) -> dict[str, Any]:
    counts = {"CC": 0, "CW": 0, "WC": 0, "WW": 0}
    budget_counts = {0: 0, 8: 0, 16: 0, 32: 0}
    gate_times = []
    adapt_times = []
    total_times = []
    accuracy_before_sum = 0
    accuracy_after_sum = 0

    for record in records:
        counts[record["transition"]] += 1
        budget_counts[int(record["budget_M"])] += 1
        accuracy_before_sum += int(bool(record["correct_before"]))
        accuracy_after_sum += int(bool(record["correct_after"]))
        gate_times.append(float(record["gate_time_sec"]))
        adapt_times.append(float(record["adapt_time_sec"]))
        total_times.append(float(record["total_time_sec"]))

    num_samples = len(records)
    avg_m = sum(int(record["budget_M"]) for record in records) / num_samples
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
        "effective_adapted_ratio": (budget_counts[8] + budget_counts[16] + budget_counts[32]) / num_samples,
        "full_adaptation_ratio": budget_counts[32] / num_samples,
        "CC": counts["CC"],
        "CW": counts["CW"],
        "WC": counts["WC"],
        "WW": counts["WW"],
        "harmed_count": counts["CW"],
        "rescued_count": counts["WC"],
        "net_rescue": counts["WC"] - counts["CW"],
        "harmed_rate": counts["CW"] / num_samples,
        "rescued_rate": counts["WC"] / num_samples,
        "policy_info": policy_info,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repo-style adaptive-budget SPACE helper with entropy-quantile or fixed-entropy policy")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--severity", default=5, type=int)
    parser.add_argument("--num-samples", default=1000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--budget-policy", required=True, choices=sorted(POLICY_CONFIG) + [FIXED_ENTROPY_POLICY])
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-sample-log", default=None)
    parser.add_argument("--prepass-json", default=None)
    parser.add_argument("--fixed-thresholds", default=None)
    parser.add_argument("--fixed-name", default=None)
    parser.add_argument("--timesteps", default=30, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the released r11 code hardcodes .cuda() calls.")

    set_seed(args.seed)
    images_np, labels = load_cifar10c(args.data_root, args.corruption, args.severity)
    images_np = images_np[: args.num_samples]
    labels = labels[: args.num_samples]

    fixed_thresholds: tuple[float, float, float] | None = None
    quantile_info: dict[str, Any] | None = None
    prepass_records: list[dict[str, Any]] = []
    prepass_by_index: dict[int, dict[str, Any]] = {}
    assignment_map: dict[int, int] = {}
    if args.budget_policy == FIXED_ENTROPY_POLICY:
        fixed_thresholds = parse_fixed_thresholds(args.fixed_thresholds)
        fixed_name = args.fixed_name or "fixed_entropy"
        policy_info = build_fixed_policy_info(fixed_name, fixed_thresholds)
    else:
        if args.prepass_json is None:
            raise ValueError("quantile mode requires --prepass-json so quantile budgets are computed from the same offline subset.")
        prepass_payload = load_json(Path(args.prepass_json))
        prepass_records = prepass_payload["records"][: args.num_samples]
        quantile_info = compute_policy_assignments(prepass_records, args.budget_policy)
        assignment_map = {int(key): int(value) for key, value in quantile_info["assignments"].items()}
        prepass_by_index = {int(record["sample_index"]): record for record in prepass_records}
        policy_info = {
            key: value
            for key, value in quantile_info.items()
            if key != "assignments"
        }

    checkpoint = torch.load(args.checkpoint, weights_only=False)
    model = ResNet11().cuda()
    records: list[dict[str, Any]] = []

    for sample_index, (img_np, label) in enumerate(zip(images_np, labels)):
        total_start = time.perf_counter()
        pil_img = Image.fromarray(img_np)
        img_test = test_transform(pil_img).unsqueeze(0)
        model.load_state_dict(checkpoint["state_dict"])

        gate_start = time.perf_counter()
        before_stats = forward_single_metrics(model, img_test, args.timesteps)
        gate_time_sec = time.perf_counter() - gate_start
        if args.budget_policy == FIXED_ENTROPY_POLICY:
            assert fixed_thresholds is not None
            budget_m = budget_from_entropy(float(before_stats["entropy"]), fixed_thresholds)
        else:
            budget_m = int(assignment_map[sample_index])

        if budget_m > 0:
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
            images = torch.stack([augmix(pil_img) for _ in range(budget_m)]).cuda()
            adapt_start = time.perf_counter()
            model.eval()
            _, feature_map = net_forward(model, images, args.timesteps, phase="train")
            loss = einsum(feature_map)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.reset_()
            pred_after = predict_single(model, img_test, args.timesteps)
            adapt_time_sec = time.perf_counter() - adapt_start
            loss_value = float(loss.item())
            del optimizer
            del images
            del feature_map
            del loss
        else:
            pred_after = int(before_stats["pred"])
            adapt_time_sec = 0.0
            loss_value = None

        total_time_sec = time.perf_counter() - total_start
        pred_before = int(before_stats["pred"])
        correct_before = pred_before == int(label)
        correct_after = pred_after == int(label)
        record = {
            "sample_index": sample_index,
            "label": int(label),
            "corruption": args.corruption,
            "severity": int(args.severity),
            "seed": int(args.seed),
            "budget_policy": args.budget_policy,
            "fixed_name": args.fixed_name if args.budget_policy == FIXED_ENTROPY_POLICY else None,
            "budget_M": budget_m,
            "budget_bucket": f"M={budget_m}",
            "pred_before": pred_before,
            "correct_before": bool(correct_before),
            "entropy_before": float(before_stats["entropy"]),
            "max_probability_before": float(before_stats["max_probability"]),
            "margin_before": float(before_stats["margin"]),
            "pred_after": int(pred_after),
            "correct_after": bool(correct_after),
            "transition": transition_label(correct_before, correct_after),
            "adapted_or_skipped": "adapted" if budget_m > 0 else "skipped",
            "loss_train": loss_value,
            "gate_time_sec": gate_time_sec,
            "adapt_time_sec": adapt_time_sec,
            "total_time_sec": total_time_sec,
            "prepass_entropy": float(prepass_by_index[sample_index]["entropy"]) if sample_index in prepass_by_index else None,
            "prepass_predicted_class": int(prepass_by_index[sample_index]["predicted_class"]) if sample_index in prepass_by_index else None,
            "prepass_correct": bool(prepass_by_index[sample_index]["correct"]) if sample_index in prepass_by_index else None,
            "prepass_forward_time_sec": float(prepass_by_index[sample_index].get("forward_time_sec", 0.0)) if sample_index in prepass_by_index else None,
        }
        records.append(record)

        del img_test
        del pil_img
        torch.cuda.empty_cache()
        gc.collect()

    summary = compute_summary(records, policy_info)
    payload = {
        "protocol": {
            "dataset": "CIFAR-10-C",
            "track": "r11",
            "corruption": args.corruption,
            "severity": int(args.severity),
            "num_samples": int(args.num_samples),
            "seed": int(args.seed),
            "budget_policy": args.budget_policy,
            "fixed_name": args.fixed_name if args.budget_policy == FIXED_ENTROPY_POLICY else None,
            "fixed_thresholds": (
                {
                    "tau0": float(fixed_thresholds[0]),
                    "tau1": float(fixed_thresholds[1]),
                    "tau2": float(fixed_thresholds[2]),
                }
                if fixed_thresholds is not None
                else None
            ),
            "timesteps": int(args.timesteps),
            "lr": float(args.lr),
            "checkpoint_path": os.path.abspath(args.checkpoint),
            "prepass_json": os.path.abspath(args.prepass_json) if args.prepass_json else None,
            "locked_repo_style_semantics": {
                "samplewise_checkpoint_reload": True,
                "adaptation_time_eval_mode": True,
                "one_step_sgd": True,
                "core_space_loss_unchanged": True,
                "samplewise_budget_M": True,
            },
            "preprocessing": normalize_summary(),
            "offline_quantile_caveat": (
                "Quantile boundaries are computed from the same evaluation subset and used only as an offline "
                "diagnostic / upper-bound policy in Phase 2."
                if args.budget_policy != FIXED_ENTROPY_POLICY
                else None
            ),
            "fixed_threshold_caveat": (
                "Fixed thresholds are derived from prior Phase 2 Q50 analysis and applied sample-wise without "
                "label use during gating."
                if args.budget_policy == FIXED_ENTROPY_POLICY
                else None
            ),
        },
        "summary": summary,
        "policy_assignment": policy_info,
        "quantile_assignment": (
            {
                key: value
                for key, value in quantile_info.items()
                if key != "assignments"
            }
            if quantile_info is not None
            else None
        ),
        "fixed_policy": policy_info if args.budget_policy == FIXED_ENTROPY_POLICY else None,
        "records": records,
    }

    save_json(Path(args.output_json), payload)
    if args.output_sample_log:
        write_csv(
            Path(args.output_sample_log),
            records,
            [
                "sample_index",
                "label",
                "corruption",
                "severity",
                "seed",
                "budget_policy",
                "fixed_name",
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
            ],
        )

    print(json.dumps({"output_json": args.output_json, "accuracy_after": summary["accuracy_after"], "avg_M": summary["avg_M"]}, indent=2))


if __name__ == "__main__":
    main()
