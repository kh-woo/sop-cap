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
LOG_NUM_CLASSES = math.log(10.0)
SATURATION_TIEBREAK_TEMPORAL = "saturation_tiebreak_temporal"
HYBRID_SCORE_Q50 = "hybrid_score_Q50_lambda0p5"
HYBRID_BUDGETS = [0, 8, 16, 32]
HYBRID_RATIOS = [0.50, 0.25, 0.15, 0.10]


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


def std(values: list[float]) -> float | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.std(arr))


def normalize_summary() -> dict[str, Any]:
    normalize = test_transform.transforms[1]
    return {
        "transform": "ToTensor + Normalize",
        "mean": list(normalize.mean),
        "std": list(normalize.std),
    }


def parse_float_triplet(text: str | None, arg_name: str) -> tuple[float, float, float]:
    if not text:
        raise ValueError(f"{arg_name} requires three comma-separated floats")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{arg_name} must contain exactly three comma-separated floats")
    values = tuple(float(part) for part in parts)
    if not (values[0] < values[1] < values[2]):
        raise ValueError(f"{arg_name} must satisfy strictly increasing order, got {values}")
    return values


def parse_float_pair(text: str | None, arg_name: str) -> tuple[float, float]:
    if not text:
        raise ValueError(f"{arg_name} requires two comma-separated floats")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"{arg_name} must contain exactly two comma-separated floats")
    values = tuple(float(part) for part in parts)
    if not (values[0] < values[1]):
        raise ValueError(f"{arg_name} must satisfy a < b, got {values}")
    return values


def compute_output_statistics(output: torch.Tensor) -> dict[str, float | int]:
    probs = torch.softmax(output, dim=1)
    top2_probs, top2_idx = torch.topk(probs, k=2, dim=1)
    entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=1)).item())
    max_probability = float(top2_probs[:, 0].item())
    top1_probability = max_probability
    top2_probability = float(top2_probs[:, 1].item())
    margin = float((top2_probs[:, 0] - top2_probs[:, 1]).item())
    pred = int(top2_idx[:, 0].item())
    return {
        "pred": pred,
        "entropy": entropy,
        "max_probability": max_probability,
        "top1_probability": top1_probability,
        "top2_probability": top2_probability,
        "margin": margin,
    }


def poisson_encode(img: torch.Tensor) -> torch.Tensor:
    rand_num = torch.rand_like(img).cuda()
    poisson_input = (torch.abs(img) > rand_num).float()
    return torch.mul(poisson_input, torch.sign(img))


@torch.no_grad()
def forward_temporal_metrics(model: ResNet11, img_tensor: torch.Tensor, timesteps: int) -> dict[str, float | int]:
    model.eval()
    img_cuda = img_tensor.cuda()
    temporal_outputs: list[torch.Tensor] = []
    last_poisson = None
    for _ in range(max(timesteps - 1, 0)):
        last_poisson = poisson_encode(img_cuda)
        output, _ = model(last_poisson)
        temporal_outputs.append(output.detach())
    if last_poisson is None:
        last_poisson = poisson_encode(img_cuda)
    final_output, _ = model(last_poisson)
    temporal_outputs.append(final_output.detach())
    final_stats = compute_output_statistics(final_output)
    temporal_entropies = []
    temporal_margins = []
    temporal_preds = []
    for output in temporal_outputs:
        step_stats = compute_output_statistics(output)
        temporal_entropies.append(float(step_stats["entropy"]))
        temporal_margins.append(float(step_stats["margin"]))
        temporal_preds.append(int(step_stats["pred"]))
    final_pred = int(final_stats["pred"])
    flip_rate = float(sum(pred != final_pred for pred in temporal_preds) / len(temporal_preds))
    model.reset_()
    return {
        **final_stats,
        "H_norm": float(final_stats["entropy"]) / LOG_NUM_CLASSES,
        "temporal_pred_flip_rate": flip_rate,
        "temporal_entropy_std": std(temporal_entropies),
        "temporal_margin_std": std(temporal_margins),
    }


@torch.no_grad()
def predict_final(model: ResNet11, img_tensor: torch.Tensor, timesteps: int) -> int:
    model.eval()
    output, _ = net_forward(model, img_tensor.cuda(), timesteps, phase="test")
    pred = int(output.argmax(dim=1).item())
    model.reset_()
    return pred


def is_saturated(H_norm: float, max_probability: float, margin: float, saturation_rule: str) -> bool:
    if saturation_rule == "entropy_only":
        return H_norm >= 0.99
    return H_norm >= 0.99 and max_probability <= 0.12 and margin <= 0.02


def entropy_fixed_budget(entropy: float, thresholds: tuple[float, float, float]) -> int:
    tau0, tau1, tau2 = thresholds
    if entropy < tau0:
        return 0
    if entropy < tau1:
        return 8
    if entropy < tau2:
        return 16
    return 32


def temporal_tiebreak_budget(temporal_pred_flip_rate: float, thresholds: tuple[float, float]) -> int:
    tau_lo, tau_hi = thresholds
    if temporal_pred_flip_rate < tau_lo:
        return 8
    if temporal_pred_flip_rate < tau_hi:
        return 16
    return 32


def compute_quantile_assignments(
    records: list[dict[str, Any]],
    score_key: str,
    budgets: list[int],
    ratios: list[float],
) -> dict[str, Any]:
    num_samples = len(records)
    counts = [int(math.floor(ratios[i] * num_samples)) for i in range(len(ratios) - 1)]
    counts.append(num_samples - sum(counts))
    ordered = sorted(
        (
            {
                "sample_index": int(record["sample_index"]),
                "score": float(record[score_key]),
            }
            for record in records
        ),
        key=lambda row: (row["score"], row["sample_index"]),
    )
    assignments: dict[int, int] = {}
    bucket_rows = []
    start = 0
    for bucket_idx, (count, budget) in enumerate(zip(counts, budgets)):
        end = start + count
        bucket_items = ordered[start:end]
        for item in bucket_items:
            assignments[int(item["sample_index"])] = int(budget)
        lower_score = None if not bucket_items else float(bucket_items[0]["score"])
        upper_score = None if not bucket_items else float(bucket_items[-1]["score"])
        bucket_rows.append(
            {
                "bucket_index": bucket_idx,
                "budget_M": budget,
                "count": count,
                "ratio": count / num_samples,
                "lower_score": lower_score,
                "upper_score": upper_score,
            }
        )
        start = end
    return {
        "num_samples": num_samples,
        "score_key": score_key,
        "budget_counts": {str(b): c for b, c in zip(budgets, counts)},
        "bucket_rows": bucket_rows,
        "assignments": assignments,
        "score_stats": {
            "min": float(min(item["score"] for item in ordered)),
            "max": float(max(item["score"] for item in ordered)),
            "p25": float(np.percentile([item["score"] for item in ordered], 25)),
            "p50": float(np.percentile([item["score"] for item in ordered], 50)),
            "p75": float(np.percentile([item["score"] for item in ordered], 75)),
            "p90": float(np.percentile([item["score"] for item in ordered], 90)),
            "p95": float(np.percentile([item["score"] for item in ordered], 95)),
        },
    }


def transition_label(correct_before: bool, correct_after: bool) -> str:
    return ("C" if correct_before else "W") + ("C" if correct_after else "W")


def compute_summary(
    records: list[dict[str, Any]],
    method: str,
    method_info: dict[str, Any],
) -> dict[str, Any]:
    counts = {"CC": 0, "CW": 0, "WC": 0, "WW": 0}
    budget_counts = {0: 0, 8: 0, 16: 0, 32: 0}
    total_times = []
    gate_times = []
    adapt_times = []
    temporal_rates = []
    temporal_by_budget: dict[int, list[float]] = {0: [], 8: [], 16: [], 32: []}
    accuracy_before_sum = 0
    accuracy_after_sum = 0
    saturation_count = 0
    temporal_tiebreak_count = 0

    for record in records:
        counts[record["transition"]] += 1
        budget_m = int(record["budget_M"])
        budget_counts[budget_m] += 1
        accuracy_before_sum += int(bool(record["correct_before"]))
        accuracy_after_sum += int(bool(record["correct_after"]))
        total_times.append(float(record["total_time_sec"]))
        gate_times.append(float(record["gate_time_sec"]))
        adapt_times.append(float(record["adapt_time_sec"]))
        temporal_rate = float(record["temporal_pred_flip_rate"])
        temporal_rates.append(temporal_rate)
        temporal_by_budget[budget_m].append(temporal_rate)
        saturation_count += int(bool(record["saturated"]))
        temporal_tiebreak_count += int(record["budget_source"] == "temporal_tiebreak")

    num_samples = len(records)
    avg_m = sum(int(record["budget_M"]) for record in records) / num_samples
    summary = {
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
        "saturation_count": saturation_count,
        "saturation_ratio": saturation_count / num_samples,
        "temporal_tiebreak_count": temporal_tiebreak_count,
        "temporal_tiebreak_ratio": temporal_tiebreak_count / num_samples,
        "mean_temporal_pred_flip_rate": mean(temporal_rates),
        "mean_temporal_pred_flip_rate_M0": mean(temporal_by_budget[0]),
        "mean_temporal_pred_flip_rate_M8": mean(temporal_by_budget[8]),
        "mean_temporal_pred_flip_rate_M16": mean(temporal_by_budget[16]),
        "mean_temporal_pred_flip_rate_M32": mean(temporal_by_budget[32]),
        "CC": counts["CC"],
        "CW": counts["CW"],
        "WC": counts["WC"],
        "WW": counts["WW"],
        "harmed_count": counts["CW"],
        "rescued_count": counts["WC"],
        "net_rescue": counts["WC"] - counts["CW"],
        "harmed_rate": counts["CW"] / num_samples,
        "rescued_rate": counts["WC"] / num_samples,
        "method_info": method_info,
    }
    if method == HYBRID_SCORE_Q50:
        summary["hybrid_boundaries"] = method_info.get("hybrid_boundaries")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repo-style temporal adaptive-budget helper for Phase 5")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--corruption", required=True)
    parser.add_argument("--severity", default=5, type=int)
    parser.add_argument("--num-samples", default=1000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--budget-policy",
        required=True,
        choices=[SATURATION_TIEBREAK_TEMPORAL, HYBRID_SCORE_Q50],
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-sample-log", default=None)
    parser.add_argument("--timesteps", default=30, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--saturation-rule", default="strict", choices=["strict", "entropy_only"])
    parser.add_argument("--fixed-thresholds", default="0.5807385772,1.2338459194,1.8426620960")
    parser.add_argument("--temporal-tiebreak-thresholds", default="0.25,0.60")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the released r11 code hardcodes .cuda() calls.")

    set_seed(args.seed)
    images_np, labels = load_cifar10c(args.data_root, args.corruption, args.severity)
    images_np = images_np[: args.num_samples]
    labels = labels[: args.num_samples]

    fixed_thresholds = parse_float_triplet(args.fixed_thresholds, "--fixed-thresholds")
    temporal_tiebreak_thresholds = parse_float_pair(args.temporal_tiebreak_thresholds, "--temporal-tiebreak-thresholds")

    checkpoint = torch.load(args.checkpoint, weights_only=False)
    model = ResNet11().cuda()
    model.load_state_dict(checkpoint["state_dict"])

    prepass_records: list[dict[str, Any]] = []
    for sample_index, (img_np, label) in enumerate(zip(images_np, labels)):
        gate_start = time.perf_counter()
        img_test = test_transform(Image.fromarray(img_np)).unsqueeze(0)
        metrics = forward_temporal_metrics(model, img_test, args.timesteps)
        gate_time_sec = time.perf_counter() - gate_start
        pred_before = int(metrics["pred"])
        correct_before = pred_before == int(label)
        entropy = float(metrics["entropy"])
        max_probability = float(metrics["max_probability"])
        margin = float(metrics["margin"])
        H_norm = float(metrics["H_norm"])
        temporal_flip = float(metrics["temporal_pred_flip_rate"])
        temporal_entropy_std = float(metrics["temporal_entropy_std"] or 0.0)
        temporal_margin_std = float(metrics["temporal_margin_std"] or 0.0)
        saturated = is_saturated(H_norm, max_probability, margin, args.saturation_rule)
        hybrid_score = H_norm + 0.5 * temporal_flip
        prepass_records.append(
            {
                "sample_index": sample_index,
                "label": int(label),
                "pred_before": pred_before,
                "correct_before": bool(correct_before),
                "entropy_before": entropy,
                "max_probability_before": max_probability,
                "margin_before": margin,
                "H_norm": H_norm,
                "temporal_pred_flip_rate": temporal_flip,
                "temporal_entropy_std": temporal_entropy_std,
                "temporal_margin_std": temporal_margin_std,
                "saturated": bool(saturated),
                "hybrid_score": hybrid_score,
                "gate_time_sec": gate_time_sec,
            }
        )
        del img_test
        if (sample_index + 1) % 100 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    hybrid_info = None
    hybrid_assignments: dict[int, int] = {}
    if args.budget_policy == HYBRID_SCORE_Q50:
        hybrid_info = compute_quantile_assignments(prepass_records, "hybrid_score", HYBRID_BUDGETS, HYBRID_RATIOS)
        hybrid_assignments = {int(key): int(val) for key, val in hybrid_info["assignments"].items()}

    run_model = ResNet11().cuda()
    records: list[dict[str, Any]] = []
    for sample_index, (img_np, label) in enumerate(zip(images_np, labels)):
        pre = prepass_records[sample_index]
        total_start = time.perf_counter()
        pil_img = Image.fromarray(img_np)
        img_test = test_transform(pil_img).unsqueeze(0)
        run_model.load_state_dict(checkpoint["state_dict"])

        if args.budget_policy == SATURATION_TIEBREAK_TEMPORAL:
            if bool(pre["saturated"]):
                budget_source = "temporal_tiebreak"
                budget_m = temporal_tiebreak_budget(float(pre["temporal_pred_flip_rate"]), temporal_tiebreak_thresholds)
            else:
                budget_source = "entropy_fixed"
                budget_m = entropy_fixed_budget(float(pre["entropy_before"]), fixed_thresholds)
        else:
            budget_source = "hybrid_quantile"
            budget_m = int(hybrid_assignments[sample_index])

        if budget_m > 0:
            optimizer = torch.optim.SGD(run_model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
            images = torch.stack([augmix(pil_img) for _ in range(budget_m)]).cuda()
            adapt_start = time.perf_counter()
            run_model.eval()
            _, feature_map = net_forward(run_model, images, args.timesteps, phase="train")
            loss = einsum(feature_map)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            run_model.reset_()
            pred_after = predict_final(run_model, img_test, args.timesteps)
            adapt_time_sec = time.perf_counter() - adapt_start
            loss_train = float(loss.item())
            del optimizer
            del images
            del feature_map
            del loss
        else:
            pred_after = int(pre["pred_before"])
            adapt_time_sec = 0.0
            loss_train = None

        total_time_sec = time.perf_counter() - total_start
        correct_after = pred_after == int(label)
        record = {
            "sample_index": sample_index,
            "label": int(label),
            "corruption": args.corruption,
            "severity": int(args.severity),
            "seed": int(args.seed),
            "method": args.budget_policy,
            "budget_policy": args.budget_policy,
            "budget_M": int(budget_m),
            "budget_bucket": f"M={budget_m}",
            "budget_source": budget_source,
            "saturation_rule": args.saturation_rule,
            "saturated": bool(pre["saturated"]),
            "pred_before": int(pre["pred_before"]),
            "correct_before": bool(pre["correct_before"]),
            "entropy_before": float(pre["entropy_before"]),
            "max_probability_before": float(pre["max_probability_before"]),
            "margin_before": float(pre["margin_before"]),
            "H_norm": float(pre["H_norm"]),
            "temporal_pred_flip_rate": float(pre["temporal_pred_flip_rate"]),
            "temporal_entropy_std": float(pre["temporal_entropy_std"]),
            "temporal_margin_std": float(pre["temporal_margin_std"]),
            "hybrid_score": float(pre["hybrid_score"]),
            "pred_after": int(pred_after),
            "correct_after": bool(correct_after),
            "transition": transition_label(bool(pre["correct_before"]), bool(correct_after)),
            "adapted_or_skipped": "adapted" if budget_m > 0 else "skipped",
            "loss_train": loss_train,
            "gate_time_sec": float(pre["gate_time_sec"]),
            "adapt_time_sec": adapt_time_sec,
            "total_time_sec": total_time_sec,
        }
        records.append(record)
        del img_test
        del pil_img
        torch.cuda.empty_cache()
        gc.collect()

    method_info: dict[str, Any] = {
        "budget_policy": args.budget_policy,
        "fixed_thresholds": {
            "tau0": float(fixed_thresholds[0]),
            "tau1": float(fixed_thresholds[1]),
            "tau2": float(fixed_thresholds[2]),
        },
        "temporal_tiebreak_thresholds": {
            "tau_lo": float(temporal_tiebreak_thresholds[0]),
            "tau_hi": float(temporal_tiebreak_thresholds[1]),
        },
        "saturation_rule": args.saturation_rule,
    }
    if hybrid_info is not None:
        method_info["hybrid_boundaries"] = {
            "bucket_rows": hybrid_info["bucket_rows"],
            "score_stats": hybrid_info["score_stats"],
            "budget_counts": hybrid_info["budget_counts"],
            "lambda": 0.5,
        }

    summary = compute_summary(records, args.budget_policy, method_info)
    payload = {
        "protocol": {
            "dataset": "CIFAR-10-C",
            "track": "r11",
            "corruption": args.corruption,
            "severity": int(args.severity),
            "num_samples": int(args.num_samples),
            "seed": int(args.seed),
            "budget_policy": args.budget_policy,
            "timesteps": int(args.timesteps),
            "lr": float(args.lr),
            "checkpoint_path": os.path.abspath(args.checkpoint),
            "repo_style_semantics": {
                "samplewise_checkpoint_reload": True,
                "adaptation_time_eval_mode": True,
                "one_step_sgd": True,
                "core_space_loss_unchanged": True,
            },
            "preprocessing": normalize_summary(),
            "hybrid_offline_caveat": (
                "hybrid_score_Q50_lambda0p5 uses quantile boundaries computed on the same evaluation subset and "
                "is therefore an offline diagnostic, not yet an online deployable method."
                if args.budget_policy == HYBRID_SCORE_Q50
                else None
            ),
        },
        "summary": summary,
        "method_info": method_info,
        "prepass_records": prepass_records,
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
                "method",
                "budget_policy",
                "budget_M",
                "budget_bucket",
                "budget_source",
                "saturation_rule",
                "saturated",
                "pred_before",
                "correct_before",
                "entropy_before",
                "max_probability_before",
                "margin_before",
                "H_norm",
                "temporal_pred_flip_rate",
                "temporal_entropy_std",
                "temporal_margin_std",
                "hybrid_score",
                "pred_after",
                "correct_after",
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
                "saturation_ratio": summary["saturation_ratio"],
                "temporal_tiebreak_ratio": summary["temporal_tiebreak_ratio"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
