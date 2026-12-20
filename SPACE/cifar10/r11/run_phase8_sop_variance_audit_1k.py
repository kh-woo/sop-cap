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
import shutil
import sys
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
from model import ResNet11


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = BASE_DIR.parents[2] / "data" / "CIFAR-10-C"
DEFAULT_CHECKPOINT = BASE_DIR / "model_bestT1_cifar10_r11.pth.tar"
DEFAULT_RAW_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase8_sop_variance_audit_1k_seed0"
DEFAULT_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase8_sop_variance_audit_1k_seed0"
DEFAULT_OVERADAPT_DIR = BASE_DIR / "experiment_logs" / "overadaptation_analysis_1k_seed0"
CORRUPTIONS = ["shot_noise", "motion_blur", "fog", "contrast"]
CORRUPTION_FAMILY = {
    "shot_noise": "noise",
    "motion_blur": "blur",
    "fog": "weather",
    "contrast": "digital",
}
SELECTED_LAYER_KEYS = {
    "layer1": "lif11",
    "middle_layer": "lif3",
    "last_layer": "lif6",
}
HOOK_LAYER_GETTERS = [
    ("lif11", lambda model: model.lif11[0]),
    ("lif21", lambda model: model.lif21[0]),
    ("lif2", lambda model: model.lif2[0]),
    ("lif31", lambda model: model.lif31[0]),
    ("lif3", lambda model: model.lif3[0]),
    ("lif41", lambda model: model.lif41[0]),
    ("lif4", lambda model: model.lif4[0]),
    ("lif51", lambda model: model.lif51[0]),
    ("lif5", lambda model: model.lif5[0]),
    ("lif6", lambda model: model.lif6[0]),
]
EPS = 1e-8
NUM_CLASSES = 10
SOP_PROXY_TYPE = "spike_count_x_downstream_fanout_proxy"
SOP_SIGNALS = [
    "sop_proxy_total",
    "total_spike_count",
    "spike_activity_mean",
    "spike_activity_std",
    "spike_sparsity_ratio",
    "active_unit_ratio",
    "temporal_pred_flip_rate",
]
CORRELATION_TARGETS = [
    "entropy",
    "entropy_norm",
    "max_probability",
    "margin",
    "correct",
    "temporal_pred_flip_rate",
]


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


def load_json(path: Path) -> Any:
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "N/A"
        return f"{value:.{digits}f}"
    return str(value)


def md_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(key, "")) for key, _ in columns) + " |")
    return "\n".join([header, sep] + body)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean(values: list[float]) -> float | None:
    return float(np.mean(np.asarray(values, dtype=np.float64))) if values else None


def std(values: list[float]) -> float | None:
    return float(np.std(np.asarray(values, dtype=np.float64))) if values else None


def coeff_var(values: list[float]) -> float | None:
    if not values:
        return None
    mean_val = mean(values)
    std_val = std(values)
    if mean_val is None or std_val is None or abs(mean_val) < 1e-12:
        return None
    return std_val / mean_val


def safe_ratio(num: float | int | None, denom: float | int | None) -> float | None:
    if num is None or denom is None or abs(float(denom)) < 1e-12:
        return None
    return float(num) / float(denom)


def pearson_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def spearman_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return None
    x_rank = np.argsort(np.argsort(x_arr)).astype(np.float64)
    y_rank = np.argsort(np.argsort(y_arr)).astype(np.float64)
    if np.std(x_rank) < 1e-12 or np.std(y_rank) < 1e-12:
        return None
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def to_git_bash_path(path: str | Path) -> str:
    path_str = str(path).replace("\\", "/")
    if len(path_str) >= 2 and path_str[1] == ":":
        return f"/{path_str[0].lower()}{path_str[2:]}"
    return path_str


def poisson_encode(img: torch.Tensor) -> torch.Tensor:
    rand_num = torch.rand_like(img)
    poisson_input = (torch.abs(img) > rand_num).float()
    return torch.mul(poisson_input, torch.sign(img))


def compute_output_stats(output: torch.Tensor) -> dict[str, float | int]:
    probs = torch.softmax(output, dim=1)
    top2_probs, top2_idx = torch.topk(probs, k=2, dim=1)
    entropy = float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=1)).item())
    top1_probability = float(top2_probs[:, 0].item())
    margin = float((top2_probs[:, 0] - top2_probs[:, 1]).item())
    pred = int(top2_idx[:, 0].item())
    return {
        "pred": pred,
        "entropy": entropy,
        "max_probability": top1_probability,
        "margin": margin,
    }


class TensorAccumulator:
    def __init__(self) -> None:
        self.sum = 0.0
        self.sumsq = 0.0
        self.count = 0
        self.zero_count = 0
        self.min = math.inf
        self.max = -math.inf

    def update(self, tensor: torch.Tensor) -> None:
        vals = tensor.detach().float().abs()
        if vals.numel() == 0:
            return
        self.sum += float(vals.sum().item())
        self.sumsq += float((vals * vals).sum().item())
        self.count += int(vals.numel())
        self.zero_count += int((vals <= EPS).sum().item())
        self.min = min(self.min, float(vals.min().item()))
        self.max = max(self.max, float(vals.max().item()))

    def mean(self) -> float | None:
        return None if self.count == 0 else self.sum / self.count

    def std(self) -> float | None:
        if self.count == 0:
            return None
        mean_val = self.sum / self.count
        variance = max(self.sumsq / self.count - mean_val * mean_val, 0.0)
        return math.sqrt(variance)

    def sparsity_ratio(self) -> float | None:
        return None if self.count == 0 else self.zero_count / self.count

    def nonzero_count(self) -> int:
        return max(self.count - self.zero_count, 0)


def build_layer_proxy_weights(model: ResNet11) -> tuple[dict[str, float], list[str]]:
    def conv_weight(conv: torch.nn.Conv2d) -> float:
        kernel = conv.kernel_size[0] * conv.kernel_size[1]
        return float(conv.out_channels * kernel)

    def linear_weight(fc: torch.nn.Linear) -> float:
        return float(fc.out_features)

    weights = {
        "lif11": conv_weight(model.cnn21) + conv_weight(model.shortcut1[0]),
        "lif21": conv_weight(model.cnn22),
        "lif2": conv_weight(model.cnn31) + conv_weight(model.shortcut2[0]),
        "lif31": conv_weight(model.cnn32),
        "lif3": conv_weight(model.cnn41) + conv_weight(model.shortcut3[0]),
        "lif41": conv_weight(model.cnn42),
        "lif4": conv_weight(model.cnn51),
        "lif51": conv_weight(model.cnn52),
        "lif5": linear_weight(model.fc0),
        "lif6": linear_weight(model.fc1),
    }
    notes = [
        "Proxy uses exact spike counts from fire LIFNode outputs and approximate downstream fanout weights.",
        "Conv fanout weight = out_channels x kernel_area of the next weighted layer receiving that spike tensor.",
        "Residual 1x1 shortcut fanout is included for lif11/lif2/lif3 where the same spike tensor feeds a weighted shortcut.",
        "shortcut4 is average pooling, so it is excluded from the weighted SOP proxy because it is not a learned synaptic op.",
        "lif11 feeds avgpool+IF before downstream convs, so the layer1 SOP term remains a proxy rather than exact synaptic count.",
    ]
    return weights, notes


class ActivityHookRecorder:
    def __init__(self, model: ResNet11, timesteps: int, fanout_weights: dict[str, float]) -> None:
        self.model = model
        self.timesteps = timesteps
        self.fanout_weights = fanout_weights
        self.handles: list[Any] = []
        self._install_hooks()
        self.reset_sample()

    def _install_hooks(self) -> None:
        for layer_key, getter in HOOK_LAYER_GETTERS:
            module = getter(self.model)
            self.handles.append(module.register_forward_hook(self._make_hook(layer_key)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def reset_sample(self) -> None:
        self.current_step = 0
        self.global_acc = TensorAccumulator()
        self.layer_acc = {layer_key: TensorAccumulator() for layer_key, _ in HOOK_LAYER_GETTERS}
        self.step_activity_sum = [0.0 for _ in range(self.timesteps)]
        self.step_activity_count = [0 for _ in range(self.timesteps)]
        self.step_spike_count = [0 for _ in range(self.timesteps)]
        self.ever_active: dict[str, torch.Tensor] = {}

    def begin_step(self, step_index: int) -> None:
        self.current_step = step_index

    def _make_hook(self, layer_key: str):
        def hook(_module: Any, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            vals = output.detach().float().abs()
            self.global_acc.update(vals)
            self.layer_acc[layer_key].update(vals)
            self.step_activity_sum[self.current_step] += float(vals.sum().item())
            self.step_activity_count[self.current_step] += int(vals.numel())
            self.step_spike_count[self.current_step] += int((vals > EPS).sum().item())
            active_mask = (vals > EPS).detach().cpu()
            if layer_key not in self.ever_active:
                self.ever_active[layer_key] = active_mask
            else:
                self.ever_active[layer_key] |= active_mask

        return hook

    def build_sample_stats(self) -> dict[str, float | int | str | None]:
        per_step_means = [
            (step_sum / step_count) if step_count > 0 else 0.0
            for step_sum, step_count in zip(self.step_activity_sum, self.step_activity_count)
        ]
        total_spike_count = 0
        sop_proxy_total = 0.0
        ever_active_units = 0
        total_units = 0
        selected_rows: dict[str, float | int | None] = {}
        for name, layer_key in SELECTED_LAYER_KEYS.items():
            acc = self.layer_acc[layer_key]
            spike_count = acc.nonzero_count()
            sop_proxy = spike_count * self.fanout_weights[layer_key]
            selected_rows[f"{name}_sop_proxy"] = float(sop_proxy)
            selected_rows[f"{name}_spike_count"] = int(spike_count)
            selected_rows[f"{name}_sparsity_ratio"] = acc.sparsity_ratio()
            selected_rows[f"{name}_spike_activity_mean"] = acc.mean()

        for layer_key, acc in self.layer_acc.items():
            spike_count = acc.nonzero_count()
            total_spike_count += spike_count
            sop_proxy_total += spike_count * self.fanout_weights[layer_key]

        for mask in self.ever_active.values():
            ever_active_units += int(mask.sum().item())
            total_units += int(mask.numel())

        early_end = max(1, self.timesteps // 3)
        late_start = max(0, self.timesteps - early_end)
        early_spikes = sum(self.step_spike_count[:early_end])
        late_spikes = sum(self.step_spike_count[late_start:])

        return {
            "sop_proxy_type": SOP_PROXY_TYPE,
            "sop_proxy_total": float(sop_proxy_total),
            "total_spike_count": int(total_spike_count),
            "spike_activity_mean": self.global_acc.mean(),
            "spike_activity_std": self.global_acc.std(),
            "spike_sparsity_ratio": self.global_acc.sparsity_ratio(),
            "active_unit_ratio": None if total_units == 0 else ever_active_units / total_units,
            "spike_activity_temporal_mean": mean(per_step_means),
            "spike_activity_temporal_std": std(per_step_means),
            "early_spike_ratio": safe_ratio(early_spikes, total_spike_count),
            "late_spike_ratio": safe_ratio(late_spikes, total_spike_count),
            **selected_rows,
        }


def build_model(checkpoint_path: str) -> ResNet11:
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = ResNet11().cuda()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def log_sop_for_sample(
    model: ResNet11,
    recorder: ActivityHookRecorder,
    img_tensor: torch.Tensor,
    label: int,
    timesteps: int,
) -> dict[str, Any]:
    recorder.reset_sample()
    model.reset_()
    img_cuda = img_tensor.cuda()
    temporal_entropies: list[float] = []
    temporal_margins: list[float] = []
    temporal_preds: list[int] = []
    final_stats: dict[str, Any] | None = None

    with torch.no_grad():
        for step_idx in range(timesteps):
            recorder.begin_step(step_idx)
            poisson_input = poisson_encode(img_cuda)
            output, _feature_map = model(poisson_input)
            step_stats = compute_output_stats(output)
            temporal_entropies.append(float(step_stats["entropy"]))
            temporal_margins.append(float(step_stats["margin"]))
            temporal_preds.append(int(step_stats["pred"]))
            final_stats = step_stats
        model.reset_()

    assert final_stats is not None
    final_pred = int(final_stats["pred"])
    pred_flip_rate = float(sum(pred != final_pred for pred in temporal_preds) / len(temporal_preds))
    spike_stats = recorder.build_sample_stats()
    entropy = float(final_stats["entropy"])
    return {
        "predicted_class": final_pred,
        "correct": int(final_pred == int(label)),
        "entropy": entropy,
        "entropy_norm": entropy / math.log(NUM_CLASSES),
        "max_probability": float(final_stats["max_probability"]),
        "margin": float(final_stats["margin"]),
        "temporal_pred_flip_rate": pred_flip_rate,
        "temporal_entropy_std": std(temporal_entropies),
        "temporal_margin_std": std(temporal_margins),
        **spike_stats,
    }


def load_transition_map(overadapt_dir: Path, severities: list[int], seed: int) -> tuple[dict[tuple[str, int, int], dict[str, Any]], list[dict[str, Any]]]:
    transition_path = overadapt_dir / "overadaptation_sample_log.csv"
    manifest_rows: list[dict[str, Any]] = []
    transition_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    if not transition_path.exists():
        manifest_rows.append(
            {
                "artifact": str(transition_path),
                "status": "missing",
                "matched_rows": 0,
                "note": "Over-adaptation sample log not found.",
            }
        )
        return transition_map, manifest_rows

    rows = read_csv_rows(transition_path)
    matched = 0
    for row in rows:
        if row.get("method") != "repo_style_space":
            continue
        severity = int(row["severity"])
        if severity not in severities or int(row["seed"]) != seed:
            continue
        key = (row["corruption"], severity, int(row["sample_index"]))
        transition_map[key] = {
            "transition": row["transition"],
            "correct_before": int(row["correct_before"] == "True"),
            "correct_after": int(row["correct_after"] == "True"),
            "pred_before": int(row["pred_before"]),
            "pred_after": int(row["pred_after"]),
        }
        matched += 1
    manifest_rows.append(
        {
            "artifact": str(transition_path),
            "status": "success",
            "matched_rows": matched,
            "note": "Joined repo_style_space CC/CW/WC/WW labels where severity/seed were compatible.",
        }
    )
    return transition_map, manifest_rows


def distribution_row(scope_type: str, corruption: str, severity: int | None, family: str, signal: str, values: list[float]) -> dict[str, Any]:
    p10 = percentile(values, 10)
    p90 = percentile(values, 90)
    p50 = percentile(values, 50)
    p95 = percentile(values, 95)
    return {
        "scope_type": scope_type,
        "corruption": corruption,
        "severity": severity,
        "family": family,
        "signal": signal,
        "count": len(values),
        "mean": mean(values),
        "std": std(values),
        "cv": coeff_var(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "p05": percentile(values, 5),
        "p25": percentile(values, 25),
        "p50": p50,
        "p75": percentile(values, 75),
        "p95": p95,
        "p95_over_p50": safe_ratio(p95, p50),
        "p90_over_p10": safe_ratio(p90, p10),
    }


def build_distribution_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    severities = sorted({int(row["severity"]) for row in rows})

    def add_scope(scope_type: str, scope_rows: list[dict[str, Any]], corruption: str, severity: int | None, family: str) -> None:
        for signal in SOP_SIGNALS:
            values = [float(row[signal]) for row in scope_rows if row.get(signal) is not None]
            if values:
                summary_rows.append(distribution_row(scope_type, corruption, severity, family, signal, values))

    add_scope("overall", rows, "overall", None, "overall")
    for severity in severities:
        sev_rows = [row for row in rows if int(row["severity"]) == severity]
        add_scope("severity", sev_rows, "all", severity, "all")
    for corruption in CORRUPTIONS:
        corr_rows = [row for row in rows if row["corruption"] == corruption]
        add_scope("corruption", corr_rows, corruption, None, CORRUPTION_FAMILY[corruption])
        for severity in severities:
            scoped_rows = [row for row in corr_rows if int(row["severity"]) == severity]
            add_scope("corruption_severity", scoped_rows, corruption, severity, CORRUPTION_FAMILY[corruption])
    for family in sorted(set(CORRUPTION_FAMILY.values())):
        fam_rows = [row for row in rows if CORRUPTION_FAMILY[str(row["corruption"])] == family]
        add_scope("family", fam_rows, "all", None, family)
    return summary_rows


def build_correlation_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scopes: list[tuple[str, str, int | None, list[dict[str, Any]]]] = [("overall", "overall", None, rows)]
    severities = sorted({int(row["severity"]) for row in rows})
    for corruption in CORRUPTIONS:
        for severity in severities:
            scoped = [row for row in rows if row["corruption"] == corruption and int(row["severity"]) == severity]
            scopes.append(("corruption_severity", corruption, severity, scoped))

    summary_rows: list[dict[str, Any]] = []
    signals = [
        "sop_proxy_total",
        "total_spike_count",
        "spike_activity_mean",
        "spike_sparsity_ratio",
        "active_unit_ratio",
        "layer1_sop_proxy",
        "middle_layer_sop_proxy",
        "last_layer_sop_proxy",
    ]
    for scope_type, corruption, severity, scoped_rows in scopes:
        for signal in signals:
            for target in CORRELATION_TARGETS:
                pairs = [
                    (float(row[signal]), float(row[target]))
                    for row in scoped_rows
                    if row.get(signal) is not None and row.get(target) is not None
                ]
                x = [p[0] for p in pairs]
                y = [p[1] for p in pairs]
                pearson = pearson_corr(x, y)
                spearman = spearman_corr(x, y)
                summary_rows.append(
                    {
                        "scope_type": scope_type,
                        "corruption": corruption,
                        "severity": severity,
                        "signal": signal,
                        "target": target,
                        "count": len(pairs),
                        "pearson": pearson,
                        "spearman": spearman,
                        "abs_pearson": None if pearson is None else abs(pearson),
                        "abs_spearman": None if spearman is None else abs(spearman),
                        "correlation_backend": "numpy rank/corrcoef",
                    }
                )
    return summary_rows


def build_entropy_bin_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    severities = sorted({int(row["severity"]) for row in rows})
    for corruption in CORRUPTIONS:
        for severity in severities:
            scoped_rows = [row for row in rows if row["corruption"] == corruption and int(row["severity"]) == severity]
            if not scoped_rows:
                continue
            entropies = [float(row["entropy"]) for row in scoped_rows]
            q50 = percentile(entropies, 50) or 0.0
            q75 = percentile(entropies, 75) or 0.0
            q90 = percentile(entropies, 90) or 0.0
            grouped: dict[str, list[float]] = defaultdict(list)
            for row in scoped_rows:
                entropy = float(row["entropy"])
                if entropy < q50:
                    label = "bottom50"
                elif entropy < q75:
                    label = "q50_75"
                elif entropy < q90:
                    label = "q75_90"
                else:
                    label = "top10"
                grouped[label].append(float(row["sop_proxy_total"]))
            for bin_label in ["bottom50", "q50_75", "q75_90", "top10"]:
                values = grouped.get(bin_label, [])
                out_rows.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "entropy_bin": bin_label,
                        "count": len(values),
                        "mean_sop": mean(values),
                        "std_sop": std(values),
                        "cv_sop": coeff_var(values),
                        "p50_sop": percentile(values, 50),
                        "p95_sop": percentile(values, 95),
                    }
                )
    return out_rows


def build_correctness_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    severities = sorted({int(row["severity"]) for row in rows})
    for corruption in CORRUPTIONS:
        for severity in severities:
            scoped_rows = [row for row in rows if row["corruption"] == corruption and int(row["severity"]) == severity]
            if not scoped_rows:
                continue
            for group_name, selector in [
                ("correct", lambda row: int(row["correct"]) == 1),
                ("wrong", lambda row: int(row["correct"]) == 0),
            ]:
                values = [float(row["sop_proxy_total"]) for row in scoped_rows if selector(row)]
                out_rows.append(
                    {
                        "group_type": "correctness",
                        "corruption": corruption,
                        "severity": severity,
                        "group_name": group_name,
                        "count": len(values),
                        "mean_sop": mean(values),
                        "std_sop": std(values),
                        "cv_sop": coeff_var(values),
                        "p50_sop": percentile(values, 50),
                        "p95_sop": percentile(values, 95),
                    }
                )
            transitions = [row for row in scoped_rows if row.get("transition")]
            if transitions:
                for transition in ["CC", "CW", "WC", "WW"]:
                    values = [float(row["sop_proxy_total"]) for row in transitions if row.get("transition") == transition]
                    out_rows.append(
                        {
                            "group_type": "transition",
                            "corruption": corruption,
                            "severity": severity,
                            "group_name": transition,
                            "count": len(values),
                            "mean_sop": mean(values),
                            "std_sop": std(values),
                            "cv_sop": coeff_var(values),
                            "p50_sop": percentile(values, 50),
                            "p95_sop": percentile(values, 95),
                        }
                    )
    return out_rows


def build_layerwise_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    severities = sorted({int(row["severity"]) for row in rows})
    layer_names = ["layer1", "middle_layer", "last_layer"]
    for corruption in CORRUPTIONS:
        for severity in severities:
            scoped_rows = [row for row in rows if row["corruption"] == corruption and int(row["severity"]) == severity]
            for layer_name in layer_names:
                sop_key = f"{layer_name}_sop_proxy"
                spike_key = f"{layer_name}_spike_count"
                sparsity_key = f"{layer_name}_sparsity_ratio"
                mean_key = f"{layer_name}_spike_activity_mean"
                sop_vals = [float(row[sop_key]) for row in scoped_rows if row.get(sop_key) is not None]
                spike_vals = [float(row[spike_key]) for row in scoped_rows if row.get(spike_key) is not None]
                sparsity_vals = [float(row[sparsity_key]) for row in scoped_rows if row.get(sparsity_key) is not None]
                mean_vals = [float(row[mean_key]) for row in scoped_rows if row.get(mean_key) is not None]
                out_rows.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "layer_name": layer_name,
                        "mean_sop_proxy": mean(sop_vals),
                        "std_sop_proxy": std(sop_vals),
                        "mean_spike_count": mean(spike_vals),
                        "mean_sparsity_ratio": mean(sparsity_vals),
                        "mean_spike_activity": mean(mean_vals),
                    }
                )
    return out_rows


def lookup_dist(dist_rows: list[dict[str, Any]], corruption: str, severity: int, signal: str) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in dist_rows
            if row["scope_type"] == "corruption_severity"
            and row["corruption"] == corruption
            and int(row["severity"]) == severity
            and row["signal"] == signal
        ),
        None,
    )


def lookup_corr(corr_rows: list[dict[str, Any]], corruption: str, severity: int, signal: str, target: str) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in corr_rows
            if row["scope_type"] == "corruption_severity"
            and row["corruption"] == corruption
            and int(row["severity"]) == severity
            and row["signal"] == signal
            and row["target"] == target
        ),
        None,
    )


def build_scenario_evidence_table(
    dist_rows: list[dict[str, Any]],
    corr_rows: list[dict[str, Any]],
    entropy_bin_rows: list[dict[str, Any]],
    severities: list[int],
) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for corruption in CORRUPTIONS:
        for severity in severities:
            sop_dist = lookup_dist(dist_rows, corruption, severity, "sop_proxy_total")
            temp_dist = lookup_dist(dist_rows, corruption, severity, "temporal_pred_flip_rate")
            sop_entropy = lookup_corr(corr_rows, corruption, severity, "sop_proxy_total", "entropy")
            temp_entropy = lookup_corr(corr_rows, corruption, severity, "temporal_pred_flip_rate", "entropy")
            bin_rows = [
                row for row in entropy_bin_rows if row["corruption"] == corruption and int(row["severity"]) == severity
            ]
            within_bin_cv_mean = mean([float(row["cv_sop"]) for row in bin_rows if row.get("cv_sop") is not None])
            within_bin_cv_top10 = next((row.get("cv_sop") for row in bin_rows if row["entropy_bin"] == "top10"), None)
            base = {
                "corruption": corruption,
                "severity": severity,
                "sop_cv": None if sop_dist is None else sop_dist.get("cv"),
                "sop_p95_over_p50": None if sop_dist is None else sop_dist.get("p95_over_p50"),
                "sop_p90_over_p10": None if sop_dist is None else sop_dist.get("p90_over_p10"),
                "sop_entropy_pearson": None if sop_entropy is None else sop_entropy.get("pearson"),
                "sop_entropy_spearman": None if sop_entropy is None else sop_entropy.get("spearman"),
                "within_bin_cv_mean": within_bin_cv_mean,
                "within_bin_cv_top10": within_bin_cv_top10,
                "temporal_flip_cv": None if temp_dist is None else temp_dist.get("cv"),
                "temporal_flip_entropy_spearman": None if temp_entropy is None else temp_entropy.get("spearman"),
            }
            scenarios = [
                ("scenario1", "Meaningful SOP variance with limited redundancy", "SOP-aware budget allocation is worth testing."),
                ("scenario2", "Low SOP variance / near-constant cost", "SOP-constrained budgeting may collapse to M-based budgeting."),
                ("scenario3", "Meaningful SOP variance but high entropy redundancy", "SOP-aware score may be empirically redundant with entropy rank."),
                ("scenario4", "Temporal signal stronger than SOP", "Temporal uncertainty may be a stronger SNN-specific signal than SOP."),
            ]
            for scenario_id, scenario_name, implication in scenarios:
                row = dict(base)
                row.update(
                    {
                        "scenario_id": scenario_id,
                        "scenario_name": scenario_name,
                        "implication_if_true": implication,
                    }
                )
                out_rows.append(row)
    return out_rows


def build_figures(
    raw_output_dir: Path,
    rows: list[dict[str, Any]],
    dist_rows: list[dict[str, Any]],
    entropy_bin_rows: list[dict[str, Any]],
    layerwise_rows: list[dict[str, Any]],
    severities: list[int],
) -> list[str]:
    figures_dir = raw_output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    primary_severity = 5 if 5 in severities else severities[0]
    primary_rows = [row for row in rows if int(row["severity"]) == primary_severity]

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    data = []
    labels = []
    for corruption in CORRUPTIONS:
        vals = [float(row["sop_proxy_total"]) for row in primary_rows if row["corruption"] == corruption]
        data.append(vals)
        labels.append(corruption)
    ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
    ax.set_title(f"SOP Proxy Distribution by Corruption (severity {primary_severity})")
    ax.set_ylabel("sop_proxy_total")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(figures_dir / "fig_sop_distribution_by_corruption.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_sop_distribution_by_corruption.png")

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    cv_rows = [lookup_dist(dist_rows, corruption, primary_severity, "sop_proxy_total") for corruption in CORRUPTIONS]
    ax.bar(CORRUPTIONS, [0.0 if row is None or row.get("cv") is None else float(row["cv"]) for row in cv_rows], color="#4c956c")
    ax.set_title(f"SOP Proxy CV by Corruption (severity {primary_severity})")
    ax.set_ylabel("coefficient of variation")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(figures_dir / "fig_sop_cv_by_corruption.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_sop_cv_by_corruption.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, corruption in zip(axes.flatten(), CORRUPTIONS):
        scoped = [row for row in primary_rows if row["corruption"] == corruption]
        ax.scatter(
            [float(row["entropy"]) for row in scoped],
            [float(row["sop_proxy_total"]) for row in scoped],
            s=10,
            alpha=0.5,
            color="#2a6f97",
        )
        ax.set_title(corruption)
        ax.set_xlabel("entropy")
        ax.set_ylabel("sop_proxy_total")
        ax.grid(True, alpha=0.2)
    fig.savefig(figures_dir / "fig_sop_vs_entropy_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_sop_vs_entropy_scatter.png")

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    bin_labels = ["bottom50", "q50_75", "q75_90", "top10"]
    x = np.arange(len(bin_labels))
    width = 0.18
    for idx, corruption in enumerate(CORRUPTIONS):
        vals = []
        for bin_label in bin_labels:
            row = next(
                (
                    item
                    for item in entropy_bin_rows
                    if item["corruption"] == corruption
                    and int(item["severity"]) == primary_severity
                    and item["entropy_bin"] == bin_label
                ),
                None,
            )
            vals.append(0.0 if row is None or row.get("mean_sop") is None else float(row["mean_sop"]))
        ax.bar(x + idx * width, vals, width=width, label=corruption)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(bin_labels)
    ax.set_ylabel("mean sop_proxy_total")
    ax.set_title(f"SOP by Entropy Bin (severity {primary_severity})")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.2)
    fig.savefig(figures_dir / "fig_sop_by_entropy_bin.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_sop_by_entropy_bin.png")

    heatmap_signals = ["entropy", "entropy_norm", "max_probability", "margin", "sop_proxy_total", "total_spike_count", "temporal_pred_flip_rate"]
    matrix = np.zeros((len(heatmap_signals), len(heatmap_signals)), dtype=np.float64)
    for i, signal_i in enumerate(heatmap_signals):
        for j, signal_j in enumerate(heatmap_signals):
            pairs = [
                (float(row[signal_i]), float(row[signal_j]))
                for row in primary_rows
                if row.get(signal_i) is not None and row.get(signal_j) is not None
            ]
            if len(pairs) >= 2:
                matrix[i, j] = pearson_corr([p[0] for p in pairs], [p[1] for p in pairs]) or 0.0
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(heatmap_signals)))
    ax.set_xticklabels(heatmap_signals, rotation=45, ha="right")
    ax.set_yticks(range(len(heatmap_signals)))
    ax.set_yticklabels(heatmap_signals)
    ax.set_title(f"Correlation Heatmap (severity {primary_severity})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(figures_dir / "fig_sop_correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_sop_correlation_heatmap.png")

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    layer_names = ["layer1", "middle_layer", "last_layer"]
    width = 0.18
    x = np.arange(len(layer_names))
    for idx, corruption in enumerate(CORRUPTIONS):
        vals = []
        for layer_name in layer_names:
            row = next(
                (
                    item
                    for item in layerwise_rows
                    if item["corruption"] == corruption
                    and int(item["severity"]) == primary_severity
                    and item["layer_name"] == layer_name
                ),
                None,
            )
            vals.append(0.0 if row is None or row.get("mean_sop_proxy") is None else float(row["mean_sop_proxy"]))
        ax.bar(x + idx * width, vals, width=width, label=corruption)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(layer_names)
    ax.set_ylabel("mean layer sop proxy")
    ax.set_title(f"Layerwise SOP Proxy Summary (severity {primary_severity})")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.2)
    fig.savefig(figures_dir / "fig_layerwise_sop_summary.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append("fig_layerwise_sop_summary.png")

    if len(severities) > 1:
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        x = np.arange(len(CORRUPTIONS))
        width = 0.35
        for idx, severity in enumerate(severities):
            vals = []
            for corruption in CORRUPTIONS:
                row = lookup_dist(dist_rows, corruption, severity, "sop_proxy_total")
                vals.append(0.0 if row is None or row.get("mean") is None else float(row["mean"]))
            ax.bar(x + idx * width, vals, width=width, label=f"severity {severity}")
        ax.set_xticks(x + width * (len(severities) - 1) / 2)
        ax.set_xticklabels(CORRUPTIONS)
        ax.set_ylabel("mean sop_proxy_total")
        ax.set_title("SOP Severity Comparison")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.2)
        fig.savefig(figures_dir / "fig_sop_severity_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.append("fig_sop_severity_comparison.png")

    return generated


def build_command_strings(args: argparse.Namespace) -> dict[str, str]:
    script_path = Path(__file__).resolve()
    python_path = Path(sys.executable).resolve()
    git_python = to_git_bash_path(python_path)
    git_script = to_git_bash_path(script_path)
    git_data_root = to_git_bash_path(Path(args.data_root).resolve())
    git_output_dir = to_git_bash_path(Path(args.output_dir).resolve())
    git_curated_dir = to_git_bash_path(Path(args.curated_dir).resolve())
    git_overadapt_dir = to_git_bash_path(Path(args.overadapt_dir).resolve())
    py_compile = f"{git_python} -m py_compile {git_script}"
    smoke = (
        f"{git_python} {git_script} \\\n"
        f"  --data-root {git_data_root} \\\n"
        f"  --output-dir {git_output_dir}_smoke \\\n"
        f"  --curated-dir {git_curated_dir}_smoke \\\n"
        f"  --overadapt-dir {git_overadapt_dir} \\\n"
        f"  --corruptions shot_noise \\\n"
        f"  --severities 5 \\\n"
        f"  --num-samples 20 \\\n"
        f"  --seed {args.seed} \\\n"
        f"  --execute-runs"
    )
    full = (
        f"{git_python} {git_script} \\\n"
        f"  --data-root {git_data_root} \\\n"
        f"  --output-dir {git_output_dir} \\\n"
        f"  --curated-dir {git_curated_dir} \\\n"
        f"  --overadapt-dir {git_overadapt_dir} \\\n"
        f"  --corruptions {' '.join(args.corruptions)} \\\n"
        f"  --severities {' '.join(str(s) for s in args.severities)} \\\n"
        f"  --num-samples {args.num_samples} \\\n"
        f"  --seed {args.seed} \\\n"
        f"  --execute-runs"
    )
    return {"py_compile": py_compile, "smoke": smoke, "full": full}


def write_command_files(args: argparse.Namespace, raw_output_dir: Path) -> None:
    commands = build_command_strings(args)
    md = f"""# Phase 8 SOP Variance Audit Commands

## py_compile

```bash
{commands["py_compile"]}
```

## 20-sample smoke test

```bash
{commands["smoke"]}
```

## Full Phase 8 run

```bash
{commands["full"]}
```
"""
    write_text(raw_output_dir / "commands_phase8_sop_variance_audit.md", md)
    sh_text = f"#!/usr/bin/env bash\nset -euo pipefail\n\n{commands['py_compile']}\n\n{commands['full']}\n"
    write_text(raw_output_dir / "run_phase8_sop_variance_audit.sh", sh_text)


def render_report(
    args: argparse.Namespace,
    proxy_notes: list[str],
    logged_rows: list[dict[str, Any]],
    dist_rows: list[dict[str, Any]],
    corr_rows: list[dict[str, Any]],
    entropy_bin_rows: list[dict[str, Any]],
    correctness_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
    join_manifest_rows: list[dict[str, Any]],
    generated_figures: list[str],
) -> str:
    severities = sorted({int(row["severity"]) for row in logged_rows})
    primary_severity = 5 if 5 in severities else severities[0]
    primary_summary_rows = []
    severity_rows = []
    for corruption in CORRUPTIONS:
        sop_row = lookup_dist(dist_rows, corruption, primary_severity, "sop_proxy_total")
        corr_row = lookup_corr(corr_rows, corruption, primary_severity, "sop_proxy_total", "entropy")
        primary_summary_rows.append(
            {
                "corruption": corruption,
                "severity": primary_severity,
                "mean": fmt(None if sop_row is None else sop_row.get("mean")),
                "std": fmt(None if sop_row is None else sop_row.get("std")),
                "cv": fmt(None if sop_row is None else sop_row.get("cv")),
                "p95/p50": fmt(None if sop_row is None else sop_row.get("p95_over_p50")),
                "entropy_spearman": fmt(None if corr_row is None else corr_row.get("spearman")),
            }
        )
    if len(severities) > 1:
        for severity in severities:
            for corruption in CORRUPTIONS:
                sop_row = lookup_dist(dist_rows, corruption, severity, "sop_proxy_total")
                severity_rows.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "mean_sop": fmt(None if sop_row is None else sop_row.get("mean")),
                        "cv_sop": fmt(None if sop_row is None else sop_row.get("cv")),
                    }
                )

    entropy_bin_table_rows = [
        {
            "corruption": row["corruption"],
            "severity": row["severity"],
            "entropy_bin": row["entropy_bin"],
            "mean_sop": fmt(row.get("mean_sop")),
            "cv_sop": fmt(row.get("cv_sop")),
            "p95_sop": fmt(row.get("p95_sop")),
        }
        for row in entropy_bin_rows
        if int(row["severity"]) == primary_severity
    ]

    correctness_table_rows = [
        {
            "corruption": row["corruption"],
            "severity": row["severity"],
            "group_type": row["group_type"],
            "group_name": row["group_name"],
            "mean_sop": fmt(row.get("mean_sop")),
            "cv_sop": fmt(row.get("cv_sop")),
        }
        for row in correctness_rows
        if int(row["severity"]) == primary_severity
    ]

    scenario_preview_rows = [
        {
            "corruption": row["corruption"],
            "severity": row["severity"],
            "scenario": row["scenario_id"],
            "sop_cv": fmt(row.get("sop_cv")),
            "p95/p50": fmt(row.get("sop_p95_over_p50")),
            "entropy_spearman": fmt(row.get("sop_entropy_spearman")),
            "within_bin_cv_mean": fmt(row.get("within_bin_cv_mean")),
        }
        for row in scenario_rows
        if int(row["severity"]) == primary_severity and row["scenario_id"] in {"scenario1", "scenario2", "scenario3", "scenario4"}
    ]

    overall_sop = next(
        (row for row in dist_rows if row["scope_type"] == "overall" and row["signal"] == "sop_proxy_total"),
        None,
    )
    overall_corr = next(
        (
            row
            for row in corr_rows
            if row["scope_type"] == "overall"
            and row["signal"] == "sop_proxy_total"
            and row["target"] == "entropy"
        ),
        None,
    )
    overall_within_bin_cv = mean([float(row["cv_sop"]) for row in entropy_bin_rows if row.get("cv_sop") is not None])
    figure_list_md = "\n".join(f"- `figures/{name}`" for name in generated_figures)

    report = f"""# Phase 8 SOP Variance Audit Report

## 1. Protocol

- dataset: CIFAR-10-C
- track: r11
- corruptions: {", ".join(args.corruptions)}
- severities run: {", ".join(str(s) for s in severities)}
- sample count per corruption/severity: {args.num_samples}
- seed: {args.seed}
- execution policy:
  - repo-style checkpoint and preprocessing
  - signal-only / no-adapt forward
  - no SPACE adaptation
  - no optimizer update
  - no parameter change
  - no AugMix / no M=32 adaptation loop

## 2. SOP Proxy Definition

- exact SOP was not directly exposed by the released r11 model, so this audit uses a proxy rather than claiming exact synaptic-op counts.
- `sop_proxy_total = sum_l spike_count_l x fanout_weight_l`
- `spike_count_l` comes from forward hooks on fire `LIFNode` outputs, so the spike count part is measured directly from the released model execution.
- `fanout_weight_l` is an approximate downstream weighted-op fanout defined from the next conv/linear layer(s).
- `sop_proxy_type = {SOP_PROXY_TYPE}`

Proxy notes:

{chr(10).join(f"- {note}" for note in proxy_notes)}

## 3. Logged Signals

- basic: `sample_index`, `corruption`, `severity`, `seed`, `label`, `predicted_class`, `correct`
- confidence: `entropy`, `entropy_norm`, `max_probability`, `margin`
- SOP / spike activity:
  - `sop_proxy_total`
  - `total_spike_count`
  - `spike_activity_mean`
  - `spike_activity_std`
  - `spike_sparsity_ratio`
  - `active_unit_ratio`
- layerwise:
  - `layer1_sop_proxy`, `layer1_spike_count`, `layer1_sparsity_ratio`
  - `middle_layer_sop_proxy`, `middle_layer_spike_count`, `middle_layer_sparsity_ratio`
  - `last_layer_sop_proxy`, `last_layer_spike_count`, `last_layer_sparsity_ratio`
- temporal:
  - `spike_activity_temporal_mean`, `spike_activity_temporal_std`
  - `early_spike_ratio`, `late_spike_ratio`
  - `temporal_pred_flip_rate`, `temporal_entropy_std`, `temporal_margin_std`

## 4. SOP Variance Analysis

Overall summary:

- overall SOP mean: {fmt(None if overall_sop is None else overall_sop.get("mean"))}
- overall SOP std: {fmt(None if overall_sop is None else overall_sop.get("std"))}
- overall SOP CV: {fmt(None if overall_sop is None else overall_sop.get("cv"))}
- overall SOP p95/p50: {fmt(None if overall_sop is None else overall_sop.get("p95_over_p50"))}

Primary severity ({primary_severity}) by corruption:

{md_table(primary_summary_rows, [("corruption", "corruption"), ("severity", "severity"), ("mean", "mean"), ("std", "std"), ("cv", "cv"), ("p95/p50", "p95/p50"), ("entropy_spearman", "entropy_spearman")])}

## 5. Corruption / Severity Comparison

{"Only severity 5 was run in this audit." if len(severities) == 1 else md_table(severity_rows, [("corruption", "corruption"), ("severity", "severity"), ("mean_sop", "mean_sop"), ("cv_sop", "cv_sop")])}

## 6. SOP vs Entropy Correlation

- overall Pearson(`sop_proxy_total`, `entropy`): {fmt(None if overall_corr is None else overall_corr.get("pearson"))}
- overall Spearman(`sop_proxy_total`, `entropy`): {fmt(None if overall_corr is None else overall_corr.get("spearman"))}
- per-corruption/severity correlations are stored in `sop_correlation_summary.csv`.

## 7. SOP Within Entropy Bins

{md_table(entropy_bin_table_rows, [("corruption", "corruption"), ("severity", "severity"), ("entropy_bin", "entropy_bin"), ("mean_sop", "mean_sop"), ("cv_sop", "cv_sop"), ("p95_sop", "p95_sop")])}

- mean within-bin SOP CV across all corruption/severity/bin groups: {fmt(overall_within_bin_cv)}

## 8. SOP vs Correctness

{md_table(correctness_table_rows, [("corruption", "corruption"), ("severity", "severity"), ("group_type", "group_type"), ("group_name", "group_name"), ("mean_sop", "mean_sop"), ("cv_sop", "cv_sop")])}

## 9. Optional Transition Join

{md_table(join_manifest_rows, [("artifact", "artifact"), ("status", "status"), ("matched_rows", "matched_rows"), ("note", "note")])}

## 10. Scenario Evidence Table

{md_table(scenario_preview_rows, [("corruption", "corruption"), ("severity", "severity"), ("scenario", "scenario"), ("sop_cv", "sop_cv"), ("p95/p50", "p95/p50"), ("entropy_spearman", "entropy_spearman"), ("within_bin_cv_mean", "within_bin_cv_mean")])}

Full scenario evidence is saved in `sop_scenario_evidence_table.csv`.

## 11. Result Summary For Human Review

- Is SOP sample-dependent?
  - overall SOP CV = {fmt(None if overall_sop is None else overall_sop.get("cv"))}
  - overall SOP p95/p50 = {fmt(None if overall_sop is None else overall_sop.get("p95_over_p50"))}
- Does SOP vary within the same corruption?
  - see per-corruption primary-severity CV / p95-p50 table above.
- Does SOP differ across corruption types?
  - see per-corruption mean/CV table and `fig_sop_distribution_by_corruption.png`.
- Does SOP change with severity if available?
  - {"Not assessed here because only severity 5 was run." if len(severities) == 1 else "Severity comparison table and figure are included above."}
- Is SOP highly correlated with entropy?
  - overall Spearman(`sop_proxy_total`, `entropy`) = {fmt(None if overall_corr is None else overall_corr.get("spearman"))}
- Does SOP vary within entropy bins?
  - mean within-bin SOP CV = {fmt(overall_within_bin_cv)}
- Does SOP appear redundant with entropy-only ranking?
  - this report does not make a final judgment; the supporting evidence is in `sop_correlation_summary.csv`, `sop_entropy_bin_summary.csv`, and `sop_scenario_evidence_table.csv`.

## 12. Generated Figures

{figure_list_md}
"""
    return report


def curate_results(raw_output_dir: Path, curated_dir: Path, generated_figures: list[str]) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    write_text(
        curated_dir / "README.md",
        """# Phase 8 SOP Variance Audit

Curated results for the preliminary SOP / spike-operation audit before any SOP-aware TTA method design.

This folder keeps the final report, compact summary CSV files, selected figures, and command files.
Large per-sample raw logs remain in the raw output directory only.
""",
    )

    keep_files = [
        "sop_audit_report.md",
        "sop_distribution_summary.csv",
        "sop_correlation_summary.csv",
        "sop_entropy_bin_summary.csv",
        "sop_scenario_evidence_table.csv",
        "commands_phase8_sop_variance_audit.md",
        "run_phase8_sop_variance_audit.sh",
    ]
    for name in keep_files:
        shutil.copy2(raw_output_dir / name, curated_dir / name)

    figures_dir = curated_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for figure_name in generated_figures:
        shutil.copy2(raw_output_dir / "figures" / figure_name, figures_dir / figure_name)

    manifest_rows = [
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_sample_log.csv",
            "contribution": "full per-sample SOP audit log",
            "copied_into_result_m2": "no",
            "note": "large raw sample log kept only in raw output directory",
        },
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_distribution_summary.csv",
            "contribution": "SOP distribution statistics",
            "copied_into_result_m2": "yes",
            "note": "core variance summary",
        },
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_correlation_summary.csv",
            "contribution": "SOP vs entropy/correctness/temporal correlations",
            "copied_into_result_m2": "yes",
            "note": "correlation summary",
        },
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_entropy_bin_summary.csv",
            "contribution": "within-entropy-bin SOP variability",
            "copied_into_result_m2": "yes",
            "note": "bin-wise variability summary",
        },
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_scenario_evidence_table.csv",
            "contribution": "neutral scenario evidence table",
            "copied_into_result_m2": "yes",
            "note": "human review evidence table",
        },
        {
            "path": "../phase8_sop_variance_audit_1k_seed0/sop_audit_report.md",
            "contribution": "final audit report",
            "copied_into_result_m2": "yes",
            "note": "main curated report",
        },
    ]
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
    parser = argparse.ArgumentParser(description="Phase 8 SOP variance audit runner")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_RAW_OUTPUT_DIR))
    parser.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    parser.add_argument("--overadapt-dir", default=str(DEFAULT_OVERADAPT_DIR))
    parser.add_argument("--corruptions", nargs="*", default=CORRUPTIONS)
    parser.add_argument("--severities", nargs="*", default=[3, 5], type=int)
    parser.add_argument("--num-samples", default=1000, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--timesteps", default=30, type=int)
    parser.add_argument("--skip-figures", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--execute-runs", action="store_true")
    return parser.parse_args()


def load_existing_rows(sample_log_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    int_keys = {
        "sample_index",
        "severity",
        "seed",
        "label",
        "predicted_class",
        "correct",
        "total_spike_count",
        "layer1_spike_count",
        "middle_layer_spike_count",
        "last_layer_spike_count",
        "pred_before",
        "pred_after",
        "correct_before",
        "correct_after",
    }
    for row in read_csv_rows(sample_log_path):
        converted: dict[str, Any] = {}
        for key, value in row.items():
            if value in ("", "None", "nan"):
                converted[key] = None
            elif key in int_keys:
                converted[key] = int(float(value))
            else:
                try:
                    converted[key] = float(value)
                except ValueError:
                    converted[key] = value
        rows.append(converted)
    return rows


def run_logging(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    model = build_model(args.checkpoint)
    fanout_weights, proxy_notes = build_layer_proxy_weights(model)
    recorder = ActivityHookRecorder(model, args.timesteps, fanout_weights)
    transition_map, join_manifest_rows = load_transition_map(Path(args.overadapt_dir), sorted(set(args.severities)), args.seed)
    rows: list[dict[str, Any]] = []

    for severity in sorted(set(args.severities)):
        for corruption in args.corruptions:
            images_np, labels = load_cifar10c(args.data_root, corruption, severity)
            images_np = images_np[: args.num_samples]
            labels = labels[: args.num_samples]
            start_time = time.perf_counter()
            for sample_index, (img_np, label) in enumerate(zip(images_np, labels)):
                img_tensor = test_transform(Image.fromarray(img_np)).unsqueeze(0)
                sample_start = time.perf_counter()
                signal_row = log_sop_for_sample(model, recorder, img_tensor, int(label), args.timesteps)
                total_time_sec = time.perf_counter() - sample_start
                row = {
                    "sample_index": sample_index,
                    "corruption": corruption,
                    "family": CORRUPTION_FAMILY[corruption],
                    "severity": int(severity),
                    "seed": int(args.seed),
                    "label": int(label),
                    "predicted_class": int(signal_row["predicted_class"]),
                    "correct": int(signal_row["correct"]),
                    "total_time_sec": float(total_time_sec),
                    **signal_row,
                }
                key = (corruption, int(severity), sample_index)
                row.update(transition_map.get(key, {}))
                rows.append(row)
                if (sample_index + 1) % 100 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
            print(f"logged {corruption} severity {severity}: {len(labels)} samples in {time.perf_counter() - start_time:.2f}s")
            torch.cuda.empty_cache()
            gc.collect()

    recorder.remove()
    rows.sort(key=lambda row: (int(row["severity"]), CORRUPTIONS.index(str(row["corruption"])), int(row["sample_index"])))
    return rows, proxy_notes, join_manifest_rows


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required because the released r11 code hardcodes .cuda() calls.")

    raw_output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    write_command_files(args, raw_output_dir)

    sample_log_path = raw_output_dir / "sop_sample_log.csv"
    config_path = raw_output_dir / "sop_run_config.json"
    set_seed(args.seed)

    if sample_log_path.exists() and not args.force:
        rows = load_existing_rows(sample_log_path)
        proxy_notes = [
            "Reused existing sample log; see sop_run_config.json for the recorded run arguments.",
            "Proxy still corresponds to spike_count x downstream_fanout proxy built from the released r11 graph.",
        ]
        _, join_manifest_rows = load_transition_map(Path(args.overadapt_dir), sorted(set(args.severities)), args.seed)
    else:
        if not args.execute_runs:
            raise RuntimeError("No existing sample log was found. Re-run with --execute-runs to collect Phase 8 audit signals.")
        rows, proxy_notes, join_manifest_rows = run_logging(args)
        fieldnames = [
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
        ]
        write_csv(sample_log_path, rows, fieldnames)
        save_json(raw_output_dir / "sop_sample_log.json", rows)
        save_json(
            config_path,
            {
                "data_root": args.data_root,
                "checkpoint": args.checkpoint,
                "corruptions": args.corruptions,
                "severities": args.severities,
                "num_samples": args.num_samples,
                "seed": args.seed,
                "timesteps": args.timesteps,
            },
        )

    dist_rows = build_distribution_summary(rows)
    corr_rows = build_correlation_summary(rows)
    entropy_bin_rows = build_entropy_bin_summary(rows)
    correctness_rows = build_correctness_summary(rows)
    layerwise_rows = build_layerwise_summary(rows)
    scenario_rows = build_scenario_evidence_table(dist_rows, corr_rows, entropy_bin_rows, sorted(set(args.severities)))

    write_csv(
        raw_output_dir / "sop_distribution_summary.csv",
        dist_rows,
        [
            "scope_type",
            "corruption",
            "severity",
            "family",
            "signal",
            "count",
            "mean",
            "std",
            "cv",
            "min",
            "max",
            "p05",
            "p25",
            "p50",
            "p75",
            "p95",
            "p95_over_p50",
            "p90_over_p10",
        ],
    )
    write_csv(
        raw_output_dir / "sop_correlation_summary.csv",
        corr_rows,
        [
            "scope_type",
            "corruption",
            "severity",
            "signal",
            "target",
            "count",
            "pearson",
            "spearman",
            "abs_pearson",
            "abs_spearman",
            "correlation_backend",
        ],
    )
    write_csv(
        raw_output_dir / "sop_entropy_bin_summary.csv",
        entropy_bin_rows,
        ["corruption", "severity", "entropy_bin", "count", "mean_sop", "std_sop", "cv_sop", "p50_sop", "p95_sop"],
    )
    write_csv(
        raw_output_dir / "sop_correctness_summary.csv",
        correctness_rows,
        ["group_type", "corruption", "severity", "group_name", "count", "mean_sop", "std_sop", "cv_sop", "p50_sop", "p95_sop"],
    )
    write_csv(
        raw_output_dir / "sop_layerwise_summary.csv",
        layerwise_rows,
        ["corruption", "severity", "layer_name", "mean_sop_proxy", "std_sop_proxy", "mean_spike_count", "mean_sparsity_ratio", "mean_spike_activity"],
    )
    write_csv(
        raw_output_dir / "sop_scenario_evidence_table.csv",
        scenario_rows,
        [
            "corruption",
            "severity",
            "scenario_id",
            "scenario_name",
            "sop_cv",
            "sop_p95_over_p50",
            "sop_p90_over_p10",
            "sop_entropy_pearson",
            "sop_entropy_spearman",
            "within_bin_cv_mean",
            "within_bin_cv_top10",
            "temporal_flip_cv",
            "temporal_flip_entropy_spearman",
            "implication_if_true",
        ],
    )

    write_text(
        raw_output_dir / "phase8_join_manifest.md",
        "\n".join(
            [
                "# Phase 8 Join Manifest",
                "",
                md_table(
                    join_manifest_rows,
                    [("artifact", "artifact"), ("status", "status"), ("matched_rows", "matched_rows"), ("note", "note")],
                ),
            ]
        ),
    )

    generated_figures: list[str] = []
    if not args.skip_figures:
        generated_figures = build_figures(
            raw_output_dir,
            rows,
            dist_rows,
            entropy_bin_rows,
            layerwise_rows,
            sorted(set(args.severities)),
        )

    report = render_report(
        args,
        proxy_notes,
        rows,
        dist_rows,
        corr_rows,
        entropy_bin_rows,
        correctness_rows,
        scenario_rows,
        join_manifest_rows,
        generated_figures,
    )
    write_text(raw_output_dir / "sop_audit_report.md", report)
    curate_results(raw_output_dir, curated_dir, generated_figures)


if __name__ == "__main__":
    main()
