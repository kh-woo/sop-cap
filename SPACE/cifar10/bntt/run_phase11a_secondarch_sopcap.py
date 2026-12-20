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
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
ADAPTATION_DIR = BASE_DIR / "adaptation"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(ADAPTATION_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTATION_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image

from aug_mix32 import aug32
from dataprocess import CIFAR10C
from model import SNN_VGG9_BNTT


DEFAULT_PYTHON_BIN = Path(r"C:\anaconda3\envs\snn\python.exe")
DEFAULT_DATA_ROOT = BASE_DIR.parents[2] / "data" / "CIFAR-10-C"
DEFAULT_CHECKPOINT = BASE_DIR / "modelsave" / "cifar10vgg9_timestep25_lr0.3_epoch100_leak0.95_bestmodel.pth.tar"
DEFAULT_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase11a_secondarch_15corruption_sev5_1k_sopcap_seed0"
DEFAULT_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase11a_secondarch_15corruption_sev5_1k_sopcap_seed0"
DEFAULT_CROSS_ARCH_DIR = BASE_DIR.parent / "cross_arch_results" / "phase11a_r11_vs_secondarch_sopcap"
DEFAULT_R11_PHASE10A_DIR = BASE_DIR.parent / "r11" / "experiment_logs" / "phase10a_15corruption_sev5_1k_sopcap_seed0"
DEFAULT_BNTT_AUDIT_DIR = BASE_DIR / "experiment_logs" / "phase11a_bntt_space_protocol_audit"
DEFAULT_SMOKE_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase11a_secondarch_smoke_gaussian20"
DEFAULT_SMOKE_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase11a_secondarch_smoke_gaussian20"
DEFAULT_REP4_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase11a_secondarch_rep4_1k_sopcap_seed0"
DEFAULT_REP4_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase11a_secondarch_rep4_1k_sopcap_seed0"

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
REPRESENTATIVE_CORRUPTIONS = ["shot_noise", "motion_blur", "fog", "contrast"]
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
METHODS = [
    "repo_style_no_adapt",
    "repo_style_space",
    "online_q50_rank_ensemble",
    "rank_ensemble_sop_cap_0p20",
    "rank_ensemble_sop_cap_0p30",
]
ONLINE_METHODS = [
    "online_q50_rank_ensemble",
    "rank_ensemble_sop_cap_0p20",
    "rank_ensemble_sop_cap_0p30",
]
METHOD_ORDER = {method: index for index, method in enumerate(METHODS)}
DISPLAY_NAME = {
    "repo_style_no_adapt": "No Adapt",
    "repo_style_space": "SPACE",
    "online_q50_rank_ensemble": "Online Q50 Rank Ensemble",
    "rank_ensemble_sop_cap_0p20": "SOP-Cap Rank Ensemble @0.20",
    "rank_ensemble_sop_cap_0p30": "SOP-Cap Rank Ensemble @0.30",
}
TARGET_SOP_RATIOS = {
    "repo_style_no_adapt": None,
    "repo_style_space": None,
    "online_q50_rank_ensemble": None,
    "rank_ensemble_sop_cap_0p20": 0.20,
    "rank_ensemble_sop_cap_0p30": 0.30,
}
METHOD_COLORS = {
    "repo_style_no_adapt": "#8d99ae",
    "repo_style_space": "#1f77b4",
    "online_q50_rank_ensemble": "#2ca02c",
    "rank_ensemble_sop_cap_0p20": "#d62728",
    "rank_ensemble_sop_cap_0p30": "#ff7f0e",
}
TEST_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 11A second-architecture SOP-cap validation (BNTT)")
    parser.add_argument("--python-bin", default=str(DEFAULT_PYTHON_BIN))
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--r11-phase10a-dir", default=str(DEFAULT_R11_PHASE10A_DIR))
    parser.add_argument("--bntt-audit-dir", default=str(DEFAULT_BNTT_AUDIT_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    parser.add_argument("--cross-arch-dir", default=str(DEFAULT_CROSS_ARCH_DIR))
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=25)
    parser.add_argument("--leak-mem", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--augment-strength", type=int, default=1)
    parser.add_argument("--warmup-min-samples", type=int, default=64)
    parser.add_argument("--warmup-thresholds", default="0.5807385772,1.2338459194,1.8426620960")
    parser.add_argument("--warmup-mode", choices=["fixed", "rank_fallback"], default="fixed")
    parser.add_argument("--adaptation-mode", choices=["eval", "train", "original_compatible"], default="eval")
    parser.add_argument("--corruptions", nargs="*", default=EXPECTED_CORRUPTIONS)
    parser.add_argument("--execute-runs", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def as_bash_path(path_value: str | Path) -> str:
    return str(path_value).replace("\\", "/").replace("C:", "/c")


def normalized_adaptation_mode(mode: str) -> str:
    return "train" if mode == "original_compatible" else mode


def fmt(value: Any, digits: int = 4) -> str:
    if value in (None, "", "N/A"):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    try:
        number = float(value)
    except Exception:
        return str(value)
    if np.isnan(number):
        return "N/A"
    return f"{number:.{digits}f}"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames is None:
            fieldnames = []
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        fieldnames = keys
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def md_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "(no rows)"
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join([header, divider] + body)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_float_triplet(text: str) -> tuple[float, float, float]:
    parts = [segment.strip() for segment in text.split(",") if segment.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected three comma-separated thresholds, got: {text}")
    return float(parts[0]), float(parts[1]), float(parts[2])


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


def to_float(value: Any) -> float | None:
    if value in (None, "", "N/A", "nan", "None"):
        return None
    return float(value)


def to_int(value: Any) -> int | None:
    if value in (None, "", "N/A", "nan", "None"):
        return None
    return int(float(value))


def method_sort_key(method: str) -> int:
    return METHOD_ORDER.get(method, 99)


def display_name(method: str) -> str:
    return DISPLAY_NAME.get(method, method)


def load_bntt_audit_space_reference(audit_dir: Path) -> dict[str, float]:
    summary_path = audit_dir / "bntt_space_protocol_audit_summary.csv"
    if not summary_path.exists():
        return {}
    rows = read_csv_rows(summary_path)
    references: dict[str, float] = {}
    for row in rows:
        value = to_float(row.get("original_main_space"))
        corruption = row.get("corruption")
        if corruption and value is not None:
            references[corruption] = value
    return references


def build_trainmode_protocol_note(args: argparse.Namespace, per_rows: list[dict[str, Any]], audit_reference: dict[str, float]) -> str:
    space_rows = {row["corruption"]: row for row in per_rows if row.get("method") == "repo_style_space"}
    lines = [
        "# Phase 11A BNTT Train-Mode Protocol Note",
        "",
        "- This rerun uses BNTT protocol-aligned train-mode adaptation.",
        f"- Requested adaptation mode: `{args.adaptation_mode}`",
        f"- Effective adaptation mode inside adaptation: `{normalized_adaptation_mode(args.adaptation_mode)}`",
        "- Reason: the BNTT protocol audit showed that eval-mode adaptation depressed SPACE sharply, while train-mode/original-compatible adaptation matched the original BNTT main.py behavior exactly.",
        "- Protocol warning: older eval-mode BNTT Phase 11A outputs should be treated as protocol-debug artifacts, not final second-architecture evidence.",
        "",
        "## Corrected SPACE Validation",
        "",
    ]
    if audit_reference and space_rows:
        rows = []
        for corruption in REPRESENTATIVE_CORRUPTIONS:
            audit_value = audit_reference.get(corruption)
            current_value = to_float(space_rows.get(corruption, {}).get("accuracy"))
            rows.append(
                {
                    "corruption": corruption,
                    "audit_original_main_space": fmt(audit_value),
                    "corrected_phase11a_trainmode_space": fmt(current_value),
                    "difference": fmt(current_value - audit_value if current_value is not None and audit_value is not None else None),
                }
            )
        lines.append(md_table(rows, ["corruption", "audit_original_main_space", "corrected_phase11a_trainmode_space", "difference"]))
    else:
        lines.append("(pending rerun or missing audit reference)")
    lines.extend(
        [
            "",
            "## Local Baseline Note",
            "",
            "- For BNTT Phase 11A, compare against the local protocol-aligned `original_main_space` baseline from the audit.",
            "- The cited fog table mismatch remains a separate issue and should be documented separately rather than silently folded into Phase 11A comparisons.",
        ]
    )
    return "\n".join(lines)


def transition_label(correct_before: bool | None, correct_after: bool | None) -> str | None:
    if correct_before is None or correct_after is None:
        return None
    if correct_before and correct_after:
        return "CC"
    if correct_before and not correct_after:
        return "CW"
    if (not correct_before) and correct_after:
        return "WC"
    return "WW"


def entropy_from_logits(logits: torch.Tensor) -> float:
    probs = torch.softmax(logits, dim=1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    return float(entropy.item())


def probability_stats(logits: torch.Tensor) -> tuple[float, float, int]:
    probs = torch.softmax(logits, dim=1)
    top_probs, top_idx = torch.topk(probs, k=2, dim=1)
    max_probability = float(top_probs[0, 0].item())
    margin = float((top_probs[0, 0] - top_probs[0, 1]).item())
    pred = int(top_idx[0, 0].item())
    return max_probability, margin, pred


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def merged_fieldnames(rows: list[dict[str, Any]], preferred: list[str] | None = None) -> list[str]:
    preferred = preferred or []
    extras = []
    seen = set(preferred)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                extras.append(key)
    return preferred + extras


def verify_corruption_keys(data_root: Path) -> tuple[list[dict[str, str]], list[str]]:
    available = sorted(path.stem for path in data_root.glob("*.npy") if path.name != "labels.npy")
    mappings = []
    for key in EXPECTED_CORRUPTIONS:
        actual = key if key in available else "MISSING"
        mappings.append({"expected_key": key, "repo_valid_key": actual})
    return mappings, available


def architecture_inspection_lines(data_root: Path, checkpoint: Path) -> list[str]:
    return [
        "# Phase 11A Architecture Inspection",
        "",
        "- Selected architecture: `bntt`",
        "- Model class: `SNN_VGG9_BNTT`",
        f"- Model file: `{(BASE_DIR / 'model.py').resolve()}`",
        f"- Main/original runner: `{(BASE_DIR / 'main.py').resolve()}`",
        f"- Corruption dataset loader: `{(BASE_DIR / 'dataprocess.py').resolve()}`",
        f"- Adaptation loss/helper: `{(BASE_DIR / 'adaptation' / 'test_adaptation.py').resolve()}`",
        f"- AugMix helper: `{(BASE_DIR / 'adaptation' / 'aug_mix32.py').resolve()}`",
        f"- Checkpoint path: `{checkpoint.resolve()}`",
        f"- Data root: `{data_root.resolve()}`",
        "",
        "## Why This Architecture",
        "",
        "- `bntt` is the only non-r11 CIFAR-10 architecture folder present under `SPACE/cifar10/`.",
        "- It has an existing trained checkpoint under `modelsave/`.",
        "- It includes original SPACE-style test/adapt entrypoints with CIFAR-10-C support.",
        "- It can be extended with minimal localized code in a new runner without touching the original training/adaptation files.",
        "",
        "## Checkpoint / Preprocessing Confirmation",
        "",
        "- The original `main.py` uses `SNN_VGG9_BNTT` and loads `modelsave/cifar10vgg9_timestep25_lr0.3_epoch100_leak0.95_bestmodel.pth.tar`.",
        "- `CIFAR10C` loads corruption arrays from `<root>/<corruption>.npy` and `labels.npy`.",
        "- Test preprocessing is `ToTensor + CIFAR-10 normalization`, matching the original BNTT script.",
        "",
        "## Adaptation Semantics",
        "",
        "- Original BNTT adaptation uses one-step SGD with AugMix samples and `model.train()` during adaptation.",
        "- Phase 11A runner supports repo-style `model.eval()` adaptation-time semantics by default, while keeping the same SPACE loss and one-step update structure.",
        "",
        "## Warm-up Note",
        "",
        "- The fixed warm-up thresholds were developed on r11 and may not be entropy-scale compatible with BNTT.",
        "- Phase 11A runner therefore supports both `fixed` warm-up mode and `rank_fallback` warm-up mode.",
        "- The smoke step should be used to inspect entropy statistics before committing to full 15-corruption evaluation.",
    ]


def corruption_mapping_lines(mappings: list[dict[str, str]], extras: list[str]) -> list[str]:
    lines = [
        "# Phase 11A Corruption Key Mapping",
        "",
        "| Expected Key | Repo-Valid Key |",
        "| --- | --- |",
    ]
    for row in mappings:
        lines.append(f"| {row['expected_key']} | {row['repo_valid_key']} |")
    lines.extend(
        [
            "",
            "## Extra Repo Keys Not Used In Phase 11A",
            "",
            ", ".join(extras) if extras else "(none)",
        ]
    )
    return lines


def proxy_weights_from_model(model: SNN_VGG9_BNTT) -> dict[str, float]:
    return {
        "conv1": float(model.conv2.out_channels * model.conv2.kernel_size[0] * model.conv2.kernel_size[1]),
        "conv2": float(model.conv3.out_channels * model.conv3.kernel_size[0] * model.conv3.kernel_size[1]),
        "conv3": float(model.conv4.out_channels * model.conv4.kernel_size[0] * model.conv4.kernel_size[1]),
        "conv4": float(model.conv5.out_channels * model.conv5.kernel_size[0] * model.conv5.kernel_size[1]),
        "conv5": float(model.conv6.out_channels * model.conv6.kernel_size[0] * model.conv6.kernel_size[1]),
        "conv6": float(model.conv7.out_channels * model.conv7.kernel_size[0] * model.conv7.kernel_size[1]),
        "conv7": float(model.fc1.out_features),
        "fc1": float(model.fc2.out_features),
    }


def poisson_gen(inp: torch.Tensor, rescale_fac: float = 2.0) -> torch.Tensor:
    rand_inp = torch.rand_like(inp)
    return torch.mul(torch.le(rand_inp * rescale_fac, torch.abs(inp)).float(), torch.sign(inp))


def forward_with_stats(model: SNN_VGG9_BNTT, inp: torch.Tensor, collect_stats: bool = True) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    batch_size = inp.size(0)
    device = inp.device
    dtype = inp.dtype
    img_size = model.img_size

    mem_conv1 = torch.zeros(batch_size, 64, img_size, img_size, device=device, dtype=dtype)
    mem_conv2 = torch.zeros(batch_size, 64, img_size, img_size, device=device, dtype=dtype)
    mem_conv3 = torch.zeros(batch_size, 128, img_size // 2, img_size // 2, device=device, dtype=dtype)
    mem_conv4 = torch.zeros(batch_size, 128, img_size // 2, img_size // 2, device=device, dtype=dtype)
    mem_conv5 = torch.zeros(batch_size, 256, img_size // 4, img_size // 4, device=device, dtype=dtype)
    mem_conv6 = torch.zeros(batch_size, 256, img_size // 4, img_size // 4, device=device, dtype=dtype)
    mem_conv7 = torch.zeros(batch_size, 256, img_size // 4, img_size // 4, device=device, dtype=dtype)
    mem_conv_list = [mem_conv1, mem_conv2, mem_conv3, mem_conv4, mem_conv5, mem_conv6, mem_conv7]
    mem_fc1 = torch.zeros(batch_size, 1024, device=device, dtype=dtype)
    mem_fc2 = torch.zeros(batch_size, model.num_cls, device=device, dtype=dtype)

    hidden_accum = None
    layer_names = ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7"]
    layer_counts = {name: 0.0 for name in layer_names + ["fc1"]}

    for t in range(model.num_steps):
        spike_inp = poisson_gen(inp)
        out_prev = spike_inp
        for index, (conv_layer, bn_list, pool_op) in enumerate(zip(model.conv_list, model.bntt_list[:-1], model.pool_list)):
            mem_conv_list[index] = model.leak_mem * mem_conv_list[index] + bn_list[t](conv_layer(out_prev))
            mem_thr = (mem_conv_list[index] / conv_layer.threshold) - 1.0
            out = model.spike_fn(mem_thr)
            rst = torch.zeros_like(mem_conv_list[index])
            rst[mem_thr > 0] = conv_layer.threshold
            mem_conv_list[index] = mem_conv_list[index] - rst
            if collect_stats:
                layer_counts[layer_names[index]] += float(out.detach().gt(0).sum().item())
            out_prev = out.clone()
            if pool_op is not False:
                out_prev = pool_op(out_prev)
                if index == len(model.conv_list) - 1:
                    hidden_accum = out_prev if hidden_accum is None else hidden_accum + out_prev

        out_prev = out_prev.reshape(batch_size, -1)
        mem_fc1 = model.leak_mem * mem_fc1 + model.bntt_fc[t](model.fc1(out_prev))
        mem_thr = (mem_fc1 / model.fc1.threshold) - 1.0
        out = model.spike_fn(mem_thr)
        rst = torch.zeros_like(mem_fc1)
        rst[mem_thr > 0] = model.fc1.threshold
        mem_fc1 = mem_fc1 - rst
        if collect_stats:
            layer_counts["fc1"] += float(out.detach().gt(0).sum().item())
        out_prev = out.clone()
        mem_fc2 = mem_fc2 + model.fc2(out_prev)

    out_voltage = mem_fc2 / model.num_steps
    if hidden_accum is None:
        hidden_accum = torch.zeros(batch_size, 256, img_size // 8, img_size // 8, device=device, dtype=dtype)

    stats: dict[str, float] = {}
    if collect_stats:
        proxy_weights = proxy_weights_from_model(model)
        sop_proxy_total = 0.0
        total_spike_count = 0.0
        for layer_name, spike_count in layer_counts.items():
            stats[f"spike_count_{layer_name}"] = spike_count
            sop_proxy_total += spike_count * proxy_weights[layer_name]
            total_spike_count += spike_count
        stats["total_spike_count"] = total_spike_count
        stats["sop_proxy_total"] = sop_proxy_total
        stats["spike_count_early"] = layer_counts["conv1"] + layer_counts["conv2"]
        stats["spike_count_middle"] = layer_counts["conv3"] + layer_counts["conv4"] + layer_counts["conv5"]
        stats["spike_count_late"] = layer_counts["conv6"] + layer_counts["conv7"] + layer_counts["fc1"]
    return out_voltage, hidden_accum, stats


def einsum_hidden(hs: torch.Tensor, scale: float = 11.0) -> torch.Tensor:
    batch_size, channels, _, _ = hs.size()
    hs = hs.view(batch_size, channels, -1)
    normalized_hs = torch.nn.functional.softmax(hs, dim=-1)
    similarity = torch.einsum("bck,dck->cbd", normalized_hs, normalized_hs)
    mask = torch.ones_like(similarity)
    mask[0].fill_diagonal_(0)
    similarity = similarity * mask
    dissimilarity = 1.0 - similarity
    return scale * dissimilarity.sum() / ((batch_size * (batch_size - 1)) * channels)


def build_model(num_steps: int, leak_mem: float, checkpoint_path: Path) -> tuple[SNN_VGG9_BNTT, dict[str, torch.Tensor]]:
    model = SNN_VGG9_BNTT(num_steps=num_steps, leak_mem=leak_mem, img_size=32, num_cls=10).cuda()
    payload = torch.load(checkpoint_path, map_location="cpu")
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    clean_state = {str(key).replace("module.", ""): value for key, value in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    return model, clean_state


def evaluate_single(model: SNN_VGG9_BNTT, img_tensor: torch.Tensor, collect_stats: bool = False) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits, _, stats = forward_with_stats(model, img_tensor.cuda(non_blocking=True), collect_stats=collect_stats)
    entropy = entropy_from_logits(logits)
    max_probability, margin, pred = probability_stats(logits)
    return {
        "logits": logits,
        "entropy": entropy,
        "max_probability": max_probability,
        "margin": margin,
        "pred": pred,
        "stats": stats,
    }


def adapt_one_step(
    model: SNN_VGG9_BNTT,
    image: Image.Image,
    batch_size: int,
    lr: float,
    augment_strength: int,
    adaptation_mode: str,
) -> float | None:
    if batch_size <= 0:
        return None
    images = torch.stack([aug32(image, augment_strength) for _ in range(batch_size)]).cuda(non_blocking=True)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    effective_mode = normalized_adaptation_mode(adaptation_mode)
    if effective_mode == "eval":
        model.eval()
    else:
        model.train()
    _, hidden_sum, _ = forward_with_stats(model, images, collect_stats=False)
    loss = einsum_hidden(hidden_sum)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def percentile_rank(values: list[float], value: float) -> float:
    if not values:
        return 0.0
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


def compute_budget_decision(
    *,
    entropy_before: float,
    entropy_history_short: deque[float],
    entropy_history_long: deque[float],
    entropy_history_cum: list[float],
    warmup_thresholds: tuple[float, float, float],
    warmup_min_samples: int,
    warmup_mode: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "rank128": None,
        "rank256": None,
        "rankcum": None,
        "rank_ensemble": None,
        "mean_entropy_128": None,
        "std_entropy_128": None,
        "mean_entropy_256": None,
        "std_entropy_256": None,
        "mean_entropy_cum": None,
        "std_entropy_cum": None,
        "warmup_policy": None,
    }
    short_values = list(entropy_history_short)
    long_values = list(entropy_history_long)
    cum_values = list(entropy_history_cum)
    if short_values:
        row["mean_entropy_128"] = float(np.mean(np.asarray(short_values, dtype=np.float64)))
        row["std_entropy_128"] = float(np.std(np.asarray(short_values, dtype=np.float64)))
    if long_values:
        row["mean_entropy_256"] = float(np.mean(np.asarray(long_values, dtype=np.float64)))
        row["std_entropy_256"] = float(np.std(np.asarray(long_values, dtype=np.float64)))
    if cum_values:
        row["mean_entropy_cum"] = float(np.mean(np.asarray(cum_values, dtype=np.float64)))
        row["std_entropy_cum"] = float(np.std(np.asarray(cum_values, dtype=np.float64)))

    if len(cum_values) < warmup_min_samples:
        row["warmup_policy"] = warmup_mode
        if warmup_mode == "fixed":
            tau0, tau1, tau2 = warmup_thresholds
            if entropy_before < tau0:
                base_m = 0
            elif entropy_before < tau1:
                base_m = 8
            elif entropy_before < tau2:
                base_m = 16
            else:
                base_m = 32
            row["base_M"] = base_m
            return row
        rank = percentile_rank(cum_values, entropy_before) if cum_values else 0.0
        row["rankcum"] = rank
        row["rank_ensemble"] = rank
        row["base_M"] = rank_to_budget(rank)
        return row

    row["rank128"] = percentile_rank(short_values, entropy_before) if short_values else None
    row["rank256"] = percentile_rank(long_values, entropy_before) if long_values else None
    row["rankcum"] = percentile_rank(cum_values, entropy_before) if cum_values else None
    rank_values = [value for value in [row["rank128"], row["rank256"], row["rankcum"]] if value is not None]
    row["rank_ensemble"] = float(sum(rank_values) / len(rank_values)) if rank_values else 0.0
    row["base_M"] = rank_to_budget(float(row["rank_ensemble"]))
    row["warmup_policy"] = "post_warmup"
    return row


def apply_sop_cap(
    *,
    base_m: int,
    sop_proxy_total: float,
    target_ratio: float,
    cumulative_full_space_sop: float,
    cumulative_spent_sop_before: float,
) -> dict[str, Any]:
    cumulative_allowed_sop = float(target_ratio) * float(cumulative_full_space_sop)
    candidate_ms = [m for m in [32, 16, 8, 0] if m <= int(base_m)]
    final_m = 0
    for candidate_m in candidate_ms:
        candidate_cost = float(candidate_m) * float(sop_proxy_total)
        if cumulative_spent_sop_before + candidate_cost <= cumulative_allowed_sop + 1e-9:
            final_m = int(candidate_m)
            break
    final_cost = float(final_m) * float(sop_proxy_total)
    cumulative_spent_after = cumulative_spent_sop_before + final_cost
    return {
        "final_M": final_m,
        "projected_base_cost": float(base_m) * float(sop_proxy_total),
        "final_cost": final_cost,
        "cumulative_allowed_sop": cumulative_allowed_sop,
        "cumulative_spent_sop_before": cumulative_spent_sop_before,
        "cumulative_spent_sop_after": cumulative_spent_after,
        "budget_pressure": safe_div(cumulative_spent_after, cumulative_allowed_sop) if cumulative_allowed_sop > 0 else None,
        "was_capped": bool(final_m != int(base_m)),
        "cap_steps": max((int(base_m) - int(final_m)) // 8, 0),
    }


def standard_record(
    *,
    method: str,
    corruption: str,
    severity: int,
    seed: int,
    sample_index: int,
    label: int,
    sop_proxy_total: float,
    total_spike_count: float,
    pred_before: int,
    correct_before: bool,
    entropy_before: float,
    max_probability_before: float,
    margin_before: float,
    base_m: int,
    final_m: int,
    pred_after: int,
    correct_after: bool,
    entropy_after: float,
    max_probability_after: float,
    margin_after: float,
    gate_time_sec: float,
    adapt_time_sec: float,
    total_time_sec: float,
    adaptation_mode: str,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "method": method,
        "method_display": display_name(method),
        "corruption": corruption,
        "family": FAMILY_MAP.get(corruption, "unknown"),
        "severity": severity,
        "seed": seed,
        "stream_order": "original",
        "adaptation_mode": adaptation_mode,
        "sample_index": sample_index,
        "original_sample_index": sample_index,
        "label": label,
        "proxy_name": "spike_count_x_downstream_fanout_proxy",
        "sop_proxy_total": sop_proxy_total,
        "total_spike_count": total_spike_count,
        "base_M": base_m,
        "final_M": final_m,
        "estimated_adaptation_sop": float(final_m) * float(sop_proxy_total),
        "pred_before": pred_before,
        "correct_before": int(bool(correct_before)),
        "entropy_before": entropy_before,
        "max_probability_before": max_probability_before,
        "margin_before": margin_before,
        "pred_after": pred_after,
        "correct_after": int(bool(correct_after)),
        "entropy_after": entropy_after,
        "max_probability_after": max_probability_after,
        "margin_after": margin_after,
        "transition": transition_label(bool(correct_before), bool(correct_after)),
        "gate_time_sec": gate_time_sec,
        "adapt_time_sec": adapt_time_sec,
        "total_time_sec": total_time_sec,
    }
    if extras:
        row.update(extras)
    return row


def summarize_records(method: str, corruption: str, rows: list[dict[str, Any]], checkpoint_path: Path, sample_log_path: Path) -> dict[str, Any]:
    family = FAMILY_MAP.get(corruption, "unknown")
    accuracy = mean_or_none([float(row["correct_after"]) for row in rows])
    avg_time = mean_or_none([float(row["total_time_sec"]) for row in rows])
    total_time = float(sum(float(row["total_time_sec"]) for row in rows)) if rows else 0.0
    avg_m = mean_or_none([float(row["final_M"]) for row in rows])
    adapt_ratio = mean_or_none([1.0 if int(row["final_M"]) > 0 else 0.0 for row in rows])
    total_space_sop = float(sum(32.0 * float(row["sop_proxy_total"]) for row in rows)) if rows else 0.0
    total_estimated_sop = float(sum(float(row["estimated_adaptation_sop"]) for row in rows)) if rows else 0.0
    normalized_sop = safe_div(total_estimated_sop, total_space_sop)
    if normalized_sop is None and method == "repo_style_no_adapt":
        normalized_sop = 0.0
    if method == "repo_style_space":
        normalized_sop = 1.0
    sop_reduction = None if normalized_sop is None else 1.0 - normalized_sop
    transitions = defaultdict(int)
    base_to_final = defaultdict(int)
    for row in rows:
        transition = row.get("transition")
        if transition:
            transitions[str(transition)] += 1
        base_to_final[f"{int(row['base_M'])}->{int(row['final_M'])}"] += 1
    target_ratio = TARGET_SOP_RATIOS.get(method)
    budget_pressures = [float(row["budget_pressure"]) for row in rows if row.get("budget_pressure") not in (None, "", "N/A")]
    entropy_values = [float(row["entropy_before"]) for row in rows if row.get("entropy_before") not in (None, "", "N/A")]
    rank128_values = [float(row["rank128"]) for row in rows if row.get("rank128") not in (None, "", "N/A")]
    rank256_values = [float(row["rank256"]) for row in rows if row.get("rank256") not in (None, "", "N/A")]
    rankcum_values = [float(row["rankcum"]) for row in rows if row.get("rankcum") not in (None, "", "N/A")]
    rank_ensemble_values = [float(row["rank_ensemble"]) for row in rows if row.get("rank_ensemble") not in (None, "", "N/A")]
    base_counts = defaultdict(int)
    final_counts = defaultdict(int)
    for row in rows:
        base_counts[int(row["base_M"])] += 1
        final_counts[int(row["final_M"])] += 1
    return {
        "method": method,
        "method_display": display_name(method),
        "corruption": corruption,
        "family": family,
        "severity": int(rows[0]["severity"]) if rows else None,
        "seed": int(rows[0]["seed"]) if rows else None,
        "stream_order": "original",
        "adaptation_mode": rows[0].get("adaptation_mode") if rows else None,
        "num_samples": len(rows),
        "accuracy": accuracy,
        "avg_time_per_sample": avg_time,
        "total_time": total_time,
        "avg_M": avg_m,
        "adapt_ratio": adapt_ratio,
        "normalized_sop_vs_space": normalized_sop,
        "sop_reduction_vs_space": sop_reduction,
        "avg_estimated_adaptation_sop": mean_or_none([float(row["estimated_adaptation_sop"]) for row in rows]),
        "total_estimated_adaptation_sop": total_estimated_sop,
        "target_sop_ratio": target_ratio,
        "achieved_sop_ratio": normalized_sop,
        "budget_pressure_mean": mean_or_none(budget_pressures),
        "budget_pressure_final": budget_pressures[-1] if budget_pressures else None,
        "cap_count": int(sum(1 for row in rows if bool(row.get("was_capped", False)))),
        "cap_ratio_observed": mean_or_none([1.0 if bool(row.get("was_capped", False)) else 0.0 for row in rows]),
        "cap_steps_mean": mean_or_none([float(row.get("cap_steps", 0)) for row in rows]),
        "entropy_mean": mean_or_none(entropy_values),
        "entropy_std": std_or_none(entropy_values),
        "rank128_mean": mean_or_none(rank128_values),
        "rank128_std": std_or_none(rank128_values),
        "rank256_mean": mean_or_none(rank256_values),
        "rank256_std": std_or_none(rank256_values),
        "rankcum_mean": mean_or_none(rankcum_values),
        "rankcum_std": std_or_none(rankcum_values),
        "rank_ensemble_mean": mean_or_none(rank_ensemble_values),
        "rank_ensemble_std": std_or_none(rank_ensemble_values),
        "CC": transitions.get("CC", 0),
        "CW": transitions.get("CW", 0),
        "WC": transitions.get("WC", 0),
        "WW": transitions.get("WW", 0),
        "harmed_count": transitions.get("CW", 0),
        "rescued_count": transitions.get("WC", 0),
        "net_rescue": transitions.get("WC", 0) - transitions.get("CW", 0),
        "base_M_distribution": json.dumps({str(k): int(v) for k, v in sorted(base_counts.items())}),
        "final_M_distribution": json.dumps({str(k): int(v) for k, v in sorted(final_counts.items())}),
        "base_to_final_transition_matrix": json.dumps(dict(sorted(base_to_final.items()))),
        "sample_log_path": str(sample_log_path.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "proxy_name": "spike_count_x_downstream_fanout_proxy",
    }


def all_job_keys(corruptions: list[str]) -> list[str]:
    return [f"{corruption}::{method}" for corruption in corruptions for method in METHODS]


def progress_paths(output_dir: Path) -> tuple[Path, Path]:
    return output_dir / "phase11a_progress.json", output_dir / "phase11a_progress.log"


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
    jobs = all_job_keys(corruptions)
    completed = list(dict.fromkeys(progress.get("completed_job_keys", [])))
    failed = list(dict.fromkeys(progress.get("failed_job_keys", [])))
    skipped = list(dict.fromkeys(progress.get("skipped_job_keys", [])))
    pending = [job for job in jobs if job not in completed and job not in failed and job not in skipped]
    progress["completed_job_keys"] = completed
    progress["failed_job_keys"] = failed
    progress["skipped_job_keys"] = skipped
    progress["pending_job_keys"] = pending
    progress["completed_jobs"] = len(completed)
    progress["failed_jobs"] = len(failed)
    progress["skipped_jobs"] = len(skipped)
    total = len(jobs)
    progress["total_jobs"] = total
    progress["percent_complete"] = 100.0 * len(completed) / total if total else 100.0
    progress["last_updated_time"] = time.strftime("%Y-%m-%d %H:%M:%S")


def load_progress(output_dir: Path, corruptions: list[str]) -> dict[str, Any]:
    json_path, _ = progress_paths(output_dir)
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            progress = json.load(f)
    else:
        progress = init_progress_state(corruptions)
    refresh_progress_state(progress, corruptions)
    return progress


def write_progress(output_dir: Path, progress: dict[str, Any], message: str | None = None) -> None:
    json_path, log_path = progress_paths(output_dir)
    save_json(json_path, progress)
    if message:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{progress['last_updated_time']}] {message}\n")


def load_raw_dataset(data_root: Path, corruption: str, severity: int) -> CIFAR10C:
    return CIFAR10C(root=str(data_root), name=corruption, transform=None, level=severity)


def compute_sop_proxy_rows(args: argparse.Namespace, corruption: str, checkpoint_path: Path, output_dir: Path) -> list[dict[str, Any]]:
    per_corruption_dir = output_dir / "sop_proxy_rows"
    per_corruption_dir.mkdir(parents=True, exist_ok=True)
    csv_path = per_corruption_dir / f"{corruption}_sop_proxy.csv"
    if csv_path.exists() and not args.force:
        rows = read_csv_rows(csv_path)
        if len(rows) >= args.num_samples:
            return [dict(row) for row in rows[: args.num_samples]]

    dataset = load_raw_dataset(Path(args.data_root), corruption, args.severity)
    model, _ = build_model(args.num_steps, args.leak_mem, checkpoint_path)
    rows: list[dict[str, Any]] = []
    for sample_index in range(min(args.num_samples, len(dataset))):
        img_np, label = dataset[sample_index]
        img_tensor = TEST_TRANSFORM(Image.fromarray(img_np)).unsqueeze(0).cuda(non_blocking=True)
        start = time.perf_counter()
        result = evaluate_single(model, img_tensor, collect_stats=True)
        elapsed = time.perf_counter() - start
        row = {
            "corruption": corruption,
            "family": FAMILY_MAP.get(corruption, "unknown"),
            "severity": args.severity,
            "seed": args.seed,
            "sample_index": sample_index,
            "original_sample_index": sample_index,
            "label": int(label),
            "pred_before": int(result["pred"]),
            "correct_before": int(result["pred"] == int(label)),
            "entropy_before": result["entropy"],
            "max_probability_before": result["max_probability"],
            "margin_before": result["margin"],
            "gate_time_sec": elapsed,
            "proxy_name": "spike_count_x_downstream_fanout_proxy",
            **result["stats"],
        }
        row["pred_after"] = row["pred_before"]
        row["correct_after"] = row["correct_before"]
        row["entropy_after"] = row["entropy_before"]
        row["max_probability_after"] = row["max_probability_before"]
        row["margin_after"] = row["margin_before"]
        row["base_M"] = 0
        row["final_M"] = 0
        row["estimated_adaptation_sop"] = 0.0
        row["transition"] = "CC" if row["correct_before"] else "WW"
        row["adapt_time_sec"] = 0.0
        row["total_time_sec"] = elapsed
        rows.append(row)
    write_csv(csv_path, rows)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def ensure_no_adapt_outputs(args: argparse.Namespace, corruption: str, sop_rows: list[dict[str, Any]], output_dir: Path, checkpoint_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    runs_dir = output_dir / "runs"
    sample_dir = output_dir / "sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_json = runs_dir / f"{corruption}_repo_style_no_adapt.json"
    output_csv = sample_dir / f"{corruption}_repo_style_no_adapt.csv"
    if output_json.exists() and output_csv.exists() and not args.force:
        return json.loads(output_json.read_text(encoding="utf-8")), [dict(row) for row in read_csv_rows(output_csv)], True

    rows = []
    for sop_row in sop_rows:
        rows.append(
            standard_record(
                method="repo_style_no_adapt",
                corruption=corruption,
                severity=args.severity,
                seed=args.seed,
                sample_index=int(sop_row["sample_index"]),
                label=int(sop_row["label"]),
                sop_proxy_total=float(sop_row["sop_proxy_total"]),
                total_spike_count=float(sop_row["total_spike_count"]),
                pred_before=int(sop_row["pred_before"]),
                correct_before=bool(int(sop_row["correct_before"])),
                entropy_before=float(sop_row["entropy_before"]),
                max_probability_before=float(sop_row["max_probability_before"]),
                margin_before=float(sop_row["margin_before"]),
                base_m=0,
                final_m=0,
                pred_after=int(sop_row["pred_before"]),
                correct_after=bool(int(sop_row["correct_before"])),
                entropy_after=float(sop_row["entropy_before"]),
                max_probability_after=float(sop_row["max_probability_before"]),
                margin_after=float(sop_row["margin_before"]),
                gate_time_sec=float(sop_row["gate_time_sec"]),
                adapt_time_sec=0.0,
                total_time_sec=float(sop_row["gate_time_sec"]),
                adaptation_mode="eval",
                extras={
                    "rank128": None,
                    "rank256": None,
                    "rankcum": None,
                    "rank_ensemble": None,
                    "budget_pressure": None,
                    "cumulative_allowed_sop": None,
                    "cumulative_spent_sop_before": None,
                    "cumulative_spent_sop_after": None,
                    "projected_base_cost": None,
                    "final_cost": 0.0,
                    "was_capped": False,
                    "cap_steps": 0,
                    "warmup_policy": "none",
                },
            )
        )
    summary = summarize_records("repo_style_no_adapt", corruption, rows, checkpoint_path, output_csv)
    write_csv(output_csv, rows)
    save_json(output_json, summary)
    return summary, rows, False


def run_space_job(args: argparse.Namespace, corruption: str, sop_rows: list[dict[str, Any]], output_dir: Path, checkpoint_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    runs_dir = output_dir / "runs"
    sample_dir = output_dir / "sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_json = runs_dir / f"{corruption}_repo_style_space.json"
    output_csv = sample_dir / f"{corruption}_repo_style_space.csv"
    if output_json.exists() and output_csv.exists() and not args.force:
        return json.loads(output_json.read_text(encoding="utf-8")), [dict(row) for row in read_csv_rows(output_csv)], True

    dataset = load_raw_dataset(Path(args.data_root), corruption, args.severity)
    _, base_state = build_model(args.num_steps, args.leak_mem, checkpoint_path)
    rows: list[dict[str, Any]] = []
    model = SNN_VGG9_BNTT(num_steps=args.num_steps, leak_mem=args.leak_mem, img_size=32, num_cls=10).cuda()
    for sop_row in sop_rows:
        sample_index = int(sop_row["sample_index"])
        img_np, label = dataset[sample_index]
        image = Image.fromarray(img_np)
        img_tensor = TEST_TRANSFORM(image).unsqueeze(0)
        start = time.perf_counter()
        model.load_state_dict(base_state, strict=True)
        adapt_loss = adapt_one_step(model, image, 32, args.lr, args.augment_strength, args.adaptation_mode)
        eval_result = evaluate_single(model, img_tensor, collect_stats=False)
        adapt_elapsed = time.perf_counter() - start
        row = standard_record(
            method="repo_style_space",
            corruption=corruption,
            severity=args.severity,
            seed=args.seed,
            sample_index=sample_index,
            label=int(label),
            sop_proxy_total=float(sop_row["sop_proxy_total"]),
            total_spike_count=float(sop_row["total_spike_count"]),
            pred_before=int(sop_row["pred_before"]),
            correct_before=bool(int(sop_row["correct_before"])),
            entropy_before=float(sop_row["entropy_before"]),
            max_probability_before=float(sop_row["max_probability_before"]),
            margin_before=float(sop_row["margin_before"]),
            base_m=32,
            final_m=32,
            pred_after=int(eval_result["pred"]),
            correct_after=bool(int(eval_result["pred"]) == int(label)),
            entropy_after=float(eval_result["entropy"]),
            max_probability_after=float(eval_result["max_probability"]),
            margin_after=float(eval_result["margin"]),
            gate_time_sec=float(sop_row["gate_time_sec"]),
            adapt_time_sec=adapt_elapsed,
            total_time_sec=float(sop_row["gate_time_sec"]) + adapt_elapsed,
            adaptation_mode=args.adaptation_mode,
            extras={
                "rank128": None,
                "rank256": None,
                "rankcum": None,
                "rank_ensemble": None,
                "budget_pressure": None,
                "cumulative_allowed_sop": None,
                "cumulative_spent_sop_before": None,
                "cumulative_spent_sop_after": None,
                "projected_base_cost": float(32.0 * float(sop_row["sop_proxy_total"])),
                "final_cost": float(32.0 * float(sop_row["sop_proxy_total"])),
                "was_capped": False,
                "cap_steps": 0,
                "warmup_policy": "space_full",
                "adapt_loss": adapt_loss,
            },
        )
        rows.append(row)
    summary = summarize_records("repo_style_space", corruption, rows, checkpoint_path, output_csv)
    write_csv(output_csv, rows)
    save_json(output_json, summary)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, rows, False


def run_online_job(args: argparse.Namespace, corruption: str, method: str, sop_rows: list[dict[str, Any]], output_dir: Path, checkpoint_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    runs_dir = output_dir / "runs"
    sample_dir = output_dir / "sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_json = runs_dir / f"{corruption}_{method}.json"
    output_csv = sample_dir / f"{corruption}_{method}.csv"
    if output_json.exists() and output_csv.exists() and not args.force:
        return json.loads(output_json.read_text(encoding="utf-8")), [dict(row) for row in read_csv_rows(output_csv)], True

    dataset = load_raw_dataset(Path(args.data_root), corruption, args.severity)
    _, base_state = build_model(args.num_steps, args.leak_mem, checkpoint_path)
    target_ratio = TARGET_SOP_RATIOS[method]
    rows: list[dict[str, Any]] = []
    short_buffer: deque[float] = deque(maxlen=128)
    long_buffer: deque[float] = deque(maxlen=256)
    cumulative_values: list[float] = []
    cumulative_full_space_sop = 0.0
    cumulative_spent_sop = 0.0
    warmup_thresholds = parse_float_triplet(args.warmup_thresholds)
    model = SNN_VGG9_BNTT(num_steps=args.num_steps, leak_mem=args.leak_mem, img_size=32, num_cls=10).cuda()

    for sop_row in sop_rows:
        sample_index = int(sop_row["sample_index"])
        img_np, label = dataset[sample_index]
        image = Image.fromarray(img_np)
        img_tensor = TEST_TRANSFORM(image).unsqueeze(0)
        entropy_before = float(sop_row["entropy_before"])
        decision = compute_budget_decision(
            entropy_before=entropy_before,
            entropy_history_short=short_buffer,
            entropy_history_long=long_buffer,
            entropy_history_cum=cumulative_values,
            warmup_thresholds=warmup_thresholds,
            warmup_min_samples=args.warmup_min_samples,
            warmup_mode=args.warmup_mode,
        )
        base_m = int(decision["base_M"])
        cumulative_full_space_sop += 32.0 * float(sop_row["sop_proxy_total"])
        final_m = base_m
        cap_info = {
            "final_M": base_m,
            "projected_base_cost": float(base_m) * float(sop_row["sop_proxy_total"]),
            "final_cost": float(base_m) * float(sop_row["sop_proxy_total"]),
            "cumulative_allowed_sop": None,
            "cumulative_spent_sop_before": cumulative_spent_sop,
            "cumulative_spent_sop_after": cumulative_spent_sop + float(base_m) * float(sop_row["sop_proxy_total"]),
            "budget_pressure": None,
            "was_capped": False,
            "cap_steps": 0,
        }
        if target_ratio is not None:
            cap_info = apply_sop_cap(
                base_m=base_m,
                sop_proxy_total=float(sop_row["sop_proxy_total"]),
                target_ratio=float(target_ratio),
                cumulative_full_space_sop=cumulative_full_space_sop,
                cumulative_spent_sop_before=cumulative_spent_sop,
            )
            final_m = int(cap_info["final_M"])
        start = time.perf_counter()
        model.load_state_dict(base_state, strict=True)
        adapt_loss = adapt_one_step(model, image, final_m, args.lr, args.augment_strength, args.adaptation_mode)
        eval_result = evaluate_single(model, img_tensor, collect_stats=False)
        adapt_elapsed = time.perf_counter() - start
        cumulative_spent_sop = float(cap_info["cumulative_spent_sop_after"])
        row = standard_record(
            method=method,
            corruption=corruption,
            severity=args.severity,
            seed=args.seed,
            sample_index=sample_index,
            label=int(label),
            sop_proxy_total=float(sop_row["sop_proxy_total"]),
            total_spike_count=float(sop_row["total_spike_count"]),
            pred_before=int(sop_row["pred_before"]),
            correct_before=bool(int(sop_row["correct_before"])),
            entropy_before=entropy_before,
            max_probability_before=float(sop_row["max_probability_before"]),
            margin_before=float(sop_row["margin_before"]),
            base_m=base_m,
            final_m=final_m,
            pred_after=int(eval_result["pred"]),
            correct_after=bool(int(eval_result["pred"]) == int(label)),
            entropy_after=float(eval_result["entropy"]),
            max_probability_after=float(eval_result["max_probability"]),
            margin_after=float(eval_result["margin"]),
            gate_time_sec=float(sop_row["gate_time_sec"]),
            adapt_time_sec=adapt_elapsed,
            total_time_sec=float(sop_row["gate_time_sec"]) + adapt_elapsed,
            adaptation_mode=args.adaptation_mode,
            extras={
                "rank128": decision.get("rank128"),
                "rank256": decision.get("rank256"),
                "rankcum": decision.get("rankcum"),
                "rank_ensemble": decision.get("rank_ensemble"),
                "mean_entropy_128": decision.get("mean_entropy_128"),
                "std_entropy_128": decision.get("std_entropy_128"),
                "mean_entropy_256": decision.get("mean_entropy_256"),
                "std_entropy_256": decision.get("std_entropy_256"),
                "mean_entropy_cum": decision.get("mean_entropy_cum"),
                "std_entropy_cum": decision.get("std_entropy_cum"),
                "warmup_policy": decision.get("warmup_policy"),
                "budget_pressure": cap_info.get("budget_pressure"),
                "cumulative_allowed_sop": cap_info.get("cumulative_allowed_sop"),
                "cumulative_spent_sop_before": cap_info.get("cumulative_spent_sop_before"),
                "cumulative_spent_sop_after": cap_info.get("cumulative_spent_sop_after"),
                "projected_base_cost": cap_info.get("projected_base_cost"),
                "final_cost": cap_info.get("final_cost"),
                "was_capped": cap_info.get("was_capped"),
                "cap_steps": cap_info.get("cap_steps"),
                "adapt_loss": adapt_loss,
            },
        )
        rows.append(row)
        short_buffer.append(entropy_before)
        long_buffer.append(entropy_before)
        cumulative_values.append(entropy_before)
    summary = summarize_records(method, corruption, rows, checkpoint_path, output_csv)
    write_csv(output_csv, rows)
    save_json(output_json, summary)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, rows, False


def add_comparison_fields(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_corruption_method = {(row["corruption"], row["method"]): row for row in per_rows}
    updated = []
    for row in per_rows:
        new_row = dict(row)
        corruption = row["corruption"]
        space_row = by_corruption_method.get((corruption, "repo_style_space"))
        no_adapt_row = by_corruption_method.get((corruption, "repo_style_no_adapt"))
        if space_row:
            if row["method"] == "repo_style_space":
                new_row["accuracy_gap_vs_SPACE"] = 0.0
                new_row["normalized_sop_gap_vs_SPACE"] = 0.0
                new_row["runtime_reduction_vs_SPACE"] = 0.0
                new_row["avg_M_reduction_vs_SPACE"] = 0.0
            else:
                space_acc = to_float(space_row.get("accuracy"))
                row_acc = to_float(row.get("accuracy"))
                new_row["accuracy_gap_vs_SPACE"] = row_acc - space_acc if row_acc is not None and space_acc is not None else None
                space_sop = to_float(space_row.get("normalized_sop_vs_space"))
                row_sop = to_float(row.get("normalized_sop_vs_space"))
                new_row["normalized_sop_gap_vs_SPACE"] = row_sop - space_sop if row_sop is not None and space_sop is not None else None
                space_time = to_float(space_row.get("avg_time_per_sample"))
                row_time = to_float(row.get("avg_time_per_sample"))
                new_row["runtime_reduction_vs_SPACE"] = 1.0 - safe_div(row_time or 0.0, space_time or 1.0) if space_time is not None else None
                space_m = to_float(space_row.get("avg_M"))
                row_m = to_float(row.get("avg_M"))
                new_row["avg_M_reduction_vs_SPACE"] = 1.0 - safe_div(row_m or 0.0, space_m or 1.0) if space_m is not None else None
        if no_adapt_row:
            no_acc = to_float(no_adapt_row.get("accuracy"))
            row_acc = to_float(row.get("accuracy"))
            new_row["accuracy_gap_vs_NoAdapt"] = row_acc - no_acc if row_acc is not None and no_acc is not None else None
        updated.append(new_row)
    return updated


def family_summary_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_rows:
        grouped[(row["family"], row["method"])].append(row)
    summary_rows = []
    for (family, method), rows in grouped.items():
        summary_rows.append(
            {
                "family": family,
                "method": method,
                "method_display": display_name(method),
                "num_corruptions": len(rows),
                "mean_accuracy": mean_or_none([to_float(row.get("accuracy")) for row in rows if to_float(row.get("accuracy")) is not None]),
                "mean_accuracy_gap_vs_SPACE": mean_or_none([to_float(row.get("accuracy_gap_vs_SPACE")) for row in rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None]),
                "mean_normalized_sop": mean_or_none([to_float(row.get("normalized_sop_vs_space")) for row in rows if to_float(row.get("normalized_sop_vs_space")) is not None]),
                "mean_sop_reduction": mean_or_none([to_float(row.get("sop_reduction_vs_space")) for row in rows if to_float(row.get("sop_reduction_vs_space")) is not None]),
                "mean_avg_M": mean_or_none([to_float(row.get("avg_M")) for row in rows if to_float(row.get("avg_M")) is not None]),
                "mean_runtime": mean_or_none([to_float(row.get("avg_time_per_sample")) for row in rows if to_float(row.get("avg_time_per_sample")) is not None]),
                "mean_net_rescue": mean_or_none([to_float(row.get("net_rescue")) for row in rows if to_float(row.get("net_rescue")) is not None]),
                "num_ge_space": sum(1 for row in rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None and float(row["accuracy_gap_vs_SPACE"]) >= 0),
                "num_lt_space": sum(1 for row in rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None and float(row["accuracy_gap_vs_SPACE"]) < 0),
            }
        )
    return sorted(summary_rows, key=lambda row: (row["family"], method_sort_key(row["method"])))


def overall_summary_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_rows:
        grouped[row["method"]].append(row)
    rows = []
    for method, method_rows in grouped.items():
        rows.append(
            {
                "method": method,
                "method_display": display_name(method),
                "num_corruptions": len(method_rows),
                "mean_accuracy": mean_or_none([to_float(row.get("accuracy")) for row in method_rows if to_float(row.get("accuracy")) is not None]),
                "mean_accuracy_gap_vs_SPACE": mean_or_none([to_float(row.get("accuracy_gap_vs_SPACE")) for row in method_rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None]),
                "mean_normalized_sop": mean_or_none([to_float(row.get("normalized_sop_vs_space")) for row in method_rows if to_float(row.get("normalized_sop_vs_space")) is not None]),
                "mean_sop_reduction": mean_or_none([to_float(row.get("sop_reduction_vs_space")) for row in method_rows if to_float(row.get("sop_reduction_vs_space")) is not None]),
                "mean_avg_M": mean_or_none([to_float(row.get("avg_M")) for row in method_rows if to_float(row.get("avg_M")) is not None]),
                "mean_runtime": mean_or_none([to_float(row.get("avg_time_per_sample")) for row in method_rows if to_float(row.get("avg_time_per_sample")) is not None]),
                "mean_net_rescue": mean_or_none([to_float(row.get("net_rescue")) for row in method_rows if to_float(row.get("net_rescue")) is not None]),
                "num_ge_space": sum(1 for row in method_rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None and float(row["accuracy_gap_vs_SPACE"]) >= 0),
                "num_lt_space": sum(1 for row in method_rows if to_float(row.get("accuracy_gap_vs_SPACE")) is not None and float(row["accuracy_gap_vs_SPACE"]) < 0),
            }
        )
    return sorted(rows, key=lambda row: method_sort_key(row["method"]))


def space_comparison_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "corruption": row["corruption"],
                "family": row["family"],
                "method": row["method"],
                "method_display": row["method_display"],
                "accuracy": row["accuracy"],
                "accuracy_gap_vs_SPACE": row.get("accuracy_gap_vs_SPACE"),
                "avg_M": row["avg_M"],
                "normalized_sop_vs_space": row["normalized_sop_vs_space"],
                "sop_reduction_vs_space": row["sop_reduction_vs_space"],
                "avg_time_per_sample": row["avg_time_per_sample"],
                "net_rescue": row["net_rescue"],
            }
            for row in per_rows
        ],
        key=lambda row: (row["family"], row["corruption"], method_sort_key(row["method"])),
    )


def sop_summary_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        [
            {
                "corruption": row["corruption"],
                "method": row["method"],
                "target_sop_ratio": row.get("target_sop_ratio"),
                "achieved_sop_ratio": row.get("achieved_sop_ratio"),
                "normalized_sop_vs_space": row.get("normalized_sop_vs_space"),
                "sop_reduction_vs_space": row.get("sop_reduction_vs_space"),
                "avg_estimated_adaptation_sop": row.get("avg_estimated_adaptation_sop"),
                "total_estimated_adaptation_sop": row.get("total_estimated_adaptation_sop"),
                "budget_pressure_mean": row.get("budget_pressure_mean"),
                "budget_pressure_final": row.get("budget_pressure_final"),
                "cap_count": row.get("cap_count"),
                "cap_ratio_observed": row.get("cap_ratio_observed"),
            }
            for row in per_rows
        ],
        key=lambda row: (FAMILY_MAP.get(row["corruption"], "unknown"), row["corruption"], method_sort_key(row["method"])),
    )


def transition_rows(per_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in per_rows:
        transition_json = row.get("base_to_final_transition_matrix")
        if not transition_json:
            continue
        matrix = json.loads(transition_json)
        for key, count in matrix.items():
            base_m, final_m = key.split("->")
            rows.append(
                {
                    "corruption": row["corruption"],
                    "family": row["family"],
                    "method": row["method"],
                    "base_M": int(base_m),
                    "final_M": int(final_m),
                    "count": int(count),
                }
            )
    return rows


def generate_figures(output_dir: Path, per_rows: list[dict[str, Any]], family_rows: list[dict[str, Any]], overall_rows: list[dict[str, Any]], transition_rows_all: list[dict[str, Any]], cross_rows: list[dict[str, Any]] | None = None) -> None:
    if not per_rows:
        return
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    corruptions = EXPECTED_CORRUPTIONS
    x = np.arange(len(corruptions))
    width = 0.16

    def values_for(method: str, key: str) -> list[float]:
        lookup = {row["corruption"]: row for row in per_rows if row["method"] == method}
        return [to_float(lookup.get(c, {}).get(key)) or 0.0 for c in corruptions]

    fig, ax = plt.subplots(figsize=(18, 6))
    for offset, method in enumerate(METHODS):
        ax.bar(x + (offset - 2) * width, values_for(method, "accuracy"), width=width, label=display_name(method), color=METHOD_COLORS[method])
    ax.set_xticks(x)
    ax.set_xticklabels(corruptions, rotation=45, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 11A Accuracy by Corruption")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_accuracy_by_corruption.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(18, 6))
    for offset, method in enumerate(METHODS):
        ax.bar(x + (offset - 2) * width, values_for(method, "normalized_sop_vs_space"), width=width, label=display_name(method), color=METHOD_COLORS[method])
    ax.set_xticks(x)
    ax.set_xticklabels(corruptions, rotation=45, ha="right")
    ax.set_ylabel("Normalized SOP vs SPACE")
    ax.set_title("Phase 11A Normalized SOP by Corruption")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_normalized_sop_by_corruption.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for method in METHODS:
        method_rows = [row for row in per_rows if row["method"] == method]
        ax.scatter(
            mean_or_none([to_float(row.get("normalized_sop_vs_space")) for row in method_rows if to_float(row.get("normalized_sop_vs_space")) is not None]),
            mean_or_none([to_float(row.get("accuracy")) for row in method_rows if to_float(row.get("accuracy")) is not None]),
            label=display_name(method),
            color=METHOD_COLORS[method],
            s=80,
        )
    ax.set_xlabel("Normalized SOP vs SPACE")
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 11A Accuracy / SOP Trade-off")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_accuracy_sop_tradeoff.png", dpi=200)
    plt.close(fig)

    families = ["noise", "blur", "weather", "digital"]
    x_family = np.arange(len(families))
    fig, ax = plt.subplots(figsize=(12, 5))
    for offset, method in enumerate(METHODS):
        lookup = {(row["family"], row["method"]): row for row in family_rows}
        vals = [to_float(lookup.get((family, method), {}).get("mean_accuracy")) or 0.0 for family in families]
        ax.bar(x_family + (offset - 2) * width, vals, width=width, label=display_name(method), color=METHOD_COLORS[method])
    ax.set_xticks(x_family)
    ax.set_xticklabels(families)
    ax.set_ylabel("Mean accuracy")
    ax.set_title("Phase 11A Family Accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_family_accuracy.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for offset, method in enumerate(METHODS):
        lookup = {(row["family"], row["method"]): row for row in family_rows}
        vals = [to_float(lookup.get((family, method), {}).get("mean_sop_reduction")) or 0.0 for family in families]
        ax.bar(x_family + (offset - 2) * width, vals, width=width, label=display_name(method), color=METHOD_COLORS[method])
    ax.set_xticks(x_family)
    ax.set_xticklabels(families)
    ax.set_ylabel("Mean SOP reduction vs SPACE")
    ax.set_title("Phase 11A Family SOP Reduction")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_family_sop_reduction.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(18, 6))
    for method in METHODS:
        if method == "repo_style_space":
            continue
        vals = values_for(method, "accuracy_gap_vs_SPACE")
        ax.plot(corruptions, vals, marker="o", label=display_name(method), color=METHOD_COLORS[method])
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_ylabel("Accuracy gap vs SPACE")
    ax.set_title("Phase 11A Accuracy Gap vs SPACE")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_space_gap_by_corruption.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for method in ["rank_ensemble_sop_cap_0p20", "rank_ensemble_sop_cap_0p30"]:
        method_rows = [row for row in per_rows if row["method"] == method]
        ax.scatter(
            [to_float(row.get("normalized_sop_vs_space")) or 0.0 for row in method_rows],
            [to_float(row.get("accuracy")) or 0.0 for row in method_rows],
            label=display_name(method),
            color=METHOD_COLORS[method],
        )
    ax.set_xlabel("Normalized SOP vs SPACE")
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 11A SOP-Cap 0.20 vs 0.30")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_sopcap20_vs_30.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    agg = defaultdict(int)
    for row in transition_rows_all:
        if row["method"] in ONLINE_METHODS:
            agg[(row["base_M"], row["final_M"])] += int(row["count"])
    grid = np.zeros((4, 4), dtype=float)
    levels = [0, 8, 16, 32]
    idx = {level: i for i, level in enumerate(levels)}
    for (base_m, final_m), count in agg.items():
        grid[idx[int(base_m)], idx[int(final_m)]] += count
    im = ax.imshow(grid, cmap="Blues")
    ax.set_xticks(range(4))
    ax.set_xticklabels(levels)
    ax.set_yticks(range(4))
    ax.set_yticklabels(levels)
    ax.set_xlabel("Final M")
    ax.set_ylabel("Base M")
    ax.set_title("Phase 11A Base-to-Final M Transition Summary")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(grid[i, j]), ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_phase11a_base_to_final_M_transition_summary.png", dpi=200)
    plt.close(fig)

    if cross_rows:
        fig, ax = plt.subplots(figsize=(8, 6))
        for row in cross_rows:
            ax.scatter(
                to_float(row.get("mean_normalized_sop")) or 0.0,
                to_float(row.get("mean_accuracy")) or 0.0,
                label=f"{row['architecture']} / {display_name(row['method'])}",
                s=70,
            )
        ax.set_xlabel("Mean normalized SOP")
        ax.set_ylabel("Mean accuracy")
        ax.set_title("r11 vs Second Architecture Trade-off (1k)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_cross_arch_accuracy_sop_tradeoff.png", dpi=200)
        plt.close(fig)


def build_report(
    args: argparse.Namespace,
    architecture_text: str,
    mapping_text: str,
    per_rows: list[dict[str, Any]],
    family_rows: list[dict[str, Any]],
    overall_rows: list[dict[str, Any]],
    cross_rows: list[dict[str, Any]] | None,
    audit_reference: dict[str, float] | None = None,
) -> str:
    representative_rows = [row for row in per_rows if row["corruption"] in REPRESENTATIVE_CORRUPTIONS]
    smoke_rows = [row for row in per_rows if row["corruption"] == "gaussian_noise" and int(row.get("num_samples") or 0) <= 20]
    lines = [
        "# Phase 11A Second-Architecture SOP-Cap Report",
        "",
        "## Protocol",
        "",
        "- Architecture: `bntt` (`SNN_VGG9_BNTT`)",
        f"- Severity: `{args.severity}`",
        f"- Sample scope: first `{args.num_samples}` per corruption",
        f"- Warm-up minimum: `{args.warmup_min_samples}`",
        f"- Warm-up thresholds: `{args.warmup_thresholds}`",
        f"- Warm-up mode: `{args.warmup_mode}`",
        f"- Requested adaptation mode: `{args.adaptation_mode}`",
        f"- Effective adaptation mode: `{normalized_adaptation_mode(args.adaptation_mode)}`",
        "",
        "## Audit-Based Reason For This Setting",
        "",
        "- The BNTT protocol audit showed that eval-mode adaptation was not protocol-aligned for BNTT.",
        "- Train-mode adaptation matched the original BNTT main.py SPACE behavior on the representative audit corruptions.",
        "- Therefore adaptive Phase 11A BNTT runs should use train-mode/original-compatible adaptation rather than eval-mode adaptation.",
        "",
        "## Selected Architecture and Reason",
        "",
        "- `bntt` was selected because it is the only non-r11 CIFAR-10 architecture folder available in the repository, it has an existing checkpoint, and it already includes original SPACE-style CIFAR-10-C test/adapt code paths.",
        "",
        "## Architecture Inspection",
        "",
        architecture_text,
        "",
        "## Corruption Key Mapping",
        "",
        mapping_text,
        "",
        "## Method Definitions",
        "",
        "- No Adapt: `M=0` for every sample.",
        "- SPACE: `M=32` for every sample.",
        "- Online Q50 Rank Ensemble: online entropy rank over {128,256,cumulative} histories with `M in {0,8,16,32}`.",
        "- SOP-Cap @0.20 / @0.30: rank-ensemble base budget with cumulative SOP cap `32 -> 16 -> 8 -> 0`.",
        "",
        "## SOP Proxy Definition",
        "",
        "- Proxy name: `spike_count_x_downstream_fanout_proxy`.",
        "- Definition: `sop_proxy_total = sum_l spike_count_l x downstream_fanout_proxy_l`.",
        "- BNTT proxy layers: `conv1..conv7` and `fc1`.",
        "- Downstream fanout proxies: next-layer `out_channels x kernel_area` for conv layers, `out_features` for the conv7->fc1 and fc1->fc2 transitions.",
        "- This is a proxy, not exact hardware SOP.",
        "",
        "## SOP-Constrained Formulation",
        "",
        "We view SNN TTA as online budgeted adaptation with sample-wise budgets `M_t in {0, 8, 16, 32}` under `(1/T) * sum_t M_t * SOP(x_t) <= B`, where `B = target_ratio * (1/T) * sum_t 32 * SOP(x_t)`. SPACE corresponds to `M_t = 32` for all samples and normalized SOP `= 1.0`. SOP-Cap @0.20 and @0.30 instantiate `target_ratio = 0.20` and `0.30`.",
        "",
        "## Execution / Reuse",
        "",
        "- This report is generated from the Phase 11A runner outputs in the selected second-architecture folder.",
        "- If only smoke or representative subsets were run, the per-corruption/family/overall tables reflect the completed subset only.",
        "",
        "## Smoke-Test Result",
        "",
    ]
    if smoke_rows:
        lines.append(md_table([{k: row.get(k) for k in ["corruption", "method_display", "accuracy", "avg_M", "normalized_sop_vs_space"]} for row in smoke_rows], ["corruption", "method_display", "accuracy", "avg_M", "normalized_sop_vs_space"]))
    else:
        lines.append("(pending run)")
    lines.extend(
        [
            "",
            "## Representative 4-Corruption Result",
            "",
        ]
    )
    if representative_rows:
        lines.append(md_table([{k: row.get(k) for k in ["corruption", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "net_rescue", "adaptation_mode"]} for row in representative_rows], ["corruption", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "net_rescue", "adaptation_mode"]))
    else:
        lines.append("(pending run)")
    if audit_reference:
        lines.extend(
            [
                "",
                "## Corrected SPACE Validation Table",
                "",
            ]
        )
        space_lookup = {row["corruption"]: row for row in per_rows if row.get("method") == "repo_style_space"}
        validation_rows = []
        for corruption in REPRESENTATIVE_CORRUPTIONS:
            audit_value = audit_reference.get(corruption)
            current_value = to_float(space_lookup.get(corruption, {}).get("accuracy"))
            validation_rows.append(
                {
                    "corruption": corruption,
                    "audit_original_main_space": audit_value,
                    "corrected_phase11a_trainmode_space": current_value,
                    "difference": current_value - audit_value if current_value is not None and audit_value is not None else None,
                }
            )
        lines.append(md_table(validation_rows, ["corruption", "audit_original_main_space", "corrected_phase11a_trainmode_space", "difference"]))
    lines.extend(
        [
            "",
            "## 15-Corruption 1k Result",
            "",
        ]
    )
    if per_rows:
        lines.append(md_table([{k: row.get(k) for k in ["corruption", "family", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "sop_reduction_vs_space", "avg_time_per_sample", "net_rescue", "adaptation_mode"]} for row in per_rows], ["corruption", "family", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "sop_reduction_vs_space", "avg_time_per_sample", "net_rescue", "adaptation_mode"]))
    else:
        lines.append("(pending run)")
    lines.extend(
        [
            "",
            "## Family Summary",
            "",
            md_table([{k: row.get(k) for k in ["family", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]} for row in family_rows], ["family", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]) if family_rows else "(pending run)",
            "",
            "## Overall Summary",
            "",
            md_table([{k: row.get(k) for k in ["method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]} for row in overall_rows], ["method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]) if overall_rows else "(pending run)",
            "",
            "## Cross-Architecture Comparison With r11",
            "",
        ]
    )
    if cross_rows:
        lines.append(md_table(cross_rows, ["architecture", "sample_scope", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop"]))
    else:
        lines.append("(pending run or missing Phase 11A results)")
    lines.extend(
        [
            "",
            "## Failure-Case Analysis",
            "",
            "- Inspect corruptions where `accuracy_gap_vs_SPACE < 0` for SOP-Cap @0.20 and @0.30.",
            "- Compare `SOP-Cap @0.20` against `Online Q50 Rank Ensemble` to identify architecture-specific cap failures.",
            "- Compare weather-family rows between @0.20 and @0.30 to check fog/weather sensitivity.",
            "",
            "## Notes for Paper Writing",
            "",
            "- Report whether the second architecture reproduces the r11 trend using the overall/family tables only after the run is complete.",
            "- Keep sample scope explicit (`1k`) in any cross-architecture statement.",
            "- Do not hide per-corruption failures or architecture-specific mismatches.",
            "- Old eval-mode BNTT Phase 11A outputs should not be used as final results after the protocol audit.",
            "",
            "## Result Summary For Human Review",
            "",
            "- Use the overall summary to check whether SOP-Cap @0.30 remains the safer accuracy-preserving method.",
            "- Use the SOP summary to check whether SOP-Cap @0.20 remains the stronger efficiency variant.",
            "- Use the per-corruption table to inspect whether noise/weather failure patterns match r11.",
            "",
            "## Protocol Warning",
            "",
            "- If this run used `train` or `original_compatible` adaptation mode, treat older eval-mode BNTT outputs as protocol-debug artifacts only.",
        ]
    )
    return "\n".join(lines)


def build_cross_arch_rows(second_arch_overall: list[dict[str, Any]], r11_phase10a_dir: Path) -> list[dict[str, Any]]:
    path = r11_phase10a_dir / "phase10a_overall_summary.csv"
    if not path.exists() or not second_arch_overall:
        return []
    r11_rows = read_csv_rows(path)
    rows = []
    for source_name, source_rows in [("r11", r11_rows), ("second_arch_bntt", second_arch_overall)]:
        for row in source_rows:
            method_lookup = row.get("method") or next((key for key, value in DISPLAY_NAME.items() if value == row.get("method_display")), row.get("method_display"))
            rows.append(
                {
                    "architecture": source_name,
                    "sample_scope": "1k",
                    "method": method_lookup,
                    "method_display": row.get("method_display", display_name(method_lookup)),
                    "mean_accuracy": to_float(row.get("mean_accuracy")) or to_float(row.get("accuracy")),
                    "mean_accuracy_gap_vs_SPACE": to_float(row.get("mean_accuracy_gap_vs_SPACE")) or to_float(row.get("accuracy_gap_vs_SPACE")),
                    "mean_normalized_sop": to_float(row.get("mean_normalized_sop")) or to_float(row.get("normalized_sop_vs_space")),
                }
            )
    return rows


def curate_outputs(output_dir: Path, curated_dir: Path) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    files_to_copy = [
        "phase11a_secondarch_report.md",
        "phase11a_trainmode_protocol_note.md",
        "phase11a_architecture_inspection.md",
        "phase11a_per_corruption_table.csv",
        "phase11a_family_summary.csv",
        "phase11a_overall_summary.csv",
        "phase11a_space_comparison_summary.csv",
        "commands_phase11a_secondarch_sopcap.md",
        "commands_phase11a_bntt_trainmode_rerun.md",
        "phase11a_corruption_key_mapping.md",
    ]
    for name in files_to_copy:
        source = output_dir / name
        if source.exists():
            shutil.copy2(source, curated_dir / name)
    source_manifest = [
        "# Phase 11A Source Manifest",
        "",
        f"- Raw output directory: `{output_dir.resolve()}`",
        f"- Curated directory: `{curated_dir.resolve()}`",
        "- Large per-sample logs remain only in the raw output directory.",
    ]
    write_text(curated_dir / "source_manifest.md", "\n".join(source_manifest))
    readme_lines = [
        "# Phase 11A Second-Architecture SOP-Cap",
        "",
        "Key files:",
        "- `phase11a_secondarch_report.md`",
        "- `phase11a_trainmode_protocol_note.md`",
        "- `phase11a_architecture_inspection.md`",
        "- `phase11a_per_corruption_table.csv`",
        "- `phase11a_family_summary.csv`",
        "- `phase11a_overall_summary.csv`",
        "- `phase11a_space_comparison_summary.csv`",
        "- `commands_phase11a_secondarch_sopcap.md`",
        "- `commands_phase11a_bntt_trainmode_rerun.md`",
    ]
    write_text(curated_dir / "README.md", "\n".join(readme_lines))
    figures_source = output_dir / "figures"
    if figures_source.exists():
        figures_target = curated_dir / "figures"
        if figures_target.exists():
            shutil.rmtree(figures_target)
        shutil.copytree(figures_source, figures_target)


def build_command_files(args: argparse.Namespace, mappings: list[dict[str, str]], available_keys: list[str]) -> None:
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    cross_arch_dir = Path(args.cross_arch_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    cross_arch_dir.mkdir(parents=True, exist_ok=True)

    script_path = BASE_DIR / "run_phase11a_secondarch_sopcap.py"
    bash_python = as_bash_path(args.python_bin)
    data_root = as_bash_path(args.data_root)
    checkpoint = as_bash_path(args.checkpoint)
    r11_dir = as_bash_path(args.r11_phase10a_dir)
    output_bash = as_bash_path(output_dir)
    curated_bash = as_bash_path(curated_dir)
    cross_bash = as_bash_path(cross_arch_dir)
    smoke_output = as_bash_path(DEFAULT_SMOKE_OUTPUT_DIR)
    smoke_curated = as_bash_path(DEFAULT_SMOKE_CURATED_DIR)
    rep4_output = as_bash_path(DEFAULT_REP4_OUTPUT_DIR)
    rep4_curated = as_bash_path(DEFAULT_REP4_CURATED_DIR)
    script_bash = as_bash_path(script_path)

    common_args = (
        f"--python-bin {bash_python} "
        f"--data-root {data_root} "
        f"--checkpoint {checkpoint} "
        f"--r11-phase10a-dir {r11_dir} "
        f"--severity {args.severity} "
        f"--seed {args.seed} "
        f"--num-steps {args.num_steps} "
        f"--leak-mem {args.leak_mem} "
        f"--lr {args.lr} "
        f"--augment-strength {args.augment_strength} "
        f"--warmup-min-samples {args.warmup_min_samples} "
        f"--warmup-thresholds {args.warmup_thresholds} "
        f"--warmup-mode {args.warmup_mode} "
        f"--adaptation-mode {args.adaptation_mode}"
    )

    inspect_command = (
        f"{bash_python} {script_bash} {common_args} "
        f"--output-dir {output_bash} --curated-dir {curated_bash} --cross-arch-dir {cross_bash}"
    )
    smoke_command = (
        f"{bash_python} {script_bash} {common_args} "
        f"--output-dir {smoke_output} --curated-dir {smoke_curated} --cross-arch-dir {cross_bash} "
        f"--num-samples 20 --corruptions gaussian_noise --force --execute-runs"
    )
    rep4_command = (
        f"{bash_python} {script_bash} {common_args} "
        f"--output-dir {rep4_output} --curated-dir {rep4_curated} --cross-arch-dir {cross_bash} "
        f"--num-samples 1000 --corruptions {' '.join(REPRESENTATIVE_CORRUPTIONS)} --execute-runs"
    )
    full_command = (
        f"{bash_python} {script_bash} {common_args} "
        f"--output-dir {output_bash} --curated-dir {curated_bash} --cross-arch-dir {cross_bash} "
        f"--num-samples 1000 --execute-runs"
    )
    resume_command = full_command
    pretty_progress = f"{bash_python} -m json.tool {output_bash}/phase11a_progress.json"
    count_rows = (
        f"[ -f {output_bash}/phase11a_run_summary.csv ] && awk 'END{{print NR-1}}' {output_bash}/phase11a_run_summary.csv || echo 0"
    )
    failed_jobs = (
        f"{bash_python} -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {{}}; print('\\\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" {output_bash}/phase11a_progress.json"
    )
    commands_md = [
        "# Phase 11A Second-Architecture SOP-Cap Commands",
        "",
        "## py_compile",
        "",
        "```bash",
        f"{bash_python} -m py_compile {script_bash}",
        f"{bash_python} -m py_compile {as_bash_path(BASE_DIR / 'model.py')}",
        "```",
        "",
        "## Step 0: Architecture Inspection / Prepare-Only",
        "",
        "```bash",
        inspect_command,
        "```",
        "",
        "## Step 1: 20-Sample Smoke Test",
        "",
        "```bash",
        smoke_command,
        "```",
        "",
        "## Step 2: Representative 4-Corruption 1k",
        "",
        "```bash",
        rep4_command,
        "```",
        "",
        "## Step 3: Full 15-Corruption 1k",
        "",
        "```bash",
        full_command,
        "```",
        "",
        "## Resume",
        "",
        "```bash",
        resume_command,
        "```",
        "",
        "## Progress Checks",
        "",
        "```bash",
        f"tail -f {output_bash}/phase11a_progress.log",
        pretty_progress,
        count_rows,
        failed_jobs,
        f"du -sh {output_bash}",
        "while true; do nvidia-smi; sleep 5; done",
        "```",
        "",
        "## Corruption Keys",
        "",
        "```text",
        *[f"{row['expected_key']} -> {row['repo_valid_key']}" for row in mappings],
        "```",
        "",
        "## Warm-up Note",
        "",
        "- Default command uses fixed r11 warm-up thresholds.",
        "- If smoke entropy statistics look mismatched for BNTT, rerun with `--warmup-mode rank_fallback` before the larger stages.",
        "",
        "## Available Repo Keys",
        "",
        "```text",
        ", ".join(available_keys),
        "```",
    ]
    write_text(output_dir / "commands_phase11a_secondarch_sopcap.md", "\n".join(commands_md))

    run_script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"PYTHON_BIN=\"{bash_python}\"",
        f"SCRIPT=\"{script_bash}\"",
        f"COMMON_ARGS=\"{common_args}\"",
        "",
        "echo '[Phase11A] Step0 prepare-only'",
        f"$PYTHON_BIN $SCRIPT $COMMON_ARGS --output-dir \"{output_bash}\" --curated-dir \"{curated_bash}\" --cross-arch-dir \"{cross_bash}\"",
        "",
        "echo '[Phase11A] Step1 smoke gaussian_noise 20'",
        f"$PYTHON_BIN $SCRIPT $COMMON_ARGS --output-dir \"{smoke_output}\" --curated-dir \"{smoke_curated}\" --cross-arch-dir \"{cross_bash}\" --num-samples 20 --corruptions gaussian_noise --force --execute-runs",
        "",
        "echo '[Phase11A] Step2 representative 4-corruption 1k'",
        f"$PYTHON_BIN $SCRIPT $COMMON_ARGS --output-dir \"{rep4_output}\" --curated-dir \"{rep4_curated}\" --cross-arch-dir \"{cross_bash}\" --num-samples 1000 --corruptions {' '.join(REPRESENTATIVE_CORRUPTIONS)} --execute-runs",
        "",
        "echo '[Phase11A] Step3 full 15-corruption 1k'",
        f"$PYTHON_BIN $SCRIPT $COMMON_ARGS --output-dir \"{output_bash}\" --curated-dir \"{curated_bash}\" --cross-arch-dir \"{cross_bash}\" --num-samples 1000 --execute-runs",
    ]
    write_text(output_dir / "run_phase11a_secondarch_sopcap.sh", "\n".join(run_script_lines))

    progress_script_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"RAW_DIR=\"{output_bash}\"",
        f"PYTHON_BIN=\"{bash_python}\"",
        "echo '[tail progress log]'",
        "tail -n 20 \"$RAW_DIR/phase11a_progress.log\" || true",
        "echo ''",
        "echo '[progress json]'",
        "cat \"$RAW_DIR/phase11a_progress.json\" || true",
        "echo ''",
        "echo '[pretty progress json]'",
        "$PYTHON_BIN -m json.tool \"$RAW_DIR/phase11a_progress.json\" || true",
        "echo ''",
        "echo '[completed rows]'",
        "[ -f \"$RAW_DIR/phase11a_run_summary.csv\" ] && awk 'END{print NR-1}' \"$RAW_DIR/phase11a_run_summary.csv\" || echo 0",
        "echo ''",
        "echo '[failed jobs]'",
        "$PYTHON_BIN -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {}; print('\\\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" \"$RAW_DIR/phase11a_progress.json\"",
        "echo ''",
        "echo '[folder size]'",
        "du -sh \"$RAW_DIR\"",
        "echo ''",
        "echo '[gpu monitor fallback]'",
        "while true; do nvidia-smi; sleep 5; done",
    ]
    write_text(output_dir / "check_phase11a_progress.sh", "\n".join(progress_script_lines))


def build_reuse_manifest(output_dir: Path) -> None:
    lines = [
        "# Phase 11A Reuse Manifest",
        "",
        "- No second-architecture Phase 11A run artifacts are assumed reusable before execution.",
        "- Cross-architecture comparison can reuse r11 Phase 10A 1k summary files if they exist.",
        "- The original BNTT checkpoint is reused from `modelsave/`.",
        "- CIFAR-10-C corruption keys are reused directly from the shared data root.",
    ]
    write_text(output_dir / "phase11a_reuse_manifest.md", "\n".join(lines))


def finalize_reports(args: argparse.Namespace, output_dir: Path, curated_dir: Path, cross_arch_dir: Path) -> None:
    architecture_text = (output_dir / "phase11a_architecture_inspection.md").read_text(encoding="utf-8")
    mapping_text = (output_dir / "phase11a_corruption_key_mapping.md").read_text(encoding="utf-8")
    audit_reference = load_bntt_audit_space_reference(Path(args.bntt_audit_dir))

    run_summary_path = output_dir / "phase11a_run_summary.csv"
    per_rows: list[dict[str, Any]] = read_csv_rows(run_summary_path) if run_summary_path.exists() else []
    family_rows = read_csv_rows(output_dir / "phase11a_family_summary.csv") if (output_dir / "phase11a_family_summary.csv").exists() else []
    overall_rows = read_csv_rows(output_dir / "phase11a_overall_summary.csv") if (output_dir / "phase11a_overall_summary.csv").exists() else []
    cross_rows = read_csv_rows(cross_arch_dir / "cross_arch_r11_vs_secondarch_summary.csv") if (cross_arch_dir / "cross_arch_r11_vs_secondarch_summary.csv").exists() else []

    report = build_report(args, architecture_text, mapping_text, per_rows, family_rows, overall_rows, cross_rows, audit_reference)
    write_text(output_dir / "phase11a_secondarch_report.md", report)
    write_text(output_dir / "phase11a_trainmode_protocol_note.md", build_trainmode_protocol_note(args, per_rows, audit_reference))
    curate_outputs(output_dir, curated_dir)


def run_execution(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    cross_arch_dir = Path(args.cross_arch_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    cross_arch_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    progress = load_progress(output_dir, list(args.corruptions))
    write_progress(output_dir, progress, "starting Phase 11A execution")

    all_summary_rows: list[dict[str, Any]] = []
    all_sample_rows: list[dict[str, Any]] = []
    all_sop_rows: list[dict[str, Any]] = []

    for corruption in args.corruptions:
        sop_rows = compute_sop_proxy_rows(args, corruption, checkpoint_path, output_dir)
        all_sop_rows.extend(sop_rows)
        no_summary, no_rows, no_reused = ensure_no_adapt_outputs(args, corruption, sop_rows, output_dir, checkpoint_path)
        if f"{corruption}::repo_style_no_adapt" not in progress.get("completed_job_keys", []):
            progress["current_corruption"] = corruption
            progress["current_method"] = "repo_style_no_adapt"
            progress["running_job"] = f"{corruption}::repo_style_no_adapt"
            if no_reused:
                progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1
            else:
                progress["executed_jobs"] = int(progress.get("executed_jobs", 0)) + 1
            progress.setdefault("completed_job_keys", []).append(f"{corruption}::repo_style_no_adapt")
            refresh_progress_state(progress, list(args.corruptions))
            write_progress(output_dir, progress, f"completed {corruption}::repo_style_no_adapt ({'reused' if no_reused else 'executed'})")
        all_summary_rows.append(no_summary)
        all_sample_rows.extend(no_rows)

        method_handlers = [
            ("repo_style_space", run_space_job),
            ("online_q50_rank_ensemble", run_online_job),
            ("rank_ensemble_sop_cap_0p20", run_online_job),
            ("rank_ensemble_sop_cap_0p30", run_online_job),
        ]
        for method, handler in method_handlers:
            progress["current_corruption"] = corruption
            progress["current_method"] = method
            progress["running_job"] = f"{corruption}::{method}"
            refresh_progress_state(progress, list(args.corruptions))
            write_progress(output_dir, progress, f"running {corruption}::{method}")
            try:
                if handler is run_space_job:
                    summary, rows, reused = handler(args, corruption, sop_rows, output_dir, checkpoint_path)
                else:
                    summary, rows, reused = handler(args, corruption, method, sop_rows, output_dir, checkpoint_path)
                if f"{corruption}::{method}" not in progress.get("completed_job_keys", []):
                    progress.setdefault("completed_job_keys", []).append(f"{corruption}::{method}")
                    if reused:
                        progress["reused_jobs"] = int(progress.get("reused_jobs", 0)) + 1
                    else:
                        progress["executed_jobs"] = int(progress.get("executed_jobs", 0)) + 1
                refresh_progress_state(progress, list(args.corruptions))
                write_progress(output_dir, progress, f"completed {corruption}::{method} ({'reused' if reused else 'executed'})")
                all_summary_rows.append(summary)
                all_sample_rows.extend(rows)
            except Exception as exc:
                failed_key = f"{corruption}::{method}"
                if failed_key not in progress.get("failed_job_keys", []):
                    progress.setdefault("failed_job_keys", []).append(failed_key)
                refresh_progress_state(progress, list(args.corruptions))
                write_progress(output_dir, progress, f"FAILED {failed_key}: {exc}")
                raise

    per_rows = add_comparison_fields(all_summary_rows)
    per_rows = sorted(per_rows, key=lambda row: (row["family"], row["corruption"], method_sort_key(row["method"])))
    family_rows = family_summary_rows(per_rows)
    overall_rows = overall_summary_rows(per_rows)
    space_rows = space_comparison_rows(per_rows)
    sop_rows_summary = sop_summary_rows(per_rows)
    transition_rows_all = transition_rows(per_rows)
    cross_rows = build_cross_arch_rows(overall_rows, Path(args.r11_phase10a_dir))

    write_csv(output_dir / "phase11a_run_summary.csv", per_rows)
    save_json(output_dir / "phase11a_run_summary.json", per_rows)
    write_csv(output_dir / "phase11a_per_corruption_table.csv", per_rows)
    write_csv(output_dir / "phase11a_family_summary.csv", family_rows)
    write_csv(output_dir / "phase11a_overall_summary.csv", overall_rows)
    write_csv(output_dir / "phase11a_space_comparison_summary.csv", space_rows)
    write_csv(output_dir / "phase11a_sop_summary.csv", sop_rows_summary)
    write_csv(output_dir / "phase11a_base_to_final_transition.csv", transition_rows_all)
    write_csv(output_dir / "phase11a_sample_log.csv", all_sample_rows)
    write_csv(output_dir / "phase11a_sop_proxy_sample_log.csv", all_sop_rows)
    if cross_rows:
        write_csv(cross_arch_dir / "cross_arch_r11_vs_secondarch_summary.csv", cross_rows)
        cross_report = [
            "# Phase 11A Cross-Architecture Summary",
            "",
            md_table(cross_rows, ["architecture", "sample_scope", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop"]),
        ]
        write_text(cross_arch_dir / "cross_arch_r11_vs_secondarch_report.md", "\n".join(cross_report))
    generate_figures(output_dir, per_rows, family_rows, overall_rows, transition_rows_all, cross_rows if cross_rows else None)
    finalize_reports(args, output_dir, curated_dir, cross_arch_dir)
    progress["current_corruption"] = None
    progress["current_method"] = None
    progress["running_job"] = None
    refresh_progress_state(progress, list(args.corruptions))
    write_progress(output_dir, progress, "finished Phase 11A execution")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    cross_arch_dir = Path(args.cross_arch_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    cross_arch_dir.mkdir(parents=True, exist_ok=True)

    mappings, available_keys = verify_corruption_keys(Path(args.data_root))
    architecture_md = "\n".join(architecture_inspection_lines(Path(args.data_root), Path(args.checkpoint)))
    mapping_md = "\n".join(corruption_mapping_lines(mappings, [key for key in available_keys if key not in EXPECTED_CORRUPTIONS]))
    write_text(output_dir / "phase11a_architecture_inspection.md", architecture_md)
    write_text(output_dir / "phase11a_corruption_key_mapping.md", mapping_md)
    build_reuse_manifest(output_dir)
    progress = load_progress(output_dir, list(args.corruptions))
    write_progress(output_dir, progress, "prepare-only metadata refreshed")
    build_command_files(args, mappings, available_keys)
    finalize_reports(args, output_dir, curated_dir, cross_arch_dir)

    if not args.execute_runs:
        return
    run_execution(args)


if __name__ == "__main__":
    main()
