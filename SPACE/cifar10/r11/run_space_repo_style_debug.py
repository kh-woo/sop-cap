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
import random
import time

import numpy as np
import torch
from PIL import Image

from dataprocess import test_transform
from model import ResNet11, net_forward
from tta_utils import augmix, einsum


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


def build_model(checkpoint_path: str) -> ResNet11:
    model = ResNet11().cuda()
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model


@torch.no_grad()
def test_single_image(model: ResNet11, img_test: torch.Tensor, timesteps: int) -> int:
    model.eval()
    img_test = img_test.cuda()
    output, _ = net_forward(model, img_test, timesteps, phase="test")
    pred = int(output.argmax(dim=1).item())
    model.reset_()
    return pred


@torch.no_grad()
def measure_alignment(model: ResNet11, images: torch.Tensor, timesteps: int) -> tuple[float, float]:
    model.eval()
    _, feature_map = net_forward(model, images, timesteps, phase="test")
    loss = float(einsum(feature_map).item())
    batch_size, channels, _, _ = feature_map.size()
    hs = feature_map.view(batch_size, channels, -1)
    normalized_hs = torch.nn.functional.softmax(hs, dim=-1)
    similarity = torch.einsum("bck,dck->cbd", normalized_hs, normalized_hs)
    mask = torch.ones_like(similarity)
    mask[0].fill_diagonal_(0)
    similarity = similarity * mask
    denom = (batch_size * (batch_size - 1)) * channels
    sim_value = float((similarity.sum() / denom).item())
    model.reset_()
    return loss, sim_value


def run_repo_style_space(
    images_np: np.ndarray,
    labels: np.ndarray,
    checkpoint_path: str,
    timesteps: int,
    lr: float,
    aug_count: int,
    output_sample_log: str | None = None,
    seed: int = 0,
) -> dict:
    set_seed(seed)
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = ResNet11().cuda()
    preview = []
    sample_rows = []
    correct = 0
    total_time_sec = 0.0
    loss_train_sum = 0.0

    for idx, (img_np, label) in enumerate(zip(images_np, labels)):
        start_time = time.perf_counter()
        pil_img = Image.fromarray(img_np)
        img_test = test_transform(pil_img).unsqueeze(0)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        model.load_state_dict(checkpoint["state_dict"])

        model.eval()
        images = torch.stack([augmix(pil_img) for _ in range(aug_count)]).cuda()
        _, feature_map = net_forward(model, images, timesteps, phase="train")
        loss = einsum(feature_map)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.reset_()

        pred = test_single_image(model, img_test, timesteps)
        correct += int(pred == int(label))
        loss_train_sum += float(loss.item())
        sample_time_sec = time.perf_counter() - start_time
        total_time_sec += sample_time_sec

        sample_rows.append(
            {
                "sample_index": int(idx),
                "label": int(label),
                "pred_after": int(pred),
                "correct_after": int(pred == int(label)),
                "loss_train": float(loss.item()),
                "gate_time_sec": 0.0,
                "adapt_time_sec": float(sample_time_sec),
                "total_time_sec": float(sample_time_sec),
            }
        )

        if idx < 10:
            preview.append({
                "index": idx,
                "label": int(label),
                "prediction": int(pred),
                "loss_train": float(loss.item()),
            })

        del optimizer
        del images
        del feature_map
        del loss
        del img_test
        del pil_img
        torch.cuda.empty_cache()
        gc.collect()

    if output_sample_log:
        output_dir = os.path.dirname(os.path.abspath(output_sample_log))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_sample_log, "w", encoding="utf-8", newline="") as f:
            fieldnames = [
                "sample_index",
                "label",
                "pred_after",
                "correct_after",
                "loss_train",
                "gate_time_sec",
                "adapt_time_sec",
                "total_time_sec",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(sample_rows)

    return {
        "path_name": "repo_style_space_helper",
        "accuracy": correct / len(labels),
        "preview": preview,
        "sample_log_path": os.path.abspath(output_sample_log) if output_sample_log else None,
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "lr": lr,
        "augmentation_count": aug_count,
        "avg_time_per_sample": total_time_sec / len(labels),
        "avg_loss_train": loss_train_sum / len(labels),
        "notes": (
            "Matches main.py adapt semantics closely: one persistent net, checkpoint reload per sample, "
            "net.eval() during adaptation, one-step SGD, 32 AugMix samples, and no extra no-adapt/alignment "
            "forwards in repo_style mode."
        ),
    }


def run_current_style_space(
    images_np: np.ndarray,
    labels: np.ndarray,
    checkpoint_path: str,
    timesteps: int,
    lr: float,
    aug_count: int,
    force_eval_during_adapt: bool = False,
) -> dict:
    set_seed(0)
    preview = []
    loss_preview = []
    sim_preview = []
    correct = 0

    for idx, (img_np, label) in enumerate(zip(images_np, labels)):
        pil_img = Image.fromarray(img_np)
        img_test = test_transform(pil_img).unsqueeze(0)

        base_model = build_model(checkpoint_path)
        _ = test_single_image(base_model, img_test, timesteps)
        del base_model
        torch.cuda.empty_cache()

        model = build_model(checkpoint_path)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        images = torch.stack([augmix(pil_img) for _ in range(aug_count)]).cuda()

        loss_before, sim_before = measure_alignment(model, images, timesteps)
        if force_eval_during_adapt:
            model.eval()
        else:
            model.train()
        _, feature_map = net_forward(model, images, timesteps, phase="train")
        loss = einsum(feature_map)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.reset_()

        pred = test_single_image(model, img_test, timesteps)
        correct += int(pred == int(label))

        if idx < 10:
            preview.append({
                "index": idx,
                "label": int(label),
                "prediction": int(pred),
            })
            loss_preview.append(float(loss.item()))
            sim_preview.append({
                "similarity_before": sim_before,
            })

        del optimizer
        del model
        del images
        del feature_map
        del loss
        del img_test
        del pil_img
        torch.cuda.empty_cache()
        gc.collect()

    path_name = "current_style_space_eval_ablation" if force_eval_during_adapt else "current_style_space"
    note = (
        "Current reproduced space semantics: extra no-adapt forward, fresh model per sample, "
        "model.train() during adaptation"
    )
    if force_eval_during_adapt:
        note = (
            "Current-style ablation with extra no-adapt forward preserved, but model.eval() forced during "
            "adaptation to test train/eval-mode impact"
        )

    return {
        "path_name": path_name,
        "accuracy": correct / len(labels),
        "preview": preview,
        "loss_preview": loss_preview,
        "similarity_preview": sim_preview,
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "lr": lr,
        "augmentation_count": aug_count,
        "notes": note,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SPACE path audit helper for r11")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--corruption", default="gaussian_noise")
    parser.add_argument("--severity", default=5, type=int)
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--num-samples", default=100, type=int)
    parser.add_argument("--timesteps", default=30, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--aug-count", default=32, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "repo_style", "current_style", "current_eval_ablation"],
    )
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(os.path.dirname(__file__), "model_bestT1_cifar10_r11.pth.tar"),
    )
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-sample-log", default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this debug helper.")

    images_np, labels = load_cifar10c(args.data_root, args.corruption, args.severity)
    start_index = min(args.start_index, len(labels))
    end_index = min(start_index + args.num_samples, len(labels))
    images_np = images_np[start_index:end_index]
    labels = labels[start_index:end_index]

    runs = []
    if args.mode in {"all", "repo_style"}:
        runs.append(
            run_repo_style_space(
                images_np,
                labels,
                args.checkpoint,
                args.timesteps,
                args.lr,
                args.aug_count,
                args.output_sample_log,
                seed=args.seed,
            )
        )
    if args.mode in {"all", "current_style"}:
        runs.append(
            run_current_style_space(
                images_np, labels, args.checkpoint, args.timesteps, args.lr, args.aug_count, force_eval_during_adapt=False
            )
        )
    if args.mode in {"all", "current_eval_ablation"}:
        runs.append(
            run_current_style_space(
                images_np, labels, args.checkpoint, args.timesteps, args.lr, args.aug_count, force_eval_during_adapt=True
            )
        )

    summary = {
        "corruption": args.corruption,
        "severity": args.severity,
        "start_index": start_index,
        "num_samples": len(labels),
        "seed": args.seed,
        "mode": args.mode,
        "checkpoint_path": os.path.abspath(args.checkpoint),
        "timesteps": args.timesteps,
        "lr": args.lr,
        "augmentation_count": args.aug_count,
        "runs": runs,
        "verified_difference_candidates": {
            "repo_style_uses_eval_mode_during_adaptation": True,
            "current_style_uses_train_mode_during_adaptation": True,
            "current_style_runs_extra_no_adapt_forward_before_adaptation": True,
        },
    }

    output_dir = os.path.dirname(os.path.abspath(args.output_json))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
