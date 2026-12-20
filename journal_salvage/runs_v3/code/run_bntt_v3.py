# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""journal_salvage v3 step 3 (review R5): one BNTT (SNN-VGG9) job = one (corruption, seed, method).

The AAAI BNTT runner `SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py` (driven by
run_phase11b_bntt_15corruption_trainmode.py) is imported unchanged. This driver adds only:
  1. Seeding: the original never calls its set_seed (`--seed` is only a label). Here, before every job:
     random/numpy/torch/cuda seeds = seed, cudnn.deterministic=True, cudnn.benchmark=False
     (same as r11 run_temporal_adaptive_budget_repo_style_debug.py:set_seed).
  2. Fixed M (`fixed_m4`, `fixed_m6`, `fixed_m8`): `run_fixed_job` below is run_space_job (phase11a :1051-1125)
     with the hard-coded 32 replaced by M (views, base_M, final_M, cost = M x proxy). M=32 must reproduce
     run_space_job row for row (checked before the BNTT runs).
  3. One method per process, so jobs can be scheduled through the shared GPU slots.
Everything else (model, Poisson input, AugMix `aug32`, train-mode one-step SGD, einsum loss scale 11, rank
ensemble, SOP cap) is the original code. The SOP proxy rows (which also hold the pre-adaptation pred/entropy/
margin used by every method, and the No Adapt prediction) are read from the AAAI phase11b directory for all
seeds, as RULES_PRE_RESULTS_v3.md 3.1 fixes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[3])  # repository root (release edit)
BNTT_DIR = Path((_SOPCAP_ROOT + "/SPACE/cifar10/bntt"))
for p in (BNTT_DIR, BNTT_DIR / "adaptation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import run_phase11a_secondarch_sopcap as base  # noqa: E402

PHASE11B_DIR = BNTT_DIR / "experiment_logs" / "phase11b_bntt_15corruption_sev5_1k_trainmode_sopcap"
FIXED_M = {"fixed_m4": 4, "fixed_m6": 6, "fixed_m8": 8, "fixed_m32_check": 32}
METHODS = ["repo_style_no_adapt", "repo_style_space", "rank_ensemble_sop_cap_0p20", *FIXED_M]


def build_model_trusted(num_steps: int, leak_mem: float, checkpoint_path: Path):
    """phase11a build_model (:547-553) with torch.load(..., weights_only=False).

    Compatibility only: the installed PyTorch defaults torch.load to weights_only=True, which rejects this
    (user-trained, trusted) checkpoint's numpy scalar entries. The loaded state dict is unchanged.
    """
    model = base.SNN_VGG9_BNTT(num_steps=num_steps, leak_mem=leak_mem, img_size=32, num_cls=10).cuda()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    clean_state = {str(key).replace("module.", ""): value for key, value in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    return model, clean_state


base.build_model = build_model_trusted


def set_seed_full(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_fixed_job(args, corruption: str, method: str, m: int, sop_rows, output_dir: Path, checkpoint_path: Path):
    """run_space_job (phase11a :1051-1125) with M views instead of 32."""
    runs_dir = output_dir / "runs"
    sample_dir = output_dir / "sample_logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_json = runs_dir / f"{corruption}_{method}.json"
    output_csv = sample_dir / f"{corruption}_{method}.csv"
    dataset = base.load_raw_dataset(Path(args.data_root), corruption, args.severity)
    _, base_state = base.build_model(args.num_steps, args.leak_mem, checkpoint_path)
    rows = []
    model = base.SNN_VGG9_BNTT(num_steps=args.num_steps, leak_mem=args.leak_mem, img_size=32, num_cls=10).cuda()
    for sop_row in sop_rows:
        sample_index = int(sop_row["sample_index"])
        img_np, label = dataset[sample_index]
        image = Image.fromarray(img_np)
        img_tensor = base.TEST_TRANSFORM(image).unsqueeze(0)
        start = time.perf_counter()
        model.load_state_dict(base_state, strict=True)
        adapt_loss = base.adapt_one_step(model, image, m, args.lr, args.augment_strength, args.adaptation_mode)
        eval_result = base.evaluate_single(model, img_tensor, collect_stats=False)
        adapt_elapsed = time.perf_counter() - start
        row = base.standard_record(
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
            entropy_before=float(sop_row["entropy_before"]),
            max_probability_before=float(sop_row["max_probability_before"]),
            margin_before=float(sop_row["margin_before"]),
            base_m=m,
            final_m=m,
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
                "projected_base_cost": float(m * float(sop_row["sop_proxy_total"])),
                "final_cost": float(m * float(sop_row["sop_proxy_total"])),
                "was_capped": False,
                "cap_steps": 0,
                "warmup_policy": f"fixed_m{m}",
                "adapt_loss": adapt_loss,
            },
        )
        rows.append(row)
    summary = base.summarize_records(method, corruption, rows, checkpoint_path, output_csv)
    base.write_csv(output_csv, rows)
    base.save_json(output_json, summary)
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=1000)
    a = ap.parse_args()
    # phase11b defaults (run_phase11b_bntt_15corruption_trainmode.py:32-39) and its recorded command
    args = argparse.Namespace(
        data_root=str(base.DEFAULT_DATA_ROOT), checkpoint=str(base.DEFAULT_CHECKPOINT), severity=5,
        num_samples=a.num_samples, seed=a.seed, num_steps=25, leak_mem=0.95, lr=0.5, augment_strength=1,
        warmup_min_samples=64, warmup_thresholds="0.5807385772,1.2338459194,1.8426620960", warmup_mode="fixed",
        adaptation_mode="train", force=False,
    )
    out = Path(a.output_dir)
    sop_rows = base.read_csv_rows(PHASE11B_DIR / "sop_proxy_rows" / f"{a.corruption}_sop_proxy.csv")[: a.num_samples]
    assert len(sop_rows) == a.num_samples and [int(r["sample_index"]) for r in sop_rows] == list(range(a.num_samples))
    set_seed_full(a.seed)
    t0 = time.perf_counter()
    ckpt = Path(args.checkpoint)
    if a.method == "repo_style_no_adapt":
        summary, rows, _ = base.ensure_no_adapt_outputs(args, a.corruption, sop_rows, out, ckpt)
    elif a.method == "repo_style_space":
        summary, rows, _ = base.run_space_job(args, a.corruption, sop_rows, out, ckpt)
    elif a.method == "rank_ensemble_sop_cap_0p20":
        summary, rows, _ = base.run_online_job(args, a.corruption, a.method, sop_rows, out, ckpt)
    else:
        summary, rows = run_fixed_job(args, a.corruption, a.method, FIXED_M[a.method], sop_rows, out, ckpt)
    print(json.dumps({"corruption": a.corruption, "method": a.method, "seed": a.seed, "rows": len(rows),
                      "accuracy": summary.get("accuracy"), "sec": round(time.perf_counter() - t0, 1)}))


if __name__ == "__main__":
    main()
