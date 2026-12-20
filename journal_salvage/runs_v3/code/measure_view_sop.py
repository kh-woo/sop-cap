# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""journal_salvage v3 step 2 (review R4): measured forward SOP of each AugMix view vs the SOP proxy.

For each of the first N CIFAR-10-C samples (severity 5, original stream order) of one corruption:
  * orig  : one T-step forward of the test image with fresh Poisson encoding at every step, i.e. the same
            procedure that produced the phase10b `sop_proxy_total` (run_phase8_sop_variance_audit_1k.py
            :log_sop_for_sample), measured again here.
  * views : NVIEWS AugMix views of the image (tta_utils.augmix, as in the runner's adaptation step), forwarded
            together through `net_forward(model, views, T, phase="train")` with the unadapted checkpoint, i.e. the
            same forward the runner executes before the backward pass (run_online_q50_refinement_repo_style_debug.py
            :1097-1100). No backward pass, no optimizer step.
SOP of one image = sum over the ten LIF fire nodes of (number of non-zero outputs over all T steps) x fanout,
with the fanouts of run_phase8_sop_variance_audit_1k.py:build_layer_proxy_weights (paper Eq. (7)). Spikes are
counted per batch index, so every view gets its own SOP.
Output: one CSV row per (sample, image) with image = "orig" or "view<k>", plus the phase10b proxy for the sample.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[3])  # repository root (release edit)
R11_DIR = (_SOPCAP_ROOT + "/SPACE/cifar10/r11")
if R11_DIR not in sys.path:
    sys.path.insert(0, R11_DIR)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from dataprocess import test_transform  # noqa: E402
from model import ResNet11, net_forward  # noqa: E402
from run_temporal_adaptive_budget_repo_style_debug import DEFAULT_CHECKPOINT, load_cifar10c, set_seed  # noqa: E402
from tta_utils import augmix  # noqa: E402

EPS = 1e-8  # run_phase8_sop_variance_audit_1k.py:EPS
# run_phase8_sop_variance_audit_1k.py:HOOK_LAYER_GETTERS
HOOK_LAYERS = ["lif11", "lif21", "lif2", "lif31", "lif3", "lif41", "lif4", "lif51", "lif5", "lif6"]


def fanout_weights(model: ResNet11) -> dict[str, float]:
    """Identical to run_phase8_sop_variance_audit_1k.py:build_layer_proxy_weights."""

    def conv_w(conv: torch.nn.Conv2d) -> float:
        return float(conv.out_channels * conv.kernel_size[0] * conv.kernel_size[1])

    def lin_w(fc: torch.nn.Linear) -> float:
        return float(fc.out_features)

    return {
        "lif11": conv_w(model.cnn21) + conv_w(model.shortcut1[0]),
        "lif21": conv_w(model.cnn22),
        "lif2": conv_w(model.cnn31) + conv_w(model.shortcut2[0]),
        "lif31": conv_w(model.cnn32),
        "lif3": conv_w(model.cnn41) + conv_w(model.shortcut3[0]),
        "lif41": conv_w(model.cnn42),
        "lif4": conv_w(model.cnn51),
        "lif51": conv_w(model.cnn52),
        "lif5": lin_w(model.fc0),
        "lif6": lin_w(model.fc1),
    }


class PerImageSpikeCounter:
    """Forward hooks on the ten LIF fire nodes; accumulates non-zero output counts per batch index."""

    def __init__(self, model: ResNet11) -> None:
        self.counts: dict[str, torch.Tensor] = {}
        self.handles = [getattr(model, k)[0].register_forward_hook(self._hook(k)) for k in HOOK_LAYERS]

    def _hook(self, key: str):
        def hook(_m, _i, output: torch.Tensor) -> None:
            c = (output.detach().float().abs() > EPS).flatten(1).sum(dim=1).to(torch.float64)
            self.counts[key] = c if key not in self.counts else self.counts[key] + c

        return hook

    def reset(self) -> None:
        self.counts = {}

    def sop(self, fanout: dict[str, float]) -> list[float]:
        total = sum(self.counts[k] * fanout[k] for k in HOOK_LAYERS)
        return [float(x) for x in total.cpu()]

    def spikes(self) -> list[int]:
        total = sum(self.counts[k] for k in HOOK_LAYERS)
        return [int(x) for x in total.cpu()]


def poisson_encode(img: torch.Tensor) -> torch.Tensor:
    """run_phase8_sop_variance_audit_1k.py:poisson_encode."""
    rand_num = torch.rand_like(img)
    return torch.mul((torch.abs(img) > rand_num).float(), torch.sign(img))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--corruption", required=True)
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--num-views", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=30)
    ap.add_argument("--sop-log-csv", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = ap.parse_args()

    proxy = {}
    with open(args.sop_log_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["corruption"] == args.corruption and int(r["severity"]) == args.severity and int(r["seed"]) == 0:
                proxy[int(r["sample_index"])] = float(r["sop_proxy_total"])

    set_seed(args.seed)
    images_np, labels = load_cifar10c(args.data_root, args.corruption, args.severity)
    model = ResNet11().cuda()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=False)["state_dict"])
    model.eval()
    fan = fanout_weights(model)
    counter = PerImageSpikeCounter(model)
    rows = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(args.num_samples):
            pil_img = Image.fromarray(images_np[i])
            img = test_transform(pil_img).unsqueeze(0).cuda()
            # orig: fresh Poisson input at every one of the T steps (phase8 log_sop_for_sample)
            counter.reset()
            model.reset_()
            for _ in range(args.timesteps):
                model(poisson_encode(img))
            model.reset_()
            orig_sop, orig_spk = counter.sop(fan)[0], counter.spikes()[0]
            # views: the runner's adaptation forward on NVIEWS AugMix views
            views = torch.stack([augmix(pil_img) for _ in range(args.num_views)]).cuda()
            counter.reset()
            net_forward(model, views, args.timesteps, phase="train")
            model.reset_()
            v_sop, v_spk = counter.sop(fan), counter.spikes()
            base = {"corruption": args.corruption, "severity": args.severity, "seed": args.seed, "sample_index": i,
                    "label": int(labels[i]), "sop_proxy_total": proxy[i]}
            rows.append({**base, "image": "orig", "view_index": -1, "sop_measured": orig_sop, "spike_count": orig_spk})
            for k in range(args.num_views):
                rows.append({**base, "image": f"view{k}", "view_index": k, "sop_measured": v_sop[k], "spike_count": v_spk[k]})
            del views, img
    for h in counter.handles:
        h.remove()
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    Path(str(out) + ".tmp").rename(out)
    print(json.dumps({"corruption": args.corruption, "rows": len(rows), "sec": round(time.perf_counter() - t0, 1),
                      "fanout": fan}))


if __name__ == "__main__":
    main()
