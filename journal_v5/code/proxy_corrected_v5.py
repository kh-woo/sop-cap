#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""Corrected SOP proxy table (descriptive, user request 2026-11-28; run on the 3090 Ti only after Tier 2 finished).

Same conditions as the existing proxy table (phase10b_sop_proxy_sample_log.csv, first 1,000 rows = phase10a):
  evaluation images, 15 corruptions x first 1,000, severity 5, no-adapt forward with the source checkpoint (eval mode),
  T = 30 fresh Poisson encodings, set_seed(0) once, corruptions processed in order, one image per forward.
The forward, the original counter and the seed call are the original functions imported unchanged from
SPACE/cifar10/r11/run_phase8_sop_variance_audit_1k.py (build_model, build_layer_proxy_weights, ActivityHookRecorder,
log_sop_for_sample) and run_temporal_adaptive_budget_repo_style_debug.py (set_seed). The corruption order is the
EXPECTED_CORRUPTIONS order of run_phase10a_15corruption_sopcap_1k.py (CORR below).

Corrected counter (added as forward PRE-hooks that return None, so the forward is unchanged):
  layer set = the 12 weighted conv layers of F_r (cnn11, cnn21, cnn22, shortcut1.0, cnn31, cnn32, shortcut2.0, cnn41,
  cnn42, shortcut3.0, cnn51, cnn52) + fc0 + fc1.
  conv l: count_l = C_out * sum over output positions of the number of nonzero input elements (all input channels)
          inside that position's receptive field
        = C_out * sum( conv2d( sum_c [x_c != 0], ones(1,1,kh,kw), stride_l, padding_l ) )
          i.e. each nonzero input element (the actual conv input: after AvgPool+IF for cnn21/shortcut1, the Poisson
          input for cnn11) contributes C_out x (number of output positions it actually reaches, stride and padding included).
  fc l:   count_l = out_features * nnz(input).
  corrected proxy = sum_l count_l over all T timesteps.
Output: runs/proxy_corrected/seed0/proxy_corrected.csv (+ .json metadata).
"""
import argparse, csv, json, os, sys, time
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R11 = (_SOPCAP_ROOT + "/SPACE/cifar10/r11")
sys.path.insert(0, R11)
os.chdir(R11)
import torch
import torch.nn.functional as Fn
from PIL import Image
import run_phase8_sop_variance_audit_1k as P8
from run_temporal_adaptive_budget_repo_style_debug import DEFAULT_CHECKPOINT, set_seed
from dataprocess import test_transform

# processing order = EXPECTED_CORRUPTIONS of run_phase10a_15corruption_sopcap_1k.py (note: snow, fog, frost), so that the
# RNG sequence after set_seed(0) follows the original table's generation order
CORR = ("gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow fog frost "
        "brightness contrast elastic_transform pixelate jpeg_compression").split()
LAYERS = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52", "fc0", "fc1"]

ap = argparse.ArgumentParser()
ap.add_argument("--out-csv", required=True); ap.add_argument("--out-json", required=True)
ap.add_argument("--num-samples", type=int, default=1000); ap.add_argument("--timesteps", type=int, default=30)
ap.add_argument("--data-root", default=(_SOPCAP_ROOT + "/data/CIFAR-10-C"))
ap.add_argument("--corruptions", default=",".join(CORR))
ap.add_argument("--expect-gpu", default="NVIDIA GeForce RTX 3090 Ti")
a = ap.parse_args()
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    assert props.name == a.expect_gpu, props.name
corrs = a.corruptions.split(",")

set_seed(0)
model = P8.build_model(str(DEFAULT_CHECKPOINT))
fan, _ = P8.build_layer_proxy_weights(model)
rec = P8.ActivityHookRecorder(model, a.timesteps, fan)
acc = {l: 0.0 for l in LAYERS}
mods = dict(model.named_modules())


def pre(name):
    m = mods[name]
    if isinstance(m, torch.nn.Conv2d):
        assert m.groups == 1
        ones = None

        def h(_m, inp):
            nonlocal ones
            x = inp[0]
            mask = (x != 0).to(x.dtype).sum(1, keepdim=True)
            if ones is None or ones.device != x.device:
                ones = torch.ones(1, 1, *m.kernel_size, device=x.device, dtype=x.dtype)
            reach = Fn.conv2d(mask, ones, stride=m.stride, padding=m.padding, dilation=m.dilation)
            acc[name] += float(reach.sum().item()) * m.out_channels
            return None
    else:
        def h(_m, inp):
            acc[name] += float((inp[0] != 0).sum().item()) * m.out_features
            return None
    return h


for l in LAYERS:
    mods[l].register_forward_pre_hook(pre(l))

Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
rows = []; t0 = time.time()
for c in corrs:
    imgs, labels = P8.load_cifar10c(a.data_root, c, 5)
    for i in range(a.num_samples):
        for l in LAYERS:
            acc[l] = 0.0
        img = test_transform(Image.fromarray(imgs[i])).unsqueeze(0)
        s = P8.log_sop_for_sample(model, rec, img, int(labels[i]), a.timesteps)
        row = dict(corruption=c, sample_index=i, label=int(labels[i]), predicted_class=int(s["predicted_class"]),
                   sop_proxy_orig_recomputed=float(s["sop_proxy_total"]), sop_proxy_corrected=sum(acc.values()))
        row.update({f"corr_{l}": acc[l] for l in LAYERS})
        rows.append(row)
        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(c, len(rows), round(time.time() - t0, 1), flush=True)
with open(a.out_csv + ".tmp", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
meta = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", torch=torch.__version__, n=len(rows), corruptions=corrs,
            timesteps=a.timesteps, wall_sec=time.time() - t0, hostname=os.uname().nodename, layers=LAYERS, fanout_orig=fan)
json.dump(meta, open(a.out_json + ".tmp", "w"), indent=1)
os.replace(a.out_csv + ".tmp", a.out_csv); os.replace(a.out_json + ".tmp", a.out_json)
