#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""Descriptive CPU measurement (no GPU, does not touch any queued run): per-layer decomposition of the measured
forward view SOP F (spike x fan-out, ViewSopCounter of run_v5_r11.py) versus the rate-based F_r = sum_l nnz_l * MAC_l / n_l.

The logged runs store only the F total and the per-conv input nnz, so the lif11, lif5 and lif6 spike counts (whose
targets are AvgPool->IF, fc0, fc1) are not in the logs. This script repeats the adaptation forward on CPU for a small
fixed subset and hooks every LIF/IF output.
Subset (fixed before running): seed 0, the first 2 samples of each of the 15 corruptions, M = 8 AugMix views each,
source checkpoint, eval mode, net_forward(phase="train"), T = 30 -- the same call as the adaptation forward in run_v5_r11.py.
torch.Tensor.cuda is replaced by the identity for this process only (net_forward hard-codes .cuda()).
Output: analysis/fwd_decomp_cpu.json
"""
import importlib.util, json, os, sys
import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self
torch.set_num_threads(8)
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
V5 = (_SOPCAP_ROOT + "/journal_v5")
spec = importlib.util.spec_from_file_location("run_v5_r11", f"{V5}/code/run_v5_r11.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
L = R.L
from PIL import Image

CORR = ("gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog "
        "brightness contrast elastic_transform pixelate jpeg_compression").split()
N_PER, M, T = 2, 8, 30
L.set_seed(0)
ck = torch.load(str(L.DEFAULT_CHECKPOINT), weights_only=False, map_location="cpu")
net = L.ResNet11(); net.load_state_dict(ck["state_dict"]); net.eval()
counter = R.ViewSopCounter(net)
FAN = counter.fan
spk = {}


def hook(name):
    def h(_m, _i, out):
        if counter.on:
            spk[name] = spk.get(name, 0) + int((out.detach().abs() > 1e-8).sum())
    return h


for k in R.HOOK_LAYERS:
    getattr(net, k)[0].register_forward_hook(hook(k))
net.if1.register_forward_hook(hook("if1"))
AC = json.load(open(f"{V5}/analytic_cost.json")); MAC = AC["per_layer_forward_mac"]
NL = {}
for n_, mod in net.named_modules():
    if isinstance(mod, torch.nn.Conv2d):
        mod.register_forward_hook(lambda mod, inp, out, n_=n_: (NL.setdefault(n_, int(inp[0][0].numel())), None)[1])  # must return None
CONV = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52"]
tot = dict(F_total=0.0, F_counter=0.0, spikes={}, nnz={})
for c in CORR:
    imgs, _ = L.load_cifar10c(R.DATA, c, 5)
    for i in range(N_PER):
        pil = Image.fromarray(imgs[i])
        views = torch.stack([L.augmix(pil) for _ in range(M)])
        spk.clear(); counter.on = True
        with torch.no_grad():
            L.net_forward(net, views, T, phase="train")
        counter.on = False
        sops, _ = counter.pop(); nnz = counter.pop_conv_nnz()
        net.reset_() if hasattr(net, "reset_") else None
        tot["F_counter"] += sum(sops)
        for k, v in spk.items():
            tot["spikes"][k] = tot["spikes"].get(k, 0) + v
        for k, v in nnz.items():
            tot["nnz"][k] = tot["nnz"].get(k, 0) + v
        print(c, i, flush=True)
S, Z = tot["spikes"], tot["nnz"]
F_part = {k: S[k] * FAN[k] for k in R.HOOK_LAYERS}
Fr_part = {l: Z[l] * MAC[l] / NL[l] for l in CONV}
out = dict(subset=dict(seed=0, n_per_corruption=N_PER, M=M, T=T, corruptions=CORR),
           fanout=FAN, n_l=NL, F_counter_total=tot["F_counter"], F_from_parts=sum(F_part.values()), F_part=F_part, Fr_part=Fr_part,
           Fr_total=sum(Fr_part.values()), spikes=S, conv_nnz=Z,
           identity_checks={"nnz(cnn22)==spk(lif21)": Z["cnn22"] == S["lif21"], "nnz(cnn31)==spk(lif2)": Z["cnn31"] == S["lif2"],
                            "nnz(shortcut2.0)==spk(lif2)": Z["shortcut2.0"] == S["lif2"], "nnz(cnn32)==spk(lif31)": Z["cnn32"] == S["lif31"],
                            "nnz(cnn41)==spk(lif3)": Z["cnn41"] == S["lif3"], "nnz(cnn42)==spk(lif41)": Z["cnn42"] == S["lif41"],
                            "nnz(cnn51)==spk(lif4)": Z["cnn51"] == S["lif4"], "nnz(cnn52)==spk(lif51)": Z["cnn52"] == S["lif51"],
                            "nnz(cnn21)==spk(if1)": Z["cnn21"] == S["if1"], "spk(lif11)/spk(if1)": S["lif11"] / S["if1"]})
json.dump(out, open(f"{V5}/analysis/fwd_decomp_cpu.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("F_counter_total", "F_from_parts", "Fr_total")}), out["identity_checks"])
