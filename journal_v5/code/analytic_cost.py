# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""Dense MAC counts of ResNet11 (shapes captured by a CPU forward) for the pre-registered analytic cost model (rules section 5)."""
import sys, json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
sys.path.insert(0, (_SOPCAP_ROOT + "/SPACE/cifar10/r11"))
import torch
from model import ResNet11
m = ResNet11().eval(); T = 30; rec = {}
def hook(name):
    def h(mod, inp, out):
        if isinstance(mod, torch.nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1]
            rec[name] = out.shape[2] * out.shape[3] * mod.out_channels * mod.in_channels // mod.groups * k
        else:
            rec[name] = mod.in_features * mod.out_features
    return h
for n, mod in m.named_modules():
    if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)): mod.register_forward_hook(hook(n))
with torch.no_grad(): m(torch.zeros(1, 3, 32, 32))
fwd = sum(rec.values())
bwd = sum(v * (0 if n in ("fc0", "fc1") else 1 if n == "cnn11" else 2) for n, v in rec.items())
P = sum(p.numel() for p in m.parameters() if p.requires_grad)
out = dict(T=T, per_layer_forward_mac=rec, fwd_mac_per_timestep=fwd, bwd_mac_per_timestep=bwd, fwd_mac_per_view=fwd * T, C_bwd_per_view=bwd * T,
           P=P, C_fix_param_ops=4 * P, ratio=bwd / fwd)
json.dump(out, open((_SOPCAP_ROOT + "/journal_v5/analytic_cost.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_layer_forward_mac"}, indent=1))
