# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""journal_salvage v3 server4, D-1: re-derive the warm-up thresholds (tau0, tau1, tau2) from non-target sources.

Rule (RULES_PRE_RESULTS_v3_server4.md section D-1), same as the original derivation
(SPACE/cifar10/r11/run_phase3_fixed_adaptive_budget_1k.py, fixed_q50_conservative_noncontrast):
  per source: No Adapt forward of the first 1000 images (runner's forward_output_stats, T=30, set_seed(0)),
  Q50_balanced buckets (sorted by (entropy, index); counts 500/250/150/100 for M=0/8/16/32;
  run_adaptive_budget_repo_style_debug.compute_policy_assignments), q50_tau0/1/2 = upper entropy of the M=0/8/16 buckets;
  tau_k = 75th percentile (numpy linear) of q50_tau_k over the sources of a set.
Sets: "orig" = shot_noise, motion_blur, fog (CIFAR-10-C sev 5; must reproduce 0.5807385772,1.2338459194,1.8426620960
within the tolerance in the rules, otherwise D-1 stops), "a" = gaussian_blur, saturate, spatter, speckle_noise (sev 5),
"b" = clean CIFAR-10 test_batch first 1000.
Usage: derive_d1_thresholds.py <out_dir>   (GPU via CUDA_VISIBLE_DEVICES)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[3])  # repository root (release edit)
R11 = (_SOPCAP_ROOT + "/SPACE/cifar10/r11")
sys.path.insert(0, R11)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_online_q50_refinement_v3s4 as R  # noqa: E402
from run_adaptive_budget_repo_style_debug import compute_policy_assignments  # noqa: E402

DATA = (_SOPCAP_ROOT + "/data/CIFAR-10-C")
CLEAN = (_SOPCAP_ROOT + "/data/cifar10/cifar-10-batches-py/test_batch")
SETS = {"orig": ["shot_noise", "motion_blur", "fog"],
        "a": ["gaussian_blur", "saturate", "spatter", "speckle_noise"],
        "b": ["clean"]}
N = int(__import__("os").environ.get("D1_N", "1000"))  # smoke tests only; the rule uses 1000


def load(src):
    if src == "clean":
        d = pickle.load(open(CLEAN, "rb"), encoding="bytes")
        x = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.uint8)
        return x[:N], np.asarray(d[b"labels"][:N])
    x, y = R.load_cifar10c(DATA, src, 5)
    return x[:N], y[:N]


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(R.DEFAULT_CHECKPOINT, weights_only=False)
    model = R.ResNet11().cuda(); model.load_state_dict(ck["state_dict"])
    per_src = {}
    for set_name, srcs in SETS.items():
        for src in srcs:
            if src in per_src:
                continue
            R.set_seed(0)
            x, y = load(src)
            recs = []
            for i, (img, lab) in enumerate(zip(x, y)):
                st = R.forward_output_stats(model, R.test_transform(Image.fromarray(img)).unsqueeze(0), 30)
                recs.append({"sample_index": i, "entropy": float(st["entropy"]), "pred": int(st["pred"]), "label": int(lab)})
            qa = compute_policy_assignments(recs, "Q50_balanced")
            b = qa["bucket_rows"]
            per_src[src] = {"q50_tau0": b[0]["upper_entropy"], "q50_tau1": b[1]["upper_entropy"], "q50_tau2": b[2]["upper_entropy"],
                            "acc_no_adapt": float(np.mean([r["pred"] == r["label"] for r in recs])),
                            "boundary_ties": [r for r in qa["boundary_ties"] if r["boundary_has_tie"]]}
            with open(out / f"entropy_{src}.csv", "w") as f:
                f.write("sample_index,label,pred,entropy\n")
                for r in recs:
                    f.write(f"{r['sample_index']},{r['label']},{r['pred']},{r['entropy']!r}\n")
            print(src, per_src[src]["q50_tau0"], per_src[src]["q50_tau1"], per_src[src]["q50_tau2"], flush=True)
    res = {"per_source": per_src, "sets": {}}
    for set_name, srcs in SETS.items():
        vals = [[per_src[s][f"q50_tau{k}"] for s in srcs] for k in range(3)]
        taus = [float(np.percentile(v, 75)) for v in vals]
        mono = taus[0] < taus[1] < taus[2]
        derivation = "75th percentile"
        if not mono:  # same fallback as run_phase3_fixed_adaptive_budget_1k.py:211-214
            import statistics
            taus = [float(statistics.median(v)) + 0.25 * (max(v) - min(v)) for v in vals]
            derivation = "median + 0.25 * (max - min) fallback"
        res["sets"][set_name] = {"sources": srcs, "tau": taus, "q75_monotonic": mono, "derivation": derivation,
                                 "arg": ",".join(f"{t:.10f}" for t in taus)}
    res["device"] = R.physical_device_info()
    json.dump(res, open(out / "d1_thresholds.json", "w"), indent=1)
    print(json.dumps(res["sets"], indent=1))


if __name__ == "__main__":
    main()
