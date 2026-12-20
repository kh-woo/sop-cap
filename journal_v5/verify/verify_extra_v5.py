#!/usr/bin/env python
"""Extra independent recomputations (v5). CPU only. Reuses the loaders/statistics of verify_v5.py
(the verifier's own script); writes verify/verify_extra_v5.json."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import verify_v5 as v  # noqa: E402

OUT = os.path.join(v.OUT_DIR, "verify_extra_v5.json")
R = {}


def stat_block(d):
    st = v.ci_stats(d)
    return {"mean": float(st["mean"]), "se": float(st["se"]), "lo": float(st["lo"]),
            "hi": float(st["hi"]), "wlt": st["wlt"]}


# 1. BNTT Fixed M=2 - No Adapt
for rule in ("i", "ii"):
    A = v.acc_v5("bntt", "fixed_m2", rule)
    B = v.acc_v5("bntt", "no_adapt", rule)
    R["bntt.m2_minus_noadapt.%s" % rule] = stat_block(A.mean(axis=0) - B.mean(axis=0))
    if rule == "i":
        R["bntt.m2_minus_noadapt.i.per_corruption"] = {
            c: {"diff": float(A[:, j].mean() - B[:, j].mean()),
                "no_adapt_acc_i": float(B[:, j].mean()),
                "fixed_m2_acc_i": float(A[:, j].mean())}
            for j, c in enumerate(v.CORRS)}

# 2. ResNet11 seed 0, rule (ii)
sc, sp, orig = np.zeros(v.NC), np.zeros(v.NC), np.zeros(v.NC)
for j, c in enumerate(v.CORRS):
    d = v.load_v5("r11", v.SC, 0, c)
    s32 = v.load_v5("r11", "fixed_m32", 0, c)
    o = v.load_past(os.path.join(v.RUNS, "space_orig", "seed0", "%s.csv" % c))
    assert np.array_equal(d["label"], o["label"]) and np.array_equal(s32["label"], o["label"])
    sc[j] = 100.0 * v.v5_correct(d, "ii").mean()
    sp[j] = 100.0 * v.v5_correct(s32, "ii").mean()
    orig[j] = 100.0 * np.mean(o["pred_after"] == o["label"])
R["r11_seed0.sopcap_minus_space_orig.ii"] = dict(
    stat_block(sc - orig), per_corruption={c: float(sc[j] - orig[j]) for j, c in enumerate(v.CORRS)})
R["r11_seed0.sopcap_minus_runner_space.ii"] = dict(
    stat_block(sc - sp), per_corruption={c: float(sc[j] - sp[j]) for j, c in enumerate(v.CORRS)})
R["r11_seed0.mean_acc_ii"] = {"sopcap_020": float(sc.mean()), "runner_space_fixed_m32": float(sp.mean()),
                              "original_space": float(orig.mean())}

# 3. kappa*MAC-weighted mean conv-input firing rate
ac = json.load(open(os.path.join(v.V5, "analytic_cost.json")))
MAC = {l: float(ac["per_layer_forward_mac"][l]) for l in v.CONV}
kappa = {l: (1.0 if l == "cnn11" else 2.0) for l in v.CONV}
Bd = 35914383360.0
n = v.conv_input_sizes()
for m in (v.SC, "fixed_m8", "fixed_m32"):
    num = 0.0
    sumM = 0.0
    for s in v.SEEDS:
        for c in v.CORRS:
            d = v.load_v5("r11", m, s, c)
            for i in np.where(d["final_M"] > 0)[0]:
                dd = json.loads(d["conv_in_nnz"][i])
                num += sum(kappa[l] * MAC[l] * float(dd.get(l, 0.0)) / n[l] for l in v.CONV)
                sumM += float(d["final_M"][i])
    R["weighted_firing_rate.%s" % m] = num / (sumM * Bd)

with open(OUT, "w") as fh:
    json.dump(R, fh, indent=1)
print(json.dumps(R, indent=1))
