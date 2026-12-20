#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""journal_v5 BNTT (SNN-VGG9) runner for H3. NOT RUN YET: no BNTT GPU was reachable when this was written (see STATUS_v5.md).

Network, Poisson input, AugMix (aug32), loss (einsum_hidden, scale 11), train-mode one-step SGD, rank ensemble, warm-up
thresholds and SOP cap are imported from SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py (unchanged).
New in v5 (declared in RULES_PRE_RESULTS_v5_journal.md section 6): initial logits are measured in the same run and drive the
decision; M=0 reuses the initial prediction; logits / silent flag / measured per-view SOP are logged; reload only after a
sample that was really adapted (weights AND BatchNorm buffers, i.e. the full state dict).
"""
from __future__ import annotations
import argparse, csv, gc, importlib.util, json, os, random, sys, time, zlib
from collections import deque
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
BNTT_DIR = Path((_SOPCAP_ROOT + "/SPACE/cifar10/bntt"))
for p in (BNTT_DIR, BNTT_DIR / "adaptation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import numpy as np
import torch
import torch.optim as optim
from PIL import Image
import run_phase11a_secondarch_sopcap as base
from aug_mix32 import aug32

PROXY_DIR = BNTT_DIR / "experiment_logs" / "phase11b_bntt_15corruption_sev5_1k_trainmode_sopcap" / "sop_proxy_rows"
NUM_STEPS, LEAK, LR, STRENGTH = 25, 0.95, 0.5, 1
THR = (0.5807385772, 1.2338459194, 1.8426620960)
LAYERS = ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "conv7", "fc1"]


def build_model(ckpt):
    """Same as base.build_model, with weights_only=False (the checkpoint is a trusted local file)."""
    m = base.SNN_VGG9_BNTT(num_steps=NUM_STEPS, leak_mem=LEAK, img_size=32, num_cls=10).cuda()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    sd = {str(k).replace("module.", ""): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    return m, sd


class SpikeCounter:
    """Wraps model.spike_fn (called once per LIF layer per step: conv1..conv7, fc1) and counts spikes per batch index."""

    def __init__(self, model):
        self.on, self.model, self.orig = False, model, model.spike_fn
        self.counts, self.k = {}, 0
        w = base.proxy_weights_from_model(model)
        self.w = [float(w[n]) for n in LAYERS]
        model.spike_fn = self._fn

    def _fn(self, x):
        out = self.orig(x)
        if self.on:
            c = (out.detach() > 0).flatten(1).sum(1).to(torch.float64)
            i = self.k % 8
            self.counts[i] = c if i not in self.counts else self.counts[i] + c
            self.k += 1
        return out

    def start(self):
        self.on, self.counts, self.k = True, {}, 0

    def stop(self):
        self.on = False
        tot = sum(self.counts[i] * self.w[i] for i in range(8))
        assert self.k == 8 * NUM_STEPS, self.k
        return [float(x) for x in tot.cpu()]


def set_seed_full(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def gate_spec(rho):
    for m in (8, 16, 32):
        f = 32.0 * rho / m
        if f <= 0.85:
            return m, f
    raise ValueError(rho)


def method_spec(name):
    if name == "no_adapt":
        return dict(kind="fixed", M=0)
    if name.startswith("fixed_m"):
        return dict(kind="fixed", M=int(name[7:]))
    if name == "sopcap_020":
        return dict(kind="rank", rho=0.20)
    if name.startswith("sopcap_rho"):
        return dict(kind="rank", rho=int(name[10:]) / 32.0)
    if name == "gate_b":
        m, f = gate_spec(0.20)
        return dict(kind="gate", M=m, q=f)
    if name == "random_alloc":
        return dict(kind="random_alloc")
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", required=True); ap.add_argument("--method", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--num-samples", type=int, default=1000); ap.add_argument("--random-source", default=None)
    ap.add_argument("--out-csv", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--expect-gpu", required=True); ap.add_argument("--always-reload", action="store_true")
    a = ap.parse_args()
    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    props = torch.cuda.get_device_properties(0)
    if props.name != a.expect_gpu:
        raise SystemExit(f"GPU mismatch: {props.name} != {a.expect_gpu}")
    sp = method_spec(a.method)
    proxies = [float(r["sop_proxy_total"]) for r in csv.DictReader(open(PROXY_DIR / f"{a.corruption}_sop_proxy.csv"))][: a.num_samples]
    assert len(proxies) == a.num_samples
    data = base.load_raw_dataset(Path(base.DEFAULT_DATA_ROOT), a.corruption, 5)
    set_seed_full(a.seed)
    gate_model, sd = build_model(base.DEFAULT_CHECKPOINT)
    run_model, _ = build_model(base.DEFAULT_CHECKPOINT)
    counter = SpikeCounter(run_model)
    n = a.num_samples
    schedule = None
    if sp["kind"] == "fixed":
        schedule = [sp["M"]] * n
    elif sp["kind"] == "random_alloc":
        rows = list(csv.DictReader(open(a.random_source)))[:n]
        assert len(rows) == n and all(r["corruption"] == a.corruption for r in rows)
        b = np.array([int(r["final_M"]) for r in rows], dtype=np.int64)
        schedule = [int(x) for x in np.random.default_rng([a.seed, zlib.crc32(a.corruption.encode())]).permutation(b)]
    short, longb, cum = deque(maxlen=128), deque(maxlen=256), []
    cum_full = cum_spent = 0.0
    recs = []; t0 = time.perf_counter()
    for i in range(n):
        ts = time.perf_counter()
        img_np, label = data[i]
        image = Image.fromarray(img_np); x = base.TEST_TRANSFORM(image).unsqueeze(0)
        b = base.evaluate_single(gate_model, x, collect_stats=False)
        logits_b = [float(v) for v in b["logits"][0].cpu().tolist()]
        ent = float(b["entropy"]); rank = None; warm = False
        if schedule is not None:
            base_m = schedule[i]
        else:
            d = base.compute_budget_decision(entropy_before=ent, entropy_history_short=short, entropy_history_long=longb, entropy_history_cum=cum,
                                             warmup_thresholds=THR, warmup_min_samples=64, warmup_mode="fixed")
            warm = len(cum) < 64; rank = d["rank_ensemble"]
            base_m = int(d["base_M"])
            if sp["kind"] == "gate":
                if warm:
                    rank = base.percentile_rank(cum, ent) if cum else 0.5
                base_m = sp["M"] if float(rank) > 1.0 - sp["q"] else 0
        p = proxies[i]; final_m, capped, allowed, after_spent = base_m, False, None, None
        if sp["kind"] == "rank":
            cum_full += 32.0 * p
            c = base.apply_sop_cap(base_m=base_m, sop_proxy_total=p, target_ratio=sp["rho"], cumulative_full_space_sop=cum_full, cumulative_spent_sop_before=cum_spent)
            final_m, capped, allowed, after_spent = int(c["final_M"]), bool(c["was_capped"]), c["cumulative_allowed_sop"], c["cumulative_spent_sop_after"]
            cum_spent = after_spent
        sops = loss_v = None
        if final_m > 0:
            images = torch.stack([aug32(image, STRENGTH) for _ in range(final_m)]).cuda(non_blocking=True)
            opt = optim.SGD(run_model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
            run_model.train()
            counter.start()
            _, hidden, _ = base.forward_with_stats(run_model, images, collect_stats=False)
            sops = counter.stop()
            loss = base.einsum_hidden(hidden); opt.zero_grad(); loss.backward(); opt.step()
            loss_v = float(loss.item())
            ev = base.evaluate_single(run_model, x, collect_stats=False)
            logits_a = [float(v) for v in ev["logits"][0].cpu().tolist()]
            after = (ev["pred"], ev["entropy"], ev["max_probability"], ev["margin"])
            del images, opt, hidden, loss
            if not a.always_reload:
                run_model.load_state_dict(sd, strict=True)
        else:
            logits_a, after = logits_b, (b["pred"], ent, b["max_probability"], b["margin"])
        if a.always_reload:
            run_model.load_state_dict(sd, strict=True)
        rec = dict(sample_index=i, original_sample_index=i, label=int(label), corruption=a.corruption, severity=5, seed=a.seed, method=a.method,
                   warmup=warm, rank_ensemble=rank, base_M=base_m, final_M=final_m, was_capped=capped, sop_proxy_total=p, final_cost=float(final_m) * p,
                   allowed=allowed, spent_after=after_spent, pred_before=int(b["pred"]), entropy_before=ent, max_probability_before=b["max_probability"],
                   margin_before=b["margin"], silent_before=all(v == 0.0 for v in logits_b), pred_after=int(after[0]), entropy_after=float(after[1]),
                   max_probability_after=float(after[2]), margin_after=float(after[3]), silent_after=all(v == 0.0 for v in logits_a), loss=loss_v,
                   view_sops=json.dumps(sops) if sops else None, view_sop_total=sum(sops) if sops else None, total_time_ms=(time.perf_counter() - ts) * 1e3)
        for k in range(10): rec[f"logit_b{k}"] = logits_b[k]
        for k in range(10): rec[f"logit_a{k}"] = logits_a[k]
        recs.append(rec)
        if schedule is None:
            short.append(ent); longb.append(ent); cum.append(ent)
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache(); gc.collect()
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    meta = dict(method=a.method, spec=sp, corruption=a.corruption, seed=a.seed, num_samples=n, gpu_name=props.name, gpu_uuid=str(props.uuid),
                torch=torch.__version__, cuda=torch.version.cuda, hostname=os.uname().nodename, wall_sec=time.perf_counter() - t0)
    json.dump(meta, open(a.out_json + ".tmp", "w"), indent=1)
    os.replace(a.out_csv + ".tmp", a.out_csv); os.replace(a.out_json + ".tmp", a.out_json)
    print(json.dumps(dict(method=a.method, corruption=a.corruption, seed=a.seed, wall=round(meta["wall_sec"], 1))))


if __name__ == "__main__":
    main()
