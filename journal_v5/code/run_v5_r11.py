#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""journal_v5 ResNet11 runner.

All decision functions (entropy thresholds, rolling ranks, rank ensemble, SOP cap, random permutation) are imported
unchanged from journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py. Only the sample loop is new:
 * logs initial/final logits, silent flags, measured forward SOP of every view actually used (Eq. 7), S_t / B_t
 * checkpoint reload only after samples that were really adapted (--always-reload gives the old behaviour)
 * per-stage timing with torch.cuda.synchronize + CUDA events (--timing)
 * NVML total energy at stream start/end
 * methods: fixed_m{M} (fixed_m32 = SPACE in the budget runner), no_adapt, random_alloc, legacy gates,
   legacy rank-ensemble methods, sopcap_g_rho{K} (g_rho + cap rho=K/32), gate_b_rho{K}, random_gate_rho{K}
RNG order per sample is identical to the legacy runner: gate forward -> AugMix views -> adaptation forward -> final forward.
"""
from __future__ import annotations

import argparse, ctypes, gc, importlib.util, json, os, sys, time, zlib
from collections import deque
from pathlib import Path

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
LEGACY = (_SOPCAP_ROOT + "/journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py")
spec = importlib.util.spec_from_file_location("legacy_v3s4", LEGACY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)

import numpy as np
import torch
from PIL import Image

ROOT = (_SOPCAP_ROOT + "")
DATA = f"{ROOT}/data/CIFAR-10-C"
P10 = f"{ROOT}/SPACE/cifar10/r11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0/phase10b_sop_proxy_sample_log.csv"
THR = "0.5807385772,1.2338459194,1.8426620960"
DELTA = 0.05
FWC_JSON = f"{ROOT}/journal_v5/f_wc.json"
G_BAR = 15.2


# ---------------------------------------------------------------- policies
def g_rho_s(rho: float, delta: float = DELTA) -> float:
    return max(0.0, 1.0 - 32.0 * rho * (1.0 + delta) / G_BAR)


def g_rho(r: float, s: float) -> int:
    """Generalized g. s=0.5 is identical to the legacy rank_to_budget."""
    if r < s:
        return 0
    if r < s + 0.5 * (1.0 - s):
        return 8
    if r < s + 0.8 * (1.0 - s):
        return 16
    return 32


def gate_params(rho: float) -> tuple[int, float]:
    """M_g = smallest of {8,16,32} with f = 32 rho / M_g <= 0.85."""
    for m in (8, 16, 32):
        f = 32.0 * rho / m
        if f <= 0.85:
            return m, f
    raise ValueError(rho)


def random_gate_schedule(n, corruption, seed, m_g, f):
    """Exactly round(f*n) samples adapted, chosen by a private generator that ignores entropy."""
    rng = np.random.default_rng([int(seed), zlib.crc32(corruption.encode()), 0x6A7E])
    k = int(round(f * n))
    sched = np.zeros(n, dtype=np.int64)
    sched[rng.permutation(n)[:k]] = m_g
    return [int(x) for x in sched]


# ---------------------------------------------------------------- measured SOP hooks (same definition as v3 measure_view_sop)
HOOK_LAYERS = ["lif11", "lif21", "lif2", "lif31", "lif3", "lif41", "lif4", "lif51", "lif5", "lif6"]


def fanout_weights(model):
    cw = lambda c: float(c.out_channels * c.kernel_size[0] * c.kernel_size[1])
    lw = lambda f: float(f.out_features)
    return {"lif11": cw(model.cnn21) + cw(model.shortcut1[0]), "lif21": cw(model.cnn22),
            "lif2": cw(model.cnn31) + cw(model.shortcut2[0]), "lif31": cw(model.cnn32),
            "lif3": cw(model.cnn41) + cw(model.shortcut3[0]), "lif41": cw(model.cnn42),
            "lif4": cw(model.cnn51), "lif51": cw(model.cnn52), "lif5": lw(model.fc0), "lif6": lw(model.fc1)}


class ViewSopCounter:
    def __init__(self, model):
        self.on, self.counts, self.fan = False, {}, fanout_weights(model)
        for k in HOOK_LAYERS:
            getattr(model, k)[0].register_forward_hook(self._hook(k))
        self.conv_nnz = {}
        for n, mod in model.named_modules():
            if isinstance(mod, torch.nn.Conv2d):
                mod.register_forward_pre_hook(self._pre(n))

    def _pre(self, name):
        def pre(_m, inp):
            if not self.on:
                return
            c = (inp[0].detach() != 0).sum()
            self.conv_nnz[name] = c if name not in self.conv_nnz else self.conv_nnz[name] + c
        return pre

    def _hook(self, key):
        def hook(_m, _i, out):
            if not self.on:
                return
            c = (out.detach().float().abs() > 1e-8).flatten(1).sum(1).to(torch.float64)
            self.counts[key] = c if key not in self.counts else self.counts[key] + c
        return hook

    def pop_conv_nnz(self):
        out = {k: int(v.item()) for k, v in self.conv_nnz.items()}; self.conv_nnz = {}
        return out

    def pop(self):
        tot = sum(self.counts[k] * self.fan[k] for k in HOOK_LAYERS)
        spk = sum(self.counts[k] for k in HOOK_LAYERS)
        self.counts = {}
        return [float(x) for x in tot.cpu()], [int(x) for x in spk.cpu()]


# ---------------------------------------------------------------- NVML energy (ctypes; pynvml is not in the env)
class Nvml:
    def __init__(self):
        self.ok = False
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1"); self.lib.nvmlInit_v2()
            self.h = ctypes.c_void_p()
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
            rc = self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(self.h))
            self.ok = rc == 0
        except Exception:
            pass

    def energy_mj(self):
        if not self.ok:
            return None
        v = ctypes.c_ulonglong()
        return int(v.value) if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.h, ctypes.byref(v)) == 0 else None


def fwd_stats(model, img, T):
    """Same as legacy.forward_output_stats plus logits."""
    model.eval()
    with torch.no_grad():
        out, _ = L.net_forward(model, img.cuda(), T, phase="test")
        st = L.compute_output_statistics(out)
        logits = [float(x) for x in out[0].detach().cpu().tolist()]
        model.reset_()
    st["logits"] = logits
    st["silent"] = all(v == 0.0 for v in logits)
    return st


class Stages:
    """perf_counter split points with cuda.synchronize, plus CUDA events for GPU-only time."""
    def __init__(self, on):
        self.on, self.t, self.ms, self.ev = on, None, {}, []

    def start(self):
        if self.on:
            torch.cuda.synchronize(); self.t, self.ms, self.ev = time.perf_counter(), {}, []

    def mark(self, name):
        if self.on:
            torch.cuda.synchronize(); n = time.perf_counter()
            self.ms[name] = self.ms.get(name, 0.0) + (n - self.t) * 1e3; self.t = n

    def ev_begin(self):
        if self.on:
            e = torch.cuda.Event(enable_timing=True); e.record(); return e

    def ev_end(self, name, b):
        if self.on:
            e = torch.cuda.Event(enable_timing=True); e.record(); self.ev.append((name, b, e))

    def ev_ms(self):
        out = {}
        for n, b, e in self.ev:
            out[n] = out.get(n, 0.0) + b.elapsed_time(e)
        return out


# ---------------------------------------------------------------- method spec
LEGACY_RANK = {"online_q50_rank_ensemble": None, "rank_ensemble_sop_cap_0p20": 0.20, "rank_ensemble_sop_cap_0p30": 0.30,
               "rank_ensemble_view_cap_0p20": 0.20}
WINDOW = {"online_q50_buffer128": ("rolling", 128), "online_q50_buffer256": ("rolling", 256), "online_q50_cumulative": ("cumulative", None)}  # Tier 2 f (no cap)


def method_spec(name):
    if name == "no_adapt":
        return dict(kind="fixed", M=0)
    if name.startswith("fixed_m"):
        return dict(kind="fixed", M=int(name[7:]))
    if name == "random_alloc":
        return dict(kind="random_alloc")
    if name in L.GATE_METHODS:
        mode, m, q = L.GATE_METHODS[name]
        return dict(kind="gate", mode=mode, M=m, q=q)
    if name in LEGACY_RANK:
        return dict(kind="rank", rho=LEGACY_RANK[name], view=name.endswith("view_cap_0p20"), g="legacy")
    if name in ("gate_b_wc", "random_gate_wc"):       # H2 wall-clock-matched skip policies; f_wc is fixed in RULES and f_wc.json
        f = float(json.load(open(FWC_JSON))["f_wc"])
        return dict(kind="gate", mode="high", M=8, q=f, f_wc=f) if name == "gate_b_wc" else dict(kind="random_gate", M=8, f=f, f_wc=f)
    if name.startswith("sopcap_g_rho"):
        rho = int(name.rsplit("rho", 1)[1]) / 32.0
        return dict(kind="rank", rho=rho, view=False, g="rho", s=g_rho_s(rho))
    if name.startswith("gate_b_rho"):
        rho = int(name.rsplit("rho", 1)[1]) / 32.0
        m, f = gate_params(rho)
        return dict(kind="gate", mode="high", M=m, q=f, rho=rho)
    if name.startswith("random_gate_rho"):
        rho = int(name.rsplit("rho", 1)[1]) / 32.0
        m, f = gate_params(rho)
        return dict(kind="random_gate", M=m, f=f, rho=rho)
    if name in WINDOW:
        return dict(kind="window", mode=WINDOW[name][0], size=WINDOW[name][1])
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", required=True); ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--num-samples", type=int, default=1000)
    ap.add_argument("--severity", type=int, default=5); ap.add_argument("--timesteps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.1); ap.add_argument("--thr", default=THR)
    ap.add_argument("--random-source", default=None, help="SOP-Cap sample CSV whose final_M multiset is permuted (random_alloc)")
    ap.add_argument("--assignment-seed", type=int, default=None)
    ap.add_argument("--out-csv", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--always-reload", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--no-view-sop", action="store_true")
    ap.add_argument("--expect-gpu", default="NVIDIA GeForce RTX 3090 Ti")
    a = ap.parse_args()
    view_sop_on = not (a.no_view_sop or a.timing)

    assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    props = torch.cuda.get_device_properties(0)
    if props.name != a.expect_gpu:
        raise SystemExit(f"GPU mismatch: {props.name} != {a.expect_gpu}")

    sp = method_spec(a.method)
    thr = L.parse_float_triplet(a.thr, "--thr")
    sop_lookup = L.load_sop_lookup(P10)
    L.set_seed(a.seed)
    imgs, labels = L.load_cifar10c(DATA, a.corruption, a.severity)
    imgs, labels = imgs[: a.num_samples], labels[: a.num_samples]
    ck = torch.load(str(L.DEFAULT_CHECKPOINT), weights_only=False)
    gate_model = L.ResNet11().cuda(); gate_model.load_state_dict(ck["state_dict"])
    run_model = L.ResNet11().cuda(); run_model.load_state_dict(ck["state_dict"])
    counter = ViewSopCounter(run_model) if view_sop_on else None
    nvml = Nvml()

    n = len(labels)
    schedule = None
    if sp["kind"] == "fixed":
        schedule = [sp["M"]] * n
    elif sp["kind"] == "random_alloc":
        schedule = L.build_random_budget_schedule(a.random_source, n, a.corruption, a.assignment_seed)
    elif sp["kind"] == "random_gate":
        schedule = random_gate_schedule(n, a.corruption, a.seed, sp["M"], sp["f"])
    short, longb, cum = deque(maxlen=128), deque(maxlen=256), []
    roll = deque(maxlen=sp["size"]) if sp["kind"] == "window" and sp["size"] else None
    S = Stages(a.timing)
    recs = []; cum_full = 0.0; cum_spent = 0.0
    e0 = nvml.energy_mj(); wall0 = time.perf_counter()
    for i in range(n):
        S.start(); t_all = time.perf_counter()
        pil = Image.fromarray(imgs[i]); img = L.test_transform(pil).unsqueeze(0)
        ev = S.ev_begin()
        before = fwd_stats(gate_model, img, a.timesteps)
        S.ev_end("gate_fwd", ev); S.mark("gate_fwd")
        ent = float(before["entropy"])
        warm = False; rank = None; rank128 = rank256 = rankcum = None
        if schedule is not None:
            base_m = int(schedule[i])
        elif sp["kind"] == "window":
            d = L.compute_budget_decision(entropy_before=ent, warmup_thresholds=thr, warmup_min_samples=64,
                                          method_info=dict(online_mode=sp["mode"], online_buffer_size=sp["size"], adaptive_buffer_mode="none", aggregation_mode="none"),
                                          rolling_buffer=roll, cumulative_values=cum, short_buffer=None, long_buffer=None, adaptive_drift_threshold=1.0)
            base_m = int(d["final_M"]); warm = bool(d["warmup"]); rank = d["entropy_rank_estimate"]
        else:
            d = L.compute_budget_decision(entropy_before=ent, warmup_thresholds=thr, warmup_min_samples=64,
                                          method_info=dict(online_mode="aggregation", online_buffer_size=None,
                                                           adaptive_buffer_mode="none", aggregation_mode="rank_ensemble"),
                                          rolling_buffer=None, cumulative_values=cum, short_buffer=short, long_buffer=longb,
                                          adaptive_drift_threshold=1.0)
            warm = bool(d["warmup"]); rank = d["entropy_rank_estimate"]
            rank128, rank256, rankcum = d["rank128"], d["rank256"], d["rankcum"]
            if sp["kind"] == "gate":
                r = 0.5 if rank is None else float(rank)
                on = r <= sp["q"] if sp["mode"] == "low" else r > 1.0 - sp["q"]
                base_m = sp["M"] if on else 0
            else:
                base_m = int(d["final_M"])
                if not warm:
                    if sp["g"] == "rho":
                        base_m = g_rho(float(d["rank_ensemble"]), sp["s"])
        key = (a.corruption, a.severity, a.seed, i)
        proxy = float(sop_lookup[key] if key in sop_lookup else sop_lookup[(a.corruption, a.severity, 0, i)])
        final_m, capped = base_m, False
        allowed = before_spent = after_spent = None
        if sp["kind"] == "rank" and sp["rho"] is not None:
            unit = 1.0 if sp["view"] else proxy
            cum_full += 32.0 * unit
            cap = L.apply_sop_budget_cap(base_m, unit, sp["rho"], cum_full, cum_spent)
            final_m, capped = int(cap["final_M"]), bool(cap["was_capped"])
            allowed, before_spent, after_spent = (cap["cumulative_allowed_sop"], cap["cumulative_spent_sop_before"],
                                                  cap["cumulative_spent_sop_after"])
            cum_spent = after_spent
        S.mark("controller")
        loss_val = None; sops = spks = nnz = None
        if a.always_reload:
            run_model.load_state_dict(ck["state_dict"]); S.mark("reload")
        if final_m > 0:
            opt = torch.optim.SGD(run_model.parameters(), lr=a.lr, momentum=0.9, weight_decay=1e-4)
            views = torch.stack([L.augmix(pil) for _ in range(final_m)]).cuda()
            S.mark("views")
            run_model.eval()
            if counter is not None: counter.on = True
            ev = S.ev_begin()
            _, fm = L.net_forward(run_model, views, a.timesteps, phase="train")
            loss = L.einsum(fm)
            S.ev_end("adapt_fwd", ev); S.mark("adapt_fwd")
            if counter is not None:
                counter.on = False; sops, spks = counter.pop(); nnz = counter.pop_conv_nnz()
            opt.zero_grad()
            ev = S.ev_begin(); loss.backward(); S.ev_end("backward", ev); S.mark("backward")
            ev = S.ev_begin(); opt.step(); S.ev_end("optimizer", ev); S.mark("optimizer")
            run_model.reset_()
            ev = S.ev_begin()
            after = fwd_stats(run_model, img, a.timesteps)
            S.ev_end("final_fwd", ev); S.mark("final_fwd")
            loss_val = float(loss.item())
            del opt, views, fm, loss
            if not a.always_reload:          # reload only after a sample that was really adapted
                run_model.load_state_dict(ck["state_dict"]); S.mark("reload")
        else:
            after = {k: before[k] for k in ("pred", "entropy", "max_probability", "margin", "logits", "silent")}
        torch.cuda.synchronize() if a.timing else None
        t_tot = time.perf_counter() - t_all
        evm = S.ev_ms() if a.timing else {}
        lab = int(labels[i])
        rec = dict(sample_index=i, original_sample_index=i, label=lab, corruption=a.corruption, severity=a.severity, seed=a.seed, method=a.method,
                   warmup=warm, entropy_rank=rank, rank128=rank128, rank256=rank256, rankcum=rankcum,
                   base_M=base_m, final_M=final_m, was_capped=capped, sop_proxy_total=proxy,
                   final_cost=float(final_m) * proxy, allowed=allowed, spent_before=before_spent, spent_after=after_spent,
                   cum_spent_sop=None, cum_full_sop=None,
                   pred_before=before["pred"], entropy_before=ent, max_probability_before=before["max_probability"],
                   margin_before=before["margin"], silent_before=before["silent"],
                   pred_after=int(after["pred"]), entropy_after=float(after["entropy"]),
                   max_probability_after=float(after["max_probability"]), margin_after=float(after["margin"]),
                   silent_after=after["silent"], loss=loss_val,
                   view_sops=json.dumps(sops) if sops is not None else None, view_sop_total=sum(sops) if sops else None,
                   view_spikes_total=sum(spks) if spks else None, conv_in_nnz=json.dumps(nnz) if nnz else None,
                   total_time_ms=t_tot * 1e3, stage_ms=json.dumps({k: round(v, 4) for k, v in S.ms.items()}) if a.timing else None,
                   event_ms=json.dumps({k: round(v, 4) for k, v in evm.items()}) if a.timing else None)
        for k in range(10):
            rec[f"logit_b{k}"] = before["logits"][k]
        for k in range(10):
            rec[f"logit_a{k}"] = after["logits"][k]
        rec["cum_spent_sop"] = cum_spent if sp["kind"] == "rank" and sp.get("rho") is not None else None
        rec["cum_full_sop"] = cum_full if sp["kind"] == "rank" and sp.get("rho") is not None else None
        recs.append(rec)
        if schedule is None:                 # rank buffers are updated with the pre-adaptation entropy after the decision
            short.append(ent); longb.append(ent); cum.append(ent)
            if roll is not None: roll.append(ent)
        if (i + 1) % 50 == 0 and not a.timing:
            torch.cuda.empty_cache(); gc.collect()
    e1 = nvml.energy_mj()
    import csv
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True); Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    meta = dict(method=a.method, spec={k: (v if not callable(v) else str(v)) for k, v in sp.items()}, corruption=a.corruption,
                seed=a.seed, num_samples=n, timing=a.timing, always_reload=a.always_reload, view_sop_logged=view_sop_on,
                gpu_name=props.name, gpu_uuid=str(props.uuid), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), hostname=os.uname().nodename,
                energy_mj=None if e0 is None else e1 - e0, wall_sec=time.perf_counter() - wall0,
                thr=list(thr), random_source=a.random_source, assignment_seed=a.assignment_seed)
    json.dump(meta, open(a.out_json + ".tmp", "w"), indent=1)
    os.replace(a.out_csv + ".tmp", a.out_csv); os.replace(a.out_json + ".tmp", a.out_json)
    print(json.dumps(dict(method=a.method, corruption=a.corruption, seed=a.seed, wall=round(meta["wall_sec"], 1), energy_mj=meta["energy_mj"])))


if __name__ == "__main__":
    main()
