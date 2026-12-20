#!/usr/bin/env python3
# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
"""Tier 2h continuous stream (descriptive, RULES section 7): 15 corruptions in the fixed RULES order, first 1,000 images
of each, concatenated into one 15,000-sample stream (corruption changes every 1,000 samples). Controller state
(entropy buffers, warm-up, SOP-cap cumulative budget) carries across corruption changes; the model is reloaded to the
source checkpoint after every adapted sample, exactly as in run_v5_r11.py.

This file does not change run_v5_r11.py (hashed). It imports that module and replaces two loaders before calling main():
  * load_cifar10c(data, "stream15", sev) -> concatenation of the 15 corruptions' first 1,000 images and labels
  * load_sop_lookup(P10) -> keys ("stream15", sev, 0, g) holding the seed-0 proxy of (corruption g//1000, sample g%1000)
The runner's own fallback (seed -> 0) then gives every seed the seed-0 proxy, as in Tier 1.
Usage: run_v5_r11_stream.py --method {rank_ensemble_sop_cap_0p20,fixed_m6} --seed S --out-csv ... --out-json ...
"""
import importlib.util, sys
import numpy as np

CORR = ("gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog "
        "brightness contrast elastic_transform pixelate jpeg_compression").split()
PER = 1000
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
spec = importlib.util.spec_from_file_location("run_v5_r11", (_SOPCAP_ROOT + "/journal_v5/code/run_v5_r11.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
_load_c, _load_sop = R.L.load_cifar10c, R.L.load_sop_lookup


def load_stream(data, corruption, sev):
    assert corruption == "stream15", corruption
    xs, ys = [], []
    for c in CORR:
        x, y = _load_c(data, c, sev)
        xs.append(x[:PER]); ys.append(y[:PER])
    return np.concatenate(xs), np.concatenate(ys)


def load_stream_sop(path):
    base = _load_sop(path)
    out = {}
    for k, c in enumerate(CORR):
        for i in range(PER):
            out[("stream15", 5, 0, k * PER + i)] = base[(c, 5, 0, i)]
    return out


R.L.load_cifar10c = load_stream
R.L.load_sop_lookup = load_stream_sop

if __name__ == "__main__":
    argv = sys.argv[1:]
    assert "--corruption" not in argv and "--num-samples" not in argv
    assert argv[argv.index("--method") + 1] in ("rank_ensemble_sop_cap_0p20", "fixed_m6")
    sys.argv = [sys.argv[0], "--corruption", "stream15", "--num-samples", str(PER * len(CORR)), *argv]
    R.main()
