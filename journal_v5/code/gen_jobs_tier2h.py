"""Tier 2h continuous-stream jobs (descriptive): SOP-Cap 0.20 vs Fixed M=6, seed 0/1/2, one 15,000-sample stream each."""
import json, os
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R = (_SOPCAP_ROOT + "/journal_v5"); PY = "python"; ST = f"{R}/code/run_v5_r11_stream.py"
jobs = []
for s in (0, 1, 2):
    for m in ("rank_ensemble_sop_cap_0p20", "fixed_m6"):
        out = f"{R}/runs/stream/seed{s}/stream15_{m}.csv"
        jobs.append(dict(label=f"runs/stream/seed{s}_stream15_{m}", gpu="r11_3090ti", out=out,
                         meta=dict(tier="2h", method=m, corruption="stream15", seed=s, n=15000),
                         code=[ST, f"{R}/code/run_v5_r11.py"], need=[], exclusive=False,
                         cmd=[PY, ST, "--method", m, "--seed", str(s), "--out-csv", out, "--out-json", out[:-4] + ".json"]))
p = f"{R}/jobs/2h.jsonl"; assert not os.path.exists(p)
open(p, "w").write("\n".join(map(json.dumps, jobs)) + "\n"); print(len(jobs))
