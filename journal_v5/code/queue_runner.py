#!/usr/bin/env python3
"""Run a jobs JSONL sequentially through ledger_run.py (which serializes the GPU).

Job line: {"label","gpu","out","cmd":[...],"meta":{...},"code":[...]}; skips jobs whose "out" exists.
A non-zero exit is a technical failure (crash, OOM, device lost): retried up to --retries times, each reason in ledger.jsonl.
Create journal_v5/STOP to stop before the next job.
"""
import argparse, json, os, subprocess, sys, time
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
ROOT = (_SOPCAP_ROOT + "/journal_v5")
ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("--retries", type=int, default=2)
a = ap.parse_args()
log = open(f"{ROOT}/logs/queue_{os.path.basename(a.jobs)}.log", "a", buffering=1)
def w(m): log.write(time.strftime("[%F %T] ", time.gmtime()) + m + "\n")
jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
w(f"QUEUE_START {a.jobs} jobs={len(jobs)}")
fails = 0
for j in jobs:
    if os.path.exists(f"{ROOT}/STOP"): w("STOP file, queue stopped"); break
    if os.path.exists(j["out"]): continue
    miss = [p for p in j.get("need", []) if not os.path.exists(p)]
    if miss: w(f"MISSING_INPUT {j['label']} {miss}"); fails += 1; continue
    for k in range(a.retries + 1):
        cmd = ["python3", f"{ROOT}/code/ledger_run.py", *(["--exclusive"] if j.get("exclusive") else []), "--gpu", j["gpu"], "--label", j["label"] + (f"_try{k}" if k else ""),
               "--out-done", j["out"], "--meta", json.dumps(dict(j["meta"], attempt=k))]
        for c in j.get("code", []): cmd += ["--code", c]
        cmd += ["--"] + j["cmd"]
        rc = subprocess.run(cmd).returncode
        if rc == 0: break
        if rc == 3: w("INVALID_GPU, abort queue"); sys.exit(3)
    if rc != 0:
        fails += 1; w(f"FAILED {j['label']} after {a.retries+1} tries")
w(f"QUEUE_FINISHED fails={fails}")
