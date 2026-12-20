#!/usr/bin/env python3
"""Serialized GPU job wrapper for journal_v5.

ledger_run.py --gpu <key> --label L --out-done F --meta '{json}' [--timeout S] -- cmd ...
 * takes an exclusive flock per GPU key (jobs are serialized on one GPU)
 * checks the GPU name AND uuid with nvidia-smi before the job; a mismatch is an invalid run (exit 3)
 * appends start/end/status lines to ledger.jsonl (append-only, flock-protected, fsync)
 * exports CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<uuid>
The command only counts as done if rc==0 and --out-done exists.
"""
import argparse, datetime, fcntl, hashlib, json, os, socket, subprocess, sys, time

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
ROOT = (_SOPCAP_ROOT + "/journal_v5")
LEDGER = f"{ROOT}/ledger.jsonl"
GPUS = {
    "r11_3090ti": dict(host="server3", name="NVIDIA GeForce RTX 3090 Ti",
                       uuid="GPU-a9f277ce-043a-190d-8443-56d5228fad5e"),
}
PY = "python"


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def ledger(rec):
    line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
    with open(LEDGER, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n"); f.flush(); os.fsync(f.fileno())


def smi(uuid, q):
    return subprocess.run(["nvidia-smi", f"--id={uuid}", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True,
                          env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}).stdout.strip()


def foreign(uuid):
    r = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True)
    out = []
    for l in r.stdout.strip().splitlines():
        out.append(l)
    return out


def _children(pid):
    import glob
    out = []
    class P: pass
    for d in glob.glob("/proc/[0-9]*/stat"):
        try:
            f = open(d).read().rsplit(")", 1)[1].split()
            if f[1] == str(pid):
                q = P(); q.pid = int(d.split("/")[2]); out.append(q); out += _children(q.pid)
        except Exception:
            pass
    return out


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, choices=list(GPUS))
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-done", required=True)
    ap.add_argument("--meta", default="{}")
    ap.add_argument("--code", action="append", default=[], help="files whose sha256 is recorded")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--min-free-mib", type=int, default=6144)
    ap.add_argument("--exclusive", action="store_true", help="discard the run if another process uses the GPU")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    g = GPUS[a.gpu]
    host = socket.gethostname()
    if host != g["host"]:
        ledger(dict(ts=now(), status="INVALID_HOST", label=a.label, host=host, expect=g["host"])); sys.exit(3)
    if os.path.exists(a.out_done):
        print("skip (exists)", a.out_done); return
    t_wait = time.time()
    with open(f"{ROOT}/locks/{a.gpu}.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        while int(smi(g["uuid"], "memory.free")) < a.min_free_mib:
            time.sleep(60)
        waited = round(time.time() - t_wait, 1)
        name, uuid, drv = [x.strip() for x in smi(g["uuid"], "name,uuid,driver_version").split(",")]
        meta = json.loads(a.meta)
        base = dict(label=a.label, gpu_key=a.gpu, gpu_name=name, gpu_uuid=uuid, driver=drv, host=host, pid=os.getpid(),
                    cmd=cmd, waited_sec=waited, meta=meta, code_sha256={c: sha(c) for c in a.code},
                    other_procs_at_start=foreign(g["uuid"]))
        if name != g["name"] or uuid != g["uuid"]:
            ledger(dict(base, ts=now(), status="INVALID_GPU")); sys.exit(3)
        tv = subprocess.run([PY, "-c", "import torch;print(torch.__version__, torch.version.cuda)"],
                            capture_output=True, text=True).stdout.split()
        base.update(torch=tv[0] if tv else None, torch_cuda=tv[1] if len(tv) > 1 else None)
        ledger(dict(base, ts=now(), status="START"))
        t0 = time.time()
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=g["uuid"], PYTHONHASHSEED="0")
        env.pop("PYTHONPATH", None)
        logp = f"{ROOT}/logs/{a.label.replace('/', '_')}.out"
        rc, reason = None, None
        foreign_seen, fstart = set(), set()
        with open(logp, "a") as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if a.exclusive:
                fstart = {l.split(",")[0].strip() for l in foreign(g["uuid"])}
            deadline = time.time() + a.timeout
            while proc.poll() is None:
                if time.time() > deadline:
                    proc.kill(); reason = "timeout"; proc.wait(); break
                time.sleep(5)
                if a.exclusive:
                    own = {str(proc.pid)} | {str(c.pid) for c in _children(proc.pid)}
                    for l in foreign(g["uuid"]):
                        pid = l.split(",")[0].strip()
                        if pid not in own:
                            foreign_seen.add(pid)
            rc = proc.returncode if reason is None else 124
        if a.exclusive and (foreign_seen or fstart):
            if os.path.exists(a.out_done): os.remove(a.out_done)
            ledger(dict(base, ts=now(), status="DISCARDED", reason=f"foreign GPU process during exclusive timing run: start={sorted(fstart)} during={sorted(foreign_seen)}"))
            sys.exit(5)
        if rc != 0 and reason is None:
            reason = open(logp, errors="replace").read()[-800:]
        ok = rc == 0 and os.path.exists(a.out_done)
        ledger(dict(ts=now(), label=a.label, gpu_key=a.gpu, status="DONE" if ok else "FAILED", rc=rc,
                    sec=round(time.time() - t0, 1), reason=None if ok else (reason or "rc=0 but output missing")))
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
