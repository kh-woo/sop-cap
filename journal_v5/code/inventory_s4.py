import json, glob, hashlib, os, re
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/s4_3090")
RUN=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py")
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
runner=sha(RUN); rows=[]
for d in ("r11_sopcap020","r11_b16","r11_d3_viewcap","r11_d1_a","r11_d1_b"):
    sets={}
    for j in sorted(glob.glob(f"{R}/{d}/seed*/runs/*.json")):
        if j.endswith(".device.json"): continue
        pj=json.load(open(j)); p=pj["protocol"]; mi=pj["method_info"]; dev=json.load(open(j.replace(".json",".device.json")))
        cfg=dict(runner=runner, method=p["method_name"], T=p["timesteps"], lr=p["lr"], N=p["num_samples"], sev=p["severity"],
                 warmup_thr=dev.get("warmup_thresholds"), target=mi.get("target_sop_ratio"), stream=p["stream_order"],
                 ckpt=sha((_SOPCAP_ROOT + "/SPACE/cifar10/r11/model_bestT1_cifar10_r11.pth.tar")) if not hasattr(sha,"c") else sha.c)
        sets.setdefault((p["method_name"], dev.get("warmup_thresholds")), []).append((p["seed"],p["corruption"],cfg))
    for (m,thr),v in sets.items():
        h=hashlib.sha256(json.dumps(v[0][2],sort_keys=True).encode()).hexdigest()[:16]
        rows.append((d,m,thr,len(v),len({s for s,_,_ in v}),len({c for _,c,_ in v}),h))
for r in rows: print(*r,sep=" | ")
json.dump([list(r) for r in rows],open((_SOPCAP_ROOT + "/journal_v5/phase0/s4_inventory.json"),"w"),indent=1)
