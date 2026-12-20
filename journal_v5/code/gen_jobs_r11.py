"""Generate staged job lists (3090 Ti). Stages run in order by run_tier1.sh; nothing starts before the rules hash is in the ledger."""
import json, random, sys
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); PY="python"; RUN=f"{R}/code/run_v5_r11.py"; BN=f"{R}/code/run_v5_bntt.py"
CORR="gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform pixelate jpeg_compression".split()
D1=json.load(open((_SOPCAP_ROOT + "/journal_salvage/runs_v3/s4_3090/d1_thresholds/d1_thresholds.json")))["sets"]
SEEDS=(0,1,2)
def job(tier,c,m,seed,tag="",extra=(),need=(),n=1000,root="runs/r11",timing=False):
    name=f"{c}_{m}{tag}"; out=f"{R}/{root}/seed{seed}/{name}.csv"
    cmd=[PY,RUN,"--corruption",c,"--method",m,"--seed",str(seed),"--num-samples",str(n),"--out-csv",out,"--out-json",out[:-4]+".json",*map(str,extra)]
    if timing: cmd+=["--timing","--no-view-sop"]
    return dict(label=f"{root}/seed{seed}_{name}",gpu="r11_3090ti",out=out,meta=dict(tier=tier,method=m,tag=tag,corruption=c,seed=seed,n=n),code=[RUN],cmd=cmd,need=list(need),exclusive=timing)
base=lambda c,s:f"{R}/runs/r11/seed{s}/{c}_rank_ensemble_sop_cap_0p20.csv"
grid=lambda tier,m,**k:[job(tier,c,m,s,**k) for s in SEEDS for c in CORR]
S={}
S["1a"]=grid("1a","rank_ensemble_sop_cap_0p20")
for m in ("no_adapt","fixed_m2","fixed_m4","fixed_m6","fixed_m8","gate_low_entropy_m8","gate_high_entropy_m8","fixed_m32"): S["1a"]+=grid("1a",m)
S["1a"]+=[job("1a",c,"random_alloc",s,extra=("--random-source",base(c,s),"--assignment-seed",s),need=[base(c,s)]) for s in SEEDS for c in CORR]
# reruns that are used only if the 45-stream identity check fails (run_tier1.sh decides)
S["1a_rerun"]=[]
for m in ("online_q50_rank_ensemble","rank_ensemble_sop_cap_0p30","rank_ensemble_view_cap_0p20"): S["1a_rerun"]+=grid("1a_rerun",m)
for k in ("a","b"): S["1a_rerun"]+=grid("1a_rerun","rank_ensemble_sop_cap_0p20",tag=f"@thr_{k}",extra=("--thr",D1[k]["arg"]))
# SPACE equivalence (original script, 15 corruptions, seed 0)
SP=(_SOPCAP_ROOT + "/SPACE/cifar10/r11/run_space_repo_style_debug.py"); DATA=(_SOPCAP_ROOT + "/data/CIFAR-10-C")
S["space_orig"]=[]
for c in CORR:
    out=f"{R}/runs/space_orig/seed0/{c}.csv"
    S["space_orig"].append(dict(label=f"runs/space_orig/seed0_{c}",gpu="r11_3090ti",out=out,meta=dict(tier="space_orig",corruption=c,seed=0),code=[SP],need=[],exclusive=False,
      cmd=[PY,SP,"--data-root",DATA,"--corruption",c,"--severity","5","--num-samples","1000","--seed","0","--mode","repo_style","--aug-count","32","--lr","0.1","--timesteps","30","--output-json",out[:-4]+".json","--output-sample-log",out]))
S["1b"]=[]
for K in (2,4,6,8,12): S["1b"]+=grid("1b",f"sopcap_g_rho{K}")
S["1b"]+=grid("1b","fixed_m12")
for K in (2,4):
    for kind in ("gate_b","random_gate"): S["1b"]+=grid("1b",f"{kind}_rho{K}")
S["1c_acc"]=grid("1c_acc","gate_b_wc")+grid("1c_acc","random_gate_wc")
T=["rank_ensemble_sop_cap_0p20","fixed_m2","fixed_m4","fixed_m6","fixed_m8","no_adapt","gate_b_wc","random_gate_wc"]
S["1c_timing"]=[]
for rep in (1,2):
    block=[(c,m) for c in CORR for m in T]; random.Random(20261123+rep).shuffle(block)
    S["1c_timing"]+=[job("1c_timing",c,m,0,n=300,root=f"runs/timing/rep{rep}",timing=True) for c,m in block]
# Tier 1d BNTT on the same 3090 Ti, after the gate check (bntt_gate.py) has passed
def bj(c,m,s,extra=(),need=(),root="runs/bntt",n=1000,tag=""):
    out=f"{R}/{root}/seed{s}/{c}_{m}{tag}.csv"
    return dict(label=f"{root}/seed{s}_{c}_{m}{tag}",gpu="r11_3090ti",out=out,meta=dict(tier="1d_bntt",method=m,corruption=c,seed=s,n=n),code=[BN],need=list(need),exclusive=False,
      cmd=[PY,BN,"--corruption",c,"--method",m,"--seed",str(s),"--num-samples",str(n),"--out-csv",out,"--out-json",out[:-4]+".json","--expect-gpu","NVIDIA GeForce RTX 3090 Ti",*map(str,extra)])
bsrc=lambda c,s:f"{R}/runs/bntt/seed{s}/{c}_sopcap_020.csv"
S["bntt_gate"]=[bj("gaussian_noise","sopcap_020",0,root="phase1/bntt_gate/rep1"),bj("gaussian_noise","sopcap_020",0,root="phase1/bntt_gate/rep2"),
                bj("gaussian_noise","fixed_m32",0,root="phase1/bntt_gate/space"),bj("contrast","fixed_m32",0,root="phase1/bntt_gate/space")]
V3=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/code/run_bntt_v3.py")
for c in ("gaussian_noise","contrast"):
    out=f"{R}/phase1/bntt_gate/space_orig/sample_logs/{c}_repo_style_space.csv"
    S["bntt_gate"].append(dict(label=f"phase1/bntt_gate/space_orig_{c}",gpu="r11_3090ti",out=out,meta=dict(tier="bntt_gate",corruption=c),code=[V3],need=[],exclusive=False,
      cmd=[PY,V3,"--corruption",c,"--method","repo_style_space","--seed","0","--output-dir",f"{R}/phase1/bntt_gate/space_orig","--num-samples","1000"]))
S["1d_bntt"]=[]
for m in ("sopcap_020","no_adapt","fixed_m2","fixed_m4","fixed_m6","fixed_m8","gate_b","fixed_m32"): S["1d_bntt"]+=[bj(c,m,s) for s in SEEDS for c in CORR]
S["1d_bntt"]+=[bj(c,"random_alloc",s,extra=("--random-source",bsrc(c,s)),need=[bsrc(c,s)]) for s in SEEDS for c in CORR]
import os
os.makedirs(f"{R}/jobs",exist_ok=True)
for k,v in S.items(): open(f"{R}/jobs/{k}.jsonl","w").write("\n".join(map(json.dumps,v))+"\n")
print({k:len(v) for k,v in S.items()})
