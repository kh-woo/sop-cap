import json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); PY="python"; RUN=f"{R}/code/run_v5_r11.py"
SPACE=(_SOPCAP_ROOT + "/SPACE/cifar10/r11/run_space_repo_style_debug.py")
DATA=(_SOPCAP_ROOT + "/data/CIFAR-10-C")
J=[]
def v5(label,c,m,seed,n=1000,extra=(),tag=""):
    out=f"{R}/phase1/{label}/{c}_{m}{tag}.csv"
    J.append(dict(label=f"phase1/{label}_{c}_{m}{tag}",gpu="r11_3090ti",out=out,meta=dict(phase=1,method=m,corruption=c,seed=seed,n=n,extra=list(extra)),
      code=[RUN],cmd=[PY,RUN,"--corruption",c,"--method",m,"--seed",str(seed),"--num-samples",str(n),"--out-csv",out,"--out-json",out.replace(".csv",".json"),*extra]))
# T1 equivalence + view hooks, T2 always-reload, T4 no-view-sop hook check (hooks must not change results)
v5("equiv","gaussian_noise","rank_ensemble_sop_cap_0p20",0)
v5("always_reload","gaussian_noise","rank_ensemble_sop_cap_0p20",0,extra=("--always-reload",))
v5("nohooks","gaussian_noise","rank_ensemble_sop_cap_0p20",0,n=300,extra=("--no-view-sop",))
# T3 runner SPACE vs original script
for c in ("gaussian_noise","contrast"):
    v5("space",c,"fixed_m32",0)
    out=f"{R}/phase1/space_orig/{c}_repo_style.json"
    J.append(dict(label=f"phase1/space_orig_{c}",gpu="r11_3090ti",out=out,meta=dict(phase=1,script="run_space_repo_style_debug.py"),code=[SPACE],
      cmd=[PY,SPACE,"--data-root",DATA,"--corruption",c,"--severity","5","--num-samples","1000","--seed","0","--mode","repo_style",
           "--aug-count","32","--lr","0.1","--timesteps","30","--output-json",out,"--output-sample-log",out.replace(".json",".csv")]))
open(f"{R}/phase1_jobs.jsonl","w").write("\n".join(map(json.dumps,J))+"\n"); print(len(J))
