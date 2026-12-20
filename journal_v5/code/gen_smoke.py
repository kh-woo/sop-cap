import json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); PY="python"; RUN=f"{R}/code/run_v5_r11.py"; J=[]
src=f"{R}/phase1/equiv/gaussian_noise_rank_ensemble_sop_cap_0p20.csv"
def add(m,n=80,extra=(),timing=False,tag=""):
    out=f"{R}/smoke/gaussian_noise_{m}{tag}.csv"
    cmd=[PY,RUN,"--corruption","gaussian_noise","--method",m,"--seed","0","--num-samples",str(n),"--out-csv",out,"--out-json",out[:-4]+".json",*extra]+(["--timing","--no-view-sop"] if timing else [])
    J.append(dict(label=f"smoke/{m}{tag}",gpu="r11_3090ti",out=out,meta=dict(smoke=True,method=m),code=[RUN],cmd=cmd,exclusive=timing))
for m in ["no_adapt","fixed_m2","fixed_m12","gate_low_entropy_m8","gate_high_entropy_m8","online_q50_rank_ensemble","rank_ensemble_sop_cap_0p30","rank_ensemble_view_cap_0p20","sopcap_g_rho2","sopcap_g_rho4","sopcap_g_rho6","sopcap_g_rho8","sopcap_g_rho12","gate_b_rho2","gate_b_rho4","random_gate_rho2","random_gate_rho4","sopcap_w128","sopcap_wcum"]: add(m)
add("random_alloc",n=1000 if False else 80,extra=("--random-source",src,"--assignment-seed","0"))
for m in ["rank_ensemble_sop_cap_0p20","fixed_m2","no_adapt"]: add(m,n=80,timing=True,tag="@timing")
open(f"{R}/smoke_jobs.jsonl","w").write("\n".join(map(json.dumps,J))+"\n"); print(len(J))
