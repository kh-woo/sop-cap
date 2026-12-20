import json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); PY="python"; RUN=f"{R}/code/run_v5_r11.py"
LEG=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py")
DATA=(_SOPCAP_ROOT + "/data/CIFAR-10-C")
P10=(_SOPCAP_ROOT + "/SPACE/cifar10/r11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0/phase10b_sop_proxy_sample_log.csv")
SRC=f"{R}/phase0/self_a/gaussian_noise.csv"; J=[]
def v5(label,m,n,extra=(),timing=False,c="gaussian_noise"):
    out=f"{R}/phase1/{label}/{c}_{m}.csv"
    J.append(dict(label=f"phase1/{label}_{c}_{m}",gpu="r11_3090ti",out=out,meta=dict(phase=1,method=m,n=n),code=[RUN],exclusive=timing,
      cmd=[PY,RUN,"--corruption",c,"--method",m,"--seed","0","--num-samples",str(n),"--out-csv",out,"--out-json",out[:-4]+".json",*extra]+(["--timing","--no-view-sop"] if timing else [])))
def leg(m,n,v5name,extra=()):
    out=f"{R}/phase1/legacy/{v5name}.csv"
    J.append(dict(label=f"phase1/legacy_{v5name}",gpu="r11_3090ti",out=out,meta=dict(phase=1,legacy=m,n=n),code=[LEG],
      cmd=[PY,LEG,"--data-root",DATA,"--corruption","gaussian_noise","--severity","5","--num-samples",str(n),"--seed","0","--method-name",m,
           "--warmup-min-samples","64","--warmup-thresholds","0.5807385772,1.2338459194,1.8426620960","--sop-log-csv",P10,"--output-json",out[:-4]+".json","--output-sample-log",out,*extra]))
v5("equiv2","rank_ensemble_sop_cap_0p20",1000)
N=300
for m in ["online_q50_buffer128","online_q50_buffer256","online_q50_cumulative","online_q50_rank_ensemble","rank_ensemble_sop_cap_0p30","rank_ensemble_view_cap_0p20","gate_low_entropy_m8","gate_high_entropy_m8","fixed_m6"]:
    v5("equiv_pairs",m,N); leg(m,N,m)
v5("equiv_pairs","random_alloc",N,extra=("--random-source",SRC,"--assignment-seed","0")); leg("random_budget_sopcap020_matched",N,"random_alloc",extra=("--random-budget-source-log",SRC,"--budget-assignment-seed","0"))
for m in ["sopcap_g_rho2","sopcap_g_rho4","sopcap_g_rho6","sopcap_g_rho8","sopcap_g_rho12","gate_b_rho2","gate_b_rho4","random_gate_rho2","random_gate_rho4"]: v5("smoke2",m,N)
for m in ["rank_ensemble_sop_cap_0p20","fixed_m2","fixed_m4","fixed_m6","fixed_m8","no_adapt"]: v5("timing",m,60,timing=True)
open(f"{R}/phase1_jobs_b.jsonl","w").write("\n".join(map(json.dumps,J))+"\n"); print(len(J))
