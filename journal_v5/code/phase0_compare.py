import csv, json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5/phase0")
S4=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/s4_3090/r11_sopcap020/seed0/sample_logs")
def rd(p): return list(csv.DictReader(open(p)))
def cmp(a,b,n):
    m=sum(int(x["final_M"])!=int(y["final_M"]) for x,y in zip(a,b)); p=sum(int(x["pred_after"])!=int(y["pred_after"]) for x,y in zip(a,b))
    e=sum(float(x["entropy_before"])!=float(y["entropy_before"]) for x,y in zip(a,b))
    return dict(rows=len(a), final_M_mismatch=m, pred_after_mismatch=p, entropy_before_mismatch=e, identical=(m==0 and p==0))
out={}
A=rd(f"{R}/self_a/gaussian_noise.csv"); B=rd(f"{R}/self_b/gaussian_noise.csv")
out["self_gaussian_seed0"]=cmp(A,B,1000)
import os
for c in ("gaussian_noise","contrast"):
    f=f"{S4}/{c}_rank_ensemble_sop_cap_0p20.csv"; mine=f"{R}/self_a/{c}.csv"
    if os.path.exists(mine): out[f"cross_3090_{c}"]=cmp(rd(mine),rd(f),1000)
json.dump(out,open(f"{R}/phase0_compare.json","w"),indent=1); print(json.dumps(out,indent=1))
