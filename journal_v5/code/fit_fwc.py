"""Fix f_wc from cost-only test timings (no accuracy column is read). Output f_wc.json."""
import csv, json, statistics as st, glob
from collections import defaultdict, Counter
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5")
COLS=("final_M","total_time_ms","stage_ms")
def rd(p): return [{k:r[k] for k in COLS if k in r} for r in csv.DictReader(open(p))]
SKIP=5   # first samples of every stream contain CUDA start-up
rows=defaultdict(list); files=[]
for p in sorted(glob.glob(f"{R}/phase1/smoke/*@timing.csv")+glob.glob(f"{R}/phase1/timing/*.csv")):
    files.append(p)
    for x in rd(p)[SKIP:]:
        m=int(x["final_M"]); s=json.loads(x["stage_ms"]); rows[m].append(float(x["total_time_ms"])-s["gate_fwd"])
c={m:dict(n=len(v),mean=st.mean(v),median=st.median(v)) for m,v in sorted(rows.items())}
# linear cost line c(M)=a+b*M by least squares over all adapted rows (M>0)
xs=[m for m,v in rows.items() if m>0 for _ in v]; ys=[y for m,v in rows.items() if m>0 for y in v]
mx,my=st.mean(xs),st.mean(ys); b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs); a=my-b*mx
line=lambda m:a+b*m
pm=[]; 
for p in (f"{R}/phase1/equiv2/gaussian_noise_rank_ensemble_sop_cap_0p20.csv", f"{R}/phase0/self_a/contrast.csv"):
    r=list(csv.DictReader(open(p))); k=Counter(int(x["final_M"]) for x in r); pm.append({m:k[m]/len(r) for m in (0,8,16,32)})
P={m:st.mean(q[m] for q in pm) for m in (0,8,16,32)}
ctrl=c[0]["mean"]   # cost of a skipped sample (controller only)
E=P[0]*ctrl+sum(P[m]*line(m) for m in (8,16,32))
f=(E-ctrl)/(line(8)-ctrl)
out=dict(f_wc=round(f,4),E_sopcap_ms=E,skip_ms=ctrl,line_a=a,line_b=b,line_c8=line(8),line_c16=line(16),line_c32=line(32),measured_per_M=c,
  P_M_test_streams=P,P_M_per_stream=pm,timing_files=files,rule="f_wc=(E-c0)/(c(8)-c0); c(M)=a+bM fitted on adapted rows of all timing tests, first 5 samples dropped; P_M = equal mean of two 1000-sample test streams")
json.dump(out,open(f"{R}/f_wc.json","w"),indent=1); print(json.dumps({k:out[k] for k in ("f_wc","E_sopcap_ms","skip_ms","line_a","line_b","line_c8","line_c16","line_c32","P_M_test_streams")},indent=1)); print(json.dumps(c,indent=0))
