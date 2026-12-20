"""Gate before the first BNTT run: BNTT SOP-Cap self-reproducibility on the 3090 Ti (2 runs, M_t and final prediction identical). Exit 0 = pass. Also records the runner-SPACE vs original difference (rule ii)."""
import csv, json, fcntl, os, datetime, sys
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5/"); G=R+"phase1/bntt_gate/"; rd=lambda p:list(csv.DictReader(open(p)))
a=rd(G+"rep1/seed0/gaussian_noise_sopcap_020.csv"); b=rd(G+"rep2/seed0/gaussian_noise_sopcap_020.csv")
mm=sum(x["final_M"]!=y["final_M"] for x,y in zip(a,b)); pm=sum(x["pred_after"]!=y["pred_after"] for x,y in zip(a,b)); ok=len(a)==len(b)==1000 and mm==0 and pm==0
sp={}
for c in ("gaussian_noise","contrast"):
    x=rd(G+f"space/seed0/{c}_fixed_m32.csv"); y=rd(G+f"space_orig/sample_logs/{c}_repo_style_space.csv")
    acc=lambda f: 100*sum(f)/1000
    r=acc([(0 if t["silent_after"]=="True" else int(t["pred_after"]))==int(t["label"]) for t in x]); o=acc([(0 if float(t["margin_after"])==0 else int(t["pred_after"]))==int(t["label"]) for t in y])
    sp[c]=dict(runner_ruleii=r,original_ruleii=o,diff=r-o)
rec=dict(ts=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),status="BNTT_GATE",label="bntt_gate",passed=ok,final_M_mismatch=mm,pred_after_mismatch=pm,space=sp)
with open(R+"ledger.jsonl","a") as f: fcntl.flock(f,fcntl.LOCK_EX); f.write(json.dumps(rec,sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())
json.dump(rec,open(G+"gate.json","w"),indent=1); print(rec); sys.exit(0 if ok else 1)
