"""After Tier 1a SOP-Cap: are all 45 SOP-Cap 0.20 streams identical (M_t and final prediction, every sample) to the server4 RTX 3090 runs? Reads no label column."""
import csv, json, fcntl, os, datetime
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); S4=(_SOPCAP_ROOT + "/journal_salvage/runs_v3/s4_3090/r11_sopcap020")
CORR="gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog brightness contrast elastic_transform pixelate jpeg_compression".split()
res=[]
for s in (0,1,2):
    for c in CORR:
        a=list(csv.DictReader(open(f"{R}/runs/r11/seed{s}/{c}_rank_ensemble_sop_cap_0p20.csv"))); b=list(csv.DictReader(open(f"{S4}/seed{s}/sample_logs/{c}_rank_ensemble_sop_cap_0p20.csv")))
        res.append(dict(seed=s,corruption=c,rows=(len(a),len(b)),final_M_mismatch=sum(x["final_M"]!=y["final_M"] for x,y in zip(a,b)),pred_after_mismatch=sum(x["pred_after"]!=y["pred_after"] for x,y in zip(a,b))))
ok=all(r["rows"]==(1000,1000) and r["final_M_mismatch"]==0 and r["pred_after_mismatch"]==0 for r in res)
json.dump(dict(all_identical=ok,streams=res),open(f"{R}/runs/reuse45.json","w"),indent=1)
rec=dict(ts=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),status="REUSE_DECISION",label="reuse45",reuse_server4_3090=ok,identical_streams=sum(r["final_M_mismatch"]==0 and r["pred_after_mismatch"]==0 for r in res),streams=45)
with open(f"{R}/ledger.jsonl","a") as f: fcntl.flock(f,fcntl.LOCK_EX); f.write(json.dumps(rec,sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())
print(rec)
