import csv, json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5")
rd=lambda p:list(csv.DictReader(open(p)))
leg=rd(f"{R}/phase0/self_a/gaussian_noise.csv"); new=rd(f"{R}/phase1/equiv/gaussian_noise_rank_ensemble_sop_cap_0p20.csv")
pairs=[("final_M","final_M"),("base_M","base_M"),("pred_before","pred_before"),("pred_after","pred_after"),("entropy_before","entropy_before"),("entropy_after","entropy_after"),
("margin_before","margin_before"),("margin_after","margin_after"),("max_probability_after","max_probability_after"),("sop_proxy_total","sop_proxy_total"),("final_cost","final_cost"),("was_capped","was_capped"),("loss_train","loss")]
res={}
for a,b in pairs:
    mm=0
    for x,y in zip(leg,new):
        va,vb=x[a],y[b]
        try: same=float(va)==float(vb)
        except ValueError: same=str(va).lower()==str(vb).lower() or (va=="" and vb=="")
        mm+=not same
    res[f"{a}"]=mm
print("v5 vs legacy mismatches per column (1000 rows):",res)
# silent vs margin==0
sil=sum(r["silent_after"]=="True" for r in new); m0=sum(float(r["margin_after"])==0.0 for r in new); both=sum((r["silent_after"]=="True")!=(float(r["margin_after"])==0.0) for r in new)
print("silent_after",sil,"margin==0",m0,"disagree",both)
print("view_sop logged rows:",sum(r["view_sops"]!="" for r in new),"adapted rows:",sum(int(r["final_M"])>0 for r in new))
