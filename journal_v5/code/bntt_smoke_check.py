"""BNTT runner operation check: budgets, cap prefix, gate fraction, multiset, logging completeness. No accuracy."""
import csv, json, glob, os
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5/phase1/bntt_smoke/"); rd=lambda p:list(csv.DictReader(open(p))); D={os.path.basename(p)[15:-4]:rd(p) for p in glob.glob(R+"*.csv")}
for k,r in D.items():
    m=[int(x["final_M"]) for x in r]; v=sum(float(x["spent_after"])>float(x["allowed"])+1e-3 for x in r if x["allowed"]); ad=[x for x in r if int(x["final_M"])>0]
    print(k,"rows",len(r),"M",sorted(set(m)),"adapted %.2f"%(len(ad)/len(r)),"prefix_viol",v,"view_sops ok",all(len(json.loads(x["view_sops"]))==int(x["final_M"]) for x in ad),"skipped has no sops",all(x["view_sops"]=="" for x in r if int(x["final_M"])==0),"logits",sum(c.startswith("logit_") for c in r[0]))
if "random_alloc" in D and "sopcap_020" in D: print("random multiset == sopcap:",sorted(x["final_M"] for x in D["random_alloc"])==sorted(x["final_M"] for x in D["sopcap_020"]))
