"""Phase 1 operation checks. Deliberately computes NO accuracy (user instruction before hashing)."""
import csv, glob, json, os
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5"); rd=lambda p:list(csv.DictReader(open(p))); bad=[]; out={}
def note(k,v,ok): out[k]=dict(value=v,ok=bool(ok)); (None if ok else bad.append(k))
# 1. row equality v5 vs legacy
pairs=dict(final_M="final_M",base_M="base_M",pred_before="pred_before",pred_after="pred_after",entropy_before="entropy_before",entropy_after="entropy_after",margin_after="margin_after",loss_train="loss",sop_proxy_total="sop_proxy_total",final_cost="final_cost",was_capped="was_capped")
def eq(a,b):
    n=0
    for x,y in zip(a,b):
        for ka,kb in pairs.items():
            u,v=x[ka],y[kb]
            try: s=float(u)==float(v)
            except ValueError: s=str(u).lower()==str(v).lower() or (u=="" and v=="")
            n+=not s
    return n
a=rd(f"{R}/phase0/self_a/gaussian_noise.csv"); b=rd(f"{R}/phase1/equiv2/gaussian_noise_rank_ensemble_sop_cap_0p20.csv")
note("equiv2_sopcap020_1000rows_mismatch",eq(a,b),eq(a,b)==0 and len(b)==1000)
for f in sorted(glob.glob(f"{R}/phase1/legacy/*.csv")):
    n=os.path.basename(f)[:-4]; x=rd(f); y=rd(f"{R}/phase1/equiv_pairs/gaussian_noise_{n}.csv"); e=eq(x,y)
    note(f"equiv_{n}_mismatch",e,e==0 and len(x)==len(y))
# 2. budgets
for f in sorted(glob.glob(f"{R}/phase1/smoke2/*.csv")+glob.glob(f"{R}/phase1/equiv_pairs/*.csv")):
    r=rd(f); n=os.path.basename(f)[len("gaussian_noise_"):-4]; m=[int(x["final_M"]) for x in r]
    ns=sum(float(x["final_cost"]) for x in r)/sum(32*float(x["sop_proxy_total"]) for x in r)
    viol=sum(float(x["spent_after"])>float(x["allowed"])+1e-3 for x in r if x["allowed"])
    note(f"{n}: NormSOP={ns:.4f} M_set={sorted(set(m))} adapted={sum(v>0 for v in m)/len(m):.3f} prefix_violations",viol,viol==0)
    if n.startswith("random_gate"):
        K=int(n.rsplit("rho",1)[1]); exp=round({2:.25,4:.5}[K]*len(r)); note(f"{n} adapted_count==round(fN)",[sum(v>0 for v in m),exp],sum(v>0 for v in m)==exp)
src=[int(x["final_M"]) for x in rd(f"{R}/phase0/self_a/gaussian_noise.csv")[:300]]; ra=[int(x["final_M"]) for x in rd(f"{R}/phase1/equiv_pairs/gaussian_noise_random_alloc.csv")]
note("random_alloc multiset==source first 300",len(ra),sorted(src)==sorted(ra))
# 3. logging completeness
r=b; ad=[x for x in r if int(x["final_M"])>0]
note("view_sops length == final_M on all adapted rows",len(ad),all(len(json.loads(x["view_sops"]))==int(x["final_M"]) for x in ad))
note("conv_in_nnz present on all adapted rows",len(ad),all(len(json.loads(x["conv_in_nnz"]))==len(json.loads(ad[0]["conv_in_nnz"])) for x in ad))
note("conv layers logged",sorted(json.loads(ad[0]["conv_in_nnz"])),True)
note("skipped rows have no view_sops",len(r)-len(ad),all(x["view_sops"]=="" for x in r if int(x["final_M"])==0))
note("10+10 logits logged",len([k for k in r[0] if k.startswith("logit_")]),len([k for k in r[0] if k.startswith("logit_")])==20)
# 4. timing records
for f in sorted(glob.glob(f"{R}/phase1/timing/*.csv")):
    t=rd(f); n=os.path.basename(f)[len("gaussian_noise_"):-4]; miss=0; gap=0.0
    for x in t:
        s=json.loads(x["stage_ms"]); need={"gate_fwd","controller"}|({"views","adapt_fwd","backward","optimizer","final_fwd","reload"} if int(x["final_M"])>0 else set())
        miss+=not need<=set(s); gap=max(gap,abs(sum(s.values())-float(x["total_time_ms"])))
        ev=json.loads(x["event_ms"]); miss+=not ({"gate_fwd"}|({"adapt_fwd","backward","optimizer","final_fwd"} if int(x["final_M"])>0 else set()))<=set(ev)
    e=json.load(open(f[:-4]+".json"))["energy_mj"]; note(f"timing {n}: rows={len(t)} missing_stage_or_event={miss} max|sum(stages)-total|={gap:.2f}ms energy_logged",e is not None and e>0,miss==0 and e)
out["_failed"]=bad; json.dump(out,open(f"{R}/phase1/phase1_checks.json","w"),indent=1,ensure_ascii=False)
for k,v in out.items():
    if k!="_failed": print("OK " if v["ok"] else "BAD",k,v["value"])
print("FAILED:",bad)
