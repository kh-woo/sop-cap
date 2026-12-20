"""Recompute the runner-SPACE vs original-script numbers quoted in RULES section 3 (user-requested Phase 1 check)."""
import csv, json
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5/phase1/"); rd=lambda p:list(csv.DictReader(open(p))); o={}
for c in ("gaussian_noise","contrast"):
    a=rd(R+f"space/{c}_fixed_m32.csv"); b=rd(R+f"space_orig/{c}_repo_style.csv"); sil=lambda x:x["silent_after"]=="True"; n=len(a)
    ii=lambda x:0 if sil(x) else int(x["pred_after"])
    ns=[i for i in range(n) if not sil(a[i])]
    o[c]=dict(n=n,runner_rule_ii=100*sum(ii(x)==int(x["label"]) for x in a)/n,runner_rule_i=100*sum(not sil(x) and int(x["pred_after"])==int(x["label"]) for x in a)/n,
      original_logged=100*sum(int(y["correct_after"]) for y in b)/n,raw_pred_agree=sum(int(x["pred_after"])==int(y["pred_after"]) for x,y in zip(a,b)),
      ruleii_pred_agree=sum(ii(x)==int(y["pred_after"]) for x,y in zip(a,b)),runner_silent=n-len(ns),nonsilent_agree=sum(int(a[i]["pred_after"])==int(b[i]["pred_after"]) for i in ns),nonsilent=len(ns))
json.dump(o,open(R+"space_check.json","w"),indent=1); print(json.dumps(o,indent=0))
