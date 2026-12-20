import csv
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
R=(_SOPCAP_ROOT + "/journal_v5")
rd=lambda p:list(csv.DictReader(open(p)))
def cmp(a,b,n):
    cols=["final_M","pred_before","pred_after","entropy_after","margin_after","loss","view_sop_total"]
    return {c:sum(a[i][c]!=b[i][c] for i in range(n)) for c in cols}
a=rd(f"{R}/phase1/equiv/gaussian_noise_rank_ensemble_sop_cap_0p20.csv")
b=rd(f"{R}/phase1/always_reload/gaussian_noise_rank_ensemble_sop_cap_0p20.csv")
print("reload-after-adapt vs always-reload, mismatches (of 1000):",cmp(a,b,1000))
try:
    c=rd(f"{R}/phase1/nohooks/gaussian_noise_rank_ensemble_sop_cap_0p20.csv")
    print("hooks on vs off (300 rows):",{k:v for k,v in cmp(a,c,300).items() if k!='view_sop_total'})
except FileNotFoundError: print("nohooks not done")
