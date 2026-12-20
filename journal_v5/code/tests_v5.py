"""CPU unit tests for run_v5_r11.py policies. Run: CUDA_VISIBLE_DEVICES="" python tests_v5.py"""
import sys, importlib.util, numpy as np
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
spec = importlib.util.spec_from_file_location("v5", (_SOPCAP_ROOT + "/journal_v5/code/run_v5_r11.py"))
v5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5)
L = v5.L
# 1. g_rho at s=0.5 equals legacy rank_to_budget for every rank value on a dense grid
for r in np.arange(0, 1.0001, 0.0005):
    assert v5.g_rho(r, 0.5) == L.rank_to_budget(r), r
print("g_rho(s=0.5) == legacy g: OK (2001 ranks)")
# 2. expected cost of g_rho for uniform rank equals 15.2*(1-s)/32 and, when s>0, rho*(1+delta)
for K in (2, 4, 6, 8, 12):
    rho = K / 32; s = v5.g_rho_s(rho)
    u = np.linspace(0, 1, 400001)[:-1] + 0.5 / 400000
    m = np.vectorize(lambda r: v5.g_rho(r, s))(u).mean()
    analytic = 15.2 * (1 - s)
    target = 32 * rho * (1 + v5.DELTA) if s > 0 else 15.2
    print(f"K={K} s={s:.4f} numeric E[M]={m:.3f} analytic={analytic:.3f} target32rho(1+d)={target:.3f} NormSOP_uncapped={m/32:.4f}")
    assert abs(m - analytic) < 0.01 and (s == 0 or abs(analytic - target) < 1e-9)
# 3. cap never exceeded on synthetic proxies (prefix property)
rng = np.random.default_rng(0)
for rho in (2/32, 4/32, 6/32, 0.2, 12/32):
    cf = cs = 0.0
    for t in range(2000):
        p = rng.uniform(1e6, 3e6); base = int(rng.choice([0, 8, 16, 32]))
        cf += 32 * p
        c = L.apply_sop_budget_cap(base, p, rho, cf, cs); cs = c["cumulative_spent_sop_after"]
        assert cs <= rho * cf + 1e-3 and c["final_M"] <= base
print("cap prefix S_t <= B_t: OK (synthetic)")
# 4. gate params: M_g is the smallest of {8,16,32} with f<=0.85
exp = {2: (8, .25), 4: (8, .5), 6: (8, .75), 8: (16, .5), 12: (16, .75)}
for K, (m, f) in exp.items():
    gm, gf = v5.gate_params(K / 32); assert gm == m and abs(gf - f) < 1e-9
print("gate params OK", {k: v5.gate_params(k / 32) for k in exp})
# 5. random gate: exactly round(f*N) adapted, deterministic in (seed,corruption), different across seeds
for K in (2, 4):
    m, f = v5.gate_params(K / 32)
    a = v5.random_gate_schedule(1000, "fog", 0, m, f); b = v5.random_gate_schedule(1000, "fog", 0, m, f); c = v5.random_gate_schedule(1000, "fog", 1, m, f)
    assert a == b and a != c and sum(x > 0 for x in a) == round(f * 1000) and set(a) <= {0, m}
print("random gate schedule OK")
# 6. random allocation keeps the SOP-Cap multiset (legacy builder)
import csv, tempfile, os
rows = [dict(corruption="fog", original_sample_index=i, final_M=int(rng.choice([0, 8, 16, 32]))) for i in range(1000)]
fd, p = tempfile.mkstemp(suffix=".csv"); os.close(fd)
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
s0 = L.build_random_budget_schedule(p, 1000, "fog", 0)
assert sorted(s0) == sorted(r["final_M"] for r in rows) and s0 != [r["final_M"] for r in rows]
os.remove(p)
print("random allocation multiset OK")
print("ALL_TESTS_PASSED")
