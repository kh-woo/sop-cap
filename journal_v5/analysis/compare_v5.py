#!/usr/bin/env python3
"""Compare analysis/results_v5.json (author) with verify/verify_values_v5.json (independent verifier).
match: numbers equal after rounding to 2 decimals, or |a-b| < 0.005, or relative difference <= 1e-9; bool/str/list exact
(lists of numbers element-wise with the same numeric rule). Writes verify/compare_v5.json."""
import json, math
import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
V5 = (_SOPCAP_ROOT + "/journal_v5")
A = json.load(open(f"{V5}/analysis/results_v5.json"))["values"]
B = json.load(open(f"{V5}/verify/verify_values_v5.json"))


def num_eq(a, b):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return round(a, 2) == round(b, 2) or abs(a - b) < 0.005 or abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    return num_eq(a, b)


status, worst = {}, []
for k, a in A.items():
    if k not in B:
        status[k] = "missing"
    elif eq(a, B[k]):
        status[k] = "match"
    else:
        status[k] = "mismatch"; worst.append((k, a, B[k]))
out = dict(n_keys=len(A), n_match=sum(v == "match" for v in status.values()), n_mismatch=sum(v == "mismatch" for v in status.values()),
           n_missing=sum(v == "missing" for v in status.values()), extra_verifier_keys=sorted(set(B) - set(A)),
           status=status, mismatches=[dict(key=k, author=a, verifier=b) for k, a, b in worst], notes=[])
json.dump(out, open(f"{V5}/verify/compare_v5.json", "w"), indent=1, default=str)
print({k: out[k] for k in ("n_keys", "n_match", "n_mismatch", "n_missing")}, "extra:", len(out["extra_verifier_keys"]))
for m in out["mismatches"][:40]:
    print(m)
print("missing:", [k for k, v in status.items() if v == "missing"][:40])
