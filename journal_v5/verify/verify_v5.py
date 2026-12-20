#!/usr/bin/env python
"""Independent verifier for the v5 pre-registered experiment.

Recomputes the numbers listed in verify/key_spec_v5.json directly from the raw
per-sample CSV logs.  Self-contained: it imports no project analysis code.  The
only project file imported is the ResNet11 model definition
(SPACE/cifar10/r11/model.py), used for a CPU forward to obtain conv input
element counts n_l (section 7.1).

Run (CPU only):
  CUDA_VISIBLE_DEVICES="" python verify/verify_v5.py

Writes verify/verify_values_v5.json ({key: value}) and
verify/verify_checks_v5.json (data consistency checks, not results).
Re-runnable: Tier 2 keys are computed once their runs are complete.
"""
import importlib.util
import json
import math
import os
import sys
import time
from collections import OrderedDict

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy import stats

T0 = time.time()

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
ROOT = (_SOPCAP_ROOT + "")
V5 = os.path.join(ROOT, "journal_v5")
RUNS = os.path.join(V5, "runs")
SALV = os.path.join(ROOT, "journal_salvage")
S4 = os.path.join(SALV, "runs_v3", "s4_3090")
OUT_DIR = os.path.join(V5, "verify")
OUT_VALUES = os.path.join(OUT_DIR, "verify_values_v5.json")
OUT_CHECKS = os.path.join(OUT_DIR, "verify_checks_v5.json")
SPEC = os.path.join(OUT_DIR, "key_spec_v5.json")

CORRS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
         "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
         "elastic_transform", "pixelate", "jpeg_compression"]
SEEDS = [0, 1, 2]
NC = len(CORRS)
TOL = 1e-9
TCRIT14 = stats.t.ppf(0.975, 14)
CONV = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0",
        "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52"]
LOGA = ["logit_a%d" % i for i in range(10)]
LOGB = ["logit_b%d" % i for i in range(10)]

V = OrderedDict()      # output values
CHECKS = OrderedDict()  # consistency notes
CHECKS["missing_or_incomplete"] = []


def note(cat, msg):
    CHECKS.setdefault(cat, []).append(msg)


def fnum(x):
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def put(key, val):
    if isinstance(val, (list, tuple)):
        val = [fnum(v) if not isinstance(v, str) else v for v in val]
    elif isinstance(val, str):
        pass
    else:
        val = fnum(val)
    V[key] = val


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _count_rows(path):
    with open(path, "rb") as fh:
        n = sum(1 for _ in fh)
    return n - 1


_V5_CACHE = {}
V5_COLS = ["sample_index", "label", "pred_before", "pred_after", "base_M", "final_M",
           "was_capped", "sop_proxy_total", "final_cost", "margin_after", "silent_after", "entropy_before",
           "view_sop_total", "view_sops", "conv_in_nnz", "total_time_ms", "stage_ms"] + LOGA + LOGB


def load_v5(kind, method, seed, corr, nrows=1000, sub=None, need_json=True):
    """v5 run (kind in r11/bntt/timing). Returns dict of arrays or None if absent/incomplete."""
    key = (kind, method, seed, corr, sub)
    if key in _V5_CACHE:
        return _V5_CACHE[key]
    if kind == "timing":
        base = os.path.join(RUNS, "timing", sub, "seed%d" % seed)
    else:
        base = os.path.join(RUNS, kind, "seed%d" % seed)
    csv = os.path.join(base, "%s_%s.csv" % (corr, method))
    js = os.path.join(base, "%s_%s.json" % (corr, method))
    res = None
    if os.path.exists(csv) and (os.path.exists(js) or not need_json):
        df = pd.read_csv(csv, usecols=lambda c: c in V5_COLS)
        if len(df) != nrows:
            note("missing_or_incomplete", "%s rows=%d (expected %d)" % (csv, len(df), nrows))
        else:
            d = {}
            for c in df.columns:
                if c in ("view_sops", "conv_in_nnz", "stage_ms"):
                    d[c] = df[c].values
                else:
                    d[c] = df[c].to_numpy()
            la = df[LOGA].to_numpy(dtype=float)
            lb = df[LOGB].to_numpy(dtype=float)
            d["silent"] = np.all(la == 0.0, axis=1)
            d["silent_b"] = np.all(lb == 0.0, axis=1)
            d["meta"] = json.load(open(js)) if os.path.exists(js) else {}
            if not np.array_equal(d["sample_index"], np.arange(nrows)):
                note("sample_index", "%s sample_index not 0..%d" % (csv, nrows - 1))
            res = d
    else:
        if os.path.exists(csv) and not os.path.exists(js):
            note("missing_or_incomplete", "%s present without .json (treated as incomplete)" % csv)
    _V5_CACHE[key] = res
    return res


def v5_correct(d, rule, pre=False):
    """Per-sample correctness. rule in i / ii / logged."""
    lab = d["label"]
    if pre:
        pred, sil = d["pred_before"], d["silent_b"]
    else:
        pred, sil = d["pred_after"], d["silent"]
    if rule == "i":
        return (pred == lab) & (~sil)
    if rule == "ii":
        return np.where(sil, 0, pred) == lab
    if rule == "logged":
        return pred == lab
    raise ValueError(rule)


_PAST_CACHE = {}


def load_past(path, nrows=1000):
    """Past / reused runs (no logits): silent = margin == 0."""
    if path in _PAST_CACHE:
        return _PAST_CACHE[path]
    res = None
    if os.path.exists(path):
        want = {"sample_index", "label", "pred_before", "pred_after", "margin_before",
                "margin_after", "correct_after", "final_M", "base_M", "sop_proxy_total",
                "final_cost", "was_capped"}
        df = pd.read_csv(path, usecols=lambda c: c in want)
        if len(df) != nrows:
            note("missing_or_incomplete", "%s rows=%d (expected %d)" % (path, len(df), nrows))
        else:
            res = {c: df[c].to_numpy() for c in df.columns}
    _PAST_CACHE[path] = res
    return res


def past_correct(d, rule, pre=False):
    lab = d["label"]
    if pre:
        pred, marg = d["pred_before"], d["margin_before"]
    else:
        pred = d["pred_after"]
        marg = d.get("margin_after")
    if marg is None:  # SPACE original logs: only pred_after -> rule (ii)
        if rule in ("ii", "logged"):
            return pred == lab
        return None
    sil = marg == 0
    if rule == "i":
        return (pred == lab) & (~sil)
    if rule == "ii":
        return np.where(sil, 0, pred) == lab
    if rule == "logged":
        if pre:
            return pred == lab
        if "correct_after" in d:
            return d["correct_after"].astype(int) == 1
        return pred == lab
    raise ValueError(rule)


# --------------------------------------------------------------------------
# Cell matrices and statistics
# --------------------------------------------------------------------------
def v5_cells(kind, method, func, seeds=SEEDS):
    """3x15 matrix of func(d) per cell, or None if any cell missing."""
    M = np.full((len(seeds), NC), np.nan)
    for i, s in enumerate(seeds):
        for j, c in enumerate(CORRS):
            d = load_v5(kind, method, s, c)
            if d is None:
                return None
            M[i, j] = func(d)
    return M


def v5_ncells(kind, method):
    n = 0
    for s in SEEDS:
        for c in CORRS:
            if load_v5(kind, method, s, c) is not None:
                n += 1
    return n


def acc_v5(kind, method, rule, pre=False):
    return v5_cells(kind, method, lambda d: 100.0 * v5_correct(d, rule, pre).mean())


def past_cells(pathfun, func, seeds=SEEDS):
    M = np.full((len(seeds), NC), np.nan)
    for i, s in enumerate(seeds):
        for j, c in enumerate(CORRS):
            d = load_past(pathfun(s, c))
            if d is None:
                return None
            M[i, j] = func(d)
    return M


def ci_stats(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    m = d.mean()
    se = d.std(ddof=1) / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    w = int(np.sum(d > TOL))
    l = int(np.sum(d < -TOL))
    t = int(n - w - l)
    return dict(mean=m, se=se, lo=m - tc * se, hi=m + tc * se, wlt=[w, l, t], n=n, d=d)


def label3(lo):
    if lo > 0:
        return "superior"
    if lo >= -0.5:
        return "non-inferior"
    return "not shown"


def p_two(st):
    if st["se"] == 0:
        return 0.0 if st["mean"] != 0 else 1.0
    tval = st["mean"] / st["se"]
    return 2.0 * stats.t.sf(abs(tval), st["n"] - 1)


def p_one(st, delta0):
    """one-sided p for H0: mean <= delta0."""
    if st["se"] == 0:
        return 0.0 if st["mean"] > delta0 else 1.0
    tval = (st["mean"] - delta0) / st["se"]
    return stats.t.sf(tval, st["n"] - 1)


def holm2(p1, p2):
    ps = [p1, p2]
    order = np.argsort(ps)
    adj = [None, None]
    a1 = min(1.0, 2.0 * ps[order[0]])
    a2 = min(1.0, max(a1, ps[order[1]]))
    adj[order[0]] = a1
    adj[order[1]] = a2
    return adj


def paired(A, B):
    """A, B: seeds x 15 matrices -> stats over 15 per-corruption seed-mean differences."""
    if A is None or B is None:
        return None
    return ci_stats(A.mean(axis=0) - B.mean(axis=0))


def put_pair(prefix, st, label=False, p2=False):
    if st is None:
        return
    put(prefix + ".mean", st["mean"])
    put(prefix + ".se", st["se"])
    put(prefix + ".lo", st["lo"])
    put(prefix + ".hi", st["hi"])
    put(prefix + ".wlt", st["wlt"])
    if p2:
        put(prefix + ".p2", p_two(st))
    if label:
        put(prefix + ".label", label3(st["lo"]))


def seed_sd(M):
    return np.std(M.mean(axis=1), ddof=1)


# per-run quantities
def normsop(d, col="final_M"):
    p = d["sop_proxy_total"].astype(float)
    return float(np.sum(d[col].astype(float) * p) / np.sum(32.0 * p))


def avgM(d):
    return float(d["final_M"].mean())


def pctM(d, m):
    return 100.0 * float(np.mean(d["final_M"] == m))


def pct_adapt(d):
    return 100.0 * float(np.mean(d["final_M"] > 0))


def pct_capped(d):
    return 100.0 * float(np.mean(d["was_capped"].astype(bool)))


# --------------------------------------------------------------------------
# reuse / silent definition
# --------------------------------------------------------------------------
def do_reuse():
    p = os.path.join(RUNS, "reuse45.json")
    r = json.load(open(p))
    put("reuse.all_identical", bool(r["all_identical"]))
    put("reuse.streams", len(r["streams"]))
    put("reuse.mismatch_rows", sum(int(s["final_M_mismatch"]) + int(s["pred_after_mismatch"])
                                   for s in r["streams"]))


def do_silent_def():
    rows = 0
    mm_margin = 0
    mm_col = 0
    for kind in ("r11", "bntt"):
        for s in SEEDS:
            base = os.path.join(RUNS, kind, "seed%d" % s)
            for fn in sorted(os.listdir(base)):
                if not fn.endswith(".csv"):
                    continue
                if not os.path.exists(os.path.join(base, fn[:-4] + ".json")):
                    continue
                df = pd.read_csv(os.path.join(base, fn), usecols=LOGA + ["margin_after", "silent_after"])
                sil = np.all(df[LOGA].to_numpy(dtype=float) == 0.0, axis=1)
                rows += len(df)
                mm_margin += int(np.sum(sil != (df["margin_after"].to_numpy() == 0)))
                sa = df["silent_after"]
                if sa.dtype != bool:
                    sa = sa.astype(str).str.lower().isin(["true", "1"])
                mm_col += int(np.sum(sil != sa.to_numpy()))
    put("silent_def.rows", rows)
    put("silent_def.mismatch_margin", mm_margin)
    put("silent_def.mismatch_column", mm_col)
    # extra (not in spec): same check including the 240 timing runs
    for rep in ("rep1", "rep2"):
        base = os.path.join(RUNS, "timing", rep, "seed0")
        for fn in sorted(os.listdir(base)):
            if not fn.endswith(".csv") or not os.path.exists(os.path.join(base, fn[:-4] + ".json")):
                continue
            df = pd.read_csv(os.path.join(base, fn), usecols=LOGA + ["margin_after", "silent_after"])
            sil = np.all(df[LOGA].to_numpy(dtype=float) == 0.0, axis=1)
            rows += len(df)
            mm_margin += int(np.sum(sil != (df["margin_after"].to_numpy() == 0)))
            sa = df["silent_after"]
            if sa.dtype != bool:
                sa = sa.astype(str).str.lower().isin(["true", "1"])
            mm_col += int(np.sum(sil != sa.to_numpy()))
    put("silent_def.incl_timing.rows", rows)
    put("silent_def.incl_timing.mismatch_margin", mm_margin)
    put("silent_def.incl_timing.mismatch_column", mm_col)


# --------------------------------------------------------------------------
# Accuracy tables (T1 / H3)
# --------------------------------------------------------------------------
def table_block(prefix, kind, method, minmax=True):
    if v5_ncells(kind, method) != 45:
        return False
    for rule in ("i", "ii", "logged"):
        A = acc_v5(kind, method, rule)
        put("%s.acc_%s" % (prefix, rule), A.mean())
        put("%s.sd_%s" % (prefix, rule), seed_sd(A))
    ns = v5_cells(kind, method, normsop)
    put(prefix + ".normsop", ns.mean())
    if minmax:
        put(prefix + ".normsop_min", ns.min())
        put(prefix + ".normsop_max", ns.max())
    put(prefix + ".avg_M", v5_cells(kind, method, avgM).mean())
    put(prefix + ".m0_pct", v5_cells(kind, method, lambda d: pctM(d, 0)).mean())
    return True


SC = "rank_ensemble_sop_cap_0p20"


def do_T1():
    for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32"]:
        table_block("T1." + m, "r11", m, minmax=True)


def do_T2():
    xs = v5_cells("r11", SC, normsop).mean()
    w = (32.0 * xs - 6.0) / 2.0
    put("T2.xstar", xs)
    put("T2.curve_w8", w)
    pairs = {"space_minus_noadapt": ("fixed_m32", "no_adapt"),
             "sopcap_minus_noadapt": (SC, "no_adapt"),
             "sopcap_minus_space": (SC, "fixed_m32"),
             "sopcap_minus_random": (SC, "random_alloc"),
             "sopcap_minus_m6": (SC, "fixed_m6"),
             "sopcap_minus_curve": (SC, "curve"),
             "sopcap_minus_m8": (SC, "fixed_m8"),
             "m6_minus_space": ("fixed_m6", "fixed_m32")}
    for rule in ("i", "ii"):
        def get(m):
            if m == "curve":
                return (1 - w) * acc_v5("r11", "fixed_m6", rule) + w * acc_v5("r11", "fixed_m8", rule)
            return acc_v5("r11", m, rule)
        for name, (a, b) in pairs.items():
            put_pair("T2.%s.%s" % (name, rule), paired(get(a), get(b)))


def s4_path(sub, meth):
    return lambda s, c: os.path.join(S4, sub, "seed%d" % s, "sample_logs", "%s_%s.csv" % (c, meth))


S4_SC = s4_path("r11_sopcap020", "rank_ensemble_sop_cap_0p20")


def do_T3():
    v5cmp = {"gate_a": "gate_low_entropy_m8", "gate_b": "gate_high_entropy_m8",
             "m6": "fixed_m6", "random": "random_alloc"}
    for name, m in v5cmp.items():
        for rule in ("i", "ii"):
            put_pair("T3.%s.%s" % (name, rule), paired(acc_v5("r11", SC, rule), acc_v5("r11", m, rule)))
        ns = v5_cells("r11", m, normsop)
        put("T3.%s.normsop" % name, ns.mean())
        put("T3.%s.normsop_max" % name, ns.max())
    s4cmp = {"viewcap": s4_path("r11_d3_viewcap", "rank_ensemble_view_cap_0p20"),
             "q50": s4_path("r11_b16", "online_q50_rank_ensemble"),
             "sc30": s4_path("r11_b16", "rank_ensemble_sop_cap_0p30")}
    for name, pf in s4cmp.items():
        for rule in ("i", "ii"):
            A = past_cells(S4_SC, lambda d: 100.0 * past_correct(d, rule).mean())
            B = past_cells(pf, lambda d: 100.0 * past_correct(d, rule).mean())
            put_pair("T3.%s.%s" % (name, rule), paired(A, B))
        ns = past_cells(pf, normsop)
        if ns is not None:
            put("T3.%s.normsop" % name, ns.mean())
            put("T3.%s.normsop_max" % name, ns.max())
    thr = {"thr_a": s4_path("r11_d1_a", "rank_ensemble_sop_cap_0p20"),
           "thr_b": s4_path("r11_d1_b", "rank_ensemble_sop_cap_0p20")}
    for name, pf in thr.items():
        for rule in ("i", "ii"):
            A = past_cells(S4_SC, lambda d: 100.0 * past_correct(d, rule).mean(), seeds=[0])
            B = past_cells(pf, lambda d: 100.0 * past_correct(d, rule).mean(), seeds=[0])
            put_pair("T3.%s.%s" % (name, rule), paired(A, B))
        ns = past_cells(pf, normsop, seeds=[0])
        if ns is not None:
            put("T3.%s.normsop" % name, ns.mean())
    ns = past_cells(S4_SC, normsop)
    put("T3.s4_sopcap.normsop", ns.mean())


# --------------------------------------------------------------------------
# H1
# --------------------------------------------------------------------------
def do_H1():
    rhos = [2, 4, 6, 8, 12]
    p2s = {"i": {}, "ii": {}}
    vsrg = {"i": {}, "ii": {}}
    gmr = {"i": {}, "ii": {}}
    vsf = {"i": {}, "ii": {}}
    for K in rhos:
        sm = "sopcap_g_rho%d" % K
        fm = "fixed_m%d" % K
        if v5_ncells("r11", sm) == 45 and v5_ncells("r11", fm) == 45:
            for rule in ("i", "ii"):
                st = paired(acc_v5("r11", sm, rule), acc_v5("r11", fm, rule))
                put_pair("H1.rho%d.vs_fixed.%s" % (K, rule), st, label=True, p2=True)
                p2s[rule][K] = p_two(st)
                vsf[rule][K] = st
            put("H1.rho%d.normsop" % K, v5_cells("r11", sm, normsop).mean())
            put("H1.rho%d.uncapped_normsop" % K, v5_cells("r11", sm, lambda d: normsop(d, "base_M")).mean())
            put("H1.rho%d.capped_pct" % K, v5_cells("r11", sm, pct_capped).mean())
            put("H1.rho%d.avg_M" % K, v5_cells("r11", sm, avgM).mean())
            for m in (0, 8, 16, 32):
                put("H1.rho%d.mdist%d" % (K, m), v5_cells("r11", sm, lambda d: pctM(d, m)).mean())
            for rule in ("i", "ii"):
                put("H1.rho%d.acc_%s" % (K, rule), acc_v5("r11", sm, rule).mean())
                put("H1.fixed%d.acc_%s" % (K, rule), acc_v5("r11", fm, rule).mean())
        # gates
        gb, rg = "gate_b_rho%d" % K, "random_gate_rho%d" % K
        ngb, nrg = v5_ncells("r11", gb), v5_ncells("r11", rg)
        if K >= 6:
            put("H1.rho%d.gate_b.n_cells" % K, ngb)
            put("H1.rho%d.random_gate.n_cells" % K, nrg)
        for gname, gm, ng in (("gate_b", gb, ngb), ("random_gate", rg, nrg)):
            if ng != 45:
                continue
            put("H1.rho%d.%s.normsop" % (K, gname), v5_cells("r11", gm, normsop).mean())
            put("H1.rho%d.%s.adapt_pct" % (K, gname), v5_cells("r11", gm, pct_adapt).mean())
            for rule in ("i", "ii"):
                put("H1.rho%d.%s.acc_%s" % (K, gname, rule), acc_v5("r11", gm, rule).mean())
                if v5_ncells("r11", sm) == 45:
                    st = paired(acc_v5("r11", sm, rule), acc_v5("r11", gm, rule))
                    put_pair("H1.rho%d.vs_%s.%s" % (K, gname, rule), st, label=True)
                    if gname == "random_gate":
                        vsrg[rule][K] = st
        if ngb == 45 and nrg == 45:
            for rule in ("i", "ii"):
                st = paired(acc_v5("r11", gb, rule), acc_v5("r11", rg, rule))
                put_pair("H1.rho%d.gateb_minus_random.%s" % (K, rule), st)
                gmr[rule][K] = st
    # primary (Holm over rho=2,4)
    for rule in ("i", "ii"):
        if 2 in p2s[rule] and 4 in p2s[rule]:
            adj = holm2(p2s[rule][2], p2s[rule][4])
            for K, a in zip((2, 4), adj):
                put("H1.primary.rho%d.%s.p_holm" % (K, rule), a)
                sup = (a < 0.05) and (vsf[rule][K]["mean"] > 0)
                put("H1.primary.rho%d.%s.verdict" % (K, rule), "superior" if sup else "not shown")
                if K in vsrg[rule]:
                    st = vsrg[rule][K]
                    contains0 = (st["lo"] <= 0.0 <= st["hi"])
                    put("H1.record.rho%d.%s.view_concentration" % (K, rule), bool(sup and contains0))
                if K in gmr[rule]:
                    put("H1.record.rho%d.%s.rank_effect" % (K, rule), bool(gmr[rule][K]["lo"] > 0))


# --------------------------------------------------------------------------
# Timing (H2, TIME, TIME_R, ENERGY)
# --------------------------------------------------------------------------
STAGES = ["gate_fwd", "controller", "reload", "views", "adapt_fwd", "backward", "optimizer", "final_fwd"]
TMETHODS = [SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "no_adapt", "gate_b_wc", "random_gate_wc"]
_TIM = {}


def timing_run(method, rep, corr):
    k = (method, rep, corr)
    if k in _TIM:
        return _TIM[k]
    d = load_v5("timing", method, 0, corr, nrows=300, sub="rep%d" % rep)
    if d is None:
        _TIM[k] = None
        return None
    st = {s: np.zeros(300) for s in STAGES}
    other = set()
    for i, x in enumerate(d["stage_ms"]):
        if isinstance(x, str) and x:
            dd = json.loads(x)
            for kk, vv in dd.items():
                if kk in st:
                    st[kk][i] = float(vv)
                else:
                    other.add(kk)
    if other:
        note("timing_stage_keys", "%s rep%d %s: unexpected stage keys %s" % (method, rep, corr, sorted(other)))
    tot = d["total_time_ms"].astype(float)
    r = dict(total=tot, adapt=tot - st["gate_fwd"], stages=st, energy=float(d["meta"]["energy_mj"]))
    _TIM[k] = r
    return r


def timing_percorr(method, f):
    """per-corruption value: mean over 2 reps of f(run)."""
    out = np.zeros(NC)
    for j, c in enumerate(CORRS):
        vals = []
        for rep in (1, 2):
            r = timing_run(method, rep, c)
            if r is None:
                return None
            vals.append(f(r, rep, c))
        out[j] = np.mean(vals)
    return out


def energy_per_sample(method):
    def f(r, rep, c):
        na = timing_run("no_adapt", rep, c)
        return (r["energy"] - na["energy"]) / 300.0
    return timing_percorr(method, f)


def do_timing():
    T = {}
    for m in TMETHODS:
        a = timing_percorr(m, lambda r, rep, c: r["adapt"].mean())
        if a is None:
            continue
        tt = timing_percorr(m, lambda r, rep, c: r["total"].mean())
        T[m] = dict(adapt=a, total=tt)
        put("TIME.%s.adapt_ms" % m, a.mean())
        put("TIME.%s.total_ms" % m, tt.mean())
        pool_t = np.concatenate([timing_run(m, rep, c)["total"] for c in CORRS for rep in (1, 2)])
        pool_a = np.concatenate([timing_run(m, rep, c)["adapt"] for c in CORRS for rep in (1, 2)])
        for q in (50, 95, 99):
            put("TIME.%s.total_p%d" % (m, q), np.percentile(pool_t, q))
            put("TIME.%s.adapt_p%d" % (m, q), np.percentile(pool_a, q))
        for s in STAGES:
            put("TIME.%s.stage.%s" % (m, s), timing_percorr(m, lambda r, rep, c: r["stages"][s].mean()).mean())
        e = energy_per_sample(m)
        T[m]["energy"] = e
        put("ENERGY.%s.mj" % m, e.mean())
    # (R) accuracy-run wall clock
    R = {}
    for m in [SC, "gate_b_wc", "random_gate_wc", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8"]:
        def f(d, m=m):
            s, c = int(d["meta"]["seed"]), d["meta"]["corruption"]
            na = load_v5("r11", "no_adapt", s, c)
            return float(np.mean(d["total_time_ms"].astype(float) - na["total_time_ms"].astype(float).mean()))
        M = v5_cells("r11", m, f)
        if M is not None:
            R[m] = M.mean()
            put("TIME_R.%s.adapt_ms" % m, R[m])
    return T, R


def do_H2(T, R):
    A = {rule: acc_v5("r11", SC, rule) for rule in ("i", "ii")}
    cfg = {"random": ("random_gate_wc", 0.0), "gateb": ("gate_b_wc", -0.5)}
    p1s = {"i": {}, "ii": {}}
    for name, (m, d0) in cfg.items():
        if v5_ncells("r11", m) != 45:
            continue
        for rule in ("i", "ii"):
            st = paired(A[rule], acc_v5("r11", m, rule))
            put_pair("H2.%s.%s" % (name, rule), st)
            p1 = p_one(st, d0)
            put("H2.%s.%s.p1" % (name, rule), p1)
            p1s[rule][name] = p1
            put("H2.%s.acc_%s" % (m, rule), acc_v5("r11", m, rule).mean())
        put("H2.%s.normsop" % m, v5_cells("r11", m, normsop).mean())
        put("H2.%s.adapt_pct" % m, v5_cells("r11", m, pct_adapt).mean())
    for rule in ("i", "ii"):
        if "random" in p1s[rule] and "gateb" in p1s[rule]:
            adj = holm2(p1s[rule]["random"], p1s[rule]["gateb"])
            for name, a in zip(("random", "gateb"), adj):
                put("H2.%s.%s.p_holm" % (name, rule), a)
                put("H2.%s.%s.holds" % (name, rule), bool(a < 0.025))
    for name, (m, _) in cfg.items():
        rt = rr = None
        if m in T and SC in T:
            rt = T[m]["adapt"].mean() / T[SC]["adapt"].mean() - 1.0
            put("H2.%s.mismatch_T" % name, rt)
        if m in R and SC in R:
            rr = R[m] / R[SC] - 1.0
            put("H2.%s.mismatch_R" % name, rr)
        if rt is not None and rr is not None:
            put("H2.%s.cost_mismatch" % name, bool(abs(rt) > 0.10 or abs(rr) > 0.10))


# --------------------------------------------------------------------------
# Auxiliary curves (5.3)
# --------------------------------------------------------------------------
def curve_eval(xs, ys, x, mode):
    o = np.argsort(xs, kind="stable")
    xs, ys = np.asarray(xs, float)[o], np.asarray(ys, float)[o]
    out = bool(x < xs[0] or x > xs[-1])
    if not out:
        return float(np.interp(x, xs, ys)), out
    if mode == "clip":
        return float(ys[0] if x < xs[0] else ys[-1]), out
    if x < xs[0]:
        x0, x1, y0, y1 = xs[0], xs[1], ys[0], ys[1]
    else:
        x0, x1, y0, y1 = xs[-2], xs[-1], ys[-2], ys[-1]
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0)), out


def curve_eval_morder(xs, ys, x, mode):
    """Alternative reading: polyline in M order (No Adapt, M2, M4, M6, M8) without re-sorting by x.
    In range [min, max]: first segment (in M order) whose x-interval contains x.
    Below/above: extrapolate with the first two / last two points in M order, or clip to the
    first (M2 or No Adapt) / last (M8) point."""
    xs, ys = list(map(float, xs)), list(map(float, ys))
    lo_, hi_ = min(xs), max(xs)
    out = bool(x < lo_ or x > hi_)
    if not out:
        for k in range(len(xs) - 1):
            a, b = xs[k], xs[k + 1]
            if min(a, b) <= x <= max(a, b):
                if b == a:
                    return ys[k], out
                return ys[k] + (ys[k + 1] - ys[k]) * (x - a) / (b - a), out
    if mode == "clip":
        return (ys[0] if x < lo_ else ys[-1]), out
    if x < lo_:
        x0, x1, y0, y1 = xs[0], xs[1], ys[0], ys[1]
    else:
        x0, x1, y0, y1 = xs[-2], xs[-1], ys[-2], ys[-1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0), out


def aux_curve(prefix, xS, xF, accS, accF, accNA, with_na=True, mode="extrap", morder=False):
    """xS: SOP-Cap x per corruption; xF: dict M->x per corruption; acc*: per-corruption seed-mean acc."""
    diffs = np.zeros(NC)
    nout = 0
    for j in range(NC):
        xs = [xF[M][j] for M in (2, 4, 6, 8)]
        ys = [accF[M][j] for M in (2, 4, 6, 8)]
        if with_na:
            xs = [0.0] + xs
            ys = [accNA[j]] + ys
        if morder:
            y, out = curve_eval_morder(xs, ys, xS[j], mode)
        else:
            y, out = curve_eval(xs, ys, xS[j], mode)
        nout += int(out)
        diffs[j] = accS[j] - y
    st = ci_stats(diffs)
    put(prefix + ".mean", st["mean"])
    put(prefix + ".lo", st["lo"])
    put(prefix + ".hi", st["hi"])
    put(prefix + ".n_out", nout)


def analytic_cost(d, C_bwd, P):
    M = d["final_M"].astype(float)
    vs = np.nan_to_num(d["view_sop_total"].astype(float), nan=0.0)
    return vs + M * C_bwd + (M > 0) * (4.0 * P + d["sop_proxy_total"].astype(float))


def do_AUX(T):
    ac = json.load(open(os.path.join(V5, "analytic_cost.json")))
    C_bwd, P = float(ac["C_bwd_per_view"]), float(ac["P"])
    accS = acc_v5("r11", SC, "i").mean(axis=0)
    accNA = acc_v5("r11", "no_adapt", "i").mean(axis=0)
    accF = {M: acc_v5("r11", "fixed_m%d" % M, "i").mean(axis=0) for M in (2, 4, 6, 8)}
    # analytic cost
    xA = {}
    for m in ["fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", SC]:
        per = v5_cells("r11", m, lambda d: analytic_cost(d, C_bwd, P).mean())
        if per is None:
            continue
        put("ANALYTIC.%s.cost" % m, per.mean())  # equal-size cells -> mean over all samples
        xA[m] = per.mean(axis=0)
    if all(m in T for m in [SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8"]):
        xF = {M: T["fixed_m%d" % M]["adapt"] for M in (2, 4, 6, 8)}
        aux_curve("AUX.wc", T[SC]["adapt"], xF, accS, accF, accNA, True, "extrap")
        aux_curve("AUX.wc_S1", T[SC]["adapt"], xF, accS, accF, accNA, False, "extrap")
        aux_curve("AUX.wc_S2", T[SC]["adapt"], xF, accS, accF, accNA, False, "clip")
        aux_curve("AUX.wc_total", T[SC]["total"], xF, accS, accF, accNA, True, "extrap")
        # extra (not in spec): M-order polyline reading, see VERIFY_NOTES_v5.md
        aux_curve("AUX.wc_Morder", T[SC]["adapt"], xF, accS, accF, accNA, True, "extrap", morder=True)
        aux_curve("AUX.wc_S1_Morder", T[SC]["adapt"], xF, accS, accF, accNA, False, "extrap", morder=True)
        aux_curve("AUX.wc_S2_Morder", T[SC]["adapt"], xF, accS, accF, accNA, False, "clip", morder=True)
        aux_curve("AUX.wc_total_Morder", T[SC]["total"], xF, accS, accF, accNA, True, "extrap", morder=True)
        # monotonicity note for S2 endpoint interpretation
        nonmono = [CORRS[j] for j in range(NC)
                   if not all(xF[a][j] < xF[b][j] for a, b in ((2, 4), (4, 6), (6, 8)))]
        CHECKS["timing_t_order_nonmonotone_in_M"] = nonmono
        # spec key: corruptions whose t is not non-decreasing in M (2,4,6,8)
        put("AUX.t_nonmonotone_corruptions",
            int(sum(1 for j in range(NC)
                    if not all(xF[a][j] <= xF[b][j] for a, b in ((2, 4), (4, 6), (6, 8))))))
        xE = {M: T["fixed_m%d" % M]["energy"] for M in (2, 4, 6, 8)}
        aux_curve("AUX.energy", T[SC]["energy"], xE, accS, accF, accNA, True, "extrap")
        nonmonoE = [CORRS[j] for j in range(NC)
                    if not all(xE[a][j] < xE[b][j] for a, b in ((2, 4), (4, 6), (6, 8)))]
        CHECKS["energy_x_order_nonmonotone_in_M"] = nonmonoE
    if all(m in xA for m in [SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8"]):
        aux_curve("AUX.analytic", xA[SC], {M: xA["fixed_m%d" % M] for M in (2, 4, 6, 8)},
                  accS, accF, accNA, True, "extrap")


# --------------------------------------------------------------------------
# H3 (BNTT)
# --------------------------------------------------------------------------
BSC = "sopcap_020"


def do_H3():
    for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b", "random_alloc", BSC, "fixed_m32"]:
        table_block("H3." + m, "bntt", m, minmax=False)
    cmp = {"m6": "fixed_m6", "m8": "fixed_m8", "m2": "fixed_m2", "m4": "fixed_m4", "space": "fixed_m32",
           "random": "random_alloc", "gateb": "gate_b", "noadapt": "no_adapt"}
    for name, m in cmp.items():
        for rule in ("i", "ii"):
            st = paired(acc_v5("bntt", BSC, rule), acc_v5("bntt", m, rule))
            if st is None:
                continue
            put_pair("H3.sopcap_minus_%s.%s" % (name, rule), st, label=True)
            if name == "m6":
                put("H3.primary.m6.%s.verdict" % rule, "superior" if st["lo"] > 0 else "not shown")
            if name == "m8":
                put("H3.primary.m8.%s.verdict" % rule, "non-inferior" if st["lo"] >= -0.5 else "not shown")


# --------------------------------------------------------------------------
# SPACE equivalence and transitions
# --------------------------------------------------------------------------
def do_SPACEQ():
    diffs = np.zeros(NC)
    for j, c in enumerate(CORRS):
        d = load_v5("r11", "fixed_m32", 0, c)
        o = load_past(os.path.join(RUNS, "space_orig", "seed0", "%s.csv" % c))
        if d is None or o is None:
            return
        if not np.array_equal(o["label"], d["label"]):
            note("label_mismatch", "space_orig %s label differs from runner" % c)
        pr = np.where(d["silent"], 0, d["pred_after"])
        diffs[j] = 100.0 * (np.mean(pr == d["label"]) - np.mean(o["pred_after"] == o["label"]))
        put("SPACEQ.%s" % c, diffs[j])
        put("SPACEQ.agree.%s" % c, int(np.sum(pr == o["pred_after"])))
    st = ci_stats(diffs)
    put("SPACEQ.mean", st["mean"])
    put("SPACEQ.se", st["se"])
    put("SPACEQ.lo", st["lo"])
    put("SPACEQ.hi", st["hi"])
    put("SPACEQ.wlt", st["wlt"])


def do_TRANS():
    for m in ["fixed_m32", SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc"]:
        if v5_ncells("r11", m) != 45:
            continue
        for rule in ("i", "ii"):
            cnt = dict(CC=0, CW=0, WC=0, WW=0)
            adapted = 0
            for s in SEEDS:
                for c in CORRS:
                    d = load_v5("r11", m, s, c)
                    b = v5_correct(d, rule, pre=True)
                    a = v5_correct(d, rule, pre=False)
                    cnt["CC"] += int(np.sum(b & a))
                    cnt["CW"] += int(np.sum(b & ~a))
                    cnt["WC"] += int(np.sum(~b & a))
                    cnt["WW"] += int(np.sum(~b & ~a))
                    adapted += int(np.sum(d["final_M"] > 0))
            p = "TRANS.%s.%s" % (m, rule)
            for k in ("CC", "CW", "WC", "WW"):
                put("%s.%s" % (p, k), cnt[k])
            put(p + ".adapted", adapted)
            net = cnt["WC"] - cnt["CW"]
            put(p + ".net", net)
            put(p + ".net_per_1k", 1000.0 * net / adapted if adapted else None)
            put(p + ".cw_share", 100.0 * cnt["CW"] / (cnt["CW"] + cnt["WC"]) if (cnt["CW"] + cnt["WC"]) else None)


# --------------------------------------------------------------------------
# Cross-GPU
# --------------------------------------------------------------------------
P4090 = os.path.join(ROOT, "SPACE", "cifar10", "r11", "experiment_logs",
                     "full15_budget_overadaptation_1k_seed012")


def p4090(meth):
    if meth in ("fixed_m6",):
        return lambda s, c: os.path.join(SALV, "runs_m6_random", "seed%d" % s, "sample_logs", "%s_fixed_m6.csv" % c)
    if meth == "random_alloc":
        return lambda s, c: os.path.join(SALV, "runs_m6_random", "seed%d" % s, "sample_logs",
                                         "%s_random_budget_sopcap020_matched.csv" % c)
    if meth.startswith("gate_"):
        return lambda s, c: os.path.join(SALV, "runs_v3", "gate", "seed%d" % s, "sample_logs", "%s_%s.csv" % (c, meth))
    if meth == "fixed_m32":
        return lambda s, c: os.path.join(P4090, "seed%d" % s, "sample_logs", "%s_repo_style_space.csv" % c)
    if meth == "no_adapt":
        return lambda s, c: os.path.join(P4090, "seed%d" % s, "sample_logs", "%s_fixed_m8.csv" % c)
    return lambda s, c: os.path.join(P4090, "seed%d" % s, "sample_logs", "%s_%s.csv" % (c, meth))


def do_XGPU():
    meths = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc",
             "gate_low_entropy_m8", "gate_high_entropy_m8", SC, "fixed_m32"]
    for m in meths:
        rules = ("ii",) if m == "fixed_m32" else ("i", "ii")
        pre = (m == "no_adapt")
        for rule in rules:
            A = acc_v5("r11", m, rule)
            B = past_cells(p4090(m), lambda d: 100.0 * past_correct(d, rule, pre=pre).mean())
            if A is None or B is None:
                continue
            st = paired(A, B)
            p = "XGPU.4090.%s.%s" % (m, rule)
            put(p + ".mean", st["mean"])
            put(p + ".lo", st["lo"])
            put(p + ".hi", st["hi"])
            put(p + ".maxabs", np.max(np.abs(A - B)))
    for rule in ("i", "ii"):
        A = acc_v5("r11", SC, rule)
        B = past_cells(S4_SC, lambda d: 100.0 * past_correct(d, rule).mean())
        put("XGPU.s4.%s.%s.mean" % (SC, rule), np.mean(A - B))
        put("XGPU.s4.%s.%s.maxabs" % (SC, rule), np.max(np.abs(A - B)))
    names = {BSC: "rank_ensemble_sop_cap_0p20", "no_adapt": "repo_style_no_adapt", "fixed_m4": "fixed_m4",
             "fixed_m6": "fixed_m6", "fixed_m8": "fixed_m8", "fixed_m32": "repo_style_space"}
    for tag, base in (("bntt_4090", os.path.join(SALV, "runs_v3", "bntt")),
                      ("bntt_s4", os.path.join(S4, "bntt"))):
        for m, pn in names.items():
            diffs = {"i": [], "ii": []}
            for s in SEEDS:
                for c in CORRS:
                    pth = os.path.join(base, "seed%d" % s, "sample_logs", "%s_%s.csv" % (c, pn))
                    if not os.path.exists(pth):
                        continue
                    pd_ = load_past(pth)
                    d = load_v5("bntt", m, s, c)
                    if pd_ is None or d is None:
                        continue
                    if not np.array_equal(pd_["label"], d["label"]):
                        note("label_mismatch", "%s label differs from v5 bntt %s s%d %s" % (pth, m, s, c))
                    for rule in ("i", "ii"):
                        diffs[rule].append(100.0 * (v5_correct(d, rule).mean() - past_correct(pd_, rule).mean()))
            n = len(diffs["i"])
            put("XGPU.%s.%s.n" % (tag, m), n)
            if n:
                for rule in ("i", "ii"):
                    put("XGPU.%s.%s.%s.mean" % (tag, m, rule), np.mean(diffs[rule]))
                    put("XGPU.%s.%s.%s.maxabs" % (tag, m, rule), np.max(np.abs(diffs[rule])))


# --------------------------------------------------------------------------
# View SOP, backward conversion, cap, per-corruption
# --------------------------------------------------------------------------
def do_VSOP():
    for m in ["fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC]:
        num = den = 0.0
        runs = []
        numM = {8: 0.0, 16: 0.0, 32: 0.0}
        denM = {8: 0.0, 16: 0.0, 32: 0.0}
        for s in SEEDS:
            for c in CORRS:
                d = load_v5("r11", m, s, c)
                if d is None:
                    break
                ad = d["final_M"] > 0
                vs = d["view_sop_total"].astype(float)[ad]
                px = (d["final_M"].astype(float) * d["sop_proxy_total"].astype(float))[ad]
                if np.any(np.isnan(vs)):
                    note("view_sop", "%s s%d %s: NaN view_sop_total on adapted rows" % (m, s, c))
                num += np.nansum(vs)
                den += px.sum()
                runs.append(np.nansum(vs) / px.sum())
                if m == SC:
                    for M in (8, 16, 32):
                        sel = d["final_M"] == M
                        numM[M] += np.nansum(d["view_sop_total"].astype(float)[sel])
                        denM[M] += np.sum(M * d["sop_proxy_total"].astype(float)[sel])
        if len(runs) != 45:
            continue
        put("VSOP.%s.ratio" % m, num / den)
        put("VSOP.%s.run_min" % m, min(runs))
        put("VSOP.%s.run_max" % m, max(runs))
        if m == SC:
            for M in (8, 16, 32):
                put("VSOP.sopcap_M%d.ratio" % M, numM[M] / denM[M])


def conv_input_sizes():
    spec = importlib.util.spec_from_file_location(
        "r11model_verify", os.path.join(ROOT, "SPACE", "cifar10", "r11", "model.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(ROOT, "SPACE", "cifar10", "r11"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    import torch
    net = mod.ResNet11().eval()
    mods = dict(net.named_modules())
    n = {}
    hs = []
    for name in CONV:
        hs.append(mods[name].register_forward_hook(
            lambda m_, inp, out, name=name: n.__setitem__(name, int(inp[0][0].numel()))))
    with torch.no_grad():
        net(torch.zeros(1, 3, 32, 32))
    for h in hs:
        h.remove()
    return n


BWD_SUMS = {}


def do_BWD():
    ac = json.load(open(os.path.join(V5, "analytic_cost.json")))
    T = int(ac["T"])
    MAC = {l: float(ac["per_layer_forward_mac"][l]) for l in CONV}
    kappa = {l: (1.0 if l == "cnn11" else 2.0) for l in CONV}
    B = T * sum(kappa[l] * MAC[l] for l in CONV)
    put("BWD.B_dense", B)
    if abs(B - float(ac["C_bwd_per_view"])) > 0.5:
        note("analytic", "B_dense %.0f != C_bwd_per_view %s" % (B, ac["C_bwd_per_view"]))
    n = conv_input_sizes()
    for l in CONV:
        put("BWD.n.%s" % l, n[l])
    res = {}
    percorr_sc = {}
    for m in ["fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC]:
        nnz = {l: 0.0 for l in CONV}
        sumM = 0.0
        sumVS = 0.0
        nsamp = 0
        ok = True
        pc = {c: [0.0, 0.0] for c in CORRS}  # Bsop sum, VS sum
        for s in SEEDS:
            for c in CORRS:
                d = load_v5("r11", m, s, c)
                if d is None:
                    ok = False
                    break
                nsamp += len(d["final_M"])
                ad = np.where(d["final_M"] > 0)[0]
                sumM += float(d["final_M"][ad].sum())
                vs_run = float(np.nansum(d["view_sop_total"].astype(float)[ad]))
                sumVS += vs_run
                bs_run = 0.0
                for i in ad:
                    x = d["conv_in_nnz"][i]
                    if not isinstance(x, str) or not x:
                        note("conv_in_nnz", "%s s%d %s row %d: empty conv_in_nnz with final_M>0" % (m, s, c, i))
                        continue
                    dd = json.loads(x)
                    for l in CONV:
                        v = float(dd.get(l, 0.0))
                        nnz[l] += v
                        bs_run += kappa[l] * MAC[l] * v / n[l]
                pc[c][0] += bs_run
                pc[c][1] += vs_run
                # view_sops consistency (spot check)
                if s == 0 and c == CORRS[0]:
                    bad = 0
                    for i in ad:
                        lst = json.loads(d["view_sops"][i])
                        if len(lst) != d["final_M"][i] or abs(sum(lst) - d["view_sop_total"][i]) > 1e-6 * max(1.0, d["view_sop_total"][i]):
                            bad += 1
                    if bad:
                        note("view_sops", "%s s0 %s: %d rows where len/sum(view_sops) != final_M/view_sop_total" % (m, c, bad))
            if not ok:
                break
        if not ok:
            continue
        # sum_samples M*B_SOP = sum_l kappa_l MAC_l / n_l * sum nnz_l   (B_SOP = T sum_l kappa_l r_l MAC_l,
        # r_l = nnz_l/(n_l T M) per sample; the sum over samples is linear in nnz)
        sMB = sum(kappa[l] * MAC[l] * nnz[l] / n[l] for l in CONV)
        sMFr = sum(MAC[l] * nnz[l] / n[l] for l in CONV)
        p = "BWD.%s" % m
        put(p + ".Bsop_over_F", sMB / sumVS)
        put(p + ".Bsop_over_Fr", sMB / sMFr)
        put(p + ".B_over_F", sumM * B / sumVS)
        put(p + ".Bsop_per_view", sMB / sumM)
        put(p + ".F_per_view", sumVS / sumM)
        for l in CONV:
            put(p + ".r.%s" % l, nnz[l] / (n[l] * T * sumM))
        put(p + ".bwd_per_sample", sMB / nsamp)
        res[m] = (sumVS + sMB) / nsamp
        BWD_SUMS[m] = dict(nnz=dict(nnz), sumM=sumM, sumVS=sumVS, sMB=sMB, B=B)
        put(p + ".fwd_bwd_per_sample", res[m])
        if m == SC:
            percorr_sc = pc
    if SC in res:
        for m in res:
            put("BWD.%s.fwd_bwd_rel_sopcap" % m, res[m] / res[SC])
        for c in CORRS:
            put("BWD.sopcap.percorr.%s.Bsop_over_F" % c, percorr_sc[c][0] / percorr_sc[c][1])


def do_CAP():
    for m in [SC] + ["sopcap_g_rho%d" % K for K in (2, 4, 6, 8, 12)]:
        M = v5_cells("r11", m, pct_capped)
        if M is None:
            continue
        for j, c in enumerate(CORRS):
            put("CAP.%s.%s" % (m, c), M[:, j].mean())
        put("CAP.%s.all" % m, M.mean())


def do_PERC():
    for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", "random_alloc", SC,
              "gate_b_wc", "random_gate_wc", "sopcap_g_rho2", "sopcap_g_rho4"]:
        A = acc_v5("r11", m, "i")
        if A is None:
            continue
        for j, c in enumerate(CORRS):
            put("PERC.%s.%s" % (m, c), A[:, j].mean())
    for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", "random_alloc", BSC, "gate_b"]:
        A = acc_v5("bntt", m, "i")
        if A is None:
            continue
        for j, c in enumerate(CORRS):
            put("PERC_BNTT.%s.%s" % (m, c), A[:, j].mean())


# --------------------------------------------------------------------------
# Tier 2 (f, g, h): counts always; descriptive stats once complete
# --------------------------------------------------------------------------
def do_T2fgh():
    # Tier 2f
    for m in ["online_q50_buffer128", "online_q50_buffer256", "online_q50_cumulative", "online_q50_rank_ensemble"]:
        n = v5_ncells("r11", m)
        put("T2F.%s.n_cells" % m, n)
        if n == 45:
            for rule in ("i", "ii"):
                put("T2F.%s.acc_%s" % (m, rule), acc_v5("r11", m, rule).mean())
                put_pair("T2F.sopcap_minus_%s.%s" % (m, rule),
                         paired(acc_v5("r11", SC, rule), acc_v5("r11", m, rule)))
            put("T2F.%s.normsop" % m, v5_cells("r11", m, normsop).mean())
    # Tier 2g (BNTT rho sweep)
    for K in (2, 4, 8):
        m = "sopcap_rho%d" % K
        n = v5_ncells("bntt", m)
        put("T2G.%s.n_cells" % m, n)
        if n == 45:
            for rule in ("i", "ii"):
                put("T2G.%s.acc_%s" % (m, rule), acc_v5("bntt", m, rule).mean())
                put_pair("T2G.%s_minus_m%d.%s" % (m, K, rule),
                         paired(acc_v5("bntt", m, rule), acc_v5("bntt", "fixed_m%d" % K, rule)))
            put("T2G.%s.normsop" % m, v5_cells("bntt", m, normsop).mean())
    # Tier 2h: continuous stream, 15 corruptions x 1000 rows in RULES order
    sd = os.path.join(RUNS, "stream")
    nrun = 0
    if os.path.isdir(sd):
        for dp, _, fns in os.walk(sd):
            for fn in fns:
                if fn.endswith(".csv") and os.path.exists(os.path.join(dp, fn[:-4] + ".json")):
                    nrun += 1
    put("T2H.n_runs", nrun)
    SM = {}
    for m in (SC, "fixed_m6"):
        runs = [load_v5("stream", m, s, "stream15", nrows=15000) for s in SEEDS]
        if any(r is None for r in runs):
            continue
        SM[m] = runs
        for rule in ("i", "ii"):
            put("T2H.%s.acc_%s" % (m, rule), np.mean([100.0 * v5_correct(r, rule).mean() for r in runs]))
        put("T2H.%s.normsop" % m, np.mean([normsop(r) for r in runs]))
        ident = 0
        for s, r in zip(SEEDS, runs):
            t1 = load_v5("r11", m, s, "gaussian_noise")
            ident += int(np.sum((r["final_M"][:1000] == t1["final_M"]) & (r["pred_after"][:1000] == t1["pred_after"])))
            # label consistency of every block with the Tier 1a run of that corruption
            for k, c in enumerate(CORRS):
                t1c = load_v5("r11", "no_adapt", s, c)
                if not np.array_equal(r["label"][k * 1000:(k + 1) * 1000], t1c["label"]):
                    note("stream", "%s seed%d block %d (%s): labels differ from Tier 1a" % (m, s, k, c))
        put("T2H.check.%s.first1000_identical" % m, ident)
    if len(SM) == 2:
        for rule in ("i", "ii"):
            seg = {}
            for m, runs in SM.items():
                A = np.zeros((len(SEEDS), NC))
                for i, r in enumerate(runs):
                    cor = v5_correct(r, rule)
                    for k in range(NC):
                        A[i, k] = 100.0 * cor[k * 1000:(k + 1) * 1000].mean()
                seg[m] = A
            st = paired(seg[SC], seg["fixed_m6"])
            p = "T2H.sopcap_minus_m6.%s" % rule
            put(p + ".mean", st["mean"])
            put(p + ".se", st["se"])
            put(p + ".lo", st["lo"])
            put(p + ".hi", st["hi"])
            put(p + ".wlt", st["wlt"])


# --------------------------------------------------------------------------
# Corrected proxy (addendum, PROXYC)
# --------------------------------------------------------------------------
PROXY_TABLE = os.path.join(ROOT, "SPACE", "cifar10", "r11", "experiment_logs",
                           "phase10b_15corruption_sev5_10k_sopcap_seed0", "phase10b_sop_proxy_sample_log.csv")
PROXYC_METHODS = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32",
                  "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8", "gate_b_wc",
                  "random_gate_wc", "sopcap_g_rho2", "sopcap_g_rho4", "sopcap_g_rho6", "sopcap_g_rho8",
                  "sopcap_g_rho12", "gate_b_rho2", "random_gate_rho2", "gate_b_rho4", "random_gate_rho4"]
PLAYERS = CONV + ["fc0", "fc1"]


def do_PROXYC():
    path = os.path.join(RUNS, "proxy_corrected", "seed0", "proxy_corrected.csv")
    put("PROXYC.available", bool(os.path.exists(path)))
    if not os.path.exists(path):
        return
    pc = pd.read_csv(path)
    if len(pc) != 15000:
        note("proxyc", "proxy_corrected rows=%d" % len(pc))
    tab = pd.read_csv(PROXY_TABLE, usecols=["sample_index", "corruption", "sop_proxy_total"])
    tab = tab.groupby("corruption", sort=False).head(1000)
    m = pc.merge(tab.rename(columns={"sop_proxy_total": "table"}), on=["corruption", "sample_index"],
                 how="left", validate="one_to_one")
    if m["table"].isna().any():
        note("proxyc", "%d corrected rows without a table match" % int(m["table"].isna().sum()))
    layer_sum = m[["corr_%s" % l for l in PLAYERS]].sum(axis=1).to_numpy()
    nbad = int(np.sum(np.abs(layer_sum - m["sop_proxy_corrected"].to_numpy()) > 1e-6 * m["sop_proxy_corrected"].to_numpy()))
    CHECKS["proxyc_layer_sum_ne_total_rows"] = nbad
    rec = m["sop_proxy_orig_recomputed"].to_numpy(float)
    tb = m["table"].to_numpy(float)
    pcor = m["sop_proxy_corrected"].to_numpy(float)
    put("PROXYC.repro.exact", int(np.sum(rec == tb)))
    put("PROXYC.repro.median_absrel", float(np.median(np.abs(rec / tb - 1.0))))
    ratio = rec / pcor
    rt = tb / pcor
    for name, arr in (("ratio", ratio), ("ratio_table", rt)):
        put("PROXYC.%s.all.mean" % name, arr.mean())
        for q in (5, 50, 95):
            put("PROXYC.%s.all.p%d" % (name, q), np.percentile(arr, q))
        for c in CORRS:
            sel = (m["corruption"] == c).to_numpy()
            put("PROXYC.%s.%s.mean" % (name, c), arr[sel].mean())
            put("PROXYC.%s.%s.p5" % (name, c), np.percentile(arr[sel], 5))
            put("PROXYC.%s.%s.p95" % (name, c), np.percentile(arr[sel], 95))
    tot = pcor.sum()
    for l in PLAYERS:
        put("PROXYC.layer_share.%s" % l, m["corr_%s" % l].to_numpy(float).sum() / tot)
    # p' by corruption, indexed by sample_index
    PC = {}
    TB = {}
    for c in CORRS:
        x = m[m["corruption"] == c].sort_values("sample_index")
        assert np.array_equal(x["sample_index"].to_numpy(), np.arange(1000))
        PC[c] = x["sop_proxy_corrected"].to_numpy(float)
        TB[c] = x["table"].to_numpy(float)
    # logged proxy vs table (consistency)
    lp_bad = []
    for s in SEEDS:
        for c in CORRS:
            d = load_v5("r11", SC, s, c)
            if not np.array_equal(d["sop_proxy_total"].astype(float), TB[c]):
                lp_bad.append("s%d %s" % (s, c))
    CHECKS["logged_proxy_ne_table"] = lp_bad
    ns_o, ns_c = {}, {}
    for meth in PROXYC_METHODS:
        if v5_ncells("r11", meth) != 45:
            continue
        o = v5_cells("r11", meth, normsop)

        def corr_ns(d):
            p = PC[d["meta"]["corruption"]][d["sample_index"]]
            return float(np.sum(d["final_M"].astype(float) * p) / np.sum(32.0 * p))
        cc = v5_cells("r11", meth, corr_ns)
        ns_o[meth], ns_c[meth] = o.mean(), cc.mean()
        put("PROXYC.normsop.%s.orig" % meth, ns_o[meth])
        put("PROXYC.normsop.%s.corr" % meth, ns_c[meth])
    meths = list(ns_o)
    put("PROXYC.order.orig", sorted(meths, key=lambda k: (ns_o[k], k)))
    put("PROXYC.order.corr", sorted(meths, key=lambda k: (ns_c[k], k)))
    sw = 0
    tie = 1e-12
    for a in range(len(meths)):
        for b in range(a + 1, len(meths)):
            do_ = ns_o[meths[a]] - ns_o[meths[b]]
            dc = ns_c[meths[a]] - ns_c[meths[b]]
            if abs(do_) > tie and abs(dc) > tie and do_ * dc < 0:
                sw += 1
    put("PROXYC.order.n_swapped_pairs", sw)
    mx_c, mx_o = [], []
    for s in SEEDS:
        for c in CORRS:
            d = load_v5("r11", SC, s, c)
            M = d["final_M"].astype(float)
            p = PC[c][d["sample_index"]]
            mx_c.append(float(np.max(np.cumsum(M * p) / np.cumsum(32.0 * p))))
            pl = d["sop_proxy_total"].astype(float)
            mx_o.append(float(np.max(np.cumsum(M * pl) / np.cumsum(32.0 * pl))))
    put("PROXYC.prefix.corr.max", max(mx_c))
    put("PROXYC.prefix.corr.n_over_020", int(sum(x > 0.20 for x in mx_c)))
    put("PROXYC.prefix.corr.median", float(np.median(mx_c)))
    put("PROXYC.prefix.orig.max", max(mx_o))
    put("PROXYC.prefix.orig.n_over_020", int(sum(x > 0.20 for x in mx_o)))


# --------------------------------------------------------------------------
# EXTRA (addendum section 2.5)
# --------------------------------------------------------------------------
EDGES = [  # (name, source spike tensor, weighted targets)
    ("input->cnn11", None, ["cnn11"]),
    ("lif11->avgpool->if1->cnn21+shortcut1", "lif11", ["cnn21", "shortcut1.0"]),
    ("lif21->cnn22", "lif21", ["cnn22"]),
    ("lif2->cnn31+shortcut2(s2)", "lif2", ["cnn31", "shortcut2.0"]),
    ("lif31->cnn32(s2)", "lif31", ["cnn32"]),
    ("lif3->cnn41+shortcut3", "lif3", ["cnn41", "shortcut3.0"]),
    ("lif41->cnn42", "lif41", ["cnn42"]),
    ("lif4->cnn51(+avgpool shortcut4)", "lif4", ["cnn51"]),
    ("lif51->cnn52(s2)", "lif51", ["cnn52"]),
    ("lif5->fc0", "lif5", ["fc0"]),
    ("lif6->fc1", "lif6", ["fc1"]),
]
RECON = {"lif21->cnn22": "cnn22", "lif2->cnn31+shortcut2(s2)": "cnn31", "lif31->cnn32(s2)": "cnn32",
         "lif3->cnn41+shortcut3": "cnn41", "lif41->cnn42": "cnn42", "lif4->cnn51(+avgpool shortcut4)": "cnn51",
         "lif51->cnn52(s2)": "cnn52"}


def model_fanout():
    """fan-out per weighted target from the model definition: conv C_out*kh*kw, linear out_features."""
    spec = importlib.util.spec_from_file_location(
        "r11model_verify2", os.path.join(ROOT, "SPACE", "cifar10", "r11", "model.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(ROOT, "SPACE", "cifar10", "r11"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    import torch
    net = mod.ResNet11()
    mods = dict(net.named_modules())
    fan = {}
    for name in CONV + ["fc0", "fc1"]:
        mm = mods[name]
        if isinstance(mm, torch.nn.Conv2d):
            fan[name] = int(mm.out_channels * mm.kernel_size[0] * mm.kernel_size[1])
        else:
            fan[name] = int(mm.out_features)
    return fan


def do_EXTRA():
    # BNTT Fixed M=2/4 - No Adapt
    for K in (2, 4):
        for rule in ("i", "ii"):
            A = acc_v5("bntt", "fixed_m%d" % K, rule)
            B = acc_v5("bntt", "no_adapt", rule)
            put_pair("EXTRA.bntt_m%d_minus_noadapt.%s" % (K, rule), paired(A, B))
            if rule == "i":
                d = A.mean(axis=0) - B.mean(axis=0)
                for j, c in enumerate(CORRS):
                    put("EXTRA.bntt_m%d_minus_noadapt.pc.%s" % (K, c), d[j])
    # ResNet11 seed 0, rule (ii)
    sc, sp, orig = np.zeros(NC), np.zeros(NC), np.zeros(NC)
    for j, c in enumerate(CORRS):
        d = load_v5("r11", SC, 0, c)
        s32 = load_v5("r11", "fixed_m32", 0, c)
        o = load_past(os.path.join(RUNS, "space_orig", "seed0", "%s.csv" % c))
        sc[j] = 100.0 * v5_correct(d, "ii").mean()
        sp[j] = 100.0 * v5_correct(s32, "ii").mean()
        orig[j] = 100.0 * np.mean(o["pred_after"] == o["label"])
    for name, other in (("sopcap_minus_space_orig", orig), ("sopcap_minus_runner_space", sp)):
        st = ci_stats(sc - other)
        p = "EXTRA.r11s0.%s" % name
        for k in ("mean", "se", "lo", "hi", "wlt"):
            put(p + "." + k, st[k])
        for j, c in enumerate(CORRS):
            put(p + ".pc." + c, sc[j] - other[j])
    put("EXTRA.r11s0.acc_ii.%s" % SC, sc.mean())
    put("EXTRA.r11s0.acc_ii.fixed_m32", sp.mean())
    put("EXTRA.r11s0.acc_ii.space_orig", orig.mean())
    # r-bar
    for m_, S in BWD_SUMS.items():
        put("EXTRA.rbar.%s" % m_, S["sMB"] / (S["sumM"] * S["B"]))
    # forward decomposition
    fan_t = model_fanout()
    fan_src = {}
    for name, src, tg in EDGES:
        if src is not None:
            fan_src[src] = sum(fan_t[t] for t in tg)
    put("EXTRA.fwd.edges", [e[0] for e in EDGES])
    ac = json.load(open(os.path.join(V5, "analytic_cost.json")))
    MAC = {l: float(ac["per_layer_forward_mac"][l]) for l in CONV}
    n = conv_input_sizes()
    fj = os.path.join(V5, "analysis", "fwd_decomp_cpu.json")
    if os.path.exists(fj):
        J = json.load(open(fj))
        CHECKS["fwd_cpu_fanout_matches_model"] = {k: (float(J["fanout"].get(k, -1)) == float(v)) for k, v in fan_src.items()}
        CHECKS["fwd_cpu_n_l_matches_model"] = all(int(J["n_l"][l]) == n[l] for l in CONV)
        Fs, Frs = 0.0, 0.0
        for name, src, tg in EDGES:
            F = 0.0 if src is None else float(J["spikes"][src]) * fan_src[src]
            Fr = sum(float(J["conv_nnz"][t]) * MAC[t] / n[t] for t in tg if t in CONV)
            put("EXTRA.fwd_cpu.%s.F" % name, F)
            put("EXTRA.fwd_cpu.%s.Fr" % name, Fr)
            Fs += F
            Frs += Fr
        put("EXTRA.fwd_cpu.F_total", Fs)
        put("EXTRA.fwd_cpu.Fr_total", Frs)
        put("EXTRA.fwd_cpu.F_over_Fr", Fs / Frs)
        Fc = float(J["F_counter_total"])
        put("EXTRA.fwd_cpu.counter_equals_parts", bool(abs(Fc - Fs) <= 1e-6 * abs(Fc)))
        put("EXTRA.fwd_cpu.lif11_over_if1", float(J["spikes"]["lif11"]) / float(J["spikes"]["if1"]))
    for m_ in (SC, "fixed_m8"):
        if m_ not in BWD_SUMS:
            continue
        S = BWD_SUMS[m_]
        p = "EXTRA.fwd_log.%s" % m_
        recon = 0.0
        frt = 0.0
        for name, src, tg in EDGES:
            Fr = sum(S["nnz"][t] * MAC[t] / n[t] for t in tg if t in CONV)
            put("%s.%s.Fr" % (p, name), Fr)
            frt += Fr
            if name in RECON:
                F = S["nnz"][RECON[name]] * fan_src[src]
                put("%s.%s.F" % (p, name), F)
                recon += F
        put(p + ".F_total", S["sumVS"])
        put(p + ".Fr_total", frt)
        put(p + ".residual_F", S["sumVS"] - recon)


# --------------------------------------------------------------------------
# S11 (descriptive section 11)
# --------------------------------------------------------------------------
FAMILIES = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
            "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
            "weather": ["snow", "frost", "fog", "brightness"],
            "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"]}
S11_ACC_METHODS = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32",
                   "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8", "gate_b_wc",
                   "random_gate_wc", "sopcap_g_rho2", "sopcap_g_rho4", "sopcap_g_rho6", "sopcap_g_rho8",
                   "sopcap_g_rho12", "gate_b_rho2", "random_gate_rho2", "gate_b_rho4", "random_gate_rho4"]


def do_S11():
    scm = {"r11": SC, "bntt": BSC}
    # 1. family-restricted paired differences
    for arch, sm in scm.items():
        for comp in ("fixed_m6", "random_alloc", "fixed_m32"):
            for rule in ("i", "ii"):
                A = acc_v5(arch, sm, rule)
                B = acc_v5(arch, comp, rule)
                if A is None or B is None:
                    continue
                d = A.mean(axis=0) - B.mean(axis=0)
                for fam, cs in FAMILIES.items():
                    idx = [CORRS.index(c) for c in cs]
                    put_pair("S11.fam.%s.%s.%s.%s" % (arch, comp, fam, rule), ci_stats(d[idx]))
    # 2. rule (ii) accuracy per corruption, ResNet11
    for m in S11_ACC_METHODS:
        A = acc_v5("r11", m, "ii")
        if A is None:
            continue
        pcm = A.mean(axis=0)
        for j, c in enumerate(CORRS):
            put("S11.acc_ii.%s.%s" % (m, c), pcm[j])
        put("S11.acc_ii.%s.mean" % m, pcm.mean())
    # 3. own-prediction transitions with mean final_M
    for arch, sm in scm.items():
        for m in (sm, "random_alloc"):
            if v5_ncells(arch, m) != 45:
                continue
            for rule in ("i", "ii"):
                cnt = {k: 0 for k in ("CC", "CW", "WC", "WW")}
                sM = {k: 0.0 for k in cnt}
                for s in SEEDS:
                    for c in CORRS:
                        d = load_v5(arch, m, s, c)
                        b = v5_correct(d, rule, pre=True)
                        a = v5_correct(d, rule, pre=False)
                        M = d["final_M"].astype(float)
                        for k, sel in (("CC", b & a), ("CW", b & ~a), ("WC", ~b & a), ("WW", ~b & ~a)):
                            cnt[k] += int(sel.sum())
                            sM[k] += float(M[sel].sum())
                for k in cnt:
                    p = "S11.trans.%s.%s.%s.%s" % (arch, m, rule, k)
                    put(p + ".n", cnt[k])
                    put(p + ".mean_M", sM[k] / cnt[k] if cnt[k] else None)
    # 4. pre-adaptation silent / high-entropy rates of each run's own forward
    thr = 0.9 * math.log(10.0)
    for arch, sm in scm.items():
        for m in ("no_adapt", sm, "random_alloc"):
            sil = v5_cells(arch, m, lambda d: 100.0 * float(np.mean(d["silent_b"])))
            hen = v5_cells(arch, m, lambda d: 100.0 * float(np.mean(d["entropy_before"].astype(float) >= thr)))
            if sil is None:
                continue
            for j, c in enumerate(CORRS):
                put("S11.pre.%s.%s.%s.silent_pct" % (arch, m, c), sil[:, j].mean())
                put("S11.pre.%s.%s.%s.hent_pct" % (arch, m, c), hen[:, j].mean())
            put("S11.pre.%s.%s.mean.silent_pct" % (arch, m), sil.mean())
            put("S11.pre.%s.%s.mean.hent_pct" % (arch, m), hen.mean())
            # checks: NaN entropies; entropy of silent rows
            nan_n = 0
            sil_ent = []
            for s in SEEDS:
                for c in CORRS:
                    d = load_v5(arch, m, s, c)
                    e = d["entropy_before"].astype(float)
                    nan_n += int(np.isnan(e).sum())
                    if d["silent_b"].any():
                        sil_ent.extend(e[d["silent_b"]].tolist())
            CHECKS["s11_pre_%s_%s" % (arch, m)] = dict(
                nan_entropy_rows=nan_n,
                silent_rows=len(sil_ent),
                silent_entropy_min=(min(sil_ent) if sil_ent else None),
                silent_entropy_max=(max(sil_ent) if sil_ent else None))


# --------------------------------------------------------------------------
# Data consistency checks (not results)
# --------------------------------------------------------------------------
def do_checks():
    # labels identical across methods for each cell; final_cost == final_M*proxy
    bad_lab, bad_cost, nchk = [], [], 0
    for kind in ("r11", "bntt"):
        for s in SEEDS:
            base = os.path.join(RUNS, kind, "seed%d" % s)
            for c in CORRS:
                ref = load_v5(kind, "no_adapt", s, c)
                if ref is None:
                    continue
                for fn in sorted(os.listdir(base)):
                    if not (fn.startswith(c + "_") and fn.endswith(".csv")):
                        continue
                    m = fn[len(c) + 1:-4]
                    d = load_v5(kind, m, s, c)
                    if d is None:
                        continue
                    nchk += 1
                    if not np.array_equal(d["label"], ref["label"]):
                        bad_lab.append("%s/%s s%d %s" % (kind, m, s, c))
                    fc = d["final_cost"].astype(float)
                    ex = d["final_M"].astype(float) * d["sop_proxy_total"].astype(float)
                    if not np.allclose(fc, ex, rtol=1e-9, atol=1e-3):
                        bad_cost.append("%s/%s s%d %s (%d rows)" % (kind, m, s, c, int(np.sum(~np.isclose(fc, ex, rtol=1e-9, atol=1e-3)))))
                    if d["meta"].get("corruption") not in (None, c) or int(d["meta"].get("seed", s)) != s:
                        note("meta", "%s/%s s%d %s: json corruption/seed mismatch" % (kind, m, s, c))
                    nm = d["meta"].get("num_samples")
                    if nm is not None and int(nm) != 1000:
                        note("meta", "%s/%s s%d %s: num_samples=%s" % (kind, m, s, c, nm))
    CHECKS["cells_checked"] = nchk
    CHECKS["label_mismatch_vs_no_adapt"] = bad_lab
    CHECKS["final_cost_ne_finalM_x_proxy"] = bad_cost
    # reused server4 sopcap labels vs v5
    lm = []
    for s in SEEDS:
        for c in CORRS:
            a = load_past(S4_SC(s, c))
            b = load_v5("r11", SC, s, c)
            if a is None or b is None:
                lm.append("missing s%d %s" % (s, c))
                continue
            if not np.array_equal(a["label"], b["label"]):
                lm.append("label s%d %s" % (s, c))
            fm = int(np.sum(a["final_M"] != b["final_M"]))
            pm = int(np.sum(a["pred_after"] != b["pred_after"]))
            if fm or pm:
                lm.append("s%d %s final_M mismatch %d pred_after mismatch %d" % (s, c, fm, pm))
    CHECKS["s4_sopcap_vs_v5_sopcap"] = lm
    # 4090 no_adapt pred_before vs v5 no_adapt pred_after (informational)
    # timing: all 240 runs present
    tmiss = [(m, rep, c) for m in TMETHODS for rep in (1, 2) for c in CORRS if timing_run(m, rep, c) is None]
    CHECKS["timing_missing"] = [list(x) for x in tmiss]
    # SPACE orig rows
    for c in CORRS:
        p = os.path.join(RUNS, "space_orig", "seed0", "%s.csv" % c)
        if not os.path.exists(p):
            note("missing_or_incomplete", p + " missing")


def main():
    spec = json.load(open(SPEC), object_pairs_hook=OrderedDict)
    do_reuse()
    do_silent_def()
    do_T1()
    do_T2()
    do_T3()
    do_H1()
    T, R = do_timing()
    do_H2(T, R)
    do_AUX(T)
    do_H3()
    do_SPACEQ()
    do_TRANS()
    do_XGPU()
    do_VSOP()
    do_BWD()
    do_CAP()
    do_PERC()
    do_T2fgh()
    do_PROXYC()
    do_EXTRA()
    do_S11()
    do_checks()
    # output: spec order first, then extra keys
    out = OrderedDict()
    for k in spec:
        if k in V:
            out[k] = V[k]
    extra = [k for k in V if k not in spec]
    for k in extra:
        out[k] = V[k]
    missing = [k for k in spec if k not in V]
    with open(OUT_VALUES, "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    CHECKS["spec_keys"] = len(spec)
    CHECKS["computed_spec_keys"] = len(spec) - len(missing)
    CHECKS["skipped_spec_keys"] = missing
    CHECKS["extra_keys"] = extra
    CHECKS["runtime_sec"] = time.time() - T0
    with open(OUT_CHECKS, "w") as fh:
        json.dump(CHECKS, fh, indent=1, ensure_ascii=False)
    print("spec keys %d, computed %d, skipped %d, extra %d, runtime %.1f s"
          % (len(spec), len(spec) - len(missing), len(missing), len(extra), time.time() - T0))


if __name__ == "__main__":
    main()
