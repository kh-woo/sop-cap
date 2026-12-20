#!/usr/bin/env python3
"""v5 analysis (RULES_PRE_RESULTS_v5_journal.md). Reads only per-sample logs; writes
  analysis/results_v5.json : {key: value} for every number used in FINAL_REPORT_v5.md, plus key descriptions
  analysis/cells_v5.csv    : per-cell accuracy (arch, method, rule, corruption, seed)
Every key is registered with put(key, value, desc); the desc text is what the independent verifier receives.
Phase 1 / Phase 0 test runs are never read (only runs/ and the conditionally reused server4 runs).
"""
from __future__ import annotations
import csv, glob, json, math, os, sys, zlib
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
ROOT = (_SOPCAP_ROOT + "")
V5 = f"{ROOT}/journal_v5"
OUT = f"{V5}/analysis"
CORR = ("gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog "
        "brightness contrast elastic_transform pixelate jpeg_compression").split()
SEEDS = (0, 1, 2)
RULES = ("i", "ii", "logged")
TCRIT = float(stats.t.ppf(0.975, 14))
TOL = 1e-9
F15 = f"{ROOT}/SPACE/cifar10/r11/experiment_logs/full15_budget_overadaptation_1k_seed012"
M6R = f"{ROOT}/journal_salvage/runs_m6_random"
V3 = f"{ROOT}/journal_salvage/runs_v3"
S4 = f"{V3}/s4_3090"
P10_PATH = f"{ROOT}/SPACE/cifar10/r11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0/phase10b_sop_proxy_sample_log.csv"

R = {}      # key -> value
D = {}      # key -> description


def put(key, val, desc):
    if isinstance(val, (np.floating, np.integer)):
        val = val.item()
    R[key] = val
    D[key] = desc


# ------------------------------------------------------------------ scoring
def score(df, when="after", silent=None):
    """Return dict rule -> % accuracy. silent: boolean array (None -> from column/logits rules below)."""
    lab = df["label"].to_numpy(int)
    pred = df[f"pred_{when}"].to_numpy(int)
    sil = silent
    ok = pred == lab
    return {"i": 100 * np.mean(ok & ~sil), "ii": 100 * np.mean(np.where(sil, lab == 0, ok)), "logged": 100 * np.mean(ok)}


def v5_silent(df, when="after"):
    k = "a" if when == "after" else "b"
    lg = df[[f"logit_{k}{j}" for j in range(10)]].to_numpy(float)
    return np.all(lg == 0.0, axis=1)


def margin_silent(df, when="after"):
    return df[f"margin_{when}"].to_numpy(float) == 0.0


CACHE = {}


def read(path):
    if path not in CACHE:
        CACHE[path] = pd.read_csv(path)
    return CACHE[path]


# ------------------------------------------------------------------ cell store
ACC = {}   # (arch, method, rule, c, s) -> %
COST = {}  # (arch, method, c, s) -> dict
SILENT_DEF = defaultdict(int)   # v5: rows where all-zero-logit silent != margin==0 silent


def add_v5(arch, method, c, s, path):
    df = read(path)
    assert len(df) == 1000, (path, len(df))
    sil = v5_silent(df)
    SILENT_DEF["rows"] += len(df)
    SILENT_DEF["mismatch"] += int(np.sum(sil != margin_silent(df)))
    SILENT_DEF["col_mismatch"] += int(np.sum(sil != df["silent_after"].astype(str).eq("True").to_numpy()))
    for r, v in score(df, "after", sil).items():
        ACC[(arch, method, r, c, s)] = v
    COST[(arch, method, c, s)] = cost_of(df)
    return df


def cost_of(df):
    fm = df["final_M"].to_numpy(float); p = df["sop_proxy_total"].to_numpy(float)
    d = dict(normsop=float(np.sum(fm * p) / np.sum(32 * p)), avg_M=float(fm.mean()), m0=float(np.mean(fm == 0)),
             mdist={int(k): float(np.mean(fm == k)) for k in np.unique(fm)})
    if "base_M" in df:
        bm = df["base_M"].to_numpy(float)
        d["uncapped_normsop"] = float(np.sum(bm * p) / np.sum(32 * p))
    if "was_capped" in df:
        d["capped"] = float(df["was_capped"].astype(str).eq("True").mean())
    return d


def add_margin(arch, method, c, s, path, when="after"):
    df = read(path)
    assert len(df) == 1000, (path, len(df))
    for r, v in score(df, when, margin_silent(df, when)).items():
        ACC[(arch, method, r, c, s)] = v
    if when == "after":
        COST[(arch, method, c, s)] = cost_of(df)
    return df


def add_logged_only(arch, method, c, s, path):
    df = read(path)
    assert len(df) == 1000, (path, len(df))
    v = 100 * np.mean(df["pred_after"].to_numpy(int) == df["label"].to_numpy(int))
    ACC[(arch, method, "ii", c, s)] = ACC[(arch, method, "logged", c, s)] = v


def have(arch, m, rule="ii", seeds=SEEDS):
    return all((arch, m, rule, c, s) in ACC for c in CORR for s in seeds)


def n_have(arch, m, rule="ii"):
    return sum((arch, m, rule, c, s) in ACC for c in CORR for s in SEEDS)


# ------------------------------------------------------------------ load v5 ResNet11
R11_METHODS = ["rank_ensemble_sop_cap_0p20", "no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32",
               "gate_low_entropy_m8", "gate_high_entropy_m8", "random_alloc",
               "sopcap_g_rho2", "sopcap_g_rho4", "sopcap_g_rho6", "sopcap_g_rho8", "sopcap_g_rho12",
               "gate_b_rho2", "random_gate_rho2", "gate_b_rho4", "random_gate_rho4", "gate_b_wc", "random_gate_wc",
               # Tier 2 (descriptive; loaded if present)
               "gate_b_rho6", "random_gate_rho6", "gate_b_rho8", "random_gate_rho8", "gate_b_rho12", "random_gate_rho12",
               "online_q50_buffer128", "online_q50_buffer256", "online_q50_cumulative", "online_q50_rank_ensemble"]
for m in R11_METHODS:
    for s in SEEDS:
        for c in CORR:
            p = f"{V5}/runs/r11/seed{s}/{c}_{m}.csv"
            if os.path.exists(p):
                add_v5("r11", m, c, s, p)
BNTT_METHODS = ["sopcap_020", "no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b", "fixed_m32", "random_alloc",
                "sopcap_rho2", "sopcap_rho4", "sopcap_rho8"]
for m in BNTT_METHODS:
    for s in SEEDS:
        for c in CORR:
            p = f"{V5}/runs/bntt/seed{s}/{c}_{m}.csv"
            if os.path.exists(p):
                add_v5("bntt", m, c, s, p)
for c in CORR:
    add_logged_only("r11", "space_orig", c, 0, f"{V5}/runs/space_orig/seed0/{c}.csv")

# reused server4 3090 runs (reuse decision from runs/reuse45.json)
REUSE = json.load(open(f"{V5}/runs/reuse45.json"))
put("reuse.all_identical", bool(REUSE["all_identical"]), "45-stream reuse check result (runs/reuse45.json all_identical)")
put("reuse.streams", len(REUSE["streams"]), "number of streams checked in runs/reuse45.json")
put("reuse.mismatch_rows", sum(x["final_M_mismatch"] + x["pred_after_mismatch"] for x in REUSE["streams"]), "sum of final_M and pred_after row mismatches over the 45 streams in runs/reuse45.json")
if REUSE["all_identical"]:
    for s in SEEDS:
        for c in CORR:
            add_margin("s4", "rank_ensemble_sop_cap_0p20", c, s, f"{S4}/r11_sopcap020/seed{s}/sample_logs/{c}_rank_ensemble_sop_cap_0p20.csv")
            add_margin("s4", "online_q50_rank_ensemble", c, s, f"{S4}/r11_b16/seed{s}/sample_logs/{c}_online_q50_rank_ensemble.csv")
            add_margin("s4", "rank_ensemble_sop_cap_0p30", c, s, f"{S4}/r11_b16/seed{s}/sample_logs/{c}_rank_ensemble_sop_cap_0p30.csv")
            add_margin("s4", "rank_ensemble_view_cap_0p20", c, s, f"{S4}/r11_d3_viewcap/seed{s}/sample_logs/{c}_rank_ensemble_view_cap_0p20.csv")
    for k in ("a", "b"):
        for c in CORR:
            add_margin("s4", f"thr_{k}", c, 0, f"{S4}/r11_d1_{k}/seed0/sample_logs/{c}_rank_ensemble_sop_cap_0p20.csv")

# past RTX 4090 ResNet11 runs (cross-GPU comparison only)
for s in SEEDS:
    for c in CORR:
        for m in ("fixed_m2", "fixed_m4", "fixed_m8", "rank_ensemble_sop_cap_0p20"):
            add_margin("g4090", m, c, s, f"{F15}/seed{s}/sample_logs/{c}_{m}.csv")
        add_margin("g4090", "no_adapt", c, s, f"{F15}/seed{s}/sample_logs/{c}_fixed_m8.csv", when="before")
        add_logged_only("g4090", "fixed_m32", c, s, f"{F15}/seed{s}/sample_logs/{c}_repo_style_space.csv")
        add_margin("g4090", "fixed_m6", c, s, f"{M6R}/seed{s}/sample_logs/{c}_fixed_m6.csv")
        add_margin("g4090", "random_alloc", c, s, f"{M6R}/seed{s}/sample_logs/{c}_random_budget_sopcap020_matched.csv")
        for g in ("low", "high"):
            add_margin("g4090", f"gate_{g}_entropy_m8", c, s, f"{V3}/gate/seed{s}/sample_logs/{c}_gate_{g}_entropy_m8.csv")
# past BNTT runs (RTX 4090 = runs_v3/bntt, RTX 3090 server4 = s4_3090/bntt); only the cells that exist
BN_OLD = {"sopcap_020": "rank_ensemble_sop_cap_0p20", "no_adapt": "repo_style_no_adapt", "fixed_m4": "fixed_m4", "fixed_m6": "fixed_m6",
          "fixed_m8": "fixed_m8", "fixed_m32": "repo_style_space"}
for arch, d in (("b4090", f"{V3}/bntt"), ("bs4", f"{S4}/bntt")):
    for m, old in BN_OLD.items():
        for s in SEEDS:
            for c in CORR:
                p = f"{d}/seed{s}/sample_logs/{c}_{old}.csv"
                if os.path.exists(p) and len(read(p)) == 1000:
                    add_margin(arch, m, c, s, p)

put("silent_def.rows", SILENT_DEF["rows"], "number of v5 per-sample rows (ResNet11+BNTT runs/ logs) checked for the silent definition")
put("silent_def.mismatch_margin", SILENT_DEF["mismatch"], "v5 rows where 'all 10 final logits == 0' differs from 'margin_after == 0'")
put("silent_def.mismatch_column", SILENT_DEF["col_mismatch"], "v5 rows where 'all 10 final logits == 0' differs from the logged silent_after column")


# ------------------------------------------------------------------ statistics
def seedmean(arch, m, rule, c, seeds=SEEDS):
    return float(np.mean([ACC[(arch, m, rule, c, s)] for s in seeds]))


def wlt(d):
    return [int(np.sum(d > TOL)), int(np.sum(d < -TOL)), int(np.sum(np.abs(d) <= TOL))]


def summ(d):
    d = np.asarray(d, float); n = len(d)
    m = float(d.mean()); se = float(d.std(ddof=1) / math.sqrt(n)); t = float(stats.t.ppf(0.975, n - 1))
    tstat = m / se if se > 0 else float("inf")
    return dict(mean=m, se=se, lo=m - t * se, hi=m + t * se, wlt=wlt(d), p2=float(2 * stats.t.sf(abs(tstat), n - 1)), n=n)


def label(lo):
    return "superior" if lo > 0 else "non-inferior" if lo >= -0.5 else "not shown"


def pair(a, b, rule, arch_a="r11", arch_b=None, seeds=SEEDS, corrs=CORR):
    arch_b = arch_b or arch_a
    d = np.array([seedmean(arch_a, a, rule, c, seeds) - seedmean(arch_b, b, rule, c, seeds) for c in corrs])
    return d, summ(d)


def put_pair(key, a, b, rule, desc, **kw):
    d, s = pair(a, b, rule, **kw)
    for k in ("mean", "se", "lo", "hi"):
        put(f"{key}.{k}", s[k], f"{desc}; {k} of the 15 per-corruption paired differences (seed-mean first), rule ({rule})" if k in ("mean", "se") else
            f"{desc}; 95% CI {'lower' if k == 'lo' else 'upper'} bound, t(0.975, n-1), rule ({rule})")
    put(f"{key}.wlt", s["wlt"], f"{desc}; [wins, losses, ties] over corruptions, tolerance 1e-9 pp, rule ({rule})")
    return d, s


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


NAME = {"rank_ensemble_sop_cap_0p20": "SOP-Cap 0.20", "no_adapt": "No Adapt", "fixed_m32": "SPACE (Fixed M=32)", "random_alloc": "Random allocation",
        "gate_low_entropy_m8": "gate (a) low-entropy M=8", "gate_high_entropy_m8": "gate (b) high-entropy M=8"}
for M in (2, 4, 6, 8, 12):
    NAME[f"fixed_m{M}"] = f"Fixed M={M}"

# ================================================================== Table 1 (3090 Ti)
T1 = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", "rank_ensemble_sop_cap_0p20", "fixed_m32"]
for m in T1:
    for rule in RULES:
        sm = [float(np.mean([ACC[("r11", m, rule, c, s)] for c in CORR])) for s in SEEDS]
        put(f"T1.{m}.acc_{rule}", float(np.mean(sm)), f"ResNet11 3090 Ti {m}: mean accuracy (%) over 45 cells (15 corruptions x seeds 0-2), rule ({rule})")
        put(f"T1.{m}.sd_{rule}", float(np.std(sm, ddof=1)), f"ResNet11 3090 Ti {m}: SD (ddof=1) of the three seed-wise 15-corruption means, rule ({rule})")
    cs = [COST[("r11", m, c, s)] for c in CORR for s in SEEDS]
    put(f"T1.{m}.normsop", float(np.mean([x["normsop"] for x in cs])), f"ResNet11 3090 Ti {m}: NormSOP = sum(final_M*proxy)/sum(32*proxy) per run, mean over 45 runs")
    put(f"T1.{m}.normsop_min", float(np.min([x["normsop"] for x in cs])), f"ResNet11 3090 Ti {m}: smallest per-run NormSOP over 45 runs")
    put(f"T1.{m}.normsop_max", float(np.max([x["normsop"] for x in cs])), f"ResNet11 3090 Ti {m}: largest per-run NormSOP over 45 runs")
    put(f"T1.{m}.avg_M", float(np.mean([x["avg_M"] for x in cs])), f"ResNet11 3090 Ti {m}: mean final_M per sample, mean over 45 runs")
    put(f"T1.{m}.m0_pct", 100 * float(np.mean([x["m0"] for x in cs])), f"ResNet11 3090 Ti {m}: % of samples with final_M = 0, mean over 45 runs")

# ================================================================== Table 2 (pairs, 3090 Ti)
SC, SP, NA = "rank_ensemble_sop_cap_0p20", "fixed_m32", "no_adapt"
xstar = R["T1.rank_ensemble_sop_cap_0p20.normsop"]
w8 = (32 * xstar - 6) / 2
put("T2.xstar", xstar, "x* = mean NormSOP of SOP-Cap 0.20 (3090 Ti, 45 runs) used for the Fixed M=6..8 interpolation curve")
put("T2.curve_w8", w8, "weight of Fixed M=8 in curve(x*) = (32 x* - 6)/2; curve = (1-w)*acc(M6) + w*acc(M8) per cell")
for rule in RULES:
    for s in SEEDS:
        for c in CORR:
            ACC[("r11", "curve", rule, c, s)] = (1 - w8) * ACC[("r11", "fixed_m6", rule, c, s)] + w8 * ACC[("r11", "fixed_m8", rule, c, s)]
T2 = [("space_minus_noadapt", SP, NA), ("sopcap_minus_noadapt", SC, NA), ("sopcap_minus_space", SC, SP), ("sopcap_minus_random", SC, "random_alloc"),
      ("sopcap_minus_m6", SC, "fixed_m6"), ("sopcap_minus_curve", SC, "curve"), ("sopcap_minus_m8", SC, "fixed_m8"), ("m6_minus_space", "fixed_m6", SP)]
for key, a, b in T2:
    for rule in ("i", "ii"):
        put_pair(f"T2.{key}.{rule}", a, b, rule, f"ResNet11 3090 Ti, {a} - {b}")

# ================================================================== Table 3 (baselines)
for key, b in (("gate_a", "gate_low_entropy_m8"), ("gate_b", "gate_high_entropy_m8"), ("m6", "fixed_m6"), ("random", "random_alloc")):
    for rule in ("i", "ii"):
        put_pair(f"T3.{key}.{rule}", SC, b, rule, f"ResNet11 3090 Ti, SOP-Cap 0.20 - {b}")
    cs = [COST[("r11", b, c, s)]["normsop"] for c in CORR for s in SEEDS]
    put(f"T3.{key}.normsop", float(np.mean(cs)), f"ResNet11 3090 Ti {b}: NormSOP mean over 45 runs")
    put(f"T3.{key}.normsop_max", float(np.max(cs)), f"ResNet11 3090 Ti {b}: largest per-run NormSOP")
if REUSE["all_identical"]:
    for key, b in (("viewcap", "rank_ensemble_view_cap_0p20"), ("q50", "online_q50_rank_ensemble"), ("sc30", "rank_ensemble_sop_cap_0p30")):
        for rule in ("i", "ii"):
            put_pair(f"T3.{key}.{rule}", SC, b, rule, f"SOP-Cap 0.20 (server4 RTX 3090 reused run) - {b} (server4 RTX 3090 reused run)", arch_a="s4")
        cs = [COST[("s4", b, c, s)]["normsop"] for c in CORR for s in SEEDS]
        put(f"T3.{key}.normsop", float(np.mean(cs)), f"server4 RTX 3090 {b}: NormSOP (sum final_M*proxy / sum 32*proxy) mean over 45 runs")
        put(f"T3.{key}.normsop_max", float(np.max(cs)), f"server4 RTX 3090 {b}: largest per-run NormSOP")
    for k in ("a", "b"):
        for rule in ("i", "ii"):
            put_pair(f"T3.thr_{k}.{rule}", SC, f"thr_{k}", rule, f"seed 0 only: SOP-Cap 0.20 (server4) - threshold set ({k}) (server4)", arch_a="s4", seeds=(0,))
        cs = [COST[("s4", f"thr_{k}", c, 0)]["normsop"] for c in CORR]
        put(f"T3.thr_{k}.normsop", float(np.mean(cs)), f"server4 threshold set ({k}) seed 0: NormSOP mean over 15 runs")
    cs = [COST[("s4", SC, c, s)]["normsop"] for c in CORR for s in SEEDS]
    put("T3.s4_sopcap.normsop", float(np.mean(cs)), "server4 RTX 3090 SOP-Cap 0.20: NormSOP mean over 45 runs")

# ================================================================== H1
H1 = {}
for K in (2, 4, 6, 8, 12):
    g = f"sopcap_g_rho{K}"
    for rule in ("i", "ii"):
        d, s = put_pair(f"H1.rho{K}.vs_fixed.{rule}", g, f"fixed_m{K}", rule, f"H1: SOP-Cap(g_rho, rho={K}/32) - Fixed M={K}")
        put(f"H1.rho{K}.vs_fixed.{rule}.p2", s["p2"], f"H1 rho={K}/32 vs Fixed M={K}: two-sided paired t p-value (df=14), rule ({rule})")
        put(f"H1.rho{K}.vs_fixed.{rule}.label", label(s["lo"]), f"H1 rho={K}/32 vs Fixed M={K}: three-category label from the CI lower bound, rule ({rule})")
        H1[(K, rule)] = s
    cs = [COST[("r11", g, c, s)] for c in CORR for s in SEEDS]
    put(f"H1.rho{K}.normsop", float(np.mean([x["normsop"] for x in cs])), f"SOP-Cap g_rho rho={K}/32: measured NormSOP, mean over 45 runs")
    put(f"H1.rho{K}.uncapped_normsop", float(np.mean([x["uncapped_normsop"] for x in cs])), f"SOP-Cap g_rho rho={K}/32: uncapped g_rho NormSOP = sum(base_M*proxy)/sum(32*proxy), mean over 45 runs")
    put(f"H1.rho{K}.capped_pct", 100 * float(np.mean([x["capped"] for x in cs])), f"SOP-Cap g_rho rho={K}/32: % samples with was_capped, mean over 45 runs")
    put(f"H1.rho{K}.avg_M", float(np.mean([x["avg_M"] for x in cs])), f"SOP-Cap g_rho rho={K}/32: mean final_M, mean over 45 runs")
    for M in (0, 8, 16, 32):
        put(f"H1.rho{K}.mdist{M}", 100 * float(np.mean([x["mdist"].get(M, 0.0) for x in cs])), f"SOP-Cap g_rho rho={K}/32: % samples with final_M = {M}, mean over 45 runs")
    for rule in ("i", "ii"):
        put(f"H1.rho{K}.acc_{rule}", float(np.mean([ACC[("r11", g, rule, c, s)] for c in CORR for s in SEEDS])), f"SOP-Cap g_rho rho={K}/32: accuracy (%) mean over 45 cells, rule ({rule})")
        put(f"H1.fixed{K}.acc_{rule}", float(np.mean([ACC[("r11", f"fixed_m{K}", rule, c, s)] for c in CORR for s in SEEDS])), f"Fixed M={K}: accuracy (%) mean over 45 cells, rule ({rule})")
    for kind in ("gate_b", "random_gate"):
        m = f"{kind}_rho{K}"
        tier = "1b" if K in (2, 4) else "2e"
        if not have("r11", m):
            put(f"H1.rho{K}.{kind}.n_cells", n_have("r11", m), f"{m}: number of the 45 cells available (Tier {tier})")
            continue
        cs = [COST[("r11", m, c, s)] for c in CORR for s in SEEDS]
        put(f"H1.rho{K}.{kind}.normsop", float(np.mean([x["normsop"] for x in cs])), f"{m}: measured NormSOP, mean over 45 runs")
        put(f"H1.rho{K}.{kind}.adapt_pct", 100 * (1 - float(np.mean([x["m0"] for x in cs]))), f"{m}: % samples adapted (final_M > 0), mean over 45 runs")
        for rule in ("i", "ii"):
            put(f"H1.rho{K}.{kind}.acc_{rule}", float(np.mean([ACC[("r11", m, rule, c, s)] for c in CORR for s in SEEDS])), f"{m}: accuracy (%) mean over 45 cells, rule ({rule})")
            d, s = put_pair(f"H1.rho{K}.vs_{kind}.{rule}", g, m, rule, f"SOP-Cap(g_rho, rho={K}/32) - {m}")
            put(f"H1.rho{K}.vs_{kind}.{rule}.label", label(s["lo"]), f"SOP-Cap g_rho rho={K}/32 - {m}: three-category label, rule ({rule})")
        if have("r11", f"random_gate_rho{K}") and kind == "random_gate":
            for rule in ("i", "ii"):
                d, s = put_pair(f"H1.rho{K}.gateb_minus_random.{rule}", f"gate_b_rho{K}", f"random_gate_rho{K}", rule, f"gate-b rho={K}/32 - random gate rho={K}/32")
for rule in ("i", "ii"):
    ps = np.array([H1[(2, rule)]["p2"], H1[(4, rule)]["p2"]]); adj = holm(ps)
    for K, a in zip((2, 4), adj):
        s = H1[(K, rule)]
        put(f"H1.primary.rho{K}.{rule}.p_holm", float(a), f"H1 primary rho={K}/32 (SOP-Cap g_rho - Fixed M={K}): Holm-adjusted (m=2, rho=2 and 4) two-sided p, rule ({rule})")
        put(f"H1.primary.rho{K}.{rule}.verdict", "superior" if (a < 0.05 and s["mean"] > 0) else "not shown",
            f"H1 primary rho={K}/32: 'superior' iff Holm-adjusted p < 0.05 and mean > 0, else 'not shown', rule ({rule})")
    for K in (2, 4):
        prim = R[f"H1.primary.rho{K}.{rule}.verdict"] == "superior"
        ci0 = (f"H1.rho{K}.vs_random_gate.{rule}.lo" in R) and R[f"H1.rho{K}.vs_random_gate.{rule}.lo"] <= 0 <= R[f"H1.rho{K}.vs_random_gate.{rule}.hi"]
        rank = (f"H1.rho{K}.gateb_minus_random.{rule}.lo" in R) and R[f"H1.rho{K}.gateb_minus_random.{rule}.lo"] > 0
        put(f"H1.record.rho{K}.{rule}.view_concentration", bool(prim and ci0),
            f"rho={K}/32 record 'view 집중 효과': primary superior (Holm) AND CI of SOP-Cap g_rho - random gate contains 0, rule ({rule})")
        put(f"H1.record.rho{K}.{rule}.rank_effect", bool(rank), f"rho={K}/32 record '순위 효과': gate-b - random gate CI lower bound > 0, rule ({rule})")

# ================================================================== H2
H2P = {}
for key, b, delta in (("random", "random_gate_wc", 0.0), ("gateb", "gate_b_wc", -0.5)):
    for rule in ("i", "ii"):
        d, s = put_pair(f"H2.{key}.{rule}", SC, b, rule, f"H2: SOP-Cap 0.20 - {b}")
        tstat = (s["mean"] - delta) / s["se"]
        p1 = float(stats.t.sf(tstat, 14))
        put(f"H2.{key}.{rule}.p1", p1, f"H2 SOP-Cap 0.20 - {b}: one-sided paired t p-value for H0: mean <= {delta} (df=14), rule ({rule})")
        H2P[(key, rule)] = p1
    for rule in ("i", "ii"):
        put(f"H2.{b}.acc_{rule}", float(np.mean([ACC[("r11", b, rule, c, s)] for c in CORR for s in SEEDS])), f"{b}: accuracy (%) mean over 45 cells, rule ({rule})")
    cs = [COST[("r11", b, c, s)] for c in CORR for s in SEEDS]
    put(f"H2.{b}.normsop", float(np.mean([x["normsop"] for x in cs])), f"{b}: NormSOP mean over 45 runs")
    put(f"H2.{b}.adapt_pct", 100 * (1 - float(np.mean([x["m0"] for x in cs]))), f"{b}: % samples adapted (final_M > 0), mean over 45 runs")
for rule in ("i", "ii"):
    adj = holm(np.array([H2P[("random", rule)], H2P[("gateb", rule)]]))
    for key, a in zip(("random", "gateb"), adj):
        put(f"H2.{key}.{rule}.p_holm", float(a), f"H2 {key}: Holm-adjusted (m=2) one-sided p, rule ({rule})")
        put(f"H2.{key}.{rule}.holds", bool(a < 0.025), f"H2 {key}: hypothesis holds iff Holm-adjusted one-sided p < 0.025, rule ({rule})")

# ---- timing runs (T)
TIMING_M = ["rank_ensemble_sop_cap_0p20", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "no_adapt", "gate_b_wc", "random_gate_wc"]
TT = {}   # (m, c, rep) -> dict
STAGES = ["gate_fwd", "controller", "reload", "views", "adapt_fwd", "backward", "optimizer", "final_fwd"]
for rep in (1, 2):
    for m in TIMING_M:
        for c in CORR:
            p = f"{V5}/runs/timing/rep{rep}/seed0/{c}_{m}.csv"
            df = read(p); assert len(df) == 300
            st_ = [json.loads(x) for x in df["stage_ms"]]
            gate = np.array([x.get("gate_fwd", 0.0) for x in st_]); tot = df["total_time_ms"].to_numpy(float)
            meta = json.load(open(p[:-4] + ".json"))
            TT[(m, c, rep)] = dict(adapt=tot - gate, total=tot, stages={k: np.array([x.get(k, 0.0) for x in st_]) for k in STAGES},
                                   energy=meta["energy_mj"], fm=df["final_M"].to_numpy(int))
T_ad = {(m, c): float(np.mean([TT[(m, c, r)]["adapt"].mean() for r in (1, 2)])) for m in TIMING_M for c in CORR}
T_tot = {(m, c): float(np.mean([TT[(m, c, r)]["total"].mean() for r in (1, 2)])) for m in TIMING_M for c in CORR}
for m in TIMING_M:
    put(f"TIME.{m}.adapt_ms", float(np.mean([T_ad[(m, c)] for c in CORR])),
        f"timing runs (seed 0, first 300 samples, 15 corruptions, 2 reps): adaptation wall-clock per sample (ms) = total_time_ms - stage gate_fwd; sample mean per run, mean of the 2 reps, mean over 15 corruptions; {m}")
    put(f"TIME.{m}.total_ms", float(np.mean([T_tot[(m, c)] for c in CORR])), f"timing runs: total wall-clock per sample (ms, incl. gate forward), same averaging; {m}")
    allad = np.concatenate([TT[(m, c, r)]["adapt"] for c in CORR for r in (1, 2)])
    alltot = np.concatenate([TT[(m, c, r)]["total"] for c in CORR for r in (1, 2)])
    for q in (50, 95, 99):
        put(f"TIME.{m}.total_p{q}", float(np.percentile(alltot, q)), f"timing runs: p{q} of per-sample total time (ms), pooled 15 x 300 x 2 samples (numpy percentile, linear); {m}")
        put(f"TIME.{m}.adapt_p{q}", float(np.percentile(allad, q)), f"timing runs: p{q} of per-sample adaptation time (ms), pooled; {m}")
    for k in STAGES:
        put(f"TIME.{m}.stage.{k}", float(np.mean([np.mean([TT[(m, c, r)]["stages"][k].mean() for r in (1, 2)]) for c in CORR])),
            f"timing runs: mean per-sample time (ms) of stage '{k}' (0 when absent), averaged like adapt_ms; {m}")
for key, b in (("random", "random_gate_wc"), ("gateb", "gate_b_wc")):
    ratio = R[f"TIME.{b}.adapt_ms"] / R["TIME.rank_ensemble_sop_cap_0p20.adapt_ms"] - 1
    put(f"H2.{key}.mismatch_T", ratio, f"(T) timing-run adaptation wall-clock of {b} / SOP-Cap 0.20 - 1")
# ---- accuracy runs (R): per-sample total - mean total of the same (corruption, seed) No Adapt run
def r_adapt(m, c, s):
    a = read(f"{V5}/runs/r11/seed{s}/{c}_{m}.csv")["total_time_ms"].to_numpy(float)
    na = read(f"{V5}/runs/r11/seed{s}/{c}_no_adapt.csv")["total_time_ms"].to_numpy(float).mean()
    return float((a - na).mean())
for m in ("rank_ensemble_sop_cap_0p20", "gate_b_wc", "random_gate_wc", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8"):
    put(f"TIME_R.{m}.adapt_ms", float(np.mean([r_adapt(m, c, s) for c in CORR for s in SEEDS])),
        f"(R) accuracy runs (1000 samples, 45 runs, view-SOP hook on): per-sample total_time_ms minus the mean total_time_ms of the same (corruption, seed) No Adapt run, sample mean per run, mean over 45 runs; {m}")
for key, b in (("random", "random_gate_wc"), ("gateb", "gate_b_wc")):
    ratio = R[f"TIME_R.{b}.adapt_ms"] / R["TIME_R.rank_ensemble_sop_cap_0p20.adapt_ms"] - 1
    put(f"H2.{key}.mismatch_R", ratio, f"(R) accuracy-run adaptation wall-clock of {b} / SOP-Cap 0.20 - 1")
    put(f"H2.{key}.cost_mismatch", bool(abs(R[f"H2.{key}.mismatch_T"]) > 0.10 or abs(ratio) > 0.10), f"H2 {key}: cost mismatch flag = |T ratio| > 10% or |R ratio| > 10%")


# ---- 5.3 auxiliary curves
def curve_diff(xs_by_c, sc_x_by_c, key, desc, include_na=True, clip=False):
    """xs_by_c[c] = {M: t}; acc rule (i) seed-means; returns per-corruption acc_SOPCap - curve(x)."""
    out, nout = [], 0
    for c in CORR:
        pts = [(xs_by_c[c][M], seedmean("r11", f"fixed_m{M}", "i", c)) for M in (2, 4, 6, 8)]
        if include_na:
            pts = [(0.0, seedmean("r11", "no_adapt", "i", c))] + pts
        pts.sort()
        x = sc_x_by_c[c]; t = np.array([p[0] for p in pts]); a = np.array([p[1] for p in pts])
        if x < t[0] or x > t[-1]:
            nout += 1
            if clip:
                y = a[0] if x < t[0] else a[-1]
            else:
                i0, i1 = (0, 1) if x < t[0] else (len(t) - 2, len(t) - 1)
                y = a[i0] + (a[i1] - a[i0]) * (x - t[i0]) / (t[i1] - t[i0])
        else:
            y = float(np.interp(x, t, a))
        out.append(seedmean("r11", SC, "i", c) - y)
    s = summ(out)
    for k in ("mean", "lo", "hi"):
        put(f"{key}.{k}", s[k], f"{desc}: SOP-Cap 0.20 accuracy minus curve(x) per corruption (rule (i), seed means), {k} over 15 corruptions (95% CI t df=14)")
    put(f"{key}.n_out", nout, f"{desc}: number of corruptions whose SOP-Cap x lies outside the curve's x-range")
    return out


xs_t = {c: {M: T_ad[(f"fixed_m{M}", c)] for M in (2, 4, 6, 8)} for c in CORR}
x_sc = {c: T_ad[(SC, c)] for c in CORR}
curve_diff(xs_t, x_sc, "AUX.wc", "wall-clock curve with No Adapt point (t=0)")
curve_diff(xs_t, x_sc, "AUX.wc_S1", "S1: wall-clock curve without No Adapt point (extrapolate outside)", include_na=False)
curve_diff(xs_t, x_sc, "AUX.wc_S2", "S2: wall-clock curve without No Adapt, x outside clipped to the end point", include_na=False, clip=True)
x_sc_tot = {c: T_tot[(SC, c)] for c in CORR}
curve_diff(xs_t, x_sc_tot, "AUX.wc_total", "descriptive: x = SOP-Cap total time incl. initial forward; Fixed M points keep adaptation time (total - gate_fwd); No Adapt t=0")


def curve_diff_morder(xs_by_c, sc_x_by_c, key, desc, include_na=True, clip=False):
    """Sensitivity (added after the verifier noted that t is not monotone in M): polyline kept in M order
    (No Adapt, M2, M4, M6, M8); below the first point extrapolate with its first segment or clip to it, above M8 use (M6, M8)
    or clip to M8. x inside the M-ordered range is not expected here (asserted)."""
    out, nout = [], 0
    for c in CORR:
        pts = [(xs_by_c[c][M], seedmean("r11", f"fixed_m{M}", "i", c)) for M in (2, 4, 6, 8)]
        if include_na:
            pts = [(0.0, seedmean("r11", "no_adapt", "i", c))] + pts
        x = sc_x_by_c[c]
        lo_t = min(p[0] for p in pts[1:]) if include_na else None
        if include_na and x <= lo_t:            # between No Adapt (t=0) and the M2 point along the M-ordered polyline
            (t0, a0), (t1, a1) = pts[0], pts[1]
            y = a0 + (a1 - a0) * (x - t0) / (t1 - t0)
        elif not include_na and x < min(p[0] for p in pts):
            nout += 1
            (t0, a0), (t1, a1) = pts[0], pts[1]
            y = a0 if clip else a0 + (a1 - a0) * (x - t0) / (t1 - t0)
        elif x > max(p[0] for p in pts):
            nout += 1
            (t0, a0), (t1, a1) = pts[-2], pts[-1]
            y = a1 if clip else a0 + (a1 - a0) * (x - t0) / (t1 - t0)
        else:
            raise AssertionError((key, c, x, pts))
        out.append(seedmean("r11", SC, "i", c) - y)
    s = summ(out)
    for k in ("mean", "lo", "hi"):
        put(f"{key}.{k}", s[k], f"{desc} (M-order polyline sensitivity): SOP-Cap 0.20 accuracy minus curve(x), {k} over 15 corruptions")
    put(f"{key}.n_out", nout, f"{desc} (M-order): number of corruptions outside the range")


curve_diff_morder(xs_t, x_sc, "AUX.wc_Morder", "wall-clock curve with No Adapt point")
curve_diff_morder(xs_t, x_sc, "AUX.wc_S1_Morder", "S1 without No Adapt, extrapolate with (M2, M4)", include_na=False)
curve_diff_morder(xs_t, x_sc, "AUX.wc_S2_Morder", "S2 without No Adapt, clip to M2 / M8", include_na=False, clip=True)
curve_diff_morder(xs_t, x_sc_tot, "AUX.wc_total_Morder", "x = SOP-Cap total time incl. initial forward")
nonmono = sum(1 for c in CORR if not all(xs_t[c][a] <= xs_t[c][b] for a, b in ((2, 4), (4, 6), (6, 8))))
put("AUX.t_nonmonotone_corruptions", nonmono, "number of corruptions whose timing-run adaptation wall-clock is not non-decreasing in M (2, 4, 6, 8)")
# energy
EN = {(m, c): float(np.mean([(TT[(m, c, r)]["energy"] - TT[("no_adapt", c, r)]["energy"]) / 300 for r in (1, 2)])) for m in TIMING_M for c in CORR}
for m in TIMING_M:
    put(f"ENERGY.{m}.mj", float(np.mean([EN[(m, c)] for c in CORR])), f"NVML adaptation energy per sample (mJ) = (run energy - same rep/corruption No Adapt energy)/300, mean of 2 reps, mean over 15 corruptions; {m}")
curve_diff({c: {M: EN[(f"fixed_m{M}", c)] for M in (2, 4, 6, 8)} for c in CORR}, {c: EN[(SC, c)] for c in CORR}, "AUX.energy", "energy curve with No Adapt point (x=0)")
# analytic model
AC = json.load(open(f"{V5}/analytic_cost.json"))
CB, P = AC["C_bwd_per_view"], AC["P"]


def analytic_cost(m, c, s):
    df = read(f"{V5}/runs/r11/seed{s}/{c}_{m}.csv")
    fm = df["final_M"].to_numpy(float)
    vs = df["view_sop_total"].fillna(0).to_numpy(float)
    prox = df["sop_proxy_total"].to_numpy(float)
    return float(np.mean(vs + fm * CB + (fm > 0) * (4 * P + prox)))


AN = {(m, c): float(np.mean([analytic_cost(m, c, s) for s in SEEDS])) for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", SC) for c in CORR}
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", SC):
    put(f"ANALYTIC.{m}.cost", float(np.mean([AN[(m, c)] for c in CORR])),
        f"analytic per-sample cost = sum of measured view SOP + M*C_bwd + [M>0]*(4P + proxy SOP), C_bwd = {CB}, P = {P}; mean over samples, seeds, corruptions; {m}")
curve_diff({c: {M: AN[(f"fixed_m{M}", c)] for M in (2, 4, 6, 8)} for c in CORR}, {c: AN[(SC, c)] for c in CORR}, "AUX.analytic", "analytic-cost curve with No Adapt point (x=0)")

# ================================================================== H3 BNTT
BT = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b", "random_alloc", "sopcap_020", "fixed_m32"]
for m in BT:
    for rule in RULES:
        sm = [float(np.mean([ACC[("bntt", m, rule, c, s)] for c in CORR])) for s in SEEDS]
        put(f"H3.{m}.acc_{rule}", float(np.mean(sm)), f"BNTT 3090 Ti {m}: accuracy (%) mean over 45 cells, rule ({rule})")
        put(f"H3.{m}.sd_{rule}", float(np.std(sm, ddof=1)), f"BNTT 3090 Ti {m}: SD of 3 seed-wise 15-corruption means, rule ({rule})")
    cs = [COST[("bntt", m, c, s)] for c in CORR for s in SEEDS]
    put(f"H3.{m}.normsop", float(np.mean([x["normsop"] for x in cs])), f"BNTT 3090 Ti {m}: NormSOP mean over 45 runs")
    put(f"H3.{m}.avg_M", float(np.mean([x["avg_M"] for x in cs])), f"BNTT 3090 Ti {m}: mean final_M")
    put(f"H3.{m}.m0_pct", 100 * float(np.mean([x["m0"] for x in cs])), f"BNTT 3090 Ti {m}: % samples final_M = 0")
for key, b, kind in (("m6", "fixed_m6", "sup"), ("m8", "fixed_m8", "ni"), ("m2", "fixed_m2", None), ("m4", "fixed_m4", None), ("space", "fixed_m32", None),
                     ("random", "random_alloc", None), ("gateb", "gate_b", None), ("noadapt", "no_adapt", None)):
    for rule in ("i", "ii"):
        d, s = put_pair(f"H3.sopcap_minus_{key}.{rule}", "sopcap_020", b, rule, f"BNTT 3090 Ti: SOP-Cap 0.20 - {b}", arch_a="bntt")
        put(f"H3.sopcap_minus_{key}.{rule}.label", label(s["lo"]), f"BNTT SOP-Cap 0.20 - {b}: three-category label, rule ({rule})")
        if kind == "sup":
            put(f"H3.primary.m6.{rule}.verdict", "superior" if s["lo"] > 0 else "not shown", f"H3 (1) SOP-Cap - Fixed M=6: 'superior' iff CI lower > 0, rule ({rule})")
        if kind == "ni":
            put(f"H3.primary.m8.{rule}.verdict", "non-inferior" if s["lo"] >= -0.5 else "not shown", f"H3 (2) SOP-Cap - Fixed M=8: 'non-inferior' iff CI lower >= -0.5, rule ({rule})")

# ================================================================== SPACE equivalence and transitions
d = np.array([ACC[("r11", "fixed_m32", "ii", c, 0)] - ACC[("r11", "space_orig", "ii", c, 0)] for c in CORR])
s = summ(d)
for k in ("mean", "lo", "hi"):
    put(f"SPACEQ.{k}", s[k], f"SPACE equivalence: runner fixed_m32 seed 0 rule (ii) - original script seed 0 (pred_after == label), {k} over 15 corruptions (95% CI t df=14)")
put("SPACEQ.se", s["se"], "SPACE equivalence: SE of the 15 per-corruption differences")
put("SPACEQ.wlt", s["wlt"], "SPACE equivalence: [runner>orig, runner<orig, equal] over corruptions")
for c, x in zip(CORR, d):
    put(f"SPACEQ.{c}", float(x), f"SPACE equivalence, {c}: runner - original, rule (ii), seed 0 (pp)")
    a = read(f"{V5}/runs/r11/seed0/{c}_fixed_m32.csv"); b = read(f"{V5}/runs/space_orig/seed0/{c}.csv")
    pa = np.where(v5_silent(a), 0, a["pred_after"].to_numpy(int))
    put(f"SPACEQ.agree.{c}", int(np.sum(pa == b["pred_after"].to_numpy(int))), f"SPACE equivalence, {c}: rows where runner rule-(ii) prediction equals original prediction (of 1000)")


def transitions(arch, m, rule):
    cnt = dict(CC=0, CW=0, WC=0, WW=0); nad = 0
    for c in CORR:
        for s_ in SEEDS:
            df = read(f"{V5}/runs/{'r11' if arch == 'r11' else 'bntt'}/seed{s_}/{c}_{m}.csv")
            lab = df["label"].to_numpy(int)
            res = []
            for when in ("before", "after"):
                sil = v5_silent(df, when); pr = df[f"pred_{when}"].to_numpy(int)
                res.append((pr == lab) & ~sil if rule == "i" else np.where(sil, lab == 0, pr == lab))
            b0, a0 = res
            cnt["CC"] += int(np.sum(b0 & a0)); cnt["CW"] += int(np.sum(b0 & ~a0)); cnt["WC"] += int(np.sum(~b0 & a0)); cnt["WW"] += int(np.sum(~b0 & ~a0))
            nad += int(np.sum(df["final_M"].to_numpy(int) > 0))
    return cnt, nad


for m in ("fixed_m32", SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc"):
    for rule in ("i", "ii"):
        cnt, nad = transitions("r11", m, rule)
        for k, v in cnt.items():
            put(f"TRANS.{m}.{rule}.{k}", v, f"own-prediction transitions over 45,000 samples (pre-adaptation vs final prediction, both scored with rule ({rule})): count {k}; {m}")
        put(f"TRANS.{m}.{rule}.adapted", nad, f"{m}: number of samples with final_M > 0 over 45,000")
        put(f"TRANS.{m}.{rule}.net", cnt["WC"] - cnt["CW"], f"{m}: WC - CW, rule ({rule})")
        put(f"TRANS.{m}.{rule}.net_per_1k", 1000 * (cnt["WC"] - cnt["CW"]) / nad, f"{m}: (WC - CW) per 1000 adapted samples, rule ({rule})")
        put(f"TRANS.{m}.{rule}.cw_share", 100 * cnt["CW"] / (cnt["CW"] + cnt["WC"]), f"{m}: 100*CW/(CW+WC), rule ({rule})")

# ================================================================== cross-GPU
for m in ("no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32", "gate_low_entropy_m8", "gate_high_entropy_m8"):
    for rule in (("ii",) if m == "fixed_m32" else ("i", "ii")):
        d, s = pair(m, m, rule, arch_a="r11", arch_b="g4090")
        for k in ("mean", "lo", "hi"):
            put(f"XGPU.4090.{m}.{rule}.{k}", s[k], f"cross-GPU ResNet11 {m}: 3090 Ti - RTX 4090 (past runs), 15-corruption unit, {k}, rule ({rule}); 4090 rule (i) uses margin_after == 0 as silent")
        put(f"XGPU.4090.{m}.{rule}.maxabs", float(np.max(np.abs([ACC[("r11", m, rule, c, s_)] - ACC[("g4090", m, rule, c, s_)] for c in CORR for s_ in SEEDS]))),
            f"cross-GPU ResNet11 {m}: largest |3090 Ti - 4090| over the 45 cells (pp), rule ({rule})")
for rule in ("i", "ii"):
    vals = [ACC[("r11", SC, rule, c, s_)] - ACC[("s4", SC, rule, c, s_)] for c in CORR for s_ in SEEDS]
    put(f"XGPU.s4.{SC}.{rule}.mean", float(np.mean(vals)), f"cross-GPU SOP-Cap 0.20: 3090 Ti - server4 RTX 3090, mean over 45 cells (pp), rule ({rule})")
    put(f"XGPU.s4.{SC}.{rule}.maxabs", float(np.max(np.abs(vals))), f"cross-GPU SOP-Cap 0.20: largest |3090 Ti - server4 3090| over 45 cells, rule ({rule})")
for arch, nm in (("b4090", "4090"), ("bs4", "s4")):
    for m in BN_OLD:
        cells = [(c, s_) for c in CORR for s_ in SEEDS if (arch, m, "ii", c, s_) in ACC]
        put(f"XGPU.bntt_{nm}.{m}.n", len(cells), f"BNTT {m}: number of (corruption, seed) cells present in the past {nm} runs")
        if not cells:
            continue
        for rule in ("i", "ii"):
            v = [ACC[("bntt", m, rule, c, s_)] - ACC[(arch, m, rule, c, s_)] for c, s_ in cells]
            put(f"XGPU.bntt_{nm}.{m}.{rule}.mean", float(np.mean(v)), f"BNTT {m}: 3090 Ti - past {nm} run, mean over the common cells (pp), rule ({rule}); past runs use margin_after == 0 as silent")
            put(f"XGPU.bntt_{nm}.{m}.{rule}.maxabs", float(np.max(np.abs(v))), f"BNTT {m}: largest |3090 Ti - past {nm}| over the common cells, rule ({rule})")

# ================================================================== view SOP / proxy (full stream), backward
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC):
    rr = []
    num = den = 0.0
    for c in CORR:
        for s_ in SEEDS:
            df = read(f"{V5}/runs/r11/seed{s_}/{c}_{m}.csv"); ad = df["final_M"].to_numpy(int) > 0
            a = df.loc[ad, "view_sop_total"].to_numpy(float).sum(); b = (df.loc[ad, "final_M"].to_numpy(float) * df.loc[ad, "sop_proxy_total"].to_numpy(float)).sum()
            rr.append(a / b); num += a; den += b
    put(f"VSOP.{m}.ratio", num / den, f"measured view SOP / proxy: sum(view_sop_total) / sum(final_M*proxy) over adapted samples of all 45 runs (1000 samples each); {m}")
    put(f"VSOP.{m}.run_min", float(min(rr)), f"measured/proxy per-run ratio, smallest over 45 runs; {m}")
    put(f"VSOP.{m}.run_max", float(max(rr)), f"measured/proxy per-run ratio, largest over 45 runs; {m}")
for M in (8, 16, 32):
    num = den = 0.0
    for c in CORR:
        for s_ in SEEDS:
            df = read(f"{V5}/runs/r11/seed{s_}/{c}_{SC}.csv"); sel = df["final_M"].to_numpy(int) == M
            num += df.loc[sel, "view_sop_total"].to_numpy(float).sum(); den += (M * df.loc[sel, "sop_proxy_total"].to_numpy(float)).sum()
    put(f"VSOP.sopcap_M{M}.ratio", num / den, f"SOP-Cap 0.20: measured/proxy over samples with final_M = {M} (all 45 runs)")

# conv input sizes n_l (CPU forward hook on the ResNet11 definition)
sys.path.insert(0, f"{ROOT}/SPACE/cifar10/r11")
import torch  # noqa: E402
from model import ResNet11  # noqa: E402
_net = ResNet11().eval(); NL = {}
for n_, mod in _net.named_modules():
    if isinstance(mod, torch.nn.Conv2d):
        mod.register_forward_hook(lambda mod, inp, out, n_=n_: NL.__setitem__(n_, int(inp[0][0].numel())))
with torch.no_grad():
    _net(torch.zeros(1, 3, 32, 32))
LAYERS = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52"]
MAC = AC["per_layer_forward_mac"]; T_ = AC["T"]
KAP = {l: (1 if l == "cnn11" else 2) for l in LAYERS}
B_dense = T_ * sum(KAP[l] * MAC[l] for l in LAYERS)
put("BWD.B_dense", float(B_dense), "backward dense MAC per view B = T * sum_l kappa_l * MAC_l (kappa: cnn11 1, other conv 2)")
for l in LAYERS:
    put(f"BWD.n.{l}", NL[l], f"input tensor element count of conv layer {l} per image per timestep (CPU forward hook)")
BW = {}
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC):
    nnz_tot = defaultdict(float); Msum = Fsum = Frsum = Bsop = 0.0; per_c = {}
    for c in CORR:
        cF = cB = cFr = 0.0
        for s_ in SEEDS:
            df = read(f"{V5}/runs/r11/seed{s_}/{c}_{m}.csv"); ad = df["final_M"].to_numpy(int) > 0
            for js, M, vs in zip(df.loc[ad, "conv_in_nnz"], df.loc[ad, "final_M"].to_numpy(float), df.loc[ad, "view_sop_total"].to_numpy(float)):
                z = json.loads(js)
                b = sum(KAP[l] * MAC[l] * z[l] / NL[l] for l in LAYERS)          # = M * B_SOP of this sample
                fr = sum(MAC[l] * z[l] / NL[l] for l in LAYERS)                  # = M * F_r
                for l in LAYERS:
                    nnz_tot[l] += z[l]
                Msum += M; Fsum += vs; Frsum += fr; Bsop += b; cF += vs; cB += b; cFr += fr
        per_c[c] = (cB / cF, cB / cFr)
    BW[m] = dict(Bsop=Bsop, F=Fsum, Fr=Frsum, M=Msum, nnz=dict(nnz_tot))
    put(f"BWD.{m}.Bsop_over_F", Bsop / Fsum, f"backward SOP conversion: sum_samples(M*B_SOP) / sum_samples(measured view SOP) over adapted samples of 45 runs; {m}")
    put(f"BWD.{m}.Bsop_over_Fr", Bsop / Frsum, f"backward SOP conversion: sum(M*B_SOP) / sum(M*F_r), F_r = T*sum_l r_l*MAC_l (conv layers only); {m}")
    put(f"BWD.{m}.B_over_F", Msum * B_dense / Fsum, f"dense backward: sum(M)*B / sum(measured view SOP); {m}")
    put(f"BWD.{m}.Bsop_per_view", Bsop / Msum, f"mean B_SOP per view = sum(M*B_SOP)/sum(M); {m}")
    put(f"BWD.{m}.F_per_view", Fsum / Msum, f"mean measured forward SOP per view = sum(view SOP)/sum(M); {m}")
    for l in LAYERS:
        put(f"BWD.{m}.r.{l}", nnz_tot[l] / (NL[l] * T_ * Msum), f"firing rate r_l of the input of {l} = sum conv_in_nnz / (n_l * T * sum M) over adapted samples; {m}")
    if m == SC:
        for c in CORR:
            put(f"BWD.sopcap.percorr.{c}.Bsop_over_F", per_c[c][0], f"SOP-Cap 0.20, {c}: sum(M*B_SOP)/sum(view SOP) over adapted samples of 3 seeds")
for m in BW:
    tot = (BW[m]["F"] + BW[m]["Bsop"]) / 45000
    put(f"BWD.{m}.fwd_bwd_per_sample", tot, f"(measured forward view SOP + converted backward SOP) per sample (all 45,000 samples incl. M=0); {m}")
    put(f"BWD.{m}.bwd_per_sample", BW[m]["Bsop"] / 45000, f"converted backward SOP (M*B_SOP) per sample over all 45,000 samples; {m}")
for m in BW:
    put(f"BWD.{m}.fwd_bwd_rel_sopcap", R[f"BWD.{m}.fwd_bwd_per_sample"] / R[f"BWD.{SC}.fwd_bwd_per_sample"], f"(forward+backward SOP per sample) of {m} / that of SOP-Cap 0.20")

# ================================================================== cap activity and per-corruption results
for m in (SC,) + tuple(f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)):
    for c in CORR:
        put(f"CAP.{m}.{c}", 100 * float(np.mean([COST[("r11", m, c, s_)]["capped"] for s_ in SEEDS])), f"% samples with was_capped, {m}, {c}, mean of 3 seeds")
    put(f"CAP.{m}.all", 100 * float(np.mean([COST[("r11", m, c, s_)]["capped"] for c in CORR for s_ in SEEDS])), f"% samples with was_capped, {m}, mean over 45 runs")
PERC = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32", "gate_b_wc", "random_gate_wc", "sopcap_g_rho2", "sopcap_g_rho4"]
for m in PERC:
    for c in CORR:
        put(f"PERC.{m}.{c}", seedmean("r11", m, "i", c), f"ResNet11 3090 Ti {m}, {c}: rule (i) accuracy, mean of 3 seeds")
for m in BT:
    for c in CORR:
        put(f"PERC_BNTT.{m}.{c}", seedmean("bntt", m, "i", c), f"BNTT 3090 Ti {m}, {c}: rule (i) accuracy, mean of 3 seeds")

# ================================================================== Tier 2 (descriptive)
WIN = ["online_q50_buffer128", "online_q50_buffer256", "online_q50_cumulative", "online_q50_rank_ensemble"]
for m in WIN:
    put(f"T2F.{m}.n_cells", n_have("r11", m), f"Tier 2f {m}: number of the 45 cells available")
    if have("r11", m):
        for rule in ("i", "ii"):
            put(f"T2F.{m}.acc_{rule}", float(np.mean([ACC[("r11", m, rule, c, s_)] for c in CORR for s_ in SEEDS])), f"Tier 2f {m}: accuracy mean over 45 cells, rule ({rule})")
            put_pair(f"T2F.sopcap_minus_{m}.{rule}", SC, m, rule, f"Tier 2f (descriptive): SOP-Cap 0.20 - {m}")
        put(f"T2F.{m}.normsop", float(np.mean([COST[("r11", m, c, s_)]["normsop"] for c in CORR for s_ in SEEDS])), f"Tier 2f {m}: NormSOP mean over 45 runs")
for K in (2, 4, 8):
    m = f"sopcap_rho{K}"
    put(f"T2G.{m}.n_cells", n_have("bntt", m), f"Tier 2g BNTT {m}: number of the 45 cells available")
    if have("bntt", m):
        for rule in ("i", "ii"):
            put(f"T2G.{m}.acc_{rule}", float(np.mean([ACC[("bntt", m, rule, c, s_)] for c in CORR for s_ in SEEDS])), f"Tier 2g BNTT {m}: accuracy mean over 45 cells, rule ({rule})")
            put_pair(f"T2G.{m}_minus_m{K}.{rule}", m, f"fixed_m{K}", rule, f"Tier 2g (descriptive) BNTT: SOP-Cap rho={K}/32 - Fixed M={K}", arch_a="bntt")
        put(f"T2G.{m}.normsop", float(np.mean([COST[("bntt", m, c, s_)]["normsop"] for c in CORR for s_ in SEEDS])), f"Tier 2g BNTT {m}: NormSOP mean over 45 runs")
# 2h continuous stream
ST = {}
for m in ("rank_ensemble_sop_cap_0p20", "fixed_m6"):
    for s_ in SEEDS:
        p = f"{V5}/runs/stream/seed{s_}/stream15_{m}.csv"
        if os.path.exists(p):
            ST[(m, s_)] = read(p)
put("T2H.n_runs", len(ST), "Tier 2h continuous stream: number of the 6 runs available")
if len(ST) == 6:
    for (m, s_), df in ST.items():
        assert len(df) == 15000
    seg = {}
    for m in ("rank_ensemble_sop_cap_0p20", "fixed_m6"):
        for rule in ("i", "ii"):
            for k, c in enumerate(CORR):
                v = []
                for s_ in SEEDS:
                    df = ST[(m, s_)].iloc[k * 1000:(k + 1) * 1000]
                    v.append(score(df, "after", v5_silent(df))[rule])
                seg[(m, rule, c)] = float(np.mean(v))
            put(f"T2H.{m}.acc_{rule}", float(np.mean([seg[(m, rule, c)] for c in CORR])), f"Tier 2h {m}: accuracy over the 15,000-sample stream, mean of 3 seeds, rule ({rule})")
        put(f"T2H.{m}.normsop", float(np.mean([cost_of(ST[(m, s_)])["normsop"] for s_ in SEEDS])), f"Tier 2h {m}: NormSOP over the whole stream, mean of 3 seeds")
    for rule in ("i", "ii"):
        d = np.array([seg[("rank_ensemble_sop_cap_0p20", rule, c)] - seg[("fixed_m6", rule, c)] for c in CORR]); s = summ(d)
        for k in ("mean", "lo", "hi"):
            put(f"T2H.sopcap_minus_m6.{rule}.{k}", s[k], f"Tier 2h (descriptive): SOP-Cap 0.20 - Fixed M=6 per 1000-sample segment (seed means), {k} over 15 segments, rule ({rule})")
        put(f"T2H.sopcap_minus_m6.{rule}.wlt", s["wlt"], f"Tier 2h: W/L/T over the 15 segments, rule ({rule})")
    # identity check: first 1000 stream rows vs Tier 1a gaussian_noise runs (same seed)
    for m in ("rank_ensemble_sop_cap_0p20", "fixed_m6"):
        same = 0
        for s_ in SEEDS:
            a = ST[(m, s_)].iloc[:1000]; b = read(f"{V5}/runs/r11/seed{s_}/gaussian_noise_{m}.csv")
            same += int(np.sum((a["final_M"].to_numpy() == b["final_M"].to_numpy()) & (a["pred_after"].to_numpy() == b["pred_after"].to_numpy())))
        put(f"T2H.check.{m}.first1000_identical", same, f"Tier 2h check {m}: rows (of 3000) in the first 1000 stream samples whose final_M and pred_after equal the Tier 1a gaussian_noise run of the same seed")

# ================================================================== EXTRA (user request 2026-11-28, descriptive, no verdicts)
for K in (2, 4):
    for rule in ("i", "ii"):
        d, s_ = put_pair(f"EXTRA.bntt_m{K}_minus_noadapt.{rule}", f"fixed_m{K}", "no_adapt", rule, f"EXTRA BNTT 3090 Ti: Fixed M={K} - No Adapt", arch_a="bntt")
    for c, x in zip(CORR, pair(f"fixed_m{K}", "no_adapt", "i", arch_a="bntt")[0]):
        put(f"EXTRA.bntt_m{K}_minus_noadapt.pc.{c}", float(x), f"EXTRA BNTT Fixed M={K} - No Adapt, {c}: seed-mean difference (pp), rule (i)")
for rule in ("ii",):
    for key, b_ in (("sopcap_minus_space_orig", "space_orig"), ("sopcap_minus_runner_space", "fixed_m32")):
        d = np.array([ACC[("r11", SC, rule, c, 0)] - ACC[("r11", b_, rule, c, 0)] for c in CORR]); s_ = summ(d)
        for k in ("mean", "se", "lo", "hi"):
            put(f"EXTRA.r11s0.{key}.{k}", s_[k], f"EXTRA ResNet11 seed 0 only, rule (ii): SOP-Cap 0.20 - {b_}, {k} over 15 corruptions (95% CI t df=14)")
        put(f"EXTRA.r11s0.{key}.wlt", s_["wlt"], f"EXTRA ResNet11 seed 0, rule (ii): SOP-Cap 0.20 - {b_}, W/L/T over corruptions")
        for c, x in zip(CORR, d):
            put(f"EXTRA.r11s0.{key}.pc.{c}", float(x), f"EXTRA ResNet11 seed 0 rule (ii) SOP-Cap 0.20 - {b_}, {c} (pp)")
    for m in (SC, "fixed_m32", "space_orig"):
        put(f"EXTRA.r11s0.acc_ii.{m}", float(np.mean([ACC[("r11", m, "ii", c, 0)] for c in CORR])), f"EXTRA ResNet11 seed 0: 15-corruption mean accuracy, rule (ii); {m}")
for m in BW:
    put(f"EXTRA.rbar.{m}", BW[m]["Bsop"] / (BW[m]["M"] * B_dense), f"EXTRA kappa*MAC-weighted mean conv-input firing rate = sum(M*B_SOP) / (sum(M)*B) over adapted samples of 45 runs; {m}")
# forward definition decomposition: F (spike x fan-out of the LIF output, ViewSopCounter) vs F_r (nnz_l * MAC_l / n_l per conv)
_mods = dict(_net.named_modules())
CW = {l: float(_mods[l].out_channels * _mods[l].kernel_size[0] * _mods[l].kernel_size[1]) for l in LAYERS}
EDGES = [("input->cnn11", None, ["cnn11"]), ("lif11->avgpool->if1->cnn21+shortcut1", "lif11", ["cnn21", "shortcut1.0"]), ("lif21->cnn22", "lif21", ["cnn22"]),
         ("lif2->cnn31+shortcut2(s2)", "lif2", ["cnn31", "shortcut2.0"]), ("lif31->cnn32(s2)", "lif31", ["cnn32"]), ("lif3->cnn41+shortcut3", "lif3", ["cnn41", "shortcut3.0"]),
         ("lif41->cnn42", "lif41", ["cnn42"]), ("lif4->cnn51(+avgpool shortcut4)", "lif4", ["cnn51"]), ("lif51->cnn52(s2)", "lif51", ["cnn52"]),
         ("lif5->fc0", "lif5", []), ("lif6->fc1", "lif6", [])]
put("EXTRA.fwd.edges", [e[0] for e in EDGES], "EXTRA forward decomposition: edge names (source spike tensor -> layers it feeds)")
CPU = json.load(open(f"{OUT}/fwd_decomp_cpu.json"))
FTOT = FRTOT = 0.0
for name, src, tg in EDGES:
    F = 0.0 if src is None else float(CPU["spikes"][src]) * sum(CW[l] for l in tg) if tg else float(CPU["spikes"][src]) * {"lif5": 1024.0, "lif6": 10.0}[src]
    Fr = sum(float(CPU["conv_nnz"][l]) * MAC[l] / NL[l] for l in tg)
    put(f"EXTRA.fwd_cpu.{name}.F", F, f"EXTRA CPU subset (analysis/fwd_decomp_cpu.json spikes/conv_nnz): F of edge {name} = source spikes x fan-out (fc0 out 1024, fc1 out 10)")
    put(f"EXTRA.fwd_cpu.{name}.Fr", Fr, f"EXTRA CPU subset: F_r of edge {name} = sum over its conv targets of nnz_l*MAC_l/n_l")
    FTOT += F; FRTOT += Fr
put("EXTRA.fwd_cpu.F_total", FTOT, "EXTRA CPU subset: sum of edge F (equals the counter total F_counter_total in fwd_decomp_cpu.json)")
put("EXTRA.fwd_cpu.Fr_total", FRTOT, "EXTRA CPU subset: sum of edge F_r")
put("EXTRA.fwd_cpu.F_over_Fr", FTOT / FRTOT, "EXTRA CPU subset: F_total / F_r_total")
put("EXTRA.fwd_cpu.counter_equals_parts", bool(abs(CPU["F_counter_total"] - FTOT) < 1e-6 * FTOT), "EXTRA CPU subset: counter total F equals the sum of edge F (relative 1e-6)")
put("EXTRA.fwd_cpu.lif11_over_if1", float(CPU["spikes"]["lif11"]) / float(CPU["spikes"]["if1"]), "EXTRA CPU subset: lif11 spike count / if1 spike count (if1 output = cnn21 input)")
# logs (45 runs): edges whose source spikes equal a logged conv-input nnz; lif11, lif5, lif6 are not logged -> residual
for m in (SC, "fixed_m8"):
    Z = BW[m]["nnz"]; known = 0.0
    for name, src, tg in EDGES:
        if src in ("lif21", "lif2", "lif31", "lif3", "lif41", "lif4", "lif51"):
            F = Z[tg[0]] * sum(CW[l] for l in tg); known += F
            put(f"EXTRA.fwd_log.{m}.{name}.F", F, f"EXTRA logs (adapted samples of 45 runs): F of edge {name} = nnz(first target conv) x fan-out; {m}")
        put(f"EXTRA.fwd_log.{m}.{name}.Fr", sum(Z[l] * MAC[l] / NL[l] for l in tg), f"EXTRA logs: F_r of edge {name}; {m}")
    put(f"EXTRA.fwd_log.{m}.residual_F", BW[m]["F"] - known, f"EXTRA logs: logged F total minus the F of the seven reconstructible edges = F(lif11 edge) + F(lif5->fc0) + F(lif6->fc1); {m}")
    put(f"EXTRA.fwd_log.{m}.F_total", BW[m]["F"], f"EXTRA logs: logged F total (sum view_sop_total over adapted samples); {m}")
    put(f"EXTRA.fwd_log.{m}.Fr_total", BW[m]["Fr"], f"EXTRA logs: F_r total; {m}")

# ================================================================== PROXYC (corrected SOP proxy, descriptive; runs/proxy_corrected)
PC_PATH = os.environ.get("V5_TEST_PC_PATH", f"{V5}/runs/proxy_corrected/seed0/proxy_corrected.csv")  # env override only for code tests
put("PROXYC.available", os.path.exists(PC_PATH), "corrected proxy table runs/proxy_corrected/seed0/proxy_corrected.csv exists")
if os.path.exists(PC_PATH):
    pc = read(PC_PATH)
    assert len(pc) == 15000
    TAB = pd.read_csv(P10_PATH)
    TAB = TAB[(TAB["severity"] == 5) & (TAB["seed"] == 0) & (TAB["sample_index"] < 1000)]
    tabd = {(r.corruption, int(r.sample_index)): float(r.sop_proxy_total) for r in TAB.itertuples()}
    pc["table"] = [tabd[(c, int(i))] for c, i in zip(pc["corruption"], pc["sample_index"])]
    pc["ratio"] = pc["sop_proxy_orig_recomputed"] / pc["sop_proxy_corrected"]
    pc["ratio_table"] = pc["table"] / pc["sop_proxy_corrected"]
    put("PROXYC.repro.exact", int(np.sum(pc["sop_proxy_orig_recomputed"].to_numpy() == pc["table"].to_numpy())), "rows (of 15000) where the recomputed original-counter proxy equals the existing table value exactly")
    put("PROXYC.repro.median_absrel", float(np.median(np.abs(pc["sop_proxy_orig_recomputed"] / pc["table"] - 1))), "median |recomputed original proxy / table - 1| over 15000 rows")
    for col, nm in (("ratio", "same-forward"), ("ratio_table", "table")):
        x = pc[col].to_numpy()
        put(f"PROXYC.{col}.all.mean", float(x.mean()), f"correction multiple ({nm}: {'original counter / corrected counter in the same forward' if col == 'ratio' else 'existing table proxy / corrected'}), mean over 15000 samples")
        for q in (5, 50, 95):
            put(f"PROXYC.{col}.all.p{q}", float(np.percentile(x, q)), f"correction multiple ({nm}), p{q} over 15000 samples")
        for c in CORR:
            y = pc.loc[pc["corruption"] == c, col].to_numpy()
            put(f"PROXYC.{col}.{c}.mean", float(y.mean()), f"correction multiple ({nm}), {c}: mean over 1000 samples")
            put(f"PROXYC.{col}.{c}.p5", float(np.percentile(y, 5)), f"correction multiple ({nm}), {c}: p5")
            put(f"PROXYC.{col}.{c}.p95", float(np.percentile(y, 95)), f"correction multiple ({nm}), {c}: p95")
    LAYC = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52", "fc0", "fc1"]
    tot_c = pc["sop_proxy_corrected"].sum()
    for l in LAYC:
        put(f"PROXYC.layer_share.{l}", float(pc[f"corr_{l}"].sum() / tot_c), f"share of layer {l} in the corrected proxy (sum over 15000 samples)")
    pcd = {(c, int(i)): float(v) for c, i, v in zip(pc["corruption"], pc["sample_index"], pc["sop_proxy_corrected"])}
    NM = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32", "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8",
          "gate_b_wc", "random_gate_wc"] + [f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)] + [f"{k}_rho{K}" for K in (2, 4) for k in ("gate_b", "random_gate")]
    for m in NM:
        o, n_ = [], []
        for c in CORR:
            pcv = np.array([pcd[(c, i)] for i in range(1000)])
            for s_ in SEEDS:
                df = read(f"{V5}/runs/r11/seed{s_}/{c}_{m}.csv"); fm = df["final_M"].to_numpy(float); p0 = df["sop_proxy_total"].to_numpy(float)
                o.append(np.sum(fm * p0) / np.sum(32 * p0)); n_.append(np.sum(fm * pcv) / np.sum(32 * pcv))
        put(f"PROXYC.normsop.{m}.orig", float(np.mean(o)), f"NormSOP with the existing proxy (as logged), mean over 45 runs; {m}")
        put(f"PROXYC.normsop.{m}.corr", float(np.mean(n_)), f"NormSOP recomputed with the corrected proxy (same logged final_M), mean over 45 runs; {m}")
    order_o = sorted(NM, key=lambda m: R[f"PROXYC.normsop.{m}.orig"]); order_n = sorted(NM, key=lambda m: R[f"PROXYC.normsop.{m}.corr"])
    put("PROXYC.order.orig", order_o, "methods sorted by NormSOP (existing proxy), ascending")
    put("PROXYC.order.corr", order_n, "methods sorted by NormSOP (corrected proxy), ascending")
    put("PROXYC.order.n_swapped_pairs", int(sum(1 for i_ in range(len(NM)) for j_ in range(i_ + 1, len(NM))
                                                if (R[f"PROXYC.normsop.{NM[i_]}.orig"] - R[f"PROXYC.normsop.{NM[j_]}.orig"]) * (R[f"PROXYC.normsop.{NM[i_]}.corr"] - R[f"PROXYC.normsop.{NM[j_]}.corr"]) < 0)),
        "number of method pairs whose NormSOP order differs between the existing and corrected proxy (ties not counted as swaps)")
    mx_c, mx_o = [], []
    for c in CORR:
        pcv = np.array([pcd[(c, i)] for i in range(1000)])
        for s_ in SEEDS:
            df = read(f"{V5}/runs/r11/seed{s_}/{c}_{SC}.csv"); fm = df["final_M"].to_numpy(float); p0 = df["sop_proxy_total"].to_numpy(float)
            mx_c.append(float(np.max(np.cumsum(fm * pcv) / np.cumsum(32 * pcv)))); mx_o.append(float(np.max(np.cumsum(fm * p0) / np.cumsum(32 * p0))))
    put("PROXYC.prefix.corr.max", max(mx_c), "SOP-Cap 0.20 (45 runs): largest over runs of max_t S'_t / B'_t (corrected proxy, logged final_M; prefixes t = 1..1000)")
    put("PROXYC.prefix.corr.n_over_020", int(sum(x > 0.20 + 1e-12 for x in mx_c)), "SOP-Cap 0.20: number of runs (of 45) whose corrected-proxy max prefix ratio exceeds 0.20")
    put("PROXYC.prefix.corr.median", float(np.median(mx_c)), "SOP-Cap 0.20: median over 45 runs of the corrected-proxy max prefix ratio")
    put("PROXYC.prefix.orig.max", max(mx_o), "SOP-Cap 0.20: largest over runs of max_t S_t / B_t with the existing proxy as logged (sanity)")
    put("PROXYC.prefix.orig.n_over_020", int(sum(x > 0.20 + 1e-12 for x in mx_o)), "SOP-Cap 0.20: runs whose existing-proxy max prefix ratio exceeds 0.20 (sanity)")

# ================================================================== section 11 (user request 2026-11-30; descriptive, Tier 1 3090 Ti logs, no GPU)
FAM = {"noise": ["gaussian_noise", "shot_noise", "impulse_noise"], "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
       "weather": ["snow", "frost", "fog", "brightness"], "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"]}
S11_ARCH = {"r11": (SC, {"fixed_m6": "fixed_m6", "random_alloc": "random_alloc", "fixed_m32": "fixed_m32"}),
            "bntt": ("sopcap_020", {"fixed_m6": "fixed_m6", "random_alloc": "random_alloc", "fixed_m32": "fixed_m32"})}
for arch, (sc_, comps) in S11_ARCH.items():
    for bkey, b in comps.items():
        for fam, cs in FAM.items():
            for rule in ("i", "ii"):
                d, s = pair(sc_, b, rule, arch_a=arch, corrs=cs)
                base = f"S11.fam.{arch}.{bkey}.{fam}.{rule}"
                desc = (f"{'ResNet11' if arch == 'r11' else 'BNTT'} 3090 Ti, corruption family '{fam}' ({', '.join(cs)}): SOP-Cap 0.20 ({sc_}) - {b}; "
                        f"paired differences over the {len(cs)} corruptions of the family (seed-mean of 3 seeds first), rule ({rule})")
                put(base + ".mean", s["mean"], desc + "; mean")
                put(base + ".se", s["se"], desc + "; SE = sd(ddof=1)/sqrt(n)")
                put(base + ".lo", s["lo"], desc + f"; 95% CI lower = mean - t(0.975, df=n-1={len(cs) - 1})*SE")
                put(base + ".hi", s["hi"], desc + f"; 95% CI upper = mean + t(0.975, df=n-1={len(cs) - 1})*SE")
                put(base + ".wlt", s["wlt"], desc + "; [wins, losses, ties] over the family's corruptions, tolerance 1e-9 pp")
S11_R11 = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32", "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8",
           "gate_b_wc", "random_gate_wc"] + [f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)] + [f"{k}_rho{K}" for K in (2, 4) for k in ("gate_b", "random_gate")]
for m in S11_R11:
    for c in CORR:
        put(f"S11.acc_ii.{m}.{c}", seedmean("r11", m, "ii", c), f"ResNet11 3090 Ti Tier 1 run {m}, {c}: rule (ii) accuracy (%), mean of seeds 0-2")
    put(f"S11.acc_ii.{m}.mean", float(np.mean([seedmean("r11", m, "ii", c) for c in CORR])), f"ResNet11 3090 Ti {m}: mean over 15 corruptions of the seed-mean rule (ii) accuracy")
for arch, ms in (("r11", (SC, "random_alloc")), ("bntt", ("sopcap_020", "random_alloc"))):
    for m in ms:
        for rule in ("i", "ii"):
            Ms = {k: [] for k in ("CC", "CW", "WC", "WW")}
            for c in CORR:
                for s_ in SEEDS:
                    df = read(f"{V5}/runs/{arch}/seed{s_}/{c}_{m}.csv"); lab = df["label"].to_numpy(int); fm = df["final_M"].to_numpy(float)
                    ok = []
                    for when in ("before", "after"):
                        sil = v5_silent(df, when); pr = df[f"pred_{when}"].to_numpy(int)
                        ok.append((pr == lab) & ~sil if rule == "i" else np.where(sil, lab == 0, pr == lab))
                    b0, a0 = ok
                    for k, msk in (("CC", b0 & a0), ("CW", b0 & ~a0), ("WC", ~b0 & a0), ("WW", ~b0 & ~a0)):
                        Ms[k].extend(fm[msk].tolist())
            for k, v in Ms.items():
                dsc = (f"{'ResNet11' if arch == 'r11' else 'BNTT'} 3090 Ti {m}, 45,000 samples (15 corruptions x 3 seeds x 1000) pooled; transition type {k} "
                       f"(first letter = own pre-adaptation prediction pred_before/logit_b correct C or wrong W, second = final prediction pred_after/logit_a; both scored with rule ({rule}), silent = all 10 logits 0)")
                put(f"S11.trans.{arch}.{m}.{rule}.{k}.n", len(v), dsc + ": number of samples")
                put(f"S11.trans.{arch}.{m}.{rule}.{k}.mean_M", float(np.mean(v)) if v else float("nan"), dsc + ": mean of logged final_M over those samples (samples with final_M = 0 included)")
LN10 = math.log(10)
for arch, ms in (("r11", ("no_adapt", SC, "random_alloc")), ("bntt", ("no_adapt", "sopcap_020", "random_alloc"))):
    for m in ms:
        for c in CORR:
            sl, he = [], []
            for s_ in SEEDS:
                df = read(f"{V5}/runs/{arch}/seed{s_}/{c}_{m}.csv")
                sl.append(100 * float(np.mean(v5_silent(df, "before"))))
                he.append(100 * float(np.mean(df["entropy_before"].to_numpy(float) >= 0.9 * LN10)))
            nm_ = "ResNet11" if arch == "r11" else "BNTT"
            put(f"S11.pre.{arch}.{m}.{c}.silent_pct", float(np.mean(sl)), f"{nm_} 3090 Ti run {m}, {c}: % of the 1000 samples whose pre-adaptation forward is silent (all 10 logit_b == 0), mean of seeds 0-2")
            put(f"S11.pre.{arch}.{m}.{c}.hent_pct", float(np.mean(he)), f"{nm_} 3090 Ti run {m}, {c}: % of the 1000 samples with logged entropy_before >= 0.9*ln(10) (nats; silent samples have entropy ln 10 and are included), mean of seeds 0-2")
        for q in ("silent_pct", "hent_pct"):
            put(f"S11.pre.{arch}.{m}.mean.{q}", float(np.mean([R[f"S11.pre.{arch}.{m}.{c}.{q}"] for c in CORR])), f"{arch} {m}: mean over 15 corruptions of S11.pre.{arch}.{m}.<c>.{q}")

# ------------------------------------------------------------------ write
os.makedirs(OUT, exist_ok=True)
with open(f"{OUT}/cells_v5.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arch", "method", "rule", "corruption", "seed", "acc"])
    for k in sorted(ACC):
        w.writerow([*k, f"{ACC[k]:.6f}"])
json.dump(dict(values=R, desc=D), open(f"{OUT}/results_v5.json", "w"), indent=0, default=str)
print(f"{len(R)} keys written")
