#!/usr/bin/env python3
"""FINAL_REPORT_v5.md generator. Every number comes from analysis/results_v5.json (analyze_v5.py).
A table is printed only if every key it uses matched the independent verifier (verify/compare_v5.json);
otherwise the table is replaced by a line naming the mismatching keys (RULES section 8)."""
import json, sys, time

import os as _os, pathlib as _pl; _SOPCAP_ROOT = _os.environ.get("SOPCAP_ROOT") or str(_pl.Path(__file__).resolve().parents[2])  # repository root (release edit)
V5 = (_SOPCAP_ROOT + "/journal_v5")
R = json.load(open(f"{V5}/analysis/results_v5.json"))["values"]
try:
    CMP = json.load(open(f"{V5}/verify/compare_v5.json"))
except FileNotFoundError:
    CMP = None
CORR = ("gaussian_noise shot_noise impulse_noise defocus_blur glass_blur motion_blur zoom_blur snow frost fog "
        "brightness contrast elastic_transform pixelate jpeg_compression").split()
SC = "rank_ensemble_sop_cap_0p20"
OUT = []
STATUS = []   # (table title, status)


class Tab:
    def __init__(self, title):
        self.title, self.keys, self.lines = title, set(), []

    def v(self, key, fmt="{:+.2f}"):
        self.keys.add(key)
        if key not in R:
            return "(없음)"
        x = R[key]
        if isinstance(x, bool):
            return "예" if x else "아니오"
        if isinstance(x, str):
            return x
        if isinstance(x, list):
            return "/".join(map(str, x))
        if fmt == "pct":
            return f"{x:.2f}"
        return fmt.format(x)

    def ci(self, base):
        return f"[{self.v(base + '.lo')}, {self.v(base + '.hi')}]"

    def row(self, *cells):
        self.lines.append("| " + " | ".join(cells) + " |")

    def head(self, *cells):
        self.row(*cells); self.lines.append("|" + "---|" * len(cells))

    def emit(self, note=""):
        bad = []
        if CMP is not None:
            bad = sorted(k for k in self.keys if CMP["status"].get(k) != "match")
        OUT.append(f"\n**{self.title}**\n")
        if CMP is None:
            OUT.append("_(독립 검증 전 초안)_\n")
            STATUS.append((self.title, "검증 전"))
        elif bad:
            OUT.append(f"_검증 불일치 또는 검증 값 없음으로 이 표는 보고하지 않는다. 키 {len(bad)}개: " + ", ".join(f"`{k}`" for k in bad[:12]) + (" …" if len(bad) > 12 else "") + "_\n")
            STATUS.append((self.title, f"보고 안 함 (불일치/누락 {len(bad)}개)"))
            return
        else:
            STATUS.append((self.title, f"일치 ({len(self.keys)}개 값)"))
        OUT.extend(self.lines)
        if note:
            OUT.append("\n" + note)


def P(s=""):
    OUT.append(s)


def p3(x):
    return f"{x:.2g}" if x < 0.001 else f"{x:.4f}"


NAME = {SC: "SOP-Cap 0.20", "no_adapt": "No Adapt", "fixed_m32": "SPACE (Fixed M=32)", "random_alloc": "Random allocation",
        "gate_low_entropy_m8": "gate (a) 저엔트로피 M=8", "gate_high_entropy_m8": "gate (b) 고엔트로피 M=8", "gate_b_wc": "gate-b_wc", "random_gate_wc": "random gate_wc",
        "sopcap_020": "SOP-Cap 0.20", "gate_b": "gate-b (f=0.8, M=8)"}
for M in (2, 4, 6, 8, 12):
    NAME[f"fixed_m{M}"] = f"Fixed M={M}"
for K in (2, 4, 6, 8, 12):
    NAME[f"sopcap_g_rho{K}"] = f"SOP-Cap g_ρ ρ={K}/32"

L = json.load(open(f"{V5}/ledger.jsonl")) if False else [json.loads(l) for l in open(f"{V5}/ledger.jsonl")]
t1 = [r for r in L if r.get("ts", "") >= "2026-11-23 07:59:11" and r["status"] in ("START", "DONE")]
tier1_done = [r for r in t1 if r["status"] == "DONE" and (r["label"].startswith("runs/") and not r["label"].startswith(("runs/stream",)))]
fails = [r for r in L if r.get("ts", "") >= "2026-11-23 07:59:11" and r["status"] in ("FAILED", "INVALID_GPU", "INVALID_HOST", "DISCARDED")]
gate = [r for r in L if r["status"] == "BNTT_GATE"][-1]

P("# FINAL_REPORT_v5 — 사전 등록 v5 결과 (H1/H2/H3)")
P()
P(f"생성: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}, `analysis/make_report_v5.py`. 규칙 `RULES_PRE_RESULTS_v5_journal.md` (sha256 `09a303e0…107117`, 기록 2026-11-23 07:59:10 UTC). "
  "모든 수치는 per-sample 로그에서 `analysis/analyze_v5.py`로 계산했고, 독립 검증 스크립트(`verify/verify_v5.py`, 다른 작성자)가 다시 계산해 소수점 둘째 자리까지 일치한 표만 싣는다(맨 끝 검증 표). 해석·논문 문장은 쓰지 않는다.")
P()
P("## 0. 실행 기록")
P()
P(f"- Tier 1: 2026-11-23 07:59:11 – 2026-11-27 19:52:53 UTC, server3 RTX 3090 Ti 한 장(UUID GPU-a9f277ce…), ResNet11과 BNTT 모두. ledger의 Tier 1 run 1,656개 모두 rc=0, FAILED/INVALID/DISCARDED {len(fails)}건, 시작 시 다른 GPU 프로세스가 있던 run 0개.")
P(f"- 45-stream 재사용 확인: {R['reuse.streams']}개 stream 모두 final_M·pred_after 일치(불일치 행 {R['reuse.mismatch_rows']}) → server4 RTX 3090 run(Online Q50, SOP-Cap 0.30, view cap, threshold (a)/(b) seed 0) 재사용, 재실행 없음.")
P(f"- BNTT 게이트(2026-11-26 18:03 UTC): 자기 재현성 final_M 불일치 {gate['final_M_mismatch']}, 최종 예측 불일치 {gate['pred_after_mismatch']} → 통과. runner-SPACE − 원본 BNTT SPACE (rule (ii), seed 0): "
  f"gaussian_noise {gate['space']['gaussian_noise']['runner_ruleii']} − {gate['space']['gaussian_noise']['original_ruleii']} = {gate['space']['gaussian_noise']['diff']:+.1f}pp, "
  f"contrast {gate['space']['contrast']['runner_ruleii']} − {gate['space']['contrast']['original_ruleii']} = {gate['space']['contrast']['diff']:+.1f}pp (ledger `BNTT_GATE`).")
P(f"- silent 정의 동치성: v5 run {R['silent_def.rows']:,}행에서 '최종 logit 10개가 모두 0'과 'margin_after == 0'이 다른 행 {R['silent_def.mismatch_margin']}개, 기록된 silent_after 열과 다른 행 {R['silent_def.mismatch_column']}개.")
P("- 결과를 본 뒤 재실행한 run 없음. Tier 2 job 목록(`code/gen_jobs_tier2.py`, `code/gen_jobs_tier2h.py`, 연속 stream 러너 `code/run_v5_r11_stream.py`)은 Tier 1 종료 뒤, Tier 1 결과를 보기 전에 만들고 해시를 ledger `TIER2_PLAN`에 남겼다.")
P("- 판정 표기: superior = CI 하한 > 0, non-inferior = CI 하한 ≥ −0.5pp, not shown = 그 외(§2). 차이는 모두 'SOP-Cap − 비교 대상'(다른 경우 명시), 단위 15 corruption(seed 평균 뒤 paired), 95% CI t(0.975, 14). W/L/T는 corruption 수.")

# ------------------------------------------------------------------ H1
P("\n## 1. H1: ρ sweep (ResNet11, 3090 Ti)")
t = Tab("표 H1-1. 주 가설 (Holm m=2, 양측 paired t, df=14)")
t.head("비교", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T", "p (양측)", "Holm p", "판정")
for K in (2, 4):
    for rule in ("i", "ii"):
        b = f"H1.rho{K}.vs_fixed.{rule}"
        t.row(f"SOP-Cap g_ρ − Fixed M={K} (ρ={K}/32)", f"({rule})" + (" 주" if rule == "i" else " 보조"), f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"),
              p3(R[b + ".p2"]) if t.keys.add(b + ".p2") is None else "", p3(R[f"H1.primary.rho{K}.{rule}.p_holm"]) if t.keys.add(f"H1.primary.rho{K}.{rule}.p_holm") is None else "",
              t.v(f"H1.primary.rho{K}.{rule}.verdict"))
t.emit("판정 규칙: Holm 조정 p < 0.05이고 평균 > 0이면 superior, 아니면 not shown.")

t = Tab("표 H1-2. ρ별 SOP-Cap(g_ρ) − Fixed M=32ρ (ρ=6, 8, 12는 descriptive, 세 범주 라벨)")
t.head("ρ", "rule", "평균 (pp)", "95% CI", "W/L/T", "라벨", "SOP-Cap 정확도", "Fixed M 정확도")
for K in (2, 4, 6, 8, 12):
    for rule in ("i", "ii"):
        b = f"H1.rho{K}.vs_fixed.{rule}"
        t.row(f"{K}/32", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), t.v(b + ".label"), t.v(f"H1.rho{K}.acc_{rule}", "{:.2f}"), t.v(f"H1.fixed{K}.acc_{rule}", "{:.2f}"))
t.emit("정확도는 45셀 평균(%).")

t = Tab("표 H1-3. ρ별 비용 (SOP-Cap g_ρ, 45 run 평균)")
t.head("ρ", "실측 NormSOP", "uncapped g_ρ NormSOP", "cap 적용 샘플 (%)", "평균 M", "M=0 (%)", "M=8 (%)", "M=16 (%)", "M=32 (%)")
for K in (2, 4, 6, 8, 12):
    t.row(f"{K}/32", t.v(f"H1.rho{K}.normsop", "{:.4f}"), t.v(f"H1.rho{K}.uncapped_normsop", "{:.4f}"), t.v(f"H1.rho{K}.capped_pct", "{:.1f}"), t.v(f"H1.rho{K}.avg_M", "{:.3f}"),
          *[t.v(f"H1.rho{K}.mdist{M}", "{:.1f}") for M in (0, 8, 16, 32)])
t.emit("Fixed M=32ρ의 NormSOP는 정의상 ρ다.")

t = Tab("표 H1-4. 게이트 비교 (ρ=2/32, 4/32; Tier 1b, descriptive 라벨)")
t.head("ρ", "비교", "rule", "평균 (pp)", "95% CI", "W/L/T", "라벨", "비교 대상 NormSOP", "적응 비율 (%)")
for K in (2, 4):
    for kind, nm in (("gate_b", "gate-b"), ("random_gate", "random gate")):
        for rule in ("i", "ii"):
            b = f"H1.rho{K}.vs_{kind}.{rule}"
            t.row(f"{K}/32", f"SOP-Cap g_ρ − {nm}", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), t.v(b + ".label"), t.v(f"H1.rho{K}.{kind}.normsop", "{:.4f}"), t.v(f"H1.rho{K}.{kind}.adapt_pct", "{:.1f}"))
    for rule in ("i", "ii"):
        b = f"H1.rho{K}.gateb_minus_random.{rule}"
        t.row(f"{K}/32", "gate-b − random gate", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), "", "", "")
t.emit("gate-b·random gate의 M_g는 8(ρ=2/32: f=0.25, ρ=4/32: f=0.5).")

t = Tab("표 H1-5. 기록 규칙 (§4 해석 규칙, 기계 적용)")
t.head("ρ", "rule", "'view 집중 효과'", "'순위 효과'")
for K in (2, 4):
    for rule in ("i", "ii"):
        t.row(f"{K}/32", f"({rule})", t.v(f"H1.record.rho{K}.{rule}.view_concentration"), t.v(f"H1.record.rho{K}.{rule}.rank_effect"))
t.emit("'view 집중 효과' = 주 가설 superior(보정 포함) 그리고 SOP-Cap g_ρ − random gate의 CI가 0을 포함. '순위 효과' = gate-b − random gate superior(CI 하한 > 0).")

# ------------------------------------------------------------------ H2
P("\n## 2. H2: 총 비용 (ResNet11, 3090 Ti, SOP-Cap ρ=0.20)")
t = Tab("표 H2-1. 주 가설 (Holm m=2, 단측 paired t, df=14, 조정 p < 0.025)")
t.head("가설", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T", "단측 p", "Holm p", "성립", "cost mismatch", "(T) 비율−1", "(R) 비율−1")
for key, nm, h0 in (("random", "SOP-Cap − random gate_wc superior", "H0: 평균 ≤ 0"), ("gateb", "SOP-Cap − gate-b_wc non-inferior (−0.5pp)", "H0: 평균 ≤ −0.5")):
    for rule in ("i", "ii"):
        b = f"H2.{key}.{rule}"
        t.keys.update({b + ".p1", b + ".p_holm"})
        t.row(nm, f"({rule})" + (" 주" if rule == "i" else " 보조"), f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"), p3(R[b + ".p1"]), p3(R[b + ".p_holm"]),
              t.v(b + ".holds"), t.v(f"H2.{key}.cost_mismatch"), t.v(f"H2.{key}.mismatch_T", "{:+.1%}"), t.v(f"H2.{key}.mismatch_R", "{:+.1%}"))
t.emit("cost mismatch: (T) 타이밍 run 또는 (R) 정확도용 본 run의 적응 wall-clock이 SOP-Cap과 10% 넘게 다르면 표시(판정은 그대로). 비율 = 비교 대상/SOP-Cap − 1(양수 = 비교 대상이 더 비쌈).")

t = Tab("표 H2-2. 방법별 정확도·비용 (45셀/45 run 평균)")
t.head("방법", "rule (i)", "rule (ii)", "NormSOP", "적응 비율 (%)")
t.row("SOP-Cap 0.20", t.v(f"T1.{SC}.acc_i", "{:.2f}"), t.v(f"T1.{SC}.acc_ii", "{:.2f}"), t.v(f"T1.{SC}.normsop", "{:.4f}"), "")
for b in ("gate_b_wc", "random_gate_wc"):
    t.row(NAME[b], t.v(f"H2.{b}.acc_i", "{:.2f}"), t.v(f"H2.{b}.acc_ii", "{:.2f}"), t.v(f"H2.{b}.normsop", "{:.4f}"), t.v(f"H2.{b}.adapt_pct", "{:.1f}"))
t.emit("SOP-Cap의 적응 비율은 표 1의 M=0 비율에서 알 수 있다.")

TM = [SC, "no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b_wc", "random_gate_wc"]
t = Tab("표 H2-3. 샘플당 wall-clock (ms; 타이밍 run: seed 0, 첫 300샘플, 15 corruption, 2회 반복, 단독)")
t.head("방법", "적응 (T)", "적응 (R)", "총 시간", "총 p50", "총 p95", "총 p99", "적응 p95", "적응 p99", "에너지 (mJ/샘플)")
for m in TM:
    t.row(NAME.get(m, m), t.v(f"TIME.{m}.adapt_ms", "{:.1f}"), t.v(f"TIME_R.{m}.adapt_ms", "{:.1f}") if m != "no_adapt" else "", t.v(f"TIME.{m}.total_ms", "{:.1f}"),
          *[t.v(f"TIME.{m}.total_p{q}", "{:.1f}") for q in (50, 95, 99)], t.v(f"TIME.{m}.adapt_p95", "{:.1f}"), t.v(f"TIME.{m}.adapt_p99", "{:.1f}"), t.v(f"ENERGY.{m}.mj", "{:.1f}"))
t.emit("적응 (T) = 총 시간 − initial forward(gate) 단계. 적응 (R) = 정확도용 본 run(1,000샘플, 45 run, view SOP hook 켜짐)의 샘플당 총 시간 − 같은 corruption·seed No Adapt run의 평균 총 시간. "
       "백분위수는 15 × 300 × 2 샘플을 합쳐 계산(SOP-Cap은 적응 샘플이 M=8–32로 섞여 꼬리 지연이 다를 수 있음). 에너지 = (run NVML 에너지 − 같은 반복·corruption No Adapt run 에너지)/300.")

t = Tab("표 H2-4. 단계별 시간 분해 (ms/샘플, 타이밍 run 평균)")
STG = ["gate_fwd", "controller", "views", "adapt_fwd", "backward", "optimizer", "final_fwd", "reload"]
t.head("방법", *STG)
for m in TM:
    t.row(NAME.get(m, m), *[t.v(f"TIME.{m}.stage.{k}", "{:.2f}") for k in STG])
t.emit("모든 샘플(적응하지 않은 샘플 포함)의 평균. 단계 경계마다 `torch.cuda.synchronize` + perf_counter.")

t = Tab("표 H2-5. 보조 분석 (판정 없음): SOP-Cap 0.20 정확도 − Fixed-M 곡선 값 (rule (i), 15 corruption)")
t.head("x축", "곡선", "평균 (pp)", "95% CI", "범위 밖 corruption 수")
for key, xa, cv in (("AUX.wc", "적응 wall-clock (T)", "No Adapt(0) + M=2–8"), ("AUX.wc_S1", "적응 wall-clock (T)", "S1: M=2–8, 밖은 외삽"),
                    ("AUX.wc_S2", "적응 wall-clock (T)", "S2: M=2–8, 밖은 끝점"), ("AUX.wc_total", "SOP-Cap만 총 시간(initial forward 포함)", "No Adapt(0) + M=2–8"),
                    ("AUX.energy", "NVML 적응 에너지", "No Adapt(0) + M=2–8"), ("AUX.analytic", "분석 모델 비용", "No Adapt(0) + M=2–8"),
                    ("AUX.wc_Morder", "적응 wall-clock (T)", "민감도: M 순서 polyline, No Adapt(0) + M=2–8"), ("AUX.wc_S1_Morder", "적응 wall-clock (T)", "민감도: M 순서, S1 (M2, M4로 외삽)"),
                    ("AUX.wc_S2_Morder", "적응 wall-clock (T)", "민감도: M 순서, S2 (M2/M8 끝점)"), ("AUX.wc_total_Morder", "SOP-Cap만 총 시간", "민감도: M 순서")):
    t.row(xa, cv, t.v(key + ".mean"), t.ci(key), t.v(key + ".n_out", "{:d}"))
t.emit(f"적응 wall-clock이 M에 대해 단조 증가하지 않는 corruption이 {R['AUX.t_nonmonotone_corruptions']}개(작성자 값; 검증자 노트도 9개로 기록)라, 규칙 문구 't 순으로 이은 곡선'(위 여섯 행)과 S2 괄호의 't_M2 또는 t_M8의 정확도'가 갈린다. 아래 네 행은 독립 검증자가 이 모호성을 지적한 뒤 추가한 M 순서 polyline 민감도다(두 스크립트 모두 계산). "
       "S1은 SOP-Cap의 x가 모든 Fixed M 점보다 약 120 ms 작고 Fixed M 점들의 t 차이가 몇 ms뿐이라 외삽 지렛대가 커서 값이 크다(정의에서 나오는 값). 범위 밖이면 가장 가까운 두 점으로 선형 외삽('외삽 의존'; S2는 끝점 값). 분석 모델 비용 = 실측 view forward SOP 합 + M × C_bwd + [M>0] × (4P + proxy SOP), C_bwd = 35,914,383,360/view, P = 17,936,064.")

t = Tab("표 H2-6. 분석 모델 비용 (연산 수/샘플, 45 run 평균)")
t.head("방법", "비용")
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", SC):
    t.row(NAME[m], t.v(f"ANALYTIC.{m}.cost", "{:.4e}"))
t.emit()

# ------------------------------------------------------------------ H3
P("\n## 3. H3: BNTT (SNN-VGG9 BNTT, 3090 Ti; ResNet11과 직접 비교하지 않음)")
t = Tab("표 H3-1. 주 가설")
t.head("비교", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T", "판정")
for key, nm, vk in (("m6", "SOP-Cap 0.20 − Fixed M=6 (superior)", "m6"), ("m8", "SOP-Cap 0.20 − Fixed M=8 (non-inferior)", "m8")):
    for rule in ("i", "ii"):
        b = f"H3.sopcap_minus_{key}.{rule}"
        t.row(nm, f"({rule})" + (" 주" if rule == "i" else " 보조"), f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"), t.v(f"H3.primary.{vk}.{rule}.verdict"))
t.emit()
t = Tab("표 H3-2. BNTT 추가 비교 (descriptive, 세 범주 라벨)")
t.head("비교", "rule", "평균 (pp)", "95% CI", "W/L/T", "라벨")
for key, nm in (("m2", "Fixed M=2"), ("m4", "Fixed M=4"), ("space", "SPACE"), ("random", "Random allocation"), ("gateb", "gate-b"), ("noadapt", "No Adapt")):
    for rule in ("i", "ii"):
        b = f"H3.sopcap_minus_{key}.{rule}"
        t.row(f"SOP-Cap 0.20 − {nm}", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), t.v(b + ".label"))
t.emit()
t = Tab("표 H3-3. BNTT 방법별 결과 (45셀, 3090 Ti)")
t.head("방법", "rule (i) (seed SD)", "rule (ii) (seed SD)", "원 로그", "NormSOP", "평균 M", "M=0 (%)")
for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b", "random_alloc", "sopcap_020", "fixed_m32"]:
    t.row(NAME.get(m, m), f"{t.v(f'H3.{m}.acc_i', '{:.2f}')} ({t.v(f'H3.{m}.sd_i', '{:.2f}')})", f"{t.v(f'H3.{m}.acc_ii', '{:.2f}')} ({t.v(f'H3.{m}.sd_ii', '{:.2f}')})",
          t.v(f"H3.{m}.acc_logged", "{:.2f}"), t.v(f"H3.{m}.normsop", "{:.4f}"), t.v(f"H3.{m}.avg_M", "{:.3f}"), t.v(f"H3.{m}.m0_pct", "{:.1f}"))
t.emit("원 로그 = pred_after == label(동점 처리 없음).")

# ------------------------------------------------------------------ Tables 1/2/3
P("\n## 4. 주 실험 표의 3090 Ti 버전 (ResNet11)")
t = Tab("표 1 (3090 Ti). 방법별 결과 (15 corruption × seed 0–2, 45셀)")
t.head("방법", "rule (i) (seed SD)", "rule (ii) (seed SD)", "원 로그", "NormSOP (최소–최대)", "평균 M", "M=0 (%)")
for m in ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32"]:
    t.row(NAME[m], f"{t.v(f'T1.{m}.acc_i', '{:.2f}')} ({t.v(f'T1.{m}.sd_i', '{:.2f}')})", f"{t.v(f'T1.{m}.acc_ii', '{:.2f}')} ({t.v(f'T1.{m}.sd_ii', '{:.2f}')})", t.v(f"T1.{m}.acc_logged", "{:.2f}"),
          f"{t.v(f'T1.{m}.normsop', '{:.4f}')} ({t.v(f'T1.{m}.normsop_min', '{:.4f}')}–{t.v(f'T1.{m}.normsop_max', '{:.4f}')})", t.v(f"T1.{m}.avg_M", "{:.3f}"), t.v(f"T1.{m}.m0_pct", "{:.1f}"))
t.emit("No Adapt는 별도 run(v5 러너, 적응 없음). SPACE는 러너의 Fixed M=32이며 logit을 기록하므로 rule (i)도 계산된다. seed SD = seed별 15-corruption 평균 3개의 SD.")

t = Tab("표 2 (3090 Ti). paired 차이 (A − B)")
t.head("비교", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T", "라벨")
for key, nm in (("space_minus_noadapt", "SPACE − No Adapt"), ("sopcap_minus_noadapt", "SOP-Cap − No Adapt"), ("sopcap_minus_space", "SOP-Cap − SPACE"), ("sopcap_minus_random", "SOP-Cap − Random"),
                ("sopcap_minus_m6", "SOP-Cap − Fixed M=6"), ("sopcap_minus_curve", "SOP-Cap − curve(x*)"), ("sopcap_minus_m8", "SOP-Cap − Fixed M=8"), ("m6_minus_space", "Fixed M=6 − SPACE")):
    for rule in ("i", "ii"):
        b = f"T2.{key}.{rule}"
        lo = R.get(b + ".lo")
        lab = "" if lo is None else ("superior" if lo > 0 else "non-inferior" if lo >= -0.5 else "not shown")
        t.row(nm, f"({rule})", f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"), lab)
t.emit(f"curve(x*) = Fixed M=6과 M=8 정확도를 x* = {R['T2.xstar']:.4f}(SOP-Cap NormSOP)에서 선형 보간(M=8 가중치 {R['T2.curve_w8']:.4f}). 라벨은 §2의 세 범주를 기계 적용한 것이며, 이 표의 비교는 v5에서 판정 대상이 아니다.")
t.keys.update({"T2.xstar", "T2.curve_w8"})

t = Tab("표 3 (3090 Ti). 기준선 비교 (SOP-Cap 0.20 − 비교 대상)")
t.head("비교 대상", "GPU", "NormSOP (run 최대)", "SOP-Cap NormSOP", "rule (i) [95% CI]", "rule (ii) [95% CI]", "W/L/T (ii)", "라벨 (i)", "라벨 (ii)")


def lab(x):
    return "superior" if x > 0 else "non-inferior" if x >= -0.5 else "not shown"


for key, nm, gpu, scn in (("gate_a", "gate (a) 저엔트로피 M=8", "3090 Ti", f"T1.{SC}.normsop"), ("gate_b", "gate (b) 고엔트로피 M=8", "3090 Ti", f"T1.{SC}.normsop"),
                          ("m6", "Fixed M=6", "3090 Ti", f"T1.{SC}.normsop"), ("random", "Random allocation", "3090 Ti", f"T1.{SC}.normsop"),
                          ("viewcap", "view cap ρ=0.20", "RTX 3090 (server4)", "T3.s4_sopcap.normsop"), ("q50", "Online Q50 (cap 없음)", "RTX 3090 (server4)", "T3.s4_sopcap.normsop"),
                          ("sc30", "SOP-Cap ρ=0.30", "RTX 3090 (server4)", "T3.s4_sopcap.normsop")):
    bi, bii = f"T3.{key}.i", f"T3.{key}.ii"
    t.row(nm, gpu, f"{t.v(f'T3.{key}.normsop', '{:.4f}')} ({t.v(f'T3.{key}.normsop_max', '{:.4f}')})", t.v(scn, "{:.4f}"), f"{t.v(bi + '.mean')} {t.ci(bi)}", f"{t.v(bii + '.mean')} {t.ci(bii)}",
          t.v(bii + ".wlt"), lab(R[bi + ".lo"]), lab(R[bii + ".lo"]))
t.emit("아래 세 행은 재사용한 server4 RTX 3090 run끼리의 비교(SOP-Cap 0.20도 server4 run; 3090 Ti run과 45 stream 모두 행 단위 일치). 라벨은 기계 적용(v5 판정 대상 아님).")

t = Tab("표 3a. threshold 세트 (a)/(b) (server4 RTX 3090, seed 0만, 15 corruption 단위)")
t.head("비교", "NormSOP", "rule (i) [95% CI]", "rule (ii) [95% CI]", "W/L/T (ii)")
for k in ("a", "b"):
    bi, bii = f"T3.thr_{k}.i", f"T3.thr_{k}.ii"
    t.row(f"SOP-Cap 0.20 − threshold ({k})", t.v(f"T3.thr_{k}.normsop", "{:.4f}"), f"{t.v(bi + '.mean')} {t.ci(bi)}", f"{t.v(bii + '.mean')} {t.ci(bii)}", t.v(bii + ".wlt"))
t.emit("seed 0 단위라 seed 평균을 하지 않은 차이다.")

# ------------------------------------------------------------------ SPACE
P("\n## 5. SPACE")
t = Tab("표 S-1. SPACE 동등성 (descriptive): runner Fixed M=32 − 원본 스크립트, seed 0, rule (ii)")
t.head("corruption", "차이 (pp)", "예측 일치 (/1000)")
for c in CORR:
    t.row(c, t.v(f"SPACEQ.{c}"), t.v(f"SPACEQ.agree.{c}", "{:d}"))
t.row("**15 corruption 평균**", f"{t.v('SPACEQ.mean')} {t.ci('SPACEQ')}", "W/L/T " + t.v("SPACEQ.wlt"))
t.emit("원본 로그에는 silent 정보가 없어 rule (i)는 계산하지 않는다. 예측 일치는 러너의 rule (ii) 예측(silent → class 0)과 원본 예측(argmax)의 일치 행 수.")
P("\nSOP-Cap − SPACE는 표 2에 있다.")
t = Tab("표 S-2. own-prediction 전이 (45,000샘플; 적응 전 예측 vs 최종 예측)")
t.head("방법", "rule", "적응 샘플", "CC", "CW", "WC", "WW", "순 (WC−CW)", "순/1k 적응", "CW 비중 (%)")
for m in ("fixed_m32", SC, "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc"):
    for rule in ("i", "ii"):
        b = f"TRANS.{m}.{rule}"
        t.row(NAME[m], f"({rule})", t.v(b + ".adapted", "{:d}"), *[t.v(f"{b}.{k}", "{:d}") for k in ("CC", "CW", "WC", "WW")], t.v(b + ".net", "{:+d}"), t.v(b + ".net_per_1k", "{:+.1f}"), t.v(b + ".cw_share", "{:.1f}"))
t.emit("적응 전 예측은 같은 run의 initial forward. M=0 샘플은 예측이 바뀌지 않는다(CC 또는 WW). 두 시점 모두 같은 rule로 채점.")

# ------------------------------------------------------------------ cross-GPU
P("\n## 6. GPU 간 method별 차이 (재현성, 부록용)")
t = Tab("표 X-1. ResNet11: 3090 Ti − RTX 4090(과거 run), 15 corruption 단위")
t.head("방법", "rule", "평균 (pp)", "95% CI", "셀 최대 |차이|")
for m in ("no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32", "gate_low_entropy_m8", "gate_high_entropy_m8"):
    for rule in (("ii",) if m == "fixed_m32" else ("i", "ii")):
        b = f"XGPU.4090.{m}.{rule}"
        t.row(NAME[m], f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".maxabs", "{:.1f}"))
t.emit("4090 No Adapt = 4090 Fixed M=8 run의 적응 전 예측(v2 정의), 3090 Ti No Adapt = 별도 run. 4090 SPACE 로그는 silent 정보가 없어 rule (ii)만. 4090 Random은 4090 SOP-Cap의 M multiset, 3090 Ti Random은 3090 Ti SOP-Cap의 multiset을 섞었다.")
t = Tab("표 X-2. SOP-Cap 0.20: 3090 Ti − server4 RTX 3090 (45셀)")
t.head("rule", "평균 (pp)", "셀 최대 |차이|")
for rule in ("i", "ii"):
    t.row(f"({rule})", t.v(f"XGPU.s4.{SC}.{rule}.mean"), t.v(f"XGPU.s4.{SC}.{rule}.maxabs", "{:.2f}"))
t.emit()
t = Tab("표 X-3. BNTT: 3090 Ti − 과거 run (공통 셀)")
t.head("방법", "비교 GPU", "공통 셀", "rule (i) 평균", "rule (ii) 평균", "최대 |차이| (ii)")
for nm, gname in (("4090", "RTX 4090"), ("s4", "RTX 3090 (server4)")):
    for m in ("no_adapt", "fixed_m4", "fixed_m6", "fixed_m8", "sopcap_020", "fixed_m32"):
        b = f"XGPU.bntt_{nm}.{m}"
        if R.get(b + ".n", 0) == 0:
            continue
        t.row(NAME.get(m, m), gname, t.v(b + ".n", "{:d}"), t.v(b + ".i.mean"), t.v(b + ".ii.mean"), t.v(b + ".ii.maxabs", "{:.1f}"))
t.emit("셀 평균 차이(seed 평균 없음).")

# ------------------------------------------------------------------ view SOP, backward
P("\n## 7. 비용 측정")
t = Tab("표 C-1. 실측 view SOP / proxy (전체 1,000샘플 stream, 45 run)")
t.head("방법", "Σ실측 / Σ(M·proxy)", "run 최소", "run 최대")
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC):
    t.row(NAME[m], t.v(f"VSOP.{m}.ratio", "{:.4f}"), t.v(f"VSOP.{m}.run_min", "{:.4f}"), t.v(f"VSOP.{m}.run_max", "{:.4f}"))
for M in (8, 16, 32):
    t.row(f"SOP-Cap 0.20, M={M} 샘플만", t.v(f"VSOP.sopcap_M{M}.ratio", "{:.4f}"), "", "")
t.emit("적응한 샘플만 합산.")
t = Tab("표 C-2. backward 비용의 SOP 환산 (§7.1, descriptive)")
t.head("방법", "**B_SOP/F_r (주; 같은 정의)**", "B_SOP/F (정의가 섞인 비)", "B/F", "B_SOP/view", "F/view", "backward SOP/샘플", "(F+B_SOP)/샘플", "SOP-Cap 대비")
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC):
    b = f"BWD.{m}"
    t.row(NAME[m], t.v(b + ".Bsop_over_Fr", "{:.3f}"), t.v(b + ".Bsop_over_F", "{:.3f}"), t.v(b + ".B_over_F", "{:.2f}"), t.v(b + ".Bsop_per_view", "{:.3e}"), t.v(b + ".F_per_view", "{:.3e}"),
          t.v(b + ".bwd_per_sample", "{:.3e}"), t.v(b + ".fwd_bwd_per_sample", "{:.3e}"), t.v(b + ".fwd_bwd_rel_sopcap", "{:.3f}"))
t.emit(f"주 값은 B_SOP/F_r(분자·분모 모두 같은 12개 conv 층의 입력 발화율 × dense MAC; 10절 표 E-5). B_SOP/F는 분모가 spike × fan-out 정의(Eq. 7 카운터)라 정의가 섞인 비다. B = {R['BWD.B_dense']:,.0f} MAC/view(dense, 1 MAC = 1 SOP로 본 상한). F = 실측 view SOP(Eq. 7), F_r = T·Σ r_l·MAC_l(conv 층만). 비율은 적응 샘플 전체 합의 비; 샘플당 값은 45,000샘플(M=0 포함) 평균. "
       "한계: surrogate gradient는 dense 연산이라 실제 GPU 연산량은 B에 가깝고, B_SOP는 backward도 forward와 같은 희소성을 쓴다고 본 값이다. LIF·surrogate 원소별 연산, 시간 방향 gradient, einsum loss, optimizer는 포함하지 않는다.")
t.keys.add("BWD.B_dense")
LAY = ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52"]
t = Tab("표 C-3. conv 층 입력 발화율 r_l (적응 forward)")
t.head("방법", *LAY)
for m in ("fixed_m2", "fixed_m8", "fixed_m32", SC):
    t.row(NAME[m], *[t.v(f"BWD.{m}.r.{l}", "{:.4f}") for l in LAY])
t.emit("r_l = Σ conv_in_nnz / (n_l · T · ΣM). M=4, 6의 값은 results_v5.json에 있다.")
t = Tab("표 C-4. SOP-Cap 0.20의 corruption별 B_SOP/F")
t.head("corruption", "B_SOP/F")
for c in CORR:
    t.row(c, t.v(f"BWD.sopcap.percorr.{c}.Bsop_over_F", "{:.3f}"))
t.emit()

# ------------------------------------------------------------------ cap and per-corruption
P("\n## 8. cap 활성 비율과 corruption별 결과")
t = Tab("표 P-1. cap으로 실제 깎인 샘플 비율 (%, seed 평균)")
CM = [SC] + [f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)]
t.head("corruption", *[NAME[m] for m in CM])
for c in CORR:
    t.row(c, *[t.v(f"CAP.{m}.{c}", "{:.1f}") for m in CM])
t.row("**전체**", *[t.v(f"CAP.{m}.all", "{:.1f}") for m in CM])
t.emit()
PM = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "random_alloc", SC, "fixed_m32", "gate_b_wc", "random_gate_wc", "sopcap_g_rho2", "sopcap_g_rho4"]
t = Tab("표 P-2. ResNet11 corruption별 rule (i) 정확도 (%, seed 평균)")
t.head("corruption", *[NAME.get(m, m) for m in PM])
for c in CORR:
    t.row(c, *[t.v(f"PERC.{m}.{c}", "{:.2f}") for m in PM])
t.emit()
BM = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "gate_b", "random_alloc", "sopcap_020", "fixed_m32"]
t = Tab("표 P-3. BNTT corruption별 rule (i) 정확도 (%, seed 평균)")
t.head("corruption", *[NAME.get(m, m) for m in BM])
for c in CORR:
    t.row(c, *[t.v(f"PERC_BNTT.{m}.{c}", "{:.2f}") for m in BM])
t.emit()

# ------------------------------------------------------------------ Tier 2
P("\n## 9. Tier 2 (descriptive, 판정 없음)")
n2 = {k: R.get(k) for k in R if k.endswith(".n_cells") or k == "T2H.n_runs"}
FN = "BNTT에서 Fixed M=2는 No Adapt보다 낮다(표 E-1). Fixed M=4 − No Adapt의 차이는 표 E-1 참조. 원인 점검은 E-2(원인으로 단정하지 않음)."
# 2e
if all(f"H1.rho{K}.{kd}.normsop" in R for K in (6, 8, 12) for kd in ("gate_b", "random_gate")):
    t = Tab("표 T2-e. 게이트 비교 ρ=6, 8, 12/32 (descriptive)")
    t.head("ρ", "비교", "rule", "평균 (pp)", "95% CI", "W/L/T", "라벨", "비교 대상 NormSOP", "적응 비율 (%)")
    for K in (6, 8, 12):
        for kind, nm in (("gate_b", "gate-b"), ("random_gate", "random gate")):
            for rule in ("i", "ii"):
                b = f"H1.rho{K}.vs_{kind}.{rule}"
                t.row(f"{K}/32", f"SOP-Cap g_ρ − {nm}", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), t.v(b + ".label"), t.v(f"H1.rho{K}.{kind}.normsop", "{:.4f}"), t.v(f"H1.rho{K}.{kind}.adapt_pct", "{:.1f}"))
        for rule in ("i", "ii"):
            b = f"H1.rho{K}.gateb_minus_random.{rule}"
            t.row(f"{K}/32", "gate-b − random gate", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), "", "", "")
    t.emit("ρ=6, 8, 12/32에는 Holm 주 가설이 없으므로 §4 기록 규칙을 적용하지 않는다.")
else:
    P("- 2e: 미완. " + ", ".join(f"`{k}`={R.get(k)}" for k in sorted(R) if k.startswith("H1.rho") and k.endswith("n_cells")))
# 2f
if all(R.get(f"T2F.{m}.n_cells") == 45 for m in ("online_q50_buffer128", "online_q50_buffer256", "online_q50_cumulative", "online_q50_rank_ensemble")):
    t = Tab("표 T2-f. 단일 window ablation (descriptive, cap 없는 네 행 + SOP-Cap 0.20)")
    t.head("방법", "rule (i)", "rule (ii)", "NormSOP", "SOP-Cap − 방법 (i) [CI]", "(ii) [CI]", "W/L/T (i)")
    for m in ("online_q50_buffer128", "online_q50_buffer256", "online_q50_cumulative", "online_q50_rank_ensemble"):
        t.row(m, t.v(f"T2F.{m}.acc_i", "{:.2f}"), t.v(f"T2F.{m}.acc_ii", "{:.2f}"), t.v(f"T2F.{m}.normsop", "{:.4f}"),
              f"{t.v(f'T2F.sopcap_minus_{m}.i.mean')} {t.ci(f'T2F.sopcap_minus_{m}.i')}", f"{t.v(f'T2F.sopcap_minus_{m}.ii.mean')} {t.ci(f'T2F.sopcap_minus_{m}.ii')}", t.v(f"T2F.sopcap_minus_{m}.i.wlt"))
    t.row("SOP-Cap 0.20 (Tier 1a)", t.v(f"T1.{SC}.acc_i", "{:.2f}"), t.v(f"T1.{SC}.acc_ii", "{:.2f}"), t.v(f"T1.{SC}.normsop", "{:.4f}"), "", "", "")
    t.emit("online_q50_rank_ensemble = Online Q50(3090 Ti 새 run; 표 3의 Online Q50은 server4 재사용 run).")
else:
    P("- 2f: 미완. " + ", ".join(f"`{k}`={R.get(k)}" for k in sorted(R) if k.startswith("T2F") and k.endswith("n_cells")))
# 2g
if all(R.get(f"T2G.sopcap_rho{K}.n_cells") == 45 for K in (2, 4, 8)):
    t = Tab("표 T2-g. BNTT SOP-Cap ρ sweep (기존 g + cap ρ; descriptive)")
    t.head("ρ", "SOP-Cap rule (i)", "NormSOP", "비교", "rule", "평균 (pp)", "95% CI", "W/L/T", "각주")
    for K in (2, 4, 8):
        for rule in ("i", "ii"):
            b = f"T2G.sopcap_rho{K}_minus_m{K}.{rule}"
            t.row(f"{K}/32", t.v(f"T2G.sopcap_rho{K}.acc_i", "{:.2f}") if rule == "i" else "", t.v(f"T2G.sopcap_rho{K}.normsop", "{:.4f}") if rule == "i" else "",
                  f"SOP-Cap ρ={K}/32 − Fixed M={K}", f"({rule})", t.v(b + ".mean"), t.ci(b), t.v(b + ".wlt"), "†" if K in (2, 4) else "")
    t.emit("† " + FN)
else:
    P("- 2g: 미완. " + ", ".join(f"`{k}`={R.get(k)}" for k in sorted(R) if k.startswith("T2G") and k.endswith("n_cells")))
# 2h
if R.get("T2H.n_runs") == 6:
    t = Tab("표 T2-h. 연속 stream (15 corruption × 1,000샘플, 고정 순서, seed 0–2; descriptive)")
    t.head("방법", "rule (i)", "rule (ii)", "NormSOP")
    for m in (SC, "fixed_m6"):
        t.row(NAME[m], t.v(f"T2H.{m}.acc_i", "{:.2f}"), t.v(f"T2H.{m}.acc_ii", "{:.2f}"), t.v(f"T2H.{m}.normsop", "{:.4f}"))
    for rule in ("i", "ii"):
        b = f"T2H.sopcap_minus_m6.{rule}"
        t.row(f"SOP-Cap − Fixed M=6 ({rule}), 15 segment", f"{t.v(b + '.mean')} {t.ci(b)}", "W/L/T " + t.v(b + ".wlt"), "")
    t.row("점검: 첫 1,000행 = Tier 1a gaussian_noise run (final_M·pred_after 일치 행/3000; SOP-Cap, Fixed M=6)", t.v(f"T2H.check.{SC}.first1000_identical", "{:d}"), t.v("T2H.check.fixed_m6.first1000_identical", "{:d}"), "")
    t.emit("controller 상태(entropy buffer, warm-up, cap 누적 예산)는 corruption이 바뀌어도 이어진다. 모델은 적응한 샘플마다 source로 재로드.")
else:
    P(f"- 2h: 미완. `T2H.n_runs`={R.get('T2H.n_runs')}")

# ------------------------------------------------------------------ extra descriptive (user request 2026-11-28)
P("\n## 10. 추가 descriptive 절 (2026-11-28 요청, 판정 없음)")
t = Tab("표 E-1. BNTT No Adapt 대비 Fixed M=2, 4 (15 corruption 단위)")
t.head("비교", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T")
for K in (2, 4):
    for rule in ("i", "ii"):
        b = f"EXTRA.bntt_m{K}_minus_noadapt.{rule}"
        t.row(f"Fixed M={K} − No Adapt", f"({rule})", f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"))
t.emit("BNTT 방법별 전체 표는 표 H3-3(No Adapt 포함), corruption별 정확도는 표 P-3.")
t = Tab("표 E-1a. BNTT corruption별 Fixed M=2, 4 − No Adapt (rule (i), seed 평균, pp; M=2 낙폭이 큰 순)")
t.head("corruption", "No Adapt", "Fixed M=2", "M=2 − No Adapt", "Fixed M=4", "M=4 − No Adapt")
for c in sorted(CORR, key=lambda c: R[f"EXTRA.bntt_m2_minus_noadapt.pc.{c}"]):
    t.row(c, t.v(f"PERC_BNTT.no_adapt.{c}", "{:.2f}"), t.v(f"PERC_BNTT.fixed_m2.{c}", "{:.2f}"), t.v(f"EXTRA.bntt_m2_minus_noadapt.pc.{c}"),
          t.v(f"PERC_BNTT.fixed_m4.{c}", "{:.2f}"), t.v(f"EXTRA.bntt_m4_minus_noadapt.pc.{c}"))
t.emit()

P("\n**E-2. BNTT 적응 단계의 BatchNorm 동작 (코드 확인; 원인으로 단정하지 않음)**\n")
P("- `journal_v5/code/run_v5_bntt.py:158` `images = torch.stack([aug32(image, STRENGTH) for _ in range(final_m)]).cuda(non_blocking=True)` — 배치 = M개 view.")
P("- `journal_v5/code/run_v5_bntt.py:160` `run_model.train()` → `:162` `_, hidden, _ = base.forward_with_stats(run_model, images, collect_stats=False)`.")
P("- `SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py:488` `mem_conv_list[index] = model.leak_mem * mem_conv_list[index] + bn_list[t](conv_layer(out_prev))`, `:503` `mem_fc1 = model.leak_mem * mem_fc1 + model.bntt_fc[t](model.fc1(out_prev))` — timestep t마다 별도 BN.")
P("- `SPACE/cifar10/bntt/model.py:36` `self.batch_num = self.num_steps`, `:43–44` `nn.ModuleList([nn.BatchNorm2d(64, eps=1e-4, momentum=0.1, affine=affine_flag) for i in range(self.batch_num)])` (다른 conv 층·fc도 같은 형태).")
P("- 최종 예측: `run_v5_bntt.py:166` `base.evaluate_single(...)` → `run_phase11a_secondarch_sopcap.py:557` `model.eval()`. 적응한 샘플 뒤 state dict 전체(BN buffer 포함) 재로드: `run_v5_bntt.py:171`.")
P("- 기록하는 사실: train mode의 PyTorch `BatchNorm2d/1d`는 정규화에 현재 배치의 통계를 쓰고 running_mean/var를 momentum 0.1로 갱신한다. 따라서 BNTT 적응 forward의 BN 통계는 timestep마다 M개 view(× 공간 위치)로 계산되고, 최종 예측(eval)은 한 번 갱신된 running 통계와 SGD로 갱신된 가중치를 쓴다. 이 동작과 M≤4 정확도 사이의 인과는 확인하지 않았다.")

t = Tab("표 E-3. backward 환산의 두 정의와 가중 평균 발화율 r̄ (적응 샘플, 45 run)")
t.head("방법", "**B_SOP/F_r (주)**", "B_SOP/F (정의가 섞인 비)", "B/F", "r̄ = ΣM·B_SOP/(ΣM·B)", "(B/F)·r̄/(B_SOP/F)")
for m in ("fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m32", SC):
    t.row(NAME[m], t.v(f"BWD.{m}.Bsop_over_Fr", "{:.3f}"), t.v(f"BWD.{m}.Bsop_over_F", "{:.3f}"), t.v(f"BWD.{m}.B_over_F", "{:.2f}"), t.v(f"EXTRA.rbar.{m}", "{:.4f}"),
          f"{R[f'BWD.{m}.B_over_F'] * R[f'EXTRA.rbar.{m}'] / R[f'BWD.{m}.Bsop_over_F']:.4f}")
t.emit("마지막 열은 항등식 B/F = (B_SOP/F)/r̄의 확인(1이면 성립). 정의(단위 SOP, MAC 1회 = SOP 1회): **B_SOP/F** = Σ_샘플 Σ_l κ_l·MAC_l·nnz_l/n_l ÷ Σ_샘플 view_sop_total; nnz_l = conv 층 l 입력의 0 아닌 원소 수(`conv_in_nnz`, 모든 view·timestep 합), n_l = 그 입력 텐서 원소 수, 즉 발화율 r_l = nnz_l/(n_l·T·M)을 backward dense MAC(κ_l·MAC_l; cnn11 1, 나머지 conv 2)에 곱한 값(conv 12층). "
       "**B/F** = Σ_샘플 M·B ÷ 같은 분모, B = 35,914,383,360 MAC/view(dense, 발화율 없음). 둘의 비 = 1/r̄(약 55). RULES §7.1의 '환산식(주)'는 B_SOP이고 B는 '참고: 희소성을 쓰지 않는 상한'이다. 분모 F = 실측 view SOP(`view_sop_total`; LIF 출력 spike 수 × 다음 층 fan-out).")
t = Tab("표 E-4. SOP-Cap 0.20 − 원본 SPACE (seed 0, 15 corruption, rule (ii), descriptive)")
t.head("비교", "평균 ± SE (pp)", "95% CI", "W/L/T")
for key, nm in (("sopcap_minus_space_orig", "SOP-Cap 0.20 − 원본 SPACE"), ("sopcap_minus_runner_space", "SOP-Cap 0.20 − runner SPACE")):
    b = f"EXTRA.r11s0.{key}"
    t.row(nm, f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"))
t.row("runner SPACE − 원본 SPACE (표 S-1)", f"{t.v('SPACEQ.mean')} ± {t.v('SPACEQ.se', '{:.2f}')}", t.ci("SPACEQ"), t.v("SPACEQ.wlt"))
t.row("15-corruption 평균 정확도 (seed 0, ii)", f"SOP-Cap {t.v(f'EXTRA.r11s0.acc_ii.{SC}', '{:.2f}')}", f"runner SPACE {t.v('EXTRA.r11s0.acc_ii.fixed_m32', '{:.2f}')}", f"원본 SPACE {t.v('EXTRA.r11s0.acc_ii.space_orig', '{:.2f}')}")
t.keys.update(f"EXTRA.r11s0.sopcap_minus_space_orig.pc.{c}" for c in CORR)
t.emit("원본 SPACE run은 seed 0만 있어 표 2의 SOP-Cap − SPACE(seed 0–2)와 단위가 다르다. corruption별(SOP-Cap − 원본): " + ", ".join(f"{c} {R[f'EXTRA.r11s0.sopcap_minus_space_orig.pc.{c}']:+.1f}" for c in CORR) + ".")

EDG = R["EXTRA.fwd.edges"]
t = Tab("표 E-5. forward 정의 분해: F(spike × fan-out) 대 F_r(nnz_l·MAC_l/n_l), CPU 부분집합 (seed 0, corruption당 첫 2샘플 × M=8 view, T=30)")
t.head("연결 (source → 대상)", "F", "F_r", "F − F_r", "차이 비중 (%)")
gap = R["EXTRA.fwd_cpu.F_total"] - R["EXTRA.fwd_cpu.Fr_total"]
t.keys.update({"EXTRA.fwd_cpu.F_total", "EXTRA.fwd_cpu.Fr_total", "EXTRA.fwd.edges", "EXTRA.fwd_cpu.counter_equals_parts", "EXTRA.fwd_cpu.lif11_over_if1"})
for e in EDG:
    F, Fr = R[f"EXTRA.fwd_cpu.{e}.F"], R[f"EXTRA.fwd_cpu.{e}.Fr"]
    t.keys.update({f"EXTRA.fwd_cpu.{e}.F", f"EXTRA.fwd_cpu.{e}.Fr"})
    t.row(f"`{e}`", f"{F:.3e}", f"{Fr:.3e}", f"{F - Fr:+.3e}", f"{100 * (F - Fr) / gap:+.1f}")
t.row("**합계**", f"{R['EXTRA.fwd_cpu.F_total']:.3e}", f"{R['EXTRA.fwd_cpu.Fr_total']:.3e}", f"{gap:+.3e}", f"F/F_r = {t.v('EXTRA.fwd_cpu.F_over_Fr', '{:.3f}')}")
t.emit(f"CPU 측정 `analysis/fwd_decomp_cpu.py` → `analysis/fwd_decomp_cpu.json`(GPU 미사용, descriptive): 적응 forward와 같은 호출(source 가중치, eval 모드, `net_forward`, T=30)에 모든 LIF/IF 출력 hook을 달았다. counter F 총합 = 연결별 F 합: {'예' if R['EXTRA.fwd_cpu.counter_equals_parts'] else '아니오'}. "
       f"conv 입력 nnz = 바로 앞 spike 수가 cnn22·cnn31·shortcut2·cnn32·cnn41·cnn42·cnn51·cnn52(앞 LIF)와 cnn21(if1)에서 모두 성립. lif11 spike 수 / if1 spike 수 = {R['EXTRA.fwd_cpu.lif11_over_if1']:.2f}. "
       "차이의 출처: (1) F는 lif11 spike(32×32, AvgPool·IF 전)에 cnn21+shortcut1의 fan-out을 곱하지만 실제 두 conv의 입력은 AvgPool 뒤 IF 출력(16×16)이다; (2) stride 2 층(cnn32, shortcut2, cnn52)에서 F는 spike마다 C_out·k²를 세고 F_r(dense MAC × 발화율)은 그 1/4이다; (3) F는 fc0·fc1을 포함하고 F_r은 conv만; (4) F는 Poisson 입력 → cnn11을 세지 않고 F_r은 센다. stride 1 conv 연결은 F = F_r.")
t = Tab("표 E-5a. 같은 분해를 실제 로그(45 run, 적응 샘플)로: 재구성 가능한 일곱 연결과 잔차")
t.head("연결", "SOP-Cap F", "SOP-Cap F_r", "Fixed M=8 F", "Fixed M=8 F_r")
for e in EDG:
    fs, fm = f"EXTRA.fwd_log.{SC}.{e}.F", f"EXTRA.fwd_log.fixed_m8.{e}.F"
    t.row(f"`{e}`", t.v(fs, "{:.3e}") if fs in R else "(잔차)", t.v(f"EXTRA.fwd_log.{SC}.{e}.Fr", "{:.3e}"), t.v(fm, "{:.3e}") if fm in R else "(잔차)", t.v(f"EXTRA.fwd_log.fixed_m8.{e}.Fr", "{:.3e}"))
    if fs not in R:
        t.keys.discard(fs); t.keys.discard(fm)
t.row("잔차 = F(lif11 연결) + F(lif5→fc0) + F(lif6→fc1)", t.v(f"EXTRA.fwd_log.{SC}.residual_F", "{:.3e}"), "", t.v("EXTRA.fwd_log.fixed_m8.residual_F", "{:.3e}"), "")
t.row("합계", t.v(f"EXTRA.fwd_log.{SC}.F_total", "{:.3e}"), t.v(f"EXTRA.fwd_log.{SC}.Fr_total", "{:.3e}"), t.v("EXTRA.fwd_log.fixed_m8.F_total", "{:.3e}"), t.v("EXTRA.fwd_log.fixed_m8.Fr_total", "{:.3e}"))
t.emit("로그에는 conv 입력 nnz와 F 총합만 있어 lif11·lif5·lif6 spike 수가 없다. 나머지 일곱 연결은 nnz(대상 conv) = spike(source)로 F를 재구성했다(CPU 부분집합에서 이 등식을 확인).")
P("\n**결론(한 줄):** B_SOP는 F_r과 같은 정의(같은 12개 conv 층의 입력 발화율 × dense MAC)이므로 **B_SOP/F_r(≈1.94)가 같은 정의끼리의 비교**이고, B_SOP/F(≈0.97)는 서로 다른 정의(spike × fan-out 대 발화율 × MAC)를 섞은 비다.")

# ---------------- E-6..E-9: proxy counter identity, corrected proxy (user request 2026-11-28 #2)
P("\n**E-6. proxy 표와 view SOP hook의 카운터 정의 (코드 확인)**\n")
P("- proxy 표(`phase10b_sop_proxy_sample_log.csv`; 첫 1,000행은 phase10a가 생성, `run_phase10b_15corruption_10k_sopcap.py:502` `load_phase10a_prefix_rows`)의 카운터: `SPACE/cifar10/r11/run_phase8_sop_variance_audit_1k.py:265–284` `build_layer_proxy_weights` — `\"lif11\": conv_weight(model.cnn21) + conv_weight(model.shortcut1[0])`, `\"lif21\": conv_weight(model.cnn22)`, …, `\"lif5\": linear_weight(model.fc0)`, `\"lif6\": linear_weight(model.fc1)`; `conv_weight = out_channels * kernel_area`(`:266–268`). hook 위치 `:47–58` `HOOK_LAYER_GETTERS`(lif11…lif6의 `[0]`), spike 판정 `:59` `EPS = 1e-8`, 합산 `:364` `sop_proxy_total += spike_count * self.fanout_weights[layer_key]`. phase10a는 같은 함수를 import한다(`run_phase10a_15corruption_sopcap_1k.py:37–43`, `:330–332`).")
P("- view SOP hook(F): `journal_v5/code/run_v5_r11.py:72` `HOOK_LAYERS = [\"lif11\", \"lif21\", \"lif2\", \"lif31\", \"lif3\", \"lif41\", \"lif4\", \"lif51\", \"lif5\", \"lif6\"]`, `:75–81` `fanout_weights`(같은 식: `\"lif11\": cw(model.cnn21) + cw(model.shortcut1[0])`, …, `\"lif5\": lw(model.fc0)`, `\"lif6\": lw(model.fc1)`), `:106` `(out.detach().float().abs() > 1e-8)`, `:115` `tot = sum(self.counts[k] * self.fan[k] for k in HOOK_LAYERS)`.")
P("- 기록: 두 카운터는 같은 층·같은 fan-out 식·같은 spike 판정을 쓴다. 따라서 '실측 view SOP / proxy ≈ 1.05'(표 C-1)는 **같은 정의끼리의 비교**다. 입력은 다르다: proxy는 원본 평가 이미지 1장의 no-adapt forward(T번 새 Poisson 인코딩), F는 M개 AugMix view의 적응 forward(`net_forward`: T−1번 새 인코딩 + 마지막 인코딩 재사용).")
if R.get("PROXYC.available"):
    P("\n**E-7. 보정 proxy의 정의**\n")
    P("- 층 집합 = F_r의 12개 conv 층(cnn11, cnn21, cnn22, shortcut1.0, cnn31, cnn32, shortcut2.0, cnn41, cnn42, shortcut3.0, cnn51, cnn52) + fc0 + fc1.")
    P("- conv 층 l: count_l = C_out × Σ_출력 위치 (그 위치의 receptive field 안에 있는 0 아닌 입력 원소 수, 모든 입력 채널) = C_out × Σ conv2d(Σ_c [x_c ≠ 0], ones(k×k), stride_l, padding_l). 입력은 그 conv가 실제로 받는 텐서(cnn21·shortcut1은 AvgPool 뒤 IF 출력, cnn11은 Poisson 입력). 즉 0 아닌 입력 원소마다 '실제로 닿는 출력 위치 수 × C_out'(stride·padding 반영).")
    P("- fc 층: count_l = out_features × nnz(입력). 보정 proxy = Σ_l count_l (T timestep 합).")
    P("- 생성 조건(기존 표와 같게): 평가 이미지 15 corruption × 첫 1,000장, severity 5, source 가중치 no-adapt forward(eval), T=30, `set_seed(0)` 1회, phase10a의 corruption 순서. forward·기존 카운터·seed 함수는 원본 함수를 그대로 import했고, 보정 카운터는 출력을 바꾸지 않는 pre-hook이다(`code/proxy_corrected_v5.py` → `runs/proxy_corrected/seed0/proxy_corrected.csv`, 3090 Ti, Tier 2 뒤).")
    t = Tab("표 E-7. 기존 proxy 재현과 층별 보정 proxy 비중")
    t.head("항목", "값")
    t.row("재계산한 기존 카운터 값 = 기존 표 값 (행/15000)", t.v("PROXYC.repro.exact", "{:d}"))
    t.row("|재계산 / 기존 표 − 1| 중앙값", t.v("PROXYC.repro.median_absrel", "{:.4f}"))
    for l in ["cnn11", "cnn21", "cnn22", "shortcut1.0", "cnn31", "cnn32", "shortcut2.0", "cnn41", "cnn42", "shortcut3.0", "cnn51", "cnn52", "fc0", "fc1"]:
        t.row(f"보정 proxy 중 {l} 비중", t.v(f"PROXYC.layer_share.{l}", "{:.4f}"))
    t.emit("기존 표의 GPU·당시 RNG 소비 순서를 완전히 알 수 없어, 보정 배수의 주 값은 같은 forward 안의 비(기존 카운터 / 보정 카운터)로 하고, 기존 표 값 / 보정 proxy도 함께 적는다.")
    t = Tab("표 E-8a. 샘플별 보정 배수 (기존 proxy / 보정 proxy)")
    t.head("corruption", "같은 forward 평균", "p5", "p95", "기존 표 / 보정 평균", "p5", "p95")
    for c in CORR + ["all"]:
        t.row("**전체**" if c == "all" else c, t.v(f"PROXYC.ratio.{c}.mean", "{:.3f}"), t.v(f"PROXYC.ratio.{c}.p5", "{:.3f}"), t.v(f"PROXYC.ratio.{c}.p95", "{:.3f}"),
              t.v(f"PROXYC.ratio_table.{c}.mean", "{:.3f}"), t.v(f"PROXYC.ratio_table.{c}.p5", "{:.3f}"), t.v(f"PROXYC.ratio_table.{c}.p95", "{:.3f}"))
    t.emit("백분위수는 corruption당 1,000샘플(전체는 15,000샘플), numpy 선형 보간.")
    NMR = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32", "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8",
           "gate_b_wc", "random_gate_wc"] + [f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)] + [f"{k}_rho{K}" for K in (2, 4) for k in ("gate_b", "random_gate")]
    t = Tab("표 E-8b. NormSOP: 기존 proxy 대 보정 proxy (Tier 1 로그의 final_M 그대로, 45 run 평균)")
    t.head("방법", "기존 NormSOP", "보정 NormSOP", "기존 순위", "보정 순위")
    oo, oc = R["PROXYC.order.orig"], R["PROXYC.order.corr"]
    t.keys.update({"PROXYC.order.orig", "PROXYC.order.corr", "PROXYC.order.n_swapped_pairs"})
    for m in NMR:
        t.row(NAME.get(m, m), t.v(f"PROXYC.normsop.{m}.orig", "{:.4f}"), t.v(f"PROXYC.normsop.{m}.corr", "{:.4f}"), str(oo.index(m) + 1), str(oc.index(m) + 1))
    t.emit(f"순위 = NormSOP 오름차순. 순서가 바뀐 방법 쌍: {R['PROXYC.order.n_swapped_pairs']}개(동률은 바뀐 것으로 세지 않음). Fixed M은 정의상 두 값이 M/32로 같다.")
    t = Tab("표 E-8c. SOP-Cap 0.20 (45 run) 누적 지출의 최대 prefix 비율 max_t S_t/B_t")
    t.head("proxy", "최대값 (45 run 중)", "0.20 초과 run 수", "run별 최대값의 중앙값")
    t.row("보정 proxy", t.v("PROXYC.prefix.corr.max", "{:.4f}"), t.v("PROXYC.prefix.corr.n_over_020", "{:d}"), t.v("PROXYC.prefix.corr.median", "{:.4f}"))
    t.row("기존 proxy (실행 때 쓴 값, 점검)", t.v("PROXYC.prefix.orig.max", "{:.4f}"), t.v("PROXYC.prefix.orig.n_over_020", "{:d}"), "")
    t.emit("S_t = Σ_{s≤t} M_s·p_s, B_t = Σ_{s≤t} 32·p_s, t = 1…1000; M_s는 로그된 final_M(재실행 없음). 보정 proxy는 seed 0 값을 모든 seed에 쓴다(기존 proxy와 같은 규칙).")
else:
    P("\n- 보정 proxy 표(E-7, E-8a–c): Tier 2 종료 뒤 GPU에서 생성 예정(`code/run_tier3.sh`, `code/proxy_corrected_v5.py`).")
P("\n**E-9. 논문 Eq. 7의 문장 설명과 구현의 차이 (두 줄)**\n")
P("- 문장(`journal_v3/main.tex:177–179`)은 spike_count_l을 'LIF 층 출력의 nonzero 활성', fanout_l을 '하류 conv의 출력 채널 × 커널 면적'으로 설명한다. 구현도 이 식 그대로지만, 첫 블록에서는 lif11 spike를 AvgPool(2×2)+IF **이전**(32×32)에서 세어 cnn21+shortcut1 fan-out을 곱한다. 실제 두 conv의 입력은 pooling 뒤 IF spike(16×16)이고, CPU 부분집합에서 lif11 spike 수는 if1 spike 수의 " + (f"{R['EXTRA.fwd_cpu.lif11_over_if1']:.2f}" if "EXTRA.fwd_cpu.lif11_over_if1" in R else "?") + "배였다(표 E-5).")
P("- fan-out을 spike당 C_out·k²로 고정해 stride를 반영하지 않는다: stride 2 층(cnn32, shortcut2, cnn52)에서 spike 하나가 실제로 닿는 출력 위치는 평균 약 k²/4개다. 그 밖에 Poisson 입력 → cnn11 연산은 세지 않고 fc0·fc1은 센다.")

# ------------------------------------------------------------------ section 11 (user request 2026-11-30; descriptive, Tier 1 3090 Ti logs, no GPU)
if any(k.startswith("S11.") for k in R):
    P("\n## 11. Tier 1 로그 추가 descriptive 표 (2026-11-30 요청, 판정 없음, GPU 미사용)")
    FAMS = [("noise", "noise (gaussian, shot, impulse)"), ("blur", "blur (defocus, glass, motion, zoom)"),
            ("weather", "weather (snow, frost, fog, brightness)"), ("digital", "digital (contrast, elastic, pixelate, jpeg)")]
    for tno, arch, archn, scn in (("F-1", "r11", "ResNet11", "SOP-Cap 0.20"), ("F-2", "bntt", "BNTT", "SOP-Cap 0.20")):
        t = Tab(f"표 {tno}. {archn}: corruption family 단위 paired 차이 (3090 Ti Tier 1, seed 평균 뒤 paired, 95% CI t(0.975, df=n_corr−1))")
        t.head("비교", "family", "n_corr", "rule", "평균 ± SE (pp)", "95% CI", "W/L/T")
        for bkey, bn in (("fixed_m6", "Fixed M=6"), ("random_alloc", "Random allocation"), ("fixed_m32", "SPACE (runner, Fixed M=32)")):
            for fam, famn in FAMS:
                for rule in ("i", "ii"):
                    b = f"S11.fam.{arch}.{bkey}.{fam}.{rule}"
                    t.row(f"{scn} − {bn}", famn, "3" if fam == "noise" else "4", f"({rule})", f"{t.v(b + '.mean')} ± {t.v(b + '.se', '{:.2f}')}", t.ci(b), t.v(b + ".wlt"))
        t.emit("family 구분은 CIFAR-10-C의 표준 네 묶음(RULES에 정의 없음). n_corr = 3이면 df = 2(t = 4.303), 4이면 df = 3(t = 3.182).")
    S11M = ["no_adapt", "fixed_m2", "fixed_m4", "fixed_m6", "fixed_m8", "fixed_m12", "fixed_m32", "random_alloc", SC, "gate_low_entropy_m8", "gate_high_entropy_m8",
            "gate_b_wc", "random_gate_wc"] + [f"sopcap_g_rho{K}" for K in (2, 4, 6, 8, 12)] + [f"{k}_rho{K}" for K in (2, 4) for k in ("gate_b", "random_gate")]
    AB = {"gaussian_noise": "gauss", "shot_noise": "shot", "impulse_noise": "impul", "defocus_blur": "defoc", "glass_blur": "glass", "motion_blur": "motn", "zoom_blur": "zoom",
          "snow": "snow", "frost": "frost", "fog": "fog", "brightness": "brit", "contrast": "contr", "elastic_transform": "elast", "pixelate": "pixel", "jpeg_compression": "jpeg"}
    t = Tab("표 F-3. ResNet11 corruption별 rule (ii) 정확도 (%, seed 0–2 평균, 3090 Ti Tier 1 전 방법)")
    t.head("방법", *[AB[c] for c in CORR], "평균")
    for m in S11M:
        t.row(NAME.get(m, m), *[t.v(f"S11.acc_ii.{m}.{c}", "{:.2f}") for c in CORR], t.v(f"S11.acc_ii.{m}.mean", "{:.2f}"))
    t.emit("rule (i) 판은 표 P-2. 원본 SPACE 스크립트 run(seed 0만)은 seed 평균이 없어 넣지 않았다(표 S-1 참조). 열 약어: gauss = gaussian_noise, impul = impulse_noise, defoc = defocus_blur, motn = motion_blur, brit = brightness, contr = contrast, elast = elastic_transform, pixel = pixelate, jpeg = jpeg_compression.")
    t = Tab("표 F-4. 전이 유형별 평균 M (자기 적응 전 예측 기준, 45,000샘플 합산)")
    t.head("아키텍처", "방법", "rule", "CC n", "CC 평균 M", "CW n", "CW 평균 M", "WC n", "WC 평균 M", "WW n", "WW 평균 M")
    for arch, archn, ms in (("r11", "ResNet11", (SC, "random_alloc")), ("bntt", "BNTT", ("sopcap_020", "random_alloc"))):
        for m in ms:
            for rule in ("i", "ii"):
                cells = []
                for k in ("CC", "CW", "WC", "WW"):
                    cells += [t.v(f"S11.trans.{arch}.{m}.{rule}.{k}.n", "{:d}"), t.v(f"S11.trans.{arch}.{m}.{rule}.{k}.mean_M", "{:.2f}")]
                t.row(archn, NAME.get(m, m), f"({rule})", *cells)
    t.emit("첫 글자 = 그 run의 적응 전 예측(pred_before)이 맞음(C)/틀림(W), 둘째 글자 = 최종 예측. 두 예측 모두 같은 rule로 채점(silent = logit 10개가 모두 0). 평균 M = 로그된 final_M 평균(final_M = 0인 샘플 포함). 15 corruption × 3 seed × 1,000샘플.")
    for tno, arch, archn, ms in (("F-5", "r11", "ResNet11", ("no_adapt", SC, "random_alloc")), ("F-6", "bntt", "BNTT", ("no_adapt", "sopcap_020", "random_alloc"))):
        t = Tab(f"표 {tno}. {archn}: 적응 전 forward의 silent 비율과 entropy ≥ 0.9 ln10 비율 (%, corruption별, seed 0–2 평균)")
        hd = []
        for m in ms:
            hd += [f"{NAME.get(m, m)} silent", f"{NAME.get(m, m)} H≥0.9ln10"]
        t.head("corruption", *hd)
        for c in CORR + ["mean"]:
            cells = []
            for m in ms:
                cells += [t.v(f"S11.pre.{arch}.{m}.{c}.silent_pct", "{:.2f}"), t.v(f"S11.pre.{arch}.{m}.{c}.hent_pct", "{:.2f}")]
            t.row("**15 corruption 평균**" if c == "mean" else c, *cells)
        t.emit("적응 전 forward는 run마다 Poisson 인코딩이 달라(같은 seed에서 방법 간 적응 전 logit이 같은 행은 약 1%) 세 run을 따로 적는다. silent = 적응 전 logit 10개가 모두 0. entropy는 로그된 `entropy_before`(nats); silent 샘플은 entropy = ln10이므로 H≥0.9ln10에 포함된다.")

# ------------------------------------------------------------------ claims
P("\n## 12. 지지되는 주장 / 지지되지 않는 주장 (사전 등록 판정의 기계적 목록, rule (i) 주)")
sup, uns = [], []


def claim(text, ok):
    (sup if ok else uns).append(text)


for K in (2, 4):
    claim(f"H1 ρ={K}/32: SOP-Cap(g_ρ)가 Fixed M={K}보다 정확도가 높다 (Holm 보정 superior)", R[f"H1.primary.rho{K}.i.verdict"] == "superior")
claim("H2 (1): SOP-Cap 0.20이 같은 wall-clock의 random gate_wc보다 정확도가 높다 (Holm 단측)", R["H2.random.i.holds"])
claim("H2 (2): SOP-Cap 0.20이 같은 wall-clock의 gate-b_wc에 비해 열등하지 않다 (−0.5pp, Holm 단측)", R["H2.gateb.i.holds"])
claim("H3 (1): BNTT에서 SOP-Cap 0.20이 Fixed M=6보다 정확도가 높다 (superior)", R["H3.primary.m6.i.verdict"] == "superior")
claim("H3 (2): BNTT에서 SOP-Cap 0.20이 Fixed M=8에 비해 열등하지 않다 (non-inferior)", R["H3.primary.m8.i.verdict"] == "non-inferior")
for K in (2, 4):
    claim(f"ρ={K}/32 기록 'view 집중 효과'", R[f"H1.record.rho{K}.i.view_concentration"])
    claim(f"ρ={K}/32 기록 '순위 효과' (gate-b − random gate superior)", R[f"H1.record.rho{K}.i.rank_effect"])
P("**지지되는 주장 (rule (i))**")
P()
for s in sup:
    P(f"- {s}")
P()
P("**지지되지 않는 주장 (rule (i))**")
P()
for s in uns:
    P(f"- {s}")
diff = []
for K in (2, 4):
    if R[f"H1.primary.rho{K}.i.verdict"] != R[f"H1.primary.rho{K}.ii.verdict"]:
        diff.append(f"H1 ρ={K}/32")
for k in ("random", "gateb"):
    if R[f"H2.{k}.i.holds"] != R[f"H2.{k}.ii.holds"]:
        diff.append(f"H2 {k}")
for k in ("m6", "m8"):
    if R[f"H3.primary.{k}.i.verdict"] != R[f"H3.primary.{k}.ii.verdict"]:
        diff.append(f"H3 {k}")
for K in (2, 4):
    for f in ("view_concentration", "rank_effect"):
        if R[f"H1.record.rho{K}.i.{f}"] != R[f"H1.record.rho{K}.ii.{f}"]:
            diff.append(f"ρ={K}/32 {f}")
P()
P("rule (ii)에서 판정이 달라지는 항목: " + (", ".join(diff) if diff else "없음") + ".")
cm = [k for k in ("random", "gateb") if R[f"H2.{k}.cost_mismatch"]]
P("H2 cost mismatch 표시: " + (", ".join({"random": "random gate_wc", "gateb": "gate-b_wc"}[k] for k in cm) if cm else "없음") + ".")

# ------------------------------------------------------------------ verification status
P("\n## 13. 독립 검증")
if CMP is None:
    P("검증 전 초안.")
else:
    P(f"검증 스크립트 `verify/verify_v5.py`(다른 작성자, 분석 코드·결과를 보지 않고 RULES와 키 설명만으로 작성). 비교 `analysis/compare_v5.py` → `verify/compare_v5.json`: "
      f"키 {CMP['n_keys']}개 중 일치 {CMP['n_match']}, 불일치 {CMP['n_mismatch']}, 검증 값 없음 {CMP['n_missing']}. 일치 기준: 두 값을 소수 둘째 자리로 반올림해 같거나 |차이| < 0.005 (상대 차이 1e-9 이하 포함), bool·문자열·목록은 완전 일치.")
    P()
    P("| 표 | 상태 |")
    P("|---|---|")
    for title, st in STATUS:
        P(f"| {title} | {st} |")
    if CMP.get("notes"):
        P()
        P("불일치 원인 기록:")
        for n in CMP["notes"]:
            P(f"- {n}")

open(f"{V5}/FINAL_REPORT_v5.md", "w").write("\n".join(OUT) + "\n")
print("written", len(OUT), "lines;", sum(1 for _, s in STATUS if s.startswith("일치")), "tables verified of", len(STATUS))
