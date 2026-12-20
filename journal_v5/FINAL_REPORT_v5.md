# FINAL_REPORT_v5 — 사전 등록 v5 결과 (H1/H2/H3)

생성: 2026-11-30 13:50 UTC, `analysis/make_report_v5.py`. 규칙 `RULES_PRE_RESULTS_v5_journal.md` (sha256 `09a303e0…107117`, 기록 2026-11-23 07:59:10 UTC). 모든 수치는 per-sample 로그에서 `analysis/analyze_v5.py`로 계산했고, 독립 검증 스크립트(`verify/verify_v5.py`, 다른 작성자)가 다시 계산해 소수점 둘째 자리까지 일치한 표만 싣는다(맨 끝 검증 표). 해석·논문 문장은 쓰지 않는다.

## 0. 실행 기록

- Tier 1: 2026-11-23 07:59:11 – 2026-11-27 19:52:53 UTC, server3 RTX 3090 Ti 한 장(UUID GPU-a9f277ce…), ResNet11과 BNTT 모두. ledger의 Tier 1 run 1,656개 모두 rc=0, FAILED/INVALID/DISCARDED 0건, 시작 시 다른 GPU 프로세스가 있던 run 0개.
- 45-stream 재사용 확인: 45개 stream 모두 final_M·pred_after 일치(불일치 행 0) → server4 RTX 3090 run(Online Q50, SOP-Cap 0.30, view cap, threshold (a)/(b) seed 0) 재사용, 재실행 없음.
- BNTT 게이트(2026-11-26 18:03 UTC): 자기 재현성 final_M 불일치 0, 최종 예측 불일치 0 → 통과. runner-SPACE − 원본 BNTT SPACE (rule (ii), seed 0): gaussian_noise 78.3 − 79.4 = -1.1pp, contrast 23.3 − 22.9 = +0.4pp (ledger `BNTT_GATE`).
- silent 정의 동치성: v5 run 1,980,000행에서 '최종 logit 10개가 모두 0'과 'margin_after == 0'이 다른 행 0개, 기록된 silent_after 열과 다른 행 0개.
- 결과를 본 뒤 재실행한 run 없음. Tier 2 job 목록(`code/gen_jobs_tier2.py`, `code/gen_jobs_tier2h.py`, 연속 stream 러너 `code/run_v5_r11_stream.py`)은 Tier 1 종료 뒤, Tier 1 결과를 보기 전에 만들고 해시를 ledger `TIER2_PLAN`에 남겼다.
- 판정 표기: superior = CI 하한 > 0, non-inferior = CI 하한 ≥ −0.5pp, not shown = 그 외(§2). 차이는 모두 'SOP-Cap − 비교 대상'(다른 경우 명시), 단위 15 corruption(seed 평균 뒤 paired), 95% CI t(0.975, 14). W/L/T는 corruption 수.

## 1. H1: ρ sweep (ResNet11, 3090 Ti)

**표 H1-1. 주 가설 (Holm m=2, 양측 paired t, df=14)**

| 비교 | rule | 평균 ± SE (pp) | 95% CI | W/L/T | p (양측) | Holm p | 판정 |
|---|---|---|---|---|---|---|---|
| SOP-Cap g_ρ − Fixed M=2 (ρ=2/32) | (i) 주 | +1.12 ± 1.36 | [-1.79, +4.04] | 12/3/0 | 0.4222 | 0.8444 | not shown |
| SOP-Cap g_ρ − Fixed M=2 (ρ=2/32) | (ii) 보조 | +1.26 ± 1.25 | [-1.43, +3.96] | 12/3/0 | 0.3307 | 0.6615 | not shown |
| SOP-Cap g_ρ − Fixed M=4 (ρ=4/32) | (i) 주 | +0.09 ± 0.51 | [-1.00, +1.18] | 10/5/0 | 0.8607 | 0.8607 | not shown |
| SOP-Cap g_ρ − Fixed M=4 (ρ=4/32) | (ii) 보조 | +0.13 ± 0.49 | [-0.91, +1.18] | 10/5/0 | 0.7916 | 0.7916 | not shown |

판정 규칙: Holm 조정 p < 0.05이고 평균 > 0이면 superior, 아니면 not shown.

**표 H1-2. ρ별 SOP-Cap(g_ρ) − Fixed M=32ρ (ρ=6, 8, 12는 descriptive, 세 범주 라벨)**

| ρ | rule | 평균 (pp) | 95% CI | W/L/T | 라벨 | SOP-Cap 정확도 | Fixed M 정확도 |
|---|---|---|---|---|---|---|---|
| 2/32 | (i) | +1.12 | [-1.79, +4.04] | 12/3/0 | not shown | 67.02 | 65.90 |
| 2/32 | (ii) | +1.26 | [-1.43, +3.96] | 12/3/0 | not shown | 67.20 | 65.93 |
| 4/32 | (i) | +0.09 | [-1.00, +1.18] | 10/5/0 | not shown | 67.71 | 67.62 |
| 4/32 | (ii) | +0.13 | [-0.91, +1.18] | 10/5/0 | not shown | 67.87 | 67.74 |
| 6/32 | (i) | +0.12 | [-0.46, +0.71] | 9/5/1 | non-inferior | 68.03 | 67.91 |
| 6/32 | (ii) | +0.16 | [-0.40, +0.71] | 9/5/1 | non-inferior | 68.20 | 68.04 |
| 8/32 | (i) | +0.01 | [-0.37, +0.39] | 8/7/0 | non-inferior | 68.17 | 68.16 |
| 8/32 | (ii) | +0.03 | [-0.33, +0.39] | 8/7/0 | non-inferior | 68.33 | 68.30 |
| 12/32 | (i) | -0.03 | [-0.31, +0.25] | 8/7/0 | non-inferior | 68.03 | 68.07 |
| 12/32 | (ii) | -0.03 | [-0.31, +0.25] | 8/7/0 | non-inferior | 68.19 | 68.22 |

정확도는 45셀 평균(%).

**표 H1-3. ρ별 비용 (SOP-Cap g_ρ, 45 run 평균)**

| ρ | 실측 NormSOP | uncapped g_ρ NormSOP | cap 적용 샘플 (%) | 평균 M | M=0 (%) | M=8 (%) | M=16 (%) | M=32 (%) |
|---|---|---|---|---|---|---|---|---|
| 2/32 | 0.0579 | 0.0831 | 3.9 | 2.101 | 85.4 | 8.0 | 4.0 | 2.6 |
| 4/32 | 0.1164 | 0.1357 | 3.3 | 4.118 | 72.6 | 13.8 | 8.4 | 5.2 |
| 6/32 | 0.1749 | 0.1895 | 2.7 | 6.113 | 60.3 | 19.4 | 12.2 | 8.2 |
| 8/32 | 0.2342 | 0.2461 | 2.3 | 8.084 | 47.5 | 25.8 | 15.7 | 10.9 |
| 12/32 | 0.3563 | 0.3640 | 1.7 | 12.035 | 21.4 | 39.4 | 23.0 | 16.3 |

Fixed M=32ρ의 NormSOP는 정의상 ρ다.

**표 H1-4. 게이트 비교 (ρ=2/32, 4/32; Tier 1b, descriptive 라벨)**

| ρ | 비교 | rule | 평균 (pp) | 95% CI | W/L/T | 라벨 | 비교 대상 NormSOP | 적응 비율 (%) |
|---|---|---|---|---|---|---|---|---|
| 2/32 | SOP-Cap g_ρ − gate-b | (i) | -0.65 | [-1.09, -0.21] | 4/11/0 | not shown | 0.0612 | 26.7 |
| 2/32 | SOP-Cap g_ρ − gate-b | (ii) | -0.62 | [-1.03, -0.20] | 4/11/0 | not shown | 0.0612 | 26.7 |
| 2/32 | SOP-Cap g_ρ − random gate | (i) | +0.61 | [+0.27, +0.95] | 12/3/0 | superior | 0.0625 | 25.0 |
| 2/32 | SOP-Cap g_ρ − random gate | (ii) | +0.61 | [+0.28, +0.93] | 12/3/0 | superior | 0.0625 | 25.0 |
| 2/32 | gate-b − random gate | (i) | +1.26 | [+0.79, +1.73] | 14/1/0 |  |  |  |
| 2/32 | gate-b − random gate | (ii) | +1.22 | [+0.77, +1.68] | 14/1/0 |  |  |  |
| 4/32 | SOP-Cap g_ρ − gate-b | (i) | -0.32 | [-0.78, +0.14] | 4/10/1 | not shown | 0.1172 | 49.8 |
| 4/32 | SOP-Cap g_ρ − gate-b | (ii) | -0.31 | [-0.76, +0.14] | 4/10/1 | not shown | 0.1172 | 49.8 |
| 4/32 | SOP-Cap g_ρ − random gate | (i) | +0.58 | [+0.21, +0.96] | 12/3/0 | superior | 0.1250 | 50.0 |
| 4/32 | SOP-Cap g_ρ − random gate | (ii) | +0.58 | [+0.21, +0.96] | 12/3/0 | superior | 0.1250 | 50.0 |
| 4/32 | gate-b − random gate | (i) | +0.91 | [+0.27, +1.54] | 14/1/0 |  |  |  |
| 4/32 | gate-b − random gate | (ii) | +0.89 | [+0.26, +1.53] | 14/1/0 |  |  |  |

gate-b·random gate의 M_g는 8(ρ=2/32: f=0.25, ρ=4/32: f=0.5).

**표 H1-5. 기록 규칙 (§4 해석 규칙, 기계 적용)**

| ρ | rule | 'view 집중 효과' | '순위 효과' |
|---|---|---|---|
| 2/32 | (i) | 아니오 | 예 |
| 2/32 | (ii) | 아니오 | 예 |
| 4/32 | (i) | 아니오 | 예 |
| 4/32 | (ii) | 아니오 | 예 |

'view 집중 효과' = 주 가설 superior(보정 포함) 그리고 SOP-Cap g_ρ − random gate의 CI가 0을 포함. '순위 효과' = gate-b − random gate superior(CI 하한 > 0).

## 2. H2: 총 비용 (ResNet11, 3090 Ti, SOP-Cap ρ=0.20)

**표 H2-1. 주 가설 (Holm m=2, 단측 paired t, df=14, 조정 p < 0.025)**

| 가설 | rule | 평균 ± SE (pp) | 95% CI | W/L/T | 단측 p | Holm p | 성립 | cost mismatch | (T) 비율−1 | (R) 비율−1 |
|---|---|---|---|---|---|---|---|---|---|---|
| SOP-Cap − random gate_wc superior | (i) 주 | +0.92 ± 0.18 | [+0.52, +1.31] | 13/2/0 | 9.9e-05 | 0.0002 | 예 | 아니오 | +8.7% | +0.8% |
| SOP-Cap − random gate_wc superior | (ii) 보조 | +0.90 ± 0.19 | [+0.49, +1.30] | 12/2/1 | 0.00017 | 0.00033 | 예 | 아니오 | +8.7% | +0.8% |
| SOP-Cap − gate-b_wc non-inferior (−0.5pp) | (i) 주 | -0.09 ± 0.14 | [-0.39, +0.21] | 6/8/1 | 0.0052 | 0.0052 | 예 | 아니오 | +9.9% | +2.3% |
| SOP-Cap − gate-b_wc non-inferior (−0.5pp) | (ii) 보조 | -0.07 ± 0.14 | [-0.37, +0.22] | 6/8/1 | 0.0038 | 0.0038 | 예 | 아니오 | +9.9% | +2.3% |

cost mismatch: (T) 타이밍 run 또는 (R) 정확도용 본 run의 적응 wall-clock이 SOP-Cap과 10% 넘게 다르면 표시(판정은 그대로). 비율 = 비교 대상/SOP-Cap − 1(양수 = 비교 대상이 더 비쌈).

**표 H2-2. 방법별 정확도·비용 (45셀/45 run 평균)**

| 방법 | rule (i) | rule (ii) | NormSOP | 적응 비율 (%) |
|---|---|---|---|---|
| SOP-Cap 0.20 | 67.99 | 68.14 | 0.1980 |  |
| gate-b_wc | 68.08 | 68.21 | 0.1194 | 50.7 |
| random gate_wc | 67.07 | 67.24 | 0.1268 | 50.7 |

SOP-Cap의 적응 비율은 표 1의 M=0 비율에서 알 수 있다.

**표 H2-3. 샘플당 wall-clock (ms; 타이밍 run: seed 0, 첫 300샘플, 15 corruption, 2회 반복, 단독)**

| 방법 | 적응 (T) | 적응 (R) | 총 시간 | 총 p50 | 총 p95 | 총 p99 | 적응 p95 | 적응 p99 | 에너지 (mJ/샘플) |
|---|---|---|---|---|---|---|---|---|---|
| SOP-Cap 0.20 | 113.7 | 146.1 | 190.8 | 78.1 | 411.9 | 423.1 | 335.9 | 341.1 | 25584.1 |
| No Adapt | 0.0 |  | 76.6 | 75.6 | 77.4 | 105.4 | 0.0 | 0.0 | 0.0 |
| Fixed M=2 | 235.9 | 279.0 | 312.5 | 303.7 | 343.6 | 375.0 | 266.5 | 296.1 | 36952.6 |
| Fixed M=4 | 238.3 | 282.9 | 315.3 | 305.4 | 345.6 | 377.9 | 268.4 | 299.4 | 39390.7 |
| Fixed M=6 | 241.2 | 285.3 | 318.0 | 308.0 | 348.1 | 379.6 | 270.9 | 302.9 | 46457.6 |
| Fixed M=8 | 242.1 | 288.7 | 318.8 | 309.2 | 348.9 | 380.3 | 272.0 | 303.1 | 48089.4 |
| gate-b_wc | 125.0 | 149.5 | 201.7 | 295.2 | 348.1 | 363.6 | 271.7 | 281.1 | 25174.4 |
| random gate_wc | 123.7 | 147.2 | 200.5 | 294.8 | 348.1 | 375.4 | 271.3 | 285.1 | 25001.0 |

적응 (T) = 총 시간 − initial forward(gate) 단계. 적응 (R) = 정확도용 본 run(1,000샘플, 45 run, view SOP hook 켜짐)의 샘플당 총 시간 − 같은 corruption·seed No Adapt run의 평균 총 시간. 백분위수는 15 × 300 × 2 샘플을 합쳐 계산(SOP-Cap은 적응 샘플이 M=8–32로 섞여 꼬리 지연이 다를 수 있음). 에너지 = (run NVML 에너지 − 같은 반복·corruption No Adapt run 에너지)/300.

**표 H2-4. 단계별 시간 분해 (ms/샘플, 타이밍 run 평균)**

| 방법 | gate_fwd | controller | views | adapt_fwd | backward | optimizer | final_fwd | reload |
|---|---|---|---|---|---|---|---|---|
| SOP-Cap 0.20 | 77.04 | 0.67 | 5.43 | 39.39 | 35.30 | 0.29 | 32.44 | 0.23 |
| No Adapt | 76.55 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Fixed M=2 | 76.67 | 0.01 | 1.98 | 89.90 | 66.74 | 0.63 | 76.07 | 0.53 |
| Fixed M=4 | 76.96 | 0.01 | 3.66 | 90.16 | 66.93 | 0.63 | 76.39 | 0.53 |
| Fixed M=6 | 76.78 | 0.01 | 5.32 | 90.36 | 68.19 | 0.64 | 76.14 | 0.53 |
| Fixed M=8 | 76.67 | 0.01 | 6.94 | 90.13 | 67.78 | 0.63 | 76.06 | 0.53 |
| gate-b_wc | 76.70 | 0.66 | 3.56 | 46.29 | 34.94 | 0.34 | 38.91 | 0.27 |
| random gate_wc | 76.83 | 0.01 | 3.54 | 46.01 | 34.82 | 0.34 | 38.68 | 0.27 |

모든 샘플(적응하지 않은 샘플 포함)의 평균. 단계 경계마다 `torch.cuda.synchronize` + perf_counter.

**표 H2-5. 보조 분석 (판정 없음): SOP-Cap 0.20 정확도 − Fixed-M 곡선 값 (rule (i), 15 corruption)**

| x축 | 곡선 | 평균 (pp) | 95% CI | 범위 밖 corruption 수 |
|---|---|---|---|---|
| 적응 wall-clock (T) | No Adapt(0) + M=2–8 | +1.84 | [+0.53, +3.15] | 0 |
| 적응 wall-clock (T) | S1: M=2–8, 밖은 외삽 | +127.21 | [-76.94, +331.36] | 15 |
| 적응 wall-clock (T) | S2: M=2–8, 밖은 끝점 | +1.94 | [-0.62, +4.50] | 15 |
| SOP-Cap만 총 시간(initial forward 포함) | No Adapt(0) + M=2–8 | +1.84 | [-0.35, +4.03] | 0 |
| NVML 적응 에너지 | No Adapt(0) + M=2–8 | +1.90 | [-0.03, +3.83] | 0 |
| 분석 모델 비용 | No Adapt(0) + M=2–8 | -0.03 | [-0.59, +0.52] | 1 |
| 적응 wall-clock (T) | 민감도: M 순서 polyline, No Adapt(0) + M=2–8 | +1.90 | [+0.59, +3.21] | 0 |
| 적응 wall-clock (T) | 민감도: M 순서, S1 (M2, M4로 외삽) | +127.33 | [-72.86, +327.51] | 15 |
| 적응 wall-clock (T) | 민감도: M 순서, S2 (M2/M8 끝점) | +2.09 | [-0.46, +4.64] | 15 |
| SOP-Cap만 총 시간 | 민감도: M 순서 | +1.95 | [-0.24, +4.14] | 0 |

적응 wall-clock이 M에 대해 단조 증가하지 않는 corruption이 9개(작성자 값; 검증자 노트도 9개로 기록)라, 규칙 문구 't 순으로 이은 곡선'(위 여섯 행)과 S2 괄호의 't_M2 또는 t_M8의 정확도'가 갈린다. 아래 네 행은 독립 검증자가 이 모호성을 지적한 뒤 추가한 M 순서 polyline 민감도다(두 스크립트 모두 계산). S1은 SOP-Cap의 x가 모든 Fixed M 점보다 약 120 ms 작고 Fixed M 점들의 t 차이가 몇 ms뿐이라 외삽 지렛대가 커서 값이 크다(정의에서 나오는 값). 범위 밖이면 가장 가까운 두 점으로 선형 외삽('외삽 의존'; S2는 끝점 값). 분석 모델 비용 = 실측 view forward SOP 합 + M × C_bwd + [M>0] × (4P + proxy SOP), C_bwd = 35,914,383,360/view, P = 17,936,064.

**표 H2-6. 분석 모델 비용 (연산 수/샘플, 45 run 평균)**

| 방법 | 비용 |
|---|---|
| Fixed M=2 | 7.3927e+10 |
| Fixed M=4 | 1.4712e+11 |
| Fixed M=6 | 2.2031e+11 |
| Fixed M=8 | 2.9350e+11 |
| SOP-Cap 0.20 | 2.5097e+11 |

## 3. H3: BNTT (SNN-VGG9 BNTT, 3090 Ti; ResNet11과 직접 비교하지 않음)

**표 H3-1. 주 가설**

| 비교 | rule | 평균 ± SE (pp) | 95% CI | W/L/T | 판정 |
|---|---|---|---|---|---|
| SOP-Cap 0.20 − Fixed M=6 (superior) | (i) 주 | +1.10 ± 0.47 | [+0.09, +2.11] | 11/4/0 | superior |
| SOP-Cap 0.20 − Fixed M=6 (superior) | (ii) 보조 | +1.10 ± 0.47 | [+0.09, +2.11] | 11/4/0 | superior |
| SOP-Cap 0.20 − Fixed M=8 (non-inferior) | (i) 주 | +0.61 ± 0.41 | [-0.26, +1.49] | 10/5/0 | non-inferior |
| SOP-Cap 0.20 − Fixed M=8 (non-inferior) | (ii) 보조 | +0.61 ± 0.41 | [-0.26, +1.49] | 10/5/0 | non-inferior |

**표 H3-2. BNTT 추가 비교 (descriptive, 세 범주 라벨)**

| 비교 | rule | 평균 (pp) | 95% CI | W/L/T | 라벨 |
|---|---|---|---|---|---|
| SOP-Cap 0.20 − Fixed M=2 | (i) | +15.38 | [+11.75, +19.00] | 14/1/0 | superior |
| SOP-Cap 0.20 − Fixed M=2 | (ii) | +15.38 | [+11.75, +19.00] | 14/1/0 | superior |
| SOP-Cap 0.20 − Fixed M=4 | (i) | +3.72 | [+2.20, +5.24] | 13/2/0 | superior |
| SOP-Cap 0.20 − Fixed M=4 | (ii) | +3.72 | [+2.20, +5.24] | 13/2/0 | superior |
| SOP-Cap 0.20 − SPACE | (i) | -0.78 | [-1.22, -0.35] | 3/12/0 | not shown |
| SOP-Cap 0.20 − SPACE | (ii) | -0.78 | [-1.22, -0.35] | 3/12/0 | not shown |
| SOP-Cap 0.20 − Random allocation | (i) | +1.95 | [+1.23, +2.66] | 14/1/0 | superior |
| SOP-Cap 0.20 − Random allocation | (ii) | +1.95 | [+1.23, +2.66] | 14/1/0 | superior |
| SOP-Cap 0.20 − gate-b | (i) | +0.27 | [-0.53, +1.06] | 8/7/0 | not shown |
| SOP-Cap 0.20 − gate-b | (ii) | +0.27 | [-0.53, +1.06] | 8/7/0 | not shown |
| SOP-Cap 0.20 − No Adapt | (i) | +3.75 | [+1.95, +5.55] | 13/2/0 | superior |
| SOP-Cap 0.20 − No Adapt | (ii) | +3.75 | [+1.95, +5.55] | 13/2/0 | superior |

**표 H3-3. BNTT 방법별 결과 (45셀, 3090 Ti)**

| 방법 | rule (i) (seed SD) | rule (ii) (seed SD) | 원 로그 | NormSOP | 평균 M | M=0 (%) |
|---|---|---|---|---|---|---|
| No Adapt | 67.12 (0.11) | 67.12 (0.11) | 67.12 | 0.0000 | 0.000 | 100.0 |
| Fixed M=2 | 55.50 (0.30) | 55.50 (0.30) | 55.50 | 0.0625 | 2.000 | 0.0 |
| Fixed M=4 | 67.15 (0.45) | 67.15 (0.45) | 67.15 | 0.1250 | 4.000 | 0.0 |
| Fixed M=6 | 69.77 (0.18) | 69.77 (0.18) | 69.77 | 0.1875 | 6.000 | 0.0 |
| Fixed M=8 | 70.26 (0.00) | 70.26 (0.00) | 70.26 | 0.2500 | 8.000 | 0.0 |
| gate-b (f=0.8, M=8) | 70.61 (0.20) | 70.61 (0.20) | 70.61 | 0.1993 | 6.404 | 20.0 |
| Random allocation | 68.93 (0.30) | 68.93 (0.30) | 68.93 | 0.2006 | 6.414 | 52.0 |
| SOP-Cap 0.20 | 70.87 (0.21) | 70.87 (0.21) | 70.87 | 0.1986 | 6.414 | 52.0 |
| SPACE (Fixed M=32) | 71.66 (0.28) | 71.66 (0.28) | 71.66 | 1.0000 | 32.000 | 0.0 |

원 로그 = pred_after == label(동점 처리 없음).

## 4. 주 실험 표의 3090 Ti 버전 (ResNet11)

**표 1 (3090 Ti). 방법별 결과 (15 corruption × seed 0–2, 45셀)**

| 방법 | rule (i) (seed SD) | rule (ii) (seed SD) | 원 로그 | NormSOP (최소–최대) | 평균 M | M=0 (%) |
|---|---|---|---|---|---|---|
| No Adapt | 66.04 (0.11) | 66.24 (0.12) | 66.33 | 0.0000 (0.0000–0.0000) | 0.000 | 100.0 |
| Fixed M=2 | 65.90 (0.09) | 65.93 (0.10) | 65.94 | 0.0625 (0.0625–0.0625) | 2.000 | 0.0 |
| Fixed M=4 | 67.62 (0.05) | 67.74 (0.04) | 67.77 | 0.1250 (0.1250–0.1250) | 4.000 | 0.0 |
| Fixed M=6 | 67.91 (0.18) | 68.04 (0.18) | 68.10 | 0.1875 (0.1875–0.1875) | 6.000 | 0.0 |
| Fixed M=8 | 68.16 (0.28) | 68.30 (0.27) | 68.37 | 0.2500 (0.2500–0.2500) | 8.000 | 0.0 |
| Random allocation | 66.92 (0.15) | 67.10 (0.15) | 67.19 | 0.2143 (0.2006–0.2539) | 6.855 | 53.0 |
| SOP-Cap 0.20 | 67.99 (0.25) | 68.14 (0.25) | 68.20 | 0.1980 (0.1934–0.1997) | 6.855 | 53.0 |
| SPACE (Fixed M=32) | 68.17 (0.25) | 68.33 (0.25) | 68.41 | 1.0000 (1.0000–1.0000) | 32.000 | 0.0 |

No Adapt는 별도 run(v5 러너, 적응 없음). SPACE는 러너의 Fixed M=32이며 logit을 기록하므로 rule (i)도 계산된다. seed SD = seed별 15-corruption 평균 3개의 SD.

**표 2 (3090 Ti). paired 차이 (A − B)**

| 비교 | rule | 평균 ± SE (pp) | 95% CI | W/L/T | 라벨 |
|---|---|---|---|---|---|
| SPACE − No Adapt | (i) | +2.13 ± 0.47 | [+1.12, +3.13] | 14/1/0 | superior |
| SPACE − No Adapt | (ii) | +2.09 ± 0.47 | [+1.09, +3.09] | 14/1/0 | superior |
| SOP-Cap − No Adapt | (i) | +1.95 ± 0.40 | [+1.10, +2.79] | 14/1/0 | superior |
| SOP-Cap − No Adapt | (ii) | +1.90 ± 0.40 | [+1.05, +2.75] | 14/1/0 | superior |
| SOP-Cap − SPACE | (i) | -0.18 ± 0.18 | [-0.56, +0.19] | 8/7/0 | not shown |
| SOP-Cap − SPACE | (ii) | -0.19 ± 0.18 | [-0.57, +0.19] | 8/7/0 | not shown |
| SOP-Cap − Random | (i) | +1.06 ± 0.27 | [+0.48, +1.64] | 12/3/0 | superior |
| SOP-Cap − Random | (ii) | +1.04 ± 0.27 | [+0.45, +1.62] | 12/3/0 | superior |
| SOP-Cap − Fixed M=6 | (i) | +0.08 ± 0.28 | [-0.51, +0.67] | 9/6/0 | not shown |
| SOP-Cap − Fixed M=6 | (ii) | +0.10 ± 0.27 | [-0.47, +0.67] | 9/6/0 | non-inferior |
| SOP-Cap − curve(x*) | (i) | +0.04 ± 0.26 | [-0.52, +0.60] | 9/6/0 | not shown |
| SOP-Cap − curve(x*) | (ii) | +0.06 ± 0.25 | [-0.49, +0.60] | 9/6/0 | non-inferior |
| SOP-Cap − Fixed M=8 | (i) | -0.18 ± 0.21 | [-0.62, +0.27] | 8/7/0 | not shown |
| SOP-Cap − Fixed M=8 | (ii) | -0.16 ± 0.20 | [-0.60, +0.27] | 8/7/0 | not shown |
| Fixed M=6 − SPACE | (i) | -0.26 ± 0.21 | [-0.71, +0.19] | 4/11/0 | not shown |
| Fixed M=6 − SPACE | (ii) | -0.29 ± 0.19 | [-0.70, +0.12] | 4/11/0 | not shown |

curve(x*) = Fixed M=6과 M=8 정확도를 x* = 0.1980(SOP-Cap NormSOP)에서 선형 보간(M=8 가중치 0.1678). 라벨은 §2의 세 범주를 기계 적용한 것이며, 이 표의 비교는 v5에서 판정 대상이 아니다.

**표 3 (3090 Ti). 기준선 비교 (SOP-Cap 0.20 − 비교 대상)**

| 비교 대상 | GPU | NormSOP (run 최대) | SOP-Cap NormSOP | rule (i) [95% CI] | rule (ii) [95% CI] | W/L/T (ii) | 라벨 (i) | 라벨 (ii) |
|---|---|---|---|---|---|---|---|---|
| gate (a) 저엔트로피 M=8 | 3090 Ti | 0.1981 (0.2071) | 0.1980 | +1.62 [+1.11, +2.12] | +1.56 [+1.01, +2.11] | 13/1/1 | superior | superior |
| gate (b) 고엔트로피 M=8 | 3090 Ti | 0.1979 (0.2025) | 0.1980 | +0.12 [-0.27, +0.51] | +0.14 [-0.24, +0.52] | 10/5/0 | non-inferior | non-inferior |
| Fixed M=6 | 3090 Ti | 0.1875 (0.1875) | 0.1980 | +0.08 [-0.51, +0.67] | +0.10 [-0.47, +0.67] | 9/6/0 | not shown | non-inferior |
| Random allocation | 3090 Ti | 0.2143 (0.2539) | 0.1980 | +1.06 [+0.48, +1.64] | +1.04 [+0.45, +1.62] | 12/3/0 | superior | superior |
| view cap ρ=0.20 | RTX 3090 (server4) | 0.1846 (0.1965) | 0.1980 | +0.11 [-0.11, +0.32] | +0.10 [-0.11, +0.32] | 9/6/0 | non-inferior | non-inferior |
| Online Q50 (cap 없음) | RTX 3090 (server4) | 0.2238 (0.3981) | 0.1980 | +0.05 [-0.11, +0.21] | +0.05 [-0.11, +0.21] | 8/6/1 | non-inferior | non-inferior |
| SOP-Cap ρ=0.30 | RTX 3090 (server4) | 0.2168 (0.2998) | 0.1980 | +0.08 [-0.08, +0.24] | +0.08 [-0.08, +0.24] | 9/6/0 | non-inferior | non-inferior |

아래 세 행은 재사용한 server4 RTX 3090 run끼리의 비교(SOP-Cap 0.20도 server4 run; 3090 Ti run과 45 stream 모두 행 단위 일치). 라벨은 기계 적용(v5 판정 대상 아님).

**표 3a. threshold 세트 (a)/(b) (server4 RTX 3090, seed 0만, 15 corruption 단위)**

| 비교 | NormSOP | rule (i) [95% CI] | rule (ii) [95% CI] | W/L/T (ii) |
|---|---|---|---|---|
| SOP-Cap 0.20 − threshold (a) | 0.1981 | -0.00 [-0.29, +0.29] | -0.04 [-0.29, +0.21] | 6/8/1 |
| SOP-Cap 0.20 − threshold (b) | 0.1983 | +0.03 [-0.49, +0.56] | +0.01 [-0.50, +0.51] | 8/7/0 |

seed 0 단위라 seed 평균을 하지 않은 차이다.

## 5. SPACE

**표 S-1. SPACE 동등성 (descriptive): runner Fixed M=32 − 원본 스크립트, seed 0, rule (ii)**

| corruption | 차이 (pp) | 예측 일치 (/1000) |
|---|---|---|
| gaussian_noise | -0.50 | 932 |
| shot_noise | +0.20 | 932 |
| impulse_noise | -0.60 | 886 |
| defocus_blur | -0.20 | 896 |
| glass_blur | -0.40 | 899 |
| motion_blur | -0.20 | 886 |
| zoom_blur | -0.80 | 910 |
| snow | -0.80 | 931 |
| frost | +0.10 | 905 |
| fog | -0.60 | 746 |
| brightness | -0.20 | 962 |
| contrast | +0.90 | 755 |
| elastic_transform | +0.00 | 927 |
| pixelate | +0.50 | 930 |
| jpeg_compression | -0.50 | 937 |
| **15 corruption 평균** | -0.21 [-0.47, +0.06] | W/L/T 4/10/1 |

원본 로그에는 silent 정보가 없어 rule (i)는 계산하지 않는다. 예측 일치는 러너의 rule (ii) 예측(silent → class 0)과 원본 예측(argmax)의 일치 행 수.

SOP-Cap − SPACE는 표 2에 있다.

**표 S-2. own-prediction 전이 (45,000샘플; 적응 전 예측 vs 최종 예측)**

| 방법 | rule | 적응 샘플 | CC | CW | WC | WW | 순 (WC−CW) | 순/1k 적응 | CW 비중 (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPACE (Fixed M=32) | (i) | 45000 | 27809 | 1811 | 2867 | 12513 | +1056 | +23.5 | 38.7 |
| SPACE (Fixed M=32) | (ii) | 45000 | 27881 | 1830 | 2868 | 12421 | +1038 | +23.1 | 39.0 |
| SOP-Cap 0.20 | (i) | 21131 | 28108 | 1496 | 2486 | 12910 | +990 | +46.9 | 37.6 |
| SOP-Cap 0.20 | (ii) | 21131 | 28179 | 1522 | 2484 | 12815 | +962 | +45.5 | 38.0 |
| Fixed M=2 | (i) | 45000 | 26009 | 3611 | 3644 | 11736 | +33 | +0.7 | 49.8 |
| Fixed M=2 | (ii) | 45000 | 26050 | 3661 | 3620 | 11669 | -41 | -0.9 | 50.3 |
| Fixed M=4 | (i) | 45000 | 27180 | 2440 | 3247 | 12133 | +807 | +17.9 | 42.9 |
| Fixed M=4 | (ii) | 45000 | 27238 | 2473 | 3243 | 12046 | +770 | +17.1 | 43.3 |
| Fixed M=6 | (i) | 45000 | 27470 | 2150 | 3088 | 12292 | +938 | +20.8 | 41.0 |
| Fixed M=6 | (ii) | 45000 | 27533 | 2178 | 3085 | 12204 | +907 | +20.2 | 41.4 |
| Fixed M=8 | (i) | 45000 | 27617 | 2003 | 3056 | 12324 | +1053 | +23.4 | 39.6 |
| Fixed M=8 | (ii) | 45000 | 27685 | 2026 | 3052 | 12237 | +1026 | +22.8 | 39.9 |
| Random allocation | (i) | 21131 | 28673 | 979 | 1443 | 13905 | +464 | +22.0 | 40.4 |
| Random allocation | (ii) | 21131 | 28756 | 990 | 1441 | 13813 | +451 | +21.3 | 40.7 |

적응 전 예측은 같은 run의 initial forward. M=0 샘플은 예측이 바뀌지 않는다(CC 또는 WW). 두 시점 모두 같은 rule로 채점.

## 6. GPU 간 method별 차이 (재현성, 부록용)

**표 X-1. ResNet11: 3090 Ti − RTX 4090(과거 run), 15 corruption 단위**

| 방법 | rule | 평균 (pp) | 95% CI | 셀 최대 |차이| |
|---|---|---|---|---|
| No Adapt | (i) | +0.30 | [-0.01, +0.62] | 2.3 |
| No Adapt | (ii) | +0.31 | [-0.01, +0.62] | 2.3 |
| Fixed M=2 | (i) | +0.01 | [-0.08, +0.10] | 0.6 |
| Fixed M=2 | (ii) | +0.01 | [-0.08, +0.10] | 0.6 |
| Fixed M=4 | (i) | -0.00 | [-0.08, +0.08] | 1.1 |
| Fixed M=4 | (ii) | -0.00 | [-0.08, +0.07] | 1.1 |
| Fixed M=6 | (i) | +0.01 | [-0.11, +0.12] | 0.9 |
| Fixed M=6 | (ii) | +0.01 | [-0.11, +0.12] | 0.9 |
| Fixed M=8 | (i) | +0.04 | [-0.03, +0.12] | 0.7 |
| Fixed M=8 | (ii) | +0.04 | [-0.04, +0.12] | 0.7 |
| Random allocation | (i) | -0.13 | [-0.44, +0.19] | 2.4 |
| Random allocation | (ii) | -0.11 | [-0.43, +0.20] | 2.4 |
| SOP-Cap 0.20 | (i) | -0.01 | [-0.28, +0.25] | 1.6 |
| SOP-Cap 0.20 | (ii) | -0.00 | [-0.27, +0.26] | 1.6 |
| SPACE (Fixed M=32) | (ii) | -0.18 | [-0.37, +0.01] | 1.6 |
| gate (a) 저엔트로피 M=8 | (i) | -0.06 | [-0.32, +0.19] | 2.0 |
| gate (a) 저엔트로피 M=8 | (ii) | -0.06 | [-0.32, +0.20] | 2.0 |
| gate (b) 고엔트로피 M=8 | (i) | -0.25 | [-0.49, -0.00] | 2.5 |
| gate (b) 고엔트로피 M=8 | (ii) | -0.26 | [-0.51, -0.00] | 2.5 |

4090 No Adapt = 4090 Fixed M=8 run의 적응 전 예측(v2 정의), 3090 Ti No Adapt = 별도 run. 4090 SPACE 로그는 silent 정보가 없어 rule (ii)만. 4090 Random은 4090 SOP-Cap의 M multiset, 3090 Ti Random은 3090 Ti SOP-Cap의 multiset을 섞었다.

**표 X-2. SOP-Cap 0.20: 3090 Ti − server4 RTX 3090 (45셀)**

| rule | 평균 (pp) | 셀 최대 |차이| |
|---|---|---|
| (i) | +0.00 | 0.00 |
| (ii) | +0.00 | 0.00 |

**표 X-3. BNTT: 3090 Ti − 과거 run (공통 셀)**

| 방법 | 비교 GPU | 공통 셀 | rule (i) 평균 | rule (ii) 평균 | 최대 |차이| (ii) |
|---|---|---|---|---|---|
| No Adapt | RTX 4090 | 38 | +0.11 | +0.11 | 1.4 |
| Fixed M=4 | RTX 4090 | 38 | +0.01 | +0.01 | 1.9 |
| Fixed M=6 | RTX 4090 | 38 | +0.21 | +0.21 | 3.5 |
| Fixed M=8 | RTX 4090 | 38 | -0.17 | -0.17 | 2.1 |
| SOP-Cap 0.20 | RTX 4090 | 38 | +0.34 | +0.34 | 2.4 |
| SPACE (Fixed M=32) | RTX 4090 | 39 | +0.07 | +0.07 | 2.1 |
| No Adapt | RTX 3090 (server4) | 7 | +0.23 | +0.23 | 2.2 |
| Fixed M=4 | RTX 3090 (server4) | 7 | -0.09 | -0.09 | 1.5 |
| Fixed M=6 | RTX 3090 (server4) | 8 | -0.11 | -0.11 | 1.5 |
| Fixed M=8 | RTX 3090 (server4) | 7 | +0.11 | +0.11 | 1.3 |
| SOP-Cap 0.20 | RTX 3090 (server4) | 8 | -0.05 | -0.05 | 2.5 |
| SPACE (Fixed M=32) | RTX 3090 (server4) | 8 | +0.05 | +0.05 | 1.4 |

셀 평균 차이(seed 평균 없음).

## 7. 비용 측정

**표 C-1. 실측 view SOP / proxy (전체 1,000샘플 stream, 45 run)**

| 방법 | Σ실측 / Σ(M·proxy) | run 최소 | run 최대 |
|---|---|---|---|
| Fixed M=2 | 1.0245 | 0.9103 | 1.4274 |
| Fixed M=4 | 1.0249 | 0.9105 | 1.4257 |
| Fixed M=6 | 1.0249 | 0.9115 | 1.4244 |
| Fixed M=8 | 1.0244 | 0.9113 | 1.4220 |
| SPACE (Fixed M=32) | 1.0249 | 0.9117 | 1.4240 |
| SOP-Cap 0.20 | 1.0547 | 0.9122 | 1.6937 |
| SOP-Cap 0.20, M=8 샘플만 | 1.0330 |  |  |
| SOP-Cap 0.20, M=16 샘플만 | 1.0510 |  |  |
| SOP-Cap 0.20, M=32 샘플만 | 1.0763 |  |  |

적응한 샘플만 합산.

**표 C-2. backward 비용의 SOP 환산 (§7.1, descriptive)**

| 방법 | **B_SOP/F_r (주; 같은 정의)** | B_SOP/F (정의가 섞인 비) | B/F | B_SOP/view | F/view | backward SOP/샘플 | (F+B_SOP)/샘플 | SOP-Cap 대비 |
|---|---|---|---|---|---|---|---|---|
| Fixed M=2 | 1.936 | 0.970 | 52.75 | 6.605e+08 | 6.808e+08 | 1.321e+09 | 2.683e+09 | 0.306 |
| Fixed M=4 | 1.936 | 0.970 | 52.73 | 6.607e+08 | 6.811e+08 | 2.643e+09 | 5.367e+09 | 0.613 |
| Fixed M=6 | 1.936 | 0.970 | 52.73 | 6.606e+08 | 6.811e+08 | 3.963e+09 | 8.050e+09 | 0.920 |
| Fixed M=8 | 1.936 | 0.970 | 52.76 | 6.603e+08 | 6.807e+08 | 5.282e+09 | 1.073e+10 | 1.226 |
| SPACE (Fixed M=32) | 1.936 | 0.970 | 52.73 | 6.606e+08 | 6.810e+08 | 2.114e+10 | 4.293e+10 | 4.905 |
| SOP-Cap 0.20 | 1.936 | 0.971 | 55.45 | 6.292e+08 | 6.477e+08 | 4.313e+09 | 8.753e+09 | 1.000 |

주 값은 B_SOP/F_r(분자·분모 모두 같은 12개 conv 층의 입력 발화율 × dense MAC; 10절 표 E-5). B_SOP/F는 분모가 spike × fan-out 정의(Eq. 7 카운터)라 정의가 섞인 비다. B = 35,914,383,360 MAC/view(dense, 1 MAC = 1 SOP로 본 상한). F = 실측 view SOP(Eq. 7), F_r = T·Σ r_l·MAC_l(conv 층만). 비율은 적응 샘플 전체 합의 비; 샘플당 값은 45,000샘플(M=0 포함) 평균. 한계: surrogate gradient는 dense 연산이라 실제 GPU 연산량은 B에 가깝고, B_SOP는 backward도 forward와 같은 희소성을 쓴다고 본 값이다. LIF·surrogate 원소별 연산, 시간 방향 gradient, einsum loss, optimizer는 포함하지 않는다.

**표 C-3. conv 층 입력 발화율 r_l (적응 forward)**

| 방법 | cnn11 | cnn21 | cnn22 | shortcut1.0 | cnn31 | cnn32 | shortcut2.0 | cnn41 | cnn42 | shortcut3.0 | cnn51 | cnn52 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed M=2 | 0.4134 | 0.1226 | 0.0179 | 0.1226 | 0.0270 | 0.0170 | 0.0270 | 0.0251 | 0.0123 | 0.0251 | 0.0039 | 0.0029 |
| Fixed M=8 | 0.4135 | 0.1227 | 0.0179 | 0.1227 | 0.0270 | 0.0169 | 0.0270 | 0.0250 | 0.0123 | 0.0250 | 0.0039 | 0.0029 |
| SPACE (Fixed M=32) | 0.4137 | 0.1228 | 0.0179 | 0.1228 | 0.0270 | 0.0170 | 0.0270 | 0.0251 | 0.0123 | 0.0251 | 0.0039 | 0.0029 |
| SOP-Cap 0.20 | 0.3923 | 0.1168 | 0.0173 | 0.1168 | 0.0261 | 0.0163 | 0.0261 | 0.0241 | 0.0114 | 0.0241 | 0.0037 | 0.0022 |

r_l = Σ conv_in_nnz / (n_l · T · ΣM). M=4, 6의 값은 results_v5.json에 있다.

**표 C-4. SOP-Cap 0.20의 corruption별 B_SOP/F**

| corruption | B_SOP/F |
|---|---|
| gaussian_noise | 0.954 |
| shot_noise | 0.956 |
| impulse_noise | 0.943 |
| defocus_blur | 0.992 |
| glass_blur | 0.978 |
| motion_blur | 0.989 |
| zoom_blur | 0.993 |
| snow | 0.961 |
| frost | 0.947 |
| fog | 0.981 |
| brightness | 0.959 |
| contrast | 0.976 |
| elastic_transform | 0.987 |
| pixelate | 0.984 |
| jpeg_compression | 0.985 |

## 8. cap 활성 비율과 corruption별 결과

**표 P-1. cap으로 실제 깎인 샘플 비율 (%, seed 평균)**

| corruption | SOP-Cap 0.20 | SOP-Cap g_ρ ρ=2/32 | SOP-Cap g_ρ ρ=4/32 | SOP-Cap g_ρ ρ=6/32 | SOP-Cap g_ρ ρ=8/32 | SOP-Cap g_ρ ρ=12/32 |
|---|---|---|---|---|---|---|
| gaussian_noise | 2.3 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| shot_noise | 2.2 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| impulse_noise | 3.5 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| defocus_blur | 3.6 | 0.9 | 0.2 | 0.0 | 0.0 | 0.0 |
| glass_blur | 3.8 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| motion_blur | 4.2 | 0.8 | 0.4 | 0.0 | 0.0 | 0.0 |
| zoom_blur | 4.1 | 0.8 | 0.5 | 0.0 | 0.0 | 0.0 |
| snow | 2.8 | 0.4 | 0.1 | 0.0 | 0.0 | 0.0 |
| frost | 2.8 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| fog | 7.4 | 4.1 | 3.3 | 3.0 | 2.6 | 1.5 |
| brightness | 3.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| contrast | 37.8 | 48.9 | 44.7 | 37.0 | 31.7 | 23.7 |
| elastic_transform | 2.4 | 0.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| pixelate | 2.6 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| jpeg_compression | 1.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| **전체** | 5.6 | 3.9 | 3.3 | 2.7 | 2.3 | 1.7 |

**표 P-2. ResNet11 corruption별 rule (i) 정확도 (%, seed 평균)**

| corruption | No Adapt | Fixed M=2 | Fixed M=4 | Fixed M=6 | Fixed M=8 | Random allocation | SOP-Cap 0.20 | SPACE (Fixed M=32) | gate-b_wc | random gate_wc | SOP-Cap g_ρ ρ=2/32 | SOP-Cap g_ρ ρ=4/32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gaussian_noise | 72.97 | 73.63 | 76.37 | 75.87 | 76.33 | 73.87 | 75.80 | 76.13 | 76.23 | 75.47 | 73.97 | 75.27 |
| shot_noise | 74.20 | 74.97 | 77.53 | 77.13 | 77.40 | 75.50 | 77.60 | 77.47 | 77.60 | 76.53 | 75.70 | 76.87 |
| impulse_noise | 50.63 | 58.07 | 57.53 | 57.60 | 56.77 | 54.03 | 55.53 | 57.37 | 56.07 | 53.83 | 52.10 | 54.27 |
| defocus_blur | 66.17 | 64.13 | 66.93 | 67.43 | 67.03 | 67.77 | 67.00 | 67.50 | 67.80 | 66.47 | 67.97 | 67.63 |
| glass_blur | 64.37 | 65.47 | 67.00 | 67.57 | 68.00 | 64.90 | 68.07 | 67.90 | 67.80 | 65.97 | 65.70 | 67.13 |
| motion_blur | 64.47 | 62.67 | 64.73 | 65.30 | 65.80 | 65.40 | 65.20 | 66.33 | 66.23 | 64.83 | 66.10 | 66.00 |
| zoom_blur | 72.67 | 69.43 | 71.30 | 72.47 | 73.17 | 72.63 | 73.33 | 73.13 | 73.47 | 72.53 | 73.43 | 73.83 |
| snow | 79.13 | 73.27 | 78.03 | 79.20 | 79.47 | 79.33 | 79.67 | 80.43 | 80.20 | 79.70 | 79.73 | 79.97 |
| frost | 74.57 | 70.00 | 73.90 | 74.57 | 74.93 | 74.63 | 75.47 | 75.40 | 75.20 | 74.93 | 74.90 | 74.63 |
| fog | 41.13 | 44.53 | 45.53 | 45.07 | 45.13 | 42.70 | 44.43 | 43.97 | 44.53 | 42.87 | 42.47 | 44.07 |
| brightness | 81.70 | 73.87 | 78.73 | 79.07 | 79.83 | 81.03 | 80.80 | 80.30 | 79.97 | 80.97 | 81.03 | 80.80 |
| contrast | 10.53 | 24.70 | 15.97 | 14.53 | 14.80 | 11.97 | 12.50 | 13.00 | 12.93 | 12.17 | 11.10 | 11.67 |
| elastic_transform | 77.17 | 74.00 | 76.80 | 77.27 | 78.17 | 76.87 | 78.60 | 78.10 | 78.20 | 77.30 | 77.90 | 78.83 |
| pixelate | 78.47 | 78.37 | 80.37 | 80.73 | 80.97 | 79.93 | 80.90 | 81.13 | 80.67 | 79.27 | 79.47 | 80.43 |
| jpeg_compression | 82.43 | 81.33 | 83.50 | 84.80 | 84.63 | 83.30 | 84.90 | 84.37 | 84.23 | 83.20 | 83.73 | 84.20 |

**표 P-3. BNTT corruption별 rule (i) 정확도 (%, seed 평균)**

| corruption | No Adapt | Fixed M=2 | Fixed M=4 | Fixed M=6 | Fixed M=8 | gate-b (f=0.8, M=8) | Random allocation | SOP-Cap 0.20 | SPACE (Fixed M=32) |
|---|---|---|---|---|---|---|---|---|---|
| gaussian_noise | 73.50 | 61.90 | 74.80 | 77.60 | 77.23 | 78.27 | 75.80 | 78.00 | 78.87 |
| shot_noise | 76.30 | 63.40 | 76.03 | 79.07 | 78.93 | 78.93 | 78.77 | 80.67 | 80.63 |
| impulse_noise | 60.77 | 58.27 | 67.73 | 69.43 | 70.27 | 70.67 | 65.73 | 69.13 | 70.20 |
| defocus_blur | 61.67 | 53.97 | 67.00 | 70.00 | 70.53 | 71.23 | 66.70 | 70.77 | 71.90 |
| glass_blur | 65.53 | 50.20 | 61.93 | 65.57 | 66.53 | 67.00 | 65.93 | 68.77 | 68.03 |
| motion_blur | 64.37 | 54.70 | 68.07 | 70.93 | 70.77 | 71.53 | 67.60 | 70.60 | 72.33 |
| zoom_blur | 72.07 | 54.60 | 68.93 | 72.13 | 73.90 | 73.67 | 72.87 | 74.70 | 75.93 |
| snow | 77.50 | 59.77 | 73.17 | 76.33 | 76.43 | 77.00 | 76.87 | 78.20 | 78.53 |
| frost | 76.33 | 63.10 | 76.63 | 79.33 | 79.80 | 80.10 | 78.43 | 79.50 | 81.27 |
| fog | 42.33 | 42.60 | 50.47 | 52.37 | 52.63 | 51.63 | 47.47 | 49.77 | 51.90 |
| brightness | 82.87 | 64.73 | 78.17 | 81.30 | 81.87 | 81.40 | 82.27 | 82.80 | 83.60 |
| contrast | 21.50 | 26.53 | 24.80 | 23.40 | 23.57 | 24.37 | 22.30 | 22.70 | 23.27 |
| elastic_transform | 76.83 | 54.30 | 68.93 | 72.30 | 73.93 | 74.60 | 75.93 | 77.33 | 76.97 |
| pixelate | 70.87 | 62.03 | 73.80 | 76.03 | 76.90 | 77.07 | 73.73 | 77.27 | 77.70 |
| jpeg_compression | 84.37 | 62.37 | 76.83 | 80.77 | 80.60 | 81.63 | 83.50 | 82.90 | 83.73 |

## 9. Tier 2 (descriptive, 판정 없음)

**표 T2-e. 게이트 비교 ρ=6, 8, 12/32 (descriptive)**

| ρ | 비교 | rule | 평균 (pp) | 95% CI | W/L/T | 라벨 | 비교 대상 NormSOP | 적응 비율 (%) |
|---|---|---|---|---|---|---|---|---|
| 6/32 | SOP-Cap g_ρ − gate-b | (i) | -0.06 | [-0.52, +0.40] | 8/7/0 | not shown | 0.1805 | 75.0 |
| 6/32 | SOP-Cap g_ρ − gate-b | (ii) | -0.04 | [-0.48, +0.41] | 8/7/0 | non-inferior | 0.1805 | 75.0 |
| 6/32 | SOP-Cap g_ρ − random gate | (i) | +0.61 | [+0.13, +1.08] | 12/3/0 | superior | 0.1874 | 75.0 |
| 6/32 | SOP-Cap g_ρ − random gate | (ii) | +0.61 | [+0.14, +1.09] | 12/3/0 | superior | 0.1874 | 75.0 |
| 6/32 | gate-b − random gate | (i) | +0.67 | [+0.11, +1.22] | 12/3/0 |  |  |  |
| 6/32 | gate-b − random gate | (ii) | +0.65 | [+0.09, +1.20] | 12/3/0 |  |  |  |
| 8/32 | SOP-Cap g_ρ − gate-b | (i) | +0.08 | [-0.27, +0.42] | 9/6/0 | non-inferior | 0.2344 | 49.8 |
| 8/32 | SOP-Cap g_ρ − gate-b | (ii) | +0.08 | [-0.27, +0.43] | 9/6/0 | non-inferior | 0.2344 | 49.8 |
| 8/32 | SOP-Cap g_ρ − random gate | (i) | +1.01 | [+0.39, +1.63] | 14/1/0 | superior | 0.2501 | 50.0 |
| 8/32 | SOP-Cap g_ρ − random gate | (ii) | +1.00 | [+0.39, +1.61] | 14/1/0 | superior | 0.2501 | 50.0 |
| 8/32 | gate-b − random gate | (i) | +0.93 | [+0.35, +1.51] | 13/2/0 |  |  |  |
| 8/32 | gate-b − random gate | (ii) | +0.92 | [+0.34, +1.50] | 13/2/0 |  |  |  |
| 12/32 | SOP-Cap g_ρ − gate-b | (i) | -0.20 | [-0.58, +0.17] | 4/9/2 | not shown | 0.3610 | 75.0 |
| 12/32 | SOP-Cap g_ρ − gate-b | (ii) | -0.21 | [-0.58, +0.16] | 3/10/2 | not shown | 0.3610 | 75.0 |
| 12/32 | SOP-Cap g_ρ − random gate | (i) | +0.54 | [+0.04, +1.03] | 11/4/0 | superior | 0.3749 | 75.0 |
| 12/32 | SOP-Cap g_ρ − random gate | (ii) | +0.52 | [+0.02, +1.02] | 11/4/0 | superior | 0.3749 | 75.0 |
| 12/32 | gate-b − random gate | (i) | +0.74 | [+0.29, +1.19] | 13/2/0 |  |  |  |
| 12/32 | gate-b − random gate | (ii) | +0.73 | [+0.29, +1.18] | 13/2/0 |  |  |  |

ρ=6, 8, 12/32에는 Holm 주 가설이 없으므로 §4 기록 규칙을 적용하지 않는다.

**표 T2-f. 단일 window ablation (descriptive, cap 없는 네 행 + SOP-Cap 0.20)**

| 방법 | rule (i) | rule (ii) | NormSOP | SOP-Cap − 방법 (i) [CI] | (ii) [CI] | W/L/T (i) |
|---|---|---|---|---|---|---|
| online_q50_buffer128 | 67.85 | 68.00 | 0.2270 | +0.14 [-0.16, +0.44] | +0.14 [-0.16, +0.44] | 9/6/0 |
| online_q50_buffer256 | 67.97 | 68.13 | 0.2247 | +0.02 [-0.17, +0.21] | +0.01 [-0.18, +0.19] | 9/6/0 |
| online_q50_cumulative | 67.93 | 68.09 | 0.2248 | +0.06 [-0.24, +0.35] | +0.05 [-0.24, +0.33] | 9/6/0 |
| online_q50_rank_ensemble | 67.94 | 68.09 | 0.2238 | +0.05 [-0.11, +0.21] | +0.05 [-0.11, +0.21] | 8/7/0 |
| SOP-Cap 0.20 (Tier 1a) | 67.99 | 68.14 | 0.1980 |  |  |  |

online_q50_rank_ensemble = Online Q50(3090 Ti 새 run; 표 3의 Online Q50은 server4 재사용 run).

**표 T2-g. BNTT SOP-Cap ρ sweep (기존 g + cap ρ; descriptive)**

| ρ | SOP-Cap rule (i) | NormSOP | 비교 | rule | 평균 (pp) | 95% CI | W/L/T | 각주 |
|---|---|---|---|---|---|---|---|---|
| 2/32 | 68.86 | 0.0622 | SOP-Cap ρ=2/32 − Fixed M=2 | (i) | +13.36 | [+9.52, +17.20] | 14/1/0 | † |
| 2/32 |  |  | SOP-Cap ρ=2/32 − Fixed M=2 | (ii) | +13.36 | [+9.52, +17.20] | 14/1/0 | † |
| 4/32 | 70.38 | 0.1246 | SOP-Cap ρ=4/32 − Fixed M=4 | (i) | +3.22 | [+1.62, +4.83] | 13/2/0 | † |
| 4/32 |  |  | SOP-Cap ρ=4/32 − Fixed M=4 | (ii) | +3.22 | [+1.62, +4.83] | 13/2/0 | † |
| 8/32 | 70.90 | 0.2265 | SOP-Cap ρ=8/32 − Fixed M=8 | (i) | +0.64 | [-0.21, +1.50] | 11/4/0 |  |
| 8/32 |  |  | SOP-Cap ρ=8/32 − Fixed M=8 | (ii) | +0.64 | [-0.21, +1.50] | 11/4/0 |  |

† BNTT에서 Fixed M=2는 No Adapt보다 낮다(표 E-1). Fixed M=4 − No Adapt의 차이는 표 E-1 참조. 원인 점검은 E-2(원인으로 단정하지 않음).

**표 T2-h. 연속 stream (15 corruption × 1,000샘플, 고정 순서, seed 0–2; descriptive)**

| 방법 | rule (i) | rule (ii) | NormSOP |
|---|---|---|---|
| SOP-Cap 0.20 | 68.09 | 68.25 | 0.1963 |
| Fixed M=6 | 67.89 | 68.02 | 0.1875 |
| SOP-Cap − Fixed M=6 (i), 15 segment | +0.20 [-0.48, +0.87] | W/L/T 10/5/0 |  |
| SOP-Cap − Fixed M=6 (ii), 15 segment | +0.23 [-0.42, +0.87] | W/L/T 10/5/0 |  |
| 점검: 첫 1,000행 = Tier 1a gaussian_noise run (final_M·pred_after 일치 행/3000; SOP-Cap, Fixed M=6) | 3000 | 3000 |  |

controller 상태(entropy buffer, warm-up, cap 누적 예산)는 corruption이 바뀌어도 이어진다. 모델은 적응한 샘플마다 source로 재로드.

## 10. 추가 descriptive 절 (2026-11-28 요청, 판정 없음)

**표 E-1. BNTT No Adapt 대비 Fixed M=2, 4 (15 corruption 단위)**

| 비교 | rule | 평균 ± SE (pp) | 95% CI | W/L/T |
|---|---|---|---|---|
| Fixed M=2 − No Adapt | (i) | -11.62 ± 2.06 | [-16.03, -7.21] | 2/13/0 |
| Fixed M=2 − No Adapt | (ii) | -11.62 ± 2.06 | [-16.03, -7.21] | 2/13/0 |
| Fixed M=4 − No Adapt | (i) | +0.03 ± 1.31 | [-2.78, +2.85] | 8/7/0 |
| Fixed M=4 − No Adapt | (ii) | +0.03 ± 1.31 | [-2.78, +2.85] | 8/7/0 |

BNTT 방법별 전체 표는 표 H3-3(No Adapt 포함), corruption별 정확도는 표 P-3.

**표 E-1a. BNTT corruption별 Fixed M=2, 4 − No Adapt (rule (i), seed 평균, pp; M=2 낙폭이 큰 순)**

| corruption | No Adapt | Fixed M=2 | M=2 − No Adapt | Fixed M=4 | M=4 − No Adapt |
|---|---|---|---|---|---|
| elastic_transform | 76.83 | 54.30 | -22.53 | 68.93 | -7.90 |
| jpeg_compression | 84.37 | 62.37 | -22.00 | 76.83 | -7.53 |
| brightness | 82.87 | 64.73 | -18.13 | 78.17 | -4.70 |
| snow | 77.50 | 59.77 | -17.73 | 73.17 | -4.33 |
| zoom_blur | 72.07 | 54.60 | -17.47 | 68.93 | -3.13 |
| glass_blur | 65.53 | 50.20 | -15.33 | 61.93 | -3.60 |
| frost | 76.33 | 63.10 | -13.23 | 76.63 | +0.30 |
| shot_noise | 76.30 | 63.40 | -12.90 | 76.03 | -0.27 |
| gaussian_noise | 73.50 | 61.90 | -11.60 | 74.80 | +1.30 |
| motion_blur | 64.37 | 54.70 | -9.67 | 68.07 | +3.70 |
| pixelate | 70.87 | 62.03 | -8.83 | 73.80 | +2.93 |
| defocus_blur | 61.67 | 53.97 | -7.70 | 67.00 | +5.33 |
| impulse_noise | 60.77 | 58.27 | -2.50 | 67.73 | +6.97 |
| fog | 42.33 | 42.60 | +0.27 | 50.47 | +8.13 |
| contrast | 21.50 | 26.53 | +5.03 | 24.80 | +3.30 |

**E-2. BNTT 적응 단계의 BatchNorm 동작 (코드 확인; 원인으로 단정하지 않음)**

- `journal_v5/code/run_v5_bntt.py:158` `images = torch.stack([aug32(image, STRENGTH) for _ in range(final_m)]).cuda(non_blocking=True)` — 배치 = M개 view.
- `journal_v5/code/run_v5_bntt.py:160` `run_model.train()` → `:162` `_, hidden, _ = base.forward_with_stats(run_model, images, collect_stats=False)`.
- `SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py:488` `mem_conv_list[index] = model.leak_mem * mem_conv_list[index] + bn_list[t](conv_layer(out_prev))`, `:503` `mem_fc1 = model.leak_mem * mem_fc1 + model.bntt_fc[t](model.fc1(out_prev))` — timestep t마다 별도 BN.
- `SPACE/cifar10/bntt/model.py:36` `self.batch_num = self.num_steps`, `:43–44` `nn.ModuleList([nn.BatchNorm2d(64, eps=1e-4, momentum=0.1, affine=affine_flag) for i in range(self.batch_num)])` (다른 conv 층·fc도 같은 형태).
- 최종 예측: `run_v5_bntt.py:166` `base.evaluate_single(...)` → `run_phase11a_secondarch_sopcap.py:557` `model.eval()`. 적응한 샘플 뒤 state dict 전체(BN buffer 포함) 재로드: `run_v5_bntt.py:171`.
- 기록하는 사실: train mode의 PyTorch `BatchNorm2d/1d`는 정규화에 현재 배치의 통계를 쓰고 running_mean/var를 momentum 0.1로 갱신한다. 따라서 BNTT 적응 forward의 BN 통계는 timestep마다 M개 view(× 공간 위치)로 계산되고, 최종 예측(eval)은 한 번 갱신된 running 통계와 SGD로 갱신된 가중치를 쓴다. 이 동작과 M≤4 정확도 사이의 인과는 확인하지 않았다.

**표 E-3. backward 환산의 두 정의와 가중 평균 발화율 r̄ (적응 샘플, 45 run)**

| 방법 | **B_SOP/F_r (주)** | B_SOP/F (정의가 섞인 비) | B/F | r̄ = ΣM·B_SOP/(ΣM·B) | (B/F)·r̄/(B_SOP/F) |
|---|---|---|---|---|---|
| Fixed M=2 | 1.936 | 0.970 | 52.75 | 0.0184 | 1.0000 |
| Fixed M=4 | 1.936 | 0.970 | 52.73 | 0.0184 | 1.0000 |
| Fixed M=6 | 1.936 | 0.970 | 52.73 | 0.0184 | 1.0000 |
| Fixed M=8 | 1.936 | 0.970 | 52.76 | 0.0184 | 1.0000 |
| SPACE (Fixed M=32) | 1.936 | 0.970 | 52.73 | 0.0184 | 1.0000 |
| SOP-Cap 0.20 | 1.936 | 0.971 | 55.45 | 0.0175 | 1.0000 |

마지막 열은 항등식 B/F = (B_SOP/F)/r̄의 확인(1이면 성립). 정의(단위 SOP, MAC 1회 = SOP 1회): **B_SOP/F** = Σ_샘플 Σ_l κ_l·MAC_l·nnz_l/n_l ÷ Σ_샘플 view_sop_total; nnz_l = conv 층 l 입력의 0 아닌 원소 수(`conv_in_nnz`, 모든 view·timestep 합), n_l = 그 입력 텐서 원소 수, 즉 발화율 r_l = nnz_l/(n_l·T·M)을 backward dense MAC(κ_l·MAC_l; cnn11 1, 나머지 conv 2)에 곱한 값(conv 12층). **B/F** = Σ_샘플 M·B ÷ 같은 분모, B = 35,914,383,360 MAC/view(dense, 발화율 없음). 둘의 비 = 1/r̄(약 55). RULES §7.1의 '환산식(주)'는 B_SOP이고 B는 '참고: 희소성을 쓰지 않는 상한'이다. 분모 F = 실측 view SOP(`view_sop_total`; LIF 출력 spike 수 × 다음 층 fan-out).

**표 E-4. SOP-Cap 0.20 − 원본 SPACE (seed 0, 15 corruption, rule (ii), descriptive)**

| 비교 | 평균 ± SE (pp) | 95% CI | W/L/T |
|---|---|---|---|
| SOP-Cap 0.20 − 원본 SPACE | -0.37 ± 0.18 | [-0.75, +0.02] | 3/11/1 |
| SOP-Cap 0.20 − runner SPACE | -0.16 ± 0.18 | [-0.55, +0.23] | 7/7/1 |
| runner SPACE − 원본 SPACE (표 S-1) | -0.21 ± 0.12 | [-0.47, +0.06] | 4/10/1 |
| 15-corruption 평균 정확도 (seed 0, ii) | SOP-Cap 68.13 | runner SPACE 68.29 | 원본 SPACE 68.49 |

원본 SPACE run은 seed 0만 있어 표 2의 SOP-Cap − SPACE(seed 0–2)와 단위가 다르다. corruption별(SOP-Cap − 원본): gaussian_noise -1.2, shot_noise +0.8, impulse_noise -2.0, defocus_blur -0.8, glass_blur -0.1, motion_blur -0.5, zoom_blur -0.5, snow -0.4, frost -0.6, fog +0.4, brightness -0.6, contrast -0.5, elastic_transform +0.0, pixelate +0.6, jpeg_compression -0.1.

**표 E-5. forward 정의 분해: F(spike × fan-out) 대 F_r(nnz_l·MAC_l/n_l), CPU 부분집합 (seed 0, corruption당 첫 2샘플 × M=8 view, T=30)**

| 연결 (source → 대상) | F | F_r | F − F_r | 차이 비중 (%) |
|---|---|---|---|---|
| `input->cnn11` | 0.000e+00 | 5.502e+09 | -5.502e+09 | -6.4 |
| `lif11->avgpool->if1->cnn21+shortcut1` | 9.282e+10 | 1.962e+10 | +7.321e+10 | +84.7 |
| `lif21->cnn22` | 5.180e+09 | 5.180e+09 | +0.000e+00 | +0.0 |
| `lif2->cnn31+shortcut2(s2)` | 1.707e+10 | 1.579e+10 | +1.280e+09 | +1.5 |
| `lif31->cnn32(s2)` | 1.999e+10 | 4.997e+09 | +1.499e+10 | +17.3 |
| `lif3->cnn41+shortcut3` | 1.602e+10 | 1.602e+10 | +0.000e+00 | +0.0 |
| `lif41->cnn42` | 1.319e+10 | 1.319e+10 | +0.000e+00 | +0.0 |
| `lif4->cnn51(+avgpool shortcut4)` | 4.409e+09 | 4.409e+09 | +0.000e+00 | +0.0 |
| `lif51->cnn52(s2)` | 3.013e+09 | 7.532e+08 | +2.260e+09 | +2.6 |
| `lif5->fc0` | 1.672e+08 | 0.000e+00 | +1.672e+08 | +0.2 |
| `lif6->fc1` | 2.219e+05 | 0.000e+00 | +2.219e+05 | +0.0 |
| **합계** | 1.719e+11 | 8.545e+10 | +8.640e+10 | F/F_r = 2.011 |

CPU 측정 `analysis/fwd_decomp_cpu.py` → `analysis/fwd_decomp_cpu.json`(GPU 미사용, descriptive): 적응 forward와 같은 호출(source 가중치, eval 모드, `net_forward`, T=30)에 모든 LIF/IF 출력 hook을 달았다. counter F 총합 = 연결별 F 합: 예. conv 입력 nnz = 바로 앞 spike 수가 cnn22·cnn31·shortcut2·cnn32·cnn41·cnn42·cnn51·cnn52(앞 LIF)와 cnn21(if1)에서 모두 성립. lif11 spike 수 / if1 spike 수 = 4.73. 차이의 출처: (1) F는 lif11 spike(32×32, AvgPool·IF 전)에 cnn21+shortcut1의 fan-out을 곱하지만 실제 두 conv의 입력은 AvgPool 뒤 IF 출력(16×16)이다; (2) stride 2 층(cnn32, shortcut2, cnn52)에서 F는 spike마다 C_out·k²를 세고 F_r(dense MAC × 발화율)은 그 1/4이다; (3) F는 fc0·fc1을 포함하고 F_r은 conv만; (4) F는 Poisson 입력 → cnn11을 세지 않고 F_r은 센다. stride 1 conv 연결은 F = F_r.

**표 E-5a. 같은 분해를 실제 로그(45 run, 적응 샘플)로: 재구성 가능한 일곱 연결과 잔차**

| 연결 | SOP-Cap F | SOP-Cap F_r | Fixed M=8 F | Fixed M=8 F_r |
|---|---|---|---|---|
| `input->cnn11` | (잔차) | 6.425e+12 | (잔차) | 7.903e+12 |
| `lif11->avgpool->if1->cnn21+shortcut1` | (잔차) | 2.268e+13 | (잔차) | 2.779e+13 |
| `lif21->cnn22` | 6.043e+12 | 6.043e+12 | 7.301e+12 | 7.301e+12 |
| `lif2->cnn31+shortcut2(s2)` | 2.030e+13 | 1.878e+13 | 2.444e+13 | 2.261e+13 |
| `lif31->cnn32(s2)` | 2.277e+13 | 5.692e+12 | 2.762e+13 | 6.906e+12 |
| `lif3->cnn41+shortcut3` | 1.872e+13 | 1.872e+13 | 2.268e+13 | 2.268e+13 |
| `lif41->cnn42` | 1.599e+13 | 1.599e+13 | 2.001e+13 | 2.001e+13 |
| `lif4->cnn51(+avgpool shortcut4)` | 5.162e+12 | 5.162e+12 | 6.417e+12 | 6.417e+12 |
| `lif51->cnn52(s2)` | 3.095e+12 | 7.737e+11 | 4.715e+12 | 1.179e+12 |
| `lif5->fc0` | (잔차) | 0.000e+00 | (잔차) | 0.000e+00 |
| `lif6->fc1` | (잔차) | 0.000e+00 | (잔차) | 0.000e+00 |
| 잔차 = F(lif11 연결) + F(lif5→fc0) + F(lif6→fc1) | 1.077e+14 |  | 1.319e+14 |  |
| 합계 | 1.998e+14 | 1.003e+14 | 2.451e+14 | 1.228e+14 |

로그에는 conv 입력 nnz와 F 총합만 있어 lif11·lif5·lif6 spike 수가 없다. 나머지 일곱 연결은 nnz(대상 conv) = spike(source)로 F를 재구성했다(CPU 부분집합에서 이 등식을 확인).

**결론(한 줄):** B_SOP는 F_r과 같은 정의(같은 12개 conv 층의 입력 발화율 × dense MAC)이므로 **B_SOP/F_r(≈1.94)가 같은 정의끼리의 비교**이고, B_SOP/F(≈0.97)는 서로 다른 정의(spike × fan-out 대 발화율 × MAC)를 섞은 비다.

**E-6. proxy 표와 view SOP hook의 카운터 정의 (코드 확인)**

- proxy 표(`phase10b_sop_proxy_sample_log.csv`; 첫 1,000행은 phase10a가 생성, `run_phase10b_15corruption_10k_sopcap.py:502` `load_phase10a_prefix_rows`)의 카운터: `SPACE/cifar10/r11/run_phase8_sop_variance_audit_1k.py:265–284` `build_layer_proxy_weights` — `"lif11": conv_weight(model.cnn21) + conv_weight(model.shortcut1[0])`, `"lif21": conv_weight(model.cnn22)`, …, `"lif5": linear_weight(model.fc0)`, `"lif6": linear_weight(model.fc1)`; `conv_weight = out_channels * kernel_area`(`:266–268`). hook 위치 `:47–58` `HOOK_LAYER_GETTERS`(lif11…lif6의 `[0]`), spike 판정 `:59` `EPS = 1e-8`, 합산 `:364` `sop_proxy_total += spike_count * self.fanout_weights[layer_key]`. phase10a는 같은 함수를 import한다(`run_phase10a_15corruption_sopcap_1k.py:37–43`, `:330–332`).
- view SOP hook(F): `journal_v5/code/run_v5_r11.py:72` `HOOK_LAYERS = ["lif11", "lif21", "lif2", "lif31", "lif3", "lif41", "lif4", "lif51", "lif5", "lif6"]`, `:75–81` `fanout_weights`(같은 식: `"lif11": cw(model.cnn21) + cw(model.shortcut1[0])`, …, `"lif5": lw(model.fc0)`, `"lif6": lw(model.fc1)`), `:106` `(out.detach().float().abs() > 1e-8)`, `:115` `tot = sum(self.counts[k] * self.fan[k] for k in HOOK_LAYERS)`.
- 기록: 두 카운터는 같은 층·같은 fan-out 식·같은 spike 판정을 쓴다. 따라서 '실측 view SOP / proxy ≈ 1.05'(표 C-1)는 **같은 정의끼리의 비교**다. 입력은 다르다: proxy는 원본 평가 이미지 1장의 no-adapt forward(T번 새 Poisson 인코딩), F는 M개 AugMix view의 적응 forward(`net_forward`: T−1번 새 인코딩 + 마지막 인코딩 재사용).

**E-7. 보정 proxy의 정의**

- 층 집합 = F_r의 12개 conv 층(cnn11, cnn21, cnn22, shortcut1.0, cnn31, cnn32, shortcut2.0, cnn41, cnn42, shortcut3.0, cnn51, cnn52) + fc0 + fc1.
- conv 층 l: count_l = C_out × Σ_출력 위치 (그 위치의 receptive field 안에 있는 0 아닌 입력 원소 수, 모든 입력 채널) = C_out × Σ conv2d(Σ_c [x_c ≠ 0], ones(k×k), stride_l, padding_l). 입력은 그 conv가 실제로 받는 텐서(cnn21·shortcut1은 AvgPool 뒤 IF 출력, cnn11은 Poisson 입력). 즉 0 아닌 입력 원소마다 '실제로 닿는 출력 위치 수 × C_out'(stride·padding 반영).
- fc 층: count_l = out_features × nnz(입력). 보정 proxy = Σ_l count_l (T timestep 합).
- 생성 조건(기존 표와 같게): 평가 이미지 15 corruption × 첫 1,000장, severity 5, source 가중치 no-adapt forward(eval), T=30, `set_seed(0)` 1회, phase10a의 corruption 순서. forward·기존 카운터·seed 함수는 원본 함수를 그대로 import했고, 보정 카운터는 출력을 바꾸지 않는 pre-hook이다(`code/proxy_corrected_v5.py` → `runs/proxy_corrected/seed0/proxy_corrected.csv`, 3090 Ti, Tier 2 뒤).

**표 E-7. 기존 proxy 재현과 층별 보정 proxy 비중**

| 항목 | 값 |
|---|---|
| 재계산한 기존 카운터 값 = 기존 표 값 (행/15000) | 0 |
| |재계산 / 기존 표 − 1| 중앙값 | 0.0060 |
| 보정 proxy 중 cnn11 비중 | 0.0636 |
| 보정 proxy 중 cnn21 비중 | 0.2091 |
| 보정 proxy 중 cnn22 비중 | 0.0476 |
| 보정 proxy 중 shortcut1.0 비중 | 0.0255 |
| 보정 proxy 중 cnn31 비중 | 0.1819 |
| 보정 proxy 중 cnn32 비중 | 0.0585 |
| 보정 proxy 중 shortcut2.0 비중 | 0.0056 |
| 보정 proxy 중 cnn41 비중 | 0.1582 |
| 보정 proxy 중 cnn42 비중 | 0.1639 |
| 보정 proxy 중 shortcut3.0 비중 | 0.0213 |
| 보정 proxy 중 cnn51 비중 | 0.0507 |
| 보정 proxy 중 cnn52 비중 | 0.0116 |
| 보정 proxy 중 fc0 비중 | 0.0025 |
| 보정 proxy 중 fc1 비중 | 0.0000 |

기존 표의 GPU·당시 RNG 소비 순서를 완전히 알 수 없어, 보정 배수의 주 값은 같은 forward 안의 비(기존 카운터 / 보정 카운터)로 하고, 기존 표 값 / 보정 proxy도 함께 적는다.

**표 E-8a. 샘플별 보정 배수 (기존 proxy / 보정 proxy)**

| corruption | 같은 forward 평균 | p5 | p95 | 기존 표 / 보정 평균 | p5 | p95 |
|---|---|---|---|---|---|---|
| gaussian_noise | 2.304 | 2.216 | 2.391 | 2.304 | 2.216 | 2.391 |
| shot_noise | 2.297 | 2.188 | 2.397 | 2.298 | 2.182 | 2.404 |
| impulse_noise | 2.340 | 2.267 | 2.406 | 2.339 | 2.259 | 2.412 |
| defocus_blur | 2.215 | 2.097 | 2.346 | 2.215 | 2.086 | 2.360 |
| glass_blur | 2.243 | 2.138 | 2.341 | 2.243 | 2.124 | 2.357 |
| motion_blur | 2.228 | 2.105 | 2.354 | 2.228 | 2.106 | 2.354 |
| zoom_blur | 2.210 | 2.093 | 2.338 | 2.211 | 2.077 | 2.355 |
| snow | 2.275 | 2.199 | 2.349 | 2.276 | 2.190 | 2.362 |
| frost | 2.333 | 2.241 | 2.431 | 2.332 | 2.232 | 2.442 |
| fog | 2.306 | 2.206 | 2.406 | 2.307 | 2.182 | 2.431 |
| brightness | 2.277 | 2.190 | 2.378 | 2.277 | 2.186 | 2.389 |
| contrast | 2.501 | 2.316 | 2.699 | 2.501 | 2.297 | 2.733 |
| elastic_transform | 2.225 | 2.110 | 2.340 | 2.226 | 2.102 | 2.349 |
| pixelate | 2.233 | 2.131 | 2.333 | 2.232 | 2.121 | 2.338 |
| jpeg_compression | 2.227 | 2.117 | 2.333 | 2.227 | 2.110 | 2.345 |
| **전체** | 2.281 | 2.139 | 2.445 | 2.281 | 2.131 | 2.453 |

백분위수는 corruption당 1,000샘플(전체는 15,000샘플), numpy 선형 보간.

**표 E-8b. NormSOP: 기존 proxy 대 보정 proxy (Tier 1 로그의 final_M 그대로, 45 run 평균)**

| 방법 | 기존 NormSOP | 보정 NormSOP | 기존 순위 | 보정 순위 |
|---|---|---|---|---|
| No Adapt | 0.0000 | 0.0000 | 1 | 1 |
| Fixed M=2 | 0.0625 | 0.0625 | 4 | 4 |
| Fixed M=4 | 0.1250 | 0.1250 | 9 | 9 |
| Fixed M=6 | 0.1875 | 0.1875 | 13 | 13 |
| Fixed M=8 | 0.2500 | 0.2500 | 19 | 19 |
| Fixed M=12 | 0.3750 | 0.3750 | 21 | 21 |
| SPACE (Fixed M=32) | 1.0000 | 1.0000 | 22 | 22 |
| Random allocation | 0.2143 | 0.2143 | 17 | 17 |
| SOP-Cap 0.20 | 0.1980 | 0.1972 | 15 | 14 |
| gate (a) 저엔트로피 M=8 | 0.1981 | 0.1984 | 16 | 16 |
| gate (b) 고엔트로피 M=8 | 0.1979 | 0.1978 | 14 | 15 |
| gate-b_wc | 0.1194 | 0.1191 | 8 | 8 |
| random gate_wc | 0.1268 | 0.1268 | 11 | 11 |
| SOP-Cap g_ρ ρ=2/32 | 0.0579 | 0.0574 | 2 | 2 |
| SOP-Cap g_ρ ρ=4/32 | 0.1164 | 0.1158 | 6 | 6 |
| SOP-Cap g_ρ ρ=6/32 | 0.1749 | 0.1741 | 12 | 12 |
| SOP-Cap g_ρ ρ=8/32 | 0.2342 | 0.2334 | 18 | 18 |
| SOP-Cap g_ρ ρ=12/32 | 0.3563 | 0.3555 | 20 | 20 |
| gate_b_rho2 | 0.0612 | 0.0609 | 3 | 3 |
| random_gate_rho2 | 0.0625 | 0.0626 | 5 | 5 |
| gate_b_rho4 | 0.1172 | 0.1169 | 7 | 7 |
| random_gate_rho4 | 0.1250 | 0.1250 | 10 | 10 |

순위 = NormSOP 오름차순. 순서가 바뀐 방법 쌍: 1개(동률은 바뀐 것으로 세지 않음). Fixed M은 정의상 두 값이 M/32로 같다.

**표 E-8c. SOP-Cap 0.20 (45 run) 누적 지출의 최대 prefix 비율 max_t S_t/B_t**

| proxy | 최대값 (45 run 중) | 0.20 초과 run 수 | run별 최대값의 중앙값 |
|---|---|---|---|
| 보정 proxy | 0.2009 | 10 | 0.1995 |
| 기존 proxy (실행 때 쓴 값, 점검) | 0.2000 | 0 |  |

S_t = Σ_{s≤t} M_s·p_s, B_t = Σ_{s≤t} 32·p_s, t = 1…1000; M_s는 로그된 final_M(재실행 없음). 보정 proxy는 seed 0 값을 모든 seed에 쓴다(기존 proxy와 같은 규칙).

**E-9. 논문 Eq. 7의 문장 설명과 구현의 차이 (두 줄)**

- 문장(`journal_v3/main.tex:177–179`)은 spike_count_l을 'LIF 층 출력의 nonzero 활성', fanout_l을 '하류 conv의 출력 채널 × 커널 면적'으로 설명한다. 구현도 이 식 그대로지만, 첫 블록에서는 lif11 spike를 AvgPool(2×2)+IF **이전**(32×32)에서 세어 cnn21+shortcut1 fan-out을 곱한다. 실제 두 conv의 입력은 pooling 뒤 IF spike(16×16)이고, CPU 부분집합에서 lif11 spike 수는 if1 spike 수의 4.73배였다(표 E-5).
- fan-out을 spike당 C_out·k²로 고정해 stride를 반영하지 않는다: stride 2 층(cnn32, shortcut2, cnn52)에서 spike 하나가 실제로 닿는 출력 위치는 평균 약 k²/4개다. 그 밖에 Poisson 입력 → cnn11 연산은 세지 않고 fc0·fc1은 센다.

## 11. Tier 1 로그 추가 descriptive 표 (2026-11-30 요청, 판정 없음, GPU 미사용)

**표 F-1. ResNet11: corruption family 단위 paired 차이 (3090 Ti Tier 1, seed 평균 뒤 paired, 95% CI t(0.975, df=n_corr−1))**

| 비교 | family | n_corr | rule | 평균 ± SE (pp) | 95% CI | W/L/T |
|---|---|---|---|---|---|---|
| SOP-Cap 0.20 − Fixed M=6 | noise (gaussian, shot, impulse) | 3 | (i) | -0.56 ± 0.77 | [-3.87, +2.76] | 1/2/0 |
| SOP-Cap 0.20 − Fixed M=6 | noise (gaussian, shot, impulse) | 3 | (ii) | -0.56 ± 0.77 | [-3.87, +2.76] | 1/2/0 |
| SOP-Cap 0.20 − Fixed M=6 | blur (defocus, glass, motion, zoom) | 4 | (i) | +0.21 ± 0.29 | [-0.72, +1.14] | 2/2/0 |
| SOP-Cap 0.20 − Fixed M=6 | blur (defocus, glass, motion, zoom) | 4 | (ii) | +0.21 ± 0.29 | [-0.72, +1.14] | 2/2/0 |
| SOP-Cap 0.20 − Fixed M=6 | weather (snow, frost, fog, brightness) | 4 | (i) | +0.62 ± 0.49 | [-0.95, +2.18] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | weather (snow, frost, fog, brightness) | 4 | (ii) | +0.62 ± 0.49 | [-0.92, +2.17] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | -0.11 ± 0.70 | [-2.34, +2.12] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | -0.04 ± 0.64 | [-2.08, +2.00] | 3/1/0 |
| SOP-Cap 0.20 − Random allocation | noise (gaussian, shot, impulse) | 3 | (i) | +1.84 ± 0.18 | [+1.08, +2.61] | 3/0/0 |
| SOP-Cap 0.20 − Random allocation | noise (gaussian, shot, impulse) | 3 | (ii) | +1.84 ± 0.18 | [+1.08, +2.61] | 3/0/0 |
| SOP-Cap 0.20 − Random allocation | blur (defocus, glass, motion, zoom) | 4 | (i) | +0.73 ± 0.87 | [-2.04, +3.49] | 2/2/0 |
| SOP-Cap 0.20 − Random allocation | blur (defocus, glass, motion, zoom) | 4 | (ii) | +0.73 ± 0.87 | [-2.04, +3.49] | 2/2/0 |
| SOP-Cap 0.20 − Random allocation | weather (snow, frost, fog, brightness) | 4 | (i) | +0.67 ± 0.42 | [-0.66, +1.99] | 3/1/0 |
| SOP-Cap 0.20 − Random allocation | weather (snow, frost, fog, brightness) | 4 | (ii) | +0.64 ± 0.40 | [-0.62, +1.90] | 3/1/0 |
| SOP-Cap 0.20 − Random allocation | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | +1.21 ± 0.28 | [+0.32, +2.10] | 4/0/0 |
| SOP-Cap 0.20 − Random allocation | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | +1.13 ± 0.34 | [+0.04, +2.23] | 4/0/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | noise (gaussian, shot, impulse) | 3 | (i) | -0.68 ± 0.59 | [-3.23, +1.87] | 1/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | noise (gaussian, shot, impulse) | 3 | (ii) | -0.68 ± 0.59 | [-3.23, +1.87] | 1/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | blur (defocus, glass, motion, zoom) | 4 | (i) | -0.32 ± 0.32 | [-1.32, +0.69] | 2/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | blur (defocus, glass, motion, zoom) | 4 | (ii) | -0.32 ± 0.32 | [-1.32, +0.69] | 2/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | weather (snow, frost, fog, brightness) | 4 | (i) | +0.07 ± 0.29 | [-0.87, +1.00] | 3/1/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | weather (snow, frost, fog, brightness) | 4 | (ii) | +0.07 ± 0.30 | [-0.88, +1.03] | 3/1/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | +0.07 ± 0.26 | [-0.76, +0.91] | 2/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | +0.03 ± 0.29 | [-0.90, +0.97] | 2/2/0 |

family 구분은 CIFAR-10-C의 표준 네 묶음(RULES에 정의 없음). n_corr = 3이면 df = 2(t = 4.303), 4이면 df = 3(t = 3.182).

**표 F-2. BNTT: corruption family 단위 paired 차이 (3090 Ti Tier 1, seed 평균 뒤 paired, 95% CI t(0.975, df=n_corr−1))**

| 비교 | family | n_corr | rule | 평균 ± SE (pp) | 95% CI | W/L/T |
|---|---|---|---|---|---|---|
| SOP-Cap 0.20 − Fixed M=6 | noise (gaussian, shot, impulse) | 3 | (i) | +0.57 ± 0.55 | [-1.82, +2.95] | 2/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | noise (gaussian, shot, impulse) | 3 | (ii) | +0.57 ± 0.55 | [-1.82, +2.95] | 2/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | blur (defocus, glass, motion, zoom) | 4 | (i) | +1.55 ± 0.81 | [-1.03, +4.13] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | blur (defocus, glass, motion, zoom) | 4 | (ii) | +1.55 ± 0.81 | [-1.03, +4.13] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | weather (snow, frost, fog, brightness) | 4 | (i) | +0.23 ± 1.01 | [-2.99, +3.46] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | weather (snow, frost, fog, brightness) | 4 | (ii) | +0.23 ± 1.01 | [-2.99, +3.46] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | +1.92 ± 1.19 | [-1.87, +5.72] | 3/1/0 |
| SOP-Cap 0.20 − Fixed M=6 | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | +1.92 ± 1.19 | [-1.87, +5.72] | 3/1/0 |
| SOP-Cap 0.20 − Random allocation | noise (gaussian, shot, impulse) | 3 | (i) | +2.50 ± 0.46 | [+0.53, +4.47] | 3/0/0 |
| SOP-Cap 0.20 − Random allocation | noise (gaussian, shot, impulse) | 3 | (ii) | +2.50 ± 0.46 | [+0.53, +4.47] | 3/0/0 |
| SOP-Cap 0.20 − Random allocation | blur (defocus, glass, motion, zoom) | 4 | (i) | +2.93 ± 0.46 | [+1.48, +4.39] | 4/0/0 |
| SOP-Cap 0.20 − Random allocation | blur (defocus, glass, motion, zoom) | 4 | (ii) | +2.93 ± 0.46 | [+1.48, +4.39] | 4/0/0 |
| SOP-Cap 0.20 − Random allocation | weather (snow, frost, fog, brightness) | 4 | (i) | +1.31 ± 0.37 | [+0.13, +2.49] | 4/0/0 |
| SOP-Cap 0.20 − Random allocation | weather (snow, frost, fog, brightness) | 4 | (ii) | +1.31 ± 0.37 | [+0.13, +2.49] | 4/0/0 |
| SOP-Cap 0.20 − Random allocation | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | +1.18 ± 0.88 | [-1.63, +3.99] | 3/1/0 |
| SOP-Cap 0.20 − Random allocation | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | +1.18 ± 0.88 | [-1.63, +3.99] | 3/1/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | noise (gaussian, shot, impulse) | 3 | (i) | -0.63 ± 0.34 | [-2.09, +0.82] | 1/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | noise (gaussian, shot, impulse) | 3 | (ii) | -0.63 ± 0.34 | [-2.09, +0.82] | 1/2/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | blur (defocus, glass, motion, zoom) | 4 | (i) | -0.84 ± 0.54 | [-2.56, +0.88] | 1/3/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | blur (defocus, glass, motion, zoom) | 4 | (ii) | -0.84 ± 0.54 | [-2.56, +0.88] | 1/3/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | weather (snow, frost, fog, brightness) | 4 | (i) | -1.26 ± 0.42 | [-2.59, +0.07] | 0/4/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | weather (snow, frost, fog, brightness) | 4 | (ii) | -1.26 ± 0.42 | [-2.59, +0.07] | 0/4/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | digital (contrast, elastic, pixelate, jpeg) | 4 | (i) | -0.37 ± 0.26 | [-1.19, +0.46] | 1/3/0 |
| SOP-Cap 0.20 − SPACE (runner, Fixed M=32) | digital (contrast, elastic, pixelate, jpeg) | 4 | (ii) | -0.37 ± 0.26 | [-1.19, +0.46] | 1/3/0 |

family 구분은 CIFAR-10-C의 표준 네 묶음(RULES에 정의 없음). n_corr = 3이면 df = 2(t = 4.303), 4이면 df = 3(t = 3.182).

**표 F-3. ResNet11 corruption별 rule (ii) 정확도 (%, seed 0–2 평균, 3090 Ti Tier 1 전 방법)**

| 방법 | gauss | shot | impul | defoc | glass | motn | zoom | snow | frost | fog | brit | contr | elast | pixel | jpeg | 평균 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| No Adapt | 72.97 | 74.20 | 50.63 | 66.17 | 64.37 | 64.47 | 72.67 | 79.13 | 74.57 | 41.30 | 81.70 | 13.40 | 77.17 | 78.47 | 82.43 | 66.24 |
| Fixed M=2 | 73.63 | 74.97 | 58.07 | 64.13 | 65.47 | 62.67 | 69.43 | 73.27 | 70.00 | 44.53 | 73.87 | 25.27 | 74.00 | 78.37 | 81.33 | 65.93 |
| Fixed M=4 | 76.37 | 77.53 | 57.53 | 66.93 | 67.00 | 64.73 | 71.30 | 78.03 | 73.90 | 45.53 | 78.73 | 17.77 | 76.80 | 80.37 | 83.50 | 67.74 |
| Fixed M=6 | 75.87 | 77.13 | 57.60 | 67.43 | 67.57 | 65.30 | 72.47 | 79.20 | 74.57 | 45.07 | 79.07 | 16.53 | 77.27 | 80.73 | 84.80 | 68.04 |
| Fixed M=8 | 76.33 | 77.40 | 56.77 | 67.03 | 68.00 | 65.80 | 73.17 | 79.47 | 74.93 | 45.13 | 79.83 | 16.93 | 78.17 | 80.97 | 84.63 | 68.30 |
| Fixed M=12 | 75.97 | 77.43 | 57.40 | 66.90 | 68.20 | 65.27 | 72.97 | 79.60 | 75.60 | 44.57 | 80.33 | 16.00 | 78.07 | 80.93 | 84.07 | 68.22 |
| SPACE (Fixed M=32) | 76.13 | 77.47 | 57.37 | 67.50 | 67.90 | 66.33 | 73.13 | 80.43 | 75.40 | 43.97 | 80.30 | 15.43 | 78.10 | 81.13 | 84.37 | 68.33 |
| Random allocation | 73.87 | 75.50 | 54.03 | 67.77 | 64.90 | 65.40 | 72.63 | 79.33 | 74.63 | 42.83 | 81.03 | 14.53 | 76.87 | 79.93 | 83.30 | 67.10 |
| SOP-Cap 0.20 | 75.80 | 77.60 | 55.53 | 67.00 | 68.07 | 65.20 | 73.33 | 79.67 | 75.47 | 44.47 | 80.80 | 14.77 | 78.60 | 80.90 | 84.90 | 68.14 |
| gate (a) 저엔트로피 M=8 | 74.47 | 75.73 | 53.90 | 66.07 | 65.93 | 63.50 | 71.53 | 79.40 | 73.23 | 41.10 | 80.80 | 15.13 | 75.93 | 78.93 | 83.03 | 66.58 |
| gate (b) 고엔트로피 M=8 | 76.40 | 77.70 | 57.07 | 66.87 | 67.03 | 64.90 | 73.27 | 79.27 | 74.80 | 44.17 | 79.67 | 15.27 | 78.00 | 81.30 | 84.33 | 68.00 |
| gate-b_wc | 76.23 | 77.60 | 56.07 | 67.80 | 67.80 | 66.23 | 73.47 | 80.20 | 75.20 | 44.53 | 79.97 | 15.00 | 78.20 | 80.67 | 84.23 | 68.21 |
| random gate_wc | 75.47 | 76.53 | 53.83 | 66.47 | 65.97 | 64.83 | 72.53 | 79.70 | 74.93 | 42.90 | 80.97 | 14.77 | 77.30 | 79.27 | 83.20 | 67.24 |
| SOP-Cap g_ρ ρ=2/32 | 73.97 | 75.70 | 52.10 | 67.97 | 65.70 | 66.10 | 73.43 | 79.73 | 74.90 | 42.47 | 81.03 | 13.77 | 77.90 | 79.47 | 83.73 | 67.20 |
| SOP-Cap g_ρ ρ=4/32 | 75.27 | 76.87 | 54.27 | 67.63 | 67.13 | 66.00 | 73.83 | 79.97 | 74.63 | 44.10 | 80.80 | 14.03 | 78.83 | 80.43 | 84.20 | 67.87 |
| SOP-Cap g_ρ ρ=6/32 | 75.53 | 77.13 | 55.23 | 67.97 | 67.87 | 65.43 | 74.00 | 80.27 | 75.27 | 45.33 | 80.07 | 15.27 | 78.53 | 80.47 | 84.57 | 68.20 |
| SOP-Cap g_ρ ρ=8/32 | 76.37 | 77.67 | 55.87 | 67.23 | 67.67 | 65.73 | 73.87 | 80.43 | 75.73 | 44.37 | 80.23 | 15.87 | 79.00 | 80.77 | 84.20 | 68.33 |
| SOP-Cap g_ρ ρ=12/32 | 76.57 | 77.50 | 57.10 | 67.37 | 67.57 | 65.30 | 73.03 | 79.67 | 75.10 | 45.07 | 79.77 | 15.27 | 79.10 | 80.70 | 83.77 | 68.19 |
| gate_b_rho2 | 74.50 | 76.87 | 54.27 | 67.73 | 67.00 | 65.83 | 73.50 | 80.17 | 75.53 | 43.73 | 80.53 | 15.20 | 78.60 | 80.10 | 83.63 | 67.81 |
| random_gate_rho2 | 73.60 | 75.33 | 52.47 | 66.73 | 65.03 | 65.33 | 72.53 | 79.53 | 74.27 | 40.93 | 81.10 | 14.07 | 76.70 | 78.07 | 83.17 | 66.59 |
| gate_b_rho4 | 76.33 | 77.20 | 56.10 | 67.20 | 67.13 | 66.53 | 73.30 | 80.20 | 75.60 | 45.13 | 79.50 | 14.90 | 78.07 | 81.00 | 84.47 | 68.18 |
| random_gate_rho4 | 74.47 | 75.77 | 53.73 | 67.03 | 66.93 | 64.90 | 73.03 | 79.87 | 74.77 | 42.20 | 81.50 | 14.17 | 77.30 | 79.77 | 83.83 | 67.28 |

rule (i) 판은 표 P-2. 원본 SPACE 스크립트 run(seed 0만)은 seed 평균이 없어 넣지 않았다(표 S-1 참조). 열 약어: gauss = gaussian_noise, impul = impulse_noise, defoc = defocus_blur, motn = motion_blur, brit = brightness, contr = contrast, elast = elastic_transform, pixel = pixelate, jpeg = jpeg_compression.

**표 F-4. 전이 유형별 평균 M (자기 적응 전 예측 기준, 45,000샘플 합산)**

| 아키텍처 | 방법 | rule | CC n | CC 평균 M | CW n | CW 평균 M | WC n | WC 평균 M | WW n | WW 평균 M |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet11 | SOP-Cap 0.20 | (i) | 28108 | 3.76 | 1496 | 16.75 | 2486 | 17.63 | 12910 | 10.38 |
| ResNet11 | SOP-Cap 0.20 | (ii) | 28179 | 3.80 | 1522 | 16.74 | 2484 | 17.63 | 12815 | 10.32 |
| ResNet11 | Random allocation | (i) | 28673 | 6.49 | 979 | 14.11 | 1443 | 14.31 | 13905 | 6.31 |
| ResNet11 | Random allocation | (ii) | 28756 | 6.49 | 990 | 14.07 | 1441 | 14.32 | 13813 | 6.32 |
| BNTT | SOP-Cap 0.20 | (i) | 27848 | 3.40 | 2335 | 13.69 | 4045 | 15.44 | 10772 | 9.24 |
| BNTT | SOP-Cap 0.20 | (ii) | 27848 | 3.40 | 2335 | 13.69 | 4045 | 15.44 | 10772 | 9.24 |
| BNTT | Random allocation | (i) | 28688 | 6.06 | 1468 | 12.81 | 2329 | 13.14 | 12515 | 5.23 |
| BNTT | Random allocation | (ii) | 28688 | 6.06 | 1468 | 12.81 | 2329 | 13.14 | 12515 | 5.23 |

첫 글자 = 그 run의 적응 전 예측(pred_before)이 맞음(C)/틀림(W), 둘째 글자 = 최종 예측. 두 예측 모두 같은 rule로 채점(silent = logit 10개가 모두 0). 평균 M = 로그된 final_M 평균(final_M = 0인 샘플 포함). 15 corruption × 3 seed × 1,000샘플.

**표 F-5. ResNet11: 적응 전 forward의 silent 비율과 entropy ≥ 0.9 ln10 비율 (%, corruption별, seed 0–2 평균)**

| corruption | No Adapt silent | No Adapt H≥0.9ln10 | SOP-Cap 0.20 silent | SOP-Cap 0.20 H≥0.9ln10 | Random allocation silent | Random allocation H≥0.9ln10 |
|---|---|---|---|---|---|---|
| gaussian_noise | 0.00 | 0.13 | 0.00 | 0.07 | 0.00 | 0.10 |
| shot_noise | 0.00 | 0.10 | 0.00 | 0.10 | 0.00 | 0.00 |
| impulse_noise | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| defocus_blur | 0.10 | 3.07 | 0.10 | 3.37 | 0.10 | 3.57 |
| glass_blur | 0.00 | 0.90 | 0.00 | 1.00 | 0.00 | 0.97 |
| motion_blur | 0.10 | 2.80 | 0.10 | 2.63 | 0.10 | 3.23 |
| zoom_blur | 0.10 | 2.30 | 0.07 | 3.10 | 0.13 | 2.37 |
| snow | 0.00 | 0.03 | 0.00 | 0.20 | 0.00 | 0.20 |
| frost | 0.00 | 1.03 | 0.00 | 0.93 | 0.00 | 1.27 |
| fog | 1.93 | 31.73 | 2.17 | 31.53 | 2.23 | 32.33 |
| brightness | 0.00 | 0.07 | 0.00 | 0.00 | 0.00 | 0.03 |
| contrast | 46.40 | 72.70 | 46.70 | 72.40 | 46.83 | 73.10 |
| elastic_transform | 0.00 | 1.30 | 0.00 | 1.30 | 0.00 | 1.33 |
| pixelate | 0.03 | 1.23 | 0.03 | 1.50 | 0.00 | 1.57 |
| jpeg_compression | 0.00 | 1.10 | 0.00 | 1.03 | 0.03 | 0.93 |
| **15 corruption 평균** | 3.24 | 7.90 | 3.28 | 7.94 | 3.30 | 8.07 |

적응 전 forward는 run마다 Poisson 인코딩이 달라(같은 seed에서 방법 간 적응 전 logit이 같은 행은 약 1%) 세 run을 따로 적는다. silent = 적응 전 logit 10개가 모두 0. entropy는 로그된 `entropy_before`(nats); silent 샘플은 entropy = ln10이므로 H≥0.9ln10에 포함된다.

**표 F-6. BNTT: 적응 전 forward의 silent 비율과 entropy ≥ 0.9 ln10 비율 (%, corruption별, seed 0–2 평균)**

| corruption | No Adapt silent | No Adapt H≥0.9ln10 | SOP-Cap 0.20 silent | SOP-Cap 0.20 H≥0.9ln10 | Random allocation silent | Random allocation H≥0.9ln10 |
|---|---|---|---|---|---|---|
| gaussian_noise | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.00 |
| shot_noise | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| impulse_noise | 0.00 | 0.03 | 0.00 | 0.03 | 0.00 | 0.03 |
| defocus_blur | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| glass_blur | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| motion_blur | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| zoom_blur | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| snow | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| frost | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fog | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| brightness | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| contrast | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| elastic_transform | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 |
| pixelate | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| jpeg_compression | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| **15 corruption 평균** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

적응 전 forward는 run마다 Poisson 인코딩이 달라(같은 seed에서 방법 간 적응 전 logit이 같은 행은 약 1%) 세 run을 따로 적는다. silent = 적응 전 logit 10개가 모두 0. entropy는 로그된 `entropy_before`(nats); silent 샘플은 entropy = ln10이므로 H≥0.9ln10에 포함된다.

## 12. 지지되는 주장 / 지지되지 않는 주장 (사전 등록 판정의 기계적 목록, rule (i) 주)
**지지되는 주장 (rule (i))**

- H2 (1): SOP-Cap 0.20이 같은 wall-clock의 random gate_wc보다 정확도가 높다 (Holm 단측)
- H2 (2): SOP-Cap 0.20이 같은 wall-clock의 gate-b_wc에 비해 열등하지 않다 (−0.5pp, Holm 단측)
- H3 (1): BNTT에서 SOP-Cap 0.20이 Fixed M=6보다 정확도가 높다 (superior)
- H3 (2): BNTT에서 SOP-Cap 0.20이 Fixed M=8에 비해 열등하지 않다 (non-inferior)
- ρ=2/32 기록 '순위 효과' (gate-b − random gate superior)
- ρ=4/32 기록 '순위 효과' (gate-b − random gate superior)

**지지되지 않는 주장 (rule (i))**

- H1 ρ=2/32: SOP-Cap(g_ρ)가 Fixed M=2보다 정확도가 높다 (Holm 보정 superior)
- H1 ρ=4/32: SOP-Cap(g_ρ)가 Fixed M=4보다 정확도가 높다 (Holm 보정 superior)
- ρ=2/32 기록 'view 집중 효과'
- ρ=4/32 기록 'view 집중 효과'

rule (ii)에서 판정이 달라지는 항목: 없음.
H2 cost mismatch 표시: 없음.

## 13. 독립 검증
검증 스크립트 `verify/verify_v5.py`(다른 작성자, 분석 코드·결과를 보지 않고 RULES와 키 설명만으로 작성). 비교 `analysis/compare_v5.py` → `verify/compare_v5.json`: 키 3221개 중 일치 3221, 불일치 0, 검증 값 없음 0. 일치 기준: 두 값을 소수 둘째 자리로 반올림해 같거나 |차이| < 0.005 (상대 차이 1e-9 이하 포함), bool·문자열·목록은 완전 일치.

| 표 | 상태 |
|---|---|
| 표 H1-1. 주 가설 (Holm m=2, 양측 paired t, df=14) | 일치 (32개 값) |
| 표 H1-2. ρ별 SOP-Cap(g_ρ) − Fixed M=32ρ (ρ=6, 8, 12는 descriptive, 세 범주 라벨) | 일치 (70개 값) |
| 표 H1-3. ρ별 비용 (SOP-Cap g_ρ, 45 run 평균) | 일치 (40개 값) |
| 표 H1-4. 게이트 비교 (ρ=2/32, 4/32; Tier 1b, descriptive 라벨) | 일치 (64개 값) |
| 표 H1-5. 기록 규칙 (§4 해석 규칙, 기계 적용) | 일치 (8개 값) |
| 표 H2-1. 주 가설 (Holm m=2, 단측 paired t, df=14, 조정 p < 0.025) | 일치 (38개 값) |
| 표 H2-2. 방법별 정확도·비용 (45셀/45 run 평균) | 일치 (11개 값) |
| 표 H2-3. 샘플당 wall-clock (ms; 타이밍 run: seed 0, 첫 300샘플, 15 corruption, 2회 반복, 단독) | 일치 (71개 값) |
| 표 H2-4. 단계별 시간 분해 (ms/샘플, 타이밍 run 평균) | 일치 (64개 값) |
| 표 H2-5. 보조 분석 (판정 없음): SOP-Cap 0.20 정확도 − Fixed-M 곡선 값 (rule (i), 15 corruption) | 일치 (40개 값) |
| 표 H2-6. 분석 모델 비용 (연산 수/샘플, 45 run 평균) | 일치 (5개 값) |
| 표 H3-1. 주 가설 | 일치 (24개 값) |
| 표 H3-2. BNTT 추가 비교 (descriptive, 세 범주 라벨) | 일치 (60개 값) |
| 표 H3-3. BNTT 방법별 결과 (45셀, 3090 Ti) | 일치 (72개 값) |
| 표 1 (3090 Ti). 방법별 결과 (15 corruption × seed 0–2, 45셀) | 일치 (80개 값) |
| 표 2 (3090 Ti). paired 차이 (A − B) | 일치 (80개 값) |
| 표 3 (3090 Ti). 기준선 비교 (SOP-Cap 0.20 − 비교 대상) | 일치 (65개 값) |
| 표 3a. threshold 세트 (a)/(b) (server4 RTX 3090, seed 0만, 15 corruption 단위) | 일치 (16개 값) |
| 표 S-1. SPACE 동등성 (descriptive): runner Fixed M=32 − 원본 스크립트, seed 0, rule (ii) | 일치 (34개 값) |
| 표 S-2. own-prediction 전이 (45,000샘플; 적응 전 예측 vs 최종 예측) | 일치 (112개 값) |
| 표 X-1. ResNet11: 3090 Ti − RTX 4090(과거 run), 15 corruption 단위 | 일치 (76개 값) |
| 표 X-2. SOP-Cap 0.20: 3090 Ti − server4 RTX 3090 (45셀) | 일치 (4개 값) |
| 표 X-3. BNTT: 3090 Ti − 과거 run (공통 셀) | 일치 (48개 값) |
| 표 C-1. 실측 view SOP / proxy (전체 1,000샘플 stream, 45 run) | 일치 (21개 값) |
| 표 C-2. backward 비용의 SOP 환산 (§7.1, descriptive) | 일치 (48개 값) |
| 표 C-3. conv 층 입력 발화율 r_l (적응 forward) | 일치 (48개 값) |
| 표 C-4. SOP-Cap 0.20의 corruption별 B_SOP/F | 일치 (15개 값) |
| 표 P-1. cap으로 실제 깎인 샘플 비율 (%, seed 평균) | 일치 (96개 값) |
| 표 P-2. ResNet11 corruption별 rule (i) 정확도 (%, seed 평균) | 일치 (180개 값) |
| 표 P-3. BNTT corruption별 rule (i) 정확도 (%, seed 평균) | 일치 (135개 값) |
| 표 T2-e. 게이트 비교 ρ=6, 8, 12/32 (descriptive) | 일치 (96개 값) |
| 표 T2-f. 단일 window ablation (descriptive, cap 없는 네 행 + SOP-Cap 0.20) | 일치 (43개 값) |
| 표 T2-g. BNTT SOP-Cap ρ sweep (기존 g + cap ρ; descriptive) | 일치 (30개 값) |
| 표 T2-h. 연속 stream (15 corruption × 1,000샘플, 고정 순서, seed 0–2; descriptive) | 일치 (16개 값) |
| 표 E-1. BNTT No Adapt 대비 Fixed M=2, 4 (15 corruption 단위) | 일치 (20개 값) |
| 표 E-1a. BNTT corruption별 Fixed M=2, 4 − No Adapt (rule (i), seed 평균, pp; M=2 낙폭이 큰 순) | 일치 (75개 값) |
| 표 E-3. backward 환산의 두 정의와 가중 평균 발화율 r̄ (적응 샘플, 45 run) | 일치 (24개 값) |
| 표 E-4. SOP-Cap 0.20 − 원본 SPACE (seed 0, 15 corruption, rule (ii), descriptive) | 일치 (33개 값) |
| 표 E-5. forward 정의 분해: F(spike × fan-out) 대 F_r(nnz_l·MAC_l/n_l), CPU 부분집합 (seed 0, corruption당 첫 2샘플 × M=8 view, T=30) | 일치 (28개 값) |
| 표 E-5a. 같은 분해를 실제 로그(45 run, 적응 샘플)로: 재구성 가능한 일곱 연결과 잔차 | 일치 (42개 값) |
| 표 E-7. 기존 proxy 재현과 층별 보정 proxy 비중 | 일치 (16개 값) |
| 표 E-8a. 샘플별 보정 배수 (기존 proxy / 보정 proxy) | 일치 (96개 값) |
| 표 E-8b. NormSOP: 기존 proxy 대 보정 proxy (Tier 1 로그의 final_M 그대로, 45 run 평균) | 일치 (47개 값) |
| 표 E-8c. SOP-Cap 0.20 (45 run) 누적 지출의 최대 prefix 비율 max_t S_t/B_t | 일치 (5개 값) |
| 표 F-1. ResNet11: corruption family 단위 paired 차이 (3090 Ti Tier 1, seed 평균 뒤 paired, 95% CI t(0.975, df=n_corr−1)) | 일치 (120개 값) |
| 표 F-2. BNTT: corruption family 단위 paired 차이 (3090 Ti Tier 1, seed 평균 뒤 paired, 95% CI t(0.975, df=n_corr−1)) | 일치 (120개 값) |
| 표 F-3. ResNet11 corruption별 rule (ii) 정확도 (%, seed 0–2 평균, 3090 Ti Tier 1 전 방법) | 일치 (352개 값) |
| 표 F-4. 전이 유형별 평균 M (자기 적응 전 예측 기준, 45,000샘플 합산) | 일치 (64개 값) |
| 표 F-5. ResNet11: 적응 전 forward의 silent 비율과 entropy ≥ 0.9 ln10 비율 (%, corruption별, seed 0–2 평균) | 일치 (96개 값) |
| 표 F-6. BNTT: 적응 전 forward의 silent 비율과 entropy ≥ 0.9 ln10 비율 (%, corruption별, seed 0–2 평균) | 일치 (96개 값) |
