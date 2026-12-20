# 결과 확인 전 확정한 규칙 v2 (Fixed M=6, random allocation)

기록: 2026-11-16, ①② GPU 실행 전. 이 파일의 sha256은 RULES_PRE_RESULTS_v2.sha256에 기록. v1 규칙(RULES_PRE_RESULTS.md)은 그대로 유효하며 이 파일은 추가 비교만 정한다.

## 사전 노출 공개
- v1 보고서(SALVAGE_REPORT.md)의 모든 숫자를 이미 봤다 (Fixed M=2/4/8, SOP-Cap 0.20, SPACE, M=4–8 보간 비교 FAIL 등).
- 4-corruption 결과 중 이미 본 것: small_fixed_budget_sweep_subset1k_seed012의 Fixed M=6(shot_noise/motion_blur/fog/contrast, seed 0–2),
  reviewer_fixed_budget_baselines_subset1k_seed012의 random budget(셔플 소스 = phase10b seed 0 로그; entropy − random = +0.76 ± 0.32, 9승).
- 15-corruption Fixed M=6과 F15 같은 seed 소스 random의 결과는 아직 없다(이 규칙 뒤에 실행).

## 실행 설정
- GPU: bcml-server2 RTX 4090, UUID GPU-28a7fc64-6530-071f-1576-13104cb9be90 (F15와 같은 장치). 실행 전 UUID 확인, run별 device.json 기록.
- runner·인자: F15 run_job.sh와 같음 (`run_online_q50_refinement_repo_style_debug.py`, --severity 5 --num-samples 1000 --stream-order original
  --warmup-min-samples 64 --warmup-thresholds 0.5807385772,1.2338459194,1.8426620960 --sop-log-csv phase10b_sop_proxy_sample_log.csv).
- ① --method-name fixed_m6, 15 corruption × seed 0/1/2 = 45 run.
- ② --method-name random_budget_sopcap020_matched, --random-budget-source-log = F15 seed{s}/sample_logs/{c}_rank_ensemble_sop_cap_0p20.csv (같은 seed),
  --budget-assignment-seed = run seed. 45 run.
- 출력: journal_salvage/runs_m6_random/seed{s}/{runs,sample_logs}/. 최대 4개 동시. GPU 여유 메모리 부족 시 대기, 대기 시간 로그 기록.

## 채점·집계
- v1과 동일: 규칙 (i) 동점=오답, 규칙 (ii) 동점=class 0 (동점 = margin_after == 0). 셀 = (corruption, seed), 정확도 %.
- 새 분석 전 확인: 확장 스크립트가 v1 salvage_summary.json의 기존 숫자(방법별 정확도, v1 비교쌍)를 그대로 재현해야 한다. 재현 안 되면 멈춘다.
- 주 단위: corruption 15개 (seed 평균 후 paired 차이, SE = SD/√15, 95% CI = 평균 ± t(0.975, 14) × SE). 보조: 45셀 (t df=44).

## 비교 A (판정): SOP-Cap 0.20 − Fixed M=6 (실측)
- SUPERIOR: CI 하한 > 0 / NON-INFERIOR: CI 하한 ≥ −0.5pp / FAIL: CI 하한 < −0.5pp.
- 규칙 (i)/(ii) 각각 판정, 다르면 "규칙 의존".
- 함께 적을 것: Fixed M=6 NormSOP = 6/32 = 0.1875로 SOP-Cap 0.20의 NormSOP(0.1979)보다 약간 낮다.

## 비교 B (판정): SOP-Cap 0.20 − random
- CI 하한 > 0 → "entropy 배정 효과 있음", 그 외 → "효과 확인 안 됨".
- 규칙 (i)/(ii) 각각 판정, 다르면 "규칙 의존". random의 NormSOP·평균 M·M=0 비율도 보고.

## Pareto 곡선 (보고)
- Fixed M=2/4/6/8 실측 4점 (NormSOP = M/32, 정확도)을 규칙별로 만든다.
- x* = SOP-Cap 0.20 NormSOP 45-run 평균. 보간: M=4–6, 6–8 구간 선형 (x*가 0.1875–0.25이면 M=6–8 구간).
- 위치: SOP-Cap 정확도 − 곡선값(x*)의 15-corruption 평균이 > 0이면 "곡선 위", < 0이면 "곡선 아래". 95% CI를 같이 적는다(판정 규칙은 적용하지 않음).

## 사후 분석 (판정 아님, 사후임을 표시)
- 비교 A·B와 곡선 차이의 family별(Noise/Blur/Weather/Digital), corruption별 표.
- contrast 제외 민감도: 14개 corruption(t df=13)으로 비교 A·B 재계산.
- 4-corruption 기존 M=6 run(small sweep)과 새 run의 같은 seed 결과 일치 여부.
