# 결과 확인 전 확정한 규칙 (journal_salvage)

기록 시각: 2026-11-16 (아래 analyze_salvage.py 실행 전). 이 파일의 sha256은 RULES_PRE_RESULTS.sha256에 기록.

## 사전 노출 공개
규칙 확정 전에 이미 본 숫자: full15_report.md의 SOP-Cap 0.20 − Fixed M=8 = −0.11 ± 0.17 (45셀, 원래 로그 채점, 19승/25패/1무),
NormSOP 0.1979, 동점 비율(Fixed M=2/4/8, SOP-Cap: 0.66/1.73/2.25/2.47%), 동점이 전부 완전 무출력(entropy=ln10)이라는 것,
SPACE seed 간 예측 불일치 7–25%(3개 corruption), seed 간 SOP proxy 동일, SOP-Cap 45,000행 spent ≤ allowed.
보간값 기준 비교, 15-corruption 단위 CI, 재채점 결과는 이 규칙 기록 전에 계산하지 않았다.

## 데이터
SPACE/cifar10/r11/experiment_logs/full15_budget_overadaptation_1k_seed012/seed{0,1,2}/sample_logs/,
15 corruption × seed 0/1/2 × 1,000 샘플. 방법: No Adapt(같은 seed fixed_m8 로그의 correct_before/pred_before), Fixed M=2/4/8,
SOP-Cap 0.20(rank_ensemble_sop_cap_0p20), SPACE(repo_style_space).

## 채점 규칙
- 동점 정의(runner 로그): margin_after == 0 (No Adapt는 margin_before == 0).
- 규칙 (i): 동점 = 오답.
- 규칙 (ii): 동점 = class 0 (모든 동점이 10개 클래스 완전 동점이므로 "가장 낮은 index" = class 0).
- SPACE: 로그에 logit/margin 없음. 기록된 pred_after는 argmax(첫 최대 index)이므로 규칙 (ii)로 간주. 규칙 (i)은 "재실행 없이는 계산 불가".
- 참고로 원래 로그 채점(runner topk, SPACE argmax)도 같이 보고.

## 집계
- 셀 정확도(%) = 1,000 샘플 평균 × 100, 셀 = (corruption, seed).
- NormSOP(run) = Σ final_cost / Σ (32 × sop_proxy_total). 방법 NormSOP = 45 run 평균.
- 평균 M = final_M 평균, M=0 비율 = final_M == 0 비율.
- seed 간 SD = seed별 15-corruption 평균 정확도 3개의 SD(ddof=1).

## 4단계 판정 규칙
- x* = SOP-Cap 0.20의 방법 NormSOP(45 run 평균). Fixed M 점 (M/32, 정확도), M=2/4/8을 구간 선형 보간해 x*에서의 정확도를 셀마다 계산
  (같은 x* 가중치를 모든 셀에 적용, 채점 규칙별 정확도 사용). M=6 실측이 없으므로 근사임.
- 주 기준: corruption 15개 단위. d_c = (SOP-Cap의 seed 평균) − (비교 대상의 seed 평균); 평균, SE = SD(ddof=1)/√15, 95% CI = 평균 ± t(0.975, df=14) × SE.
- 판정 (위에서부터 먼저 해당하는 것):
  - SUPERIOR: CI 하한 > 0
  - NON-INFERIOR: CI 하한 ≥ −0.5pp
  - FAIL: CI 하한 < −0.5pp
- 주 판정 비교 대상 = 보간값. 실제 Fixed M=8 비교도 같은 규칙으로 계산해 함께 보고.
- 채점 규칙 (i)/(ii) 각각 판정. 두 규칙에서 판정이 다르면 "규칙 의존"으로 표시.
- 보조: 45셀 단위(df=44) 같은 계산, 판정 규칙 동일하게 적용해 보고하되 주 판정은 15-corruption 단위.
