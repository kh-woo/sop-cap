# 결과 확인 전 확정한 규칙 v3 (기준선 3개: 이진 게이트, view별 실측 SOP, BNTT)

기록: 2026-11-17, v3 GPU 실행 전. sha256은 RULES_PRE_RESULTS_v3.sha256에 기록. v1·v2 규칙은 그대로 유효하며 이 파일은 v3 비교만 정한다.
BNTT(3단계)의 코드 세부(시드 처리, Fixed M 추가, 재현 확인)는 BNTT 실행 전에 `RULES_PRE_RESULTS_v3_bntt_addendum.md`로 따로 저장하고 sha256을 기록한다. 이 파일의 3단계 판정 규칙은 addendum이 바꿀 수 없다.

## 사전 노출 공개
- v1·v2 보고서의 모든 숫자를 이미 봤다(ResNet11: Fixed M=2/4/6/8, SOP-Cap 0.20, random, SPACE, No Adapt).
- 게이트 설계(1단계)를 위해 F15 SOP-Cap 0.20 로그 45개의 `entropy_before`와 `sop_proxy_total`만으로 게이트의 NormSOP를 CPU에서 모의 계산했다. 정확도·pred 열은 쓰지 않았다(아래 1.2).
- BNTT: AAAI 논문의 BNTT 결과(phase11b, seed 0, Windows)가 존재한다. 이번 세션에서는 그 정확도 숫자를 열어보지 않았고, 파일 위치·열 이름·실행 시간만 확인했다.

## 공통
- GPU: bcml-server2 RTX 4090, UUID GPU-28a7fc64-6530-071f-1576-13104cb9be90. 모든 job은 `journal_salvage/gpu_slots/gpu_slot_run.sh`로 실행(다른 세션과 합쳐 동시 4개 이하, `GPU_SHARING.md`). run별 device.json에 UUID·대기 시간 기록.
- 출력: `journal_salvage/runs_v3/` 아래만. 기존 파일 수정 없음(runner는 복사본에 최소 추가).
- 채점: v1·v2와 동일. 규칙 (i) 동점=오답, 규칙 (ii) 동점=class 0 (동점 = margin_after == 0). 셀 = (corruption, seed), 정확도 %.
- 주 단위: corruption 15개(seed 평균 후 paired 차이, SE = SD/√15, 95% CI = 평균 ± t(0.975,14)·SE). 보조: 45셀(t df=44).
- 판정 범주(비교 X − Y): SUPERIOR = CI 하한 > 0 / NON-INFERIOR = CI 하한 ≥ −0.5pp / FAIL = CI 하한 < −0.5pp. 규칙 (i)/(ii) 각각 판정, 다르면 "규칙 의존".
- NormSOP(run) = Σ final_cost / Σ (32 × sop_proxy_total), 방법 NormSOP = 45 run 평균(v1 규칙과 같음).
- 사후 분석(판정 아님, 사후 표시): family별, corruption별, contrast 제외(14개, t df=13).
- 각 단계가 끝나면 `SALVAGE_REPORT_v3.md`에 누적하고 검증 에이전트가 원본 로그로 독립 재계산한다.

## 1단계: EATA식 이진 게이트 기준선 (ResNet11)

### 1.1 방법
- adapt/skip만 결정하고 adapt하면 M=8 고정(SOP cap 없음). 두 변형:
  - (a) `gate_low_entropy_m8`: online entropy rank ≤ q_low이면 adapt (저-entropy 샘플만, EATA 방식).
  - (b) `gate_high_entropy_m8`: online entropy rank > 1 − q_high이면 adapt (고-entropy 샘플만).
- online entropy rank = SOP-Cap과 같은 rank ensemble(128/256/누적 buffer의 percentile rank 평균, 현재 샘플은 buffer에 넣기 전 비교). buffer 값이 64개 미만인 warmup 구간에서는 누적 buffer의 percentile rank(이 구간에서는 세 buffer가 같아 ensemble과 같다), 첫 샘플은 rank 0.5. 미래 샘플 사용 없음.
- 조합 선택: M=8 (M=16 아님). 구현 난이도는 같다. 고른 이유: q = 0.198×32/M로 둔 모의 NormSOP가 M=8에서 x*에 더 가까웠다
  (M=8: low 0.1979, high 0.1913 / M=16: low 0.2133, high 0.1876; F15 SOP-Cap 로그 45개의 entropy_before·proxy로 계산).
  M=16 조합은 이번에 실행하지 않는다.
- q 값: q_low = 0.7917 (= 0.198×32/8; 모의 NormSOP 0.19794). q_high = 0.8172 (모의 NormSOP가 x* = 0.19792가 되도록 이분법으로 맞춤; 0.7917이면 0.1913).
  고-entropy 샘플의 proxy SOP가 평균보다 작아 같은 비율이면 NormSOP가 낮아지기 때문이다. 이 모의는 정확도를 쓰지 않았다.
- runner: `run_online_q50_refinement_repo_style_debug.py`의 복사본 `runs_v3/code/run_online_q50_refinement_v3.py`에 위 두 방법만 추가(차이 `runs_v3/code/runner_v3.diff`). 원본 파일(sha256 99b6ff28…, 수정 시각 2026-10-02 05:23 UTC)은 건드리지 않는다.
- 인자: F15·v2와 같음(--severity 5 --num-samples 1000 --stream-order original --warmup-min-samples 64 --warmup-thresholds 0.5807385772,1.2338459194,1.8426620960 --sop-log-csv phase10b_sop_proxy_sample_log.csv). 15 corruption × seed 0/1/2 × 2 변형 = 90 run.

### 1.2 실행 전 재현 확인 (통과해야 실행)
- 복사본 runner로 `fixed_m8`과 `rank_ensemble_sop_cap_0p20`을 gaussian_noise, seed 0, 1,000샘플로 실행하고 F15 같은 파일과 비교:
  시간 열(gate_time_sec, adapt_time_sec, total_time_sec)을 뺀 모든 열이 1,000행 모두 문자열로 같아야 한다. 하나라도 다르면 멈춘다.

### 1.3 판정
- 비교 G-low: SOP-Cap 0.20 − gate_low_entropy_m8. 비교 G-high: SOP-Cap 0.20 − gate_high_entropy_m8. 각각 공통 판정 범주, 규칙 (i)/(ii).
- 함께 보고: 각 게이트의 실제 NormSOP(45-run 평균), 평균 M, adapt 비율. 게이트 NormSOP가 x*(0.1979)와 0.01 넘게 다르면 판정 옆에 "비용 불일치"를 적는다(판정은 바꾸지 않음).
- 보조(판정 아님): gate_low − gate_high, 각 게이트 − Fixed M=6(v2), 각 게이트 − Fixed M=8(F15).

## 2단계: view별 실측 SOP와 proxy 오차 (리뷰 R4)

### 2.1 측정
- 15 corruption × 첫 100샘플(원래 순서) × seed 0. 스크립트 `runs_v3/code/measure_view_sop.py`.
- 샘플마다 AugMix view 32개를 만들어 runner의 adaptation forward와 같은 `net_forward(model, views, T=30, phase="train")`로 체크포인트 모델(적응 전)에 통과시키고,
  LIF 10개 층의 출력 non-zero 수 × fanout(phase8 `build_layer_proxy_weights`, 논문 Eq. (7))을 view별로 합한다. backward·optimizer step은 하지 않는다.
- 같은 샘플의 원본 이미지도 phase8 방식(T step마다 새 Poisson)으로 다시 측정한다(proxy 재측정 확인용).
- M=8 기준 = view 0–7. view 8–31은 비용 순서 분석(2.3)에만 쓴다.

### 2.2 보고 (판정 없음, 기술 통계)
- r_M8(샘플) = Σ_{k<8} SOP_view_k / (8 × proxy). r_view(view) = SOP_view / proxy. r_orig = 원본 재측정 SOP / proxy.
- 각각 평균, 중앙값, SD, p5, p25, p75, p95, 그리고 pooled 비율(Σ 실측 / Σ proxy). 전체(1,500샘플 / view 12,000개)와 corruption별.
- backward 비용은 측정하지 않는다. forward 대비 backward 연산 비율은 문헌·코드 근거로 추정하고 근거를 적는다.

### 2.3 상대 비용 순서
- 대상: SOP-Cap 0.20(F15 seed 0), Fixed M=6(v2 seed 0), random(v2 seed 0). 같은 1,500샘플(각 corruption 첫 100개)에서 로그의 final_M(s)를 쓴다.
- proxy 비용 P_X = Σ_s M_X(s)·proxy(s) / Σ_s 32·proxy(s). 실측 비용 Q_X = Σ_s Σ_{k<M_X(s)} SOP_view(s,k) / Σ_s Σ_{k<32} SOP_view(s,k).
- 세 방법의 크기 순서가 P와 Q에서 같으면 "순서 유지", 다르면 "순서 바뀜". 전체(1,500샘플)가 주 결과, corruption별(100샘플)은 유지된 corruption 수로 보고.
- 한계로 명시: 측정한 view는 새로 만든 AugMix view이며 해당 run에서 실제 쓰인 view와 같지 않다. 첫 100샘플은 SOP-Cap warmup(64샘플)을 포함한다.

## 3단계: BNTT에서 Fixed M 비교 (리뷰 R5)

### 3.1 설정
- AAAI 논문 BNTT 설정: SNN-VGG9 BNTT, 체크포인트 `SPACE/cifar10/bntt/modelsave/cifar10vgg9_timestep25_lr0.3_epoch100_leak0.95_bestmodel.pth.tar`, T=25, leak 0.95, lr 0.5, adaptation-mode train,
  augment-strength 1, einsum scale 11.0 (phase11b runner 기본값과 같음).
- 방법: No Adapt, SPACE(M=32), Fixed M=4/6/8, SOP-Cap 0.20. 15 corruption × 1,000샘플 × seed 0/1/2.
- SOP proxy: AAAI phase11b의 `sop_proxy_rows/<corruption>_sop_proxy.csv`(seed 0)를 모든 seed에 그대로 쓴다(ResNet11에서 phase10b seed 0 proxy를 모든 seed에 쓴 것과 같은 방식).

### 3.2 판정 (ResNet11 v2와 같은 규칙)
- 비교 A_BNTT: SOP-Cap 0.20 − Fixed M=6 (실측). 공통 판정 범주, 규칙 (i)/(ii). Fixed M=6 NormSOP = 0.1875와 SOP-Cap NormSOP를 함께 적는다.
- Pareto 곡선: Fixed M=4/6/8 실측 3점(NormSOP = M/32). x*_BNTT = BNTT SOP-Cap 0.20 NormSOP 45-run 평균. x*가 [0.125, 0.25] 안이면 x*를 포함한 구간(M=4–6 또는 6–8)에서 셀별 선형 보간,
  위치 = SOP-Cap − 곡선값의 15단위 평균 부호("곡선 위"/"곡선 아래"), 95% CI 함께(판정 규칙 적용 안 함). 범위 밖이면 "곡선 범위 밖"으로 적고 위치를 정하지 않는다.
- 보조(판정 아님): SOP-Cap − Fixed M=8, SOP-Cap − Fixed M=4, SOP-Cap − SPACE, Fixed M=6 − No Adapt, SPACE − No Adapt. SPACE 로그에 margin이 없으면 규칙 (i)은 "계산 불가".
- 사후: family별, corruption별, contrast 제외.
