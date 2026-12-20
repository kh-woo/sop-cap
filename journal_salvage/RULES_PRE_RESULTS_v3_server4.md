# 사전 규칙 v3 추가분: 4번 서버(RTX 3090) 이전과 새 비교 (BNTT 나머지, SOP-Cap 3090 기준, D-3, B-16, D-1)

작성: 2026-11-18 (UTC), 결과를 보기 전.
- 이 파일은 `RULES_PRE_RESULTS_v3.md`(sha256 `ffb2af7d…`)와 `RULES_PRE_RESULTS_v3_bntt_addendum.md`(sha256 `a8f99dd1…`)를 고치지 않는다. 이 둘에 덧붙인다.
- 이 파일에 따로 적지 않은 정의는 v3 공통 규칙을 그대로 쓴다. 해당하는 정의는 채점 규칙 (i)/(ii)/원래 로그, NormSOP(run별 Σ final_cost / Σ 32·proxy의 run 평균), 15-corruption 단위(seed 평균 후 짝, t df=14)와 셀 단위, 판정 범주(SUPERIOR: CI 하한 > 0, NON-INFERIOR: 하한 ≥ −0.5, FAIL), family·contrast 제외 사후 분석이다.

## 0. 이번 변경의 근거 (사용자 지시, 2026-11-18)

- **서버 이전**: 세션이 bcml-server2에서 bcml-server4로 옮겨졌다. 이후 GPU job은 모두 bcml-server4의 RTX 3090 한 장에서만 실행한다.
  - GPU: NVIDIA GeForce RTX 3090, UUID `GPU-a931ccec-29a5-df86-d52b-1a8725a069d5`.
- **4090 결과 처리**: 4090 결과는 그대로 쓴다. 새 비교는 3090 안에서만 한다.
- **BNTT 중단 상태**: 4090에서 270 job 중 229개가 끝난 상태에서 사용자 지시로 멈췄다(`runs_v3/RESUME.md`). 실행 중이던 4개는 종료했고 미완료로 표시했다.
- **실행 전 관찰** (규칙 작성 전에 본 것, 결과 판정과 무관):
  - 3090에서 fixed_m8 gaussian_noise seed 0을 100샘플만 속도 시험했다.
  - 4090 F15 로그와 비교하면 `entropy_before`가 100행 모두 달랐고 `pred_after`는 98/100행이 같았다.
  - 즉 같은 seed라도 GPU가 바뀌면 Poisson 난수 흐름이 달라 행 단위로 일치하지 않는다.
  - 이 시험 출력은 scratchpad에만 있고 어떤 분석에도 쓰지 않는다.

## 1. 공통

- **GPU와 실행 경로**
  - GPU는 위 3090 하나만 쓴다(`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<UUID>`).
  - 모든 job은 `journal_salvage/gpu_slots_3090/gpu_slot_run.sh`로 띄운다. 슬롯은 4개다.
  - job 시작 전에 free 메모리가 6,144 MiB 이상일 때까지 기다리고, 대기 시간을 `gpu_slots_3090/events.log`와 job별 `device.json`에 남긴다.
  - job 스크립트는 장치 UUID가 `a931ccec`로 시작하지 않으면 실행을 거부한다.
- **환경**: Python `/data/envs/conda/woo/envs/snn/bin/python`(4090 실행과 같은 NFS 경로의 같은 환경)을 쓴다. 버전은 Python 3.10.18, torch 2.8.0+cu128, numpy 2.2.5, 드라이버 580.126.16.
- **GPU 표시와 비교 제한**
  - 모든 결과 표에 GPU 이름을 붙인다.
  - 4090 run과 3090 run을 한 비교 안에서 섞지 않는다.
  - 예외는 아래에서 "GPU 간 차이" 또는 "GPU 혼합(보조)"으로 이름 붙인 비교뿐이다.
- **ResNet11 실행 설정**: F15와 같은 인자를 쓴다(severity 5, 1,000샘플, 원래 순서, warmup 64, T=30, lr 0.1, phase10b seed-0 proxy 표).
- **runner**: `runs_v3/code/run_online_q50_refinement_v3s4.py`(v3 runner 복사본, 차이는 `runs_v3/code/runner_v3s4.diff`). 바뀐 것은 다음 두 가지뿐이다.
  - (1) D-3 방법 `rank_ensemble_view_cap_0p20`을 추가했다.
  - (2) SOP 표가 주어지면 cap이 없는 방법도 `final_cost = final_M × proxy`를 기록한다. 결정에는 영향이 없다.
- **t값**: df=37 → 2.026192463(scipy). 나머지는 v3와 같다.

## 2. 실행 전 확인 (실패하면 해당 항목만 멈춤)

- **S1 (ResNet11 runner 동일성·3090 결정성)**
  - 3090에서 v3 runner와 v3s4 runner로 `rank_ensemble_sop_cap_0p20` gaussian_noise seed 0 첫 200샘플을 각각 돌린다.
  - 시간 열 3개를 뺀 모든 열이 행 단위로 같아야 한다.
  - 실패하면 3090 ResNet11 항목(4장–7장) 전부를 멈춘다.
- **S2 (BNTT 3090 결정성)**
  - 3090에서 BNTT `rank_ensemble_sop_cap_0p20` gaussian_noise seed 0 200샘플을 두 번 돌린다.
  - 시간 열을 뺀 모든 열이 같아야 한다.
  - 실패하면 3장의 3090 부분(GPU 간 차이, GPU 혼합)을 멈춘다. 4090만으로 하는 주 분석은 그대로 한다.
- **S3 (view cap 동작)**
  - 3090에서 `rank_ensemble_view_cap_0p20` gaussian_noise seed 0 200샘플을 돌린다.
  - 모든 행에서 다음이 성립해야 한다.
    - final_M ∈ {0, 8, 16, 32}.
    - 누적 view 지출(cumulative_spent_sop_after, view 단위) ≤ 0.20 × 32 × (지금까지 샘플 수) + 1e-6.
    - final_cost = final_M × sop_proxy_total.
  - 실패하면 D-3을 멈춘다.
- 확인 실행의 출력은 `runs_v3/s4_3090/checks/`에 둔다. 결과는 판정에 쓰지 않는다.

## 3. BNTT (SNN-VGG9) — 리뷰 R5, v3 규칙 3장의 변경

### 3.1 주 분석 (4090 결과만)

- **분석 대상 셀**: (corruption, seed) 셀 중 6개 방법(No Adapt, SPACE, Fixed M=4/6/8, SOP-Cap 0.20)이 **모두 4090에서 끝난 셀만** 쓴다.
  - 해당 셀은 38개다. seed 0 15개, seed 1 15개, seed 2 8개(gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow).
  - 빠진 셀은 7개다. seed 2의 frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression.
  - seed 2 frost는 SPACE만 4090에서 끝났지만 셀이 완전하지 않으므로 뺀다.
- **15-corruption 단위**
  - corruption마다 있는 seed만 평균한다. 8개 corruption은 3 seed, 7개는 2 seed다.
  - 짝 차이는 t df=14로 계산한다.
  - 이 단위로 v3 규칙 3.2의 판정(A_BNTT = SOP-Cap 0.20 − Fixed M=6, 규칙 (i)/(ii))을 내리고, 이것을 **주 판정**으로 한다.
- **셀 단위**: 38셀, t df=37, 보조.
- **곡선 분석**: x*_BNTT, 곡선 위치, 보조 비교, family·contrast 제외 분석은 v3 규칙 3.2와 같고, 이 38셀 위에서 계산한다.
- 보고서에는 셀 수(38)와 빠진 셀 목록을 적는다.

### 3.2 3090 실행

- **남은 job**: `runs_v3/bntt/jobs_remaining.txt`의 41개 job을 3090에서 실행한다.
- **frost SPACE 재실행**: seed 2 frost `repo_style_space`(4090에서 끝남)도 3090에서 한 번 더 돌린다.
  - 이유는 GPU 혼합 분석에서 빠진 7셀을 모두 같은 GPU(3090) 결과로 채우기 위해서다.
- **GPU 간 차이 측정용 재실행**: 4090에서 끝난 job 3개를 3090에서 다시 돌린다. 대상은 seed 0 gaussian_noise의 `rank_ensemble_sop_cap_0p20`, `fixed_m6`, `repo_style_space`다.
- **합계**: 3090 BNTT job은 45개다(41 + 1 + 3).
- 출력은 `runs_v3/s4_3090/bntt/seed<s>/`에 둔다. 4090 출력(`runs_v3/bntt/`)은 건드리지 않는다.

### 3.3 GPU 간 차이 (기술 통계, 판정 없음)

- **비교 쌍**: 같은 job(같은 seed·corruption·방법)의 4090 run과 3090 run. 대상은 3.2의 3개와 seed 2 frost SPACE를 합친 4쌍이다.
- **쌍마다 보고하는 값**
  - 정확도 차이(3090 − 4090, 규칙 (i)/(ii)/원래 로그).
  - pred_after가 같은 행 비율.
  - final_M이 같은 행 비율.
  - entropy_after 평균 절대 차이.
  - NormSOP 차이.

### 3.4 GPU 혼합 분석 (보조, "GPU 혼합"으로 표시)

- **분석 대상**: 45셀. 4090 38셀에 빠진 7셀을 더한다. 7셀은 6개 방법 모두 3090 run을 쓴다.
- **계산**: 3.1과 같은 통계(15-corruption 단위 df=14, 셀 단위 df=44)를 낸다.
- 판정 범주는 "참고"로만 적고 주 판정으로 쓰지 않는다.

## 4. SOP-Cap 0.20 3090 기준 (재현성 근거)

- **실행**: 3090에서 `rank_ensemble_sop_cap_0p20`을 15 corruption × seed 0/1/2로 돌린다(45 run, 원래 warm-up threshold).
- **Fixed M=6 3090 재실행은 하지 않는다**: D-3(아래 5장)은 OPEN_ITEMS D-3의 정의대로 SOP-Cap 0.20과만 비교하기 때문이다.
- **보고** (기술 통계, 판정 없음): 3090 − 4090(F15).
  - 15-corruption 단위(df=14)와 45셀 단위(df=44)의 평균 ± SE, 95% CI, 승/패/무(규칙 (i)/(ii)/원래 로그).
  - 각 GPU의 NormSOP.
  - 행 단위 일치율(final_M, pred_after).
  - 4090 F15 seed 간 차이(seed 0/1/2 쌍별 15-corruption 평균 차이)를 크기 비교 참고로 같이 적는다.

## 5. D-3: view 단위 cap 대조 (리뷰 N2)

- **방법**: `rank_ensemble_view_cap_0p20`.
  - SOP-Cap 0.20과 같은 rank ensemble·warm-up·후보 M {0, 8, 16, 32}·내림차순 선택을 쓴다.
  - 다른 점은 비용이다. 비용은 C_t = M_t(view 수)이고, 누적 허용량은 0.20 × 32 × t view다.
- **실행**: 3090, 15 corruption × seed 0/1/2 (45 run).
- **판정 비교**: SOP-Cap 0.20(3090) − view cap 0.20(3090), 규칙 (i)/(ii). v3와 같은 범주(SUPERIOR / NON-INFERIOR −0.5 / FAIL)를 쓴다.
- **비용 보고**
  - 두 방법의 NormSOP(SOP 단위)와 평균 M, M 분포를 보고한다.
  - |NormSOP_view − NormSOP_SOP-Cap(3090)| > 0.01이면 "비용 불일치"로 표시한다.
- **보조**: family, contrast 제외(df=13), corruption별 표.

## 6. B-16: Online Q50(cap 없음)과 SOP-Cap 0.30 (리뷰 A1)

- **방법**: `online_q50_rank_ensemble`(cap 없음, AAAI 10k 실험의 "Online Q50"과 같은 방법 이름)과 `rank_ensemble_sop_cap_0p30`.
- **실행**: 3090, 15 corruption × seed 0/1/2 (90 run).
- **보고** (기술 통계, 판정 없음)
  - 방법별로 정확도 (i)/(ii)/원래 로그, NormSOP, 평균 M, M 분포를 보고한다.
  - 짝 차이(15-corruption 단위 df=14, 45셀 df=44)는 다음 세 쌍이다. 모두 3090이다.
    - Q50 − SOP-Cap 0.20
    - SOP-Cap 0.30 − SOP-Cap 0.20
    - SOP-Cap 0.30 − Q50
  - v3 범주는 "규칙을 적용했을 때의 범주(참고)"로만 적는다.

## 7. D-1: warm-up threshold 민감도 (리뷰 N4, M6)

- **threshold 유도**: `runs_v3/code/derive_d1_thresholds.py`(3090, 1회). 원래 유도와 같은 절차를 따른다.
  - 출처마다 첫 1,000장에 대해 runner의 적응 전 forward(`forward_output_stats`, T=30, `set_seed(0)` 후 순서대로)로 entropy를 구한다.
  - Q50_balanced 구간을 나눈다(entropy·index 순 정렬, 500/250/150/100개).
  - 출처별 q50_tau0/1/2 = M=0/8/16 구간의 최댓값 entropy.
  - 집합의 τ_k는 출처별 값의 75번째 백분위수(numpy 선형)다. 세 값이 단조 증가하지 않으면 `run_phase3_fixed_adaptive_budget_1k.py`의 대체 규칙(중앙값 + 0.25 × (최대 − 최소))을 쓴다.
- **출처 집합**
  - (orig) shot_noise, motion_blur, fog (sev 5): 원래 출처다. 원래 값(0.5807385772, 1.2338459194, 1.8426620960)과의 차이를 보고만 하고 멈춤 조건으로 쓰지 않는다.
  - (a) 평가에 쓰지 않은 CIFAR-10-C 4개: gaussian_blur, saturate, spatter, speckle_noise (sev 5).
  - (b) clean CIFAR-10 test (`/home/woo/datasets/cifar10/cifar-10-batches-py/test_batch`) 첫 1,000장. 출처가 하나라 75번째 백분위수는 그 값 자체다.
- **실행**: 3090에서 `rank_ensemble_sop_cap_0p20`을 τ_a와 τ_b 각각으로 15 corruption × seed 0/1/2 돌린다(90 run). 나머지 인자는 4장과 같다.
- **보고** (기술 통계, 판정 없음)
  - (τ_x run) − (4장 3090 SOP-Cap 0.20 기준), 규칙 (i)/(ii)/원래 로그. 15-corruption 단위 df=14, 45셀 df=44.
  - NormSOP 차이.
  - run마다 처음 64샘플 중 final_M이 기준과 다른 행 수, 전체 1,000샘플 중 final_M이 다른 행 수.
  - v3 범주는 "참고"로만 적는다.

## 8. 순서와 보고

- **실행 순서**: S1–S3 확인 → D-1 threshold 유도 → BNTT 45 job → SOP-Cap 3090 기준 45 → D-3 45 → B-16 90 → D-1 90.
- **항목별 마무리**: 각 항목의 run이 끝나면 분석 → `SALVAGE_REPORT_v3.md`에 누적 → 독립 검증 에이전트 재계산 순서로 진행한다.
- 서버·GPU 변경과 이유는 `runs_v3/DEVIATIONS.md`에 기록한다.
- 방향 추천은 하지 않는다.
