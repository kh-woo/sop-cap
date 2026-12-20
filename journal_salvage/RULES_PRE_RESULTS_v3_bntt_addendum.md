# v3 3단계(BNTT) addendum: 코드 세부와 실행 전 확인

기록: 2026-11-17, BNTT GPU 실행 전. RULES_PRE_RESULTS_v3.md(sha256 ffb2af7d…)의 3단계 판정 규칙은 그대로이며, 이 파일은 코드·실행 세부만 정한다. sha256은 RULES_PRE_RESULTS_v3_bntt_addendum.sha256.

## 확인한 사실 (코드)
- AAAI BNTT runner `SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py`(sha256 df25c8b1…, 수정 없음)는 `set_seed`(:357)를 정의만 하고 호출하지 않는다. `--seed`는 출력 라벨일 뿐이다. AugMix(`adaptation/aug_mix32.py:9`)는 import 시 np.random.seed(2024).
- Fixed M 방법이 없다(M은 controller의 {0,8,16,32}, SPACE는 32 고정 :1072).
- pre-adaptation 값(pred/entropy/margin_before)과 No Adapt 예측은 SOP proxy 행(`sop_proxy_rows/<c>_sop_proxy.csv`)에서 읽는다(:990-1048, :1155). 즉 SOP-Cap의 게이트 entropy도 proxy 행 값이다.
- 기존 BNTT 결과는 seed 0만, Windows 실행.

## 실행 방식
- 드라이버 `runs_v3/code/run_bntt_v3.py`: 원본 모듈을 import만 하고 (1) job마다 random/numpy/torch/cuda seed = seed, cudnn.deterministic=True, benchmark=False,
  (2) Fixed M=4/6/8 = run_space_job(:1051-1125)에서 32를 M으로 바꾼 함수, (3) 한 프로세스에 한 (corruption, seed, 방법)만 추가한다. 나머지는 원본 함수 그대로
  (No Adapt = ensure_no_adapt_outputs, SPACE = run_space_job, SOP-Cap 0.20 = run_online_job).
- 설정: phase11b 기본값·기록된 명령과 같음(T=25, leak 0.95, lr 0.5, augment-strength 1, adaptation-mode train, warmup 64샘플·고정 임계값 0.5807/1.2338/1.8427, warmup-mode fixed).
- SOP proxy 행: `SPACE/cifar10/bntt/experiment_logs/phase11b_bntt_15corruption_sev5_1k_trainmode_sopcap/sop_proxy_rows/`를 모든 seed에 사용(v3 규칙 3.1).
  결과적으로 No Adapt와 모든 방법의 pre-adaptation 값·SOP-Cap 게이트 entropy는 seed 0/1/2에서 같다. seed는 adaptation의 AugMix·Poisson과 적응 후 평가의 Poisson에만 영향을 준다.
  No Adapt는 GPU 연산 없이 proxy 행에서 만들어지므로 seed별 차이가 없다(보고서에 명시).
- 출력: `journal_salvage/runs_v3/bntt/seed{s}/{runs,sample_logs}/`. job은 `gpu_slots/gpu_slot_run.sh`로 실행.
- 방법 5개(GPU): SPACE, Fixed M=4/6/8, SOP-Cap 0.20 × 15 × 3 = 225 run. No Adapt 45 run(CPU 수준).

## 실행 전 확인 (gaussian_noise, 첫 200샘플; `runs_v3/bntt/checks/`)
1. Fixed M 함수: `fixed_m32_check`(seed 0)와 `repo_style_space`(seed 0)가 method·method_display·warmup_policy·시간 열을 뺀 모든 열에서 200행 모두 같아야 한다.
2. 결정성: SOP-Cap 0.20 seed 0을 두 번 실행해 시간 열을 뺀 모든 열이 같아야 한다.
3. seed 효과: SOP-Cap 0.20 seed 1이 seed 0과 pred_after 또는 entropy_after에서 1행 이상 달라야 한다.
1·2가 실패하면 3단계를 멈추고 보고한다. 3이 실패하면(seed가 효과 없음) 멈추고 보고한다.

## 보고에 추가할 것 (판정 아님)
- 동점(margin_after == 0) 수를 방법별로 보고.
- 이번 seed 0 결과와 AAAI phase11b seed 0(Windows, seed 미설정) 결과의 방법별 정확도 비교(사후, 참고).
