# 사전 등록 v5 (저널 방법 논문, H1/H2/H3)

작성: 2026-11-23 (UTC). sha256은 `ledger.jsonl`(`RULES_HASH`)과 `RULES_PRE_RESULTS_v5_journal.sha256`에 기록한다. Phase 3 실행은 이 해시 기록 뒤에만 시작한다. 이 파일은 결과를 본 뒤 고치지 않는다(설계 변경이 필요한 버그는 멈춤 조건).

## 0. 사전 노출 공개

- v1–v4(journal_salvage) 보고서의 숫자를 이미 봤다. 이 문서가 인용하는 것과 출처:
  - BNTT SOP-Cap 0.20 − Fixed M=6(RTX 4090, 38셀, rule (i)/(ii) 같음) +0.866 [−0.258, +1.989] — `journal_salvage/SALVAGE_REPORT_v3.md` 242–243행. GPU 혼합 45셀(보조) +0.982 [−0.165, +2.129] — 같은 파일 370–371행.
  - ResNet11 SOP-Cap 0.20 − Fixed M=6(RTX 4090, 15 corruption 단위): rule (i) +0.098 [−0.504, +0.700] FAIL, rule (ii) +0.111 [−0.477, +0.699] NON-INFERIOR — `journal_salvage/SALVAGE_REPORT_v2.md` 90–91행.
  - server4 RTX 3090 SOP-Cap 0.20, 45셀 평균: rule (i) 67.99 / rule (ii) 68.14 — `journal_salvage/SALVAGE_REPORT_v3.md` 416행.
  - 따라서 H1의 ρ=6/32·8/32 부근, H2의 Fixed M=2–8 정확도, H3은 비슷한 설정의 과거 결과를 본 상태에서 등록한다. 특히 H3의 SOP-Cap − M6는 과거 결과의 방향을 안다.
- 파일 이름 검색(2026-11-23, `SPACE/cifar10/r11/experiment_logs`와 `journal_salvage`의 `sample_logs/*.csv` 파일 이름; 내용 검색 아님) 기준 cap ρ < 0.20, g_ρ, random gate run은 보이지 않았다. 게이트 중 q=0.7917/0.8172의 `gate_low/high_entropy_m8`은 v3에서 실행했다(`RULES_PRE_RESULTS_v3.md` 31행, 45 run씩). `v4_dev`에는 로그를 이용한 오프라인 모의 계산이 있다.
- **과거 Fixed M=12**: 4개 corruption(shot_noise, motion_blur, fog, contrast) × seed 0–2를 RTX 4090(bcml-server2)에서 실행했고 그 결과를 본 적이 있다(`SPACE/cifar10/r11/experiment_logs/tier_level_followup_subset1k_seed012/tier_followup_report.md` 3행·8행·29행, run JSON의 device). 이번 v5의 Fixed M=12는 3090 Ti에서 15 corruption × 3 seed로 새로 실행하며 과거 결과는 쓰지 않는다.
- 이번 작업에서 해시 전에 본 정확도는 SPACE 동등성 점검(3절, `phase1/space_check.json`)의 값뿐이다. SOP-Cap·g_ρ·게이트·random gate·Fixed M(M=32 제외)의 정확도는 이번 3090 Ti run에서 계산하거나 보지 않았다. 다만 3090 Ti와 server4 3090이 확인한 두 stream에서 행 단위로 같으므로, 위의 server4 SOP-Cap 0.20 정확도와 같은 값이 나올 것을 사실상 안다. 동점 동작 확인용으로 원장에 없는 1초짜리 CUDA 확인(0 벡터의 argmax/topk)을 한 번 실행했다(GPU 잠금 안, 데이터·모델 없음).

### 0.1 시험 run의 취급

- 해시 전 시험 run은 전부 `journal_v5/phase1/`(Phase 0 재현성 run은 `journal_v5/phase0/`)에만 있고 **본 분석에 절대 포함하지 않는다.** 본 분석은 해시 뒤에 시작한 `runs/` 아래 run만 읽는다(1절의 server4 재사용 run은 예외).
- 시험에서 확인한 것은 작동뿐이다: 기존 러너와 행 단위 일치, 예산 배정, NormSOP, 모든 prefix에서 S_t ≤ B_t, 게이트 적응 비율, random allocation의 multiset 일치, 로그·타이밍 기록 누락 여부(`code/phase1_checks.py`는 정확도를 계산하지 않는다; 결과 `phase1/phase1_checks.json`). 시험 결과로 규칙의 수치(ρ, δ, 마진, 비교 대상)를 바꾸지 않았다.
- 시험 뒤 바꾼 것: (사용자 지시, 비용 기록만 근거) H2 주 비교를 wall-clock 맞춤 건너뛰기 정책으로 교체하고 f_wc를 새로 정함(5절); (수치 아님) 러너에 conv 입력 발화 수 로깅 추가(backward 환산용), Tier 2f 방법을 v2 Table 5 정의(cap 없는 single-window)로 교정(처음 구현은 cap 있는 single-window여서 틀렸다).

## 1. 실행 환경과 GPU

- ResNet11의 모든 run은 bcml-server3의 RTX 3090 Ti 한 장(UUID `GPU-a9f277ce-043a-190d-8443-56d5228fad5e`)에서만. `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<UUID>`.
- 모든 run은 `code/ledger_run.py`로 실행한다: GPU별 flock 직렬화, 시작 시 nvidia-smi로 이름·UUID 확인(다르면 무효 `INVALID_GPU`), `ledger.jsonl`에 시작/종료/상태·GPU 이름·드라이버·torch/CUDA·hostname·코드 sha256 기록.
- 환경: `/data/envs/conda/woo/envs/snn` (Python 3.10, torch 2.8.0+cu128, numpy 2.2.5, 드라이버 580.178.04; 자세한 값은 ledger).
- 러너: `code/run_v5_r11.py`. 결정 함수는 `journal_salvage/runs_v3/code/run_online_q50_refinement_v3s4.py`에서 import. Phase 1에서 확인: (i) 기존 러너와 gaussian_noise seed 0 1,000행의 M_t·예측·entropy·margin·loss·비용이 모두 같다(hook 켠 상태), (ii) 적응 뒤 재로드(기본)와 매번 재로드가 같은 행을 준다, (iii) SPACE 동일성은 3절에 쓴 대로 diff와 실행 비교로 확인한다.
- RNG: 각 run은 별도 프로세스이고 시작 때 seed로 random/numpy/torch/cuda RNG를 다시 설정한다(method 간 오염 없음). Poisson 인코딩은 torch CUDA RNG를 쓴다.
- Phase 0 재현성: 3090 Ti 자기 재현성(gaussian_noise seed 0 두 번) 일치. RTX 3090 Ti와 server4 RTX 3090의 SOP-Cap 0.20은 gaussian_noise·contrast seed 0에서 M_t·최종 예측이 1,000행 모두 같다(`phase0/phase0_compare.json`). 기존 server4 3090 run(Online Q50·SOP-Cap 0.30·view cap 각 45 run, threshold (a)/(b) seed 0 각 15 run)의 **재사용은 조건부다**: Tier 1a에서 새 러너로 돌린 SOP-Cap ρ=0.20 **45 stream이 모두** server4 3090 run(`journal_salvage/runs_v3/s4_3090/r11_sopcap020/`)과 M_t·최종 예측이 전 샘플 일치할 때만 재사용한다(`code/check_reuse45.py`, 정답 열을 읽지 않음). 하나라도 다르거나 확인이 실패하면 재사용하지 않고 이 run들(각 45 run, threshold (a)/(b)도 seed 0/1/2)을 Tier 1a 끝에 추가해 3090 Ti에서 다시 돌린다. 결정은 ledger의 `REUSE_DECISION`과 최종 보고서에 기록한다. 재사용 시 표에 GPU 이름 RTX 3090 (server4)를 붙인다. 재사용 행은 logit이 없으므로 silent는 `margin_after == 0`으로 정의하고, 동치성은 v5 run 전체에서 확인한다. 재사용하는 경우 threshold (a)/(b)는 seed 0만 있으므로 seed 0 단위 표로만 쓴다.
- 기존 4090 주 실험·v3 3090 cap 변형·server4 run은 재현성 비교(부록)용이며 새 비교에는 쓰지 않는다. 위 조건부 재사용만 예외다.
- **BNTT GPU = 같은 RTX 3090 Ti**(사용자 지시, 2026-11-23). 실행 순서는 ResNet Tier 1(a, b, c) 다음, Tier 2 전이다. 다른 GPU가 나중에 확보되면 **BNTT run을 하나라도 시작하기 전에만** `RULES_ADDENDUM_v5_bntt.md`(해시)로 옮길 수 있다. BNTT와 ResNet11은 직접 비교하지 않는다. 첫 BNTT run 전에 `code/bntt_gate.py`가 3090 Ti 자기 재현성(BNTT SOP-Cap gaussian_noise seed 0을 2회, M_t·최종 예측 전 샘플 일치)을 확인하고, 통과하지 못하면 BNTT를 시작하지 않는다(멈춤 조건). 같은 단계에서 runner-SPACE(M=32)와 기존 BNTT SPACE 러너의 gaussian_noise·contrast seed 0 rule (ii) 정확도 차이를 기록한다. 결과는 ledger의 `BNTT_GATE`에 남는다.

## 2. 데이터·채점·통계 정의

- 데이터: CIFAR-10-C severity 5, 15 corruption(gaussian_noise, shot_noise, impulse_noise, defocus_blur, glass_blur, motion_blur, zoom_blur, snow, frost, fog, brightness, contrast, elastic_transform, pixelate, jpeg_compression), 첫 1,000장(원래 순서), seed 0/1/2. SOP proxy는 phase10b의 seed-0 표(`phase10b_sop_proxy_sample_log.csv`)를 모든 seed에 쓴다.
- 채점: **rule (i)(주)**: 샘플이 정답이려면 예측이 정답이고 최종 logit이 무출력(silent)이 아니어야 한다. silent = 최종 10개 logit이 모두 0(v5 run), `margin_after == 0`(재사용 run). M=0 샘플은 적응 전 값이 최종 값이다. **rule (ii)(보조)**: silent이면 예측을 class 0으로 바꾸고 나머지는 그대로 채점. 비교 표에 원래 로그 채점(예측 == 정답, 동점 처리 없음; v5 run은 `pred_after == label`, 재사용 run은 `correct_after`)도 함께 쓴다.
- 정확도는 % 단위, (method, seed, corruption) 셀별 1,000장 평균. 주 단위는 corruption type 15개: 셀을 seed 3개로 평균한 뒤 paired 차이를 낸다. 차이는 항상 "SOP-Cap − 비교 대상"(또는 A − B로 명시). SE = SD(ddof=1)/√15, 95% CI = 평균 ± t(0.975, 14)×SE (t = 2.1448, 표준값). 보조 단위 45셀(df=44). 승/패/무는 허용오차 1e-9pp로 센다.
- 판정: **superior** = CI 하한 > 0; **non-inferior** = CI 하한 ≥ −0.5%p(superior가 아닐 때); 그 외 **not shown**.
- 비용: NormSOP(run) = Σ final_cost / Σ 32·proxy, 표에는 run 평균과 최소–최대. 평균 M, M 분포, cap이 실제로 깎은 샘플 비율(was_capped), uncapped g_ρ의 NormSOP(Σ base_M·proxy / Σ 32·proxy)를 함께 쓴다.
- 필요한 셀이 기술적 실패(3번 시도 뒤에도 실패)로 빠지면 그 비교는 "미완"으로 표시하고 판정하지 않는다. 결과를 본 뒤의 재실행은 하지 않는다. 기술적 실패만 재실행하고 ledger에 사유를 남긴다.

## 3. SPACE 확인 (Tier 1 a, runner Fixed M=32)

- 러너의 `fixed_m32`가 SPACE다: 같은 `augmix`(AugMix), `einsum` loss(자기유사 마스킹 `mask[0].fill_diagonal_(0)` 포함, 원본과 같은 함수 객체), SGD lr 0.1 momentum 0.9 weight decay 1e-4, T=30, relu surrogate(`model.py`), eval 모드 적응, 적응 후 재로드. 코드 diff(원본 `SPACE/cifar10/r11/main.py`·`run_space_repo_style_debug.py` 대 러너)는 STATUS_v5.md에 기록한다.
- 원본 스크립트(`run_space_repo_style_debug.py --mode repo_style`)와 같은 2개 corruption(gaussian_noise, contrast) × seed 0에서 rule (ii) 정확도 차이를 기록한다(비트 일치 요구 안 함). 원본은 적응 전 gate forward가 없고 cudnn.benchmark 설정이 다를 수 있다. 설정(하이퍼파라미터·loss·optimizer·augmentation·surrogate·T)이 다르면 멈춘다.
- **점검 결과(해시 전)**: 설정 diff 동일(optimizer SGD lr 0.1/mom 0.9/wd 1e-4, 32 view AugMix, einsum loss와 마스킹, T=30, eval 적응; `tta_utils.py`·`model.py`는 러너와 원본이 같은 파일을 import). 원본은 `argmax`로 예측하고 동점(무출력)에서 class 0을 주므로 원본 로그의 정확도는 rule (ii)와 같은 정의다(CUDA에서 0 벡터의 argmax = 0 확인). 러너의 `topk`는 CUDA에서 동점에 class 1을 주므로 러너 쪽은 silent 플래그로 rule (i)/(ii)를 적용한다. rule (ii) 정확도(1,000장, seed 0, 3090 Ti; 출처 `code/space_check.py` → `phase1/space_check.json`): gaussian_noise 러너 76.5% / 원본 77.0%(−0.5pp), contrast 러너 15.7% / 원본 14.8%(+0.9pp; 러너 rule (i)는 13.2%). 예측 일치(rule (ii) 기준): gaussian 932/1000, contrast 755/1000(러너 무출력 380행 포함; 무출력이 아닌 620행에서는 401행). 멈춤 조건(설정 불일치)에 해당하지 않음.
- **SPACE 동등성 정량화(descriptive, 판정 없음; Tier 1a 직후)**: 원본 스크립트(`run_space_repo_style_debug.py --mode repo_style`)를 15 corruption × seed 0으로 3090 Ti에서 실행하고, runner-SPACE seed 0과 corruption별 차이(러너 − 원본, rule (ii); 원본 로그는 silent 정보가 없어 rule (i)는 계산하지 않는다), 15 corruption 평균 차이와 95% CI(t, df=14)를 보고한다. 위 Phase 1의 gaussian_noise·contrast run은 쓰지 않고 새로 실행한다.
- SPACE 전이: SOP-Cap − SPACE를 표로 낸다. 자기 예측 기준(own-prediction) 전이 표 = SPACE run의 CC/CW/WC/WW(적응 전 예측 대비)와, SOP-Cap의 같은 표.

## 4. H1: ρ sweep (ResNet11)

- 방법: SOP-Cap(g_ρ, cap ρ). `g_ρ`: s(ρ) = max(0, 1 − 32ρ(1+δ)/15.2), δ=0.05(사용자 지정), 15.2 = (0.5·8 + 0.3·16 + 0.2·32)는 정의에서 나온 값; rank r < s → 0; r < s+0.5(1−s) → 8; r < s+0.8(1−s) → 16; 그 외 32. cap = `apply_sop_budget_cap`(누적 허용 = ρ × 누적 full-space SOP), warm-up(첫 64샘플)은 기존 τ 임계값 정책 그대로 두고 cap이 잘라낸다. g_ρ는 s=0.5에서 기존 g와 같다(단위 테스트 `code/tests_v5.py`).
- 비교 대상: Fixed M=32ρ(정확히 M = 2, 4, 6, 8, 12), gate-b(M_g, f=32ρ/M_g, M_g∈{8,16,32} 중 f≤0.85인 최소값; 적응 iff rank > 1−f; cap 없음; 실측 NormSOP는 보고), random gate(같은 M_g, 정확히 round(f·N)개 샘플을 `default_rng([seed, crc32(corruption), 0x6A7E])` 순열로 선택, entropy 무시). gate-b/random gate는 ρ=2, 4/32에서만(Tier 1b), ρ=6, 8, 12는 Tier 2e를 실행한 경우에만.
- **주 가설 2개(Holm 보정)**: ρ=2/32, 4/32에서 SOP-Cap(g_ρ) − Fixed M superior. p값 = paired t-test(df=14) 양측; Holm 보정 후 조정 p < 0.05이고 평균 차이 > 0이면 superior로 판정한다. 보조로 각 ρ의 95% CI와 세 범주 라벨도 보고한다. ρ=6, 8, 12의 Fixed M 비교와 나머지 비교(게이트 포함)는 non-inferiority 기준으로 descriptive다.
- **해석 규칙(고정)**: 같은 ρ에서 SOP-Cap − Fixed M이 superior(보정 포함)인데 SOP-Cap − random gate의 CI가 0을 포함하면 기록은 "view 집중 효과". gate-b − random gate가 superior이면 "순위 효과". 둘 다 아니면 "둘 다 기록하지 않음". 이 기록은 보고서의 "지지되는/지지되지 않는 주장" 표에 기계적으로 적는다.
- 추가 보고: 각 ρ에서 cap으로 실제 깎인 샘플 비율, uncapped g_ρ NormSOP, 실측 NormSOP, 정확도(rule i/ii), M 분포.

## 5. H2: 총 비용 (ResNet11, ρ=0.20 SOP-Cap의 기존 g)

**주 비교를 교체한 사유(사용자 지시, 해시 전)**: 비용만 본 시험 run에서 SOP-Cap의 적응 wall-clock이 Fixed M=2보다 작게 나와, 원래의 Fixed M=2/4/6/8 wall-clock 곡선 비교가 외삽에 의존하게 되었다. 그래서 주 비교를 같은 wall-clock의 건너뛰기 정책 비교로 바꾸고 곡선 비교는 보조로 내렸다. 이 교체는 비용 기록만 보고 정했고 정확도는 쓰지 않았다.

### 5.1 주 비교: 같은 wall-clock의 건너뛰기 정책

- **gate-b_wc**: rank 상위 f_wc 비율에만 M=8(적응 iff rank > 1 − f_wc, gate-b와 같은 rank 정의, cap 없음). **random gate_wc**: 정확히 round(f_wc·1000)개 샘플을 `default_rng([seed, crc32(corruption), 0x6A7E])`로 무작위 선택해 M=8(entropy 무시).
- **f_wc = 0.507** (고정). 계산(`code/fit_fwc.py` → `f_wc.json`, 정확도 열을 읽지 않음): 근거 타이밍 = `phase1/smoke/*@timing.csv`(3개, 각 80샘플)와 `phase1/timing/*.csv`(6개, 각 60샘플), 모두 gaussian_noise seed 0, 각 stream 앞 5샘플 제외. 적응한 샘플(M>0)의 적응 wall-clock(총 시간 − gate forward)에 선형식 c(M) = a + bM을 최소제곱으로 맞췄다(a=231.1, b=2.342 ms → c(8)=249.9, c(16)=268.6, c(32)=306.1 ms). 건너뛴 샘플 비용 c0=0.1 ms. SOP-Cap의 M 분포는 시험 stream 두 개(gaussian_noise `phase1/equiv2`, contrast `phase0/self_a`; 각 1,000샘플)의 단순 평균 P(0/8/16/32)=0.5265/0.2245/0.1500/0.0990. E = P0·c0 + Σ P_M·c(M) = 126.7 ms, f_wc = (E − c0)/(c(8) − c0).
- **한계(공개)**: M=16·32의 시험 적응 샘플은 적고(M=16 4개, M=32 3개), M 분포는 두 corruption뿐이며, 타이밍 시험은 60–80샘플로 대부분 warm-up 구간이다. 선형식 대신 M별 실측 평균을 쓰면 f_wc는 0.537이 된다(참고값, 쓰지 않음). 따라서 f_wc는 근사값이고 실제 wall-clock이 맞지 않을 수 있다(아래 cost mismatch).
- **실행**: gate-b_wc, random gate_wc 각 15 corruption × 3 seed(45 run씩)를 Tier 1c의 타이밍 측정 전에 정확도용 본 run으로 돌린다. 타이밍 측정 대상에도 넣는다.
- **주 가설(Holm 2개)**: (1) SOP-Cap ρ=0.20 − random gate_wc superior, (2) SOP-Cap ρ=0.20 − gate-b_wc non-inferior(−0.5pp). 단위·채점은 2절(rule (i) 주). p값은 paired t(df=14): (1)은 H0: 평균 ≤ 0, (2)는 H0: 평균 ≤ −0.5의 단측 p. Holm 보정(m=2) 후 조정 p < 0.025이면 해당 가설 성립(단측 0.025 = 양측 95% CI 하한 기준과 같은 수준). 보정 전 95% CI도 함께 적는다.
- **cost mismatch**: 본 run에서 측정한 실제 wall-clock이 SOP-Cap과 10% 넘게 다르면 그 비교의 판정에 "cost mismatch" 표시를 붙인다(판정 자체는 그대로 낸다). 실제 wall-clock은 두 방식으로 재고 **둘 중 하나라도** |비교 대상/SOP-Cap − 1| > 10%이면 표시한다: (T) 타이밍 run(첫 300샘플, seed 0, 15 corruption, 2회 평균의 적응 wall-clock), (R) 정확도용 본 run(1,000샘플, 45 run; 샘플당 총 시간 − 같은 corruption·seed의 No Adapt run의 평균 총 시간; view SOP 로깅 hook이 켜져 있음). 방향(더 비싼지 싼지)과 크기를 함께 적는다.

### 5.2 타이밍 프로토콜

- RTX 3090 Ti 단독(다른 프로세스가 보이면 해당 run 폐기 후 재실행, ledger에 기록), 15 corruption × seed 0 × 첫 300샘플, 방법 {SOP-Cap 0.20, Fixed M=2, 4, 6, 8, No Adapt, gate-b_wc, random gate_wc}, (corruption, 방법) 순서를 seeded shuffle, 2회 반복(총 240 run). 각 run은 `--timing`(empty_cache 없음, view SOP hook 없음), 샘플별 단계 시간: initial forward(gate, 전처리 포함), controller, view 생성(AugMix + 전송), adapt forward, backward, optimizer step, final forward(예측), reload. 각 단계 경계에서 `torch.cuda.synchronize` + perf_counter, GPU 전용 시간은 CUDA event(`elapsed_time`)로 함께 기록. NVML 총 에너지(mJ)는 stream 시작/끝에 기록한다.
- **적응 wall-clock(샘플당)** = 총 시간 − initial forward(gate) 단계. SOP-Cap의 controller 시간은 포함한다. 샘플 평균을 run 평균으로, 두 반복을 평균한다. 총 시간(initial forward 포함)과 지연 p50/p95/p99(방법별, 두 반복의 15 × 300샘플 합산)도 보고한다(SOP-Cap의 꼬리 지연이 더 길 수 있다는 점을 표에 명시).

### 5.3 보조 분석 (판정 없음)

- **(a) Fixed-M wall-clock 곡선**: corruption마다 (t, acc) 점 = No Adapt(t=0, acc=No Adapt 정확도), Fixed M=2, 4, 6, 8(t = 타이밍 run의 적응 wall-clock, acc = 본 실험 45 run의 rule (i) 정확도, seed 평균)을 t 순으로 이은 구간 선형 보간 curve(t). SOP-Cap의 x = t_SOPCap에서 acc_SOPCap − curve(x)를 15 corruption 평균과 95% CI로 낸다. No Adapt를 포함해도 x가 범위(t_M8 초과) 밖이면 가장 가까운 두 점으로 선형 외삽하고 "외삽 의존"을 표시하며, 범위 밖 corruption 수를 적는다. 민감도: (S1) No Adapt 점을 뺀 원래 곡선(범위 밖이면 외삽), (S2) 범위 밖 x를 끝점으로 자른 값(No Adapt 점을 뺀 곡선에서 t_M2 또는 t_M8의 정확도).
- **(b) NVML 에너지**: stream별 적응 에너지 = (방법 run 에너지 − 같은 반복·corruption의 No Adapt run 에너지)/300. (a)의 x축을 에너지로 바꿔 같은 계산을 한다.
- **(c) 분석 모델**: 샘플 비용 = Σ(적응에 쓴 view의 실측 forward SOP, AC 단위) + M × C_bwd + [M>0]×C_fix. C_bwd = T × Σ_conv 층(backward dense MAC; 층별 conv×2, cnn11×1, fc 0; 1×1 shortcut 포함) = 35,914,383,360/view(`code/analytic_cost.py` → `analytic_cost.json`). C_fix = 3P(SGD의 weight decay·momentum·update) + P(checkpoint reload 복사) + 최종 forward 1회의 SOP(그 샘플의 proxy SOP), P = 학습 파라미터 수(`analytic_cost.json`). 계수 3P·P는 이 문서에서 정한 값이며 문헌값이 아니다. MAC·AC를 같은 단위 연산으로 세며 에너지 환산 계수는 쓰지 않는다(`journal_salvage/runs_v3/viewsop/BACKWARD_ESTIMATE_SOURCES.md`에서 1차 문헌 미확인으로 기록). 초기 forward는 모든 방법에 공통이므로 제외한다. (a)의 x축을 이 비용으로 바꿔 같은 계산을 한다.
- Fixed M은 예산 결정에 초기 forward가 필요 없으므로, 초기 forward를 SOP-Cap에만 더한 총 시간 비교를 descriptive로 함께 보고한다.

## 6. H3: BNTT (같은 3090 Ti, ResNet11과 직접 비교하지 않음)

- 데이터·설정은 기존 BNTT와 같다: SNN-VGG9 BNTT, T=25, leak 0.95, lr 0.5, train-mode 적응 1 step, AugMix strength 1, warmup 64·임계값 0.5807385772/1.2338459194/1.8426620960(출처: `journal_salvage/runs_v3/code/run_bntt_v3.py` 152행, `SPACE/cifar10/bntt/run_phase11a_secondarch_sopcap.py` 145행, r11 러너 v3s4 955행), severity 5, 15 corruption × 첫 1,000장 × seed 0/1/2 (seed는 random/numpy/torch/cuda 모두 설정).
- v5 BNTT 러너(`code/run_v5_bntt.py`)의 결정 논리는 run_phase11a_secondarch_sopcap.py에서 가져온다. 설계 결정(기존과 다른 점): (1) 적응 전 예측은 stored proxy 행이 아니라 같은 run 안에서 새로 잰 초기 forward의 logit을 쓴다(같은 run의 entropy로 rank를 계산). (2) M=0 샘플은 초기 forward의 예측을 그대로 쓰고 추가 forward를 하지 않는다. (3) SOP proxy 값은 기존 BNTT proxy 표(phase11b `sop_proxy_rows`)를 쓴다. (4) 적응 전후 logit·silent·view별 실측 forward SOP(모든 LIF 층 spike × fan-out; 기존 proxy_weights 정의)를 기록한다. (5) 재로드는 적응한 샘플 뒤에만.
- 방법: No Adapt, Fixed M=2/4/6/8, SOP-Cap ρ=0.20(기존 g), Random allocation(같은 seed의 SOP-Cap run multiset 순열), gate-b(ρ=0.20: f=32·0.20/M_g, M_g=8 → f=0.8), SPACE(Fixed M=32). gate-b(b)는 BNTT에서 rank 정의가 같다(ResNet11과 같은 rank ensemble).
- **주 가설 2개**: (1) SOP-Cap ρ=0.20 − Fixed M=6 superior; (2) SOP-Cap ρ=0.20 − Fixed M=8 non-inferior. 추가 비교(SPACE, random, gate-b, Fixed M=2/4)는 descriptive.
- GPU는 1절대로 같은 3090 Ti다. 자기 재현성과 runner-SPACE 확인은 첫 BNTT run 직전에 `code/bntt_gate.py`가 한다(1절). 러너·코드 sha256은 ledger의 `RULES_HASH`에 함께 기록한다.

## 7. 실행 범위와 재사용 (Tier)

- Tier 1 a [3090 Ti, 각 45 run]: SOP-Cap 0.20(새 로깅), No Adapt, Fixed M=2, 4, 6, 8, gate (a)=`gate_low_entropy_m8`(q=0.7917), gate (b)=`gate_high_entropy_m8`(q=0.8172) (q 출처: `journal_salvage/RULES_PRE_RESULTS_v3.md` 31행, 러너 76–77행), random allocation(같은 seed·corruption의 3090 Ti SOP-Cap 0.20 run의 final_M multiset을 `default_rng([run seed, crc32(corruption)])`로 순열; 전용 난수기라 AugMix·Poisson 난수에 영향 없음), SPACE=`fixed_m32`. 끝난 뒤 45-stream 재사용 확인, 불일치면 재실행(1절), 이어서 SPACE 동등성 정량화(3절).
- Tier 1 b [3090 Ti]: g_ρ SOP-Cap ρ=2,4,6,8,12/32; Fixed M=12; gate-b·random gate ρ=2,4/32. 각 45 run.
- Tier 1 c [3090 Ti]: gate-b_wc, random gate_wc 정확도용 본 run(각 45 run) → H2 타이밍 240 run(단독).
- Tier 1 d [3090 Ti]: BNTT 자기 재현성 게이트 → H3 BNTT 405 run(9 방법 × 45).
- Tier 2(Tier 1 완료 뒤 시간이 남으면, "descriptive" 표시): gate-b/random gate ρ=6,8,12; **단일 window ablation(2f; v2 Table 5와 같은 정의)** = cap 없는 Buffer-128(`online_q50_buffer128`), Buffer-256(`online_q50_buffer256`), cumulative(`online_q50_cumulative`), rank ensemble(= Online Q50, `online_q50_rank_ensemble`)과 SOP-Cap ρ=0.20(ensemble, Tier 1a run) 다섯 행, 네 cap 없는 행은 3090 Ti에서 15 corruption × 3 seed로 새로 실행; BNTT ρ sweep 2,4,8/32; 연속 stream(1,000샘플마다 corruption 변경, 15 corruption 순서 고정, seed 0/1/2, SOP-Cap vs Fixed M=6).
- Tier 2는 판정하지 않는다.
- **이번 v5에서 하지 않는 것**: severity가 바뀌는 stream, 급변 stream에서의 window 비교. (Tier 2h의 corruption이 바뀌는 연속 stream에서 SOP-Cap vs Fixed M=6 비교는 descriptive로 남는다.)
- Tier 1 a 출력: 동작 확인용 표 외에 보고서 Table 1/2/3 버전의 3090 Ti 값 전체(SPACE rule (i) 포함)를 만든다.

## 7.1 backward 비용의 SOP 환산 (descriptive, GPU 추가 실행 없음)

- 쓰는 run: Tier 1a의 SOP-Cap ρ=0.20, Fixed M=2/4/6/8, SPACE(`fixed_m32`), 각 15 corruption × 3 seed. 적응 forward에서 conv 층 l의 입력 텐서의 0이 아닌 원소 수(`conv_in_nnz`, 모든 view·timestep 합)를 기록한다. l = cnn11, cnn21, cnn22, shortcut1, cnn31, cnn32, shortcut2, cnn41, cnn42, shortcut3, cnn51, cnn52(shortcut4는 AvgPool이라 가중치 없음).
- 기호: T=30, M = 그 샘플의 view 수, MAC_l = 층 l의 1 timestep·1 이미지 forward dense MAC(`analytic_cost.json`), κ_l = backward/forward dense MAC 비(cnn11은 1, 나머지 conv는 2; 입력 gradient와 weight gradient), n_l = 층 l 입력 텐서의 원소 수. backward MAC 계수는 `analytic_cost.json`의 `per_layer_forward_mac`·`ratio`(합계 forward 607,856,640 / backward 1,197,146,112 per timestep)와 같다. 발화율 r_l = conv_in_nnz_l / (n_l·T·M). loss가 lif5 뒤 feature map에 걸리므로 fc0·fc1은 backward 대상이 아니다(κ=0).
- view 1개당 값: forward SOP F = (실측 view SOP, Eq. 7; `view_sops` 평균)과 발화율 기반 F_r = T·Σ_l r_l·MAC_l을 둘 다 적는다. backward dense MAC B = T·Σ_l κ_l·MAC_l = 35,914,383,360.
- **환산식(주)**: B_SOP = T·Σ_l κ_l·r_l·MAC_l (층별 발화율을 backward dense MAC에 곱해 SOP 단위로 옮긴 값). **참고**: 1 MAC = 1 SOP로 본 B(희소성을 쓰지 않는 상한). 보고: B_SOP/F, B_SOP/F_r, B/F, 층별 r_l, 방법별·corruption별 평균, 샘플당 총 backward SOP 환산(M×B_SOP)과 (forward + backward) 합계에서 방법 간 비율.
- 한계(보고서에 명시): surrogate gradient는 dense 텐서 연산이라 실제 GPU 연산량은 B에 가깝고, B_SOP는 backward도 forward와 같은 희소성을 쓴다고 본 값이다. LIF·surrogate 원소별 연산, 시간 방향 gradient, einsum loss, optimizer는 포함하지 않는다.

## 8. 보고

- `FINAL_REPORT_v5.md`: H1/H2/H3 판정 표(rule (i) 주, rule (ii) 보조), 주 실험 표 3090 Ti 버전, SOP-Cap − SPACE, SPACE 전이 표(own-prediction), 기존 4090/server4 3090 run과의 method별 차이(GPU 간 재현성), 전체 stream 실측 view SOP/proxy 비율, backward 비용, 단계별 시간 분해, cap 활성 비율·corruption별 결과, Tier 2 결과는 "descriptive". 판정을 넘는 해석·논문 문장은 쓰지 않는다. "지지되는 주장/지지되지 않는 주장" 목록은 위 규칙에서 기계적으로 만든다.
- 모든 표는 per-sample 로그에서 스크립트(`analyze_v5.py`)로 만든다. 별도 독립 검증 스크립트(다른 작성자)가 다시 계산해 소수점 둘째 자리까지 일치하지 않는 표는 보고하지 않고 원인을 기록한다.

## 9. 멈춤 조건

같은 GPU 자기 재현성 불일치(3090 Ti 또는 BNTT GPU), runner-SPACE와 원본 SPACE의 설정 불일치, 사전 등록 이후 설계를 바꿔야 하는 버그, GPU를 12시간 이상 확보하지 못함, 디스크 부족.
