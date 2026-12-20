# 결과 확인 전 확정한 규칙 v4 (held-out, 개선 정책 1개)

기록: 2026-11-17 04:00 UTC, held-out(샘플 1000–1999) GPU 실행 전. 이 파일의 sha256은 `RULES_PRE_RESULTS_v4_heldout.sha256`에 기록. v1·v2 규칙 파일은 그대로 유효하며, 이 파일은 v4 비교만 정한다.

## 1. 사전 노출 공개
- v1·v2 보고서(SALVAGE_REPORT.md, SALVAGE_REPORT_v2.md)의 모든 숫자를 봤다.
- 개발(샘플 0–999, CPU)에서 본 것 전부: `v4_dev/DEV_LOG.md` (시간순), `v4_dev/validation.json`, `v4_dev/validation_random_indep.json`, `v4_dev/candidates.json`.
  - 1차 시뮬레이터 검증 실패: SOP-Cap 0.20 시뮬 − 실제 = −0.398pp(규칙 ii), 사전 기준 0.30pp 초과. 원인 진단 = 표의 M=0 칸을 다른 실행 흐름(fixed_m8)의 No Adapt로 채운 선택 효과.
  - 사용자 결정으로 한 번만 보정: M=0 칸 = 각 흐름 자신의 pred_before. 보정 후 SOP-Cap −0.038pp(보정 근거로 쓴 실행이라 검증으로 치지 않음).
    보정에 쓰지 않은 random 45 run으로 독립 검증: −0.154pp(규칙 ii), −0.138pp(규칙 i) → 기준 통과.
  - 후보 5개(C1–C5) 시뮬레이션 결과 전부(`v4_dev/candidates.json`), 사전 선택 규칙으로 C2 선택. 시뮬 기준 C2 − Fixed M=6 = +0.327 [−0.151, +0.804], C2 − SOP-Cap 시뮬 = +0.253 [−0.202, +0.709] (규칙 ii, 15-corruption).
- 샘플 1000–1999: 이 세션은 어떤 방법의 결과도 열지 않았다. 다만 `SPACE/cifar10/r11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0/`에
  SOP-Cap 계열 seed 0의 0–9999 결과(sample_logs, phase10b_sample_log.csv, 보고서)와 SPACE 10k 결과, 그리고 결과 열(correct/pred)을 포함한 proxy CSV(0–9999)가 이미 존재한다
  (다른 장비에서 리젝 전에 실행된 것). 이 세션에서는 proxy CSV의 헤더와 sample_index 범위만 출력했다. 이 10k 결과의 집계를 사용자가 과거에 봤는지는 이 세션에서 확인할 수 없다.

## 2. 고정한 정책 (C2) — 코드와 파라미터 전부
- 방법 이름: `sat_uniform4_sopcap020`. 구현: `runs_v4_heldout/policy_v4.py` (sha256 `b2f0350ff2fcd61b645bb76ed8f23299348a9d6d2f976186dd55f4f0b06b5cbd`, `v4_dev/policy_v4.py`와 동일)
  를 `runs_v4_heldout/runner_v4.py`(sha256 `1127db4b5b1e147af398dc8053a72bffa71fd9d56fe2437ea72c7ef457fa8490`)가 호출.
- 파라미터: `BudgetPolicy(target_sop_ratio=0.20, warmup_min_samples=64, warmup_thresholds=(0.5807385772, 1.2338459194, 1.8426620960), short_size=128, long_size=256,
  sat_mode="uniform", sat_uniform_M=4, sat_signal="ment", sat_window=64, sat_threshold=0.30)`.
- 규칙(말로): 직전 64개 샘플의 entropy_before/ln10 평균이 0.30 이상이면(64개가 찰 때까지는 판정 안 함) base M = 4, 아니면 SOP-Cap 0.20과 같은 rank ensemble tier(0/8/16/32).
  그 다음 SOP-Cap 0.20과 같은 누적 SOP cap(허용량 = 0.20 × 누적 32×proxy; 후보 M = {0,8,16,32 중 base 이하} ∪ {base}에서 큰 것부터 감당 가능한 것). 라벨을 쓰지 않는다.
- 구조상 보장: 모든 prefix에서 누적 NormSOP ≤ 0.20.

```python
"""Label-free online budget policy shared by the offline simulator and the v4 runner.

With sat_mode=None this reproduces rank_ensemble_sop_cap_0p20 of
SPACE/cifar10/r11/run_online_q50_refinement_repo_style_debug.py (compute_budget_decision with
aggregation_mode=rank_ensemble, then apply_sop_budget_cap). The saturation extension only changes the
base budget when the recent stream looks saturated; the cumulative SOP cap is unchanged, so the running
NormSOP never exceeds target_sop_ratio at any prefix.

Only label-free quantities are used: entropy_before, margin_before (gate model, before adaptation) and the
per-sample SOP proxy.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

LN10 = math.log(10)
WARMUP_THRESHOLDS = (0.5807385772, 1.2338459194, 1.8426620960)
STANDARD_TIERS = (0, 8, 16, 32)


def percentile_rank(values, value):
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr <= float(value)))


def rank_to_budget(rank_value):
    if rank_value < 0.50:
        return 0
    if rank_value < 0.75:
        return 8
    if rank_value < 0.90:
        return 16
    return 32


def entropy_fixed_budget(entropy, thresholds):
    tau0, tau1, tau2 = thresholds
    if entropy < tau0:
        return 0
    if entropy < tau1:
        return 8
    if entropy < tau2:
        return 16
    return 32


class BudgetPolicy:
    def __init__(
        self,
        target_sop_ratio=0.20,
        warmup_min_samples=64,
        warmup_thresholds=WARMUP_THRESHOLDS,
        short_size=128,
        long_size=256,
        sat_mode=None,          # None | "tier_cap" | "uniform"
        sat_signal="noout",     # "noout": fraction of margin_before == 0 ; "ment": mean entropy_before / ln10
        sat_window=128,
        sat_threshold=1.0,
        sat_cap_M=8,            # tier_cap: base_M = min(tier, sat_cap_M)
        sat_uniform_M=4,        # uniform: base_M = sat_uniform_M for every sample
    ):
        self.target = float(target_sop_ratio)
        self.warmup_min = int(warmup_min_samples)
        self.warmup_thresholds = tuple(float(x) for x in warmup_thresholds)
        self.short = deque(maxlen=int(short_size))
        self.long = deque(maxlen=int(long_size))
        self.cum = []
        self.sat_mode = sat_mode
        self.sat_signal = sat_signal
        self.sat_window = int(sat_window)
        self.sat_threshold = float(sat_threshold)
        self.sat_cap_M = int(sat_cap_M)
        self.sat_uniform_M = int(sat_uniform_M)
        self.sat_buf = deque(maxlen=self.sat_window)
        self.full_sop = 0.0
        self.spent_sop = 0.0

    def params(self):
        return {k: getattr(self, k) for k in (
            "target", "warmup_min", "warmup_thresholds", "sat_mode", "sat_signal", "sat_window", "sat_threshold",
            "sat_cap_M", "sat_uniform_M")} | {"short_size": self.short.maxlen, "long_size": self.long.maxlen}

    def _tier(self, entropy_before):
        if len(self.cum) < self.warmup_min:
            return entropy_fixed_budget(entropy_before, self.warmup_thresholds), True, None
        r = float(np.mean([percentile_rank(list(self.short), entropy_before),
                           percentile_rank(list(self.long), entropy_before),
                           percentile_rank(self.cum, entropy_before)]))
        return rank_to_budget(r), False, r

    def _sat_score(self):
        if self.sat_mode is None or len(self.sat_buf) < self.sat_window:
            return None
        return float(np.mean(self.sat_buf))

    def decide(self, entropy_before, margin_before, sop_proxy_total):
        """Return the decision for the current sample, then update the state (buffers use past samples only)."""
        tier, warmup, rank = self._tier(float(entropy_before))
        sat_score = self._sat_score()
        saturated = sat_score is not None and sat_score >= self.sat_threshold
        base_m = tier
        if saturated:
            if self.sat_mode == "tier_cap":
                base_m = min(tier, self.sat_cap_M)
            elif self.sat_mode == "uniform":
                base_m = self.sat_uniform_M
            else:
                raise ValueError(self.sat_mode)
        # cumulative SOP cap (same rule as apply_sop_budget_cap; extra candidate = base_m itself)
        self.full_sop += 32.0 * float(sop_proxy_total)
        allowed = self.target * self.full_sop
        cands = sorted({m for m in STANDARD_TIERS if m <= base_m} | {base_m}, reverse=True)
        final_m = 0
        for m in cands:
            if self.spent_sop + m * float(sop_proxy_total) <= allowed + 1e-9:
                final_m = int(m)
                break
        cost = final_m * float(sop_proxy_total)
        spent_before = self.spent_sop
        self.spent_sop += cost
        # state update with the current sample (label-free)
        e = float(entropy_before)
        self.short.append(e)
        self.long.append(e)
        self.cum.append(e)
        if self.sat_signal == "noout":
            self.sat_buf.append(1.0 if float(margin_before) == 0.0 else 0.0)
        elif self.sat_signal == "ment":
            self.sat_buf.append(e / LN10)
        else:
            raise ValueError(self.sat_signal)
        return {
            "tier_M": int(tier), "base_M": int(base_m), "final_M": int(final_m), "warmup": bool(warmup),
            "rank_ensemble": rank, "sat_score": sat_score, "saturated": bool(saturated),
            "final_cost": cost, "cumulative_allowed_sop": allowed,
            "cumulative_spent_sop_before": spent_before, "cumulative_spent_sop_after": self.spent_sop,
            "was_capped": bool(final_m != base_m),
        }
```

- runner 변경(최소): `runs_v4_heldout/runner_v4.diff` (원본 `SPACE/cifar10/r11/run_online_q50_refinement_repo_style_debug.py` 대비):
  (1) `--sample-offset` (스트림 = 샘플 [offset, offset+1000), original_sample_index = offset + 위치), (2) 위 정책 방법 추가, (3) 로그 열 `sat_score`, `saturated` 추가(다른 방법은 빈 값). 원본 파일은 수정하지 않았다.

## 3. 실행 설정
- GPU: bcml-server2 RTX 4090, UUID GPU-28a7fc64-6530-071f-1576-13104cb9be90. 모든 GPU job은 `journal_salvage/gpu_slots/gpu_slot_run.sh`(GPU_SHARING.md, 공유 flock 4슬롯, 다른 세션과 합쳐 동시 4개 이하)로 실행.
  job 스크립트 `runs_v4_heldout/run_job_v4.sh`(sha256 `f660f291bb3443fcc8e889547a33c071f7e4fd290ecf4983133398a2aa069e6b`)가 UUID를 확인하고 run별 device.json(슬롯·대기 시간 포함)을 남긴다.
- 인자: F15/v2와 같음(--severity 5 --num-samples 1000 --stream-order original --warmup-min-samples 64 --warmup-thresholds 0.5807385772,1.2338459194,1.8426620960), 추가로 --sample-offset.
- **SOP proxy (held-out)**: 기존 phase10b proxy CSV는 0–9999를 포함하지만, 지시대로 샘플 1000–1999의 proxy를 새로 계산한다:
  `runs_v4_heldout/compute_proxy_v4.py`(sha256 `7b1084d3e68224cec0517feb924d9ae90174263b20e8c42233ed684a90286428`; phase8/phase10b와 같은 함수, corruption마다 seed 0 재설정, 예측·정답 열은 저장 안 함)
  → `runs_v4_heldout/sop_proxy_1000_1999.csv`. seed 0 행을 모든 seed에 쓴다(F15와 같은 관행). 새 proxy와 phase10b CSV의 같은 샘플 `sop_proxy_total`만 비교해 보고(상관, 비율).
- **실행 전 재현 확인 (샘플 0–999, phase10b proxy CSV, 출력 `runs_v4_heldout/repro_0_999/`)**: runner_v4로
  (a) fixed_m6 fog seed 0, (b) rank_ensemble_sop_cap_0p20 fog seed 0, (c) rank_ensemble_sop_cap_0p20 gaussian_noise seed 0 을 돌려 기존 로그(v2 fixed_m6, F15 SOP-Cap)와
  열 pred_before, margin_before, entropy_before, base_M, final_M, final_cost, pred_after, margin_after, entropy_after, loss_train 이 1,000행 모두 같은지(실수는 상대오차 1e-9) 확인.
  (d) sat_uniform4_sopcap020 gaussian_noise seed 0, (e) sat_uniform4_sopcap020 contrast seed 0: 로그의 final_M이 같은 로그의 entropy_before/margin_before/sop_proxy_total로
  policy_v4를 다시 돌린 값과 1,000행 모두 같은지 확인((d)는 포화가 없으면 (c)의 SOP-Cap 로그와도 같아야 함). 하나라도 실패하면 held-out을 실행하지 않고 멈춘다.
- **held-out 실행**: 샘플 1000–1999(--sample-offset 1000), 15 corruption × seed 0/1/2 × 방법 3개 = 135 run, 출력 `runs_v4_heldout/seed{s}/{runs,sample_logs}/`:
  `sat_uniform4_sopcap020`(새 정책), `rank_ensemble_sop_cap_0p20`(SOP-Cap 0.20), `fixed_m6`(Fixed M=6).
  No Adapt = 같은 seed fixed_m6 held-out 로그의 pred_before/margin_before(gate forward 결과; v1이 fixed_m8 로그를 쓴 것과 같은 방식).
- 기술적 실패(크래시)는 같은 job을 다시 실행하고 기록한다. 결과를 보고 다시 돌리지 않는다. 이 한 번의 결과를 전부 보고한다.

## 4. 채점·집계 (v2와 같음)
- 동점 = margin_after == 0 (No Adapt는 margin_before == 0). 규칙 (i) 동점 = 오답, 규칙 (ii) 동점 = class 0. 셀 = (corruption, seed), 정확도 % (1,000 샘플).
- NormSOP(run) = Σ final_cost / Σ (32 × sop_proxy_total) (새 proxy), 방법 NormSOP = 45 run 평균. 평균 M, M=0 비율, 포화 판정 비율(새 정책)도 보고.
- 주 단위: corruption 15개 (seed 평균 후 paired 차이, SE = SD(ddof=1)/√15, 95% CI = 평균 ± t(0.975, 14) × SE). 보조: 45셀 (t df=44).

## 5. 판정
- 비교 A: 새 정책 − Fixed M=6. 비교 B: 새 정책 − SOP-Cap 0.20.
- 각 비교·각 채점 규칙에서 (위에서부터 먼저 해당하는 것): SUPERIOR: CI 하한 > 0 / NON-INFERIOR: CI 하한 ≥ −0.5pp / FAIL: CI 하한 < −0.5pp.
- 규칙 (i)/(ii) 판정이 다르면 "규칙 의존"으로 표시. 판정은 15-corruption 단위만; 45셀은 보조로 같은 계산을 보고.
- 함께 보고(판정 아님): 새 정책·SOP-Cap·Fixed M=6의 NormSOP(Fixed M=6 = 0.1875), SOP-Cap 0.20 − Fixed M=6(held-out, 참고), No Adapt, corruption별·family별 표,
  새 정책의 run별 최대 prefix NormSOP(≤ 0.20 확인), 개발 시뮬 예측값과 held-out 결과의 나란한 표.
- 방향 추천은 하지 않는다.
