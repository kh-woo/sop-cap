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
