# Addendum to RULES_PRE_RESULTS_v5_journal.md: corrected SOP proxy and forward/backward definition checks (descriptive)

Written 2026-11-28 (UTC). The sha256 of this file is recorded in `ledger.jsonl` (`ADDENDUM_HASH`) before the GPU job below starts. `RULES_PRE_RESULTS_v5_journal.md` (sha256 `09a303e0…107117`) is unchanged. Nothing here is a hypothesis or a verdict: every number produced under this addendum is **descriptive** and is reported in section 10 of `FINAL_REPORT_v5.md` only after independent verification (RULES section 8 procedure).

## 0. Disclosure

- These analyses were requested by the user on 2026-11-28, **after** the Tier 1 results were seen. The request was motivated by Tier 1 numbers: the measured/proxy view-SOP ratio (≈1.05), B_SOP/F ≈ 0.97 versus B/F ≈ 53–55, and the observation F ≈ 2·F_r.
- Already done before this addendum (no GPU): a CPU-only measurement `analysis/fwd_decomp_cpu.py` (seed 0, first 2 samples of each corruption × 8 AugMix views, T=30) giving the per-edge F vs F_r decomposition, and a 6-sample CPU smoke test of `code/proxy_corrected_v5.py` (outputs deleted). Their code hashes are in ledger `TIER3_PLAN` (2026-11-28 09:15:07 UTC).
- No Tier 1 or Tier 2 run is re-run or changed. Logged budgets (`final_M`) are reused as logged.

## 1. GPU job ("Tier 3", one run)

- `code/proxy_corrected_v5.py` via `code/ledger_run.py` on the same RTX 3090 Ti (UUID GPU-a9f277ce…), started by `code/run_tier3.sh` only after `TIER2_FINISHED` appears in `logs/tier2.log` (not started if Tier 2 aborts). Job list `jobs/3_proxy.jsonl`. Expected 20–60 min.
- Conditions = those of the existing proxy table (`SPACE/cifar10/r11/experiment_logs/phase10b_15corruption_sev5_10k_sopcap_seed0/phase10b_sop_proxy_sample_log.csv`, first 1,000 rows per corruption produced by phase10a): evaluation images, 15 corruptions × first 1,000, severity 5, source checkpoint, eval mode, no adaptation, T = 30 fresh Poisson encodings per image, `set_seed(0)` once, corruptions in the phase10a `EXPECTED_CORRUPTIONS` order (… snow, fog, frost …). The forward (`log_sop_for_sample`), the existing counter (`build_layer_proxy_weights`, `ActivityHookRecorder`) and `set_seed` are imported unchanged from `run_phase8_sop_variance_audit_1k.py` / `run_temporal_adaptive_budget_repo_style_debug.py`.
- **Corrected counter** (forward pre-hooks returning None, so the forward is unchanged). Layer set = the 12 weighted conv layers of F_r (cnn11, cnn21, cnn22, shortcut1.0, cnn31, cnn32, shortcut2.0, cnn41, cnn42, shortcut3.0, cnn51, cnn52) + fc0 + fc1.
  - conv l: count_l = C_out × Σ_output positions (number of nonzero input elements, over all input channels, inside the position's receptive field) = C_out × Σ conv2d(Σ_c [x_c ≠ 0], ones(k×k), stride_l, padding_l). The input is the tensor the conv actually receives (after AvgPool+IF for cnn21/shortcut1; the Poisson input for cnn11). Each nonzero input element thus counts C_out × the number of output positions it actually reaches (stride and padding included).
  - fc l: count_l = out_features × nnz(input).
  - corrected proxy p′ = Σ_l count_l summed over the T timesteps.
- The same forward also recomputes the existing counter. Because the GPU and RNG consumption under which the existing table was produced are not fully known, exact reproduction is not required: the reproduction rate is reported, the **primary correction multiple is the same-forward ratio** (existing counter / corrected counter), and existing-table value / p′ is reported alongside.

## 2. Reported quantities (descriptive)

1. Code identity of the existing proxy counter and the view-SOP hook (quoted lines).
2. Corrected proxy: reproduction rate of the existing counter; per-layer share of p′.
3. a. Per-sample correction multiple: mean and 5th/95th percentiles per corruption and overall (numpy linear percentiles).
   b. NormSOP of every Tier 1 ResNet11 method recomputed with p′ (seed-0 p′ for all seeds, same rule as the existing proxy) from the logged final_M: Σ M·p′ / Σ 32·p′ per run, mean over 45 runs; the existing NormSOP alongside; rank order under both and the number of method pairs whose order differs.
   c. SOP-Cap 0.20 (45 runs): max over t = 1…1000 of S′_t/B′_t (S′_t = Σ_{s≤t} M_s·p′_s, B′_t = Σ_{s≤t} 32·p′_s); number of runs above 0.20, largest value, median; the same with the existing proxy as a check.
   d. Two-line summary of how the text of Eq. 7 (`journal_v3/main.tex:177–179`, read only) differs from the implementation (first-block spikes counted before pooling; stride not reflected).
4. Backward ratio: B_SOP/F_r (same definition) is the primary value; B_SOP/F is labelled "정의가 섞인 비".
5. Also in section 10 (from existing logs and the CPU measurement): BNTT Fixed M=2/4 − No Adapt; the backward definitions and r̄; SOP-Cap 0.20 − original SPACE (seed 0, rule (ii)); BNTT BatchNorm code facts (no causal claim); the F vs F_r per-edge decomposition.

## 3. What this addendum does not do

- No verdicts, no change to H1/H2/H3 results, no re-scoring of Tier 1/2 accuracies, no new adaptation runs, no edits to the manuscript (`journal_v3/` is read only).
