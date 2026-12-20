# Independent verification notes (v5)

Script: `verify/verify_v5.py` (self-contained; imports only `SPACE/cifar10/r11/model.py`, for the CPU forward that gives n_l and for layer shapes used as fan-outs).
Run: `CUDA_VISIBLE_DEVICES="" python verify/verify_v5.py`, about 45 s wall clock, peak RSS about 1.5 GB.
Outputs: `verify/verify_values_v5.json` (key order follows the spec, extra keys at the end) and `verify/verify_checks_v5.json` (data checks only, no results).
`verify/verify_extra_v5.py` / `verify_extra_v5.json` (from 11-28) are superseded by the EXTRA section of `verify_v5.py`. The overlapping numbers are identical.

**Final run:** 2026-11-30, after all Tier 1/2/3 GPU runs had finished.

**What I did not open:**
- anything under `journal_v5/analysis/` except `fwd_decomp_cpu.json` (data) and `fwd_decomp_cpu.py` (read only to learn what was measured);
- `results_v5.json`, `cells_v5.csv`, `verify/compare_v5.json`;
- any report or status `.md`;
- any `journal_salvage/*.py`.

**Rules files read:** `RULES_PRE_RESULTS_v5_journal.md` and `RULES_ADDENDUM_v5_proxy.md`.

## 1. Coverage

- All 3221 spec keys were computed, including the 848 `S11.*` keys added on 2026-11-30. None were skipped.
- All Tier 2 data is complete:
  - 2e: gate-b / random gate at ρ=6, 8, 12, 45 cells each.
  - 2f: `online_q50_*`, 45 cells each.
  - 2g: BNTT `sopcap_rho2/4/8`, 45 cells each.
  - 2h: 6 stream runs of 15,000 rows.
- Tier 3: `runs/proxy_corrected/seed0/proxy_corrected.csv` has 15,000 rows.
- A cell counts only if both the CSV and the `.json` exist and the row count is exact: 1000; 300 for timing runs; 15,000 for stream runs.
- `H1.record.*` is computed for ρ=2 and ρ=4 only. The spec has no record keys for ρ=6/8/12.
- **Extra keys (not in the spec, ignored by compare):**
  - `silent_def.incl_timing.*`.
  - `H1.rho{6,8,12}.{gate_b,random_gate}.n_cells`. These were dropped from the spec; all are 45.
  - `T2H.sopcap_minus_m6.{i,ii}.se`.

## 2. Ambiguities and the interpretation I chose

### 2.1 General
1. **t critical value**: I used the exact `scipy.stats.t.ppf(0.975, n-1)` (2.144787 for df=14), not the rounded 2.1448. This changes CI bounds by less than 1e-4·SE.
2. **NormSOP**: computed as Σ final_M·proxy / Σ 32·proxy, as the task conventions say. The rules (§2) write Σ final_cost; I checked that final_cost == final_M·sop_proxy_total in every v5 cell (0 mismatching cells), so both definitions give the same value. Uncapped NormSOP uses base_M.
3. **Three-category label**: "superior" if lo > 0; "non-inferior" if −0.5 ≤ lo ≤ 0; "not shown" otherwise.
4. **`H3.primary.m6.*.verdict`**: "superior" if lo > 0, else "not shown".
5. **`H3.primary.m8.*.verdict`**: "non-inferior" if lo ≥ −0.5, else "not shown". This includes the case lo > 0, because the hypothesis is non-inferiority.
6. **`H1.primary.*.verdict`**: "superior" if Holm p < 0.05 and mean > 0, else "not shown".
7. **Holm (m=2)**: H1 is computed separately for each rule, using the two-sided p of ρ=2 and ρ=4. H2 uses the two one-sided p values (random: H0 mean ≤ 0; gate-b: H0 mean ≤ −0.5), and `holds` means adj p < 0.025.
8. **H1 records**:
   - view_concentration = (primary verdict is superior) AND lo ≤ 0 ≤ hi for SOP-Cap g_ρ − random gate.
   - rank_effect = lo > 0 for gate-b − random gate.
   - Both are evaluated per rule (i)/(ii).

### 2.2 Scoring and data sources
1. **Rule (ii) for past or reused runs**: the prediction is set to 0 when margin_after == 0; otherwise pred_after is used. For the 4090 No Adapt run, pred_before and margin_before of the 4090 fixed_m8 run are used.
2. **"Logged" rule**: pred_after == label for v5 runs. Reused runs would use correct_after, but no spec key needs logged accuracy for reused runs.
3. **4090 SPACE** (`repo_style_space`) and **`space_orig`**: only pred_after == label (rule (ii)). For BNTT past `repo_style_space`, margin_after exists, so rule (i) is computed.
4. **TRANS (own-prediction)**: the pre-adaptation outcome is pred_before with the pre-adaptation silent flag (all ten logit_b == 0). It is scored with the same rule as the final outcome. `net_per_1k` = 1000·(WC − CW)/#(final_M > 0).
5. **`silent_def.rows`**: all complete CSVs under `runs/r11` and `runs/bntt`, with timing runs excluded. In the final run this includes all Tier 1 and Tier 2 cells (1980 files); stream and timing runs are not included. Including the 240 timing runs gives `silent_def.incl_timing.rows` (extra key). All mismatch counts are 0 under both scopes.
6. **XGPU.bntt_\***: `n` counts the (corruption, seed) cells whose past CSV exists with exactly 1000 rows. The mean and maxabs are taken over those cells (cell-level, not the 15-corruption unit).
   - Past 4090 runs: 38 cells for sopcap/no_adapt/m4/m6/m8 and 39 for SPACE.
   - Past s4 runs: 7–8 cells.
   - Every past cell present had 1000 rows.
7. **XGPU.4090 mean/lo/hi** use the 15-corruption unit; maxabs is over the 45 cells. **XGPU.s4 mean** is the mean over 45 cells.

### 2.3 Timing, energy and cost curves (§5)
1. **TIME**: per-sample adaptation time = total_time_ms − stage_ms["gate_fwd"], with a missing stage counted as 0. No samples are excluded (the first sample of each run includes CUDA warm-up). Order of averaging: run mean, then mean of the 2 reps, then mean over 15 corruptions. Percentiles use all 15×300×2 samples pooled.
2. **TIME_R**: per run, mean(total_time_ms) − mean(total_time_ms of the same (corruption, seed) no_adapt run), then the mean over 45 runs.
3. **ENERGY**: (energy_mj of the run − energy_mj of no_adapt for the same rep and corruption)/300. No Adapt is therefore exactly 0.
4. **Curves**:
   - The No Adapt point is placed at x = 0. The measured `TIME.no_adapt.adapt_ms` is about 0.02 ms, not 0.
   - Accuracies are rule (i) seed means from the 45 accuracy runs.
   - The x values for Fixed M and SOP-Cap are per-corruption values (mean of 2 reps).
5. **Main ambiguity (S1/S2 and the curve order)**: the timing adaptation wall-clock is **not monotone in M** in 9 of 15 corruptions. In gaussian_noise and impulse_noise the smallest t is Fixed M=4, not M=2.
   - Spec keys (`AUX.wc*`): following "t 순으로 이은" (connected in t order), I sort the points by t. Extrapolation (S1, and any point outside the range) uses the two points with the lowest or highest t. S2 clips to the lowest-t or highest-t point.
   - Because S2's parenthetical says "t_M2 또는 t_M8의 정확도" (the accuracy at t_M2 or t_M8), I also emit `AUX.wc*_Morder.*` (now spec keys). These keep the polyline in M order (No Adapt, M2, M4, M6, M8), extrapolate with (M2, M4) or (M6, M8), and clip to M2 or M8.
   - The two readings differ by about 0.06–0.15 pp in the means of wc, S2 and wc_total. Both must be matched to the other author's reading before comparing.
6. **S1 is numerically unstable** by construction: SOP-Cap x lies about 120–135 ms below all Fixed-M t values, while the Fixed-M t values differ by only a few ms. Linear extrapolation from the two lowest-t points therefore has a very large lever arm, and the S1 values are very large under both readings. This is a property of the definition, not a computation error.
7. **ANALYTIC**: per-sample cost = view_sop_total (0 when final_M = 0) + M·C_bwd + [M>0]·(4P + sop_proxy_total), with C_bwd and P taken from `analytic_cost.json`. The mean is over all 45,000 samples. On the curve, the SOP-Cap and Fixed-M x values are per-corruption means over 3 seeds × 1000 samples, and No Adapt is at x = 0.

### 2.4 Other
1. **SPACEQ**: runner rule (ii) (silent → 0) − original pred_after == label, seed 0. `agree` counts rows where the runner's rule (ii) prediction equals the original pred_after. `SPACEQ.wlt` uses tolerance 1e-9.
2. **VSOP.ratio**: Σ view_sop_total / Σ final_M·proxy over adapted rows. `run_min` and `run_max` use the same ratio per run.
3. **BWD**:
   - n_l is the conv input element count per image per timestep, from a CPU forward hook. cnn11 = 3072, cnn52 = 32768.
   - B_SOP is defined per sample with r_l = nnz_l/(n_l·T·M). Σ_samples M·B_SOP therefore reduces exactly to Σ_l κ_l·MAC_l·Σnnz_l/n_l, so per-sample and pooled firing rates give the same sums.
   - The reported r_l is the pooled rate Σnnz/(n_l·T·ΣM), as the key description says.
   - F_r uses the 12 conv layers only.
   - `BWD.B_dense` equals `analytic_cost.json` C_bwd_per_view (35,914,383,360).
4. **thr_a / thr_b**: seed 0 only. The paired difference is taken over the 15 corruptions against server4 SOP-Cap 0.20 seed 0.

### 2.5 Tier 2 (final data)
1. **T2G naming** now follows the spec: `T2G.sopcap_rho{K}_minus_m{K}` = BNTT sopcap_rho{K} − BNTT fixed_m{K} (K = 2, 4, 8), 15-corruption unit.
2. **T2H (stream)**:
   - Each run is loaded as one 15,000-row stream. Corruption k (RULES order) is rows k·1000 … k·1000+999.
   - `acc_*` = accuracy over the 15,000 rows per seed, then the mean of 3 seeds.
   - `normsop` = Σ final_M·proxy / Σ 32·proxy over the whole stream per seed, then the mean of 3 seeds.
   - `sopcap_minus_m6` = per segment, seed-mean accuracy of SOP-Cap − seed-mean accuracy of Fixed M=6, then mean/lo/hi (t, df=14) and W/L/T over the 15 segments.
   - `check.*.first1000_identical` = rows among the first 1000 of each seed's stream where both final_M and pred_after equal the Tier 1a gaussian_noise run of the same seed and method (summed over 3 seeds, out of 3000).
   - The labels of every 1000-row block equal the labels of the Tier 1a run of that corruption (all 6 runs).
   - `silent_def.rows` still counts only `runs/r11` and `runs/bntt` (no stream, no timing runs).
3. **`AUX.t_nonmonotone_corruptions`** counts corruptions where t(M) is not non-decreasing over M = 2, 4, 6, 8 (any t(M_{k+1}) < t(M_k)). The equivalent strict-increase check gives the same set (listed in `verify_checks_v5.json`).

### 2.6 Corrected proxy (PROXYC; addendum §1–2)
1. **Matching**:
   - Corrected rows are matched to the existing table by (corruption, sample_index).
   - The table is `phase10b_sop_proxy_sample_log.csv`, using the first 1000 rows of each corruption in file order; sample_index there is 0…999 for every corruption.
   - Run rows are matched by (corruption from the run json, sample_index).
   - Seed-0 p′ is used for all seeds.
2. **Repro and ratios**:
   - `repro.exact` counts rows where `sop_proxy_orig_recomputed == table` exactly (float equality).
   - `median_absrel` is the median of |recomputed/table − 1|.
   - `ratio` (same forward) = `sop_proxy_orig_recomputed / sop_proxy_corrected`.
   - `ratio_table` = table / `sop_proxy_corrected`.
   - Per-sample ratios; mean and numpy linear percentiles over 15,000 samples (all) or 1000 samples (per corruption).
3. **`layer_share.l`** = Σ corr_l / Σ sop_proxy_corrected over 15,000 rows. The 14 per-layer columns sum to p′ on every row (0 mismatches at 1e-6 relative).
4. **NormSOP**:
   - `orig` uses the logged `sop_proxy_total`. It equals the table value on every row of all 45 SOP-Cap runs.
   - `corr` replaces the proxy with p′ and keeps the logged final_M.
   - Both are Σ M·p / Σ 32·p per run, then the mean over 45 runs.
   - The method set is the 22 methods named in the spec keys (Tier 1a/1b/1c ResNet11 runs).
5. **Order**:
   - `order.*` = method names sorted ascending by NormSOP; ties are broken by method name.
   - `n_swapped_pairs` counts pairs (a, b) where (orig_a − orig_b)·(corr_a − corr_b) < 0. A pair is not counted when either difference is within 1e-12 (a tie; for example fixed-M methods have the same NormSOP under both proxies).
6. **Prefix**:
   - For each SOP-Cap 0.20 run: max over t = 1…1000 of cumsum(M·p)/cumsum(32·p), where p = p′ (`corr`) or the logged proxy (`orig`).
   - Then `max` over the 45 runs, `n_over_020` = number of runs with value strictly > 0.20, and `median` (numpy).

### 2.7 EXTRA (addendum §2.5)
1. **`bntt_m{2,4}_minus_noadapt`**: same statistics as the other 15-corruption comparisons. `pc.<c>` = seed-mean difference, rule (i).
2. **`r11s0.*`**:
   - Seed 0 only, rule (ii). The original SPACE run is scored as pred_after == label.
   - `wlt` is [SOP-Cap greater, smaller, equal] with tolerance 1e-9.
   - `acc_ii.*` = mean over the 15 corruptions of seed-0 accuracy.
3. **`rbar.m`** = Σ(M·B_SOP)/(ΣM·B) = Σ_l κ_l·MAC_l·Σnnz_l/n_l / (ΣM·B) over adapted rows of the 45 runs, with B = T·Σκ_l·MAC_l = 35,914,383,360.
4. **Forward decomposition — edges**: the 11 edges are, in order, input→cnn11, lif11→(avgpool, if1)→cnn21+shortcut1, lif21→cnn22, lif2→cnn31+shortcut2, lif31→cnn32, lif3→cnn41+shortcut3, lif41→cnn42, lif4→cnn51 (shortcut4 is AvgPool, no weights), lif51→cnn52, lif5→fc0, lif6→fc1.
5. **Forward decomposition — fan-outs**: I computed them independently from the model's layer shapes as the sum over the edge's weighted targets of C_out·k_h·k_w (conv) or out_features (fc); lif11 → 1152+128 = 1280. They equal the `fanout` field of `fwd_decomp_cpu.json` for all 10 sources, and my n_l equal its `n_l` field.
6. **`fwd_cpu.*`**:
   - Uses only the raw `spikes` and `conv_nnz` fields of `fwd_decomp_cpu.json` plus `F_counter_total` for the identity check.
   - F(edge) = spikes(source) × fan-out.
   - F_r(edge) = Σ over the edge's conv targets of nnz_l·MAC_l/n_l. fc edges have no conv target, so F_r = 0.
7. **Ambiguity: F of input→cnn11.** The view-SOP counter does not count input (Poisson) spikes, and the json has no input spike count, so I set this F to 0. With that choice the sum of edge F equals `F_counter_total` (`counter_equals_parts` = True at 1e-6).
8. **`fwd_log.m`**:
   - Adapted rows of the 45 runs.
   - F is reconstructed only for the seven edges whose source spike count equals the nnz of a target conv: lif21→cnn22, lif2→cnn31, lif31→cnn32, lif3→cnn41, lif41→cnn42, lif4→cnn51, lif51→cnn52. For each, F = Σ nnz(first target) × fan-out.
   - F_r for all 11 edges; it is 0 for the fc edges.
   - `F_total` = Σ view_sop_total.
   - `residual_F` = F_total − Σ of the seven reconstructed F.

### 2.8 S11 (descriptive section 11)
1. **`S11.fam.*`**:
   - Families as given by the coordinator (standard CIFAR-10-C grouping; RULES does not define them): noise = 3 corruptions; blur, weather and digital = 4 each.
   - Statistics are the per-corruption seed-mean differences of SOP-Cap 0.20 (r11 `rank_ensemble_sop_cap_0p20`, BNTT `sopcap_020`) minus the comparator, restricted to the family.
   - The t critical value uses df = n_family − 1 (2 for noise, 3 otherwise).
2. **`S11.acc_ii.*`**: rule (ii) cell accuracy, then the mean of 3 seeds per corruption. `mean` = the mean over 15 corruptions. It equals `T1.*.acc_ii` where both exist (difference < 1e-13).
3. **`S11.trans.*`**:
   - Own pre-adaptation outcome: pred_before, with silent = all 10 logit_b equal to 0. Final outcome: pred_after, with silent = all 10 logit_a equal to 0. Both are scored with the same rule (rule (ii) maps silent to class 0).
   - `n` = count over the 45,000 pooled samples.
   - `mean_M` = the mean of the logged final_M over those samples, including M = 0.
   - The four `n` values sum to 45,000. The r11 SOP-Cap counts equal the `TRANS.*` keys.
4. **`S11.pre.*`**:
   - silent_pct = % of rows with all 10 logit_b equal to 0.
   - hent_pct = % of rows with the logged `entropy_before` ≥ 0.9·ln 10 (≥, float64 comparison of the logged value).
   - Each corruption is averaged over seeds 0–2. `mean` = the mean over 15 corruptions.
   - Data facts (in `verify_checks_v5.json`):
     - No row has a NaN entropy.
     - On every ResNet11 silent pre-adaptation row, the logged entropy_before equals ln 10 (2.30258512…), so silent rows always count as high-entropy.
     - The BNTT runs have no silent pre-adaptation rows.

## 3. Data consistency (see `verify_checks_v5.json`; final run 2026-11-30)
- **Row counts**: the expected row count holds for every file read; `missing_or_incomplete` is empty. This covers:
  - all 1980 v5 cells in `runs/r11` and `runs/bntt` (Tier 1 and Tier 2);
  - the 240 timing runs (300 rows);
  - the 6 stream runs (15,000 rows);
  - the 15 space_orig runs;
  - all reused server4 runs and all past 4090 runs.
- **Labels**: identical to the no_adapt run of the same (corruption, seed) in all 1980 v5 cells. They also match in space_orig, in the past BNTT runs, and in every 1000-row block of the stream runs.
- **final_cost**: equals final_M·sop_proxy_total in every cell.
- **Reuse check**: server4 SOP-Cap 0.20 matches the v5 SOP-Cap 0.20 in final_M and pred_after on all 45 streams (consistent with `reuse45.json`).
- **Silent definition**: logits-all-zero agrees with margin_after == 0 and with the silent_after column on every row (r11 + bntt; also with the timing runs included).
- **view_sops**: the list length equals final_M and the sum equals view_sop_total in the spot-checked cells. **conv_in_nnz**: no adapted row is empty.
- **Corrected proxy**:
  - 15,000 rows; every row matches a table row.
  - The per-layer columns sum to p′.
  - The logged `sop_proxy_total` of the SOP-Cap runs equals the existing table on every row.
  - The recomputed original counter does not reproduce the table exactly on any row (`PROXYC.repro.exact`). The addendum anticipates this, so it is reported, not treated as a data error.
- **`fwd_decomp_cpu.json`**:
  - Its fan-outs and n_l agree with the model definition.
  - Its `F_counter_total` equals the sum of spikes × fan-out.
- **Past BNTT runs** are partial (4090 seed 2: 8–9 cells; s4: 1 cell in seed 0, 7 in seed 2), as the data dictionary says.
- I found nothing else inconsistent.
