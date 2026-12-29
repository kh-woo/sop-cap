# SOP-Cap

Code, pre-registered rule documents and run ledger for the paper

> **Entropy-Ranked Selective Test-Time Adaptation for Spiking Neural Networks under a Cumulative Synaptic Operation Budget**

SOP-Cap decides online which test samples a spiking neural network adapts and with how many augmented views, and keeps
the cumulative spike-driven synaptic operation (SOP) spending at or below a target ratio of full adaptation. It is
built on the test-time adaptation method SPACE ([ethanxyluo/SPACE](https://github.com/ethanxyluo/SPACE)); see `NOTICE`.

Repository: <https://github.com/kh-woo/sop-cap>

The per-sample logs and the SOP lookup tables are in two data archives on Zenodo (<https://doi.org/10.5281/zenodo.25449799>):
`sopcap_logs_v1.tar.xz` (main study) and `sopcap_logs_earlier_v1.tar.xz` (earlier experiments and reused runs).

## Layout

| Path | Content |
|---|---|
| `journal_v5/code/` | Runners of the main study: `run_v5_r11.py` (SNN-ResNet11: SOP-Cap, uniform budgets Fixed M, Random allocation, binary gates), `run_v5_bntt.py` (SNN-VGG9 with BNTT), `run_v5_r11_stream.py` (continuous streams), job generators, queue and ledger tools |
| `journal_v5/analysis/` | `analyze_v5.py` (per-sample logs → `results_v5.json`), `make_report_v5.py` (→ `FINAL_REPORT_v5.md`) |
| `journal_v5/verify/` | `verify_v5.py`, an independent re-computation of every reported value from the per-sample logs |
| `journal_v5/ledger.jsonl` | One record per run: command, code hashes, GPU, software versions, exit status |
| `journal_v5/RULES_*.md`, `journal_salvage/RULES_*.md` | Pre-registered rule documents (R1–R6 and addenda) with their `.sha256` files |
| `journal_salvage/runs_v3/code/` | The earlier runner whose decision functions `run_v5_r11.py` imports unchanged |
| `journal_salvage/*.json`, `journal_salvage/runs_v4_heldout/` | Summaries of the earlier experiments used by four appendix tables; `policy_v4.py` of the saturation extension |
| `SPACE/` | The SPACE files that the runners import (unchanged) and our scripts that live next to them |
| `paper/` | Generators of the tables (`make_tables_v4.py`, `make_tables.py`) and of Figures 2 and 3; `extended_results.pdf` |
| `paper/extended_results.pdf` | The extended results that the paper refers to: the tables and analyses that are not printed in the paper. Its sections and tables are numbered separately from the paper (Section S1–S10, Table S1–S33). |
| `data/` | Place for CIFAR-10-C (not included) |

The rule documents, the report and several comments are written in Korean. The folder names follow the names used in
the rule documents, so that the paths in those documents and in the ledger stay valid.

## Environment

The runs of the paper used Python 3.10, PyTorch 2.8.0 with CUDA 12.8, and NumPy 2.2.5 on one NVIDIA GeForce RTX 3090 Ti.

```bash
git clone https://github.com/kh-woo/sop-cap.git && cd sop-cap
conda create -n sopcap python=3.10 && conda activate sopcap
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` pins the versions of that environment for the packages that the code imports.
The Poisson spike encoding depends on the GPU random stream: the same seed does not reproduce the same spikes on a
different GPU model, so accuracies can differ slightly from the logged ones.

All scripts find the repository root from their own location. Set `SOPCAP_ROOT` to override it.

## Data and checkpoints

- **CIFAR-10-C**: download from <https://zenodo.org/records/2535967> and extract to `data/CIFAR-10-C/` (the `.npy` files).
- **Checkpoints**: the pretrained models are those provided by SPACE. Clone SPACE at commit `950359e` and copy

  ```bash
  git clone https://github.com/ethanxyluo/SPACE.git /tmp/SPACE && git -C /tmp/SPACE checkout 950359e
  cp /tmp/SPACE/cifar10/r11/model_bestT1_cifar10_r11.pth.tar SPACE/cifar10/r11/
  mkdir -p SPACE/cifar10/bntt/modelsave
  cp /tmp/SPACE/cifar10/bntt/modelsave/cifar10vgg9_timestep25_lr0.3_epoch100_leak0.95_bestmodel.pth.tar SPACE/cifar10/bntt/modelsave/
  ```
- **Logs and SOP lookup tables**: download the two data archives from <https://doi.org/10.5281/zenodo.25449799> and extract them into the
  repository root:

  ```bash
  tar -xJf sopcap_logs_v1.tar.xz --strip-components=1
  tar -xJf sopcap_logs_earlier_v1.tar.xz --strip-components=1
  ```

  `sopcap_logs_v1` adds
  `journal_v5/runs/` and the lookup tables under `SPACE/cifar10/*/experiment_logs/`; the controller reads the per-image
  SOP from these tables. `sopcap_logs_earlier_v1` adds the logs of the earlier runs under `journal_salvage/` and
  `SPACE/cifar10/r11/experiment_logs/`.

## Running one stream

```bash
# SOP-Cap at rho = 0.20 on SNN-ResNet11, Gaussian noise, seed 0, first 1,000 images
python journal_v5/code/run_v5_r11.py --corruption gaussian_noise --method rank_ensemble_sop_cap_0p20 --seed 0 \
    --out-csv out/gaussian_noise_sopcap.csv --out-json out/gaussian_noise_sopcap.json --expect-gpu "<name of your GPU>"

# uniform budget of eight views; other methods: no_adapt, fixed_m{2,4,6,8,12,32}, random_alloc,
# sopcap_g_rho{K}, gate_b_rho{K}, random_gate_rho{K} with rho = K/32
python journal_v5/code/run_v5_r11.py --corruption gaussian_noise --method fixed_m8 --seed 0 \
    --out-csv out/gaussian_noise_m8.csv --out-json out/gaussian_noise_m8.json --expect-gpu "<name of your GPU>"
```

The full job lists of the paper are in `journal_v5/jobs/*.jsonl`. They were run through `journal_v5/code/queue_runner.py`
and `ledger_run.py`, which check the GPU against a table at the top of `ledger_run.py`; edit that table for another machine.

## Reproducing the tables and figures

```bash
# tables of the paper from the report (no GPU, standard library only) -> paper/tables/*.tex
python paper/analysis/make_tables_v4.py
python paper/analysis/make_tables.py

# Figures 2 and 3 from paper/figure_data/*.csv (needs matplotlib) -> paper/Figures/
python paper/analysis/make_fig2.py
python paper/analysis/make_fig3.py

# independent verification of every reported value from the per-sample logs (CPU only; needs both data archives)
cd journal_v5 && CUDA_VISIBLE_DEVICES="" python verify/verify_v5.py
```

`journal_v5/verify/verify_v5.py` recomputes every reported value from the per-sample logs without importing the
analysis code. `journal_v5/analysis/analyze_v5.py` and `make_report_v5.py` regenerate `results_v5.json` and
`FINAL_REPORT_v5.md`. Besides `journal_v5/runs/`, these scripts read the logs of the earlier runs (RTX 3090 and
RTX 4090) for the reused runs and the cross-GPU comparison. They run once both data archives are extracted at the
repository root.

## Pre-registration

The hypotheses, comparisons, scoring rules and decision rules were written down before the corresponding results were
seen. Each rule document was hashed when it was fixed, and the paper quotes the first eight digits of the hash.
Check them with `sha256sum`:

| No. | File | sha256 |
|---|---|---|
| R1 | `journal_salvage/RULES_PRE_RESULTS.md` | `67502248622c90401987535c1dac2d2414527106ff3b5e8908a3df7342c89be9` |
| R2 | `journal_salvage/RULES_PRE_RESULTS_v2.md` | `172d6d482c8df2af0e2318355b7b07e6d0a7e70e9f5fe2d337afd67c2b0441f4` |
| R3 | `journal_salvage/RULES_PRE_RESULTS_v3.md` | `ffb2af7d854243e74eff0e1484024b57cfa00f27843b1ee4fa904f8b7a8fe78d` |
| R3-addendum | `journal_salvage/RULES_PRE_RESULTS_v3_bntt_addendum.md` | `a8f99dd11955cb67e1f21e61186e5d239598a411be055d3ed632ca2c67ea37b4` |
| R4 | `journal_salvage/RULES_PRE_RESULTS_v3_server4.md` | `1f8ef12e1ca6c9f9bb300cdadc33fd16fa9ce72d5b8ad4b058a250e8cb945b08` |
| R5 | `journal_salvage/RULES_PRE_RESULTS_v4_heldout.md` | `e9a959f38e9158e82d8976ce643fb603ed4e2f640d9e0c32451daa113e80e542` |
| R6 | `journal_v5/RULES_PRE_RESULTS_v5_journal.md` | `09a303e0520e6aa2fd0433b47b1966ffdd15c2698c255d86bbd325433c107117` |
| R6-addendum | `journal_v5/RULES_ADDENDUM_v5_proxy.md` | `2af440bb8f1e0c6d2b5069b2cebfbcbcf73ce78c7802e9df2afee85c714181ff` |

The pre-registered rule documents are kept exactly as the originals so that their hashes can be verified; they
therefore still contain the host names, paths and GPU identifiers of the machines used. `journal_salvage/runs_v4_heldout/policy_v4.py` is the
policy code fixed by R5 (sha256 `b2f0350f…`). The other files were edited only to remove absolute paths; the edits are
listed in `CHANGES_FROM_ORIGINAL.md`.

## Licence

MIT (see `LICENSE`). The files from SPACE keep the MIT licence of SPACE (`SPACE/LICENSE`, `NOTICE`).
