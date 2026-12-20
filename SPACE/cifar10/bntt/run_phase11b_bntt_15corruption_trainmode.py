# ---------------------------------------------------------------------------------------------
# Part of the SOP-Cap release (MIT License, see LICENSE). This script builds on the SPACE code
# (https://github.com/ethanxyluo/SPACE, commit 950359e, Copyright (c) 2025 Ethan Xinyu LUO, MIT License):
# it imports the SPACE model, data and augmentation modules and follows its test-time adaptation loop.
# See NOTICE at the repository root.
# ---------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import run_phase11a_secondarch_sopcap as base


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "experiment_logs" / "phase11b_bntt_15corruption_sev5_1k_trainmode_sopcap"
DEFAULT_CURATED_DIR = BASE_DIR / "experiment_logs" / "result_m2" / "phase11b_bntt_15corruption_sev5_1k_trainmode_sopcap"
DEFAULT_REP4_TRAINMODE_DIR = BASE_DIR / "experiment_logs" / "phase11a_secondarch_rep4_1k_sopcap_seed0_trainmode"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 11B BNTT 15-corruption 1k train-mode SOP-cap evaluation")
    parser.add_argument("--python-bin", default=str(base.DEFAULT_PYTHON_BIN))
    parser.add_argument("--data-root", default=str(base.DEFAULT_DATA_ROOT))
    parser.add_argument("--checkpoint", default=str(base.DEFAULT_CHECKPOINT))
    parser.add_argument("--r11-phase10a-dir", default=str(base.DEFAULT_R11_PHASE10A_DIR))
    parser.add_argument("--bntt-audit-dir", default=str(base.DEFAULT_BNTT_AUDIT_DIR))
    parser.add_argument("--phase11a-rep4-trainmode-dir", default=str(DEFAULT_REP4_TRAINMODE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=25)
    parser.add_argument("--leak-mem", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--augment-strength", type=int, default=1)
    parser.add_argument("--warmup-min-samples", type=int, default=64)
    parser.add_argument("--warmup-thresholds", default="0.5807385772,1.2338459194,1.8426620960")
    parser.add_argument("--warmup-mode", choices=["fixed", "rank_fallback"], default="fixed")
    parser.add_argument("--adaptation-mode", choices=["train", "original_compatible"], default="train")
    parser.add_argument("--corruptions", nargs="*", default=list(base.EXPECTED_CORRUPTIONS))
    parser.add_argument("--execute-runs", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def progress_paths(output_dir: Path) -> tuple[Path, Path]:
    return output_dir / "phase11b_progress.json", output_dir / "phase11b_progress.log"


def all_job_keys(corruptions: list[str]) -> list[str]:
    return [f"{corruption}::{method}" for corruption in corruptions for method in base.METHODS]


def init_progress_state(corruptions: list[str]) -> dict[str, Any]:
    jobs = all_job_keys(corruptions)
    return {
        "total_jobs": len(jobs),
        "completed_jobs": 0,
        "executed_jobs": 0,
        "reused_jobs": 0,
        "failed_jobs": 0,
        "skipped_jobs": 0,
        "percent_complete": 0.0,
        "current_corruption": None,
        "current_method": None,
        "running_job": None,
        "completed_job_keys": [],
        "failed_job_keys": [],
        "skipped_job_keys": [],
        "pending_job_keys": jobs,
        "last_updated_time": None,
    }


def refresh_progress_state(progress: dict[str, Any], corruptions: list[str]) -> None:
    jobs = all_job_keys(corruptions)
    completed = list(dict.fromkeys(progress.get("completed_job_keys", [])))
    failed = list(dict.fromkeys(progress.get("failed_job_keys", [])))
    skipped = list(dict.fromkeys(progress.get("skipped_job_keys", [])))
    pending = [job for job in jobs if job not in completed and job not in failed and job not in skipped]
    progress["completed_job_keys"] = completed
    progress["failed_job_keys"] = failed
    progress["skipped_job_keys"] = skipped
    progress["pending_job_keys"] = pending
    progress["completed_jobs"] = len(completed)
    progress["failed_jobs"] = len(failed)
    progress["skipped_jobs"] = len(skipped)
    total = len(jobs)
    progress["total_jobs"] = total
    progress["percent_complete"] = 100.0 * len(completed) / total if total else 100.0
    progress["last_updated_time"] = time.strftime("%Y-%m-%d %H:%M:%S")


def load_progress(output_dir: Path, corruptions: list[str]) -> dict[str, Any]:
    json_path, _ = progress_paths(output_dir)
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            progress = json.load(f)
    else:
        progress = init_progress_state(corruptions)
    refresh_progress_state(progress, corruptions)
    return progress


def write_progress(output_dir: Path, progress: dict[str, Any], message: str | None = None) -> None:
    json_path, log_path = progress_paths(output_dir)
    base.save_json(json_path, progress)
    if message:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{progress['last_updated_time']}] {message}\n")


def maybe_copy_rep4_reuse(args: argparse.Namespace, output_dir: Path, corruption: str, method: str) -> bool:
    if args.force:
        return False
    reuse_dir = Path(args.phase11a_rep4_trainmode_dir)
    if not reuse_dir.exists():
        return False
    sop_src = reuse_dir / "sop_proxy_rows" / f"{corruption}_sop_proxy.csv"
    sop_dst = output_dir / "sop_proxy_rows" / f"{corruption}_sop_proxy.csv"
    if sop_src.exists() and not sop_dst.exists():
        sop_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sop_src, sop_dst)

    json_name = f"{corruption}_{method}.json"
    csv_name = f"{corruption}_{method}.csv"
    src_json = reuse_dir / "runs" / json_name
    src_csv = reuse_dir / "sample_logs" / csv_name
    dst_json = output_dir / "runs" / json_name
    dst_csv = output_dir / "sample_logs" / csv_name
    if dst_json.exists() and dst_csv.exists():
        return True
    if not src_json.exists() or not src_csv.exists():
        return False
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_csv, dst_csv)
    payload = json.loads(src_json.read_text(encoding="utf-8"))
    payload["sample_log_path"] = str(dst_csv.resolve())
    payload["reused_from"] = str(src_json.resolve())
    base.save_json(dst_json, payload)
    return True


def build_report(args: argparse.Namespace, per_rows: list[dict[str, Any]], family_rows: list[dict[str, Any]], overall_rows: list[dict[str, Any]]) -> str:
    audit_reference = base.load_bntt_audit_space_reference(Path(args.bntt_audit_dir))
    r11_rows = []
    r11_path = Path(args.r11_phase10a_dir) / "phase10a_overall_summary.csv"
    if r11_path.exists():
        r11_rows = base.read_csv_rows(r11_path)
    rep_rows = [row for row in per_rows if row["corruption"] in base.REPRESENTATIVE_CORRUPTIONS]
    lines = [
        "# Phase 11B BNTT 15-Corruption 1k Train-Mode Report",
        "",
        "## Protocol",
        "",
        f"- Architecture: `bntt` (`SNN_VGG9_BNTT`)",
        f"- Severity: `{args.severity}`",
        f"- Sample scope: first `{args.num_samples}` per corruption",
        f"- Seed: `{args.seed}`",
        f"- Stream order: `original`",
        f"- Requested adaptation mode: `{args.adaptation_mode}`",
        f"- Effective adaptation mode: `{base.normalized_adaptation_mode(args.adaptation_mode)}`",
        f"- num_steps: `{args.num_steps}`",
        f"- leak_mem: `{args.leak_mem}`",
        f"- lr: `{args.lr}`",
        f"- batch_size_adapt: `32`",
        "",
        "## Audit-Based Reason For Train-Mode",
        "",
        "- The BNTT protocol audit confirmed that eval-mode adaptation was a protocol mismatch for BNTT.",
        "- Original BNTT SPACE uses train-mode adaptation inside adaptation.",
        "- Previous eval-mode BNTT Phase 11A outputs should be treated as protocol-debug only and not as final results.",
        "",
        "## Corrected Representative 4-Corruption Results",
        "",
        base.md_table(
            [
                {k: row.get(k) for k in ["corruption", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "net_rescue", "adaptation_mode"]}
                for row in rep_rows
            ],
            ["corruption", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "net_rescue", "adaptation_mode"],
        ) if rep_rows else "(pending run)",
        "",
        "## Corrected SPACE Validation Table",
        "",
    ]
    if audit_reference:
        space_lookup = {row["corruption"]: row for row in per_rows if row["method"] == "repo_style_space"}
        validation_rows = []
        for corruption in base.REPRESENTATIVE_CORRUPTIONS:
            audit_value = audit_reference.get(corruption)
            current_value = base.to_float(space_lookup.get(corruption, {}).get("accuracy"))
            validation_rows.append(
                {
                    "corruption": corruption,
                    "audit_original_main_space": base.fmt(audit_value),
                    "phase11b_trainmode_space": base.fmt(current_value),
                    "difference": base.fmt(current_value - audit_value if current_value is not None and audit_value is not None else None),
                }
            )
        lines.append(base.md_table(validation_rows, ["corruption", "audit_original_main_space", "phase11b_trainmode_space", "difference"]))
    else:
        lines.append("(missing audit reference)")
    lines.extend(
        [
            "",
            "## Per-Corruption Table",
            "",
            base.md_table(
                [{k: row.get(k) for k in ["corruption", "family", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "sop_reduction_vs_space", "avg_time_per_sample", "net_rescue", "adaptation_mode"]} for row in per_rows],
                ["corruption", "family", "method_display", "accuracy", "accuracy_gap_vs_SPACE", "avg_M", "normalized_sop_vs_space", "sop_reduction_vs_space", "avg_time_per_sample", "net_rescue", "adaptation_mode"],
            ) if per_rows else "(pending run)",
            "",
            "## Family Summary",
            "",
            base.md_table(
                [{k: row.get(k) for k in ["family", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]} for row in family_rows],
                ["family", "method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"],
            ) if family_rows else "(pending run)",
            "",
            "## Overall Summary",
            "",
            base.md_table(
                [{k: row.get(k) for k in ["method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"]} for row in overall_rows],
                ["method_display", "mean_accuracy", "mean_accuracy_gap_vs_SPACE", "mean_normalized_sop", "mean_sop_reduction", "mean_avg_M", "mean_runtime", "mean_net_rescue", "num_ge_space", "num_lt_space"],
            ) if overall_rows else "(pending run)",
            "",
            "## Comparison To r11 1k",
            "",
        ]
    )
    if r11_rows and overall_rows:
        r11_lookup = {row["method"]: row for row in r11_rows if row.get("method")}
        compare_rows = []
        for row in overall_rows:
            method = row["method"]
            ref = r11_lookup.get(method, {})
            compare_rows.append(
                {
                    "method_display": row["method_display"],
                    "bntt_mean_accuracy_1k": row.get("mean_accuracy"),
                    "bntt_mean_gap_vs_SPACE_1k": row.get("mean_accuracy_gap_vs_SPACE"),
                    "bntt_mean_normalized_sop_1k": row.get("mean_normalized_sop"),
                    "r11_mean_accuracy_1k": ref.get("mean_accuracy"),
                    "r11_mean_gap_vs_SPACE_1k": ref.get("mean_accuracy_gap_vs_SPACE"),
                    "r11_mean_normalized_sop_1k": ref.get("mean_normalized_sop"),
                }
            )
        lines.append(base.md_table(compare_rows, ["method_display", "bntt_mean_accuracy_1k", "bntt_mean_gap_vs_SPACE_1k", "bntt_mean_normalized_sop_1k", "r11_mean_accuracy_1k", "r11_mean_gap_vs_SPACE_1k", "r11_mean_normalized_sop_1k"]))
    else:
        lines.append("(missing r11 1k reference or pending run)")
    lines.extend(
        [
            "",
            "## Failure Cases",
            "",
            "- Inspect corruptions with strongly negative `accuracy_gap_vs_SPACE` for `SOP-Cap Rank Ensemble @0.20` and `@0.30`.",
            "- Check whether `shot_noise` remains a strong case and whether `fog` remains the main failure case.",
            "- Treat this phase as architecture-sensitivity analysis rather than automatic second-architecture success evidence.",
            "",
            "## Interpretation Constraint",
            "",
            "- Do not make final paper claims automatically from this BNTT run alone.",
            "- Use BNTT as architecture-sensitivity evidence and limitation analysis unless the full pattern is clearly strong.",
        ]
    )
    return "\n".join(lines)


def build_command_files(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    script_path = BASE_DIR / "run_phase11b_bntt_15corruption_trainmode.py"
    cap_sweep_script = BASE_DIR / "run_phase11b_bntt_cap_sweep.py"
    bash_python = base.as_bash_path(args.python_bin)
    script_bash = base.as_bash_path(script_path)
    cap_bash = base.as_bash_path(cap_sweep_script)
    common = (
        f"--python-bin {bash_python} "
        f"--data-root {base.as_bash_path(args.data_root)} "
        f"--checkpoint {base.as_bash_path(args.checkpoint)} "
        f"--r11-phase10a-dir {base.as_bash_path(args.r11_phase10a_dir)} "
        f"--bntt-audit-dir {base.as_bash_path(args.bntt_audit_dir)} "
        f"--phase11a-rep4-trainmode-dir {base.as_bash_path(args.phase11a_rep4_trainmode_dir)} "
        f"--severity {args.severity} "
        f"--num-samples {args.num_samples} "
        f"--seed {args.seed} "
        f"--num-steps {args.num_steps} "
        f"--leak-mem {args.leak_mem} "
        f"--lr {args.lr} "
        f"--augment-strength {args.augment_strength} "
        f"--warmup-min-samples {args.warmup_min_samples} "
        f"--warmup-thresholds {args.warmup_thresholds} "
        f"--warmup-mode {args.warmup_mode} "
        f"--adaptation-mode {args.adaptation_mode}"
    )
    output_bash = base.as_bash_path(output_dir)
    curated_bash = base.as_bash_path(curated_dir)
    run_cmd = f"{bash_python} {script_bash} {common} --output-dir {output_bash} --curated-dir {curated_bash} --execute-runs"
    count_rows = f"[ -f {output_bash}/phase11b_15corruption_run_summary.csv ] && awk 'END{{print NR-1}}' {output_bash}/phase11b_15corruption_run_summary.csv || echo 0"
    failed_jobs = f"{bash_python} -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {{}}; print('\\\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" {output_bash}/phase11b_progress.json"
    cap_cmd = f"{bash_python} {cap_bash} --python-bin {bash_python} --data-root {base.as_bash_path(args.data_root)} --checkpoint {base.as_bash_path(args.checkpoint)} --bntt-audit-dir {base.as_bash_path(args.bntt_audit_dir)} --phase11a-rep4-trainmode-dir {base.as_bash_path(args.phase11a_rep4_trainmode_dir)} --adaptation-mode {args.adaptation_mode} --execute-runs"
    md_lines = [
        "# Phase 11B BNTT 15-Corruption Train-Mode Commands",
        "",
        "## py_compile",
        "",
        "```bash",
        f"{bash_python} -m py_compile {script_bash}",
        f"{bash_python} -m py_compile {cap_bash}",
        "```",
        "",
        "## BNTT 15-Corruption 1k Train-Mode Command",
        "",
        "```bash",
        run_cmd,
        "```",
        "",
        "## Progress Check Commands",
        "",
        "```bash",
        f"tail -f {output_bash}/phase11b_progress.log",
        f"{bash_python} -m json.tool {output_bash}/phase11b_progress.json",
        count_rows,
        failed_jobs,
        f"du -sh {output_bash}",
        "while true; do nvidia-smi; sleep 5; done",
        "```",
        "",
        "## BNTT Fog/Motion Cap Sweep Command",
        "",
        "```bash",
        cap_cmd,
        "```",
    ]
    base.write_text(output_dir / "commands_phase11b_bntt_15corruption_trainmode.md", "\n".join(md_lines))
    run_script = ["#!/usr/bin/env bash", "set -euo pipefail", run_cmd]
    base.write_text(output_dir / "run_phase11b_bntt_15corruption_trainmode.sh", "\n".join(run_script))
    progress_script = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"RAW_DIR=\"{output_bash}\"",
        f"PYTHON_BIN=\"{bash_python}\"",
        "echo '[tail progress log]'",
        "tail -n 20 \"$RAW_DIR/phase11b_progress.log\" || true",
        "echo ''",
        "echo '[pretty progress json]'",
        "$PYTHON_BIN -m json.tool \"$RAW_DIR/phase11b_progress.json\" || true",
        "echo ''",
        "echo '[completed rows]'",
        "[ -f \"$RAW_DIR/phase11b_15corruption_run_summary.csv\" ] && awk 'END{print NR-1}' \"$RAW_DIR/phase11b_15corruption_run_summary.csv\" || echo 0",
        "echo ''",
        "echo '[failed jobs]'",
        "$PYTHON_BIN -c \"import json, sys, pathlib; p=pathlib.Path(sys.argv[1]); d=json.load(p.open('r', encoding='utf-8')) if p.exists() else {}; print('\\\\n'.join(d.get('failed_job_keys', [])) or 'NONE')\" \"$RAW_DIR/phase11b_progress.json\"",
        "echo ''",
        "echo '[folder size]'",
        "du -sh \"$RAW_DIR\"",
        "echo ''",
        "echo '[gpu monitor fallback]'",
        "while true; do nvidia-smi; sleep 5; done",
    ]
    base.write_text(output_dir / "check_phase11b_progress.sh", "\n".join(progress_script))


def curate_outputs(output_dir: Path, curated_dir: Path) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    files = [
        "phase11b_15corruption_report.md",
        "phase11b_15corruption_per_corruption_table.csv",
        "phase11b_15corruption_family_summary.csv",
        "phase11b_15corruption_overall_summary.csv",
        "phase11b_15corruption_space_comparison_summary.csv",
        "commands_phase11b_bntt_15corruption_trainmode.md",
    ]
    for name in files:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, curated_dir / name)
    base.write_text(
        curated_dir / "README.md",
        "\n".join(
            [
                "# Phase 11B BNTT 15-Corruption Train-Mode",
                "",
                "- `phase11b_15corruption_report.md`",
                "- `phase11b_15corruption_per_corruption_table.csv`",
                "- `phase11b_15corruption_overall_summary.csv`",
                "- `phase11b_15corruption_space_comparison_summary.csv`",
                "- `commands_phase11b_bntt_15corruption_trainmode.md`",
            ]
        ),
    )
    base.write_text(
        curated_dir / "source_manifest.md",
        "\n".join(
            [
                "# Phase 11B Source Manifest",
                "",
                f"- Raw output directory: `{output_dir.resolve()}`",
                f"- Curated directory: `{curated_dir.resolve()}`",
                "- Large sample logs remain only in the raw directory.",
            ]
        ),
    )


def run_execution(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)

    progress = load_progress(output_dir, list(args.corruptions))
    write_progress(output_dir, progress, "starting Phase 11B 15-corruption execution")
    checkpoint_path = Path(args.checkpoint)

    all_summary_rows: list[dict[str, Any]] = []
    all_sample_rows: list[dict[str, Any]] = []
    all_sop_rows: list[dict[str, Any]] = []

    for corruption in args.corruptions:
        maybe_copy_rep4_reuse(args, output_dir, corruption, "repo_style_no_adapt")
        maybe_copy_rep4_reuse(args, output_dir, corruption, "repo_style_space")
        maybe_copy_rep4_reuse(args, output_dir, corruption, "online_q50_rank_ensemble")
        maybe_copy_rep4_reuse(args, output_dir, corruption, "rank_ensemble_sop_cap_0p20")
        maybe_copy_rep4_reuse(args, output_dir, corruption, "rank_ensemble_sop_cap_0p30")

        sop_rows = base.compute_sop_proxy_rows(args, corruption, checkpoint_path, output_dir)
        all_sop_rows.extend(sop_rows)

        no_summary, no_rows, no_reused = base.ensure_no_adapt_outputs(args, corruption, sop_rows, output_dir, checkpoint_path)
        if f"{corruption}::repo_style_no_adapt" not in progress["completed_job_keys"]:
            progress["current_corruption"] = corruption
            progress["current_method"] = "repo_style_no_adapt"
            progress["running_job"] = f"{corruption}::repo_style_no_adapt"
            progress["completed_job_keys"].append(f"{corruption}::repo_style_no_adapt")
            if no_reused:
                progress["reused_jobs"] += 1
            else:
                progress["executed_jobs"] += 1
            refresh_progress_state(progress, list(args.corruptions))
            write_progress(output_dir, progress, f"completed {corruption}::repo_style_no_adapt ({'reused' if no_reused else 'executed'})")
        all_summary_rows.append(no_summary)
        all_sample_rows.extend(no_rows)

        for method in ["repo_style_space", "online_q50_rank_ensemble", "rank_ensemble_sop_cap_0p20", "rank_ensemble_sop_cap_0p30"]:
            progress["current_corruption"] = corruption
            progress["current_method"] = method
            progress["running_job"] = f"{corruption}::{method}"
            refresh_progress_state(progress, list(args.corruptions))
            write_progress(output_dir, progress, f"running {corruption}::{method}")
            try:
                if method == "repo_style_space":
                    summary, rows, reused = base.run_space_job(args, corruption, sop_rows, output_dir, checkpoint_path)
                else:
                    summary, rows, reused = base.run_online_job(args, corruption, method, sop_rows, output_dir, checkpoint_path)
                if f"{corruption}::{method}" not in progress["completed_job_keys"]:
                    progress["completed_job_keys"].append(f"{corruption}::{method}")
                    if reused:
                        progress["reused_jobs"] += 1
                    else:
                        progress["executed_jobs"] += 1
                refresh_progress_state(progress, list(args.corruptions))
                write_progress(output_dir, progress, f"completed {corruption}::{method} ({'reused' if reused else 'executed'})")
                all_summary_rows.append(summary)
                all_sample_rows.extend(rows)
            except Exception as exc:
                failed_key = f"{corruption}::{method}"
                if failed_key not in progress["failed_job_keys"]:
                    progress["failed_job_keys"].append(failed_key)
                refresh_progress_state(progress, list(args.corruptions))
                write_progress(output_dir, progress, f"FAILED {failed_key}: {exc}")
                raise

    per_rows = base.add_comparison_fields(all_summary_rows)
    per_rows = sorted(per_rows, key=lambda row: (row["family"], row["corruption"], base.method_sort_key(row["method"])))
    family_rows = base.family_summary_rows(per_rows)
    overall_rows = base.overall_summary_rows(per_rows)
    space_rows = base.space_comparison_rows(per_rows)
    sop_rows_summary = base.sop_summary_rows(per_rows)
    transition_rows = base.transition_rows(per_rows)

    base.write_csv(output_dir / "phase11b_15corruption_run_summary.csv", per_rows)
    base.save_json(output_dir / "phase11b_15corruption_run_summary.json", per_rows)
    base.write_csv(output_dir / "phase11b_15corruption_per_corruption_table.csv", per_rows)
    base.write_csv(output_dir / "phase11b_15corruption_family_summary.csv", family_rows)
    base.write_csv(output_dir / "phase11b_15corruption_overall_summary.csv", overall_rows)
    base.write_csv(output_dir / "phase11b_15corruption_space_comparison_summary.csv", space_rows)
    base.write_csv(output_dir / "phase11b_15corruption_sop_summary.csv", sop_rows_summary)
    base.write_csv(output_dir / "phase11b_15corruption_base_to_final_transition.csv", transition_rows)
    base.write_csv(output_dir / "phase11b_15corruption_sample_log.csv", all_sample_rows)
    base.write_text(output_dir / "phase11b_15corruption_report.md", build_report(args, per_rows, family_rows, overall_rows))
    curate_outputs(output_dir, curated_dir)

    progress["current_corruption"] = None
    progress["current_method"] = None
    progress["running_job"] = None
    refresh_progress_state(progress, list(args.corruptions))
    write_progress(output_dir, progress, "finished Phase 11B 15-corruption execution")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    curated_dir = Path(args.curated_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curated_dir.mkdir(parents=True, exist_ok=True)

    mappings, _ = base.verify_corruption_keys(Path(args.data_root))
    base.write_text(output_dir / "phase11a_architecture_inspection.md", "\n".join(base.architecture_inspection_lines(Path(args.data_root), Path(args.checkpoint))))
    base.write_text(output_dir / "phase11a_corruption_key_mapping.md", "\n".join(base.corruption_mapping_lines(mappings, [])))
    build_command_files(args)
    curate_outputs(output_dir, curated_dir)
    progress = load_progress(output_dir, list(args.corruptions))
    write_progress(output_dir, progress, "prepare-only metadata refreshed")

    if not args.execute_runs:
        return
    run_execution(args)


if __name__ == "__main__":
    main()
