"""Figure data for journal_v4 (the figures themselves are drawn by the user in PowerPoint).

Reads journal_v5/FINAL_REPORT_v5.md through analysis/fr_v5.py and writes:
  fig2_rho_sweep.csv          accuracy (rule (i) and (ii)) vs NormSOP for every method of the sweep over rho
  fig3_per_corruption.csv     per-corruption differences of SOP-Cap (rule (i)) and the side-panel shares
  (fig4_time_accuracy.csv is no longer written: professor decision 2026-12-01 item 6 dropped the optional Figure 4,
   since all its points are the Acc. (i) and adaptation-time columns of Table tab:time; fig4() is kept for reference,
   and the last output is in figure_data/_not_used/)
Usage: python3 figure_data/make_figure_data_v4.py
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
from fr_v5 import load, sha256  # noqa: E402

FR = load()


def row(t, first, **kw):
    T = FR[t]
    r = [x for x in T.rows if x[0] == first and all(x[T.col(k)] == v for k, v in kw.items())]
    assert len(r) == 1, (t, first, kw, len(r))
    return r[0]


def c(t, first, col, **kw):
    return row(t, first, **kw)[FR[t].col(col)]


RHO_DEC = {"2/32": "0.0625", "4/32": "0.125", "6/32": "0.1875", "8/32": "0.25", "12/32": "0.375"}  # professor decision 2026-12-01 (item 4)


def first_num(s):
    return s.replace("**", "").split()[0]


def fig2():
    out = []
    for m, M in (("No Adapt", 0), ("Fixed M=2", 2), ("Fixed M=4", 4), ("Fixed M=6", 6), ("Fixed M=8", 8)):
        out.append(["uniform", m, "", first_num(c("1", m, "NormSOP (최소-최대)")), first_num(c("1", m, "rule (i) (seed SD)")),
                    first_num(c("1", m, "rule (ii) (seed SD)")), f"FR 1 '{m}'"])
    out.append(["uniform", "Fixed M=12", "", "0.3750", c("H1-2", "12/32", "Fixed M 정확도", rule="(i)"),
                c("H1-2", "12/32", "Fixed M 정확도", rule="(ii)"), "FR H1-2 rho=12/32; NormSOP = 12/32 = 0.375 by definition"])
    out.append(["reference", "SPACE (Fixed M=32)", "", "1.0000", first_num(c("1", "SPACE (Fixed M=32)", "rule (i) (seed SD)")),
                first_num(c("1", "SPACE (Fixed M=32)", "rule (ii) (seed SD)")), "FR 1 'SPACE (Fixed M=32)'"])
    out.append(["SOP-Cap g (rho=0.20)", "SOP-Cap 0.20", "0.20", first_num(c("1", "SOP-Cap 0.20", "NormSOP (최소-최대)")),
                first_num(c("1", "SOP-Cap 0.20", "rule (i) (seed SD)")), first_num(c("1", "SOP-Cap 0.20", "rule (ii) (seed SD)")), "FR 1 'SOP-Cap 0.20'"])
    out.append(["random allocation (rho=0.20)", "Random allocation", "0.20", first_num(c("1", "Random allocation", "NormSOP (최소-최대)")),
                first_num(c("1", "Random allocation", "rule (i) (seed SD)")), first_num(c("1", "Random allocation", "rule (ii) (seed SD)")), "FR 1 'Random allocation'"])
    for rho in ("2/32", "4/32", "6/32", "8/32", "12/32"):
        out.append(["SOP-Cap g_rho", f"SOP-Cap g_rho {RHO_DEC[rho]}", RHO_DEC[rho], c("H1-3", rho, "실측 NormSOP"), c("H1-2", rho, "SOP-Cap 정확도", rule="(i)"),
                    c("H1-2", rho, "SOP-Cap 정확도", rule="(ii)"), f"FR H1-2/H1-3 rho={rho}"])
    # gates: accuracy = SOP-Cap g_rho accuracy - (SOP-Cap g_rho - gate); written as the report's per-corruption mean (FR F-3/P-2 mean not given for rule (i)), so we give the difference instead
    for rho in ("2/32", "4/32", "6/32", "8/32", "12/32"):
        t = "H1-4" if rho in ("2/32", "4/32") else "T2-e"
        T = FR[t]
        for comp, name in (("SOP-Cap g_ρ - gate-b", "high-entropy gate"), ("SOP-Cap g_ρ - random gate", "random gate")):
            r = [x for x in T.rows if x[0] == rho and x[1] == comp and x[2] == "(i)"][0]
            acc_i = round(float(c("H1-2", rho, "SOP-Cap 정확도", rule="(i)")) - float(r[T.col("평균 (pp)")]), 2)
            key = {"high-entropy gate": "gate_b_rho", "random gate": "random_gate_rho"}[name] + rho.split("/")[0]
            ii = [x for x in FR["F-3"].rows if x[0] == key]
            acc_ii = ii[0][FR["F-3"].col("평균")] if ii else ""
            out.append([name, f"{name} {RHO_DEC[rho]}", RHO_DEC[rho], r[T.col("비교 대상 NormSOP")], f"{acc_i:.2f}", acc_ii,
                        f"derived: FR H1-2 SOP-Cap acc (i) - FR {t} mean (SOP-Cap - {name}); +-0.01 from rounding"])
    with open(HERE / "fig2_rho_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "method", "rho", "normsop", "acc_rule_i", "acc_rule_ii", "source"])
        w.writerows(out)


def fig3():
    T, S = FR["P-2"], FR["F-5"]
    corr = [r[0] for r in T.rows]
    fam = {k: f for f, ks in {"Noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
                                "Blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
                                "Weather": ["snow", "frost", "fog", "brightness"],
                                "Digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"]}.items() for k in ks}
    with open(HERE / "fig3_per_corruption.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "corruption", "sopcap_minus_fixed_m6", "sopcap_minus_random", "sopcap_minus_space",
                    "noadapt_silent_pct", "noadapt_entropy_ge_0.9ln10_pct", "source"])
        for k in corr:
            g = lambda m: float(c("P-2", k, m))
            w.writerow([fam[k], k, f"{g('SOP-Cap 0.20') - g('Fixed M=6'):+.2f}", f"{g('SOP-Cap 0.20') - g('Random allocation'):+.2f}",
                        f"{g('SOP-Cap 0.20') - g('SPACE (Fixed M=32)'):+.2f}", c("F-5", k, "No Adapt silent"),
                        c("F-5", k, "No Adapt H≥0.9ln10"), "derived from FR P-2 (rule (i), seed means); shares FR F-5"])


def fig4():
    with open(HERE / "fig4_time_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "adaptation_ms_timing", "adaptation_ms_main", "total_ms", "total_p99_ms", "acc_rule_i", "normsop", "source"])
        for m in ("No Adapt", "Fixed M=2", "Fixed M=4", "Fixed M=6", "Fixed M=8", "SOP-Cap 0.20", "gate-b_wc", "random gate_wc"):
            r = row("H2-3", m)
            T = FR["H2-3"]
            if m in ("gate-b_wc", "random gate_wc"):
                acc, ns = c("H2-2", m, "rule (i)"), c("H2-2", m, "NormSOP")
            else:
                acc, ns = first_num(c("1", m, "rule (i) (seed SD)")), first_num(c("1", m, "NormSOP (최소-최대)"))
            w.writerow([m, r[T.col("적응 (T)")], r[T.col("적응 (R)")], r[T.col("총 시간")], r[T.col("총 p99")], acc, ns, "FR H2-3; FR 1 / H2-2"])


if __name__ == "__main__":
    fig2(); fig3()
    print("FINAL_REPORT_v5 sha256", sha256()[:16], "-> fig2_rho_sweep.csv, fig3_per_corruption.csv")
