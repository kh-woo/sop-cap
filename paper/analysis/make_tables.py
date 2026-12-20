"""Generate LaTeX tables for journal_v3 directly from the salvage / rescore JSON files (no hand transcription).

Every table row ends with a LaTeX comment naming the source file and section of every number in that row.
Inputs (read-only):
  SV1 = journal_salvage/salvage_summary.json      (reported in journal_salvage/SALVAGE_REPORT.md)
  SV2 = journal_salvage/salvage_summary_v2.json   (reported in journal_salvage/SALVAGE_REPORT_v2.md)
  RS  = journal_v3/analysis/rescore_v2_summary.json (copy of v2; its net_rescue_pairs_15corr block is wrong and not used here)
  RS3 = journal_v3/analysis/rescore_v3_summary.json (rescore_v3.py: transitions under both rules, gains over No Adapt)
  SV3 = journal_salvage/salvage_summary_v3_{gate,viewsop,bntt,s4_r11}.json (reported in journal_salvage/SALVAGE_REPORT_v3.md)
  V4  = journal_salvage/runs_v4_heldout/v4_summary.json, journal_salvage/v4_dev/candidates.json (reported in journal_salvage/IMPROVE_REPORT_v4.md)
Output: journal_v3/tables/*.tex
"""
import json
from pathlib import Path

from mdpi_tables import mdpi_layout

HERE = Path(__file__).resolve().parent
V2DIR = HERE.parent
SALV = V2DIR.parent / "journal_salvage"
SV1 = json.load(open(SALV / "salvage_summary.json"))
SV2 = json.load(open(SALV / "salvage_summary_v2.json"))
RS = json.load(open(HERE / "rescore_v2_summary.json"))
RS3 = json.load(open(HERE / "rescore_v3_summary.json"))
SV3G = json.load(open(SALV / "salvage_summary_v3_gate.json"))
SV3V = json.load(open(SALV / "salvage_summary_v3_viewsop.json"))
SV3B = json.load(open(SALV / "salvage_summary_v3_bntt.json"))
SV3S = json.load(open(SALV / "salvage_summary_v3_s4_r11.json"))
OUT = V2DIR / "tables"
OUT.mkdir(exist_ok=True)

NAME = {"noadapt": "No Adapt", "m2": "Fixed $M{=}2$", "m4": "Fixed $M{=}4$", "m6": "Fixed $M{=}6$",
        "m8": "Fixed $M{=}8$", "rand": "Random alloc.", "sopcap": "SOP-Cap ($\\rho{=}0.20$)",
        "space": "SPACE ($M{=}32$)", "curve": "Fixed-$M$ curve at $x^*$"}
FAM_ORDER = ["Noise", "Blur", "Weather", "Digital"]
CORR_NAME = {"gaussian_noise": "Gaussian", "shot_noise": "Shot", "impulse_noise": "Impulse", "defocus_blur": "Defocus",
             "glass_blur": "Glass", "motion_blur": "Motion", "zoom_blur": "Zoom", "snow": "Snow", "frost": "Frost",
             "fog": "Fog", "brightness": "Bright.", "contrast": "Contrast", "elastic_transform": "Elastic",
             "pixelate": "Pixel.", "jpeg_compression": "JPEG"}


def f2(x):
    return f"{x:.2f}"


def sg(x, d=2):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def neg(x):
    return str(x).replace("-", "$-$")


def ci(lo, hi, d=2):
    return f"[{sg(lo, d)}, {sg(hi, d)}]"


def mrow(js, rule, m):
    return [r for r in js["methods"][rule] if r["method"] == m][0]


def pair(js, a, b, rule, key="pairs", fam=None):
    for p in js[key]:
        if p["a"] == a and p["b"] == b and p["rule"] == rule and (fam is None or p.get("family") == fam):
            return p
    raise KeyError((a, b, rule, fam))


# journal_v4: this v3 script now writes only the tables that v4 still uses unchanged (preliminary experiments,
# warm-up thresholds re-derived on the server4 RTX 3090, saturation extension). All v5 tables come from make_tables_v4.py.
# tab_10k.tex and tab_severity.tex dropped on 2026-12-01 (professor decision item 5: not referenced in the main text)
# 2026-12-04 (one-column appendix in the 5p layout): tab_d1 and tab_v4_candidates lost their \resizebox, and tab_d1,
# tab_v4_candidates and tab_v4_percorr are set in \footnotesize (8 pt); only the layout changed, not the numbers or the text.
KEEP_V4 = {"tab_d1.tex", "tab_v4_heldout.tex", "tab_v4_candidates.tex", "tab_v4_percorr.tex"}


# 2026-12-05: Korean translation of each caption, per output file, as it appears in the generated table.
# One sentence per "%KO: " line; "%KO-CHECK: " flags English that could be read differently from its intent.
KO = {
    "tab_d1.tex": [
        r"%KO: 워밍업 임계값 민감도(SOP-Cap $\rho{=}0.20$, SNN-ResNet11, 15개 손상 유형 $\times$ 처음 1,000개 이미지, 시드 0만, RTX 3090).",
        r"%KO: $^{\dagger}$소스: shot noise, motion blur, fog.",
        r"%KO: (a) 심각도 5의 Gaussian blur, saturate, spatter, speckle noise; (b) 깨끗한 CIFAR-10 테스트 이미지 처음 1,000개.",
        r"%KO: 임계값은 평가에 포함되지 않는 이미지로부터 원래 절차(온라인 중앙값 엔트로피 경계의 소스 간 75번째 백분위수)로 다시 도출했다.",
        r"%KO: 차이는 같은 GPU와 시드에서 원래 임계값을 쓴 SOP-Cap 대비이며(15개 손상 유형, $t_{0.975,14}$), 시드가 하나이므로 단위 수준과 셀 수준이 일치한다.",
        r"%KO: 마지막 열은 실행마다 처음 64개 예산 중 몇 개가 기준 실행과 달랐는지를 센 것이다(15개 실행의 평균).",
        r"%KO: 원래 소스로 다시 도출한 임계값(RTX 3090)은 머신마다 Poisson 난수 스트림이 다르기 때문에 다른 머신에서 도출된 파일럿 값과 약간 다르며, 다시 도출한 이 값들은 실행에 사용되지 않았다.",
        r"%KO: 이는 결정 규칙이 없는 기술적(descriptive) 비교이다.",
    ],
    "tab_v4_heldout.tex": [
        r"%KO: SNN-ResNet11에서 포화 확장[부록]의 홀드아웃 평가(CIFAR-10-C 심각도 5, 15개 손상 유형 $\times$ 샘플 1,000--1,999 $\times$ 시드 0/1/2)이며, 135개 실행 전부를 NVIDIA RTX PRO 5000(72 GB) 한 대에서 수행했다.",
        r"%KO: 위: 정확도(%; 시드별 15개 손상 평균 세 개에 대한 SD), NormSOP(45개 실행의 평균, 가장 큰 실행, 어떤 실행의 어떤 앞부분에서든 나타난 최댓값), 평균 예산, 적응되지 않은 샘플의 비율.",
        r"%KO: No Adapt는 Fixed $M{=}6$ 실행의 적응 전 예측이다.",
        r"%KO: 굵은 글씨는 각 정확도 열에서 가장 높은 정확도를 나타낸다.",
        r"%KO: 아래: 15개 손상 유형에 대한 대응 차이(시드를 먼저 평균, $t_{0.975,14}$)이며, W/L/T는 손상 유형의 수를 센다.",
        r"%KO: 결정이 있는 두 비교는 정책과 함께 홀드아웃 실행 전에 고정했으며(우월: 하한 $>0$; 비열등: $\ge -0.5$ pp; 입증되지 않음: $<-0.5$ pp), 참조 행은 기술적이다.",
        r"%KO: 이 실행들은 논문의 나머지 부분과 다른 GPU와 다른 샘플을 사용했으므로 서로끼리만 비교한다.",
    ],
    "tab_v4_percorr.tex": [
        r"%KO: 손상 유형별 홀드아웃 결과(샘플 1,000--1,999, 시드 0/1/2 평균, RTX PRO 5000).",
        r'%KO: "Sat"는 SOP-Cap-Sat(C2)를 뜻한다.',
        r'%KO: "sat. frac."은 포화 스위치가 켜져 있던 샘플의 비율이다.',
        r"%KO: 스위치가 한 번도 켜지지 않은 경우 SOP-Cap-Sat은 SOP-Cap과 같은 결정을 내렸고, 둘의 정확도는 동일하다.",
        r"%KO: 차이는 뒤진 경우(losses)를 포함해 모든 손상 유형에 대해 보고한다.",
        r"%KO: 굵은 글씨는 각 행에서 가장 높은 정확도를 나타낸다.",
    ],
    "tab_v4_candidates.tex": [
        r"%KO: 개발 단계의 후보 다섯 개 전부를 샘플 0--999에서 시뮬레이션으로 평가한 결과(15개 손상 유형 $\times$ 시드 0/1/2; 이전 RTX 4090 실행의 로그, CPU만 사용).",
        r"%KO: 모든 후보는 누적 SOP 상한을 $\rho{=}0.20$으로 유지하며, 스위치가 꺼져 있는 동안에는 SOP-Cap과 같이 동작한다.",
        r"%KO: 같은 시뮬레이션에서의 참조 정확도(규칙 (ii) / (i)): Fixed $M{=}6$ 68.03 / 67.90, 시뮬레이션한 SOP-Cap 68.10 / 68.02, 실제 SOP-Cap 68.14 / 68.00.",
        r"%KO: 후보를 시뮬레이션하기 전에 고정한 선택 규칙은 규칙 (ii)에서 점수 $=\min$(Fixed $M{=}6$ 대비 CI 하한, 시뮬레이션한 SOP-Cap 대비 CI 하한)이 가장 큰 후보를 고르며, C2를 선택했다.",
        r"%KO: 이는 이전에 본 데이터에 대한 개발 단계 수치이므로 홀드아웃 주장에 대한 증거가 아니다.",
    ],
}


def add_ko(name, text):
    """insert KO[name] right after the line on which the \\caption{...} argument closes (brace-balanced; LaTeX comments
    inside the caption are skipped). Only comment lines are added; the table itself is unchanged."""
    assert text.count("\\caption{") == 1, name
    i, depth = text.index("\\caption{") + len("\\caption{"), 1
    while depth:
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "%":
            i = text.index("\n", i)
            continue
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    eol = text.index("\n", i) + 1
    return text[:eol] + "".join(k + "\n" for k in KO[name]) + text[eol:]


def write(name, text):
    if name not in KEEP_V4:
        return
    (OUT / name).write_text(mdpi_layout(add_ko(name, text)))   # MDPI float layout (2026-12-20)
    print("wrote", OUT / name)


def bold_max(cells):
    """Bold the cells whose displayed value is the largest (ties: all). Only the leading number is bolded
    ("71.59 (0.06)" -> "\\textbf{71.59} (0.06)"); non-numeric cells (e.g. "n/a") are ignored."""
    def val(s):
        try:
            return float(s.split(" (")[0])
        except ValueError:
            return None
    vals = [val(c) for c in cells]
    top = max(v for v in vals if v is not None)
    out = []
    for c, v in zip(cells, vals):
        if v == top:
            num, sep, rest = c.partition(" (")
            c = f"\\textbf{{{num}}}{sep}{rest}"
        out.append(c)
    return out


def bold_cols(rows, cols):
    """Apply bold_max down each column index in cols of a list of cell lists (in place)."""
    for j in cols:
        for r, c in zip(rows, bold_max([r[j] for r in rows])):
            r[j] = c


# ---------------------------------------------------------------- Table 1: main 15-corruption x 3-seed
cells, srcs = [], []
for m in ["noadapt", "m2", "m4", "m6", "m8", "rand", "sopcap", "space"]:
    ii = mrow(SV2, "ii", m)
    has_i = any(r["method"] == m for r in SV2["methods"]["i"])
    acc_i = f"{f2(mrow(SV2, 'i', m)['acc'])} ({f2(mrow(SV2, 'i', m)['seed_sd'])})" if has_i else "n/a$^{\\dagger}$"
    if m == "noadapt":
        ns, am, m0 = "0", "0", "100.0"
    elif m == "space":
        ns, am, m0 = "1", "32", "0.0"
    else:
        ns, am, m0 = f"{ii['normsop']:.4f}", f"{ii['avg_M']:.3f}", f"{100 * ii['m0_frac']:.1f}"
    cells.append([NAME[m], acc_i, f"{f2(ii['acc'])} ({f2(ii['seed_sd'])})", ns, am, m0])
    srcs.append(f"% src: SALVAGE_REPORT_v2.md §2 row '{m}' (salvage_summary_v2.json methods.i/ii)")
bold_cols(cells, [1, 2])
rows = [" & ".join(c) + " \\\\ " + s for c, s in zip(cells, srcs)]
write("tab_main.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\begin{tabular}{lrrrrr}
\toprule
Method & Acc.\ rule (i) (SD) & Acc.\ rule (ii) (SD) & NormSOP & $\bar M$ & $M{=}0$ (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Main results on CIFAR-10-C severity~5 using the SNN-ResNet11 backbone. Results are averaged over 15 corruption types with the first 1,000 test samples per corruption and seeds 0/1/2, and all runs were performed on one NVIDIA RTX 4090.
Accuracy (\%) is the mean over the 45 (corruption, seed) cells, and SD is the standard deviation of the three seed-wise 15-corruption means.
Rule (i) scores a completely silent output (all ten logits tied) as wrong, while rule (ii) assigns it to class~0 (Section~\ref{sec:setup}).
NormSOP is the adaptation SOP relative to that of SPACE (Eq.~\ref{eq:normalized-sop}), averaged over the 45 runs; for Fixed~$M$, it equals $M/32$ by construction.
$\bar M$ is the mean number of augmented views per sample, and $M{=}0$ is the fraction of samples that were not adapted.
No Adapt is the pre-adaptation prediction of the Fixed $M{=}8$ run with the same seed.
Bold marks the highest accuracy in each column.
$^{\dagger}$The SPACE logs store no logits, so rule (i) is not available for SPACE; the recorded argmax prediction of SPACE coincides with rule (ii). \pending{SPACE under rule (i)}}
\label{tab:main}
\end{table*}
""")

# ---------------------------------------------------------------- Table: paired comparisons
def prow(label, p, verdict="", src=""):
    return (f"{label} & {sg(p['mean15'])} $\\pm$ {f2(p['se15'])} & {ci(p['lo15'], p['hi15'])} & "
            f"{p['wlt15'][0]}/{p['wlt15'][1]}/{p['wlt15'][2]} & {verdict} \\\\ % src: {src}")


g = RS["gain_over_noadapt_ii"]


def grow(label, x, src):
    return (f"{label} & {sg(x['mean'])} $\\pm$ {f2(x['se'])} & {ci(x['lo'], x['hi'])} & "
            f"{int(x['wlt'][0])}/{int(x['wlt'][1])}/{int(x['wlt'][2])} & -- \\\\ % src: {src}")


VERD = {"NON-INFERIOR": "non-inferior", "FAIL": "not shown", "SUPERIOR": "superior",
        "entropy 배정 효과 있음": "effect shown", "효과 확인 안 됨": "not shown"}
lines = [
    grow("SPACE $-$ No Adapt & (ii)", g["space"], "RESCORE_REPORT.md S0 (rescore_v2_summary.json gain_over_noadapt_ii.space); mean/CI equal to -(No Adapt - SPACE) in SALVAGE_REPORT.md §3.2"),
    grow("SOP-Cap $-$ No Adapt & (i)", RS3["gain_over_noadapt"]["i_sopcap"], "rescore_v3_summary.json gain_over_noadapt.i_sopcap"),
    grow("SOP-Cap $-$ No Adapt & (ii)", g["sopcap"], "RESCORE_REPORT.md S0 (gain_over_noadapt_ii.sopcap)"),
    grow("Fixed $M{=}6$ $-$ No Adapt & (i)", RS3["gain_over_noadapt"]["i_m6"], "rescore_v3_summary.json gain_over_noadapt.i_m6"),
    grow("Fixed $M{=}6$ $-$ No Adapt & (ii)", RS3["gain_over_noadapt"]["ii_m6"], "rescore_v3_summary.json gain_over_noadapt.ii_m6"),
    prow("SOP-Cap $-$ SPACE & (ii)", pair(SV2, "sopcap", "space", "ii"), "", "SALVAGE_REPORT_v2.md §3.2 / SALVAGE_REPORT.md §3.2"),
    "\\midrule",
    prow("SOP-Cap $-$ Random & (i)", pair(SV2, "sopcap", "rand", "i"), VERD[pair(SV2, "sopcap", "rand", "i")["verdict"]], "SALVAGE_REPORT_v2.md §3 comparison B"),
    prow("SOP-Cap $-$ Random & (ii)", pair(SV2, "sopcap", "rand", "ii"), VERD[pair(SV2, "sopcap", "rand", "ii")["verdict"]], "SALVAGE_REPORT_v2.md §3 comparison B"),
    "\\midrule",
    prow("SOP-Cap $-$ Fixed $M{=}6$ & (i)", pair(SV2, "sopcap", "m6", "i"), VERD[pair(SV2, "sopcap", "m6", "i")["verdict"]], "SALVAGE_REPORT_v2.md §3 comparison A"),
    prow("SOP-Cap $-$ Fixed $M{=}6$ & (ii)", pair(SV2, "sopcap", "m6", "ii"), VERD[pair(SV2, "sopcap", "m6", "ii")["verdict"]], "SALVAGE_REPORT_v2.md §3 comparison A"),
    prow("SOP-Cap $-$ curve($x^*$) & (i)", pair(SV2, "sopcap", "curve", "i"), "", "SALVAGE_REPORT_v2.md §3.1"),
    prow("SOP-Cap $-$ curve($x^*$) & (ii)", pair(SV2, "sopcap", "curve", "ii"), "", "SALVAGE_REPORT_v2.md §3.1"),
    prow("SOP-Cap $-$ Fixed $M{=}8$ & (i)", pair(SV2, "sopcap", "m8", "i"), "", "SALVAGE_REPORT_v2.md §3.2 (salvage_summary_v2.json pairs sopcap-m8 i)"),
    prow("SOP-Cap $-$ Fixed $M{=}8$ & (ii)", pair(SV2, "sopcap", "m8", "ii"), "", "SALVAGE_REPORT_v2.md §3.2"),
    prow("Fixed $M{=}6$ $-$ SPACE & (ii)", pair(SV2, "m6", "space", "ii"), "", "SALVAGE_REPORT_v2.md §3.2"),
]
write("tab_pairs.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\begin{tabular}{llrrrl}
\toprule
Comparison ($A-B$) & Rule & Mean $\pm$ SE (pp) & 95~\% CI & W/L/T & Pre-registered verdict \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Paired accuracy differences (pp; all runs were performed on the RTX 4090). The unit of analysis is the corruption type: for each of the 15 corruption types, the three seeds were averaged first, and the CI used $t_{0.975,14}$.
W/L/T counts the corruption types with $A>B$, $A<B$, and $A=B$.
The verdicts follow the rules fixed before the results were computed: for Random, ``effect shown'' requires a CI lower bound $>0$;
for Fixed $M{=}6$, ``non-inferior'' requires a CI lower bound $\ge -0.5$~pp, and ``not shown'' is given otherwise.
The curve value linearly interpolates the measured Fixed $M{=}6$ and $M{=}8$ accuracies at $x^*$, the NormSOP of SOP-Cap.
Rows without a verdict are descriptive. \pending{SPACE rows under rule (i)}}
\label{tab:pairs}
\end{table*}
""")

# ---------------------------------------------------------------- Table: family
def fam_rows(rule):
    out = []
    for fam in FAM_ORDER:
        a = pair(SV2, "sopcap", "m6", rule, "families", fam)
        b = pair(SV2, "sopcap", "rand", rule, "families", fam)
        c = pair(SV1, "sopcap", "space", "ii", "families", fam)
        out.append(f"{fam} ({a['n_corr']}) & {sg(a['mean15'])} {ci(a['lo15'], a['hi15'])} & {sg(b['mean15'])} {ci(b['lo15'], b['hi15'])} & "
                   f"{sg(c['mean'])} {ci(c['lo'], c['hi'])} \\\\ % src: SALVAGE_REPORT_v2.md §4.1 rule ({rule}) (SOP-Cap-M6, SOP-Cap-random); SALVAGE_REPORT.md §3.3 rule (ii) (SOP-Cap-SPACE)")
    return out


for rule, fn, lab, cap in (("i", "tab_family.tex", "tab:family", r"rule (i), and rule (ii) for the SPACE column, RTX 4090"),
                           ("ii", "tab_family_ii.tex", "tab:family-ii", r"rule (ii), RTX 4090")):
    write(fn, r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\begin{tabular}{lrrr}
\toprule
Family (\#corr.) & SOP-Cap $-$ Fixed $M{=}6$ & SOP-Cap $-$ Random & SOP-Cap $-$ SPACE """ + ("(rule (ii)) " if rule == "i" else "") + r"""\\
\midrule
""" + "\n".join(fam_rows(rule)) + r"""
\bottomrule
\end{tabular}
\caption{Family-level paired differences (pp, """ + cap + r"""). Each value is the mean over the corruption types of the family after averaging the seeds, with the 95~\% CI using $t$ with $n_{\mathrm{corr}}-1$ degrees of freedom.
Since each family has only three or four corruption types, the intervals are wide; this breakdown is post hoc and descriptive.""" + (r" \pending{SPACE column under rule (i)}" if rule == "i" else "") + r"""}
\label{""" + lab + r"""}
\end{table*}
""")

# ---------------------------------------------------------------- Appendix: per-corruption (rule ii)
pcv2 = {r["corruption"]: r for r in SV2["per_corruption"] if r["rule"] == "ii"}
pci = {r["corruption"]: r for r in SV2["per_corruption"] if r["rule"] == "i"}
ent = {r["corruption"]: r for r in RS["entropy_per_corruption"]}
for rule, fn, lab, src in (("i", "tab_percorr.tex", "tab:percorr", pci), ("ii", "tab_percorr_ii.tex", "tab:percorr-ii", pcv2)):
    cl = []
    keys = ["noadapt", "m2", "m4", "m6", "m8", "rand", "sopcap"] + (["space"] if rule == "ii" else [])
    for fam in FAM_ORDER:
        for c in [k for k, v in src.items() if v["family"] == fam]:
            r, e = src[c], ent[c]
            acc = bold_max([f2(r[k]) for k in keys])
            row = f"{CORR_NAME[c]} & {' & '.join(acc)} & {sg(r['sopcap-m6'])} & {sg(r['sopcap-rand'])}"
            if rule == "ii":
                row += f" & {sg(r['sopcap-space'])}"
            else:
                row += f" & {r['sopcap_ties']} & {100 * e['silent_frac_noadapt']:.1f} & {100 * e['frac_entropy_ge_0.9ln10']:.1f}"
            cl.append(row + f" \\\\ % src: SALVAGE_REPORT_v2.md §4.2 row '{c}' rule ({rule}) (salvage_summary_v2.json per_corruption)" + ("; RESCORE_REPORT.md S4 (silent %, H>=0.9ln10 %)" if rule == "i" else ""))
        cl.append("\\midrule")
    cl = cl[:-1]
    if rule == "i":
        spec, head = "lrrrrrrrrrrrr", r""" & \multicolumn{7}{c}{Accuracy (\%), rule (i), mean of seeds 0/1/2} & \multicolumn{2}{c}{SOP-Cap $-$ (pp)} & \multicolumn{3}{c}{Silent outputs / entropy} \\
\cmidrule(lr){2-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}
Corruption & No Ad. & $M{=}2$ & $M{=}4$ & $M{=}6$ & $M{=}8$ & Rand. & SOP-Cap & $M{=}6$ & Rand. & ties & silent\,\% & $H{\ge}0.9\ln 10$\,\% \\"""
        cap = r"""Per-corruption results under rule (i) (15 corruption types, severity 5, the first 1,000 images, seeds 0/1/2, RTX 4090).
Bold marks the highest accuracy in each row.
``ties'' is the number of SOP-Cap outputs (out of 3,000) with all ten logits tied after the adaptation.
``silent\,\%'' and ``$H{\ge}0.9\ln 10$\,\%'' describe the pre-adaptation (No Adapt) forward pass of the same seeds:
the share of completely silent outputs and the share of samples whose softmax entropy is at least 90~\% of its maximum. \pending{SPACE column}"""
    else:
        spec, head = "lrrrrrrrrrrr", r""" & \multicolumn{8}{c}{Accuracy (\%), rule (ii), mean of seeds 0/1/2} & \multicolumn{3}{c}{SOP-Cap $-$ (pp)} \\
\cmidrule(lr){2-9}\cmidrule(lr){10-12}
Corruption & No Ad. & $M{=}2$ & $M{=}4$ & $M{=}6$ & $M{=}8$ & Rand. & SOP-Cap & SPACE & $M{=}6$ & Rand. & SPACE \\"""
        cap = r"""Per-corruption results under rule (ii) (15 corruption types, severity 5, the first 1,000 images, seeds 0/1/2, RTX 4090).
Bold marks the highest accuracy in each row."""
    write(fn, r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{""" + spec + r"""}
\toprule
""" + head + r"""
\midrule
""" + "\n".join(cl) + r"""
\bottomrule
\end{tabular}
\caption{""" + cap + r"""}
\label{""" + lab + r"""}
\end{table*}
""")

# ---------------------------------------------------------------- Table 3: transitions (15 corr x 3 seeds, rule ii)
TR = {"own": RS3["transitions"]["i_own"], "ref": RS3["transitions"]["ii_ref"]}  # upper block rule (i), SPACE block rule (ii)
tl = []
for m in ["m2", "m4", "m6", "m8", "rand", "sopcap"]:
    t = TR["own"][m]
    tl.append(f"{NAME[m]} & {t['n_adapted']} & {t['CW']} & {t['WC']} & {neg(t['net'])} & {neg(f"{t['net_per_1k_adapted']:.1f}")} & {100 * t['harm_share']:.1f} \\\\ "
              f"% src: rescore_v3_summary.json transitions.i_own.{m}")
tl.append("\\midrule")
t = TR["ref"]["space"]
tl.append(f"SPACE ($M{{=}}32$)$^{{\\ddagger}}$ & {t['n_adapted']} & {t['CW']} & {t['WC']} & {neg(t['net'])} & {neg(f"{t['net_per_1k_adapted']:.1f}")} & {100 * t['harm_share']:.1f} \\\\ "
          f"% src: rescore_v3_summary.json transitions.ii_ref.space")
t = TR["ref"]["sopcap"]
tl.append(f"SOP-Cap ($\\rho{{=}}0.20$)$^{{\\ddagger}}$ & {t['n_adapted']} & {t['CW']} & {t['WC']} & {neg(t['net'])} & {neg(f"{t['net_per_1k_adapted']:.1f}")} & {100 * t['harm_share']:.1f} \\\\ "
          f"% src: rescore_v3_summary.json transitions.ii_ref.sopcap")
write("tab_transition.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Method & Adapted & CW & WC & Net & Net/1k ad. & CW share (\%) \\
\midrule
""" + "\n".join(tl) + r"""
\bottomrule
\end{tabular}}
\caption{Prediction transitions over 45,000 test samples (15 corruption types $\times$ 1,000 samples $\times$ seeds 0/1/2, RTX 4090).
The upper block (rule (i)) counts the transitions between the own pre-adaptation prediction of each method and its post-adaptation prediction; samples with $M_t{=}0$ keep their prediction and contribute no transition.
``Net/1k ad.'' is $(|\mathrm{WC}|-|\mathrm{CW}|)$ per 1,000 adapted samples, and ``CW share'' is $|\mathrm{CW}|/(|\mathrm{CW}|+|\mathrm{WC}|)$.
$^{\ddagger}$Rule (ii). Since the SPACE logs do not store the pre-adaptation prediction, these two rows used the No Adapt prediction of an independent forward pass (same seed) as the reference; this reference also counts the Poisson re-encoding flips, including those on samples that SOP-Cap did not adapt. \pending{SPACE with its own initial prediction, rule (i)}}
\label{tab:transition}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: avg M by transition type (own-gate)
al = []
for m in ["rand", "sopcap"]:
    a = TR["own"][m]["avgM"]
    al.append(f"{NAME[m]} & {a['CC']:.2f} & {a['CW']:.2f} & {a['WC']:.2f} & {a['WW']:.2f} \\\\ % src: rescore_v3_summary.json transitions.i_own.{m}.avgM")
write("tab_budget_transition.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\begin{tabular}{lrrrr}
\toprule
Method & CC & CW & WC & WW \\
\midrule
""" + "\n".join(al) + r"""
\bottomrule
\end{tabular}
\caption{Average adaptation budget $\bar M$ by transition type (own pre-adaptation prediction, rule (i), 45,000 samples, RTX 4090). Random allocation used the same multiset of budgets as SOP-Cap.}
\label{tab:budget-transition}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: 10k seed 0
P = RS["phase10b_10k_seed0"]
K10 = [("repo_style_no_adapt", "No Adapt"), ("repo_style_space", "SPACE"), ("online_q50_rank_ensemble", "Online Q50 (no cap)"),
       ("rank_ensemble_sop_cap_0p20", "SOP-Cap ($\\rho{=}0.20$)"), ("rank_ensemble_sop_cap_0p30", "SOP-Cap ($\\rho{=}0.30$)")]
kc, ks = [], []
for k, lab in K10:
    v = P["methods"][k]
    gap = v["ii"] - P["methods"]["repo_style_space"]["ii"]
    ties = "--" if v["ties_after"] is None else str(v["ties_after"])
    kc.append([lab, f2(v['logged']), f2(v['ii']), sg(gap), f"{v['normsop']:.4f}", f"{v['avg_M']:.3f}", ties])
    ks.append(f"% src: RESCORE_REPORT.md S2 (rescore_v2_summary.json phase10b_10k_seed0.methods.{k}); logged column = original scoring")
bold_cols(kc, [1, 2])
kl = [" & ".join(c) + " \\\\ " + s for c, s in zip(kc, ks)]
write("tab_10k.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Method & Logged & Rule (ii) & $\Delta$SPACE (ii) & NormSOP & $\bar M$ & Ties \\
\midrule
""" + "\n".join(kl) + r"""
\bottomrule
\end{tabular}}
\caption{Preliminary single-seed run with 10,000 images per corruption type (15 corruption types, severity 5, seed 0, GPU not recorded).
``Logged'' is the original scoring of the scripts, in which the budget runner and the SPACE script resolved completely silent outputs differently; ``Rule (ii)'' scores the same per-sample logs with the silent outputs assigned to class~0 for all methods.
``Ties'' counts the silent outputs out of 150,000. Since only a single seed was used, no confidence interval is available. Bold marks the highest accuracy in each column.}
\label{tab:10k}
\end{table}
""")
fl = []
for fam in FAM_ORDER:
    s = P["family"]["repo_style_space"][fam]
    c = P["family"]["rank_ensemble_sop_cap_0p20"][fam]
    acc = bold_max([f2(s['ii']), f2(c['logged']), f2(c['ii'])])
    fl.append(f"{fam} & {' & '.join(acc)} & {sg(c['logged'] - s['logged'])} & {sg(c['ii'] - s['ii'])} \\\\ "
              f"% src: RESCORE_REPORT.md S2 (phase10b_10k_seed0.family); logged = original scoring")
write("tab_10k_family.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Family & SPACE & Cap logged & Cap (ii) & Gap logged & Gap (ii) \\
\midrule
""" + "\n".join(fl) + r"""
\bottomrule
\end{tabular}}
\caption{Family-level accuracy of the preliminary 10k seed-0 run (SOP-Cap $\rho{=}0.20$ vs.\ SPACE, GPU not recorded). The accuracy of SPACE is identical under both scorings. Gap denotes the difference between SOP-Cap and SPACE in~pp. Under the common tie rule, the Digital-family gain of the logged scoring disappears. Bold marks the highest accuracy in each row.}
\label{tab:10k-family}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: severity sweep
Q = RS["phase12b_severity_seed0"]["per_severity"]
def q(sev, m, k):
    return [r for r in Q if r["severity"] == sev and r["method"] == m][0][k]
sl = []
avg = {m: 0.0 for m in ["repo_style_no_adapt", "repo_style_space", "rank_ensemble_sop_cap_0p20", "rank_ensemble_sop_cap_0p30"]}
avgn = {m: 0.0 for m in ["rank_ensemble_sop_cap_0p20", "rank_ensemble_sop_cap_0p30"]}
for sev in range(1, 6):
    for m in avg:
        avg[m] += q(sev, m, "ii") / 5
    for m in avgn:
        avgn[m] += q(sev, m, "normsop") / 5
    acc = bold_max([f2(q(sev, m, "ii")) for m in avg])
    sl.append(f"{sev} & {' & '.join(acc)} & "
              f"{q(sev, 'rank_ensemble_sop_cap_0p20', 'normsop'):.4f} & {q(sev, 'rank_ensemble_sop_cap_0p30', 'normsop'):.4f} \\\\ "
              f"% src: RESCORE_REPORT.md S3 (phase12b_severity_seed0.per_severity, severity {sev}, rule ii)")
sl.append("\\midrule")
sl.append(f"Avg. & {' & '.join(bold_max([f2(v) for v in avg.values()]))} & {avgn['rank_ensemble_sop_cap_0p20']:.4f} & {avgn['rank_ensemble_sop_cap_0p30']:.4f} \\\\ "
          f"% src: mean of the five rows above (computed in make_tables.py)")
write("tab_severity.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{crrrrrr}
\toprule
Sev. & No Adapt & SPACE & Cap 0.20 & Cap 0.30 & NSOP 0.20 & NSOP 0.30 \\
\midrule
""" + "\n".join(sl) + r"""
\bottomrule
\end{tabular}}
\caption{Preliminary severity sweep, scored with rule (ii). Each severity test utilized the first 1,000 samples per corruption and severity over 15 corruption types with seed 0 only (GPU not recorded). Accuracy is reported in \%. Since only a single seed was used, differences of a few tenths of a point are within the seed-to-seed variation observed in Table~\ref{tab:main}. Bold marks the highest accuracy in each row.}
\label{tab:severity}
\end{table}
""")

# =====================================================================================================
# v3 baselines (SALVAGE_REPORT_v3.md). GPU is part of every row: RTX 4090 = server2, RTX 3090 = server4.
# Comparisons never mix GPUs (RULES_PRE_RESULTS_v3_server4.md §1) except the rows labelled "GPU-mixed".
# =====================================================================================================
def flip(p):
    """B - A from a reported A - B row: negate mean and CI bounds, swap wins/losses (pure sign change)."""
    q = dict(p)
    for k in ("15", "45"):
        if f"mean{k}" in p:
            q[f"mean{k}"], q[f"lo{k}"], q[f"hi{k}"] = -p[f"mean{k}"], -p[f"hi{k}"], -p[f"lo{k}"]
            w_, l_, t_ = p[f"wlt{k}"]
            q[f"wlt{k}"] = [l_, w_, t_]
    return q


def dci(p, d=2):
    return f"{sg(p['mean15'], d)} {ci(p['lo15'], p['hi15'], d)}"


def wlt(p):
    return "/".join(str(int(x)) for x in p["wlt15"])


def pairs_of(js, key="pairs"):
    return js[key] if isinstance(js, dict) and key in js else js


def find(lst, a, b, rule):
    for p in lst:
        if p["a"] == a and p["b"] == b and p["rule"] == rule:
            return p
    raise KeyError((a, b, rule))


VD = {"SUPERIOR": "superior", "NON-INFERIOR": "non-inferior", "FAIL": "not shown",
      "entropy 배정 효과 있음": "effect shown", "효과 확인 안 됨": "not shown"}


def verdict2(pi, pii):
    a, b = VD[pi["verdict"]], VD[pii["verdict"]]
    return f"{a} (i, ii)" if a == b else f"(i) {a}; (ii) {b}"


G = SV3G["methods"]
S4 = SV3S["methods"]
sc4090_ns = G["sopcap"]["normsop"]
sc3090_ns = S4["sc20"]["normsop"]
bl = []
# --- RTX 4090 block
for key, lab, srcrow in (("glow", "Gate (a): low-entropy, $M{=}8$", "§1.3 row G-low"),
                         ("ghigh", "Gate (b): high-entropy, $M{=}8$", "§1.3 row G-high")):
    pi, pii = find(SV3G["pairs"], "sopcap", key, "i"), find(SV3G["pairs"], "sopcap", key, "ii")
    m = G[key]
    bl.append(f"{lab} & 4090 & {m['normsop']:.4f} ({m['normsop_run_max']:.4f}) & {sc4090_ns:.4f} & {dci(pi)} & {dci(pii)} & {wlt(pi)} & {verdict2(pi, pii)} \\\\ "
              f"% src: SALVAGE_REPORT_v3.md §1.2 (NormSOP mean, run max) and {srcrow} (salvage_summary_v3_gate.json pairs sopcap-{key})")
pi, pii = pair(SV2, "sopcap", "m6", "i"), pair(SV2, "sopcap", "m6", "ii")
bl.append(f"Fixed $M{{=}}6$ & 4090 & 0.1875 (0.1875) & {sc4090_ns:.4f} & {dci(pi)} & {dci(pii)} & {wlt(pi)} & {verdict2(pi, pii)} \\\\ "
          f"% src: SALVAGE_REPORT_v2.md §2 (NormSOP) and §3 comparison A (salvage_summary_v2.json pairs sopcap-m6)")
pi, pii = pair(SV2, "sopcap", "rand", "i"), pair(SV2, "sopcap", "rand", "ii")
rns = mrow(SV2, "ii", "rand")["normsop"]
bl.append(f"Random allocation & 4090 & {rns:.4f} (--) & {sc4090_ns:.4f} & {dci(pi)} & {dci(pii)} & {wlt(pi)} & {verdict2(pi, pii)} \\\\ "
          f"% src: SALVAGE_REPORT_v2.md §2 (NormSOP; run max not reported) and §3 comparison B (pairs sopcap-rand)")
bl.append("\\midrule")
# --- RTX 3090 block (SOP-Cap reference = SOP-Cap 0.20 re-run on the RTX 3090)
pi, pii = find(SV3S["d3"]["pairs"], "sc20", "view", "i"), find(SV3S["d3"]["pairs"], "sc20", "view", "ii")
m = S4["view"]
bl.append(f"View cap ($\\rho{{=}}0.20$, cost in views)$^{{\\S}}$ & 3090 & {m['normsop']:.4f} ({m['normsop_run_max']:.4f}) & {sc3090_ns:.4f} & {dci(pi)} & {dci(pii)} & {wlt(pi)} & {verdict2(pi, pii)} \\\\ "
          f"% src: SALVAGE_REPORT_v3.md §4.2 (method table; judged comparison; cost mismatch -0.0133) (salvage_summary_v3_s4_r11.json d3)")
for key, lab in (("q50", "Online Q50 (no cap)"),):
    pi, pii = flip(find(SV3S["b16"]["pairs"], key, "sc20", "i")), flip(find(SV3S["b16"]["pairs"], key, "sc20", "ii"))
    m = S4[key]
    bl.append(f"{lab} & 3090 & {m['normsop']:.4f} ({m['normsop_run_max']:.4f}) & {sc3090_ns:.4f} & {dci(pi)} & {dci(pii)} & {wlt(pi)} & descriptive \\\\ "
              f"% src: SALVAGE_REPORT_v3.md §4.3 method table and row '{key} - SOP-Cap 0.20' with the sign flipped (SOP-Cap 0.20 - {key}; W/L swapped)")
write("tab_baselines.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrl}
\toprule
 & & \multicolumn{2}{c}{NormSOP} & \multicolumn{2}{c}{SOP-Cap ($\rho{=}0.20$) $-$ comparator (pp) [95~\% CI]} & & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Comparator & GPU & comparator (run max) & SOP-Cap & rule (i) & rule (ii) & W/L/T (i) & Decision \\
\midrule
""" + "\n".join(bl) + r"""
\bottomrule
\end{tabular}}
\caption{Summary of the baseline comparisons for SOP-Cap ($\rho{=}0.20$) on SNN-ResNet11 (CIFAR-10-C, severity 5, 15 corruption types $\times$ the first 1,000 images $\times$ seeds 0/1/2).
Each difference is SOP-Cap minus the comparator, computed per corruption type after averaging the seeds, with a 95~\% CI from $t_{0.975,14}$; W/L/T counts the corruption types.
Every comparison used the runs from one GPU: the upper block compares with the SOP-Cap runs on the RTX 4090, and the lower block with SOP-Cap re-run on the RTX 3090 (the same SOP-Cap configuration differs between the two GPUs by $-0.01$~pp under rule (i); Section~\ref{sec:setup}).
NormSOP is the mean over the 45 runs, with the largest single-run value in parentheses (``--'': not reported).
The decisions were fixed before the results were computed: ``superior'' = CI lower bound $>0$; ``non-inferior'' = lower bound $\ge -0.5$~pp; ``not shown'' = lower bound $< -0.5$~pp; for Random, ``effect shown'' = lower bound $>0$.
The gates adapted a sample with $M{=}8$ views if its online entropy rank was below 0.7917 (a) or above $1-0.8172$ (b); the fractions were set before the runs so that the simulated NormSOP matched that of SOP-Cap.
Online Q50 was compared descriptively, without a decision rule.
$^{\S}$The same controller with the cost counted in views ($C_t=M_t$, budget $0.20\cdot 32$ views per sample); its NormSOP is more than 0.01 lower than that of SOP-Cap (pre-registered ``cost mismatch'' flag).}
\label{tab:baselines}
\end{table*}
""")

# ---------------------------------------------------------------- Appendix: BNTT (VGG9), three seeds
BM = SV3B["main"]["methods"]
BX = SV3B["mixed"]["methods"]
bnc, bns = [], []
for k, lab in (("noadapt", "No Adapt"), ("m4", "Fixed $M{=}4$"), ("m6", "Fixed $M{=}6$"), ("m8", "Fixed $M{=}8$"),
               ("sopcap", "SOP-Cap ($\\rho{=}0.20$)"), ("space", "SPACE ($M{=}32$)")):
    m, x = BM[k], BX[k]
    ns = "0" if k == "noadapt" else f"{m['normsop']:.4f}"
    am = "0" if k == "noadapt" else (f"{m['avg_M']:.3f}" if k == "sopcap" else str(m["avg_M"]))
    m0 = "100.0" if k == "noadapt" else f"{100 * m['m0_frac']:.1f}"
    bnc.append([lab, f"{f2(m['ii'])} ({f2(m['seed_sd_ii'])})", ns, am, m0, f2(x['ii'])])
    bns.append(f"% src: SALVAGE_REPORT_v3.md §3.2 (RTX 4090, 38 cells) and §3.7 (GPU-mixed 45 cells, last column) (salvage_summary_v3_bntt.json main/mixed.methods.{k})")
bold_cols(bnc, [1, 5])
bnl = [" & ".join(c) + " \\\\ " + s for c, s in zip(bnc, bns)]
write("tab_bntt.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
 & \multicolumn{4}{c}{RTX 4090, 38 cells (main)} & GPU-mixed \\
\cmidrule(lr){2-5}\cmidrule(lr){6-6}
Method & Acc.\ (SD) & NormSOP & $\bar M$ & $M{=}0$ (\%) & Acc.\ (45 cells) \\
\midrule
""" + "\n".join(bnl) + r"""
\bottomrule
\end{tabular}}
\caption{Architecture sensitivity on BNTT (SNN-VGG9) using CIFAR-10-C severity 5 with the first 1,000 samples for each of the 15 corruption types and seeds 0/1/2. The main analysis used the 38 (corruption, seed) cells in which all six methods finished on the RTX 4090 (seed 2 is missing for frost, fog, brightness, contrast, elastic transform, pixelate, and JPEG); the accuracy is the mean over the corruption types of the available seeds, and SD is computed over the seed-0 and seed-1 15-corruption means. Since no silent outputs occurred, rules (i), (ii), and the logged scoring coincide. The last column fills the seven missing cells with the RTX 3090 runs of all six methods (supplementary). Bold marks the highest accuracy in each accuracy column.}
\label{tab:bntt}
\end{table}
""")
bpl = []
for a, b, lab, judged in (("sopcap", "m6", "SOP-Cap $-$ Fixed $M{=}6$", True), ("sopcap", "curve", "SOP-Cap $-$ curve($x^*$)", False),
                          ("sopcap", "m8", "SOP-Cap $-$ Fixed $M{=}8$", False), ("sopcap", "m4", "SOP-Cap $-$ Fixed $M{=}4$", False),
                          ("sopcap", "space", "SOP-Cap $-$ SPACE", False), ("m6", "noadapt", "Fixed $M{=}6$ $-$ No Adapt", False),
                          ("space", "noadapt", "SPACE $-$ No Adapt", False)):
    p, pi_ = find(SV3B["main"]["pairs"], a, b, "ii"), find(SV3B["main"]["pairs"], a, b, "i")
    v = verdict2(pi_, p) if judged else "--"
    bpl.append(f"{lab} & 4090 & {sg(p['mean15'])} $\\pm$ {f2(p['se15'])} & {ci(p['lo15'], p['hi15'])} & {wlt(p)} & {sg(p['mean45'])} {ci(p['lo45'], p['hi45'])} & {v} \\\\ "
               f"% src: SALVAGE_REPORT_v3.md §3.3/§3.4 (RTX 4090, 15 units df=14; 38 cells df=37) (salvage_summary_v3_bntt.json main.pairs {a}-{b} ii)")
bpl.append("\\midrule")
p = find(SV3B["mixed"]["pairs"], "sopcap", "m6", "ii")
bpl.append(f"SOP-Cap $-$ Fixed $M{{=}}6$ & mixed & {sg(p['mean15'])} $\\pm$ {f2(p['se15'])} & {ci(p['lo15'], p['hi15'])} & {wlt(p)} & {sg(p['mean45'])} {ci(p['lo45'], p['hi45'])} & (supplementary) \\\\ "
           f"% src: SALVAGE_REPORT_v3.md §3.7 (GPU-mixed, 45 cells df=44) (salvage_summary_v3_bntt.json mixed.pairs sopcap-m6 ii)")
write("tab_bntt_pairs.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\begin{tabular}{llrrrrl}
\toprule
Comparison ($A-B$) & GPU & Mean $\pm$ SE (pp) & 95~\% CI & W/L/T & Cell level [95~\% CI] & Pre-registered decision \\
\midrule
""" + "\n".join(bpl) + r"""
\bottomrule
\end{tabular}
\caption{Paired differences on SNN-VGG9 with BNTT. The main unit is the corruption type (15 corruption types; seeds averaged where available; $t_{0.975,14}$). The cell level uses the 38 (corruption, seed) cells on the RTX 4090 ($t_{0.975,37}$), or the 45 cells in the GPU-mixed row ($t_{0.975,44}$). The decision for SOP-Cap $-$ Fixed $M{=}6$ follows the ResNet11 rule (non-inferior if the CI lower bound is $\ge -0.5$~pp); the other rows are descriptive. The curve value interpolates Fixed $M{=}6$ and $M{=}8$ at the NormSOP of SOP-Cap ($x^*=0.1985$).}
\label{tab:bntt-pairs}
\end{table*}
""")

# ---------------------------------------------------------------- Appendix: measured SOP of augmented views
VO = SV3V["overall"]
vl = []
for k, lab in (("r_M8", "$r_{M8}$"), ("r_view", "$r_{\\mathrm{view}}$"),
               ("r_all32", "$r_{32}$"), ("r_orig", "$r_{\\mathrm{orig}}$")):
    r = VO[k]
    vl.append(f"{lab} & {r['n']:,} & {r['mean']:.3f} & {r['median']:.3f} & {r['sd']:.3f} & {r['p5']:.3f} & {r['p95']:.3f} & {r['pooled']:.3f} \\\\ "
              f"% src: SALVAGE_REPORT_v3.md §2.2 overall table row {k} (salvage_summary_v3_viewsop.json overall.{k})")
CO = SV3V["cost_order"]["overall"]
cl2 = []
for k, lab in (("sopcap", "SOP-Cap ($\\rho{=}0.20$)"), ("m6", "Fixed $M{=}6$"), ("rand", "Random allocation")):
    r = CO[k]
    cl2.append(f"{lab} & {r['avg_M']:.3f} & {r['P_proxy']:.4f} & {r['Q_measured']:.4f} & {r['Q_measured'] / r['P_proxy']:.3f} \\\\ "
               f"% src: SALVAGE_REPORT_v3.md §2.3 table row {k} (Q/P column) (salvage_summary_v3_viewsop.json cost_order.overall.{k})")
write("tab_viewsop.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
Ratio & $n$ & Mean & Median & SD & p5 & p95 & Pooled \\
\midrule
""" + "\n".join(vl) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrr}
\toprule
Method (seed-0 budgets) & $\bar M$ & $P$ (proxy) & $Q$ (measured) & $Q/P$ \\
\midrule
""" + "\n".join(cl2) + r"""
\bottomrule
\end{tabular}}
\caption{Measured forward SOP of the augmented views versus the proxy (SNN-ResNet11, 15 corruption types $\times$ the first 100 images, seed 0, RTX 4090). Top: ratios of the measured SOP to the proxy $\widehat{\mathrm{SOP}}(x_t)$ per image for the mean of views 0--7 ($r_{M8}$) and of all 32 views ($r_{32}$), per single view ($r_{\mathrm{view}}$, views 0--7), and for the original image re-measured with a fresh Poisson encoding ($r_{\mathrm{orig}}$); ``pooled'' is $\sum$measured$/\sum$proxy. Bottom: normalized adaptation cost of the budgets that each method logged on the same 1,500 images, computed with the proxy ($P$) and with the measured view SOPs ($Q$, denominator: the measured SOP of all 32 views). The measured views were freshly drawn AugMix views, not the views used in the runs, and the backward pass was not included. Since 64 of the 100 images are in the warm-up, the ordering at the bottom does not hold for the full streams, where the proxy cost of SOP-Cap (0.1979) is higher than that of Fixed $M{=}6$ (0.1875). \pending{Full-stream measurement}}
\label{tab:viewsop}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: warm-up threshold sensitivity (D-1)
TS = SV3S["d1_thresholds"]["sets"]
dl = []
dl.append(f"Original (pilot)$^{{\\dagger}}$ & 0.5807 & 1.2338 & 1.8427 & -- & -- & -- \\\\ "
          f"% src: SALVAGE_REPORT_v3.md §4.4 threshold table row '원래 값' (values used in all main runs)")
o = TS["orig"]["tau"]
dl.append(f"\\twoline{{Original sources,}}{{re-derived$^{{\\dagger}}$}} & {o[0]:.4f} & {o[1]:.4f} & {o[2]:.4f} & -- & -- & -- \\\\ "
          f"% src: SALVAGE_REPORT_v3.md §4.4 row 'orig (3090 재유도)' (not used for runs; report only)")
for key, lab, srcs in (("a", "\\twoline{(a) four unused}{CIFAR-10-C corruptions}", ""), ("b", "\\twoline{(b) clean CIFAR-10}{test images}", "")):
    t = TS[key]["tau"]
    d = SV3S[f"d1{key}"]
    pi, pii = find(d["pairs"], f"d1{key}", "sc20", "i"), find(d["pairs"], f"d1{key}", "sc20", "ii")
    f64 = d["first64_final_M_changed"]
    tfmt = (lambda x: f"{x:.4f}") if key == "a" else (lambda x: "{}\\times10^{{{}}}".format(*f"{x:.1e}".split("e")).replace("{-0", "{-"))
    dl.append(f"{lab} & ${tfmt(t[0])}$ & ${tfmt(t[1])}$ & ${tfmt(t[2])}$ & {sg(pi['mean15'], 3)} {ci(pi['lo15'], pi['hi15'])} & {sg(pii['mean15'], 3)} {ci(pii['lo15'], pii['hi15'])} & {f64['mean']:.1f} ({f64['min']}--{f64['max']}) \\\\ "
              f"% src: SALVAGE_REPORT_v3.md §4.4 threshold table and τ_{key} difference table (seed 0, RTX 3090) and 'first 64' line (salvage_summary_v3_s4_r11.json d1{key})")
write("tab_d1.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\toprule
 & & & & \multicolumn{2}{c}{$\tau$ set $-$ original (pp) [95~\% CI]} & First-64 budgets \\
\cmidrule(lr){5-6}
Threshold set & $\tau_0$ & $\tau_1$ & $\tau_2$ & rule (i) & rule (ii) & changed (min--max) \\
\midrule
""" + "\n".join(dl) + r"""
\bottomrule
\end{tabular}
\caption{Warm-up threshold sensitivity (SOP-Cap $\rho{=}0.20$, SNN-ResNet11, 15 corruption types $\times$~the first 1,000 images, seed 0 only, RTX 3090). $^{\dagger}$Sources: shot noise, motion blur, and fog. (a) Gaussian blur, saturate, spatter, and speckle noise at severity 5; (b) the first 1,000 clean CIFAR-10 test images. The thresholds were re-derived with the original procedure (75th percentile over the sources of the online-median entropy boundaries) from images that are not part of the evaluation. The differences are relative to SOP-Cap with the original thresholds on the same GPU and seed (15 corruption types, $t_{0.975,14}$); with one seed, the unit and cell levels coincide. The last column counts, per run, how many of the first 64 budgets differed from the reference run (mean over 15 runs). The re-derived original-source thresholds (RTX 3090) differ slightly from the pilot values, which were derived on another machine, since the Poisson random stream differs between machines; these re-derived values were not used for the runs. This is a descriptive comparison without a decision rule.}
\label{tab:d1}
\end{table*}
""")

# =====================================================================================================
# v4: saturation extension (candidate C2 = sat_uniform4_sopcap020), development on samples 0-999, single held-out
# evaluation on samples 1000-1999 (journal_salvage/IMPROVE_REPORT_v4.md; GPU: ws5 NVIDIA RTX PRO 5000 72GB, GPU 0).
# =====================================================================================================
V4 = json.load(open(SALV / "runs_v4_heldout" / "v4_summary.json"))
V4C = json.load(open(SALV / "v4_dev" / "candidates.json"))
V4N = {"new": "SOP-Cap-Sat (C2)", "sopcap": "SOP-Cap ($\\rho{=}0.20$)", "m6": "Fixed $M{=}6$", "noadapt": "No Adapt"}
VV = {"SUPERIOR": "superior", "NON-INFERIOR": "non-inferior", "FAIL": "not shown"}


def u15(key, rule):
    return V4["pairs"][key][rule]["unit15"]


mc, ms = [], []
for k in ("new", "sopcap", "m6", "noadapt"):
    m = V4["methods"][k]
    if k == "noadapt":
        cost = "-- & -- & -- & 0 & 100.0"
    else:
        cost = (f"{m['normsop']:.4f} & {m['max_run_normsop']:.4f} & {m['max_prefix_normsop']:.4f} & "
                f"{m['avg_M']:.2f} & {100 * m['m0_frac']:.1f}")
    mc.append([V4N[k], f2(m['i']['acc']), f"{f2(m['ii']['acc'])} ({f2(m['ii']['seed_sd'])})", cost])
    ms.append(f"% src: IMPROVE_REPORT_v4.md §9 method table (runs_v4_heldout/v4_summary.json methods.{k}); max prefix = §9 '최대 prefix NormSOP'")
bold_cols(mc, [1, 2])
ml = [" & ".join(c) + " \\\\ " + s for c, s in zip(mc, ms)]
pl = []
for key, lab, judged in (("A_new_minus_m6", "SOP-Cap-Sat $-$ Fixed $M{=}6$", True),
                         ("B_new_minus_sopcap", "SOP-Cap-Sat $-$ SOP-Cap", True),
                         ("ref_sopcap_minus_m6", "SOP-Cap $-$ Fixed $M{=}6$ (reference)", False),
                         ("ref_new_minus_noadapt", "SOP-Cap-Sat $-$ No Adapt (reference)", False)):
    pi_, pii_ = u15(key, "i"), u15(key, "ii")
    cells = []
    for p in (pi_, pii_):
        cells.append(f"{sg(p['mean'])} {ci(p['lo'], p['hi'])}")
    wl = f"{pi_['w']}/{pi_['l']}/{pi_['t']}"
    if judged:
        v = VV[pi_["verdict"]] + " (i, ii)" if pi_["verdict"] == pii_["verdict"] else f"(i) {VV[pi_['verdict']]}; (ii) {VV[pii_['verdict']]}"
    else:
        v = "--"
    pl.append(f"{lab} & {cells[0]} & {cells[1]} & {wl} & {v} \\\\ "
              f"% src: IMPROVE_REPORT_v4.md §1 (A, B) / §9 reference lines (v4_summary.json pairs.{key} unit15); verifier §14 matches")
write("tab_v4_heldout.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & & & \multicolumn{3}{c}{NormSOP} & & \\
\cmidrule(lr){4-6}
Method & Acc.\ (i) & Acc.\ (ii) (SD) & mean & max run & max prefix & $\bar M$ & $M{=}0$ (\%) \\
\midrule
""" + "\n".join(ml) + r"""
\bottomrule
\end{tabular}

\vspace{6pt}
\begin{tabular}{lrrrl}
\toprule
Comparison ($A-B$), pp [95~\% CI] & rule (i) & rule (ii) & W/L/T (i) & Pre-registered decision \\
\midrule
""" + "\n".join(pl) + r"""
\bottomrule
\end{tabular}
\caption{Held-out evaluation of the saturation extension (Appendix~\ref{app:sat}) on SNN-ResNet11 (CIFAR-10-C severity 5, 15 corruption types $\times$ samples 1,000--1,999 $\times$ seeds 0/1/2); all 135 runs were performed on one NVIDIA RTX PRO 5000 (72\,GB). Top: accuracy (\%; SD over the three seed-wise 15-corruption means), NormSOP (mean over the 45 runs, the largest run, and the largest value on any prefix of any run), mean budget, and fraction of unadapted samples. No Adapt is the pre-adaptation prediction of the Fixed $M{=}6$ runs. Bold marks the highest accuracy in each accuracy column. Bottom: paired differences over the 15 corruption types (seeds averaged first, $t_{0.975,14}$); W/L/T counts the corruption types. The two comparisons with a decision were fixed, together with the policy, before the held-out runs (superior: lower bound $>0$; non-inferior: $\ge -0.5$~pp; not shown: $<-0.5$~pp); the reference rows are descriptive. These runs used a different GPU and different samples from the rest of the paper, and thus they are compared only with each other.}
\label{tab:v4}
\end{table*}
""")

# ---------------------------------------------------------------- Appendix: held-out per corruption
fam_of = {c: v["family"] for c, v in V4["per_corruption"].items()}
vl4 = []
for fam in FAM_ORDER:
    for c in [c for c in V4["per_corruption"] if fam_of[c] == fam]:
        r = V4["per_corruption"][c]
        acc = bold_max([f2(r[k]) for k in ("new_ii", "sopcap_ii", "m6_ii", "noadapt_ii")])
        vl4.append(f"{CORR_NAME[c]} & {' & '.join(acc)} & "
                   f"{sg(r['new_ii'] - r['m6_ii'])} & {sg(r['new_ii'] - r['sopcap_ii'])} & {sg(r['new_i'] - r['m6_i'])} & {sg(r['new_i'] - r['sopcap_i'])} & "
                   f"{r['new_sat_frac']:.3f} & {r['new_normsop']:.4f} & {r['sopcap_normsop']:.4f} & {r['new_avg_M']:.2f} & {r['sopcap_avg_M']:.2f} \\\\ "
                   f"% src: IMPROVE_REPORT_v4.md §11 row '{c}' (v4_summary.json per_corruption.{c})")
    vl4.append("\\midrule")
vl4 = vl4[:-1]
write("tab_v4_percorr.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{Accuracy (\%), rule (ii)} & \multicolumn{2}{c}{Sat $-$, rule (ii)} & \multicolumn{2}{c}{Sat $-$, rule (i)} & & \multicolumn{2}{c}{NormSOP} & \multicolumn{2}{c}{$\bar M$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){11-12}\cmidrule(lr){13-14}
Corruption & Sat & SOP-Cap & $M{=}6$ & No Ad. & $M{=}6$ & SOP-Cap & $M{=}6$ & SOP-Cap & sat.\ frac. & Sat & SOP-Cap & Sat & SOP-Cap \\
\midrule
""" + "\n".join(vl4) + r"""
\bottomrule
\end{tabular}
\caption{Held-out results per corruption type (samples 1,000--1,999, mean of seeds 0/1/2, RTX PRO 5000). ``Sat'' denotes SOP-Cap-Sat (C2). ``sat.\ frac.'' is the fraction of samples for which the saturation switch was on. Where the switch never turned on, SOP-Cap-Sat made the same decisions as SOP-Cap, and the two have identical accuracy. Differences are reported for every corruption type, including the losses. Bold marks the highest accuracy in each row.}
\label{tab:v4-percorr}
\end{table*}
""")

# ---------------------------------------------------------------- Appendix: development candidates (samples 0-999, simulation)
cl4 = []
PNAME = {"ment": "mean $H/\\ln 10$", "noout": "silent share"}
for cid in ("C1", "C2", "C3", "C4", "C5"):
    c = V4C[cid]
    pa = c["params"]
    mode = f"cap at $M{{\\le}}{pa['sat_cap_M']}$" if pa["sat_mode"] == "tier_cap" else f"uniform $M{{=}}{pa['sat_uniform_M']}$"
    rr = c["rules"]["ii"]["avg"]
    a = rr["vs_m6"]["mean_se_lo_hi"]
    b = rr["vs_sc_sim"]["mean_se_lo_hi"]
    cl4.append(f"{cid} & {mode} & {PNAME[pa['sat_signal']]} $\\ge {pa['sat_threshold']}$ & {pa['sat_window']} & {rr['acc']:.2f} & {c['rules']['i']['avg']['acc']:.2f} & "
               f"{c['normsop_method']:.4f} & {sg(a[0])} {ci(a[2], a[3])} & {sg(b[0])} {ci(b[2], b[3])} & {sg(c['select_score'])} \\\\ "
               f"% src: IMPROVE_REPORT_v4.md §5 row {cid} (v4_dev/candidates.json {cid}; rules.ii.avg / rules.i.avg; select_score)")
R4 = V4C["_ref"]
write("tab_v4_candidates.tex", r"""% AUTO-GENERATED by analysis/make_tables.py -- do not edit by hand
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llllrrrrrr}
\toprule
 & \multicolumn{3}{c}{Saturation switch} & \multicolumn{2}{c}{Acc.\ (\%)} & & \multicolumn{2}{c}{rule (ii), pp [95~\% CI]} & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}
Cand. & budget when on & signal & window & (ii) & (i) & NormSOP & $-$ Fixed $M{=}6$ & $-$ SOP-Cap (sim.) & Score \\
\midrule
""" + "\n".join(cl4) + r"""
\bottomrule
\end{tabular}
\caption{All five candidates of the development stage, evaluated by simulation on samples 0--999 (15 corruption types $\times$ seeds 0/1/2; logs of the earlier RTX 4090 runs, CPU only). All candidates keep the cumulative SOP cap at $\rho{=}0.20$ and behave like SOP-Cap while the switch is off. Reference accuracies in the same simulation (rule (ii) / (i)): Fixed $M{=}6$ """ + f"{R4['m6_ii']:.2f} / {R4['m6_i']:.2f}" + r""", SOP-Cap simulated """ + f"{R4['sc_sim_ii']:.2f} / {R4['sc_sim_i']:.2f}" + r""", SOP-Cap actual """ + f"{R4['sc_act_ii']:.2f} / {R4['sc_act_i']:.2f}" + r""". The selection rule, fixed before the candidates were simulated, picks the largest score $=\min$(CI lower bound vs.\ Fixed $M{=}6$, CI lower bound vs.\ simulated SOP-Cap) under rule (ii), and it selected C2. These are development numbers on data that had been seen before, and thus they are not evidence for the held-out claims.}
\label{tab:v4-candidates}
\end{table*}
% [src caption reference values: IMPROVE_REPORT_v4.md §5 '참조' line (v4_dev/candidates.json _ref)]
""")
# summary numbers used in text (written for the report / verifier)
json.dump({"severity_avg_ii": avg, "severity_avg_normsop": avgn}, open(HERE / "make_tables_derived.json", "w"), indent=1)
