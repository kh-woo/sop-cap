"""Figure 3 (fig:percorr): per-corruption accuracy differences of SOP-Cap (rho=0.20).

Horizontal bars (corruption types on the vertical axis), since 15 x 3 vertical bars are
too dense in one column. Main panel: SOP-Cap - Fixed M=6, - Random allocation, - SPACE
(rule (i), seed means). Side panel: share of completely silent outputs and share of
samples with entropy >= 0.9 ln 10 before adaptation (No Adapt runs).

Input : figure_data/fig3_per_corruption.csv only (every plotted number is read from it).
Output: Figures/figure3.pdf (vector, Type 42 fonts) and Figures/figure3_preview.png (200 dpi).
Run   : <python with matplotlib> analysis/make_fig3.py   (from journal_v4/)
"""
import csv
import os
import re

import fig_style as S
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

CSV = os.path.join(S.DATA_DIR, "fig3_per_corruption.csv")

# Display names: exactly the row labels of the per-corruption tables (Table A1
# tables/tab_percorr.tex and the other per-corruption tables use the same labels).
LABEL = {
    "gaussian_noise": "Gaussian", "shot_noise": "Shot", "impulse_noise": "Impulse",
    "defocus_blur": "Defocus", "glass_blur": "Glass", "motion_blur": "Motion",
    "zoom_blur": "Zoom", "snow": "Snow", "frost": "Frost", "fog": "Fog",
    "brightness": "Bright.", "contrast": "Contrast", "elastic_transform": "Elastic",
    "pixelate": "Pixel.", "jpeg_compression": "JPEG",
}


def main():
    print(f"input {os.path.relpath(CSV, S.ROOT)} sha256 {S.sha256_of(CSV)}")
    family = S.setup_fonts()
    print(f"font: {family}")
    with open(CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames
        rows = list(reader)
    n = len(rows)

    col_fixed = next(c for c in cols if c.startswith("sopcap_minus_fixed_m"))
    m_fixed = re.fullmatch(r"sopcap_minus_fixed_m(\d+)", col_fixed).group(1)
    col_ent = next(c for c in cols if c.startswith("noadapt_entropy_ge_"))
    ent_thr = re.fullmatch(r"noadapt_entropy_ge_([0-9.]+)ln10_pct", col_ent).group(1)
    diffs = [  # (column, label, face color, edge color)
        (col_fixed, r"SOP-Cap $-$ Fixed $M{=}" + m_fixed + "$", S.C_FIXED, S.C_FIXED),
        ("sopcap_minus_random", r"SOP-Cap $-$ Random allocation", S.C_RANDOM, S.C_RANDOM_EDGE),
        ("sopcap_minus_space", r"SOP-Cap $-$ SPACE", S.C_SPACE, S.C_SPACE),
    ]
    shares = [
        ("noadapt_silent_pct", "silent outputs", S.C_SILENT),
        (col_ent, r"entropy $\geq " + ent_thr + r"\,\ln 10$", S.C_ENTROPY),
    ]

    fig = plt.figure(figsize=(S.FIG_WIDTH_CM * S.CM, 10.6 * S.CM))
    left, bottom, top = 0.255, 0.125, 0.845
    ax = fig.add_axes([left, bottom, 0.475, top - bottom])
    ax2 = fig.add_axes([0.765, bottom, 0.215, top - bottom], sharey=ax)

    ypos = list(range(n))  # row i at y = i (inverted below, so the CSV order reads top-down)
    bar_h = 0.26
    plotted = {}
    for k, (col, lab, fc, ec) in enumerate(diffs):
        vals = [float(r[col]) for r in rows]
        off = (k - 1) * bar_h
        ax.barh([y + off for y in ypos], vals, height=bar_h, color=fc, edgecolor=ec,
                linewidth=0.4, label=lab, zorder=3)
        plotted[col] = vals
    ax.axvline(0, color="black", lw=0.7, zorder=4)

    sh = 0.36
    for k, (col, lab, c) in enumerate(shares):
        vals = [float(r[col]) for r in rows]
        off = (k - 0.5) * sh
        ax2.barh([y + off for y in ypos], vals, height=sh, color=c, linewidth=0, label=lab,
                 zorder=3)
        plotted[col] = vals

    # Corruption labels, family separators and family names
    ax.set_yticks(ypos)
    ax.set_yticklabels([LABEL[r["corruption"]] for r in rows])
    ax.set_ylim(n - 0.5, -0.5)
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.tick_params(axis="y", length=0)
    fams = []
    for i, r in enumerate(rows):
        if not fams or fams[-1][0] != r["family"]:
            fams.append([r["family"], i, i])
        fams[-1][2] = i
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    for name, i0, i1 in fams:
        if i0 > 0:
            for a in (ax, ax2):
                a.axhline(i0 - 0.5, color="#9A9A9A", lw=0.6, zorder=1)
            fig.add_artist(plt.Line2D([0.01, left], [i0 - 0.5] * 2, transform=trans,
                                      color="#9A9A9A", lw=0.6))
        fig.text(0.035, (i0 + i1) / 2, name, transform=trans, rotation=90,
                 ha="center", va="center")

    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="x", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_xlabel("Accuracy difference (pp), rule (i)")
    ax2.set_xlabel("Share before\nadaptation (%)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=2,
               handlelength=1.3, handletextpad=0.4, columnspacing=0.8, labelspacing=0.35,
               borderaxespad=0.2)

    # Self-check: each drawn value equals its CSV value, in CSV order.
    for col, vals in plotted.items():
        assert vals == [float(r[col]) for r in rows], col
    print(f"self-check: {len(plotted)} columns x {n} corruption types drawn with their CSV values "
          f"(order top-down = CSV order; families: {', '.join(f[0] for f in fams)})")

    S.report_min_font(fig)
    S.save(fig, "figure3")


if __name__ == "__main__":
    main()
