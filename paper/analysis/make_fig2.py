"""Figure 2 (fig:rho): accuracy (rule (i)) versus NormSOP over the rho sweep.

Input : figure_data/fig2_rho_sweep.csv only (every plotted number is read from it).
Output: Figures/figure2.pdf (vector, Type 42 fonts) and Figures/figure2_preview.png (200 dpi).
Run   : <python with matplotlib> analysis/make_fig2.py   (from journal_v4/)
"""
import csv
import os
import re

import fig_style as S
import matplotlib.pyplot as plt

CSV = os.path.join(S.DATA_DIR, "fig2_rho_sweep.csv")


def load():
    with open(CSV, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["x"] = float(r["normsop"])
        r["y"] = float(r["acc_rule_i"])
    return rows


def check_space_label_clear(fig, ax, artists, pad_px=2.0):
    """The SPACE arrow and text must not touch any marker or line of the data."""
    import numpy as np
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(rend).padded(pad_px) for a in artists]
    px_per_pt = fig.dpi / 72.0
    hits = []
    for line in ax.lines:
        xy = ax.transData.transform(np.column_stack(line.get_data()))
        r = line.get_markersize() / 2 * px_per_pt
        # markers (as squares of half-size r) and 50 points on each line segment
        pts = [(x, y, r) for x, y in xy]
        if line.get_linestyle() not in ("None", "none", "", " "):
            for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                pts += [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 0.0) for t in np.linspace(0, 1, 50)]
        for x, y, rr in pts:
            for b in boxes:
                if b.x0 - rr <= x <= b.x1 + rr and b.y0 - rr <= y <= b.y1 + rr:
                    hits.append((line.get_label(), round(float(x)), round(float(y))))
    assert not hits, f"SPACE arrow/text overlaps data: {sorted(set(hits))[:5]}"
    print("SPACE arrow/text: no overlap with any marker or line (2 px margin)")


def main():
    print(f"input {os.path.relpath(CSV, S.ROOT)} sha256 {S.sha256_of(CSV)}")
    family = S.setup_fonts()
    print(f"font: {family}")
    rows = load()
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)

    uniform = by_group["uniform"]
    no_adapt = [r for r in uniform if r["method"] == "No Adapt"]
    fixed = sorted((r for r in uniform if r["method"].startswith("Fixed M=")), key=lambda r: r["x"])
    fixed_m = [re.fullmatch(r"Fixed M=(\d+)", r["method"]).group(1) for r in fixed]
    space = by_group["reference"]
    sopcap_g = by_group["SOP-Cap g (rho=0.20)"]
    rand_alloc = by_group["random allocation (rho=0.20)"]
    sopcap_grho = sorted(by_group["SOP-Cap g_rho"], key=lambda r: r["x"])
    gate_h = sorted(by_group["high-entropy gate"], key=lambda r: r["x"])
    gate_r = sorted(by_group["random gate"], key=lambda r: r["x"])
    assert len(no_adapt) == 1 and len(space) == 1 and len(sopcap_g) == 1 and len(rand_alloc) == 1
    plotted = []  # (method, x, y) actually drawn, for the self-check below

    fig = plt.figure(figsize=(S.FIG_WIDTH_CM * S.CM, 7.4 * S.CM))
    ax = fig.add_axes([0.155, 0.125, 0.815, 0.62])

    def pts(rs):
        return [r["x"] for r in rs], [r["y"] for r in rs]

    # Fixed M line
    x, y = pts(fixed)
    ax.plot(x, y, "-o", color=S.C_FIXED, lw=S.FIXED_LW, ms=3.2, zorder=2,
            label=r"Fixed $M{=}" + ",".join(fixed_m) + "$")
    plotted += [(r["method"], r["x"], r["y"]) for r in fixed]
    # No Adapt
    x, y = pts(no_adapt)
    ax.plot(x, y, "s", mfc="white", mec=S.C_FIXED, mew=1.0, ms=4.0, ls="none", zorder=3,
            label="No Adapt", clip_on=False)
    plotted += [(r["method"], r["x"], r["y"]) for r in no_adapt]
    # Policies over rho: markers joined in rho order (solid / dashed / dotted, thinner than Fixed M)
    # random gate: light-gray marker with dark-gray edge, dotted gray line
    x, y = pts(gate_r)
    ax.plot(x, y, marker="v", color=S.C_RANDOM_EDGE, mfc=S.C_RANDOM, mec=S.C_RANDOM_EDGE,
            mew=0.6, ms=4.6, ls=":", lw=S.POLICY_LW, zorder=3, label="random gate")
    plotted += [(r["method"], r["x"], r["y"]) for r in gate_r]
    # high-entropy gate
    x, y = pts(gate_h)
    ax.plot(x, y, marker="^", color=S.C_GATE_H, mec="white", mew=0.4, ms=5.0, ls="--",
            lw=S.POLICY_LW, zorder=4, label="high-entropy gate")
    plotted += [(r["method"], r["x"], r["y"]) for r in gate_h]
    # SOP-Cap with g_rho
    x, y = pts(sopcap_grho)
    ax.plot(x, y, marker="o", color=S.C_SOPCAP, mec="white", mew=0.4, ms=4.8, ls="-",
            lw=S.POLICY_LW, zorder=5, label=r"SOP-Cap with $g_\rho$")
    plotted += [(r["method"], r["x"], r["y"]) for r in sopcap_grho]
    # SOP-Cap (rho=0.20, g)
    r = sopcap_g[0]
    ax.plot([r["x"]], [r["y"]], "*", color=S.C_SOPCAP, mec="white", mew=0.4, ms=9.0, ls="none",
            zorder=6, label=r"SOP-Cap ($\rho{=}" + r["rho"] + "$)")
    plotted.append((r["method"], r["x"], r["y"]))
    # Random allocation (rho=0.20)
    r = rand_alloc[0]
    ax.plot([r["x"]], [r["y"]], "D", mfc=S.C_RANDOM, mec=S.C_RANDOM_EDGE, mew=0.8, ms=4.4,
            ls="none", zorder=4, label=r"Random allocation ($\rho{=}" + r["rho"] + "$)")
    plotted.append((r["method"], r["x"], r["y"]))

    # Axes: x is cut at 0.45; SPACE (NormSOP 1) is marked by an arrow at the right edge.
    ys = [r["y"] for r in rows]
    x_max = 0.45
    ax.set_xlim(-0.012, x_max)
    ax.set_ylim(min(ys) - 0.25, max(ys) + 0.45)
    ax.set_xlabel("NormSOP")
    ax.set_ylabel("Accuracy (%), rule (i)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)

    sp = space[0]
    space_arrow = ax.annotate("", xy=(x_max, sp["y"]), xytext=(x_max - 0.045, sp["y"]),
                arrowprops=dict(arrowstyle="-|>", color=S.C_SPACE, lw=1.0, mutation_scale=7),
                annotation_clip=False, zorder=7)
    # Two right-aligned lines as separate texts, so that the overlap check below
    # measures the glyphs of each line, not one box around both lines.
    space_line1 = f"SPACE (NormSOP {sp['x']:.1f})"
    space_line2 = f"{sp['acc_rule_i']} %"
    space_label = space_line1 + "\n" + space_line2
    space_text2 = ax.text(x_max, sp["y"] + 0.07, space_line2, ha="right", va="bottom",
                          color=S.C_SPACE, zorder=7)
    space_text1 = ax.annotate(space_line1, xy=(x_max, sp["y"] + 0.07), xytext=(0, 1.1 * S.FONT_PT),
                              textcoords="offset points", ha="right", va="bottom",
                              color=S.C_SPACE, annotation_clip=False, zorder=7)
    plotted.append((sp["method"], sp["x"], sp["y"]))

    handles, labels = ax.get_legend_handles_labels()
    order = ["SOP-Cap with", "SOP-Cap (", "high-entropy gate", "random gate",
             "Fixed", "No Adapt", "Random allocation"]  # legend order (prefixes of labels)
    idx = [next(i for i, l in enumerate(labels) if l.startswith(o)) for o in order]
    assert sorted(idx) == list(range(len(labels)))
    fig.legend([handles[i] for i in idx], [labels[i] for i in idx], loc="upper left",
               bbox_to_anchor=(0.005, 1.0),
               ncol=2, handlelength=1.6, handletextpad=0.4, columnspacing=0.8,
               labelspacing=0.35, borderaxespad=0.2)

    # Self-check: every CSV row is drawn exactly once with its CSV values.
    assert len(plotted) == len(rows), (len(plotted), len(rows))
    assert sorted((m, x, y) for m, x, y in plotted) == sorted((r["method"], r["x"], r["y"]) for r in rows)
    assert sp["acc_rule_i"] in space_label
    print(f"self-check: {len(plotted)} of {len(rows)} CSV rows drawn with their CSV values")

    check_space_label_clear(fig, ax, [space_text1, space_text2, space_arrow])
    S.report_min_font(fig)
    S.save(fig, "figure2")


if __name__ == "__main__":
    main()
