"""Shared style for Figures 2 and 3 (make_fig2.py, make_fig3.py).

One place for fonts, sizes and method colors so that the same method has the
same color in both figures. Colors follow the Okabe-Ito colorblind-safe palette
(blue, orange, bluish green, reddish purple) plus grays and black.
"""
import glob
import hashlib
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # journal_v4/
FIG_DIR = os.path.join(ROOT, "Figures")
DATA_DIR = os.path.join(ROOT, "figure_data")

CM = 1 / 2.54
FIG_WIDTH_CM = 8.5          # one column (user instruction)
COLUMNWIDTH_CM = 8.414      # \columnwidth of aaai2027.sty = 239.39 pt
FONT_PT = 8.5               # every text; 8.5 * 8.414/8.5 = 8.41 pt at \columnwidth
POLICY_LW = 0.8             # rho-ordered lines of the policies in Figure 2 (thinner than Fixed M)
FIXED_LW = 1.0              # Fixed M line

# Method colors (same in both figures)
C_SOPCAP = "#0072B2"        # SOP-Cap: dark blue (Okabe-Ito blue)
C_FIXED = "#7F7F7F"         # Fixed M (and No Adapt): gray
C_GATE_H = "#E69F00"        # high-entropy gate: orange (Okabe-Ito orange)
C_RANDOM = "#C8C8C8"        # random gate / Random allocation: light gray
C_RANDOM_EDGE = "#4D4D4D"   # dark-gray edge for light-gray marks (visible in print)
C_SPACE = "#000000"         # SPACE: black
# Non-method quantities in Figure 3 (side panel)
C_SILENT = "#CC79A7"        # Okabe-Ito reddish purple
C_ENTROPY = "#009E73"       # Okabe-Ito bluish green

TERMES_GLOB = os.path.expanduser(
    "~/.TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf")


def setup_fonts():
    """Times-like serif (TeX Gyre Termes); fallback STIX, then DejaVu Serif."""
    for f in glob.glob(TERMES_GLOB):
        fm.fontManager.addfont(f)
    names = {f.name for f in fm.fontManager.ttflist}
    if "TeX Gyre Termes" in names:
        family = "TeX Gyre Termes"
    elif "STIXGeneral" in names:
        family = "STIXGeneral"
    else:
        family = "DejaVu Serif"
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": [family, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT_PT,
        "axes.labelsize": FONT_PT,
        "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT,
        "legend.fontsize": FONT_PT,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "savefig.dpi": 200,
    })
    return family


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def report_min_font(fig):
    """Smallest font size of all visible text, and its size at \\columnwidth."""
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip()]
    w_cm = fig.get_figwidth() / CM
    scale = COLUMNWIDTH_CM / w_cm
    smallest = min(sizes)
    print(f"figure size: {w_cm:.2f} x {fig.get_figheight() / CM:.2f} cm; "
          f"smallest font {smallest:.2f} pt -> {smallest * scale:.2f} pt at \\columnwidth "
          f"({COLUMNWIDTH_CM} cm)")
    assert smallest * scale >= 8.0, "font smaller than 8 pt at final size"


def save(fig, stem):
    pdf = os.path.join(FIG_DIR, f"{stem}.pdf")
    png = os.path.join(FIG_DIR, f"{stem}_preview.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    print(f"wrote {pdf}\nwrote {png}")
