"""Shared figure style for the v2 review figures (REDESIGN_PROPOSAL.md section 0). Approved by the researcher, 2 Dec 2026.

One colour system for every figure:
  the three validated categorical hues are RESERVED for the three RQ3 arms (all-pairs CVD-safe; aqua < 3:1 contrast, so
  arm-coloured marks always carry a direct label); everything else is neutral (ink / greys); RQ badges are ink.
Figures are drawn at journal print width (190 mm, Elsevier double column) with text >= 7 pt.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
FULL_W = 190 * MM                      # journal double-column width (inches)
ARM = {"disjoint": "#eb6834", "exposed": "#2a78d6", "exposed_shuffled": "#1baf7a"}   # orange / blue / aqua
ARM_LABEL = {"disjoint": "Disjoint", "exposed": "Exposed", "exposed_shuffled": "Shuffled"}
INK, INK2, GREY_D, GREY_L, GRID = "#1a1a1a", "#4d4c49", "#6e6d69", "#bdbcb8", "#e4e3df"
FS = 7.5                               # base font size (pt) at print size
FS_SMALL = 7.0                         # minimum allowed


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "legend.frameon": False, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "savefig.dpi": 300})


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=FS + 2, fontweight="bold", va="bottom", ha="right")
