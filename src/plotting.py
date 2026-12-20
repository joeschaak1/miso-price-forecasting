"""Shared matplotlib style: light mode, reference categorical palette, thin marks."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots in fixed order (validated adjacent-pair CVD-safe).
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "green": "#008a17", "violet": "#6a4ce2", "red": "#ec4647"}
SERIES = [C["blue"], C["orange"], C["aqua"]]  # <=3 for scatter/small multiples
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

# Diverging blue <-> gray <-> red, for signed quantities centred on zero.
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#a32021"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "figure.figsize": (10, 4),
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.axisbelow": True, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.prop_cycle": mpl.cycler(color=list(C.values())),
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })
