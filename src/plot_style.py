"""
One shared visual style for every chart (matplotlib + Streamlit).

Colors come from a colorblind-validated palette:
  - Potable      -> blue
  - Non-potable  -> orange
  - Correlations -> diverging red <-> gray <-> blue
"""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE = "#257de0"        # potable / primary brand color
ORANGE = "#f47230"      # non-potable
RED = "#ec4647"
NEUTRAL = "#efefef"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"

CLASS_COLORS = {0: ORANGE, 1: BLUE}

# Sequential (one hue, light -> dark) for magnitudes such as missing %.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("aqua_seq", BLUE_RAMP)

# Diverging for correlations: negative = red, zero = gray, positive = blue.
DIVERGING_CMAP = LinearSegmentedColormap.from_list("aqua_div", [RED, NEUTRAL, BLUE])


def apply_style() -> None:
    """Call once before drawing: clean white background, recessive grid."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.labelsize": 11,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "legend.frameon": False,
        "font.size": 10,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
