import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = {"blue": "#3B5B7A", "orange": "#B5703A", "green": "#5E7F5A", "red": "#9C4A4A", "purple": "#6F5E86",
       "grey": "#7F7F7F", "teal": "#4B7F80", "gold": "#A88B3D", "light": "#E8E8E8"}
METHOD_COLORS = {"SCP-hour": "#9A9A9A", "SCP-block": "#5F5F5F", "MCP-block": PAL["blue"], "WSCP-block": PAL["gold"],
                 "WMCP-block": PAL["orange"], "WMCP-block-clin": PAL["red"], "WSCP-block-clin": "#C9A66B", "WMCP-block-clin-ess": PAL["gold"],
                 "ACI-MCP": PAL["green"], "Oracle-MCP": PAL["purple"], "Threshold": "#B0B0B0"}


def setup():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman",
                         "DejaVu Serif"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "lines.linewidth": 1.1, "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, path):
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)
