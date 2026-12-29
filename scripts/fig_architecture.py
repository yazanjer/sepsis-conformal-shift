"""Fig. 1: system architecture of the cross-hospital conformal sepsis pipeline."""
import os
import sys

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
from fig_style import PAL, plt, save, setup  # noqa: E402

setup()
fig, ax = plt.subplots(figsize=(7.1, 4.0))
ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")


def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=col + "22", ec=col, lw=0.9))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.4, weight="bold", color="#222")
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6.3, color="#333", linespacing=1.25)


def arr(x0, y0, x1, y1, txt=None, dy=1.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#444"))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha="center", fontsize=5.8, color="#444", style="italic")


# row 1: data and preprocessing
box(1, 38, 18, 18, "(a) Data", "PhysioNet/CinC 2019\nHospital A: 20,336 stays\nHospital B: 20,000 stays\nhourly PSV, 40 variables\nSepsisLabel (t_sep - 6 h)", PAL["grey"])
box(22, 38, 20, 18, "(b) Patient-level splits", "source: train 55 / val 10 /\ncal 20 / test 15 %\ntarget: unlabelled adapt 50 /\ntest 50 %\n(stratified by sepsis)", PAL["blue"])
box(45, 38, 22, 18, "(c) Causal features", "carry-forward values (34)\ntime since last measurement\nmeasurement rate\n6 h vital statistics, ratios\ndemographics: 151 features", PAL["teal"])
box(70, 38, 29, 18, "(d) Base risk models", "LightGBM (engineered features)\nGRU, 2 x 64 (hourly sequences)\nTCN, dilated causal, RF 63 h\ntrained on source train,\nearly stopping on source val", PAL["green"])
# row 2: conformal layer
box(70, 15, 29, 19, "(e) Shift estimation", "domain classifier P(target | x)\nsource-train vs target-adapt hours\nw(x) = P(T|x)/P(S|x) n_S/n_T (Eq. 4)\nvariants: all / clinical features\ndiagnostics: AUC, ESS", PAL["orange"])
box(36, 15, 31, 19, "(f) Conformal layer (Eqs. 1-6)", "scores s(x,1)=1-p, s(x,0)=p\npatient-block calibration sample\nSCP (marginal) | MCP (Mondrian)\nWSCP / WMCP (weighted)\nACI-MCP (online, delayed labels)\nOracle-MCP (target-labelled)", PAL["purple"])
box(1, 15, 32, 19, "(g) Deployment on target stream", "hourly set C(x): empty, {0}, {1} or {0,1}\nconfident alarm: C = {1}\nconservative alarm: 1 in C\n{0,1}: abstain / defer to clinician", PAL["red"])
box(1, 0.5, 98, 11.5, "(h) Evaluation (5-10 seeds x 2 directions, paired tests, Holm)",
    "hour level: coverage (overall, y=1, y=0), set size, abstention   |   patient level: sensitivity, PPV, lead time, alarms per day\n"
    "challenge utility   |   discrimination of the base model: AUROC, AUPRC", PAL["grey"])
arr(19, 47, 22, 47); arr(42, 47, 45, 47); arr(67, 47, 70, 47, "")
arr(84.5, 38, 84.5, 34); ax.text(85.5, 35.6, "features x", fontsize=5.8, style="italic", color="#444"); arr(70, 24.5, 67, 24.5, "w(x)", dy=1.2)
arr(36, 24.5, 33, 24.5, "C(x)", dy=1.2); arr(10, 15, 10, 12)
ax.annotate("", xy=(55, 34.3), xytext=(72, 37.7), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#444",
            connectionstyle="arc3,rad=0.0", mutation_scale=8))
ax.text(56.5, 36.6, "p(x)", fontsize=5.8, style="italic", color="#444")
ax.annotate("", xy=(38, 13.5), xytext=(25, 13.5), arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#777",
            ls="--", connectionstyle="arc3,rad=-0.35", mutation_scale=7))
ax.text(40, 12.6, "labels revealed after discharge -> ACI update", fontsize=5.6, color="#555", style="italic")
save(fig, "paper/figures/fig1_architecture")
