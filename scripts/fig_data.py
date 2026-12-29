"""Fig. 2 (real hourly traces of example stays) and Fig. 3 (distributions by hospital and label;
missingness by hospital), drawn from results/_data produced from the PhysioNet files."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from fig_style import PAL, plt, save, setup  # noqa: E402

setup()
R = "results/_data"
ex = pd.read_csv(f"{R}/example_stays.csv")
order = ex.groupby("pid").agg(h=("hospital", "first"), sep=("SepsisLabel", "max")).sort_values(["h", "sep"], ascending=[True, False])
pids = [order[(order.h == "A")].index[0], order[(order.h == "A")].index[-1],
        order[(order.h == "B")].index[0], order[(order.h == "B")].index[-1]]
vars_ = [("HR", "HR (bpm)", PAL["red"]), ("MAP", "MAP (mmHg)", PAL["blue"]), ("Resp", "Resp (/min)", PAL["green"]),
         ("Temp", "Temp (\u00b0C)", PAL["orange"])]
fig, axes = plt.subplots(4, 4, figsize=(7.1, 5.4), sharex="col")
for j, pid in enumerate(pids):
    g = ex[ex.pid == pid].sort_values("hour")
    sep = g.SepsisLabel.max() == 1
    for i, (v, lab, col) in enumerate(vars_):
        ax = axes[i, j]
        ax.plot(g.hour, g[v], ".", ms=2.2, color=col, alpha=0.8)
        ax.plot(g.hour, g[v].ffill(), "-", lw=0.6, color=col, alpha=0.6)
        if sep:
            t0 = int(g.SepsisLabel.values.argmax())
            ax.axvspan(t0, g.hour.max(), color=PAL["red"], alpha=0.08, lw=0)
            ax.axvline(t0 + 6, color="#333", lw=0.6, ls="--")
        if j == 0:
            ax.set_ylabel(lab)
        if i == 0:
            h = g.hospital.iloc[0]
            ax.set_title(f"Hospital {h}, {pid} ({'septic' if sep else 'non-septic'})", fontsize=7)
    axes[-1, j].set_xlabel("ICU hour")
fig.text(0.5, -0.01, "Shaded: SepsisLabel = 1 (from t_sepsis - 6 h); dashed: t_sepsis. Dots: recorded values; lines: carried forward.",
         ha="center", fontsize=6.5)
fig.tight_layout()
save(fig, "paper/figures/fig2_samples")

# Fig. 3
hist = json.load(open(f"{R}/data_hist.json"))
summ = json.load(open(f"{R}/data_summary.json"))
fig = plt.figure(figsize=(7.1, 4.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.55, wspace=0.35)
show = [("HR", "HR (bpm)"), ("Temp", "Temp (\u00b0C)"), ("Resp", "Resp (/min)"), ("Lactate", "Lactate (mmol/L)")]
sty = {("A", 0): (PAL["blue"], "-"), ("A", 1): (PAL["blue"], "--"), ("B", 0): (PAL["orange"], "-"), ("B", 1): (PAL["orange"], "--")}
for k, (v, lab) in enumerate(show):
    ax = fig.add_subplot(gs[0, k])
    for h in hist:
        if h["var"] != v:
            continue
        e = np.array(h["edges"]); c = np.array(h["counts"], float)
        c = c / c.sum() / np.diff(e)
        col, ls = sty[(h["hospital"], h["label"])]
        ax.plot((e[:-1] + e[1:]) / 2, c, ls, color=col, lw=0.9,
                label=f"{h['hospital']}, y={h['label']}")
    ax.set_xlabel(lab); ax.set_yticks([])
    if k == 0:
        ax.set_ylabel("density"); ax.legend(frameon=False, fontsize=6)
ax = fig.add_subplot(gs[1, :])
cols = [c for c in summ["A"]["missing_frac"] if c not in ("Age", "Gender", "HospAdmTime", "ICULOS")]
mA = np.array([summ["A"]["missing_frac"][c] for c in cols]); mB = np.array([summ["B"]["missing_frac"][c] for c in cols])
x = np.arange(len(cols))
ax.bar(x - 0.2, 100 * (1 - mA), 0.4, color=PAL["blue"], label="Hospital A")
ax.bar(x + 0.2, 100 * (1 - mB), 0.4, color=PAL["orange"], label="Hospital B")
ax.set_xticks(x); ax.set_xticklabels(cols, rotation=70, fontsize=5.8)
ax.set_ylabel("hours with a value (%)"); ax.set_yscale("log"); ax.set_ylim(0.01, 100)
ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
i = cols.index("EtCO2")
ax.annotate(f"EtCO2: never recorded in A, {100 * (1 - mB[i]):.1f}% of hours in B", (i, 100 * (1 - mB[i])), (i + 3, 40),
            fontsize=6.5, arrowprops=dict(arrowstyle="-", lw=0.5))
save(fig, "paper/figures/fig3_distributions")
print("ok")
