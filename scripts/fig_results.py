"""Result figures (Figs. 4-8) from the run outputs: metric files and per-hour scores.
  python scripts/fig_results.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fig_style import METHOD_COLORS, PAL, plt, save, setup  # noqa: E402
from sepsiscp import conformal as cp  # noqa: E402
from sepsiscp.experiment import shift_weights  # noqa: E402
from sepsiscp.metrics import set_metrics, stay_bounds  # noqa: E402

setup()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper/figures")
AN = os.path.join(ROOT, "results/analysis"); os.makedirs(AN, exist_ok=True)
DIRS = {"A2B": "A→B (develop A, deploy B)", "B2A": "B→A (develop B, deploy A)"}
D = pd.read_csv(f"{AN}/metrics_all.csv")
meta = np.load(f"{ROOT}/results/_data/meta.npz")
Y = meta["y"].astype(int); PID = meta["pid"].astype(np.int64); HOUR = meta["hour"]
sig = lambda a: 1 / (1 + np.exp(-a.astype(np.float64)))


# ---------------- Fig. 4: per-class coverage, in-domain vs cross, LightGBM, alpha 0.1
M4 = ["SCP-hour", "SCP-block", "MCP-block", "WMCP-block", "WMCP-block-clin-ess", "ACI-MCP", "Oracle-MCP"]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
x0 = D[(D.model == "lgbm") & (D.alpha.round(3) == 0.1)]
for ax, dr in zip(axes, DIRS):
    for j, m in enumerate(M4):
        for scen, off, mk in (("in_domain", -0.18, "o"), ("cross", 0.18, "s")):
            g = x0[(x0.direction == dr) & (x0.method == m) & (x0.scenario == scen)]
            if g.empty:
                continue
            for cls, col, dy in (("coverage_pos", PAL["red"], 0), ("coverage_neg", PAL["blue"], 0)):
                ax.scatter(np.full(len(g), j + off) + np.random.default_rng(j).uniform(-0.05, 0.05, len(g)), g[cls],
                           s=6, marker=mk, color=col, alpha=0.55, lw=0, zorder=3)
                ax.plot([j + off - 0.09, j + off + 0.09], [g[cls].mean()] * 2, color=col, lw=1.2, zorder=4)
    ax.axhline(0.9, color="#333", ls="--", lw=0.7)
    ax.set_xticks(range(len(M4))); ax.set_xticklabels(M4, rotation=40, ha="right", fontsize=6.5)
    ax.set_title(DIRS[dr]); ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("hourly coverage")
from matplotlib.lines import Line2D  # noqa: E402
h = [Line2D([], [], marker="o", ls="", color="#555", ms=4, label="in-domain (source test)"),
     Line2D([], [], marker="s", ls="", color="#555", ms=4, label="cross-hospital (target test)"),
     Line2D([], [], color=PAL["red"], label="positive hours (y=1)"), Line2D([], [], color=PAL["blue"], label="negative hours (y=0)"),
     Line2D([], [], color="#333", ls="--", label="1 − α = 0.9")]
axes[1].legend(handles=h, frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(); save(fig, f"{FIG}/fig4_coverage")

# ---------------- Fig. 5: coverage versus nominal level (alpha sweep)
M5 = ["MCP-block", "WMCP-block-clin-ess", "ACI-MCP", "Oracle-MCP"]
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True, sharey="row")
x5 = D[(D.model == "lgbm") & (D.scenario == "cross") & D.alpha.notna()]
for c, dr in enumerate(DIRS):
    for r, (cls, lab) in enumerate((("coverage_pos", "positive-hour coverage"), ("coverage_neg", "negative-hour coverage"))):
        ax = axes[r, c]
        for m in M5:
            g = x5[(x5.direction == dr) & (x5.method == m)].groupby("alpha")[cls].agg(["mean", "std"]).reset_index()
            ax.errorbar(1 - g.alpha, g["mean"], yerr=g["std"], marker="o", ms=3, capsize=2, color=METHOD_COLORS[m], label=m, lw=1)
        ax.plot([0.78, 0.97], [0.78, 0.97], color="#333", ls="--", lw=0.7)
        ax.set_xlim(0.77, 0.97)
        if c == 0:
            ax.set_ylabel(lab)
        if r == 0:
            ax.set_title(DIRS[dr])
        else:
            ax.set_xlabel("nominal level 1 − α")
axes[0, 0].legend(frameon=False, fontsize=6)
fig.tight_layout(); save(fig, f"{FIG}/fig5_alpha")


# ---------------- per-run helpers on the saved scores (LightGBM, seed 0)
def run_arrays(dr, seed=0, model="lgbm"):
    z = np.load(f"{ROOT}/results/{'lgbm' if model == 'lgbm' else 'seq'}/scores_{model}_{dr}_s{seed}.npz")
    return z["p"].astype(np.float64), z["split"], float(z["ratio"]), sig(z["dom_logit"]), sig(z["dom_clin_logit"])


# ---------------- Fig. 6: weight diagnostics and lambda sweep
fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4))
sweep = []
for r, dr in enumerate(DIRS):
    p, split, ratio, d_all, d_clin = run_arrays(dr)
    cal, te = split == 2, split == 5
    ax = axes[r, 0]
    for nm, dd, col in (("all features", d_all, PAL["orange"]), ("physiological only", d_clin, PAL["red"])):
        w = shift_weights(dd, ratio)
        b = np.linspace(-12, 12, 60)
        ax.hist(np.log10(w[cal]), bins=b, histtype="step", color=col, density=True, label=f"{nm}: source cal")
        ax.hist(np.log10(w[te]), bins=b, histtype="stepfilled", color=col, alpha=0.25, density=True, label=f"{nm}: target test")
    ax.set_xlabel("log10 w(x)"); ax.set_yticks([]); ax.set_title(DIRS[dr].split(" (")[0], loc="left")
    if r == 0:
        ax.legend(frameon=False, fontsize=5.2, loc="upper left")
    # lambda sweep for WMCP (physiological classifier)
    rng = np.random.default_rng(10_000)
    C = cp.Calib(p[cal], Y[cal], PID[cal])
    cp.block_sample(C.pid, C.y, rng, per_class=False)  # same draw order as in evaluate_run
    blk = cp.block_sample(C.pid, C.y, rng, per_class=True)
    w = shift_weights(d_clin, ratio)
    yt, pt = Y[te], p[te]
    lam_star = cp.ess_tempering(w[cal], 0.25)
    for lam in np.round(np.linspace(0, 1, 11), 2):
        wl = np.exp(lam * np.log(w))
        C.w = wl[cal]
        sets, info = cp.sets_weighted(C, pt, wl[te], 0.1, blk, mondrian=True)
        m = set_metrics(sets, yt)
        ess_frac = cp.ess(C.w) / len(C.w)
        sweep.append(dict(direction=dr, lam=lam, ess_frac_cal=ess_frac, ess_pos_block=info["ess1"], **m))
    S = pd.DataFrame([s for s in sweep if s["direction"] == dr])
    ax = axes[r, 1]
    ax.plot(S.lam, S.coverage_pos, "o-", ms=3, color=PAL["red"], label="positive coverage")
    ax.plot(S.lam, S.coverage_neg, "s-", ms=3, color=PAL["blue"], label="negative coverage")
    ax.axhline(0.9, color="#333", ls="--", lw=0.6); ax.axvline(lam_star, color=PAL["grey"], ls=":", lw=0.8)
    ax.set_xlabel("tempering exponent λ"); ax.set_ylim(0.5, 1.02)
    ax.text(lam_star + 0.02, 0.53, f"λ* = {lam_star:.2f}", fontsize=6)
    ax2 = axes[r, 2]
    ax2.plot(S.lam, S.abstain_rate, "o-", ms=3, color=PAL["purple"], label="abstention rate")
    ax2.plot(S.lam, S.ess_frac_cal, "^-", ms=3, color=PAL["gold"], label="ESS / n (source cal hours)")
    ax2.set_xlabel("tempering exponent λ"); ax2.set_ylim(0, 1.02); ax2.axvline(lam_star, color=PAL["grey"], ls=":", lw=0.8)
    if r == 0:
        ax.legend(frameon=False, fontsize=6); ax2.legend(frameon=False, fontsize=6)
fig.tight_layout(); save(fig, f"{FIG}/fig6_weights")
pd.DataFrame(sweep).to_csv(f"{AN}/lambda_sweep_lgbm_s0.csv", index=False)

# ---------------- Fig. 7: ACI dynamics on the target stream
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.2), sharex="col")
aci_rows = []
for c, dr in enumerate(DIRS):
    p, split, ratio, _, _ = run_arrays(dr)
    cal, te = split == 2, split == 5
    rng = np.random.default_rng(10_000)
    C = cp.Calib(p[cal], Y[cal], PID[cal])
    cp.block_sample(C.pid, C.y, rng, per_class=False)  # same draw order as in evaluate_run
    blk = cp.block_sample(C.pid, C.y, rng, per_class=True)
    yt, pt, pidt = Y[te], p[te], PID[te]
    st, en = stay_bounds(pidt)
    s_mcp, _ = cp.sets_mondrian(C, pt, 0.1, blk)
    s_aci, info = cp.sets_aci(C, pt, yt, st, en, 0.1, blk, 0.005)
    tr = info["trace"]
    k = np.arange(1, len(tr) + 1)
    ax = axes[0, c]
    ax.plot(k, tr[:, 0], color=PAL["blue"], lw=0.4, alpha=0.6, label="α_t for y = 0")
    ax.plot(k, tr[:, 1], color=PAL["red"], lw=1.0, label="α_t for y = 1")
    ax.axhline(0.1, color="#333", ls="--", lw=0.6); ax.set_title(DIRS[dr]); ax.set_ylabel("ACI level α_t")
    if c == 0:
        ax.legend(frameon=False, fontsize=6)
    # running coverage of positive hours, per stay index
    ax = axes[1, c]
    stay_of_hour = np.repeat(np.arange(len(st)), en - st)
    for nm, sets, col in (("MCP-block", s_mcp, METHOD_COLORS["MCP-block"]), ("ACI-MCP", s_aci, METHOD_COLORS["ACI-MCP"])):
        for cls, ls_ in ((1, "-"), (0, "--")):
            msk = yt == cls
            hit = sets[np.arange(len(yt)), yt][msk]
            cum = np.cumsum(hit) / np.arange(1, msk.sum() + 1)
            ax.plot(stay_of_hour[msk] + 1, cum, ls_, color=col, lw=0.9, label=f"{nm}, y = {cls}")
    ax.axhline(0.9, color="#333", ls=":", lw=0.6); ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("target stays processed"); ax.set_ylabel("cumulative coverage")
    if c == 0:
        ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower right")
    aci_rows.append(dict(direction=dr, final_alpha1=float(tr[-1, 1]), final_alpha0=float(tr[-1, 0]),
                         min_alpha1=float(tr[:, 1].min()), max_alpha0=float(tr[:, 0].max())))
fig.tight_layout(); save(fig, f"{FIG}/fig7_aci")
pd.DataFrame(aci_rows).to_csv(f"{AN}/aci_trace_summary_lgbm_s0.csv", index=False)

# ---------------- Fig. 8: annotated case trajectories on the target stream
fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.4))
cases = []
for c, dr in enumerate(DIRS):
    p, split, ratio, _, _ = run_arrays(dr)
    cal, te = split == 2, split == 5
    rng = np.random.default_rng(10_000)
    C = cp.Calib(p[cal], Y[cal], PID[cal])
    cp.block_sample(C.pid, C.y, rng, per_class=False)
    blk = cp.block_sample(C.pid, C.y, rng, per_class=True)
    yt, pt, pidt, ht = Y[te], p[te], PID[te], HOUR[te]
    st, en = stay_bounds(pidt)
    s_mcp, imcp = cp.sets_mondrian(C, pt, 0.1, blk)
    s_aci, info = cp.sets_aci(C, pt, yt, st, en, 0.1, blk, 0.005)
    # pick, deterministically, the first septic stay (40-90 h, onset after 24 h) detected by ACI within the window,
    # and the first non-septic stay of 40-90 h
    sel = []
    for i, (s, e) in enumerate(zip(st, en)):
        lab = yt[s:e]
        if 40 <= e - s <= 90 and lab.any() and np.argmax(lab) >= 24 and not sel:
            sel.append(i)
    for i, (s, e) in enumerate(zip(st, en)):
        if 40 <= e - s <= 90 and not yt[s:e].any():
            sel.append(i); break
    for r, i in enumerate(sel):
        ax = axes[r, c]
        s, e = st[i], en[i]
        t = ht[s:e]
        ax.plot(t, pt[s:e], color="#222", lw=1.0, label="risk p(x)")
        ax.axhline(1 - imcp["q1"], color=METHOD_COLORS["MCP-block"], ls="--", lw=0.8, label="MCP: include 1 above")
        ax.axhline(imcp["q0"], color=METHOD_COLORS["MCP-block"], ls=":", lw=0.8, label="MCP: include 0 below")
        a1 = s_aci[s:e]; m1 = s_mcp[s:e]
        conf_m = m1[:, 1] & ~m1[:, 0]; conf_a = a1[:, 1] & ~a1[:, 0]
        ymax = max(pt[s:e].max(), 1 - imcp["q1"]) * 1.25
        ax.scatter(t[conf_m], np.full(conf_m.sum(), ymax * 0.93), marker="|", s=25, color=METHOD_COLORS["MCP-block"], label="MCP alarm {1}")
        ax.scatter(t[conf_a], np.full(conf_a.sum(), ymax * 0.86), marker="|", s=25, color=METHOD_COLORS["ACI-MCP"], label="ACI alarm {1}")
        ab = a1[:, 0] & a1[:, 1]
        ax.scatter(t[ab], np.full(ab.sum(), ymax * 0.79), marker="|", s=25, color=PAL["purple"], label="ACI abstain {0,1}")
        lab = yt[s:e]
        title = f"stay p{PID[te][s]:06d}"
        if lab.any():
            ts = int(np.argmax(lab)) + 6
            ax.axvspan(ts - 12, ts + 3, color=PAL["green"], alpha=0.10, lw=0)
            ax.axvline(ts, color=PAL["red"], lw=0.8)
            ax.annotate("t_sep", (ts + 0.5, ymax * 0.62), fontsize=6, color=PAL["red"], ha="left")
            ax.annotate("utility window", (ts - 11.5, ymax * 0.70), fontsize=6, color=PAL["green"])
            fa = t[conf_a & (t >= ts - 12) & (t <= ts + 3)]
            lead = ts - fa.min() if len(fa) else None
            title += f" (septic; ACI lead {lead} h)" if lead is not None else " (septic; no ACI alarm in window)"
        else:
            title += f" (non-septic; ACI alarm hours {int(conf_a.sum())}, abstentions {int(ab.sum())})"
        cases.append(dict(direction=dr, stay=int(PID[te][s]), title=title, n_hours=int(e - s),
                          mcp_alarm_hours=int(conf_m.sum()), aci_alarm_hours=int(conf_a.sum()), aci_abstain_hours=int(ab.sum())))
        ax.set_ylim(0, ymax); ax.set_title(DIRS[dr].split(" (")[0] + ": " + title, fontsize=6.5)
        ax.set_xlabel("ICU hour"); ax.set_ylabel("risk")
        if r == 0 and c == 0:
            hh, ll = ax.get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.legend(hh, ll, loc="lower center", ncol=6, frameon=False, fontsize=6)
save(fig, f"{FIG}/fig8_cases")
pd.DataFrame(cases).to_csv(f"{AN}/case_examples.csv", index=False)
print("figures done")
