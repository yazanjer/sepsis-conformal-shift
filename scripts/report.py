"""Tables, statistics and the numbers quoted in the manuscript, from the run metric files.
  python scripts/report.py      -> results/analysis/{numbers.json, table*.csv, tests.csv}
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/analysis"); os.makedirs(OUT, exist_ok=True)
DIRS = {"A2B": "A→B", "B2A": "B→A"}
MODELS = {"lgbm": "LightGBM", "gru": "GRU", "tcn": "TCN"}


def load():
    """Metrics recomputed by scripts/analyze.py from the saved score files (identical to the run metric files for every method evaluated, plus stay-weighted coverage)."""
    d = pd.read_csv(os.path.join(OUT, "metrics_all.csv"))
    dg = pd.read_csv(os.path.join(OUT, "diag_all.csv"))
    return d, dg


def ms(x, nd=3, pct=False):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return "-"
    f = 100 if pct else 1
    return f"{f * x.mean():.{nd}f} ± {f * x.std(ddof=1):.{nd}f}" if len(x) > 1 else f"{f * x.mean():.{nd}f}"


def main():
    d, dg = load()
    N = {}
    summ = json.load(open(os.path.join(ROOT, "results/_data/data_summary.json")))
    A, B = summ["A"], summ["B"]
    N.update(nA=A["patients"], nB=B["patients"], hoursA=A["hours"], hoursB=B["hours"],
             sepA=f"{100 * A['septic_frac']:.1f}", sepB=f"{100 * B['septic_frac']:.1f}",
             posA=f"{100 * A['pos_hours_frac']:.2f}", posB=f"{100 * B['pos_hours_frac']:.2f}",
             etco2B=f"{100 * (1 - B['missing_frac']['EtCO2']):.1f}")
    N["table2"] = [
        ["Stays", f"{A['patients']:,}", f"{B['patients']:,}"],
        ["Septic stays, n (%)", f"{A['septic_patients']:,} ({100 * A['septic_frac']:.1f})", f"{B['septic_patients']:,} ({100 * B['septic_frac']:.1f})"],
        ["Hourly rows", f"{A['hours']:,}", f"{B['hours']:,}"],
        ["Positive hours (%)", f"{100 * A['pos_hours_frac']:.2f}", f"{100 * B['pos_hours_frac']:.2f}"],
        ["ICU length of stay, h, median (IQR)", f"{A['los_median']:.0f} ({A['los_iqr'][0]:.0f}-{A['los_iqr'][1]:.0f})", f"{B['los_median']:.0f} ({B['los_iqr'][0]:.0f}-{B['los_iqr'][1]:.0f})"],
        ["Age, years, median", f"{A['age_median']:.1f}", f"{B['age_median']:.1f}"],
        ["Male (%)", f"{100 * A['male_frac']:.1f}", f"{100 * B['male_frac']:.1f}"],
        ["Hours with HR recorded (%)", f"{100 * (1 - A['missing_frac']['HR']):.1f}", f"{100 * (1 - B['missing_frac']['HR']):.1f}"],
        ["Hours with lactate recorded (%)", f"{100 * (1 - A['missing_frac']['Lactate']):.1f}", f"{100 * (1 - B['missing_frac']['Lactate']):.1f}"],
        ["Hours with EtCO2 recorded (%)", f"{100 * (1 - A['missing_frac']['EtCO2']):.1f}", f"{100 * (1 - B['missing_frac']['EtCO2']):.1f}"],
    ]
    # ---- Table 3: discrimination
    th = d[d.method == "Threshold"]
    rows = []
    for m in MODELS:
        for dr in DIRS:
            g = th[(th.model == m) & (th.direction == dr)]
            if g.empty:
                continue
            gi, gc = g[g.scenario == "in_domain"], g[g.scenario == "cross"]
            rows.append([MODELS[m], DIRS[dr], str(gi.seed.nunique()), ms(gi.auroc), ms(gc.auroc), ms(gi.auprc), ms(gc.auprc),
                         ms(gi.conf_utility), ms(gc.conf_utility)])
    N["table3"] = rows
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table3_discrimination.csv"), index=False)
    for dr in DIRS:
        g = th[(th.model == "lgbm") & (th.direction == dr)]
        N[f"auc_in_{dr}"] = f"{g[g.scenario == 'in_domain'].auroc.mean():.3f}"
        N[f"auc_x_{dr}"] = f"{g[g.scenario == 'cross'].auroc.mean():.3f}"
        N[f"util_thr_in_{dr}"] = f"{g[g.scenario == 'in_domain'].conf_utility.mean():.3f}"
        N[f"util_thr_x_{dr}"] = f"{g[g.scenario == 'cross'].conf_utility.mean():.3f}"
    # ---- Table 4: main LightGBM cross-hospital comparison at alpha 0.1
    meths = ["SCP-hour", "SCP-block", "MCP-block", "WMCP-block", "WMCP-block-clin", "WMCP-block-clin-ess", "ACI-MCP", "Oracle-MCP", "Threshold"]
    lg = d[(d.model == "lgbm") & (d.scenario == "cross") & ((d.alpha.round(3) == 0.1) | (d.method == "Threshold"))]
    rows = []
    for dr in DIRS:
        for mth in meths:
            g = lg[(lg.direction == dr) & (lg.method == mth)]
            rows.append([f"{DIRS[dr]}: {mth}", ms(g.coverage_pos), ms(g.coverage_neg), ms(g.coverage_neg_pw), ms(g.set_size, 2), ms(g.abstain_rate, 1, True),
                         ms(g.conf_sens, 1, True), ms(g.conf_ppv, 1, True), ms(g.conf_lead_median, 1), ms(g.conf_utility)])
    N["table4"] = rows
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table4_main.csv"), index=False)
    # in-domain reference numbers
    ind = d[(d.model == "lgbm") & (d.scenario == "in_domain") & (d.alpha.round(3) == 0.1)]
    for dr in DIRS:
        for mth in ["MCP-block", "SCP-block", "ACI-MCP"]:
            g = ind[(ind.direction == dr) & (ind.method == mth)]
            N[f"in_{mth}_{dr}_pos"] = f"{g.coverage_pos.mean():.3f}"; N[f"in_{mth}_{dr}_neg"] = f"{g.coverage_neg.mean():.3f}"
            N[f"in_{mth}_{dr}_pos_pw"] = f"{g.coverage_pos_pw.mean():.3f}"; N[f"in_{mth}_{dr}_neg_pw"] = f"{g.coverage_neg_pw.mean():.3f}"
            N[f"in_{mth}_{dr}_util"] = f"{g.conf_utility.mean():.3f}"
        for mth in meths:
            g = lg[(lg.direction == dr) & (lg.method == mth)]
            key = f"{mth}_{dr}"
            for col in ["coverage_pos", "coverage_neg", "coverage_pos_pw", "coverage_neg_pw", "set_size", "abstain_rate", "conf_sens", "conf_ppv", "conf_utility",
                        "cons_sens", "cons_ppv", "cons_utility", "conf_lead_median", "conf_alarms_per_day_nonseptic", "coverage"]:
                N[f"{key}_{col}"] = float(g[col].mean()) if len(g) else None
                N[f"{key}_{col}_sd"] = float(g[col].std(ddof=1)) if len(g) > 1 else None
    # ---- Table 5: all models, key methods
    rows = []
    for m in MODELS:
        for dr in DIRS:
            g0 = d[(d.model == m) & (d.direction == dr) & (d.scenario == "cross") & (d.alpha.round(3) == 0.1)]
            if g0.empty:
                continue
            for mth in ["MCP-block", "WMCP-block-clin-ess", "ACI-MCP", "Oracle-MCP"]:
                g = g0[g0.method == mth]
                rows.append([f"{MODELS[m]} {DIRS[dr]}: {mth}", ms(g.coverage_pos), ms(g.coverage_neg), ms(g.set_size, 2),
                             ms(g.conf_sens, 1, True), ms(g.conf_ppv, 1, True), ms(g.conf_utility)])
    N["table5"] = rows
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table5_models.csv"), index=False)
    # ---- statistics: paired t-tests over seeds, Holm across the family
    tests = []
    x = d[(d.scenario == "cross") & ((d.alpha.round(3) == 0.1) | (d.method == "Threshold"))]
    comps = [("ACI-MCP", "MCP-block", "covdev_pos"), ("ACI-MCP", "MCP-block", "covdev_neg"),
             ("WMCP-block-clin-ess", "MCP-block", "covdev_pos"), ("ACI-MCP", "Oracle-MCP", "covdev_pos"),
             ("ACI-MCP", "MCP-block", "conf_utility"), ("Threshold", "MCP-block", "conf_utility"),
             ("WMCP-block-clin-ess", "MCP-block", "conf_utility")]
    x = x.copy()
    x["covdev_pos"] = (x.coverage_pos - 0.9).abs(); x["covdev_neg"] = (x.coverage_neg - 0.9).abs()
    for m in MODELS:
        for dr in DIRS:
            for a, b, col in comps:
                ga = x[(x.model == m) & (x.direction == dr) & (x.method == a)].set_index("seed")[col]
                gb = x[(x.model == m) & (x.direction == dr) & (x.method == b)].set_index("seed")[col]
                s = ga.index.intersection(gb.index)
                if len(s) < 3:
                    continue
                diff = ga[s] - gb[s]
                t, p = stats.ttest_rel(ga[s], gb[s])
                tests.append(dict(model=m, direction=dr, a=a, b=b, metric=col, n=len(s), mean_diff=diff.mean(),
                                  sd_diff=diff.std(ddof=1), t=t, p=p))
    T = pd.DataFrame(tests)
    if len(T):
        order = np.argsort(T.p.values); m_ = len(T); adj = np.empty(m_); run = 0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (m_ - r) * T.p.values[i])); adj[i] = run
        T["p_holm"] = adj
    T.to_csv(os.path.join(OUT, "tests.csv"), index=False)
    N["tests"] = T.to_dict(orient="records")
    # ---- diagnostics of the weights
    for dr in DIRS:
        g = dg[(dg.model == "lgbm") & (dg.direction == dr)]
        for k in ["domain_auc_heldout_all", "domain_auc_heldout_clin", "ess_cal_blockpos_all", "ess_cal_blockneg_all",
                  "ess_cal_blockpos_clin", "ess_cal_blockneg_clin", "n_cal_blockpos", "n_cal_blockneg", "lambda_all", "lambda_clin"]:
            if k in g:
                N[f"diag_{k}_{dr}"] = float(g[k].mean()); N[f"diag_{k}_{dr}_min"] = float(g[k].min()); N[f"diag_{k}_{dr}_max"] = float(g[k].max())
    N["dom_auc_all"] = f"{np.floor(1e4 * min(dg[dg.model == 'lgbm'].domain_auc_heldout_all.min(), dg[dg.model == 'lgbm'].domain_auc_heldout_clin.min())) / 1e4:.4f}"
    # alpha sensitivity summary
    al = d[(d.model == "lgbm") & (d.scenario == "cross")].groupby(["direction", "method", "alpha"])[["coverage_pos", "coverage_neg", "set_size", "conf_utility"]].mean()
    al.to_csv(os.path.join(OUT, "alpha_sensitivity.csv"))
    gam = d[(d.model == "lgbm") & (d.scenario == "cross") & (d.alpha.round(3) == 0.1) & d.method.str.startswith("ACI")]
    gam.groupby(["direction", "method"])[["coverage_pos", "coverage_neg", "set_size", "conf_utility", "conf_sens", "conf_ppv"]].agg(["mean", "std"]).to_csv(os.path.join(OUT, "aci_gamma.csv"))
    N["aci_gamma"] = {f"{dr}|{mth}": {c: float(gam[(gam.direction == dr) & (gam.method == mth)][c].mean())
                                     for c in ["coverage_pos", "coverage_neg", "set_size", "conf_utility"]}
                      for dr in DIRS for mth in gam.method.unique()}
    N["seeds"] = {m: int(d[d.model == m].seed.nunique()) for m in d.model.unique()}
    json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float, ensure_ascii=False)
    print(pd.DataFrame(N["table4"]).to_string())
    print(T.round(4).to_string())


if __name__ == "__main__":
    main()
