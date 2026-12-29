"""One experimental run = (base model, direction, seed):
source hospital split by patient into train/val/cal/test; target hospital split by patient into an
unlabelled adaptation half (used only for density-ratio weights and as the labelled pool of the
oracle reference) and a test half. Hourly risks of every row and domain probabilities are saved,
then every conformal method is evaluated in-domain (source test) and across hospitals (target test).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import conformal as cp
from .features import clinical_columns, feature_columns, sequence_inputs
from .metrics import StayIndex, best_threshold_utility, discrimination, evaluate_sets, stay_bounds
from .utility import UtilityTable

SRC_FRAC = {"train": 0.55, "val": 0.10, "cal": 0.20, "test": 0.15}
ALPHAS = (0.05, 0.10, 0.20)
SPLIT_CODE = {"train": 0, "val": 1, "cal": 2, "test": 3, "t_adapt": 4, "t_test": 5}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patient_table(feat: pd.DataFrame) -> pd.DataFrame:
    return feat.groupby("pid_int", sort=False).agg(hospital=("hospital", "first"), septic=("y", "max")).reset_index()


def make_splits(feat: pd.DataFrame, source: str, seed: int) -> np.ndarray:
    """Stratified (by septic status) patient-level split; returns a split code per row."""
    rng = np.random.default_rng(seed)
    pt = patient_table(feat)
    code_of = {}
    for hosp in ("A", "B"):
        for sep in (0, 1):
            ids = pt.loc[(pt.hospital == hosp) & (pt.septic == sep), "pid_int"].values.copy()
            rng.shuffle(ids)
            if hosp == source:
                cuts = np.cumsum([int(round(f * len(ids))) for f in SRC_FRAC.values()])[:-1]
                for name, part in zip(SRC_FRAC, np.split(ids, cuts)):
                    code_of.update({i: SPLIT_CODE[name] for i in part})
            else:
                half = len(ids) // 2
                code_of.update({i: SPLIT_CODE["t_adapt"] for i in ids[:half]})
                code_of.update({i: SPLIT_CODE["t_test"] for i in ids[half:]})
    return feat["pid_int"].map(code_of).values.astype(np.int8)


def fit_predict(model_kind, feat, X, split, seed, n_jobs=-1):
    """Return hourly risk for every row and a small dict of training information."""
    from .models import fit_lgbm, fit_seq, predict_seq
    tr, va = split == 0, split == 1
    if model_kind == "lgbm":
        m = fit_lgbm(X[tr], feat.y.values[tr], X[va], feat.y.values[va], seed, n_jobs)
        p = m.predict_proba(X)[:, 1].astype(np.float32)
        return p, {"best_iteration": int(m.best_iteration_ or 0)}, m
    cols = feature_columns(feat)
    mean = feat.loc[tr, cols].mean(); std = feat.loc[tr, cols].std().replace(0, 1).fillna(1)
    Xs = sequence_inputs(feat, mean, std)
    st, en = stay_bounds(feat.pid_int.values)
    sp = split[st]
    model = fit_seq(model_kind, Xs, feat.y.values.astype(np.float32), st[sp == 0], en[sp == 0],
                    st[sp == 1], en[sp == 1], seed, log=log)
    p = predict_seq(model, Xs, st, en)
    return p, {}, model


def shift_weights(dom_p, ratio):
    """Density-ratio weights w(x) = P(T|x) / P(S|x) * n_S / n_T (Eq. 4)."""
    d = np.clip(dom_p.astype(np.float64), 1e-12, 1 - 1e-12)
    return d / (1 - d) * ratio


def tempered_weights(dom, ratio, cal, min_frac=0.25):
    """ESS-tempered weights w**lam (Eq. 7), lam chosen on source calibration hours only."""
    out, lam = {}, {}
    for k, d in dom.items():
        w = shift_weights(d, ratio)
        lam[f"lambda_{k}"] = cp.ess_tempering(w[cal], min_frac)
        out[f"{k}-ess"] = np.exp(lam[f"lambda_{k}"] * np.log(w))
    return out, lam


def evaluate_run(p, dom, ratio, feat, split, alphas=ALPHAS, seed=0, gamma=0.005, weights=None,
                 aci_gammas=None):
    """All conformal methods, both scenarios. ``dom`` maps a weight-variant name to P(target|x) per row;
    ``weights`` may add ready-made weight vectors (e.g. ESS-tempered variants).
    Returns a list of metric rows and diagnostics."""
    y = feat.y.values.astype(int); pid = feat.pid_int.values
    rng = np.random.default_rng(10_000 + seed)
    cal = split == 2
    dom = dom or {}
    W = {k: shift_weights(v, ratio) for k, v in dom.items()}
    W.update(weights or {})
    C = cp.Calib(p[cal], y[cal], pid[cal])
    blk_m = cp.block_sample(C.pid, C.y, rng, per_class=False)
    blk_c = cp.block_sample(C.pid, C.y, rng, per_class=True)
    # utility-optimal threshold tuned on source calibration patients (non-conformal reference)
    st_c, en_c = stay_bounds(pid[cal])
    thr, _ = best_threshold_utility(p[cal], y[cal], st_c, en_c)
    rows, diag = [], {"threshold": thr}
    adapt = split == 4
    if adapt.any():
        A = cp.Calib(p[adapt], y[adapt], pid[adapt])
        blk_a = cp.block_sample(A.pid, A.y, rng, per_class=True)
    for scen, code in (("in_domain", 3), ("cross", 5)):
        te = split == code
        if not te.any():
            continue
        yt, pt = y[te], p[te]
        st, en = stay_bounds(pid[te])
        util = UtilityTable(yt, st, en)
        sidx = StayIndex(yt, st, en)
        base = discrimination(pt, yt)
        base_rows = evaluate_sets(np.stack([pt < thr, pt >= thr], 1), yt, st, en, util, sidx)
        rows.append(dict(scenario=scen, method="Threshold", alpha=np.nan, **base, **base_rows))
        for a in alphas:
            meths = {
                "SCP-hour": cp.sets_marginal(C, pt, a),
                "SCP-block": cp.sets_marginal(C, pt, a, blk_m),
                "MCP-block": cp.sets_mondrian(C, pt, a, blk_c),
                "ACI-MCP": cp.sets_aci(C, pt, yt, st, en, a, blk_c, gamma),
            }
            for g in (aci_gammas or []):
                meths[f"ACI-MCP-g{g}"] = cp.sets_aci(C, pt, yt, st, en, a, blk_c, g)
            if scen == "cross":
                for wname, w_all in W.items():
                    C.w = w_all[cal]; wt = w_all[te]
                    sfx = "" if wname == "all" else f"-{wname}"
                    meths[f"WSCP-block{sfx}"] = cp.sets_weighted(C, pt, wt, a, blk_m, mondrian=False)
                    meths[f"WMCP-block{sfx}"] = cp.sets_weighted(C, pt, wt, a, blk_c, mondrian=True)
            if scen == "cross" and adapt.any():
                meths["Oracle-MCP"] = cp.sets_mondrian(A, pt, a, blk_a)
            for name, (sets, info) in meths.items():
                r = dict(scenario=scen, method=name, alpha=a, **base, **evaluate_sets(sets, yt, st, en, util, sidx))
                r.update({k: v for k, v in info.items() if np.isscalar(v)})
                rows.append(r)
    te = split == 5
    diag["n_cal_blockpos"] = int((C.y[blk_c] == 1).sum())
    diag["n_cal_blockneg"] = int((C.y[blk_c] == 0).sum())
    for wname, w_all in W.items():
        from sklearn.metrics import roc_auc_score
        wc = w_all[cal]
        if wname in dom:
            diag[f"domain_auc_heldout_{wname}"] = float(roc_auc_score(
                np.r_[np.zeros(cal.sum()), np.ones(te.sum())], np.r_[dom[wname][cal], dom[wname][te]]))
        diag[f"ess_cal_blockpos_{wname}"] = cp.ess(wc[blk_c][C.y[blk_c] == 1])
        diag[f"ess_cal_blockneg_{wname}"] = cp.ess(wc[blk_c][C.y[blk_c] == 0])
    return rows, diag


def run_one(model_kind, source, seed, feat, X, out_dir, n_jobs=-1, alphas=ALPHAS):
    from .models import fit_domain_classifier
    tag = f"{model_kind}_{source}2{'B' if source == 'A' else 'A'}_s{seed}"
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    split = make_splits(feat, source, seed)
    p, info, model = fit_predict(model_kind, feat, X, split, seed, n_jobs)
    log(f"{tag}: fitted in {time.time() - t0:.0f}s {info}")
    need = np.isin(split, [2, 3, 5])
    dom, logits = {}, {}
    for name, cols in (("all", slice(None)), ("clin", clinical_columns(feat))):
        dm, ratio = fit_domain_classifier(X[split == 0][:, cols], X[split == 4][:, cols], seed, n_jobs)
        dom[name] = np.full(len(X), 0.5, np.float64)
        raw = dm.predict(X[need][:, cols], raw_score=True)  # log-odds, kept in float32 (no saturation)
        dom[name][need] = 1.0 / (1.0 + np.exp(-raw))
        logits[name] = np.zeros(len(X), np.float32); logits[name][need] = raw
    extra = tempered_weights(dom, ratio, split == 2)
    rows, diag = evaluate_run(p, dom, ratio, feat, split, alphas, seed, weights=extra[0],
                              aci_gammas=[0.001, 0.02])
    diag.update(extra[1])
    diag.update(info); diag.update(tag=tag, model=model_kind, source=source, seed=seed, ratio=ratio,
                                   seconds=time.time() - t0, commit=os.environ.get("GIT_COMMIT", ""))
    df = pd.DataFrame(rows)
    for k in ("tag", "model", "source", "seed"):
        df.insert(0, k, diag[k])
    df.to_csv(os.path.join(out_dir, f"metrics_{tag}.csv"), index=False)
    with open(os.path.join(out_dir, f"diag_{tag}.json"), "w") as fh:
        json.dump(diag, fh, indent=1, default=float)
    np.savez_compressed(os.path.join(out_dir, f"scores_{tag}.npz"), p=p.astype(np.float32),
                        dom_logit=logits["all"], dom_clin_logit=logits["clin"],
                        split=split, ratio=ratio)
    log(f"{tag}: done in {time.time() - t0:.0f}s")
    return model, df, diag
