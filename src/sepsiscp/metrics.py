"""Hour-level set metrics, patient-level alarm metrics and utility for a prediction-set matrix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .utility import UtilityTable

EARLY, LATE = -12, 3  # alarm window around t_sepsis (= first positive label hour + 6), challenge convention


def stay_bounds(pid: np.ndarray):
    """Start/end indices of contiguous stays (rows sorted by patient, hour)."""
    chg = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    return chg, np.r_[chg[1:], len(pid)]


def set_metrics(sets: np.ndarray, y: np.ndarray) -> dict:
    cov = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    return {
        "coverage": float(cov.mean()),
        "coverage_pos": float(cov[y == 1].mean()) if (y == 1).any() else np.nan,
        "coverage_neg": float(cov[y == 0].mean()),
        "set_size": float(size.mean()),
        "abstain_rate": float((size == 2).mean()),
        "empty_rate": float((size == 0).mean()),
        "singleton_rate": float((size == 1).mean()),
        "alarm_conf_rate": float((sets[:, 1] & ~sets[:, 0]).mean()),
        "alarm_cons_rate": float(sets[:, 1].mean()),
    }


class StayIndex:
    """Per-hour helpers for vectorised patient-level alarm metrics."""

    def __init__(self, y, starts, ends):
        self.starts = starts
        n = len(y)
        t = np.zeros(n, np.int64); ts = np.full(n, 10 ** 9, np.int64)
        septic = np.maximum.reduceat(y, starts).astype(bool)
        for i, (s, e) in enumerate(zip(starts, ends)):
            t[s:e] = np.arange(e - s)
            if septic[i]:
                ts[s:e] = int(np.argmax(y[s:e])) + 6
        self.t, self.ts, self.septic = t, ts, septic
        self.win = (t >= ts + EARLY) & (t <= ts + LATE)
        self.len = ends - starts
        self.big = np.int64(10 ** 9)


def alarm_metrics(alarm: np.ndarray, y: np.ndarray, starts, ends, util: UtilityTable, idx: StayIndex = None) -> dict:
    idx = idx or StayIndex(y, starts, ends)
    al = alarm.astype(bool)
    win = al & idx.win
    hit = np.maximum.reduceat(win.astype(np.int8), starts).astype(bool)
    anyal = np.maximum.reduceat(al.astype(np.int8), starts).astype(bool)
    first = np.minimum.reduceat(np.where(win, idx.t, idx.big), starts)
    tsp = idx.ts[starts]
    sep = idx.septic
    tp = int((sep & hit).sum()); fn = int((sep & ~hit).sum())
    fp = int((~sep & anyal).sum()); tn = int((~sep & ~anyal).sum())
    leads = (tsp - first)[sep & hit]
    nonsep_rows = ~np.repeat(sep, idx.len)
    burden_h = int(nonsep_rows.sum()); burden_alarm = int((al & nonsep_rows).sum())
    return {
        "sens": tp / max(tp + fn, 1), "ppv": tp / max(tp + fp, 1), "spec": tn / max(tn + fp, 1),
        "lead_median": float(np.median(leads)) if len(leads) else np.nan,
        "lead_mean": float(np.mean(leads)) if len(leads) else np.nan,
        "alarms_per_day_nonseptic": 24.0 * burden_alarm / max(burden_h, 1),
        "utility": util(al), "n_septic": tp + fn, "n_nonseptic": tn + fp,
    }


def patient_weighted_coverage(sets, y, starts) -> dict:
    """Coverage with every stay weighted equally (mean over stays of the within-stay coverage of the
    hours of class k). This is the quantity guaranteed by one-hour-per-stay (block) calibration."""
    cov = sets[np.arange(len(y)), y].astype(float)
    out = {}
    for k, name in ((1, "pos"), (0, "neg")):
        m = (y == k).astype(float)
        num = np.add.reduceat(cov * m, starts); den = np.add.reduceat(m, starts)
        ok = den > 0
        out[f"coverage_{name}_pw"] = float(np.mean(num[ok] / den[ok])) if ok.any() else np.nan
    return out


def evaluate_sets(sets, y, starts, ends, util, idx: StayIndex = None) -> dict:
    idx = idx or StayIndex(y, starts, ends)
    m = set_metrics(sets, y)
    m.update(patient_weighted_coverage(sets, y, starts))
    conf = sets[:, 1] & ~sets[:, 0]   # confident alarm: set == {1}
    cons = sets[:, 1]                 # conservative alarm: sepsis not ruled out (1 in set)
    for name, al in (("conf", conf), ("cons", cons)):
        for k, v in alarm_metrics(al, y, starts, ends, util, idx).items():
            m[f"{name}_{k}"] = v
    return m


def discrimination(p, y) -> dict:
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "prevalence_hour": float(y.mean())}


def best_threshold_utility(p, y, starts, ends, grid=None):
    """Threshold maximising the normalised utility (non-conformal reference, tuned on source data)."""
    util = UtilityTable(y, starts, ends)
    grid = np.quantile(p, np.linspace(0.80, 0.999, 60)) if grid is None else grid
    vals = [util(p >= t) for t in grid]
    j = int(np.argmax(vals))
    return float(grid[j]), float(vals[j])
