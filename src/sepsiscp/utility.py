"""PhysioNet/CinC 2019 utility score (re-implementation of evaluate_sepsis_score.py of the challenge)."""
from __future__ import annotations

import numpy as np

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3.0
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def patient_utility(labels: np.ndarray, preds: np.ndarray) -> float:
    n = len(labels)
    if np.any(labels):
        septic, t_sepsis = True, int(np.argmax(labels)) - DT_OPTIMAL
    else:
        septic, t_sepsis = False, np.inf
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b3 = -m3 * DT_OPTIMAL
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + DT_LATE:
            p = bool(preds[t])
            if septic and p:
                if t <= t_sepsis + DT_OPTIMAL:
                    u[t] = max(m1 * (t - t_sepsis) + b1, U_FP)
                elif t <= t_sepsis + DT_LATE:
                    u[t] = m2 * (t - t_sepsis) + b2
            elif (not septic) and p:
                u[t] = U_FP
            elif septic and not p:
                if t <= t_sepsis + DT_OPTIMAL:
                    u[t] = 0.0
                elif t <= t_sepsis + DT_LATE:
                    u[t] = m3 * (t - t_sepsis) + b3
            else:
                u[t] = U_TN
    return float(u.sum())


def normalized_utility(y: np.ndarray, pred: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> float:
    """Normalised utility over patients; ``starts``/``ends`` index each patient's hours in y/pred."""
    obs = best = inact = 0.0
    for s, e in zip(starts, ends):
        lab = y[s:e]
        n = e - s
        bp = np.zeros(n, dtype=bool)
        if lab.any():
            ts = int(np.argmax(lab)) - DT_OPTIMAL
            bp[max(0, int(ts + DT_EARLY)):min(int(ts + DT_LATE + 1), n)] = True
        obs += patient_utility(lab, pred[s:e])
        best += patient_utility(lab, bp)
        inact += patient_utility(lab, np.zeros(n, dtype=bool))
    return (obs - inact) / (best - inact)


class UtilityTable:
    """Vectorised utility: per-hour gains for predicting 1 (u1) and 0 (u0), so that the
    normalised utility of any binary prediction vector is a dot product."""

    def __init__(self, y: np.ndarray, starts: np.ndarray, ends: np.ndarray):
        n = len(y)
        t = np.zeros(n); ts = np.full(n, np.inf); septic = np.zeros(n, bool)
        for s, e in zip(starts, ends):
            t[s:e] = np.arange(e - s)
            lab = y[s:e]
            if lab.any():
                septic[s:e] = True
                ts[s:e] = int(np.argmax(lab)) - DT_OPTIMAL
        m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b1 = -m1 * DT_EARLY
        m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b2 = -m2 * DT_LATE
        m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b3 = -m3 * DT_OPTIMAL
        with np.errstate(invalid="ignore"):
            d = t - ts
            active = t <= ts + DT_LATE
            u1 = np.where(septic, np.where(t <= ts + DT_OPTIMAL, np.maximum(m1 * d + b1, U_FP), m2 * d + b2), U_FP)
            u0 = np.where(septic, np.where(t <= ts + DT_OPTIMAL, 0.0, m3 * d + b3), U_TN)
        self.u1 = np.where(active, u1, 0.0)
        self.u0 = np.where(active, u0, 0.0)
        best = septic & (t >= ts + DT_EARLY) & (t <= ts + DT_LATE)
        self.best = self(best, raw=True)
        self.inact = self.u0.sum()

    def __call__(self, pred: np.ndarray, raw: bool = False) -> float:
        pred = pred.astype(bool)
        val = float(np.where(pred, self.u1, self.u0).sum())
        return val if raw else (val - self.inact) / (self.best - self.inact)
