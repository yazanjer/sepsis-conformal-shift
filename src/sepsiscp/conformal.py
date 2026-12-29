"""Binary conformal prediction sets for hourly sepsis risk.

Non-conformity score of label k for an hour with predicted risk p: s(x, 1) = 1 - p, s(x, 0) = p (Eq. 1).
A label is in the set when its score does not exceed the calibrated threshold of its class (Mondrian)
or the common threshold (marginal). Patient-level exchangeability is obtained by drawing one
calibration hour per patient (per class for Mondrian), so calibration points are i.i.d. across patients.
"""
from __future__ import annotations

import numpy as np


def label_scores(p: np.ndarray) -> np.ndarray:
    """(n, 2) matrix of non-conformity scores for labels 0 and 1."""
    p = p.astype(np.float64)
    return np.stack([p, 1.0 - p], axis=1)


def conformal_quantile(s: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (Eq. 2)."""
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return np.inf
    return float(np.sort(s)[k - 1])


def block_sample(pid: np.ndarray, y: np.ndarray, rng: np.random.Generator, per_class: bool) -> np.ndarray:
    """One random calibration hour per patient (per patient and class when ``per_class``)."""
    key = pid.astype(np.int64) * 2 + (y.astype(np.int64) if per_class else 0)
    order = rng.permutation(len(key))
    _, first = np.unique(key[order], return_index=True)
    return np.sort(order[first])


def weighted_thresholds(cal_s: np.ndarray, cal_w: np.ndarray, test_w: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted conformal quantile of Tibshirani et al. (2019) for each test point (Eq. 5):
    the (1-alpha) quantile of sum_i w_i delta_{s_i} + w(x) delta_{+inf}, normalised."""
    o = np.argsort(cal_s)
    s, w = cal_s[o], cal_w[o]
    cw = np.cumsum(w)
    need = (1 - alpha) * (cw[-1] + test_w)
    k = np.searchsorted(cw, need, side="left")
    thr = np.full(len(test_w), np.inf)
    ok = k < len(s)
    thr[ok] = s[k[ok]]
    return thr


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.maximum((w ** 2).sum(), 1e-300))


class Calib:
    """Calibration data of one run: scores, labels, patient ids and (optional) shift weights."""

    def __init__(self, p, y, pid, w=None):
        self.S = label_scores(p)
        self.y = y.astype(int)
        self.pid = pid
        self.w = w
        self.true = self.S[np.arange(len(y)), self.y]


def sets_marginal(cal: Calib, p_test, alpha, idx=None):
    s = cal.true if idx is None else cal.true[idx]
    q = conformal_quantile(s, alpha)
    return label_scores(p_test) <= q, {"q": q, "n_cal": int(len(s))}


def sets_mondrian(cal: Calib, p_test, alpha, idx=None):
    S = label_scores(p_test)
    out = np.zeros_like(S, dtype=bool)
    info = {}
    idx = np.arange(len(cal.y)) if idx is None else idx
    for k in (0, 1):
        sel = idx[cal.y[idx] == k]
        q = conformal_quantile(cal.true[sel], alpha)
        out[:, k] = S[:, k] <= q
        info[f"q{k}"] = q; info[f"n_cal{k}"] = int(len(sel))
    return out, info


def sets_weighted(cal: Calib, p_test, w_test, alpha, idx, mondrian=True):
    S = label_scores(p_test)
    out = np.zeros_like(S, dtype=bool)
    info = {}
    groups = (0, 1) if mondrian else (None,)
    for k in groups:
        sel = idx if k is None else idx[cal.y[idx] == k]
        thr = weighted_thresholds(cal.true[sel], cal.w[sel], w_test, alpha)
        if k is None:
            out = S <= thr[:, None]
        else:
            out[:, k] = S[:, k] <= thr
            info[f"ess{k}"] = ess(cal.w[sel]); info[f"n_cal{k}"] = int(len(sel))
            info[f"frac_inf_thr{k}"] = float(np.mean(~np.isfinite(thr)))
    return out, info


def sets_aci(cal: Calib, p_test, y_test, starts, ends, alpha, idx, gamma=0.005):
    """Class-conditional adaptive conformal inference (Gibbs and Candes, 2021; Eq. 6) on the target
    stream. Labels of a stay are revealed when the stay ends; the per-class level alpha_t^(k) is
    then updated hour by hour, and the next stay uses the updated levels."""
    S = label_scores(p_test)
    out = np.zeros_like(S, dtype=bool)
    sorted_s = [np.sort(cal.true[idx[cal.y[idx] == k]]) for k in (0, 1)]
    a = np.array([alpha, alpha], dtype=float)
    trace = []

    def q(k, ak):
        n = len(sorted_s[k])
        if ak <= 0:
            return np.inf
        if ak >= 1:
            return -np.inf
        j = int(np.ceil((n + 1) * (1 - ak)))
        return np.inf if j > n else sorted_s[k][j - 1]

    for s, e in zip(starts, ends):
        thr = [q(0, a[0]), q(1, a[1])]
        out[s:e, 0] = S[s:e, 0] <= thr[0]
        out[s:e, 1] = S[s:e, 1] <= thr[1]
        yy = y_test[s:e]
        for k in (0, 1):
            m = yy == k
            if m.any():
                err = ~out[s:e, k][m]
                for ev in err:  # sequential updates within the revealed stay
                    a[k] = a[k] + gamma * (alpha - float(ev))
        trace.append((a[0], a[1]))
    return out, {"alpha_final0": float(a[0]), "alpha_final1": float(a[1]), "trace": np.array(trace, np.float32)}


def ess_tempering(w_cal: np.ndarray, min_frac: float = 0.25, grid=None):
    """Tempered weights w**lam with the largest lam in [0, 1] whose calibration effective sample size
    is at least ``min_frac`` of the calibration size (Eq. 7). Uses calibration features only (no labels
    from the target hospital). Returns lam."""
    grid = np.linspace(1.0, 0.0, 101) if grid is None else grid
    n = len(w_cal)
    lw = np.log(np.maximum(w_cal, 1e-300))
    for lam in grid:
        v = np.exp(lam * (lw - lw.max()))
        if ess(v) >= min_frac * n:
            return float(lam)
    return 0.0
