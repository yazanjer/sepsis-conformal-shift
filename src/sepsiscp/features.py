"""Causal hourly feature construction (only information available up to the current hour)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DEMO, LABEL, LABS, VITALS

SIGNALS = VITALS + LABS
WIN = 6  # hours of the rolling window for vital signs


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per patient-hour with engineered features. ``df`` must be sorted by pid, hour."""
    df = df.sort_values(["hospital", "pid", "hour"]).reset_index(drop=True)
    g = df.groupby("pid", sort=False)
    out = {"hospital": df["hospital"].values, "pid": df["pid"].values, "hour": df["hour"].values,
           "y": df[LABEL].values.astype(np.int8)}
    ff = g[SIGNALS].ffill()
    meas = df[SIGNALS].notna()
    hour = df["hour"].astype(np.float32)
    last_hour = pd.DataFrame(np.where(meas.values, hour.values[:, None], np.nan), columns=SIGNALS)
    last_hour["pid"] = df["pid"].values
    last_hour = last_hour.groupby("pid", sort=False)[SIGNALS].ffill()
    cnt = meas.astype(np.float32)
    cnt["pid"] = df["pid"].values
    cnt = cnt.groupby("pid", sort=False)[SIGNALS].cumsum()
    for c in SIGNALS:
        out[c] = ff[c].values.astype(np.float32)
        out[f"{c}_tsl"] = (hour.values - last_hour[c].values).astype(np.float32)  # time since last
        out[f"{c}_cnt"] = (cnt[c].values / (hour.values + 1.0)).astype(np.float32)  # measurement rate
    # rolling statistics of raw vitals over the last WIN hours (within patient)
    for c in VITALS:
        lag = np.stack([g[c].shift(k).values for k in range(WIN)], axis=1).astype(np.float32)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                out[f"{c}_mean6"] = np.nanmean(lag, axis=1)
                out[f"{c}_min6"] = np.nanmin(lag, axis=1)
                out[f"{c}_max6"] = np.nanmax(lag, axis=1)
                out[f"{c}_std6"] = np.nanstd(lag, axis=1)
        prev = ff.groupby(df["pid"].values, sort=False)[c].shift(WIN).values
        out[f"{c}_d6"] = (ff[c].values - prev).astype(np.float32)
    with np.errstate(all="ignore"):
        out["shock_index"] = (ff["HR"].values / ff["SBP"].values).astype(np.float32)
        out["pulse_pressure"] = (ff["SBP"].values - ff["DBP"].values).astype(np.float32)
        out["bun_creat"] = (ff["BUN"].values / ff["Creatinine"].values).astype(np.float32)
    for c in DEMO:
        out[c] = df[c].values.astype(np.float32)
    feat = pd.DataFrame(out)
    num = feat.columns[4:]
    feat[num] = feat[num].replace([np.inf, -np.inf], np.nan)
    return feat


def feature_columns(feat: pd.DataFrame) -> list[str]:
    return [c for c in feat.columns if c not in ("hospital", "pid", "pid_int", "hour", "y")]


def sequence_inputs(feat: pd.DataFrame, mean: pd.Series, std: pd.Series) -> np.ndarray:
    """Per-hour input matrix for the recurrent/convolutional models: standardised carried-forward
    values (0 where never observed), observed-so-far masks, log time since last measurement, demographics."""
    vals = (feat[SIGNALS] - mean[SIGNALS]) / std[SIGNALS]
    mask = feat[SIGNALS].notna().astype(np.float32).values
    tsl = np.log1p(feat[[f"{c}_tsl" for c in SIGNALS]].fillna(-1).clip(lower=-1).values + 1)
    demo = ((feat[DEMO] - mean[DEMO]) / std[DEMO]).fillna(0).values
    x = np.concatenate([vals.fillna(0).values, mask, tsl, demo], axis=1).astype(np.float32)
    return np.clip(x, -8, 8)


def clinical_columns(feat: pd.DataFrame) -> list[int]:
    """Indices (into feature_columns) of physiological value features only: no measurement-process
    features (time since last, measurement rate) and no administrative fields (Unit1/2, HospAdmTime)."""
    cols = feature_columns(feat)
    drop = ("Unit1", "Unit2", "HospAdmTime", "ICULOS")
    return [i for i, c in enumerate(cols) if not c.endswith(("_tsl", "_cnt")) and c not in drop]
