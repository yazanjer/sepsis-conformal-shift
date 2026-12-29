"""Loading of the PhysioNet/CinC 2019 sepsis challenge files (hourly PSV, one file per ICU stay)
and a small synthetic stand-in with the same schema (used only for CPU smoke tests)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
        "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
DEMO = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
LABEL = "SepsisLabel"
COLUMNS = VITALS + LABS + DEMO + [LABEL]


def _read_one(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    df = df.reindex(columns=COLUMNS)
    df.insert(0, "hour", np.arange(len(df), dtype=np.int32))
    df.insert(0, "pid", os.path.basename(path).split(".")[0])
    return df


def load_hospital(directory: str, hospital: str, workers: int = 8) -> pd.DataFrame:
    """Read every p*.psv file in ``directory`` (training_setA = hospital A, training_setB = B)."""
    files = sorted(glob.glob(os.path.join(directory, "*.psv")))
    if not files:
        raise FileNotFoundError(f"no .psv files in {directory}")
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_read_one, files, chunksize=256))
    else:
        parts = [_read_one(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    df.insert(0, "hospital", hospital)
    for c in COLUMNS:
        df[c] = df[c].astype(np.float32)
    df[LABEL] = df[LABEL].fillna(0).astype(np.int8)
    return df


def synthetic(n_patients: int, hospital: str, seed: int = 0) -> pd.DataFrame:
    """Synthetic stays with the challenge schema. NOT real data; only for smoke tests."""
    rng = np.random.default_rng(seed + (0 if hospital == "A" else 1000))
    shift = 0.0 if hospital == "A" else 0.6
    rows = []
    for i in range(n_patients):
        T = int(rng.integers(8, 80))
        septic = rng.random() < (0.08 if hospital == "A" else 0.05)
        onset = int(rng.integers(6, T)) if septic and T > 12 else None
        base = rng.normal(0, 1, len(COLUMNS) - 1)
        X = base + rng.normal(0, 0.5, (T, len(COLUMNS) - 1)) + shift
        if onset is not None:
            ramp = np.clip((np.arange(T) - (onset - 12)) / 12.0, 0, 2)[:, None]
            X[:, :8] += ramp * 1.5
        miss = rng.random(X.shape) < np.r_[np.full(8, 0.15 + 0.2 * shift), np.full(26, 0.9),
                                            np.zeros(6)][None, :]
        X[miss] = np.nan
        df = pd.DataFrame(X, columns=COLUMNS[:-1])
        df["ICULOS"] = np.arange(1, T + 1)
        df["Gender"] = float(rng.integers(0, 2))
        df["Age"] = float(rng.integers(18, 90))
        if hospital == "B":
            df["Unit1"] = np.nan
            df["Unit2"] = np.nan
        lab = np.zeros(T, dtype=np.int8)
        if onset is not None:
            lab[max(0, onset - 6):] = 1
        df[LABEL] = lab
        df.insert(0, "hour", np.arange(T, dtype=np.int32))
        df.insert(0, "pid", f"{'p0' if hospital == 'A' else 'p1'}{i:05d}")
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "hospital", hospital)
    for c in COLUMNS[:-1]:
        df[c] = df[c].astype(np.float32)
    return df
