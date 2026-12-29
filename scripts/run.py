"""Command-line entry point.

  python scripts/run.py prepare --data /workspace/data --feat /workspace/feat.parquet --out OUT
  python scripts/run.py run --feat /workspace/feat.parquet --models lgbm --sources A,B --seeds 0-9 --out OUT
  python scripts/run.py synth --feat /tmp/feat.parquet          # synthetic stand-in (smoke tests only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from sepsiscp.data import LABEL  # noqa: E402
from sepsiscp import data as D  # noqa: E402
from sepsiscp.experiment import log, run_one  # noqa: E402
from sepsiscp.features import build_features, feature_columns  # noqa: E402


def _finish(raw: pd.DataFrame, feat_path: str, out: str | None):
    feat = build_features(raw)
    feat["pid_int"] = feat["pid"].str[1:].astype(np.int64)
    feat = feat.sort_values(["pid_int", "hour"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(feat_path)), exist_ok=True)
    feat.to_parquet(feat_path, index=False)
    log(f"features {feat.shape} -> {feat_path}")
    if out:
        os.makedirs(out, exist_ok=True)
        summarize(raw, feat, out)
    return feat


def summarize(raw, feat, out):
    """Dataset description files used for the data table and the real-sample figure."""
    raw = raw.sort_values(["pid", "hour"])
    pt = raw.groupby("pid").agg(hospital=("hospital", "first"), septic=(LABEL, "max"), los=("hour", "size"),
                                age=("Age", "first"), gender=("Gender", "first"))
    summ = {}
    for h, g in pt.groupby("hospital"):
        rh = raw[raw.hospital == h]
        summ[h] = {"patients": int(len(g)), "septic_patients": int(g.septic.sum()),
                   "septic_frac": float(g.septic.mean()), "hours": int(len(rh)),
                   "pos_hours_frac": float(rh[LABEL].mean()), "los_median": float(g.los.median()),
                   "los_iqr": [float(g.los.quantile(.25)), float(g.los.quantile(.75))],
                   "age_median": float(g.age.median()), "male_frac": float(g.gender.mean()),
                   "missing_frac": {c: float(rh[c].isna().mean()) for c in D.VITALS + D.LABS + D.DEMO}}
    with open(os.path.join(out, "data_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    # hourly values of selected variables (binned) by hospital and label, for distribution plots
    bins = {"HR": np.arange(20, 201, 4), "Temp": np.arange(33, 42.01, 0.2), "MAP": np.arange(20, 161, 4),
            "Resp": np.arange(0, 61, 1.5), "Lactate": np.arange(0, 15.01, 0.3), "WBC": np.arange(0, 50.1, 1)}
    hist = []
    for c, b in bins.items():
        for (h, yv), g in raw.groupby(["hospital", LABEL]):
            cnt, _ = np.histogram(g[c].dropna().values, bins=b)
            hist.append({"var": c, "hospital": h, "label": int(yv), "edges": b.tolist(), "counts": cnt.tolist()})
    with open(os.path.join(out, "data_hist.json"), "w") as fh:
        json.dump(hist, fh)
    # example stays (real rows) for the sample figure: two septic and one non-septic per hospital
    rng = np.random.default_rng(7)
    ex = []
    for h in ("A", "B"):
        g = pt[(pt.hospital == h) & (pt.los.between(40, 90))]
        for sep, k in ((1, 2), (0, 1)):
            ids = g[g.septic == sep].index.values
            ex += list(rng.choice(ids, k, replace=False))
    raw[raw.pid.isin(ex)].to_csv(os.path.join(out, "example_stays.csv"), index=False)
    # compact per-row meta (labels, stay ids, hours) so that conformal analyses can be re-run from the scores
    np.savez_compressed(os.path.join(out, "meta.npz"), y=feat.y.values.astype(np.int8),
                        pid=feat.pid_int.values.astype(np.int32), hour=feat.hour.values.astype(np.int16),
                        hospital=(feat.hospital.values == "B").astype(np.int8))
    log(f"summary written to {out}")


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "synth"])
    ap.add_argument("--data"); ap.add_argument("--feat", required=True); ap.add_argument("--out")
    ap.add_argument("--models", default="lgbm"); ap.add_argument("--sources", default="A,B")
    ap.add_argument("--seeds", default="0-4"); ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--synth-n", type=int, default=600)
    ap.add_argument("--save-models", default="")
    a = ap.parse_args()
    if a.cmd == "synth":
        raw = pd.concat([D.synthetic(a.synth_n, "A"), D.synthetic(a.synth_n, "B")], ignore_index=True)
        _finish(raw, a.feat, a.out)
    elif a.cmd == "prepare":
        raw = pd.concat([D.load_hospital(os.path.join(a.data, "training_setA"), "A", os.cpu_count()),
                         D.load_hospital(os.path.join(a.data, "training_setB"), "B", os.cpu_count())],
                        ignore_index=True)
        log(f"raw rows {len(raw)}, patients {raw.pid.nunique()}")
        _finish(raw, a.feat, a.out)
    else:
        feat = pd.read_parquet(a.feat)
        X = feat[feature_columns(feat)].values.astype(np.float32)
        log(f"features {X.shape}")
        for mk in a.models.split(","):
            for src in a.sources.split(","):
                for s in parse_seeds(a.seeds):
                    if os.path.exists(os.path.join(a.out, f"metrics_{mk}_{src}2{'B' if src == 'A' else 'A'}_s{s}.csv")):
                        continue
                    model, _, diag = run_one(mk, src, s, feat, X, a.out, a.n_jobs)
                    if a.save_models:
                        save_model(model, mk, diag["tag"], a.save_models)


def save_model(model, kind, tag, d):
    os.makedirs(d, exist_ok=True)
    if kind == "lgbm":
        model.booster_.save_model(os.path.join(d, f"{tag}.txt"))
    else:
        import torch
        torch.save(model.state_dict(), os.path.join(d, f"{tag}.pt"))


if __name__ == "__main__":
    main()
