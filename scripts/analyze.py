"""Re-evaluate every saved run (hourly risks + domain probabilities saved by the runs) with the full
set of conformal variants, including the ESS-tempered weighted methods (Eq. 7) and the ACI step-size
sensitivity. Writes results/analysis/metrics_all.csv and diag_all.csv.
  python scripts/analyze.py results/lgbm results/seq
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from sepsiscp import conformal as cp  # noqa: E402
from sepsiscp.experiment import evaluate_run, tempered_weights  # noqa: E402

ESS_FRAC = 0.25


def main(dirs):
    meta = np.load(os.path.join(ROOT, "results/_data/meta.npz"))
    feat = pd.DataFrame({"y": meta["y"].astype(np.int8), "pid_int": meta["pid"].astype(np.int64)})
    out = os.path.join(ROOT, "results/analysis"); os.makedirs(out, exist_ok=True)
    rows, diags = [], []
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(ROOT, d, "scores_*.npz")))
    for f in files:
        tag = os.path.basename(f)[7:-4]
        cache = os.path.join(out, "runs", f"{tag}.csv")
        model, direc, s = tag.split("_"); seed = int(s[1:])
        z = np.load(f)
        p = z["p"].astype(np.float32); split = z["split"]; ratio = float(z["ratio"])
        sig = lambda a: 1.0 / (1.0 + np.exp(-a.astype(np.float64)))
        dom = {"all": sig(z["dom_logit"]), "clin": sig(z["dom_clin_logit"])}
        extra, lamd = tempered_weights(dom, ratio, split == 2, ESS_FRAC)
        lam = {k[7:]: v for k, v in lamd.items()}
        if os.path.exists(cache):
            r = pd.read_csv(cache)
            dg = json.load(open(cache[:-4] + ".json"))
        else:
            t0 = time.time()
            rr, dg = evaluate_run(p, dom, ratio, feat, split, seed=seed, weights=extra,
                                  aci_gammas=[0.001, 0.02])
            r = pd.DataFrame(rr)
            for k, v in (("seed", seed), ("direction", direc), ("model", model)):
                r.insert(0, k, v)
            dg.update(tag=tag, model=model, direction=direc, seed=seed,
                      **{f"lambda_{k}": v for k, v in lam.items()})
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            r.to_csv(cache, index=False)
            json.dump(dg, open(cache[:-4] + ".json", "w"), default=float, indent=1)
            print(f"{tag}: {time.time() - t0:.0f}s lambda {lam}", flush=True)
        rows.append(r); diags.append(dg)
    pd.concat(rows).to_csv(os.path.join(out, "metrics_all.csv"), index=False)
    pd.DataFrame(diags).to_csv(os.path.join(out, "diag_all.csv"), index=False)
    print(f"{len(files)} runs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
