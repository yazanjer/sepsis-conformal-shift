# sepsis-conformal-shift

Code and results of the article *Distribution-Shift-Aware Conformal Prediction for Early Sepsis Detection across Hospitals*.

The study tests whether conformal prediction sets for hourly sepsis alarms keep their coverage when a model built in one hospital is used in another.

## Contents

| Path | Content |
|---|---|
| `src/sepsiscp/` | data loading, causal features, models, conformal procedures, metrics and challenge utility |
| `scripts/` | download, runs, analysis and figures |
| `configs/experiment.yaml` | settings |
| `results/analysis/` | tables, tests and `numbers.json` |
| `docs/RESULTS.md` | trace of the reported values |

## Installation

```
pip install -r requirements.txt
```

## Data

No dataset is redistributed here. Obtain the data from the owners, under their own terms:

- PhysioNet/CinC Challenge 2019 training sets A and B (https://physionet.org/content/challenge-2019/1.0.0/), downloaded by `scripts/fetch_s3.py`

## Use

```
python scripts/fetch_s3.py data
python scripts/run.py prepare --data data --feat feat.parquet --out results/_data
python scripts/run.py run --feat feat.parquet --models lgbm --sources A,B --seeds 0-9 --out results/lgbm
python scripts/run.py run --feat feat.parquet --models gru --sources A,B --seeds 0-4 --out results/seq
python scripts/run.py run --feat feat.parquet --models tcn --sources A,B --seeds 0-4 --out results/tcn
python scripts/analyze.py results/lgbm results/seq results/tcn && python scripts/report.py
```

## Archive

Trained models and run outputs are held on Zenodo under the reserved DOI 10.5281/zenodo.25410966. The record is restricted until the article is published.

## Notes on provenance

This is a cleaned release of the development repository. Commit and branch identifiers in the documents and result files (for example `r/<run>`) refer to that repository, and the dates of any pre-registered plan rest on its history. Working notes, job-control scripts and upload scripts were removed, and result uploads were replaced by local storage. The methods and the reported results were not changed.

## Licence

The code is released under the MIT licence (see `LICENSE`). Datasets and third-party pretrained models keep their own licences.
