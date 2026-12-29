# RESULTS - Study number trace

Every value in the manuscript is formatted from `results/analysis/numbers.json` (written by `scripts/report.py`) or read
from `results/analysis/metrics_all.csv` (written by `scripts/analyze.py`, which recomputes every metric from the hourly
scores `scores_*.npz` of the runs; the recomputed metrics matched the run metrics with max |diff| = 0).

## Provenance

| Job | Code commit | Result branch | Seeds |
|---|---|---|---|
| data + features | 7c97e85 | branch r/data commit cd13af69fa84b9fe3307f6376f658986fff6bc58 | - |
| LightGBM | c1ff733 | branch r/lgbm commit 1a1f79a72a79e68b9fb70be4f64e06f79efd52a9 | 0-9 (10) |
| GRU | bafc8da | branch r/seq commit 14abb5bb16a122a1ba91d18a9c88a3837ad5fb28 (GRU files only) | 0-4 (5) |
| TCN | 8f3cf4c | branch r/tcn commit a697b0f880ac20fe9543215922a555f3571242b2 | 0-4 (5) |

The TCN runs on r/seq (commit bafc8da) are superseded: GroupNorm pooled statistics over time (non-causal).

Scores/models: Zenodo record 25410966 (`sp16_lgbm_outputs.tar.gz`, `sp16_seq_outputs.tar.gz` (GRU), `sp16_tcn_outputs.tar.gz`).

## Data (Table 2, Section 3.3)

Source: `results/_data/data_summary.json` (computed from the raw PSV files; branch r/data).

| Quantity | Value |
|---|---|
| nA | 20336 |
| nB | 20000 |
| sepA | 8.8 |
| sepB | 5.7 |
| hoursA | 790215 |
| hoursB | 761995 |
| posA | 2.17 |
| posB | 1.41 |
| etco2B | 7.6 |

## Discrimination (Table 3, Section 4.1)

Source: `metrics_all.csv`, rows method = Threshold; mean over seeds.

| Key | Value |
|---|---|
| auc_in_A2B | 0.820 |
| auc_x_A2B | 0.795 |
| auc_in_B2A | 0.859 |
| auc_x_B2A | 0.765 |
| util_thr_in_A2B | 0.416 |
| util_thr_x_A2B | 0.306 |
| util_thr_in_B2A | 0.402 |
| util_thr_x_B2A | 0.304 |

Table 3 rows (model, direction, seeds, AUROC in/cross, AUPRC in/cross, utility in/cross):

- LightGBM | A→B | 10 | 0.820 ± 0.006 | 0.795 ± 0.007 | 0.111 ± 0.010 | 0.068 ± 0.005 | 0.416 ± 0.016 | 0.306 ± 0.015
- LightGBM | B→A | 10 | 0.859 ± 0.009 | 0.765 ± 0.010 | 0.119 ± 0.012 | 0.081 ± 0.006 | 0.402 ± 0.030 | 0.304 ± 0.024
- GRU | A→B | 5 | 0.767 ± 0.015 | 0.715 ± 0.021 | 0.077 ± 0.008 | 0.050 ± 0.007 | 0.315 ± 0.025 | 0.158 ± 0.041
- GRU | B→A | 5 | 0.801 ± 0.027 | 0.731 ± 0.014 | 0.084 ± 0.019 | 0.065 ± 0.008 | 0.299 ± 0.062 | 0.269 ± 0.013
- TCN | A→B | 5 | 0.762 ± 0.029 | 0.703 ± 0.021 | 0.090 ± 0.011 | 0.062 ± 0.007 | 0.344 ± 0.026 | 0.210 ± 0.022
- TCN | B→A | 5 | 0.775 ± 0.023 | 0.721 ± 0.019 | 0.104 ± 0.029 | 0.065 ± 0.012 | 0.319 ± 0.060 | 0.250 ± 0.047

## Main comparison, LightGBM, cross-hospital, α = 0.1 (Table 4, Sections 4.2-4.5)

Source: `metrics_all.csv`, model = lgbm, scenario = cross, alpha = 0.1; mean ± SD over seeds 0-9; also `results/analysis/table4_main.csv`.

| Row | Cov1 | Cov0 | Cov0 stay-weighted | Set size | Abstain % | Sens % | PPV % | Lead h | Utility |
|---|---|---|---|---|---|---|---|---|---|
| A→B: SCP-hour | 0.000 ± 0.000 | 0.942 ± 0.003 | 0.978 ± 0.003 | 0.94 ± 0.00 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | - | 0.000 ± 0.000 |
| A→B: SCP-block | 0.000 ± 0.000 | 0.926 ± 0.005 | 0.965 ± 0.004 | 0.92 ± 0.00 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | - | 0.000 ± 0.000 |
| A→B: MCP-block | 0.796 ± 0.025 | 0.910 ± 0.007 | 0.951 ± 0.006 | 1.29 ± 0.05 | 28.6 ± 4.5 | 64.1 ± 2.5 | 14.9 ± 1.1 | 11.7 ± 0.5 | 0.303 ± 0.014 |
| A→B: WMCP-block | 0.998 ± 0.002 | 0.997 ± 0.003 | 0.996 ± 0.004 | 2.00 ± 0.00 | 99.6 ± 0.3 | 3.9 ± 2.1 | 5.5 ± 2.2 | 5.9 ± 0.5 | -0.001 ± 0.004 |
| A→B: WMCP-block-clin | 1.000 ± 0.000 | 0.994 ± 0.003 | 0.994 ± 0.004 | 1.99 ± 0.00 | 99.4 ± 0.3 | 5.9 ± 2.0 | 4.4 ± 1.5 | 6.2 ± 0.6 | 0.002 ± 0.005 |
| A→B: WMCP-block-clin-ess | 0.993 ± 0.005 | 0.925 ± 0.007 | 0.962 ± 0.005 | 1.91 ± 0.01 | 90.6 ± 1.2 | 57.6 ± 3.1 | 16.5 ± 1.3 | 11.8 ± 0.4 | 0.279 ± 0.020 |
| A→B: ACI-MCP | 0.899 ± 0.001 | 0.900 ± 0.000 | 0.932 ± 0.002 | 1.50 ± 0.02 | 50.0 ± 1.8 | 54.2 ± 2.2 | 11.0 ± 0.4 | 11.6 ± 0.7 | 0.211 ± 0.015 |
| A→B: Oracle-MCP | 0.898 ± 0.009 | 0.856 ± 0.005 | 0.900 ± 0.003 | 1.43 ± 0.03 | 43.1 ± 2.9 | 77.5 ± 1.7 | 10.4 ± 0.5 | 11.5 ± 0.7 | 0.294 ± 0.016 |
| A→B: Threshold | 0.520 ± 0.022 | 0.889 ± 0.008 | 0.931 ± 0.008 | 1.00 ± 0.00 | 0.0 ± 0.0 | 70.5 ± 2.9 | 12.5 ± 0.9 | 11.5 ± 0.7 | 0.306 ± 0.015 |
| B→A: SCP-hour | 0.000 ± 0.000 | 0.779 ± 0.022 | 0.813 ± 0.019 | 0.77 ± 0.02 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | - | 0.000 ± 0.000 |
| B→A: SCP-block | 0.000 ± 0.000 | 0.705 ± 0.023 | 0.742 ± 0.022 | 0.70 ± 0.02 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | - | 0.000 ± 0.000 |
| B→A: MCP-block | 0.947 ± 0.014 | 0.653 ± 0.032 | 0.691 ± 0.031 | 1.38 ± 0.03 | 37.8 ± 3.3 | 92.0 ± 1.2 | 10.6 ± 0.3 | 12.0 ± 0.0 | 0.294 ± 0.025 |
| B→A: WMCP-block | 0.999 ± 0.001 | 0.998 ± 0.002 | 0.998 ± 0.003 | 2.00 ± 0.00 | 99.6 ± 0.2 | 1.2 ± 1.5 | 1.9 ± 0.7 | 8.0 ± 1.2 | -0.001 ± 0.002 |
| B→A: WMCP-block-clin | 0.997 ± 0.003 | 0.991 ± 0.002 | 0.988 ± 0.003 | 1.98 ± 0.01 | 98.5 ± 0.7 | 6.5 ± 1.6 | 2.3 ± 0.3 | 7.3 ± 0.7 | -0.007 ± 0.002 |
| B→A: WMCP-block-clin-ess | 0.999 ± 0.001 | 0.839 ± 0.024 | 0.862 ± 0.018 | 1.83 ± 0.03 | 82.8 ± 2.6 | 71.8 ± 5.6 | 11.1 ± 0.6 | 10.9 ± 0.7 | 0.258 ± 0.035 |
| B→A: ACI-MCP | 0.900 ± 0.001 | 0.900 ± 0.000 | 0.917 ± 0.002 | 1.51 ± 0.02 | 51.1 ± 2.3 | 42.3 ± 1.8 | 13.0 ± 0.4 | 11.4 ± 1.0 | 0.164 ± 0.014 |
| B→A: Oracle-MCP | 0.904 ± 0.012 | 0.873 ± 0.006 | 0.901 ± 0.005 | 1.48 ± 0.02 | 48.3 ± 2.3 | 71.7 ± 1.3 | 15.1 ± 1.1 | 10.6 ± 0.7 | 0.295 ± 0.015 |
| B→A: Threshold | 0.712 ± 0.033 | 0.681 ± 0.037 | 0.718 ± 0.035 | 1.00 ± 0.00 | 0.0 ± 0.0 | 90.3 ± 1.9 | 10.8 ± 0.4 | 12.0 ± 0.0 | 0.304 ± 0.024 |

In-domain reference (scenario = in_domain, α = 0.1, means over seeds 0-9):

| Key | Value |
|---|---|
| in_MCP-block_A2B_pos | 0.902 |
| in_MCP-block_A2B_neg | 0.857 |
| in_MCP-block_A2B_pos_pw | 0.903 |
| in_MCP-block_A2B_neg_pw | 0.898 |
| in_MCP-block_A2B_util | 0.409 |
| in_SCP-block_A2B_pos | 0.000 |
| in_SCP-block_A2B_neg | 0.888 |
| in_SCP-block_A2B_pos_pw | 0.000 |
| in_SCP-block_A2B_neg_pw | 0.927 |
| in_SCP-block_A2B_util | 0.000 |
| in_ACI-MCP_A2B_pos | 0.898 |
| in_ACI-MCP_A2B_neg | 0.900 |
| in_ACI-MCP_A2B_pos_pw | 0.899 |
| in_ACI-MCP_A2B_neg_pw | 0.927 |
| in_ACI-MCP_A2B_util | 0.263 |
| in_MCP-block_B2A_pos | 0.907 |
| in_MCP-block_B2A_neg | 0.856 |
| in_MCP-block_B2A_pos_pw | 0.905 |
| in_MCP-block_B2A_neg_pw | 0.901 |
| in_MCP-block_B2A_util | 0.400 |
| in_SCP-block_B2A_pos | 0.000 |
| in_SCP-block_B2A_neg | 0.880 |
| in_SCP-block_B2A_pos_pw | 0.000 |
| in_SCP-block_B2A_neg_pw | 0.920 |
| in_SCP-block_B2A_util | 0.000 |
| in_ACI-MCP_B2A_pos | 0.904 |
| in_ACI-MCP_B2A_neg | 0.900 |
| in_ACI-MCP_B2A_pos_pw | 0.902 |
| in_ACI-MCP_B2A_neg_pw | 0.931 |
| in_ACI-MCP_B2A_util | 0.249 |

## Weighting diagnostics (Section 4.3, Fig. 5)

Source: `results/analysis/diag_all.csv` (from `diag_lgbm_*.json`), seeds 0-9; λ sweep: `lambda_sweep_lgbm_s0.csv` (seed 0).

| Key | Mean | Min | Max |
|---|---|---|---|
| diag_domain_auc_heldout_all_A2B | 0.9999 | 0.9999 | 1 |
| diag_domain_auc_heldout_all_B2A | 0.9999 | 0.9999 | 0.9999 |
| diag_domain_auc_heldout_clin_A2B | 0.9999 | 0.9999 | 0.9999 |
| diag_domain_auc_heldout_clin_B2A | 0.9999 | 0.9999 | 0.9999 |
| diag_ess_cal_blockneg_all_A2B | 21.71 | 2.839 | 58.64 |
| diag_ess_cal_blockneg_all_B2A | 35.24 | 2.588 | 61.35 |
| diag_ess_cal_blockneg_clin_A2B | 30.9 | 10.04 | 60.09 |
| diag_ess_cal_blockneg_clin_B2A | 72.84 | 3.603 | 277.4 |
| diag_ess_cal_blockpos_all_A2B | 2.98 | 1.415 | 7.304 |
| diag_ess_cal_blockpos_all_B2A | 5.244 | 1.34 | 8.876 |
| diag_ess_cal_blockpos_clin_A2B | 4.664 | 2.286 | 7.439 |
| diag_ess_cal_blockpos_clin_B2A | 4.933 | 1.219 | 13.98 |
| diag_lambda_all_A2B | 0.288 | 0.28 | 0.3 |
| diag_lambda_all_B2A | 0.345 | 0.32 | 0.36 |
| diag_lambda_clin_A2B | 0.299 | 0.29 | 0.3 |
| diag_lambda_clin_B2A | 0.361 | 0.34 | 0.38 |
| diag_n_cal_blockneg_A2B | 4028 | 4019 | 4038 |
| diag_n_cal_blockneg_B2A | 3955 | 3946 | 3965 |
| diag_n_cal_blockpos_A2B | 358 | 358 | 358 |
| diag_n_cal_blockpos_B2A | 228 | 228 | 228 |
| dom_auc_all (floor to 4 dp of min over runs and both classifiers) | 0.9998 | | |

## Paired tests (Section 4.4)

Source: `results/analysis/tests.csv` (paired t-tests over seeds, Holm across the family).

| Model | Dir | A | B | Metric | n | Mean diff | Holm p |
|---|---|---|---|---|---|---|---|
| lgbm | A2B | ACI-MCP | MCP-block | covdev_pos | 10 | -0.1025 | 1.74e-05 |
| lgbm | A2B | ACI-MCP | MCP-block | covdev_neg | 10 | -0.0101 | 2.15e-02 |
| lgbm | A2B | WMCP-block-clin-ess | MCP-block | covdev_pos | 10 | -0.0107 | 1.00e+00 |
| lgbm | A2B | ACI-MCP | Oracle-MCP | covdev_pos | 10 | -0.0058 | 9.70e-02 |
| lgbm | A2B | ACI-MCP | MCP-block | conf_utility | 10 | -0.0916 | 4.25e-07 |
| lgbm | A2B | Threshold | MCP-block | conf_utility | 10 | +0.0029 | 1.00e+00 |
| lgbm | A2B | WMCP-block-clin-ess | MCP-block | conf_utility | 10 | -0.0235 | 1.10e-03 |
| lgbm | B2A | ACI-MCP | MCP-block | covdev_pos | 10 | -0.0467 | 7.57e-05 |
| lgbm | B2A | ACI-MCP | MCP-block | covdev_neg | 10 | -0.2465 | 5.76e-08 |
| lgbm | B2A | WMCP-block-clin-ess | MCP-block | covdev_pos | 10 | +0.0516 | 4.72e-05 |
| lgbm | B2A | ACI-MCP | Oracle-MCP | covdev_pos | 10 | -0.0103 | 1.01e-02 |
| lgbm | B2A | ACI-MCP | MCP-block | conf_utility | 10 | -0.1308 | 3.17e-08 |
| lgbm | B2A | Threshold | MCP-block | conf_utility | 10 | +0.0095 | 1.09e-02 |
| lgbm | B2A | WMCP-block-clin-ess | MCP-block | conf_utility | 10 | -0.0369 | 1.61e-01 |
| gru | A2B | ACI-MCP | MCP-block | covdev_pos | 5 | -0.0778 | 1.00e+00 |
| gru | A2B | ACI-MCP | MCP-block | covdev_neg | 5 | -0.0257 | 7.33e-02 |
| gru | A2B | WMCP-block-clin-ess | MCP-block | covdev_pos | 5 | +0.0092 | 1.00e+00 |
| gru | A2B | ACI-MCP | Oracle-MCP | covdev_pos | 5 | -0.0022 | 1.00e+00 |
| gru | A2B | ACI-MCP | MCP-block | conf_utility | 5 | -0.0588 | 5.20e-04 |
| gru | A2B | Threshold | MCP-block | conf_utility | 5 | -0.0095 | 1.00e+00 |
| gru | A2B | WMCP-block-clin-ess | MCP-block | conf_utility | 5 | -0.0342 | 1.00e+00 |
| gru | B2A | ACI-MCP | MCP-block | covdev_pos | 5 | -0.0366 | 3.36e-01 |
| gru | B2A | ACI-MCP | MCP-block | covdev_neg | 5 | -0.1720 | 2.71e-02 |
| gru | B2A | WMCP-block-clin-ess | MCP-block | covdev_pos | 5 | +0.0625 | 8.10e-02 |
| gru | B2A | ACI-MCP | Oracle-MCP | covdev_pos | 5 | -0.0109 | 2.54e-01 |
| gru | B2A | ACI-MCP | MCP-block | conf_utility | 5 | -0.1203 | 1.10e-03 |
| gru | B2A | Threshold | MCP-block | conf_utility | 5 | +0.0061 | 1.00e+00 |
| gru | B2A | WMCP-block-clin-ess | MCP-block | conf_utility | 5 | -0.0141 | 1.00e+00 |
| tcn | A2B | ACI-MCP | MCP-block | covdev_pos | 5 | -0.0949 | 7.83e-02 |
| tcn | A2B | ACI-MCP | MCP-block | covdev_neg | 5 | -0.0193 | 1.61e-01 |
| tcn | A2B | WMCP-block-clin-ess | MCP-block | covdev_pos | 5 | -0.0175 | 1.00e+00 |
| tcn | A2B | ACI-MCP | Oracle-MCP | covdev_pos | 5 | -0.0072 | 4.34e-01 |
| tcn | A2B | ACI-MCP | MCP-block | conf_utility | 5 | -0.0792 | 5.13e-03 |
| tcn | A2B | Threshold | MCP-block | conf_utility | 5 | -0.0007 | 1.00e+00 |
| tcn | A2B | WMCP-block-clin-ess | MCP-block | conf_utility | 5 | -0.0210 | 1.01e-02 |
| tcn | B2A | ACI-MCP | MCP-block | covdev_pos | 5 | -0.0522 | 1.43e-02 |
| tcn | B2A | ACI-MCP | MCP-block | covdev_neg | 5 | -0.1272 | 7.33e-02 |
| tcn | B2A | WMCP-block-clin-ess | MCP-block | covdev_pos | 5 | +0.0464 | 2.15e-02 |
| tcn | B2A | ACI-MCP | Oracle-MCP | covdev_pos | 5 | -0.0191 | 1.15e-01 |
| tcn | B2A | ACI-MCP | MCP-block | conf_utility | 5 | -0.1021 | 1.10e-02 |
| tcn | B2A | Threshold | MCP-block | conf_utility | 5 | -0.0083 | 1.00e+00 |
| tcn | B2A | WMCP-block-clin-ess | MCP-block | conf_utility | 5 | -0.0225 | 7.84e-01 |

## Sensitivity (Fig. 6, Section 4.6)

α sensitivity: `results/analysis/alpha_sensitivity.csv`; ACI step size γ ∈ {0.001, 0.005, 0.02}: `results/analysis/aci_gamma.csv`; both LightGBM seeds 0-9.

## Sequence models (Table 5, Section 4.6)

Source: `metrics_all.csv`, scenario = cross, α = 0.1; `results/analysis/table5_models.csv`.

| Row | Cov1 | Cov0 | Set size | Sens % | PPV % | Utility |
|---|---|---|---|---|---|---|
| LightGBM A→B: MCP-block | 0.796 ± 0.025 | 0.910 ± 0.007 | 1.29 ± 0.05 | 64.1 ± 2.5 | 14.9 ± 1.1 | 0.303 ± 0.014 |
| LightGBM A→B: WMCP-block-clin-ess | 0.993 ± 0.005 | 0.925 ± 0.007 | 1.91 ± 0.01 | 57.6 ± 3.1 | 16.5 ± 1.3 | 0.279 ± 0.020 |
| LightGBM A→B: ACI-MCP | 0.899 ± 0.001 | 0.900 ± 0.000 | 1.50 ± 0.02 | 54.2 ± 2.2 | 11.0 ± 0.4 | 0.211 ± 0.015 |
| LightGBM A→B: Oracle-MCP | 0.898 ± 0.009 | 0.856 ± 0.005 | 1.43 ± 0.03 | 77.5 ± 1.7 | 10.4 ± 0.5 | 0.294 ± 0.016 |
| LightGBM B→A: MCP-block | 0.947 ± 0.014 | 0.653 ± 0.032 | 1.38 ± 0.03 | 92.0 ± 1.2 | 10.6 ± 0.3 | 0.294 ± 0.025 |
| LightGBM B→A: WMCP-block-clin-ess | 0.999 ± 0.001 | 0.839 ± 0.024 | 1.83 ± 0.03 | 71.8 ± 5.6 | 11.1 ± 0.6 | 0.258 ± 0.035 |
| LightGBM B→A: ACI-MCP | 0.900 ± 0.001 | 0.900 ± 0.000 | 1.51 ± 0.02 | 42.3 ± 1.8 | 13.0 ± 0.4 | 0.164 ± 0.014 |
| LightGBM B→A: Oracle-MCP | 0.904 ± 0.012 | 0.873 ± 0.006 | 1.48 ± 0.02 | 71.7 ± 1.3 | 15.1 ± 1.1 | 0.295 ± 0.015 |
| GRU A→B: MCP-block | 0.820 ± 0.088 | 0.909 ± 0.028 | 1.49 ± 0.07 | 53.4 ± 14.0 | 12.8 ± 4.8 | 0.168 ± 0.029 |
| GRU A→B: WMCP-block-clin-ess | 0.989 ± 0.006 | 0.945 ± 0.024 | 1.92 ± 0.03 | 38.4 ± 8.5 | 12.9 ± 5.6 | 0.134 ± 0.058 |
| GRU A→B: ACI-MCP | 0.898 ± 0.001 | 0.900 ± 0.000 | 1.63 ± 0.03 | 44.9 ± 5.6 | 9.5 ± 3.2 | 0.109 ± 0.031 |
| GRU A→B: Oracle-MCP | 0.897 ± 0.004 | 0.866 ± 0.007 | 1.58 ± 0.03 | 62.7 ± 8.3 | 9.7 ± 3.2 | 0.160 ± 0.034 |
| GRU B→A: MCP-block | 0.937 ± 0.023 | 0.728 ± 0.046 | 1.49 ± 0.03 | 79.9 ± 4.2 | 13.3 ± 1.0 | 0.262 ± 0.016 |
| GRU B→A: WMCP-block-clin-ess | 1.000 ± 0.000 | 0.780 ± 0.034 | 1.77 ± 0.03 | 72.2 ± 4.1 | 13.6 ± 0.8 | 0.248 ± 0.024 |
| GRU B→A: ACI-MCP | 0.900 ± 0.001 | 0.900 ± 0.000 | 1.59 ± 0.03 | 37.2 ± 2.1 | 15.4 ± 1.1 | 0.142 ± 0.022 |
| GRU B→A: Oracle-MCP | 0.908 ± 0.011 | 0.862 ± 0.004 | 1.56 ± 0.02 | 63.5 ± 4.9 | 16.9 ± 1.7 | 0.251 ± 0.021 |
| TCN A→B: MCP-block | 0.803 ± 0.034 | 0.919 ± 0.009 | 1.54 ± 0.12 | 49.5 ± 2.8 | 15.2 ± 0.9 | 0.210 ± 0.022 |
| TCN A→B: WMCP-block-clin-ess | 0.980 ± 0.010 | 0.935 ± 0.012 | 1.90 ± 0.01 | 44.2 ± 3.3 | 15.8 ± 1.1 | 0.189 ± 0.026 |
| TCN A→B: ACI-MCP | 0.898 ± 0.000 | 0.900 ± 0.000 | 1.71 ± 0.05 | 43.7 ± 1.3 | 11.6 ± 0.5 | 0.131 ± 0.020 |
| TCN A→B: Oracle-MCP | 0.894 ± 0.009 | 0.854 ± 0.005 | 1.66 ± 0.05 | 61.2 ± 1.8 | 10.9 ± 0.4 | 0.192 ± 0.018 |
| TCN B→A: MCP-block | 0.953 ± 0.011 | 0.773 ± 0.045 | 1.60 ± 0.07 | 76.9 ± 5.2 | 12.2 ± 0.7 | 0.258 ± 0.034 |
| TCN B→A: WMCP-block-clin-ess | 0.999 ± 0.000 | 0.808 ± 0.043 | 1.80 ± 0.04 | 69.7 ± 5.8 | 13.0 ± 0.7 | 0.236 ± 0.015 |
| TCN B→A: ACI-MCP | 0.901 ± 0.001 | 0.900 ± 0.000 | 1.62 ± 0.03 | 43.7 ± 1.6 | 13.9 ± 0.8 | 0.156 ± 0.017 |
| TCN B→A: Oracle-MCP | 0.917 ± 0.014 | 0.858 ± 0.011 | 1.60 ± 0.01 | 67.2 ± 3.3 | 13.8 ± 1.2 | 0.249 ± 0.044 |

## Case examples (Fig. 8, Section 4.7)

Source: `results/analysis/case_examples.csv` (LightGBM seed 0, written by `scripts/fig_results.py`).

direction,stay,title,n_hours,mcp_alarm_hours,aci_alarm_hours,aci_abstain_hours  
A2B,100312,stay p100312 (septic; ACI lead 5 h),49,8,31,10  
A2B,100006,"stay p100006 (non-septic; ACI alarm hours 0, abstentions 11)",47,0,0,11  
B2A,185,stay p000185 (septic; no ACI alarm in window),65,40,0,64  
B2A,1,"stay p000001 (non-septic; ACI alarm hours 48, abstentions 6)",54,48,48,6  


## Figures

| Figure | Script | Inputs |
|---|---|---|
| 1 architecture | scripts/fig_architecture.py | none (diagram) |
| 2 sample stays | scripts/fig_data.py | results/_data/example_stays.csv (raw records) |
| 3 distributions | scripts/fig_data.py | results/_data/data_hist.json |
| 4-8 results | scripts/fig_results.py | metrics_all.csv, diag_all.csv, scores_lgbm_*_s0.npz |
