# Model Benchmark Report — 2026-12-08

- **Generated:** `2026-12-08 01:41:17`
- **Default Dataset Option:** `benchmark_weekly`
- **Active Filters:** `sumber=all`, `scenarios=all`, `date_from=min`, `date_to=max`
- **Scoring Parity:** All models scored on the identical rows using `max(0, round(pred))` integer dus.

## Registered Models & Data Leakage Status

| Key | Model | Adapter | Dataset | 1w / 2w / Cover Rows | SKUs | Date Span | Leakage Check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old_separate | Old Separate Linear (1w + 2w) | separate_additive | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| pooled_ratio | New Pooled Ratio Linear (model.joblib) | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| naive_r4 | Naive Baseline (roll4) | naive_r4 | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [BASELINE] |
| pooled_huber | Pooled Ratio HuberRegressor | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| pooled_quantile | Pooled Ratio QuantileRegressor (L1/P50) | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| pooled_ridge_log | Pooled Log-Ratio Ridge | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| pooled_xgb_ratio | Pooled Ratio Regularized XGBoost | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |

## Check 1 — Overall Accuracy Comparison

### 1-Week Horizon

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9285 | 7.36 | 8.86% | +0.12 pp | 10.10 | -1.94 | 3.77% | 31.2 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9285 | 7.27 | 8.74% | baseline | 9.64 | +0.19 | 3.10% | 32.5 | 0 |
| Naive Baseline (roll4) | 9285 | 10.73 | 12.91% | +4.17 pp | 13.93 | +0.39 | 10.43% | 35.0 | 0 |
| Pooled Ratio HuberRegressor | 9285 | 7.19 | 8.65% | -0.09 pp | 9.55 | -0.29 | 2.82% | 32.8 | 0 |
| Pooled Ratio QuantileRegressor (L1/P50) | 9285 | 7.18 | 8.64% | -0.10 pp | 9.58 | -0.56 | 2.77% | 32.8 | 0 |
| Pooled Log-Ratio Ridge | 9285 | 7.21 | 8.67% | -0.07 pp | 9.64 | -0.47 | 2.75% | 33.2 | 0 |
| Pooled Ratio Regularized XGBoost | 9285 | 7.14 | 8.59% | -0.15 pp | 9.55 | -0.65 | 2.73% | 33.5 | 0 |

### 2-Week Horizon

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9179 | 8.69 | 10.45% | +0.35 pp | 11.84 | -2.69 | 4.74% | 31.1 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9179 | 8.40 | 10.10% | baseline | 11.17 | +0.02 | 3.56% | 32.3 | 0 |
| Naive Baseline (roll4) | 9179 | 11.23 | 13.51% | +3.41 pp | 14.67 | +0.53 | 9.75% | 35.0 | 0 |
| Pooled Ratio HuberRegressor | 9179 | 8.37 | 10.07% | -0.03 pp | 11.14 | -0.44 | 3.47% | 32.5 | 0 |
| Pooled Ratio QuantileRegressor (L1/P50) | 9179 | 8.39 | 10.09% | -0.00 pp | 11.19 | -0.44 | 3.46% | 32.3 | 0 |
| Pooled Log-Ratio Ridge | 9179 | 8.51 | 10.24% | +0.14 pp | 11.37 | -0.57 | 3.85% | 31.9 | 0 |
| Pooled Ratio Regularized XGBoost | 9179 | 8.33 | 10.02% | -0.08 pp | 11.14 | -0.80 | 3.52% | 31.9 | 0 |

### 2-Week Cover (`h=1 + h=2` per origin)

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9009 | 14.39 | 8.64% | +0.21 pp | 19.58 | -4.61 | 4.01% | 62.3 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9009 | 14.04 | 8.43% | baseline | 18.63 | +0.26 | 3.14% | 64.8 | 0 |
| Naive Baseline (roll4) | 9009 | 18.37 | 11.03% | +2.60 pp | 23.88 | +0.86 | 7.82% | 70.0 | 0 |
| Pooled Ratio HuberRegressor | 9009 | 13.96 | 8.39% | -0.05 pp | 18.52 | -0.68 | 3.00% | 65.4 | 0 |
| Pooled Ratio QuantileRegressor (L1/P50) | 9009 | 13.99 | 8.41% | -0.03 pp | 18.61 | -0.98 | 2.99% | 65.5 | 0 |
| Pooled Log-Ratio Ridge | 9009 | 14.20 | 8.53% | +0.09 pp | 18.87 | -1.01 | 3.21% | 66.3 | 0 |
| Pooled Ratio Regularized XGBoost | 9009 | 13.91 | 8.35% | -0.08 pp | 18.51 | -1.44 | 2.98% | 66.3 | 0 |

## Check 2 — Breakdown by Source, Scenario, and Category

### By `sumber`

| sumber | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% | pooled_quantile 1w% | pooled_quantile 2w% | pooled_quantile cov% | pooled_ridge_log 1w% | pooled_ridge_log 2w% | pooled_ridge_log cov% | pooled_xgb_ratio 1w% | pooled_xgb_ratio 2w% | pooled_xgb_ratio cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% | 7.77% | 9.05% | 7.57% | 7.74% | 9.04% | 7.57% | 7.71% | 9.16% | 7.65% | 7.72% | 9.07% | 7.59% |
| sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% | 8.98% | 10.44% | 8.70% | 8.97% | 10.48% | 8.72% | 9.03% | 10.64% | 8.86% | 8.91% | 10.37% | 8.64% |

### By `skenario`

| skenario | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% | pooled_quantile 1w% | pooled_quantile 2w% | pooled_quantile cov% | pooled_ridge_log 1w% | pooled_ridge_log 2w% | pooled_ridge_log cov% | pooled_xgb_ratio 1w% | pooled_xgb_ratio 2w% | pooled_xgb_ratio cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% | 7.77% | 9.05% | 7.57% | 7.74% | 9.04% | 7.57% | 7.71% | 9.16% | 7.65% | 7.72% | 9.07% | 7.59% |
| baseline | 2840 | 8.88% | 10.41% | 8.69% | 8.92% | 10.33% | 8.74% | 13.02% | 13.57% | 11.17% | 8.85% | 10.30% | 8.67% | 8.84% | 10.33% | 8.68% | 8.86% | 10.44% | 8.76% | 8.78% | 10.20% | 8.60% |
| bolong | 626 | 10.06% | 11.88% | 9.57% | 9.93% | 11.69% | 9.29% | 13.54% | 15.05% | 12.00% | 9.99% | 11.77% | 9.35% | 9.99% | 11.84% | 9.39% | 10.10% | 12.01% | 9.66% | 9.96% | 11.87% | 9.43% |
| level_lebar | 1508 | 9.61% | 11.45% | 9.56% | 8.89% | 10.26% | 8.65% | 12.97% | 13.54% | 11.17% | 8.85% | 10.23% | 8.66% | 8.83% | 10.25% | 8.67% | 8.88% | 10.38% | 8.80% | 8.75% | 10.14% | 8.55% |
| lonjakan | 345 | 9.37% | 10.53% | 8.68% | 8.90% | 10.09% | 8.23% | 13.53% | 13.98% | 11.31% | 8.85% | 10.19% | 8.36% | 8.86% | 10.26% | 8.45% | 9.04% | 10.68% | 8.75% | 8.85% | 10.15% | 8.40% |
| musiman_beda | 922 | 9.03% | 10.49% | 8.63% | 9.21% | 10.65% | 8.86% | 13.35% | 14.16% | 11.72% | 9.15% | 10.70% | 8.83% | 9.15% | 10.76% | 8.89% | 9.23% | 10.94% | 9.10% | 9.01% | 10.57% | 8.74% |
| pergeseran_level | 546 | 9.02% | 10.56% | 8.71% | 8.79% | 10.13% | 8.47% | 12.56% | 13.12% | 10.63% | 8.66% | 10.06% | 8.41% | 8.68% | 10.12% | 8.44% | 8.70% | 10.28% | 8.57% | 8.74% | 10.08% | 8.50% |

### By `kategori`

| kategori | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% | pooled_quantile 1w% | pooled_quantile 2w% | pooled_quantile cov% | pooled_ridge_log 1w% | pooled_ridge_log 2w% | pooled_ridge_log cov% | pooled_xgb_ratio 1w% | pooled_xgb_ratio 2w% | pooled_xgb_ratio cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReadyMeal | 615 | 8.03% | 9.99% | 8.23% | 8.43% | 9.58% | 8.32% | 12.00% | 11.66% | 9.24% | 8.07% | 9.17% | 7.91% | 7.79% | 8.90% | 7.61% | 7.45% | 8.61% | 7.23% | 7.66% | 8.76% | 7.45% |
| Sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% | 8.98% | 10.44% | 8.70% | 8.97% | 10.48% | 8.72% | 9.03% | 10.64% | 8.86% | 8.91% | 10.37% | 8.64% |
| SnackBar | 576 | 7.09% | 8.06% | 6.50% | 6.97% | 7.79% | 6.21% | 12.01% | 12.25% | 9.98% | 6.81% | 7.75% | 6.19% | 6.93% | 7.83% | 6.33% | 6.86% | 8.02% | 6.48% | 6.92% | 7.89% | 6.31% |
| Yogurt | 1307 | 8.10% | 9.72% | 8.15% | 8.15% | 9.49% | 8.01% | 12.77% | 13.56% | 11.11% | 8.03% | 9.53% | 7.99% | 8.05% | 9.60% | 8.07% | 8.18% | 9.88% | 8.31% | 8.08% | 9.69% | 8.18% |

## Check 3 — Breakdown by Demand Scale (`roll4` buckets)

### Scale Buckets (1w)

| roll4 bin (1w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias | pooled_huber MAE% | pooled_huber Bias | pooled_quantile MAE% | pooled_quantile Bias | pooled_ridge_log MAE% | pooled_ridge_log Bias | pooled_xgb_ratio MAE% | pooled_xgb_ratio Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1052 | 9.52% | -1.81 | 9.48% | -2.87 | 13.06% | -2.07 | 9.55% | -3.08 | 9.55% | -3.11 | 9.46% | -2.82 | 9.41% | -3.02 |
| 60-90 | 5289 | 8.64% | -1.87 | 8.46% | -0.85 | 12.84% | -0.18 | 8.46% | -1.16 | 8.47% | -1.36 | 8.52% | -1.20 | 8.44% | -1.40 |
| 90-130 | 2598 | 8.80% | -1.56 | 8.91% | +2.98 | 12.96% | +2.04 | 8.71% | +2.17 | 8.68% | +1.68 | 8.73% | +1.57 | 8.63% | +1.45 |
| >130 | 346 | 10.02% | -6.26 | 9.20% | +4.30 | 13.03% | +4.15 | 8.84% | +3.17 | 8.74% | +2.52 | 8.68% | +2.41 | 8.65% | +2.23 |

### Scale Buckets (2w)

| roll4 bin (2w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias | pooled_huber MAE% | pooled_huber Bias | pooled_quantile MAE% | pooled_quantile Bias | pooled_ridge_log MAE% | pooled_ridge_log Bias | pooled_xgb_ratio MAE% | pooled_xgb_ratio Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1021 | 11.52% | -3.22 | 11.51% | -4.12 | 14.01% | -2.60 | 11.71% | -4.32 | 11.60% | -4.15 | 11.71% | -4.09 | 11.66% | -4.23 |
| 60-90 | 5224 | 10.24% | -2.62 | 9.69% | -1.22 | 13.23% | -0.33 | 9.74% | -1.54 | 9.77% | -1.51 | 9.96% | -1.58 | 9.76% | -1.81 |
| 90-130 | 2590 | 10.27% | -1.86 | 10.28% | +3.42 | 13.74% | +2.89 | 10.16% | +2.67 | 10.22% | +2.54 | 10.36% | +2.24 | 10.07% | +2.02 |
| >130 | 344 | 11.69% | -8.53 | 10.62% | +5.56 | 13.85% | +5.03 | 10.21% | +4.42 | 10.20% | +4.30 | 10.13% | +3.90 | 9.99% | +3.45 |

## Check 4 — Runtime, Artifact Footprint & `predict()` Smoke Test

| Model | Artifacts | Disk Size (bytes) | Load (ms) | 1w Infer (ms) | 2w Infer (ms) | Per-Row (us) |
| --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 2 | 4031 | 4.77 | 75.72 | 3.67 | 4.30 |
| New Pooled Ratio Linear (model.joblib) | 1 | 2270 | 1.66 | 3.03 | 3.41 | 0.35 |
| Naive Baseline (roll4) | 0 | 0 | 0.00 | 0.17 | 0.11 | 0.02 |
| Pooled Ratio HuberRegressor | 1 | 3555 | 2.36 | 4.39 | 3.43 | 0.42 |
| Pooled Ratio QuantileRegressor (L1/P50) | 1 | 4256 | 16.19 | 65.19 | 5.14 | 3.81 |
| Pooled Log-Ratio Ridge | 1 | 2968 | 12.79 | 4.26 | 3.55 | 0.42 |
| Pooled Ratio Regularized XGBoost | 1 | 234324 | 1680.30 | 63.55 | 44.05 | 5.83 |

### End-to-End `pooled_forecaster.predict()` Smoke Test (`ae_daily.csv`)

Model `pooled_xgb_ratio (model_pooled_xgboost.joblib)` on sample SKUs from ae_daily.csv (`last_known_week=2024-12-15`): `RE-004` (asli), `SYN-026` (bolong/gap weeks), `SYN-050` (high-volume level_lebar).

| sku | target_week | horizon | forecast_dus | status | actual_dus | abs_err |
| --- | --- | --- | --- | --- | --- | --- |
| RE-004 | 2024-12-22 | 1 | 72 | OK | 77 | 5 |
| RE-004 | 2024-12-29 | 2 | 72 | OK | 72 | 0 |
| SYN-026 | 2024-12-22 | 1 | 57 | OK | 59 | 2 |
| SYN-026 | 2024-12-29 | 2 | 57 | OK | 67 | 10 |
| SYN-050 | 2024-12-22 | 1 | 160 | OK | 169 | 9 |
| SYN-050 | 2024-12-29 | 2 | 160 | OK | 160 | 0 |
| RE-004 | 2024-12-22..2024-12-29 | 1+2 | 144 | OK | 149 | 5 |
| SYN-026 | 2024-12-22..2024-12-29 | 1+2 | 114 | OK | 126 | 12 |
| SYN-050 | 2024-12-22..2024-12-29 | 1+2 | 320 | OK | 329 | 9 |
| TOTAL | 2024-12-22 | 1 | 289 | OK | 305 | 16 |
| TOTAL | 2024-12-29 | 2 | 289 | OK | 299 | 10 |
| TOTAL | 2024-12-22..2024-12-29 | 1+2 | 578 | OK | 604 | 26 |
