# Model Benchmark Report — 2026-12-08

- **Generated:** `2026-12-08 01:36:52`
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

## Check 1 — Overall Accuracy Comparison

### 1-Week Horizon

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9285 | 7.36 | 8.86% | +0.12 pp | 10.10 | -1.94 | 3.77% | 31.2 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9285 | 7.27 | 8.74% | baseline | 9.64 | +0.19 | 3.10% | 32.5 | 0 |
| Naive Baseline (roll4) | 9285 | 10.73 | 12.91% | +4.17 pp | 13.93 | +0.39 | 10.43% | 35.0 | 0 |
| Pooled Ratio HuberRegressor | 9285 | 7.19 | 8.65% | -0.09 pp | 9.55 | -0.29 | 2.82% | 32.8 | 0 |

### 2-Week Horizon

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9179 | 8.69 | 10.45% | +0.35 pp | 11.84 | -2.69 | 4.74% | 31.1 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9179 | 8.40 | 10.10% | baseline | 11.17 | +0.02 | 3.56% | 32.3 | 0 |
| Naive Baseline (roll4) | 9179 | 11.23 | 13.51% | +3.41 pp | 14.67 | +0.53 | 9.75% | 35.0 | 0 |
| Pooled Ratio HuberRegressor | 9179 | 8.37 | 10.07% | -0.03 pp | 11.14 | -0.44 | 3.47% | 32.5 | 0 |

### 2-Week Cover (`h=1 + h=2` per origin)

| Model | Rows | MAE (dus) | MAE% | Delta vs pooled_ratio | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9009 | 14.39 | 8.64% | +0.21 pp | 19.58 | -4.61 | 4.01% | 62.3 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9009 | 14.04 | 8.43% | baseline | 18.63 | +0.26 | 3.14% | 64.8 | 0 |
| Naive Baseline (roll4) | 9009 | 18.37 | 11.03% | +2.60 pp | 23.88 | +0.86 | 7.82% | 70.0 | 0 |
| Pooled Ratio HuberRegressor | 9009 | 13.96 | 8.39% | -0.05 pp | 18.52 | -0.68 | 3.00% | 65.4 | 0 |

## Check 2 — Breakdown by Source, Scenario, and Category

### By `sumber`

| sumber | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% | 7.77% | 9.05% | 7.57% |
| sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% | 8.98% | 10.44% | 8.70% |

### By `skenario`

| skenario | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% | 7.77% | 9.05% | 7.57% |
| baseline | 2840 | 8.88% | 10.41% | 8.69% | 8.92% | 10.33% | 8.74% | 13.02% | 13.57% | 11.17% | 8.85% | 10.30% | 8.67% |
| bolong | 626 | 10.06% | 11.88% | 9.57% | 9.93% | 11.69% | 9.29% | 13.54% | 15.05% | 12.00% | 9.99% | 11.77% | 9.35% |
| level_lebar | 1508 | 9.61% | 11.45% | 9.56% | 8.89% | 10.26% | 8.65% | 12.97% | 13.54% | 11.17% | 8.85% | 10.23% | 8.66% |
| lonjakan | 345 | 9.37% | 10.53% | 8.68% | 8.90% | 10.09% | 8.23% | 13.53% | 13.98% | 11.31% | 8.85% | 10.19% | 8.36% |
| musiman_beda | 922 | 9.03% | 10.49% | 8.63% | 9.21% | 10.65% | 8.86% | 13.35% | 14.16% | 11.72% | 9.15% | 10.70% | 8.83% |
| pergeseran_level | 546 | 9.02% | 10.56% | 8.71% | 8.79% | 10.13% | 8.47% | 12.56% | 13.12% | 10.63% | 8.66% | 10.06% | 8.41% |

### By `kategori`

| kategori | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% | pooled_huber 1w% | pooled_huber 2w% | pooled_huber cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReadyMeal | 615 | 8.03% | 9.99% | 8.23% | 8.43% | 9.58% | 8.32% | 12.00% | 11.66% | 9.24% | 8.07% | 9.17% | 7.91% |
| Sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% | 8.98% | 10.44% | 8.70% |
| SnackBar | 576 | 7.09% | 8.06% | 6.50% | 6.97% | 7.79% | 6.21% | 12.01% | 12.25% | 9.98% | 6.81% | 7.75% | 6.19% |
| Yogurt | 1307 | 8.10% | 9.72% | 8.15% | 8.15% | 9.49% | 8.01% | 12.77% | 13.56% | 11.11% | 8.03% | 9.53% | 7.99% |

## Check 3 — Breakdown by Demand Scale (`roll4` buckets)

### Scale Buckets (1w)

| roll4 bin (1w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias | pooled_huber MAE% | pooled_huber Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1052 | 9.52% | -1.81 | 9.48% | -2.87 | 13.06% | -2.07 | 9.55% | -3.08 |
| 60-90 | 5289 | 8.64% | -1.87 | 8.46% | -0.85 | 12.84% | -0.18 | 8.46% | -1.16 |
| 90-130 | 2598 | 8.80% | -1.56 | 8.91% | +2.98 | 12.96% | +2.04 | 8.71% | +2.17 |
| >130 | 346 | 10.02% | -6.26 | 9.20% | +4.30 | 13.03% | +4.15 | 8.84% | +3.17 |

### Scale Buckets (2w)

| roll4 bin (2w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias | pooled_huber MAE% | pooled_huber Bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1021 | 11.52% | -3.22 | 11.51% | -4.12 | 14.01% | -2.60 | 11.71% | -4.32 |
| 60-90 | 5224 | 10.24% | -2.62 | 9.69% | -1.22 | 13.23% | -0.33 | 9.74% | -1.54 |
| 90-130 | 2590 | 10.27% | -1.86 | 10.28% | +3.42 | 13.74% | +2.89 | 10.16% | +2.67 |
| >130 | 344 | 11.69% | -8.53 | 10.62% | +5.56 | 13.85% | +5.03 | 10.21% | +4.42 |

## Check 4 — Runtime, Artifact Footprint & `predict()` Smoke Test

| Model | Artifacts | Disk Size (bytes) | Load (ms) | 1w Infer (ms) | 2w Infer (ms) | Per-Row (us) |
| --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 2 | 4031 | 3.40 | 53.03 | 2.33 | 3.00 |
| New Pooled Ratio Linear (model.joblib) | 1 | 2270 | 2.00 | 3.10 | 3.04 | 0.33 |
| Naive Baseline (roll4) | 0 | 0 | 0.00 | 0.08 | 0.06 | 0.01 |
| Pooled Ratio HuberRegressor | 1 | 3555 | 1.24 | 2.45 | 2.33 | 0.26 |

### End-to-End `pooled_forecaster.predict()` Smoke Test (`ae_daily.csv`)

Model `pooled_huber (model_pooled_huber.joblib)` on sample SKUs from ae_daily.csv (`last_known_week=2024-12-15`): `RE-004` (asli), `SYN-026` (bolong/gap weeks), `SYN-050` (high-volume level_lebar).

| sku | target_week | horizon | forecast_dus | status | actual_dus | abs_err |
| --- | --- | --- | --- | --- | --- | --- |
| RE-004 | 2024-12-22 | 1 | 72 | OK | 77 | 5 |
| RE-004 | 2024-12-29 | 2 | 72 | OK | 72 | 0 |
| SYN-026 | 2024-12-22 | 1 | 56 | OK | 59 | 3 |
| SYN-026 | 2024-12-29 | 2 | 56 | OK | 67 | 11 |
| SYN-050 | 2024-12-22 | 1 | 160 | OK | 169 | 9 |
| SYN-050 | 2024-12-29 | 2 | 159 | OK | 160 | 1 |
| RE-004 | 2024-12-22..2024-12-29 | 1+2 | 144 | OK | 149 | 5 |
| SYN-026 | 2024-12-22..2024-12-29 | 1+2 | 112 | OK | 126 | 14 |
| SYN-050 | 2024-12-22..2024-12-29 | 1+2 | 319 | OK | 329 | 10 |
| TOTAL | 2024-12-22 | 1 | 288 | OK | 305 | 17 |
| TOTAL | 2024-12-29 | 2 | 287 | OK | 299 | 12 |
| TOTAL | 2024-12-22..2024-12-29 | 1+2 | 575 | OK | 604 | 29 |
