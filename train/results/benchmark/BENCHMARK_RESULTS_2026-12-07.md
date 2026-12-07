# Model Benchmark Report — 2026-12-07

- **Generated:** `2026-12-07 22:44:10`
- **Default Dataset Option:** `benchmark_weekly`
- **Active Filters:** `sumber=all`, `scenarios=all`, `date_from=min`, `date_to=max`
- **Scoring Parity:** All models scored on the identical rows using `max(0, round(pred))` integer dus.

## Registered Models & Data Leakage Status

| Key | Model | Adapter | Dataset | 1w / 2w / Cover Rows | SKUs | Date Span | Leakage Check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| old_separate | Old Separate Linear (1w + 2w) | separate_additive | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| pooled_ratio | New Pooled Ratio Linear (model.joblib) | pooled_ratio | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [UNSEEN SKUs (overlap dates <= 2024-12-29)] |
| naive_r4 | Naive Baseline (roll4) | naive_r4 | benchmark_weekly (datasets\benchmark\ae_weekly_1minggu.csv & datasets\benchmark\ae_weekly_2minggu.csv) | 9285 / 9179 / 9009 | 106 | 2022-03-20 to 2024-12-29 | [BASELINE] |

## Check 1 — Overall Accuracy Comparison

### 1-Week Horizon

| Model | Rows | MAE (dus) | MAE% | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9285 | 7.36 | 8.86% | 10.10 | -1.94 | 3.77% | 31.2 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9285 | 7.27 | 8.74% | 9.64 | +0.19 | 3.10% | 32.5 | 0 |
| Naive Baseline (roll4) | 9285 | 10.73 | 12.91% | 13.93 | +0.39 | 10.43% | 35.0 | 0 |

### 2-Week Horizon

| Model | Rows | MAE (dus) | MAE% | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9179 | 8.69 | 10.45% | 11.84 | -2.69 | 4.74% | 31.1 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9179 | 8.40 | 10.10% | 11.17 | +0.02 | 3.56% | 32.3 | 0 |
| Naive Baseline (roll4) | 9179 | 11.23 | 13.51% | 14.67 | +0.53 | 9.75% | 35.0 | 0 |

### 2-Week Cover (`h=1 + h=2` per origin)

| Model | Rows | MAE (dus) | MAE% | RMSE | Bias (dus) | Weekly-Total MAE% | Raw Min | Raw < 0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 9009 | 14.39 | 8.64% | 19.58 | -4.61 | 4.01% | 62.3 | 0 |
| New Pooled Ratio Linear (model.joblib) | 9009 | 14.04 | 8.43% | 18.63 | +0.26 | 3.14% | 64.8 | 0 |
| Naive Baseline (roll4) | 9009 | 18.37 | 11.03% | 23.88 | +0.86 | 7.82% | 70.0 | 0 |

## Check 2 — Breakdown by Source, Scenario, and Category

### By `sumber`

| sumber | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% |
| sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% |

### By `skenario`

| skenario | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asli | 2498 | 7.86% | 9.42% | 7.80% | 7.95% | 9.13% | 7.68% | 12.42% | 12.82% | 10.42% |
| baseline | 2840 | 8.88% | 10.41% | 8.69% | 8.92% | 10.33% | 8.74% | 13.02% | 13.57% | 11.17% |
| bolong | 626 | 10.06% | 11.88% | 9.57% | 9.93% | 11.69% | 9.29% | 13.54% | 15.05% | 12.00% |
| level_lebar | 1508 | 9.61% | 11.45% | 9.56% | 8.89% | 10.26% | 8.65% | 12.97% | 13.54% | 11.17% |
| lonjakan | 345 | 9.37% | 10.53% | 8.68% | 8.90% | 10.09% | 8.23% | 13.53% | 13.98% | 11.31% |
| musiman_beda | 922 | 9.03% | 10.49% | 8.63% | 9.21% | 10.65% | 8.86% | 13.35% | 14.16% | 11.72% |
| pergeseran_level | 546 | 9.02% | 10.56% | 8.71% | 8.79% | 10.13% | 8.47% | 12.56% | 13.12% | 10.63% |

### By `kategori`

| kategori | 1w Rows | old_separate 1w% | old_separate 2w% | old_separate cov% | pooled_ratio 1w% | pooled_ratio 2w% | pooled_ratio cov% | naive_r4 1w% | naive_r4 2w% | naive_r4 cov% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ReadyMeal | 615 | 8.03% | 9.99% | 8.23% | 8.43% | 9.58% | 8.32% | 12.00% | 11.66% | 9.24% |
| Sintetis | 6787 | 9.22% | 10.83% | 8.96% | 9.03% | 10.45% | 8.72% | 13.09% | 13.76% | 11.26% |
| SnackBar | 576 | 7.09% | 8.06% | 6.50% | 6.97% | 7.79% | 6.21% | 12.01% | 12.25% | 9.98% |
| Yogurt | 1307 | 8.10% | 9.72% | 8.15% | 8.15% | 9.49% | 8.01% | 12.77% | 13.56% | 11.11% |

## Check 3 — Breakdown by Demand Scale (`roll4` buckets)

### Scale Buckets (1w)

| roll4 bin (1w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1052 | 9.52% | -1.81 | 9.48% | -2.87 | 13.06% | -2.07 |
| 60-90 | 5289 | 8.64% | -1.87 | 8.46% | -0.85 | 12.84% | -0.18 |
| 90-130 | 2598 | 8.80% | -1.56 | 8.91% | +2.98 | 12.96% | +2.04 |
| >130 | 346 | 10.02% | -6.26 | 9.20% | +4.30 | 13.03% | +4.15 |

### Scale Buckets (2w)

| roll4 bin (2w) | Rows | old_separate MAE% | old_separate Bias | pooled_ratio MAE% | pooled_ratio Bias | naive_r4 MAE% | naive_r4 Bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <60 | 1021 | 11.52% | -3.22 | 11.51% | -4.12 | 14.01% | -2.60 |
| 60-90 | 5224 | 10.24% | -2.62 | 9.69% | -1.22 | 13.23% | -0.33 |
| 90-130 | 2590 | 10.27% | -1.86 | 10.28% | +3.42 | 13.74% | +2.89 |
| >130 | 344 | 11.69% | -8.53 | 10.62% | +5.56 | 13.85% | +5.03 |

## Check 4 — Runtime, Artifact Footprint & `predict()` Smoke Test

| Model | Artifacts | Disk Size (bytes) | Load (ms) | 1w Infer (ms) | 2w Infer (ms) | Per-Row (us) |
| --- | --- | --- | --- | --- | --- | --- |
| Old Separate Linear (1w + 2w) | 2 | 4031 | 3.32 | 58.26 | 2.90 | 3.31 |
| New Pooled Ratio Linear (model.joblib) | 1 | 2270 | 1.54 | 3.18 | 3.11 | 0.34 |
| Naive Baseline (roll4) | 0 | 0 | 0.00 | 0.09 | 0.06 | 0.01 |

### End-to-End `pooled_forecaster.predict()` Smoke Test (`ae_daily.csv`)

Sample SKUs from ae_daily.csv (`last_known_week=2024-12-15`): `RE-004` (asli), `SYN-026` (bolong/gap weeks), `SYN-050` (high-volume level_lebar).

| sku | target_week | horizon | forecast_dus | status | actual_dus | abs_err |
| --- | --- | --- | --- | --- | --- | --- |
| RE-004 | 2024-12-22 | 1 | 72 | OK | 77 | 5 |
| RE-004 | 2024-12-29 | 2 | 72 | OK | 72 | 0 |
| SYN-026 | 2024-12-22 | 1 | 57 | OK | 59 | 2 |
| SYN-026 | 2024-12-29 | 2 | 57 | OK | 67 | 10 |
| SYN-050 | 2024-12-22 | 1 | 160 | OK | 169 | 9 |
| SYN-050 | 2024-12-29 | 2 | 159 | OK | 160 | 1 |
| RE-004 | 2024-12-22..2024-12-29 | 1+2 | 144 | OK | 149 | 5 |
| SYN-026 | 2024-12-22..2024-12-29 | 1+2 | 114 | OK | 126 | 12 |
| SYN-050 | 2024-12-22..2024-12-29 | 1+2 | 319 | OK | 329 | 10 |
| TOTAL | 2024-12-22 | 1 | 289 | OK | 305 | 16 |
| TOTAL | 2024-12-29 | 2 | 288 | OK | 299 | 11 |
| TOTAL | 2024-12-22..2024-12-29 | 1+2 | 577 | OK | 604 | 27 |
