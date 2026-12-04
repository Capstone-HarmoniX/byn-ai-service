# Pooled 1-Week / 2-Week Demand Forecasting — Validation Results

> **Data Caveat:** The weekly demand scale (~500 dus/week across 8 SKUs), the +30% early-month uplift on days 1–10 of each month, and the monthly seasonality come from **synthetic scaling of an external FMCG dataset**. Retrain on actual BYN Jaya Perkasa Grosir POS history before production ordering.

## 1. Benchmark Reproduction Table

| Benchmark Item | Expected | Actual | Delta / Status |
|---|---|---|---|
| Weekly series span (Step 0) | 87 weeks (`2023-05-07` to `2024-12-29`), 8 SKUs | 87 weeks (`2023-05-07` to `2024-12-29`), 8 SKUs (696 rows) | Exact match |
| Overlap match vs `weekly_1minggu.csv` | 100% on overlapping dates | 100.00% (`664/664` rows for `demand`, `early_days`, `month`) | Exact match |
| `weekly_1minggu.csv` weekly SKU totals | Mean `547`, `25` of `83` weeks `> 600`, max `874` | Mean `546.86`, `25` of `83` weeks `> 600`, max `874` | Exact match |
| Holdout row counts (`< 2024-07-14` vs `>= 2024-07-14`) | Train `920`, Test `400`, no negative forecasts | Train `920`, Test `400`, min forecast `38` | Exact match |
| Holdout MAE% — Variant (a) Separate additive | `6.3%` (1w) / `6.1%` (2w) | `6.33%` (1w) / `6.05%` (2w) | `+0.03 pp` / `-0.05 pp` (PASS) |
| Holdout MAE% — Variant (b) Pooled additive + `h2` | `6.3%` (1w) / `6.0%` (2w) | `6.31%` (1w) / `5.97%` (2w) | `+0.01 pp` / `-0.03 pp` (PASS) |
| Walk-forward CV MAE% — Variant (a) | `6.8%` (1w) \| `7.3%` (2w) | `6.74%` (1w) \| `7.25%` (2w) | `-0.06 pp` / `-0.05 pp` (PASS) |
| Walk-forward CV MAE% — Variant (b) | `7.1%` (1w) \| `6.7%` (2w) | `7.13%` (1w) \| `6.66%` (2w) | `+0.03 pp` / `-0.04 pp` (PASS) |
| Walk-forward CV MAE% — Variant (c) | `7.1%` (1w) \| `6.8%` (2w) | `7.10%` (1w) \| `6.71%` (2w) | `0.00 pp` / `-0.09 pp` (PASS) |
| Walk-forward CV MAE% — Variant (d) Ratio | `6.5%` (1w) \| `6.0%` (2w) | `6.45%` (1w) \| `5.91%` (2w) | `-0.05 pp` / `-0.09 pp` (PASS) |
| Walk-forward mean bias (a)–(c) vs (d) | `~+1.4` for (a)–(c), `~+0.5` for (d) | `+1.41` (a), `+1.38` (b), `+1.40` (c), `+0.50` (d) | Match |
| Walk-forward Block 1 (`2024-05-26` to `2024-07-14`) | Worst block at `8–11%` | `8.12%–10.93%` across (a)–(d) | Match |
| 2-week cover MAE% on test origins (`o+1 >= 2024-07-14`) | Separate sum `~5.0%`, pooled additive `~4.9%` | Separate (a) `5.02%`, pooled additive (b) `5.00%` (`4.95%` unrounded), (c) `4.98%`, ratio (d) `4.53%` | Match |

---

## 2. Walk-Forward CV Comparison (Model Selection Basis)

Expanding window across 4 blocks of 8 target weeks (`n = 87`, starting at `i = 55, 63, 71, 79`), keeping both horizon rows of each target week in the same fold.

| Variant | Horizon | MAE (dus) | MAE% | Bias (dus) | Weekly-Total MAE% |
|---|---:|---:|---:|---:|---:|
| (a) Separate additive | 1w | 4.40 | 6.74% | +1.07 | 4.68% |
| (a) Separate additive | 2w | 4.80 | 7.25% | +1.74 | 5.19% |
| (b) Pooled additive + `h2` | 1w | 4.69 | 7.13% | +1.20 | 5.10% |
| (b) Pooled additive + `h2` | 2w | 4.39 | 6.66% | +1.55 | 4.47% |
| (c) Pooled additive + `h2` + interactions | 1w | 4.67 | 7.10% | +1.15 | 5.09% |
| (c) Pooled additive + `h2` + interactions | 2w | 4.42 | 6.71% | +1.65 | 4.58% |
| **(d) Pooled scale-free ratio** | **1w** | **4.26** | **6.45%** | **+0.29** | **4.27%** |
| **(d) Pooled scale-free ratio** | **2w** | **3.91** | **5.91%** | **+0.71** | **3.69%** |
| Naive baseline (`r4`) | 1w | 7.04 | 10.89% | +1.40 | 10.23% |
| Naive baseline (`r4`) | 2w | 6.79 | 10.56% | +1.81 | 9.81% |

### Block-by-Block Walk-Forward MAE%

- Block 1: `2024-05-26` to `2024-07-14` (`train_rows = 808`)
- Block 2: `2024-07-21` to `2024-09-08` (`train_rows = 936`)
- Block 3: `2024-09-15` to `2024-11-03` (`train_rows = 1064`)
- Block 4: `2024-11-10` to `2024-12-29` (`train_rows = 1192`)

| Variant | Horizon | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---:|---:|---:|---:|---:|
| (a) Separate additive | 1w | 8.57% | 5.78% | 5.78% | 6.82% |
| (a) Separate additive | 2w | 10.93% | 6.08% | 5.44% | 6.56% |
| (b) Pooled additive + `h2` | 1w | 10.13% | 5.76% | 5.96% | 6.68% |
| (b) Pooled additive + `h2` | 2w | 9.10% | 6.13% | 5.15% | 6.27% |
| (c) Pooled additive + `h2` + interactions | 1w | 9.94% | 5.74% | 6.01% | 6.73% |
| (c) Pooled additive + `h2` + interactions | 2w | 9.04% | 6.19% | 5.15% | 6.47% |
| (d) Pooled scale-free ratio | 1w | 9.15% | 5.39% | 5.72% | 5.55% |
| (d) Pooled scale-free ratio | 2w | 8.12% | 5.52% | 4.87% | 5.15% |
| Naive baseline (`r4`) | 1w | 10.82% | 10.43% | 10.23% | 12.09% |
| Naive baseline (`r4`) | 2w | 9.88% | 9.39% | 11.42% | 11.57% |

**Selection rationale:** Variant **(d)** wins Walk-Forward CV on every metric (1w MAE% `6.45%`, 2w MAE% `5.91%`, weekly-total MAE% `4.27%` / `3.69%`, lowest bias `+0.50 dus`) while remaining completely SKU-agnostic (`17` features, no SKU code).

---

## 3. Final Single Holdout Check (`< 2024-07-14` vs `>= 2024-07-14`)

Train rows: `920`, Test rows: `400` (`200` per horizon).

| Variant | Horizon | MAE (dus) | MAE% | Bias (dus) | Weekly-Total MAE% | Min Forecast |
|---|---:|---:|---:|---:|---:|---:|
| (a) Separate additive | 1w | 3.98 | 6.33% | +0.21 | 4.21% | 38 |
| (a) Separate additive | 2w | 3.80 | 6.05% | +0.26 | 3.59% | 39 |
| (b) Pooled additive + `h2` | 1w | 3.96 | 6.31% | -0.00 | 4.11% | 38 |
| (b) Pooled additive + `h2` | 2w | 3.76 | 5.97% | +0.50 | 3.46% | 39 |
| (c) Pooled additive + `h2` + interactions | 1w | 3.99 | 6.35% | -0.07 | 4.10% | 38 |
| (c) Pooled additive + `h2` + interactions | 2w | 3.82 | 6.08% | +0.60 | 3.63% | 39 |
| **(d) Pooled scale-free ratio** | **1w** | **3.61** | **5.74%** | **-1.05** | **3.34%** | **39** |
| **(d) Pooled scale-free ratio** | **2w** | **3.32** | **5.27%** | **-0.40** | **2.82%** | **39** |
| Naive baseline (`r4`) | 1w | 6.72 | 10.70% | +2.40 | 10.14% | 46 |
| Naive baseline (`r4`) | 2w | 6.63 | 10.54% | +3.07 | 9.86% | 46 |

### Per-SKU Breakdown for Variant (d)

| SKU | Holdout 1w MAE (dus) | Holdout 1w MAE% | Holdout 1w Bias | Holdout 2w MAE (dus) | Holdout 2w MAE% | Holdout 2w Bias | WF-CV 1w MAE% | WF-CV 2w MAE% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `JU-021` | 3.20 | 5.22% | +0.24 | 3.36 | 5.48% | +1.60 | 6.74% | 6.65% |
| `MI-002` | 3.56 | 4.95% | -2.28 | 3.32 | 4.62% | -1.80 | 6.17% | 5.61% |
| `MI-006` | 4.48 | 7.85% | -0.72 | 3.76 | 6.59% | -0.16 | 7.59% | 6.53% |
| `MI-008` | 3.76 | 6.70% | -0.72 | 3.48 | 6.20% | -0.12 | 7.77% | 7.18% |
| `MI-011` | 3.60 | 6.29% | -0.88 | 3.36 | 5.87% | -0.24 | 6.65% | 6.23% |
| `MI-022` | 2.80 | 4.91% | -1.20 | 2.04 | 3.58% | -0.76 | 6.29% | 5.55% |
| `MI-023` | 3.36 | 4.68% | -1.12 | 2.60 | 3.63% | -0.52 | 4.91% | 3.81% |
| `MI-026` | 4.12 | 5.84% | -1.72 | 4.60 | 6.52% | -1.24 | 6.78% | 6.99% |

---

## 4. 2-Week Cover Evaluation (`o + 1 >= 2024-07-14`)

Evaluated over `192` SKU-origin pairs (`24` origins across `8` SKUs).

| Variant | Cover MAE (dus) | Per-SKU Cover MAE% | Cover Bias (dus) | Total-Across-SKU Cover MAE% |
|---|---:|---:|---:|---:|
| (a) Separate additive | 6.31 | 5.02% | +0.67 | 3.04% |
| (b) Pooled additive + `h2` | 6.28 | 5.00% | +0.75 | 2.91% |
| (c) Pooled additive + `h2` + interactions | 6.26 | 4.98% | +0.78 | 3.02% |
| **(d) Pooled scale-free ratio** | **5.69** | **4.53%** | **-1.24** | **2.44%** |
| Naive baseline (`r4`) | 9.99 | 7.95% | +5.77 | 6.85% |

---

## 5. Artifact, Robustness Guards, and Inference Demo

- **Saved model:** `train/outputs/model.joblib` (`PooledRatioForecaster`, trained on all `1,320` pooled rows from `2023-06-04` to `2024-12-29`).
- **Feature list (17, SKU-free):** `['early_days', 'a0_r4', 'a1_r4', 'a3_r4', 'm_1', 'm_2', 'm_3', 'm_4', 'm_5', 'm_6', 'm_7', 'm_8', 'm_9', 'm_10', 'm_11', 'm_12', 'h2']`.
- **Package versions:** `python 3.14.0`, `numpy 2.4.4`, `pandas 3.0.2`, `scikit-learn 1.9.1`, `joblib 1.6.0`, `matplotlib 3.11.2`.
- **Guards verified in notebook:**
  - `< 4` weeks history -> `INSUFFICIENT_HISTORY` (`<NA>`).
  - `r4 <= 1e-6` -> `ZERO_HISTORY` (`<NA>`, no zero division).
  - Closed/missing week (`2024-12-22` marked closed with demand `0` vs omitted) -> excluded from lags; identical prediction (`MI-002` = `73` dus).
  - `CAP_WEEKLY_TOTAL = 450` across 8 SKUs (`482` dus raw sum) -> `CAP_EXCEEDED` (unmodified `482`) when `scale_to_cap=False`, `SCALED_TO_CAP` (`448`) when `scale_to_cap=True`.

### Inference Demo (`last_known_week = 2024-12-29`, 3 SKUs)

- **1-week ahead (`2025-01-05`):** `JU-021 = 51`, `MI-002 = 72`, `MI-006 = 55`, `TOTAL = 178` (`OK`).
- **2-week ahead (`2025-01-12`):** `JU-021 = 51`, `MI-002 = 72`, `MI-006 = 55`, `TOTAL = 178` (`OK`).
- **2-week cover (`2025-01-05..2025-01-12`):** `JU-021 = 102`, `MI-002 = 144`, `MI-006 = 110`, `TOTAL = 356` (`OK`).

---

## 6. Limitations & TODO Hooks

- **87 weeks & 8 SKUs:** Short historical span (~1.5 seasonal cycles) and narrow assortment; monthly dummies are estimated on 1–2 occurrences per month.
- **Synthetic origin:** Demand magnitude, +30% early-month spike, and seasonality come from synthetic scaling of an external FMCG dataset.
- **Holdout reuse:** The `>= 2024-07-14` split was previously inspected in earlier single-horizon modeling, so treat Walk-Forward CV as the authoritative selection metric.
- **TODO hooks marked in `pooled_forecaster.py`:** holiday/Ramadan flags (`is_ramadan`, `days_to_lebaran`, `is_public_holiday`), `open_days`, long-run `trend`, and new-SKU cold-start fallback.
