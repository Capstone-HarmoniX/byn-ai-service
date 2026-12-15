# BYN Demand Forecasting & Restock Model Evaluation, Recommendation, and Roadmap

- **Date:** `2026-12-08`
- **Branch:** `train/fine-tune`
- **Scope:** 7-model benchmark across in-domain `train_test` out-of-sample CV/holdout and **106 unseen SKUs** (`9,285` 1w / `9,179` 2w / `9,009` 2w-cover rows across `benchmark_weekly` and `benchmark_daily`).
- **Source Reports & Artifacts:**
  - Weekly Benchmark Report: [train/results/benchmark/BENCHMARK_RESULTS_2026-12-08.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/results/benchmark/BENCHMARK_RESULTS_2026-12-08.md)
  - Daily Benchmark Report: [train/results/benchmark/BENCHMARK_RESULTS_DAILY_2026-12-08.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/results/benchmark/BENCHMARK_RESULTS_DAILY_2026-12-08.md)
  - Pooled Ratio Pipeline Validation: [train/outputs/RESULTS.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/RESULTS.md)
  - Inference & Restock Modules: [train/outputs/pooled_forecaster.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/pooled_forecaster.py), [train/outputs/restock.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/restock.py), [train/outputs/benchmark_models.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/benchmark_models.py)

> **Critical Data Caveat:** Every model in `train/models/` was trained on 8 beverage SKUs from an external FMCG dataset synthetically scaled to BYN's approximate volume (~500 dus/week across 8 SKUs), with a simulated +30% uplift on calendar days 1–10 and Northern-Hemisphere beverage seasonality (`m_6` peak, `m_9–m_11` trough). **Retrain on actual BYN Jaya Perkasa Grosir transaction logs before relying on predictions for live purchasing.**

---

## 1. Executive Summary & Practical Pick for BYN

Across 7 evaluated models, **all four new pooled ratio candidates outperform the baseline separate linear models (`old_separate`) and naive rolling mean (`naive_r4`) on unseen SKUs**, while eliminating `old_separate`'s severe high-volume underprediction bias (`-4.61` dus 2w-cover bias; `-8.53` dus on `>130` dus/wk SKUs).

The **top 3 models** are:

1. **`pooled_huber`** ([model_pooled_huber.joblib](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/models/model_pooled_huber.joblib)) — **Practical Production Default for BYN**
2. **`pooled_xgb_ratio`** (`model_pooled_xgboost.joblib`) — **Peak Unseen Accuracy & High-Scale (`>130`) Upgrade**
3. **`pooled_quantile`** (`model_pooled_quantile.joblib`) — **Surge-Aware UI Option (`P50` + `P85` Range)**

### Practical Pick Decision Matrix

| Role for BYN | Model | Unseen 1w / 2w / Cov MAE% | `train_test` Holdout 1w / 2w / Cov | 2w-Cover Bias & Underpredict % | Artifact / Load / Per-Row | Why Choose It |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **Primary Default (FastAPI)** | **`pooled_huber`** | `8.65%` / `10.07%` / `8.39%` | `5.23%` / `5.18%` / `4.28%` | **`-0.68` dus (`50.3%`)** | **`3,555 B` / `1.9–2.4 ms` / `0.4 µs`** | Best overall tradeoff: ties top accuracy within `0.04–0.06 pp`, nearly neutral 50/50 bias fits BYN's zero-buffer 2w policy (*"biar gk numpuk"*), zero extra dependencies beyond `scikit-learn`. |
| **Surge-Range UI Option** | **`pooled_quantile`** | `8.64%` / `10.09%` / `8.41%` | **`5.16%` / `5.18%` / `4.22%`** | `-0.98` dus (`50.8%`) | `4,256 B` / `16–32 ms` / `3.4–3.8 µs` | #1 on in-domain holdout & unseen `asli` (`7.74% / 9.04% / 7.57%`); bundles companion `P85` model to show busy-week demand upside alongside `P50` top-up. |
| **Future Real-Data Upgrade** | **`pooled_xgb_ratio`** | **`8.59%` / `10.02%` / `8.35%`** | `5.63%` / `5.86%` / `4.81%` | `-1.44` dus (`51.8%`) | `234,324 B` / `1.68–2.05 s` / `5.8 µs` | #1 overall unseen MAE% & #1 on `>130` dus/wk (`8.65% / 9.99%`); defer until BYN retrains with real nonlinear calendar/promo features because `~2 s` cold load + `xgboost` dependency + `-1.44` dus bias give no net operational win today. |

---

## 2. End-to-End Pipeline & Decision Flow

### 2.1 Training, Model Selection & Benchmark Flow

```mermaid
flowchart TD
    A["train/datasets/train_test/daily.csv (8 SKUs, 2023-05 to 2024-12)"]
    B["build_weekly_series() - Complete 7-day W-SUN open weeks"]
    C["build_training_table() - Origin-aligned pooled rows (h = 1 and h = 2)"]
    D["make_features_ratio() - 17 or 18 SKU-free ratio features (target y / r4)"]
    E["Model Selection on Out-of-Sample Walk-Forward CV (4 x 8w) + Holdout (>= 2024-07-14)"]
    F1["model_pooled_huber.joblib (HuberRegressor, 17 feat)"]
    F2["model_pooled_quantile.joblib (QuantileRegressor P50 + P85, 17 feat)"]
    F3["model_pooled_ridge.joblib (Ridge log-ratio, 18 feat)"]
    F4["model_pooled_xgboost.joblib (XGBRegressor L1, 18 feat)"]
    F5["model.joblib (OLS ratio baseline, 17 feat)"]
    G["benchmark_models.py - 106 Unseen SKUs (benchmark_weekly + benchmark_daily)"]
    H1["Primary Pick: pooled_huber (8.39% cov, -0.68 bias, 3.5 KB)"]
    H2["UI Range Pick: pooled_quantile (4.22% holdout cov, P50 + P85)"]
    H3["Future Upgrade: pooled_xgb_ratio (8.35% unseen cov, #1 >130 scale)"]

    A --> B --> C --> D --> E
    E --> F1
    E --> F2
    E --> F3
    E --> F4
    E --> F5
    F1 --> G
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G
    G --> H1
    G --> H2
    G --> H3
```

### 2.2 Inference & 2-Week Hold-or-Top-Up Restock Flow

```mermaid
flowchart TD
    I1["Daily POS History (history)"]
    I2["Current Warehouse Stock (stock_dus)"]
    P1["pooled_forecaster.predict(..., cover_weeks=2) - W-SUN complete open weeks"]
    G1{"At least 4 open weeks AND r4 > 1e-6?"}
    G1_NO["Return pd.NA (INSUFFICIENT_HISTORY or ZERO_HISTORY)"]
    P2["Build 17 or 18 ratio features -> Predict h=1 (w1), h=2 (w2), Sum h='1+2' (2w)"]
    P3{"Optional cap_weekly_total exceeded?"}
    P4["Flag CAP_EXCEEDED or scale (SCALED_TO_CAP)"]
    R1["restock.compute_restock() - Defaults: target_horizon='1+2', buffer_policy='none' (buffer=0)"]
    G2{"forecast_dus is NA?"}
    S_NOFC["Status: NO_FORECAST (excluded from TOTAL sum)"]
    G3{"stock_dus is NA?"}
    S_NOSTK["Status: MISSING_STOCK (excluded from TOTAL sum)"]
    C1["Compute restock_dus = max(0, forecast_2w + buffer - stock_dus)"]
    D1{"stock_dus < forecast_w1? (or 2 * stock_dus < forecast_2w)"}
    S_RISK["STOCKOUT_RISK: Urgent ship (fails Week +1)"]
    D2{"stock_dus - forecast_2w < buffer?"}
    S_REORD["REORDER: Top up just enough for 2w"]
    S_HOLD["HOLD: restock_dus = 0 (Hold shipment)"]
    TOT["Aggregate computable SKUs -> TOTAL row (OK / PARTIAL / NO_COMPUTABLE_SKUS)"]

    I1 --> P1 --> G1
    G1 -- "No" --> G1_NO --> R1
    G1 -- "Yes" --> P2 --> P3
    P3 -- "Yes" --> P4 --> R1
    P3 -- "No" --> R1
    I2 --> R1
    R1 --> G2
    G2 -- "Yes" --> S_NOFC --> TOT
    G2 -- "No" --> G3
    G3 -- "Yes" --> S_NOSTK --> TOT
    G3 -- "No" --> C1 --> D1
    D1 -- "Yes" --> S_RISK --> TOT
    D1 -- "No" --> D2
    D2 -- "Yes" --> S_REORD --> TOT
    D2 -- "No" --> S_HOLD --> TOT
```

---

## 3. Evaluation Setup & Weekly vs. Daily Parity

Models are evaluated across three datasets:

1. **In-Domain Out-of-Sample (`train_test`: [daily.csv](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/datasets/train_test/daily.csv), 8 SKUs, 87 weeks `2023-05-07`–`2024-12-29`):**
   - **Expanding Walk-Forward CV (WF-CV):** 4 blocks × 8 target weeks (`i = 55, 63, 71, 79`; both horizons `h in {1, 2}` kept in the same fold), used as the **strict model selection basis** in [pooled_forecaster.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/pooled_forecaster.py) and each training notebook.
   - **Single Out-of-Sample Holdout:** Train `< 2024-07-14` (`920` rows) vs. test `>= 2024-07-14` (`400` rows / `192` 2w-cover origins).
   - *Methodology note:* Running `benchmark_models.py --dataset train_test_holdout` scores final `.joblib` artifacts that were refit through `2024-12-29` (`[IN-SAMPLE WARNING]` triggered cleanly, yielding lower error such as `4.08%` cover for Huber and `3.78%` for XGBoost). Section 4 reports the **true out-of-sample** WF-CV and Holdout numbers stored in artifact metadata and [RESULTS.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/RESULTS.md).

2. **Unseen Multi-Scenario Weekly Benchmark (`benchmark_weekly`: [ae_weekly_1minggu.csv](../data/benchmarking_data/ae_weekly_1minggu.csv) & [ae_weekly_2minggu.csv](../data/benchmarking_data/ae_weekly_2minggu.csv)):**
   - **106 completely unseen SKUs** (`0` overlap with the 8 training SKUs), spanning `2022-03-20` to `2024-12-29`:
     - `9,285` rows (`1w`), `9,179` rows (`2w`), `9,009` origin-aligned `2w-cover` pairs.
   - Composed of `asli` (22 real FMCG-derived non-training SKUs across `ReadyMeal`, `SnackBar`, `Yogurt`) and 6 synthetic stress regimes (`baseline`, `bolong` gap weeks, `level_lebar` wide scale range, `lonjakan` spikes, `musiman_beda` shifted seasonality, `pergeseran_level` step shifts).

3. **Unseen Daily-to-Weekly Parity Check (`benchmark_daily`: [ae_daily.csv](../data/benchmarking_data/ae_daily.csv), `demand_col=demand_skala_bryan`):**
   - Aggregates raw daily transactions on-the-fly over complete 7-day `W-SUN` weeks via `_build_weekly_lags_from_daily()` ([benchmark_models.py:L156-L207](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/benchmark_models.py#L156-L207)) — mirroring the production daily input contract.
   - **Parity vs. `benchmark_weekly`:**
     - Exact same **106 SKUs**, date span, and row counts (**`9,285 / 9,179 / 9,009`**).
     - `early_days` and `month` match on **100.00%** (`9,285 / 9,285`) of rows; **only 6 of 9,285 rows (`0.065%`)** differ in `demand` by **`±1` dus** from integer rounding on summed floats (`RE-015`, `SN-027`, `SYN-007`, `SYN-061`, `YO-020`, `YO-029`), cascading into `±0.25` dus `roll4` differences on `22` 1w rows (`21` 2w rows).
     - **Zero model ranking changes; max overall metric shift is `±0.01 pp`** (e.g., `pooled_ratio` 2w-cover shifts `8.43%` → `8.44%`; `pooled_xgb_ratio` stays `8.59% / 10.02% / 8.35%`; `pooled_huber` stays exact at `8.65% / 10.07% / 8.39%`).

---

## 4. Complete 7-Model Benchmark Results

### 4.1 Overall Accuracy, Bias & Tail Error (`benchmark_weekly` Unseen + Out-of-Sample `train_test`)

*(Values below come from [BENCHMARK_RESULTS_2026-12-08.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/results/benchmark/BENCHMARK_RESULTS_2026-12-08.md), artifact metadata, [RESULTS.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/RESULTS.md), and direct evaluation over the `9,009` 2w-cover pairs; `benchmark_daily` results match within `±0.01`.)*

| Model | Features | Unseen 1w MAE% (Delta) | Unseen 2w MAE% (Delta) | Unseen 2w-Cov MAE% (Delta) | Unseen Cov Bias (dus) | Cov Under% | Cov P95 / P99 % Err | Max Miss (Under / Over) | `train_test` OOS WF-CV (1w / 2w) | `train_test` OOS Holdout (1w / 2w / Cov) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pooled_xgb_ratio`** | 18 | **8.59%** (`-0.15 pp`) | **10.02%** (`-0.08 pp`) | **8.35%** (`-0.08 pp`) | `-1.44` | `51.8%` | **21.0% / 29.1%** | `-115 / +111` | `5.39% / 5.60%` | `5.63% / 5.86% / 4.81%` |
| **`pooled_huber`** | 17 | `8.65%` (`-0.09 pp`) | `10.07%` (`-0.03 pp`) | `8.39%` (`-0.05 pp`) | `-0.68` | `50.3%` | `21.1% / 29.3%` | **`-109 / +109`** | `5.41% / 5.21%` | `5.23% / 5.18% / 4.28%` |
| **`pooled_quantile`** | 17 (14 active) | `8.64%` (`-0.10 pp`) | `10.09%` (`-0.00 pp`) | `8.41%` (`-0.03 pp`) | `-0.98` | `50.8%` | `21.1% / 29.2%` | `-111 / +107` | `5.18% / 5.20%` | **`5.16% / 5.18% / 4.22%`** |
| `pooled_ridge_log` | 18 | `8.67%` (`-0.07 pp`) | `10.24%` (`+0.14 pp`) | `8.53%` (`+0.09 pp`) | `-1.01` | `51.1%` | `21.2% / 29.8%` | `-114 / +107` | **`5.05%`** / `5.48%` | `5.15% / 5.69% / 4.53%` |
| `pooled_ratio` (OLS baseline) | 17 | `8.74%` (`baseline`) | `10.10%` (`baseline`) | `8.43%` (`baseline`) | **`+0.26`** | `48.6%` | `21.1% / 30.2%` | `-107 / +117` | `6.45% / 5.91%` | `5.74% / 5.27% / 4.53%` |
| `old_separate` | 17 (×2 models) | `8.86%` (`+0.12 pp`) | `10.45%` (`+0.35 pp`) | `8.64%` (`+0.21 pp`) | `-4.61` | `57.1%` | `21.0% / 28.4%` | `-148 / +65` | `6.74% / 7.25%` | `6.33% / 6.05% / 5.02%` |
| `naive_r4` | 1 | `12.91%` (`+4.17 pp`) | `13.51%` (`+3.41 pp`) | `11.03%` (`+2.60 pp`) | `+0.86` | `44.9%` | `27.7% / 37.9%` | `-131 / +106` | `10.89% / 10.56%` | `10.70% / 10.54% / 7.95%` |

- **Weekly-Total Portfolio Error (`benchmark_weekly`):** `pooled_xgb_ratio` (`2.73%` 1w / `3.52%` 2w / `2.98%` cov), `pooled_quantile` (`2.77%` / `3.46%` / `2.99%`), and `pooled_huber` (`2.82%` / `3.47%` / `3.00%`) all outperform `pooled_ratio` (`3.10%` / `3.56%` / `3.14%`) and `old_separate` (`3.77%` / `4.74%` / `4.01%`).
- **Zero Negative Predictions:** All 7 models produce `raw_min >= 31.1` dus (`0` negative raw predictions).

### 4.2 Slice & Scale Winners (`benchmark_weekly`)

| Slice Dimension | Slice (1w Rows) | 1w Winner (MAE%) | 2w Winner (MAE%) | 2w-Cover Winner (MAE%) | Notes |
| --- | --- | --- | --- | --- | --- |
| **Source (`sumber`)** | `asli` (`2,498`) | `pooled_ridge_log` (`7.71%`), `pooled_xgb_ratio` (`7.72%`) | **`pooled_quantile`** (`9.04%`), `pooled_huber` (`9.05%`) | **`pooled_huber` & `pooled_quantile`** (`7.57%`) | Huber & Quantile beat `pooled_xgb_ratio` (`7.59%`) and `pooled_ratio` (`7.68%`) on real SKUs' 2w-cover. |
| | `sintetis` (`6,787`) | **`pooled_xgb_ratio`** (`8.91%`) | **`pooled_xgb_ratio`** (`10.37%`) | **`pooled_xgb_ratio`** (`8.64%`) | Trees slightly edge linear models on stress-tested synthetic scenarios. |
| **Scenario (`skenario`)** | `baseline` (`2,840`) | **`pooled_xgb_ratio`** (`8.78%`) | **`pooled_xgb_ratio`** (`10.20%`) | **`pooled_xgb_ratio`** (`8.60%`) | |
| | `bolong` (`626`) | **`pooled_ratio`** (`9.93%`) | **`pooled_ratio`** (`11.69%`) | **`pooled_ratio`** (`9.29%`) | Huber (`9.35%`) & Quantile (`9.39%`) stay closer than XGBoost (`9.43%` cov, `11.87%` 2w). |
| | `level_lebar` (`1,508`) | **`pooled_xgb_ratio`** (`8.75%`) | **`pooled_xgb_ratio`** (`10.14%`) | **`pooled_xgb_ratio`** (`8.55%`) | OLS/Huber/Quantile all sit near `8.83–8.89%` 1w vs `old_separate` `9.61%`. |
| | `lonjakan` (`345`) | **`pooled_huber` & `pooled_xgb_ratio`** (`8.85%`) | **`pooled_ratio`** (`10.09%`) | **`pooled_ratio`** (`8.23%`) | L1 median loss slightly lags OLS on upward spikes in 2w-cover (`huber` `8.36%`, `xgb` `8.40%`, `quantile` `8.45%`). |
| | `musiman_beda` (`922`) | **`pooled_xgb_ratio`** (`9.01%`) | `old_separate` (`10.49%`), `xgb` (`10.57%`) | `old_separate` (`8.63%`), `xgb` (`8.74%`) | Fixed `m_1..m_12` beverage weights hurt all new pooled models when SKU seasonality is inverted. |
| | `pergeseran_level` (`546`) | **`pooled_huber`** (`8.66%`) | **`pooled_huber`** (`10.06%`) | **`pooled_huber`** (`8.41%`) | Best adaptation across permanent demand shifts. |
| **Category (`kategori`)** | `ReadyMeal` (`615`) | **`pooled_ridge_log`** (`7.45%`) | **`pooled_ridge_log`** (`8.61%`) | **`pooled_ridge_log`** (`7.23%`) | Multiplicative log-ratio fits ReadyMeal best; `pooled_xgb_ratio` (`7.45%` cov) & `pooled_quantile` (`7.61%` cov) follow closely. |
| | `SnackBar` (`576`) | **`pooled_huber`** (`6.81%`) | **`pooled_huber`** (`7.75%`) | **`pooled_huber`** (`6.19%`) | |
| | `Yogurt` (`1,307`) | **`pooled_huber`** (`8.03%`) | `pooled_ratio` (`9.49%`), `huber` (`9.53%`) | **`pooled_huber`** (`7.99%`) | |
| **Scale (`roll4` dus/wk)** | `<60` (`1,052` 1w / `1,021` 2w) | **`pooled_xgb_ratio`** (`9.41%`) | **`pooled_ratio`** (`11.51%`) | — | All models underpredict `<60` (`-2.8` to `-3.1` 1w bias; `-4.1` to `-4.3` 2w bias). |
| | `60-90` (`5,289` / `5,224`) | **`pooled_xgb_ratio`** (`8.44%`) | **`pooled_ratio`** (`9.69%`) | — | Core volume band; Huber (`8.46%` / `9.74%`) practically tied. |
| | `90-130` (`2,598` / `2,590`) | **`pooled_xgb_ratio`** (`8.63%`) | **`pooled_xgb_ratio`** (`10.07%`) | — | High-volume bias controlled (`+1.45` 1w XGB vs `+2.98` OLS). |
| | `>130` (`346` / `344`) | **`pooled_xgb_ratio`** (`8.65%`) | **`pooled_xgb_ratio`** (`9.99%`) | — | Clear win over OLS (`9.20% / 10.62%`) and `old_separate` (`10.02% / 11.69%`, `-8.53` dus bias). |

### 4.3 Runtime, Footprint & Dependency Profile

*(Load & latency ranges span both [BENCHMARK_RESULTS_2026-12-08.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/results/benchmark/BENCHMARK_RESULTS_2026-12-08.md) and [BENCHMARK_RESULTS_DAILY_2026-12-08.md](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/results/benchmark/BENCHMARK_RESULTS_DAILY_2026-12-08.md).)*

| Model | Artifacts | Disk Size (B) | Cold Load (ms) | Infer 1w / 2w (ms) | Per-Row (µs) | Runtime Stack Required |
| --- | :---: | ---: | :---: | :---: | :---: | --- |
| `pooled_huber` | 1 | 3,555 | `1.86–2.36` | `3.64–4.39` / `3.43–3.60` | `0.39–0.42` | `scikit-learn` (already bundled) |
| `pooled_ratio` | 1 | 2,270 | `1.66–2.56` | `3.03–3.11` / `2.48–3.41` | `0.30–0.35` | `scikit-learn` (already bundled) |
| `pooled_ridge_log` | 1 | 2,968 | `12.79–38.91` | `2.88–4.26` / `2.69–3.55` | `0.30–0.42` | `scikit-learn` (already bundled) |
| `pooled_quantile` | 1 | 4,256 | `16.19–32.41` | `59.33–65.19` / `3.68–5.14` | `3.41–3.81` | `scikit-learn` (already bundled) |
| `old_separate` | 2 | 4,031 | `4.77–21.41` | `67.89–75.72` / `2.93–3.67` | `3.84–4.30` | `scikit-learn` (already bundled) |
| `pooled_xgb_ratio` | 1 | 234,324 | `1,680.30–2,047.92` | `63.55–70.87` / `35.69–44.05` | `5.77–5.83` | **`xgboost`** (must add to prod env) |

---

## 5. Deep Dive on the Top 3 Models

### 5.1 `pooled_huber` (`HuberRegressor`) — Practical Pick for Production

- **Artifacts & Notebook:** [model_pooled_huber.joblib](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/models/model_pooled_huber.joblib) | [Capstone_pooled_huber.ipynb](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/notebooks/Capstone_pooled_huber.ipynb)
- **Tuned Configuration:** `HuberRegressor(epsilon=1.15, alpha=10.0, max_iter=2000)`, unscaled (`scaled=False`), target `y / r4`, `17` features (`RATIO_FEATURE_COLUMNS`).
- **Key Fitted Weights:** `intercept=0.8365`, `early_days=+0.0393/day`, `h2=-0.0041`, lag ratios `a0_r4=+0.0702`, `a1_r4=-0.0035`, `a3_r4=+0.0029`; dampened month effects (`m_3=+0.0442`, `m_6=+0.0430` vs OLS `+0.0749`, `m_9=-0.0614`, `m_10=-0.0564`).
- **Best At:**
  - Zero-buffer 2-week restock balance (**`-0.68` dus cover bias, `50.3%` under / `47.0%` over** — closest to unbiased median-mean parity).
  - Unseen category leaders: **#1 `SnackBar`** (`6.81% / 7.75% / 6.19%`), **#1 `Yogurt`** (`8.03% 1w / 7.99% cov`), **tied #1 `asli` 2w-cover** (`7.57%`), and **#1 `pergeseran_level`** (`8.66% / 10.06% / 8.41%`).
  - Minimalist FastAPI serving (`3.5 KB`, `~2 ms` load, `0.4 µs/row`, zero new dependencies).
- **Pros:**
  - Downweights the June 2023 structural surge outliers in `train_test` (dropping `m_6` from OLS `+0.0749` → `+0.0430` and `a0_r4` from `+0.1115` → `+0.0702`), cutting error on both holdout (`4.28%` vs `4.53%` cov) and unseen SKUs (`8.39%` vs `8.43%` cov) simultaneously.
  - Smooth, strictly continuous linear ratio response avoids step-function jitter on sparse/gap data.
  - Transparent additive structure allows exact weight auditing (`+3.93%` per payday day in target week).
- **Cons:**
  - Cannot model nonlinear feature interactions (e.g., payday uplift saturating on huge weeks or decaying at `h=2`).
  - L2 penalty (`alpha=10.0`) shrinks but does not zero out noisy lags (`a1_r4=-0.0035`, `a3_r4=+0.0029`).
  - Produces a point estimate only (no built-in `P85` surge interval).
- **Limitations & Concrete Edge Cases Where It Fails:**
  1. **Post-spike echo (`a0_r4` double amplification):** A single-week promo/bulk order raises *both* `r4` and `a0_r4` (`+0.0702`), linearly amplifying the next week's forecast (`lonjakan` 2w `10.19%`).
  2. **Inverted seasonality (`musiman_beda`):** Unseen SKUs with Q3/Q4 peaks collide with hardcoded training weights (`m_6=+0.0430`, `m_9=-0.0614`, `m_10=-0.0564`). Worst `level_lebar` overprediction occurs on `SYN-050` in June (`2024-06-23`: `pred=547` vs `actual=438`, `+109` dus) followed by September underprediction (`2024-09-01`: `pred=355` vs `actual=455`, `-100` dus).
  3. **Low-volume floor (`<60` dus/wk):** Ratio shrinkage pulls predictions down on `<60` SKUs (`9.55%` 1w / `11.71%` 2w; bias `-3.08` 1w / `-4.32` 2w).

---

### 5.2 `pooled_xgb_ratio` (`XGBRegressor`) — Highest Unseen Accuracy & High-Scale Winner

- **Artifacts & Notebook:** `model_pooled_xgboost.joblib` | [Capstone_pooled_xgboost.ipynb](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/notebooks/Capstone_pooled_xgboost.ipynb)
- **Tuned Configuration:** `XGBRegressor(objective="reg:absoluteerror", max_depth=2, min_child_weight=10, reg_lambda=50.0, learning_rate=0.05, n_estimators=250, subsample=0.8, colsample_bytree=0.8, monotone_constraints=(1, 0, ..., 0) on early_days)`, target `y / r4`, `18` 4-lag features (`RATIO_FEATURE_COLUMNS_4LAG`).
- **Top Feature Importances:** `early_days` (`0.310`), `m_6` (`0.081`), `m_10` (`0.077`), `m_9` (`0.062`), `m_7` (`0.055`), `m_11` (`0.052`), `a1_r4` (`0.044`), `m_3` (`0.043`).
- **Best At:**
  - **#1 overall unseen accuracy** across all three horizons (`8.59%` 1w, `10.02%` 2w, `8.35%` 2w-cover) and lowest portfolio weekly-total MAE% (`2.73%` 1w, `2.98%` 2w-cover).
  - **#1 on wide-scale / high-volume SKUs (`>130` dus/wk):** `8.65%` 1w / `9.99%` 2w with the lowest bias (`+2.23` 1w / `+3.45` 2w vs OLS `+4.30` / `+5.56` and Huber `+3.17` / `+4.42`) because bounded leaf values naturally cap runaway lag ratios.
  - **Best among new pooled models on `musiman_beda`** (`9.01%` 1w, `10.57%` 2w, `8.74%` cov) and **`level_lebar`** (`8.75% / 10.14% / 8.55%`).
- **Pros:**
  - Shallow depth-2 trees + heavy L2 leaf regularization (`reg_lambda=50`) + `monotone_constraints` on `early_days` prevent tree overfitting while capturing nonlinear saturation in lag ratios (`a0_r4..a3_r4`).
  - Lowest `P95` / `P99` unseen percentage error (`21.0% / 29.1%`).
- **Cons:**
  - **Weakest in-domain (`train_test`) accuracy among top 3:** WF-CV `5.39% / 5.60%` and Holdout `5.63% / 5.86% / 4.81%` (`+0.53 pp` worse than Huber, `+0.59 pp` worse than Quantile on holdout 2w-cover), because axis-aligned splits approximate smooth linear effects coarsely on clean data.
  - **Most negative unseen bias of top 3:** `-1.44` dus cover (`51.8%` underprediction rate) — `reg:absoluteerror` targets the conditional median of a slightly right-skewed ratio distribution.
  - **Heavy runtime footprint:** `234,324 B` (`~66×` Huber), **`1.68–2.05 s` cold load**, `~14×` slower per-row inference (`5.8 µs`), and requires packaging `xgboost` in the FastAPI production image (`pyproject.toml` / `uv.lock`).
- **Limitations & Concrete Edge Cases Where It Fails:**
  1. **Hard tree extrapolation bounds:** GBDT leaves cannot predict ratios higher or lower than seen in training. On `asli` Yogurt spike `YO-005` (`2022-05-08`), it suffers the single largest underprediction of the top 3 (`pred=167` vs `actual=282`, `-115` dus; Huber `-109`, Quantile `-111`). If real BYN sales exhibit a stronger payday effect than `+30%`, trees clip at the training ceiling.
  2. **Zero-buffer understock risk:** Under `restock.py`'s `buffer_policy="none"`, its `-1.44` dus bias trims stock closer to the edge over 14 days than Huber (`-0.68`).
  3. **Gap weeks (`bolong` 2w `11.87%`, worst of top 3):** Missing-week distortions push lagged ratios across discrete split thresholds.
  4. **Cold-start latency risk:** Reloading `model_pooled_xgboost.joblib` per request would consume `~2 s`; production use requires caching in FastAPI `lifespan`.

---

### 5.3 `pooled_quantile` (`QuantileRegressor`) — In-Domain Leader & Surge Range (`P50` + `P85`)

- **Artifacts & Notebook:** `model_pooled_quantile.joblib` | [Capstone_pooled_quantile.ipynb](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/notebooks/Capstone_pooled_quantile.ipynb)
- **Tuned Configuration:** `Pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs"))`, target `y / r4`, `17` features (`RATIO_FEATURE_COLUMNS`), plus companion `P85` model bundled in `metadata["upper_model"]`.
- **Automatic Feature Sparsity:** L1 penalty (`alpha=0.01`) automatically zeroed 3 features (`a1_r4=0.0`, `a3_r4=0.0`, `m_4=0.0`), retaining `14` active predictors (`early_days` scaled coef `+0.104`, `a0_r4=+0.0066`, `m_6=+0.0103`, `m_9=-0.0200`, `m_10=-0.0184`).
- **Best At:**
  - **#1 `train_test` Holdout (`5.16%` 1w, `5.18%` 2w, `4.22%` 2w-cover)** — closely approaching the `~4.5–4.7%` theoretical weekly i.i.d. noise floor identified in EDA.
  - **Best 2w accuracy on real unseen `asli` SKUs (`9.04%` 2w; tied #1 `7.57%` cov; `7.74%` 1w).**
  - Built-in uncertainty awareness via `metadata["upper_model"]` (`P85` achieved `88.0%` coverage on in-domain `train_test` holdout).
- **Pros:**
  - Pure L1 (`P50`) loss completely ignores spike outliers during fitting and yields a clean 14-feature sparse model (dropping dead `lag_2` and `lag_4` ratios automatically).
  - Compact `4,256 B` artifact bundles *both* `P50` point forecast and `P85` surge bound in one file with zero extra runtime dependencies (`scikit-learn` HiGHS LP solver only runs at fit time).
- **Cons:**
  - Slightly trails XGBoost and Huber on unseen 2w (`10.09%`) and 2w-cover (`8.41%`), and has more negative cover bias (`-0.98` dus, `50.8%` underpredict) than Huber (`-0.68`).
  - `16–32 ms` load and `3.4–3.8 µs/row` inference (~9× slower than Huber due to `StandardScaler` overhead, though still fast in milliseconds).
  - **`pooled_forecaster.predict()`** currently calls only `model_.predict()` (`P50`) and does not yet surface `metadata["upper_model"]` without a helper extension.
- **Limitations & Concrete Edge Cases Where It Fails:**
  1. **`P85` under-coverage on shifted/unseen distributions:** While `P85` covered `88.0%` in-domain, empirical unseen coverage on `benchmark_weekly` drops to **`75.8%` (1w) / `73.3%` (2w) / `75.9%` (sum-2w)** — and as low as **`70.1%` on `bolong`** (`73.9%` `lonjakan`, `74.4%` `pergeseran_level`, `79.3%` `asli`). Although `0` quantile crossings occurred (`p85 < p50` count = `0` on `9,285` + `9,179` rows), production usage **must enforce `max(p50, p85)`** and apply split-conformal calibration on real BYN residuals.
  2. **Upper-tail spike underprediction (`lonjakan` 2w `10.26%` / `8.45%` cov, worst of top 3):** L1 (`P50`) intentionally down-weights extreme positive deviations.
  3. **Seasonality trough amplification (`musiman_beda` 2w `10.76%`, worst of top 3):** Carries the strongest relative scaled penalties on `m_9 / m_10` (`-0.0200 / -0.0184`), underpredicting SKUs whose demand surges in Sep–Oct.

---

### 5.4 Why the Other 4 Models Were Not Selected

| Model | Summary Verdict | Key Metrics & Failure Reason |
| --- | --- | --- |
| **`pooled_ridge_log`** (`model_pooled_ridge.joblib`, [notebook](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/notebooks/Capstone_pooled_ridge.ipynb)) | Ranked #4 (`18` 4-lag features, `Ridge(alpha=100)` on `log(y/r4)`) | Wins WF-CV 1w (`5.05%`), `asli` 1w (`7.71%`), and `ReadyMeal` (`7.23%` cov), **but degrades sharply on 2w (`10.24%`, `+0.14 pp` worse than OLS) and 2w-cover (`8.53%`, `#5`)** because inverse `exp()` retransformation without Duan smearing under-predicts skewed 2w targets (`m_6` also retains excess outlier weight under L2 squared loss). |
| **`pooled_ratio`** (`model.joblib`, [notebook](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/notebooks/Capstone_pooled_forecast.ipynb)) | Ranked #5 (`17` features, unregularized OLS on `y/r4`) | Preserved `+0.26` dus unbiasedness and wins `bolong` (`9.29%` cov) / `lonjakan` (`8.23%` cov), **but loses to top 3 overall (`8.74% / 10.10% / 8.43%`)** because OLS overfit the June 2023 surge (`m_6=+0.0749`, `a0_r4=+0.1115`). |
| **`old_separate`** (`model_1minggu_linear.joblib`, `model_2minggu_linear.joblib`) | Ranked #6 (two separate additive Linear models) | Cannot pool across `h=1, 2`, mis-calculates 2w `lag_3` indexing, suffers **`-4.61` dus cover bias (`57.1%` underprediction)**, and **breaks on high-volume SKUs (`>130`: `10.02% / 11.69%`, `-8.53` dus bias)**. |
| **`naive_r4`** (rolling 4-week average) | Baseline (`12.91% / 13.51% / 11.03%`) | Misses early-month payday surges (`early_days`), seasonal drift, and horizon dynamics (`P95 = 27.7%`, `P99 = 37.9%` cover error). |

---

### 5.5 Combining the Top 3 Models: Routing vs. Blending vs. Role Separation

Using different point-forecast models across separate application processes (for example, `pooled_huber` in Chat, `pooled_xgb_ratio` in the stock table, and `pooled_quantile` in restock calculation) **breaks Single Source of Truth**: the exact same SKU on the same day receives different demand numbers and conflicting `HOLD` vs. `REORDER` decisions.

#### Measured Pairwise Disagreement (`benchmark_weekly`, `9,009` 2w-Cover Pairs)

| Model Pair | Mean Abs Diff | P90 / P95 Diff | Max Diff | Differ by `>= 5` dus |
| --- | ---: | :---: | ---: | ---: |
| `Huber` vs. `XGBoost` | `2.46` dus | `5` / `6` dus | `19` dus | **`13.8%`** of SKUs |
| `Quantile` vs. `XGBoost` | `2.04` dus | `4` / `6` dus | `17` dus | `8.6%` of SKUs |
| `Huber` vs. `Quantile` | `1.00` dus | `2` / `2` dus | `8` dus | `0.2%` of SKUs |

On roughly **1 in 7 SKUs**, `Huber` and `XGBoost` diverge by `5` to `19` dus — large enough to flip borderline stock decisions between `HOLD` and `REORDER`.

#### Empirical Strategy Comparison: Single vs. Routed vs. Blended (`benchmark_weekly`, 106 Unseen SKUs)

| Strategy | 1w MAE% | 2w MAE% | 2w-Cov MAE% | Cov Bias (dus) | Underpredict % | Architectural Tradeoff |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Single: **`pooled_huber`** | `8.65%` | `10.07%` | `8.39%` | **`-0.68`** | **`50.3%`** | Simplest production stack, best bias alignment with `buffer_policy="none"` |
| Single: **`pooled_quantile`** | `8.64%` | `10.09%` | `8.41%` | `-0.98` | `50.8%` | Strongest holdout/asli, includes `P85` surge bound |
| Single: **`pooled_xgb_ratio`** | `8.59%` | `10.02%` | `8.35%` | `-1.44` | `51.8%` | Best raw accuracy, heavy `~2 s` cold load + `xgboost` dependency |
| Routed: `XGB` if `r4 > 130` else `Huber` | `8.64%` | `10.05%` | `8.37%` | `-0.75` | `50.4%` | Tiny `-0.02 pp` cover gain; creates a discrete threshold cliff at `r4 = 130` |
| Routed: `XGB` if `r4 > 90` else `Huber` | `8.62%` | `10.02%` | `8.35%` | `-1.14` | `51.1%` | Gains `0.04 pp` cover over Huber; still creates a threshold cliff at `r4 = 90` + needs XGB |
| Blend: **`50% Huber + 50% XGB`** | **`8.59%`** | **`10.01%`** | **`8.34%`** | `-1.06` | `51.1%` | **Beats every single & routed strategy**, smooth response (no cliffs), moderates XGB bias |
| Blend: `50% Huber + 50% Quantile` | `8.64%` | `10.08%` | `8.39%` | `-0.82` | `50.5%` | Linear siblings (`1.00` dus apart) — effectively equal to Huber alone |
| Blend: Equal 3-Model Average | `8.61%` | `10.04%` | `8.36%` | `-1.03` | `51.0%` | Slightly worse than 50/50 `Huber + XGB` because Quantile duplicates Huber's linear signal |

#### Recommended Multi-Model Patterns (Enforcing Single Source of Truth)

1. **Recommended Now — Separate Non-Competing Roles (`scikit-learn` Only):**
   - Use **`pooled_huber`** as the **sole point-forecast engine** feeding Dashboard tables, `restock.compute_restock()` (`restock_dus`), and AI Chat responses. Every surface sees the exact same forecast and restock action.
   - Optionally pair **`pooled_quantile`'s `P85`** model strictly as a read-only **advisory surge ceiling** (`peak_demand_p85 = max(forecast_huber, p85)` labeled *"perkiraan minggu ramai"*) without feeding it into `restock_dus`. Both models total `< 8 KB` with `0` extra dependencies.
2. **Future Upgrade (After Real BYN Retraining) — Single Unified Blend Behind One Service:**
   - If retraining on live BYN POS logs shows `XGBoost` capturing genuine nonlinear holiday/promo effects, serve a **single blended forecast (`50% pooled_huber + 50% pooled_xgb_ratio`)** from one central prediction endpoint so Dashboard, Chat, and Restock still consume one consistent integer forecast without `r4` threshold cliffs.
3. **Anti-Pattern to Avoid:** Never let separate endpoints or UI workflows call different point-forecast models (`Huber` in one service, `XGB` in another, `Quantile` in a third).

---

## 6. Shared Structural Limitations & Failure Cases (All Models)

Because `pooled_huber`, `pooled_xgb_ratio`, and `pooled_quantile` share the same 17/18-column weekly ratio feature set, all three fail on the exact same structural regimes (`P95` 2w-cover error `~21%`, `P99 ~29%`):

1. **Synthetic Training Distribution Mismatch:** Trained on 8 beverage SKUs with hardcoded `+30%` days 1–10 uplift and mid-year seasonality (`m_6` peak, `m_9–m_11` trough). Indonesian wholesale grocery patterns (Lebaran/Ramadan, school holidays, regional weather) are absent until retrained on BYN history.
2. **Unannounced Demand Shocks (Top Single Misses):** No model receives holiday flags, promo flags, or B2B bulk-order notices. On unseen real `Yogurt` surges, all three models suffered virtually identical maximum misses:
   - `YO-005` (`2022-05-08`, actual `282` dus 2w-cover): Huber `173` (`-109`), Quantile `171` (`-111`), XGBoost `167` (`-115`).
   - `YO-029` (`2022-04-24`, actual `293` dus 2w-cover): Quantile `195` (`-98`), Huber `197` (`-96`), XGBoost `189` (`-104`).
3. **Cold-Start & Inactive SKUs:** [pooled_forecaster.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/pooled_forecaster.py) requires at least `MIN_HISTORY_WEEKS = 4` complete open `W-SUN` weeks and `r4 > 1e-6`; new or dormant SKUs return `pd.NA` (`INSUFFICIENT_HISTORY` or `ZERO_HISTORY`).
4. **Gap / Closed Weeks (`bolong`):** Missing weeks (`n_days < 7` dropped) stretch `r4` over >4 calendar weeks so lag ratios mix incompatible payday/month phases (`~10.0%` 1w / `~11.8%` 2w / `~9.3–9.4%` cover error across top 3).
5. **Permanent Level Shifts (`pergeseran_level`):** Anchoring forecasts to `r4` means an abrupt step change (gaining/losing a major retail buyer) takes 2–4 weeks for `r4` to catch up.
6. **Month-Straddling Weeks:** `m_1..m_12` encodes only the Sunday end-date month; **16 of 87 (`18.4%`)** weeks in `train_test` straddle two months (`+1.23 pp` holdout MAE% penalty observed in EDA).
7. **Store-Aggregate vs. Customer-Level Scope:** Models forecast warehouse-total dus per SKU. If sales reps later need customer-by-customer shop-level replenishment, transaction logs must track `(date, customer_ref, sku, qty_dus, unit_price_rp)`.

---

## 7. Alignment with BYN's 2-Week Hold-or-Top-Up Restock Policy

Client interview findings established BYN's operational rule:
> *"Stok minimum itu sih gak ada ya — jadi kita sebagai sales punya perkiraan kira-kira barang sisa di toko masih cukup gak buat 2 minggu; kalau cukup ya hold kiriman, kalau kurang ya kita tambahin secukupnya biar gak numpuk."*

[train/outputs/restock.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/outputs/restock.py) (verified by 31 tests across [test_restock.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/tests/test_restock.py) and [test_benchmark_prep.py](https://github.com/Capstone-HarmoniX/byn-ai-service/blob/train/fine-tune/train/tests/test_benchmark_prep.py)) implements this directly:

1. **Default 2-Week Target (`target_horizon="1+2"`):** Compares current `stock_dus` against summed 2-week forecast (`cover_days = 14`), rejecting 1w-only tables unless explicitly overridden (`target_horizon=1` or `"auto"`).
2. **Zero Default Static Buffer (`buffer_policy="none"`):** `restock_dus = max(0, forecast_2w - stock_dus)` ignores legacy `minStockDus` by default so stock is topped up *"secukupnya biar gk numpuk"*.
3. **Three Actionable Statuses:**
   - `STOCKOUT_RISK`: `stock_dus < forecast_w1` (does not survive Week +1; urgent shipment needed).
   - `REORDER`: `forecast_w1 <= stock_dus < forecast_2w` (survives Week +1, short for 2 weeks; routine top-up).
   - `HOLD`: `stock_dus >= forecast_2w` (`restock_dus = 0`; hold shipment).

**Why `pooled_huber` fits best here:** Under zero-buffer replenishment inspected across weekly/fortnightly checks, `old_separate` (`-4.61` dus bias, `57.1%` underprediction) creates chronic subtle shortages, and `pooled_xgb_ratio` (`-1.44` dus bias) trims slightly low, whereas `pooled_huber` (`-0.68` dus bias, `50.3%` underprediction) keeps hold/top-up decisions balanced without pushing unnecessary inventory.

```python
import pooled_forecaster as pf
from restock import compute_restock

forecast_df = pf.predict(
    daily_df,
    sku=["JU-021", "MI-002", "MI-006"],
    last_known_week="2024-12-29",
    cover_weeks=2,
    model_path="train/models/model_pooled_huber.joblib",
)
restock_plan = compute_restock(forecast_df, stock)  # defaults: target_horizon="1+2", buffer_policy="none"
```

---

## 8. Prioritized Improvement Roadmap

| Priority | Action | Concrete Expected Impact / Basis | Target Files |
| --- | --- | --- | --- |
| **P0 — Critical** | **Collect & retrain on real BYN POS data** (`date, sku, qty_dus`, explicit `open_days` / closed-day flags, stockout indicators, optional `customer_ref` & `unit_price_rp`), then run `--dataset custom_daily`. | Replaces synthetic `+30%` payday and Northern-Hemisphere beverage seasonality (`m_6`) with BYN's true demand drivers before production ordering. | `train/datasets/`, `train/outputs/benchmark_models.py` |
| **P1 — High ROI** | **De-payday-normalize `r4` & lag ratios** before computing `a0_r4..a3_r4` and `r4`. | EDA found `ed_roll4_sum` inside the 4-week rolling window varies from `7` to `10` days, distorting every lag ratio & scaling base. | `train/outputs/pooled_forecaster.py`, `train/outputs/benchmark_models.py` |
| **P1 — High ROI** | **Replace binary month dummies (`m_1..m_12`) with fractional day-share month weights (`fm_1..fm_12`) + regularized/ablated seasonality.** | Fixes month-straddling weeks (`18.4%` of weeks, `+1.23 pp` holdout penalty in EDA); dropping/shrinking synthetic months improved unseen 1w by `-0.21 pp` in EDA. | `train/outputs/pooled_forecaster.py` |
| **P1 — High ROI** | **Add `roll4 / roll8` momentum ratio & Indonesian calendar features** (Ramadan, Lebaran/Idul Fitri, Christmas/New Year, local payday windows). | `roll4 / roll8` was the only lag candidate statistically correlated with residuals on *both* full `W1` (`p=0.034`) and holdout (`p=0.037`); Indonesian holidays directly address the `-109` to `-115` dus shock misses (`YO-005`/`YO-029`). | `train/outputs/pooled_forecaster.py` |
| **P2 — Polish** | **Split-conformal calibration for `P85` (`pooled_quantile`) + non-crossing clamp (`max(p50, p85)`).** | Restores true `85%` coverage on unseen SKUs (currently `73–76%` unseen vs `88%` in-domain) for safe advisory surge ranges in UI. | `train/outputs/pooled_forecaster.py`, `train/notebooks/Capstone_pooled_quantile.ipynb` |
| **P2 — Polish** | **Cold-start fallback + optional `min_order_dus` deadband in `restock.py` + FastAPI startup wiring (`app/`).** | Handles `<4`-week SKUs via category/store baseline, prevents tiny 1–3 dus nuisance shipments if desired by sales, and keeps model loaded once in FastAPI lifespan (`README.md` integration contract). | `train/outputs/restock.py`, `app/` |
