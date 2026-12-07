"""Pooled 1-week / 2-week demand forecaster for BYN Jaya Perkasa Grosir.

Implements Steps 0-5 of the combined horizon forecasting pipeline:
- Step 0: Weekly aggregation from daily records (Monday-Sunday, W-SUN).
- Step 1: Origin-aligned pooled training table for horizons h in {1, 2}.
- Step 2: Feature builders for variants (a)-(d) and naive baseline (r4).
- Step 3: Time-based holdout, expanding walk-forward CV, and 2-week cover checks.
- Step 4: Robustness guards (insufficient history, zero history, weekly cap, closed weeks).
- Step 5: PooledRatioForecaster class, joblib serialization, and predict() API.
"""

from __future__ import annotations

import platform
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# Configuration Constants (Step 4 & Reproducibility)
# ---------------------------------------------------------------------------
MIN_HISTORY_WEEKS: int = 4
ZERO_HISTORY_EPS: float = 1e-6
CAP_WEEKLY_TOTAL: float | None = None
RANDOM_STATE: int = 42
HOLDOUT_CUT_DATE: str = "2024-07-14"

MONTH_COLUMNS: list[str] = [f"m_{m}" for m in range(1, 13)]
RATIO_FEATURE_COLUMNS: list[str] = [
    "early_days",
    "a0_r4",
    "a1_r4",
    "a3_r4",
    *MONTH_COLUMNS,
    "h2",
]
RATIO_FEATURE_COLUMNS_4LAG: list[str] = [
    "early_days",
    "a0_r4",
    "a1_r4",
    "a2_r4",
    "a3_r4",
    *MONTH_COLUMNS,
    "h2",
]

DATA_CAVEAT: str = (
    "Data caveat: the weekly demand scale (~500 dus/week across 8 SKUs), the +30% "
    "early-month uplift on days 1-10, and the monthly seasonality were synthetically "
    "scaled from an external FMCG dataset. Retrain on actual BYN Jaya Perkasa Grosir "
    "transaction history before production ordering decisions."
)

OUTPUT_COLUMNS: list[str] = ["sku", "target_week", "horizon", "forecast_dus", "status"]


# ---------------------------------------------------------------------------
# Step 0: Weekly Series Builder
# ---------------------------------------------------------------------------
def count_early_days(sunday_date: pd.Timestamp | str) -> int:
    """Count days with day-of-month <= 10 in the Monday-Sunday week ending on sunday_date."""
    end = pd.Timestamp(sunday_date)
    start = end - pd.Timedelta(days=6)
    days = pd.date_range(start, end, freq="D")
    return int((days.day <= 10).sum())


def _filter_open_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude missing or explicitly closed rows without ever zero-filling gaps."""
    out = df.copy()
    mask = out["demand"].notna()
    if "is_closed" in out.columns:
        mask &= ~out["is_closed"].fillna(False).astype(bool)
    if "is_open" in out.columns:
        mask &= out["is_open"].fillna(True).astype(bool)
    if "open_days" in out.columns:
        mask &= out["open_days"].fillna(7) > 0
    return out.loc[mask].copy()


def build_weekly_series(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily SKU demand into complete Monday-Sunday (W-SUN) weeks.

    Closed/missing rows are excluded before grouping; incomplete (< 7 day) weeks
    are dropped; weekly demand is rounded to integer dus.
    """
    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = _filter_open_rows(df)

    # TODO(open_days): preserve actual open_days per week once store calendar logs are available.
    weekly = (
        df.groupby(["sku", pd.Grouper(key="date", freq="W-SUN")])
        .agg(demand=("demand", "sum"), n_days=("demand", "size"))
        .reset_index()
    )
    weekly = weekly[weekly["n_days"] == 7].copy()
    weekly["demand"] = weekly["demand"].round().astype(int)
    weekly = weekly.drop(columns="n_days").sort_values(["sku", "date"]).reset_index(drop=True)

    weekly["early_days"] = weekly["date"].map(count_early_days)
    weekly["month"] = weekly["date"].dt.month.astype(int)

    unique_dates = np.sort(weekly["date"].unique())
    date_to_idx = {pd.Timestamp(d): idx for idx, d in enumerate(unique_dates)}
    weekly["i"] = weekly["date"].map(date_to_idx).astype(int)
    return weekly[["sku", "date", "i", "demand", "early_days", "month"]]


def _prepare_weekly_history(history: pd.DataFrame) -> pd.DataFrame:
    """Accept either daily or already-weekly history and return open weekly rows."""
    df = history.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Detect daily granularity if multiple dates exist within the same week per SKU
    # or if `day` column (typical of daily.csv) is present.
    is_daily = "day" in df.columns
    if not is_daily and not df.empty:
        # Check if any SKU has dates that are not Sundays or > 1 row per W-SUN bucket.
        non_sunday = (df["date"].dt.dayofweek != 6).any()
        per_week_counts = df.groupby(["sku", pd.Grouper(key="date", freq="W-SUN")]).size()
        is_daily = bool(non_sunday or (per_week_counts > 1).any())

    if is_daily:
        return build_weekly_series(df)

    df = _filter_open_rows(df)
    df["demand"] = pd.to_numeric(df["demand"], errors="coerce")
    df = df[df["demand"].notna()].copy()
    df["demand"] = df["demand"].round().astype(int)
    if "early_days" not in df.columns:
        df["early_days"] = df["date"].map(count_early_days)
    if "month" not in df.columns:
        df["month"] = df["date"].dt.month.astype(int)
    df = df.sort_values(["sku", "date"]).reset_index(drop=True)
    if "i" not in df.columns:
        unique_dates = np.sort(df["date"].unique())
        date_to_idx = {pd.Timestamp(d): idx for idx, d in enumerate(unique_dates)}
        df["i"] = df["date"].map(date_to_idx).astype(int)
    return df[["sku", "date", "i", "demand", "early_days", "month"]]


# ---------------------------------------------------------------------------
# Step 1: Pooled Training Table Builder
# ---------------------------------------------------------------------------
def build_training_table(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Build pooled origin-aligned rows for horizons h in {1, 2}.

    For each SKU and open-week position `pos`, and each horizon `h in {1, 2}`:
    origin `o = pos - h` must have at least 4 open weeks (`o - 3 >= 0`).
    Closed/missing weeks are excluded beforehand so lags always use open weeks.
    """
    df = _filter_open_rows(weekly_df).copy()
    df["date"] = pd.to_datetime(df["date"])
    if "i" not in df.columns:
        unique_dates = np.sort(df["date"].unique())
        date_to_idx = {pd.Timestamp(d): idx for idx, d in enumerate(unique_dates)}
        df["i"] = df["date"].map(date_to_idx).astype(int)

    rows: list[dict[str, Any]] = []
    for sku, grp in df.groupby("sku", sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)
        dem = grp["demand"].to_numpy(dtype=float)
        ed = grp["early_days"].to_numpy(dtype=int)
        mo = grp["month"].to_numpy(dtype=int)
        dt = grp["date"].to_numpy()
        week_idx = grp["i"].to_numpy(dtype=int)

        for pos in range(len(grp)):
            for h in (1, 2):
                o = pos - h
                if o - (MIN_HISTORY_WEEKS - 1) < 0:
                    continue
                r4 = float(np.mean(dem[o - 3 : o + 1]))
                if r4 <= ZERO_HISTORY_EPS:
                    continue
                rows.append(
                    {
                        "sku": sku,
                        "i": int(week_idx[pos]),
                        "origin_i": int(week_idx[o]),
                        "date": pd.Timestamp(dt[pos]),
                        "h": int(h),
                        "h2": 1 if h == 2 else 0,
                        "a0": float(dem[o]),
                        "a1": float(dem[o - 1]),
                        "a3": float(dem[o - 3]),
                        "r4": r4,
                        "early_days": int(ed[pos]),
                        "month": int(mo[pos]),
                        "y": int(round(dem[pos])),
                    }
                )

    tbl = pd.DataFrame(rows)
    if tbl.empty:
        return tbl
    return tbl.sort_values(["date", "sku", "h"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 2: Feature Builders & Model Variants (a)-(d)
# ---------------------------------------------------------------------------
def make_month_dummies(months: pd.Series) -> pd.DataFrame:
    """Create fixed 12-column one-hot encoding m_1..m_12."""
    dummies = pd.get_dummies(months.astype(int), prefix="m", dtype=float)
    return dummies.reindex(columns=MONTH_COLUMNS, fill_value=0.0).reset_index(drop=True)


def make_features_variant_a(df: pd.DataFrame) -> pd.DataFrame:
    """Variant (a): additive features for separate per-horizon models (17 cols)."""
    num = df[["early_days", "a0", "a1", "a3", "r4"]].astype(float).reset_index(drop=True)
    return pd.concat([num, make_month_dummies(df["month"])], axis=1)


def make_features_variant_b(df: pd.DataFrame) -> pd.DataFrame:
    """Variant (b): pooled additive + h2 flag (18 cols)."""
    return pd.concat(
        [make_features_variant_a(df), df[["h2"]].astype(float).reset_index(drop=True)],
        axis=1,
    )


def make_features_variant_c(df: pd.DataFrame) -> pd.DataFrame:
    """Variant (c): pooled additive + h2 + h2 x numeric feature interactions (23 cols)."""
    base_cols = ["early_days", "a0", "a1", "a3", "r4"]
    base = df[base_cols].astype(float).reset_index(drop=True)
    h2_series = df["h2"].astype(float).reset_index(drop=True)
    interactions = base.mul(h2_series, axis=0).add_prefix("h2_x_")
    return pd.concat(
        [base, make_month_dummies(df["month"]), h2_series.to_frame("h2"), interactions],
        axis=1,
    )


def make_features_ratio(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Variant (d): scale-free ratio features (SKU-agnostic).

    Supports 17-column RATIO_FEATURE_COLUMNS (default) and 18-column
    RATIO_FEATURE_COLUMNS_4LAG (adds symmetric a2_r4 = 4 - a0_r4 - a1_r4 - a3_r4).
    """
    r4 = df["r4"].to_numpy(dtype=float)
    if np.any(r4 <= ZERO_HISTORY_EPS):
        raise ValueError("r4 must exceed ZERO_HISTORY_EPS before ratio feature computation.")

    # TODO(holiday_ramadan): add is_ramadan, days_to_lebaran, is_public_holiday flags.
    # TODO(open_days): add target-week open_days / 7 ratio when store calendar is tracked.
    # TODO(trend): add long-run linear/piecewise trend index once multi-year data exists.
    a0_r4 = df["a0"].to_numpy(dtype=float) / r4
    a1_r4 = df["a1"].to_numpy(dtype=float) / r4
    a3_r4 = df["a3"].to_numpy(dtype=float) / r4
    a2_r4 = 4.0 - a0_r4 - a1_r4 - a3_r4
    num = pd.DataFrame(
        {
            "early_days": df["early_days"].to_numpy(dtype=float),
            "a0_r4": a0_r4,
            "a1_r4": a1_r4,
            "a2_r4": a2_r4,
            "a3_r4": a3_r4,
        }
    )
    out = pd.concat(
        [num, make_month_dummies(df["month"]), df[["h2"]].astype(float).reset_index(drop=True)],
        axis=1,
    )
    cols = list(RATIO_FEATURE_COLUMNS if feature_columns is None else feature_columns)
    return out[cols]


def fit_predict_variant(
    variant: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    round_output: bool = True,
) -> np.ndarray:
    """Fit variant ('a', 'b', 'c', 'd', or 'naive') on train_df and predict on test_df."""
    v = variant.lower()
    if v == "a":
        preds = np.zeros(len(test_df), dtype=float)
        for h in (1, 2):
            tr_h = train_df[train_df["h"] == h]
            te_mask = (test_df["h"] == h).to_numpy()
            if not np.any(te_mask):
                continue
            model = LinearRegression().fit(make_features_variant_a(tr_h), tr_h["y"].to_numpy(dtype=float))
            preds[te_mask] = model.predict(make_features_variant_a(test_df.loc[te_mask]))
    elif v == "b":
        model = LinearRegression().fit(make_features_variant_b(train_df), train_df["y"].to_numpy(dtype=float))
        preds = model.predict(make_features_variant_b(test_df))
    elif v == "c":
        model = LinearRegression().fit(make_features_variant_c(train_df), train_df["y"].to_numpy(dtype=float))
        preds = model.predict(make_features_variant_c(test_df))
    elif v == "d":
        y_ratio = train_df["y"].to_numpy(dtype=float) / train_df["r4"].to_numpy(dtype=float)
        model = LinearRegression().fit(make_features_ratio(train_df), y_ratio)
        preds = model.predict(make_features_ratio(test_df)) * test_df["r4"].to_numpy(dtype=float)
    elif v == "naive":
        preds = test_df["r4"].to_numpy(dtype=float).copy()
    else:
        raise ValueError(f"Unknown variant {variant!r}; expected one of 'a', 'b', 'c', 'd', 'naive'.")

    preds = np.maximum(0.0, preds)
    if round_output:
        return np.rint(preds).astype(int)
    return preds


# ---------------------------------------------------------------------------
# Step 3: Validation Helpers (Holdout, Walk-Forward CV, 2-Week Cover)
# ---------------------------------------------------------------------------
VARIANT_LABELS: dict[str, str] = {
    "a": "(a) Separate additive",
    "b": "(b) Pooled additive + h2",
    "c": "(c) Pooled additive + h2 + interactions",
    "d": "(d) Pooled scale-free ratio",
    "naive": "Naive baseline (r4)",
}


def compute_metrics(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    """Compute per-row MAE (dus), MAE%, bias, and weekly-total MAE% across SKUs."""
    y = df["y"].to_numpy(dtype=float)
    p = np.asarray(pred, dtype=float)
    abs_err = np.abs(p - y)
    mae_dus = float(abs_err.mean())
    mae_pct = float(abs_err.sum() / y.sum() * 100.0)
    bias = float((p - y).mean())

    tot = df.assign(_p=p).groupby("date", sort=True)[["y", "_p"]].sum()
    total_mae_pct = float(np.abs(tot["_p"] - tot["y"]).sum() / tot["y"].sum() * 100.0)
    return {
        "n_rows": int(len(df)),
        "mae_dus": mae_dus,
        "mae_pct": mae_pct,
        "bias": bias,
        "total_mae_pct": total_mae_pct,
        "min_forecast": float(p.min()),
    }


def _per_sku_metrics(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    """Compute per-SKU MAE% and MAE (dus) broken down by horizon."""
    rows: list[dict[str, Any]] = []
    for (sku, h), grp in df.groupby(["sku", "h"], sort=True):
        m = compute_metrics(grp, grp[pred_col].to_numpy())
        rows.append(
            {
                "sku": sku,
                "horizon": int(h),
                "n_rows": m["n_rows"],
                "mae_dus": m["mae_dus"],
                "mae_pct": m["mae_pct"],
                "bias": m["bias"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_holdout(
    tbl: pd.DataFrame,
    cut_date: str | pd.Timestamp = HOLDOUT_CUT_DATE,
    variants: Sequence[str] = ("a", "b", "c", "d", "naive"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate single time-based holdout split (< cut_date vs >= cut_date)."""
    cut = pd.Timestamp(cut_date)
    train_df = tbl[tbl["date"] < cut].copy()
    test_df = tbl[tbl["date"] >= cut].copy()

    summary_rows: list[dict[str, Any]] = []
    per_sku_frames: list[pd.DataFrame] = []
    pred_table = test_df.copy()

    for v in variants:
        preds = fit_predict_variant(v, train_df, test_df)
        pred_table[f"pred_{v}"] = preds
        tmp = test_df.assign(pred=preds)
        for h in (1, 2):
            sub = tmp[tmp["h"] == h]
            m = compute_metrics(sub, sub["pred"].to_numpy())
            summary_rows.append(
                {
                    "variant": v,
                    "model": VARIANT_LABELS.get(v, v),
                    "horizon": h,
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                    **m,
                }
            )
        sku_df = _per_sku_metrics(tmp, "pred")
        sku_df["variant"] = v
        per_sku_frames.append(sku_df)

    return pd.DataFrame(summary_rows), pd.concat(per_sku_frames, ignore_index=True), pred_table


def evaluate_walk_forward(
    tbl: pd.DataFrame,
    n_blocks: int = 4,
    block_size: int = 8,
    variants: Sequence[str] = ("a", "b", "c", "d", "naive"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window walk-forward CV on the final n_blocks * block_size target weeks.

    Both horizon rows for a given target week share the same fold.
    """
    n_weeks = int(tbl["i"].max()) + 1
    starts = [n_weeks - (n_blocks - k) * block_size for k in range(n_blocks)]

    block_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []

    for block_idx, start_i in enumerate(starts, start=1):
        end_i = start_i + block_size - 1
        tr_f = tbl[tbl["i"] < start_i].copy()
        va_f = tbl[(tbl["i"] >= start_i) & (tbl["i"] <= end_i)].copy()
        date_from = str(va_f["date"].min().date())
        date_to = str(va_f["date"].max().date())

        for v in variants:
            preds = fit_predict_variant(v, tr_f, va_f)
            tmp = va_f.assign(pred=preds, variant=v, block=block_idx)
            oof_frames.append(tmp)
            for h in (1, 2):
                sub = tmp[tmp["h"] == h]
                m = compute_metrics(sub, sub["pred"].to_numpy())
                block_rows.append(
                    {
                        "block": block_idx,
                        "start_i": start_i,
                        "end_i": end_i,
                        "date_from": date_from,
                        "date_to": date_to,
                        "variant": v,
                        "model": VARIANT_LABELS.get(v, v),
                        "horizon": h,
                        "train_rows": len(tr_f),
                        **m,
                    }
                )

    block_df = pd.DataFrame(block_rows)
    summary_df = (
        block_df.groupby(["variant", "model", "horizon"], sort=False)[
            ["mae_dus", "mae_pct", "bias", "total_mae_pct"]
        ]
        .mean()
        .reset_index()
    )

    oof_all = pd.concat(oof_frames, ignore_index=True)
    sku_rows: list[pd.DataFrame] = []
    for v, grp in oof_all.groupby("variant", sort=False):
        s_df = _per_sku_metrics(grp, "pred")
        s_df["variant"] = v
        sku_rows.append(s_df)
    per_sku_df = pd.concat(sku_rows, ignore_index=True)
    return summary_df, block_df, per_sku_df


def _compute_two_week_cover_metrics(dfp: pd.DataFrame, test_start_i: int) -> dict[str, Any]:
    """Compute 2-week cover metrics on joined h=1 and h=2 predictions per (sku, origin_i)."""
    h1 = dfp[(dfp["h"] == 1) & (dfp["i"] >= test_start_i)].set_index(["sku", "origin_i"])[
        ["y", "pred"]
    ]
    h2 = dfp[(dfp["h"] == 2) & (dfp["i"] >= test_start_i + 1)].set_index(["sku", "origin_i"])[
        ["y", "pred"]
    ]
    joined = h1.join(h2, lsuffix="_1", rsuffix="_2", how="inner")
    y_sum = (joined["y_1"] + joined["y_2"]).to_numpy(dtype=float)
    p_sum = (joined["pred_1"] + joined["pred_2"]).to_numpy(dtype=float)

    per_sku_mae_dus = float(np.abs(p_sum - y_sum).mean())
    per_sku_mae_pct = float(np.abs(p_sum - y_sum).sum() / y_sum.sum() * 100.0)
    bias = float((p_sum - y_sum).mean())

    tot = joined.assign(y_s=y_sum, p_s=p_sum).groupby("origin_i")[["y_s", "p_s"]].sum()
    total_mae_pct = float(np.abs(tot["p_s"] - tot["y_s"]).sum() / tot["y_s"].sum() * 100.0)
    return {
        "n_sku_origins": len(joined),
        "n_origins": int(tot.shape[0]),
        "cover_mae_dus": per_sku_mae_dus,
        "cover_mae_pct": per_sku_mae_pct,
        "cover_bias": bias,
        "total_cover_mae_pct": total_mae_pct,
    }


def evaluate_two_week_cover(
    tbl: pd.DataFrame,
    cut_date: str | pd.Timestamp = HOLDOUT_CUT_DATE,
    variants: Sequence[str] = ("a", "b", "c", "d", "naive"),
) -> pd.DataFrame:
    """Evaluate 2-week cover: pred(h=1 at o+1) + pred(h=2 at o+2) for origins o with o+1 >= cut_date."""
    cut = pd.Timestamp(cut_date)
    train_df = tbl[tbl["date"] < cut].copy()
    test_df = tbl[tbl["date"] >= cut].copy()
    test_start_i = int(test_df["i"].min())

    rows: list[dict[str, Any]] = []
    for v in variants:
        preds = fit_predict_variant(v, train_df, test_df)
        dfp = test_df.assign(pred=preds)
        rows.append(
            {
                "variant": v,
                "model": VARIANT_LABELS.get(v, v),
                **_compute_two_week_cover_metrics(dfp, test_start_i),
            }
        )
    return pd.DataFrame(rows)


def _fit_predict_ratio_estimator(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    estimator_fn: Callable[[], Any],
    feature_columns: Sequence[str],
    round_output: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a ratio estimator on y / r4 and return (scored_preds, raw_preds)."""
    X_tr = make_features_ratio(train_df, feature_columns=feature_columns)
    X_te = make_features_ratio(test_df, feature_columns=feature_columns)
    y_ratio = train_df["y"].to_numpy(dtype=float) / train_df["r4"].to_numpy(dtype=float)
    model = estimator_fn().fit(X_tr, y_ratio)
    raw_preds = np.maximum(
        0.0, np.asarray(model.predict(X_te), dtype=float) * test_df["r4"].to_numpy(dtype=float)
    )
    preds = np.rint(raw_preds).astype(int) if round_output else raw_preds
    return preds, raw_preds


def evaluate_estimator(
    tbl: pd.DataFrame,
    estimator_fn: Callable[[], Any],
    *,
    feature_columns: Sequence[str] = RATIO_FEATURE_COLUMNS,
    n_blocks: int = 4,
    block_size: int = 8,
    cut_date: str | pd.Timestamp = HOLDOUT_CUT_DATE,
    round_output: bool = True,
) -> dict[str, Any]:
    """Evaluate any sklearn/XGB ratio estimator on WF-CV, holdout, and 2-week cover."""
    cols = list(feature_columns)
    n_weeks = int(tbl["i"].max()) + 1
    starts = [n_weeks - (n_blocks - k) * block_size for k in range(n_blocks)]

    block_rows: list[dict[str, Any]] = []
    for block_idx, start_i in enumerate(starts, start=1):
        end_i = start_i + block_size - 1
        tr_f = tbl[tbl["i"] < start_i].copy()
        va_f = tbl[(tbl["i"] >= start_i) & (tbl["i"] <= end_i)].copy()
        date_from = str(va_f["date"].min().date())
        date_to = str(va_f["date"].max().date())
        preds, _ = _fit_predict_ratio_estimator(
            tr_f, va_f, estimator_fn, cols, round_output=round_output
        )
        tmp = va_f.assign(pred=preds)
        for h in (1, 2):
            sub = tmp[tmp["h"] == h]
            m = compute_metrics(sub, sub["pred"].to_numpy())
            block_rows.append(
                {
                    "block": block_idx,
                    "start_i": start_i,
                    "end_i": end_i,
                    "date_from": date_from,
                    "date_to": date_to,
                    "horizon": h,
                    "train_rows": len(tr_f),
                    **m,
                }
            )

    wf_blocks = pd.DataFrame(block_rows)
    wf_summary = (
        wf_blocks.groupby("horizon", sort=True)[["mae_dus", "mae_pct", "bias", "total_mae_pct"]]
        .mean()
        .reset_index()
    )

    cut = pd.Timestamp(cut_date)
    train_ho = tbl[tbl["date"] < cut].copy()
    test_ho = tbl[tbl["date"] >= cut].copy()
    ho_preds_arr, ho_raw_arr = _fit_predict_ratio_estimator(
        train_ho, test_ho, estimator_fn, cols, round_output=round_output
    )
    holdout_preds = test_ho.assign(pred=ho_preds_arr, raw_pred=ho_raw_arr)
    holdout_rows: list[dict[str, Any]] = []
    for h in (1, 2):
        sub = holdout_preds[holdout_preds["h"] == h]
        m = compute_metrics(sub, sub["pred"].to_numpy())
        holdout_rows.append(
            {
                "horizon": h,
                "train_rows": len(train_ho),
                "test_rows": len(test_ho),
                **m,
            }
        )
    holdout_summary = pd.DataFrame(holdout_rows)
    holdout_per_sku = _per_sku_metrics(holdout_preds, "pred")
    cover_summary = _compute_two_week_cover_metrics(holdout_preds, int(test_ho["i"].min()))

    return {
        "wf_summary": wf_summary,
        "wf_blocks": wf_blocks,
        "wf_combined_mae_pct": float(wf_summary["mae_pct"].mean()),
        "holdout_summary": holdout_summary,
        "holdout_per_sku": holdout_per_sku,
        "holdout_preds": holdout_preds,
        "cover_summary": cover_summary,
    }


# ---------------------------------------------------------------------------
# Step 4 & Step 5: PooledRatioForecaster & predict() API
# ---------------------------------------------------------------------------
class PooledRatioForecaster:
    """Single ratio regressor pooled over h in {1, 2} predicting demand / r4."""

    def __init__(
        self,
        random_state: int = RANDOM_STATE,
        *,
        estimator_fn: Callable[[], Any] | None = None,
        feature_columns: Sequence[str] | None = None,
        model_name: str = "Pooled Ratio LinearRegression",
        target_definition: str = "y / r4",
    ) -> None:
        self.random_state = random_state
        self._estimator_fn = estimator_fn
        self.model_: Any = None
        self.feature_columns_: list[str] = list(
            RATIO_FEATURE_COLUMNS if feature_columns is None else feature_columns
        )
        self.model_name_: str = model_name
        self.target_definition_: str = target_definition
        self.trained_rows_: int = 0
        self.trained_from_: str | None = None
        self.trained_to_: str | None = None

    def fit(self, training_table: pd.DataFrame) -> PooledRatioForecaster:
        """Fit ratio estimator on pooled ratio features and target y / r4."""
        if training_table.empty:
            raise ValueError("training_table is empty.")
        X = make_features_ratio(training_table, feature_columns=self.feature_columns_)
        y_ratio = training_table["y"].to_numpy(dtype=float) / training_table["r4"].to_numpy(dtype=float)
        estimator = self._estimator_fn() if self._estimator_fn is not None else LinearRegression()
        self.model_ = estimator.fit(X, y_ratio)
        self.trained_rows_ = len(training_table)
        self.trained_from_ = str(pd.to_datetime(training_table["date"]).min().date())
        self.trained_to_ = str(pd.to_datetime(training_table["date"]).max().date())
        return self

    def _predict_single(
        self,
        weekly_open: pd.DataFrame,
        sku: str,
        origin_date: pd.Timestamp,
        horizon: int,
    ) -> dict[str, Any]:
        """Predict one SKU at one horizon with insufficient-history & zero-history guards."""
        target_week = (origin_date + pd.Timedelta(days=7 * horizon)).strftime("%Y-%m-%d")
        sku_hist = (
            weekly_open[(weekly_open["sku"] == sku) & (weekly_open["date"] <= origin_date)]
            .sort_values("date")
            .reset_index(drop=True)
        )

        # TODO(cold_start): replace INSUFFICIENT_HISTORY with category/peer baseline when < 4 weeks exist.
        if len(sku_hist) < MIN_HISTORY_WEEKS:
            return {
                "sku": sku,
                "target_week": target_week,
                "horizon": int(horizon),
                "forecast_dus": pd.NA,
                "status": "INSUFFICIENT_HISTORY",
            }

        last_4 = sku_hist.iloc[-MIN_HISTORY_WEEKS:]["demand"].to_numpy(dtype=float)
        a3, _, a1, a0 = last_4[0], last_4[1], last_4[2], last_4[3]
        r4 = float(np.mean(last_4))
        if r4 <= ZERO_HISTORY_EPS:
            return {
                "sku": sku,
                "target_week": target_week,
                "horizon": int(horizon),
                "forecast_dus": pd.NA,
                "status": "ZERO_HISTORY",
            }

        target_ts = pd.Timestamp(target_week)
        feat_input = pd.DataFrame(
            [
                {
                    "early_days": count_early_days(target_ts),
                    "a0": float(a0),
                    "a1": float(a1),
                    "a3": float(a3),
                    "r4": r4,
                    "month": int(target_ts.month),
                    "h2": 1 if horizon == 2 else 0,
                }
            ]
        )
        X = make_features_ratio(feat_input, feature_columns=self.feature_columns_)
        pred_ratio = float(self.model_.predict(X)[0])
        forecast_dus = max(0, int(round(pred_ratio * r4)))
        return {
            "sku": sku,
            "target_week": target_week,
            "horizon": int(horizon),
            "forecast_dus": forecast_dus,
            "status": "OK",
        }

    def predict(
        self,
        history: pd.DataFrame,
        sku: str | Sequence[str],
        last_known_week: str | pd.Timestamp,
        horizon: int = 1,
        cover_weeks: int = 1,
        cap_weekly_total: float | None = CAP_WEEKLY_TOTAL,
        scale_to_cap: bool = False,
    ) -> pd.DataFrame:
        """Forecast 1-week, 2-week, or 2-week cover demand for one or more SKUs."""
        if self.model_ is None:
            raise RuntimeError("Model is not fitted. Call fit() or load() first.")
        if horizon not in (1, 2):
            raise ValueError(f"horizon must be 1 or 2, got {horizon!r}.")
        if cover_weeks not in (1, 2):
            raise ValueError(f"cover_weeks must be 1 or 2, got {cover_weeks!r}.")

        origin_date = pd.Timestamp(last_known_week)
        if origin_date.dayofweek != 6:
            raise ValueError(
                f"last_known_week must be a Sunday (W-SUN), got {origin_date.date()} "
                f"({origin_date.day_name()})."
            )

        sku_list = [sku] if isinstance(sku, str) else list(sku)
        if not sku_list:
            raise ValueError("sku must not be empty.")

        weekly_open = _prepare_weekly_history(history)
        horizons = [horizon] if cover_weeks == 1 else [1, 2]

        sku_rows: list[dict[str, Any]] = []
        for s in sku_list:
            for h in horizons:
                sku_rows.append(self._predict_single(weekly_open, s, origin_date, h))
        df_out = pd.DataFrame(sku_rows)

        # Optional weekly total cap guard across requested SKUs (per target week).
        week_cap_status: dict[str, str] = {}
        for wk, grp in df_out.groupby("target_week", sort=False):
            valid_idx = grp.index[grp["forecast_dus"].notna()]
            if len(valid_idx) == 0:
                week_cap_status[wk] = "NO_VALID_FORECASTS"
                continue
            wk_total = int(df_out.loc[valid_idx, "forecast_dus"].sum())
            if cap_weekly_total is not None and wk_total > cap_weekly_total:
                if scale_to_cap:
                    factor = float(cap_weekly_total) / float(wk_total)
                    for idx in valid_idx:
                        scaled = max(0, int(round(float(df_out.at[idx, "forecast_dus"]) * factor)))
                        df_out.at[idx, "forecast_dus"] = scaled
                        df_out.at[idx, "status"] = "SCALED_TO_CAP"
                    week_cap_status[wk] = "SCALED_TO_CAP"
                else:
                    for idx in valid_idx:
                        df_out.at[idx, "status"] = "CAP_EXCEEDED"
                    week_cap_status[wk] = "CAP_EXCEEDED"
            else:
                week_cap_status[wk] = "OK"

        # Add 2-week cover rows per SKU + TOTAL rows.
        final_rows = df_out.to_dict("records")
        if cover_weeks == 2:
            w1 = (origin_date + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
            w2 = (origin_date + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            cover_span = f"{w1}..{w2}"
            for s in sku_list:
                sub = df_out[df_out["sku"] == s]
                r1 = sub[sub["horizon"] == 1].iloc[0]
                r2 = sub[sub["horizon"] == 2].iloc[0]
                if pd.notna(r1["forecast_dus"]) and pd.notna(r2["forecast_dus"]):
                    cov_val: Any = int(r1["forecast_dus"]) + int(r2["forecast_dus"])
                    if "SCALED_TO_CAP" in (r1["status"], r2["status"]):
                        cov_status = "SCALED_TO_CAP"
                    elif "CAP_EXCEEDED" in (r1["status"], r2["status"]):
                        cov_status = "CAP_EXCEEDED"
                    else:
                        cov_status = "OK"
                else:
                    cov_val = pd.NA
                    cov_status = (
                        r1["status"] if pd.isna(r1["forecast_dus"]) else r2["status"]
                    )
                final_rows.append(
                    {
                        "sku": s,
                        "target_week": cover_span,
                        "horizon": "1+2",
                        "forecast_dus": cov_val,
                        "status": cov_status,
                    }
                )

            for h in (1, 2):
                wk = (origin_date + pd.Timedelta(days=7 * h)).strftime("%Y-%m-%d")
                sub = df_out[(df_out["horizon"] == h) & df_out["forecast_dus"].notna()]
                tot_val = int(sub["forecast_dus"].sum()) if not sub.empty else pd.NA
                final_rows.append(
                    {
                        "sku": "TOTAL",
                        "target_week": wk,
                        "horizon": h,
                        "forecast_dus": tot_val,
                        "status": week_cap_status.get(wk, "OK"),
                    }
                )

            all_valid = df_out[df_out["forecast_dus"].notna()]
            cov_tot_val = int(all_valid["forecast_dus"].sum()) if not all_valid.empty else pd.NA
            if all_valid.empty:
                cov_tot_status = "NO_VALID_FORECASTS"
            elif "SCALED_TO_CAP" in week_cap_status.values():
                cov_tot_status = "SCALED_TO_CAP"
            elif "CAP_EXCEEDED" in week_cap_status.values():
                cov_tot_status = "CAP_EXCEEDED"
            else:
                cov_tot_status = "OK"
            final_rows.append(
                {
                    "sku": "TOTAL",
                    "target_week": cover_span,
                    "horizon": "1+2",
                    "forecast_dus": cov_tot_val,
                    "status": cov_tot_status,
                }
            )
        else:
            wk = (origin_date + pd.Timedelta(days=7 * horizon)).strftime("%Y-%m-%d")
            sub = df_out[df_out["forecast_dus"].notna()]
            tot_val = int(sub["forecast_dus"].sum()) if not sub.empty else pd.NA
            final_rows.append(
                {
                    "sku": "TOTAL",
                    "target_week": wk,
                    "horizon": int(horizon),
                    "forecast_dus": tot_val,
                    "status": week_cap_status.get(wk, "OK"),
                }
            )

        result = pd.DataFrame(final_rows, columns=OUTPUT_COLUMNS)
        result["forecast_dus"] = result["forecast_dus"].astype("Int64")
        return result

    def to_artifact(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize model, feature columns, and metadata as a plain dict."""
        if self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        artifact: dict[str, Any] = {
            "model": self.model_,
            "feature_columns": list(self.feature_columns_),
            "model_name": self.model_name_,
            "horizons": [1, 2],
            "target_definition": self.target_definition_,
            "min_history_weeks": MIN_HISTORY_WEEKS,
            "zero_history_eps": ZERO_HISTORY_EPS,
            "cap_weekly_total": CAP_WEEKLY_TOTAL,
            "random_state": self.random_state,
            "trained_rows": self.trained_rows_,
            "trained_from": self.trained_from_,
            "trained_to": self.trained_to_,
            "week_convention": "Monday-Sunday labelled by Sunday (W-SUN)",
            "data_caveat": DATA_CAVEAT,
            "package_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
            },
        }
        if metadata:
            artifact["metadata"] = metadata
        return artifact

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
        """Save model artifact via joblib."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.to_artifact(metadata=metadata), out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> PooledRatioForecaster:
        """Load model artifact saved by save()."""
        artifact = joblib.load(path)
        obj = cls(
            random_state=int(artifact.get("random_state", RANDOM_STATE)),
            feature_columns=list(artifact["feature_columns"]),
            model_name=str(artifact.get("model_name", "Pooled Ratio LinearRegression")),
            target_definition=str(artifact.get("target_definition", "y / r4")),
        )
        obj.model_ = artifact["model"]
        obj.trained_rows_ = int(artifact.get("trained_rows", 0))
        obj.trained_from_ = artifact.get("trained_from")
        obj.trained_to_ = artifact.get("trained_to")
        return obj


def predict(
    history: pd.DataFrame,
    sku: str | Sequence[str],
    last_known_week: str | pd.Timestamp,
    horizon: int = 1,
    cover_weeks: int = 1,
    *,
    model_path: str | Path | None = None,
    forecaster: PooledRatioForecaster | None = None,
    cap_weekly_total: float | None = CAP_WEEKLY_TOTAL,
    scale_to_cap: bool = False,
) -> pd.DataFrame:
    """Top-level Step 5 inference function using a fitted or saved PooledRatioForecaster."""
    if forecaster is None:
        resolved = (
            Path(model_path)
            if model_path is not None
            else Path(__file__).resolve().parents[1] / "models" / "model.joblib"
        )
        forecaster = PooledRatioForecaster.load(resolved)
    return forecaster.predict(
        history=history,
        sku=sku,
        last_known_week=last_known_week,
        horizon=horizon,
        cover_weeks=cover_weeks,
        cap_weekly_total=cap_weekly_total,
        scale_to_cap=scale_to_cap,
    )
