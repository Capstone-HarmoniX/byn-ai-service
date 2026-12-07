"""Pluggable benchmark suite comparing forecasting models across datasets and scenarios.

Run from repo root or train/outputs/:
    python train/outputs/benchmark_models.py
    python train/outputs/benchmark_models.py --dataset benchmark_daily
    python train/outputs/benchmark_models.py --models pooled_ratio naive_r4 --scenarios asli level_lebar

To add a new model for benchmarking, append a ModelSpec entry to MODEL_REGISTRY below.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent
TRAIN_DIR = OUTPUTS_DIR.parent
MODELS_DIR = TRAIN_DIR / "models"
BENCHMARK_DIR = TRAIN_DIR / "datasets" / "benchmark"
TRAIN_TEST_DIR = TRAIN_DIR / "datasets" / "train_test"
BENCHMARK_RESULTS_DIR = TRAIN_DIR / "results" / "benchmark"

if str(OUTPUTS_DIR) not in sys.path:
    sys.path.insert(0, str(OUTPUTS_DIR))

import pooled_forecaster as pf  # noqa: E402

KNOWN_TRAIN_SKUS: set[str] = {
    "JU-021",
    "MI-002",
    "MI-006",
    "MI-008",
    "MI-011",
    "MI-022",
    "MI-023",
    "MI-026",
}

DATASET_CHOICES: tuple[str, ...] = (
    "benchmark_weekly",
    "benchmark_daily",
    "train_test_holdout",
    "custom_weekly",
    "custom_daily",
)

SCALE_BINS = [-np.inf, 60.0, 90.0, 130.0, np.inf]
SCALE_LABELS = ["<60", "60-90", "90-130", ">130"]


# ---------------------------------------------------------------------------
# 1. Pluggable Model Registry
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """Declarative entry registering one forecasting model in the benchmark suite.

    Adapters:
        - "separate_additive": two artifacts {"h1": ..., "h2": ...} using lag/roll4 + m_1..m_12
        - "pooled_ratio": single artifact {"model": ...} predicting y / r4
        - "pooled_additive": single artifact {"model": ...} predicting y directly with h2 flag
        - "naive_r4": rolling-4 mean baseline (roll4 for 1w, roll4_h2 for 2w)
        - "custom": calls custom_predict_fn(df_1w, df_2w) -> (raw_1w, raw_2w)
    """

    name: str
    label: str
    adapter: str
    artifacts: dict[str, Path] = field(default_factory=dict)
    supported_horizons: tuple[int, ...] = (1, 2)
    dataset_type: str | None = None
    custom_predict_fn: Callable[
        [pd.DataFrame, pd.DataFrame], tuple[np.ndarray | None, np.ndarray | None]
    ] | None = None


# Add new candidate models here (~5 lines each):
# Example:
#   ModelSpec(
#       name="xgb_pooled_v2",
#       label="XGBoost Pooled Ratio (v2)",
#       adapter="pooled_ratio",
#       artifacts={"model": MODELS_DIR / "xgb_v2.joblib"},
#   ),
MODEL_REGISTRY: list[ModelSpec] = [
    ModelSpec(
        name="old_separate",
        label="Old Separate Linear (1w + 2w)",
        adapter="separate_additive",
        artifacts={
            "h1": MODELS_DIR / "model_1minggu_linear.joblib",
            "h2": MODELS_DIR / "model_2minggu_linear.joblib",
        },
    ),
    ModelSpec(
        name="pooled_ratio",
        label="New Pooled Ratio Linear (model.joblib)",
        adapter="pooled_ratio",
        artifacts={"model": MODELS_DIR / "model.joblib"},
    ),
    ModelSpec(
        name="naive_r4",
        label="Naive Baseline (roll4)",
        adapter="naive_r4",
    ),
    ModelSpec(
        name="pooled_huber",
        label="Pooled Ratio HuberRegressor",
        adapter="pooled_ratio",
        artifacts={"model": MODELS_DIR / "model_pooled_huber.joblib"},
    ),
    ModelSpec(
        name="pooled_quantile",
        label="Pooled Ratio QuantileRegressor (L1/P50)",
        adapter="pooled_ratio",
        artifacts={"model": MODELS_DIR / "model_pooled_quantile.joblib"},
    ),
    ModelSpec(
        name="pooled_ridge_log",
        label="Pooled Log-Ratio Ridge",
        adapter="pooled_ratio",
        artifacts={"model": MODELS_DIR / "model_pooled_ridge.joblib"},
    ),
    ModelSpec(
        name="pooled_xgb_ratio",
        label="Pooled Ratio Regularized XGBoost",
        adapter="pooled_ratio",
        artifacts={"model": MODELS_DIR / "model_pooled_xgboost.joblib"},
    ),
]


# ---------------------------------------------------------------------------
# 2. Dataset Loader & Schema Normalizer
# ---------------------------------------------------------------------------
@dataclass
class LoadedDataset:
    dataset_type: str
    description: str
    df_1w: pd.DataFrame
    df_2w: pd.DataFrame
    cover_base: pd.DataFrame
    meta_cols: list[str]


def _build_weekly_lags_from_daily(
    daily_df: pd.DataFrame, demand_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate daily data to W-SUN complete weeks and derive 1w/2w lag tables."""
    if demand_col not in daily_df.columns:
        raise ValueError(
            f"Column {demand_col!r} not found in daily CSV. Available: {list(daily_df.columns)}"
        )

    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["demand"] = pd.to_numeric(df[demand_col], errors="coerce")
    df = df[df["demand"].notna()].copy()

    # Keep SKU-level metadata columns when present
    candidate_meta = [c for c in ("kategori", "sumber", "skenario") if c in df.columns]
    sku_meta = (
        df.groupby("sku", as_index=False)[candidate_meta].first() if candidate_meta else None
    )

    weekly = (
        df.groupby(["sku", pd.Grouper(key="date", freq="W-SUN")])
        .agg(demand=("demand", "sum"), n_days=("demand", "size"))
        .reset_index()
    )
    weekly = weekly[weekly["n_days"] == 7].copy()
    weekly["demand"] = weekly["demand"].round().astype(int)
    weekly = weekly.drop(columns="n_days").sort_values(["sku", "date"]).reset_index(drop=True)
    weekly["early_days"] = weekly["date"].map(pf.count_early_days)
    weekly["month"] = weekly["date"].dt.month.astype(int)

    if sku_meta is not None:
        weekly = weekly.merge(sku_meta, on="sku", how="left")

    g = weekly.groupby("sku")["demand"]

    w1 = weekly.copy()
    w1["lag_1"] = g.shift(1)
    w1["lag_2"] = g.shift(2)
    w1["lag_4"] = g.shift(4)
    w1["roll4"] = g.transform(lambda x: x.shift(1).rolling(4).mean())
    w1 = w1.dropna(subset=["lag_1", "lag_2", "lag_4", "roll4"]).reset_index(drop=True)

    w2 = weekly.copy()
    w2["lag_2"] = g.shift(2)
    w2["lag_3"] = g.shift(3)
    w2["lag_5"] = g.shift(5)
    w2["roll4_h2"] = g.transform(lambda x: x.shift(2).rolling(4).mean())
    w2 = w2.dropna(subset=["lag_2", "lag_3", "lag_5", "roll4_h2"]).reset_index(drop=True)

    return w1, w2


def _apply_filters(
    df: pd.DataFrame,
    sumber: str | None,
    scenarios: Sequence[str] | None,
    date_from: str | None,
    date_to: str | None,
) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    if sumber:
        if "sumber" not in out.columns:
            raise ValueError("--sumber filter requested, but column 'sumber' is not in dataset.")
        out = out[out["sumber"] == sumber]
    if scenarios:
        if "skenario" not in out.columns:
            raise ValueError(
                "--scenarios filter requested, but column 'skenario' is not in dataset."
            )
        out = out[out["skenario"].isin(list(scenarios))]
    if date_from:
        out = out[out["date"] >= pd.Timestamp(date_from)]
    if date_to:
        out = out[out["date"] <= pd.Timestamp(date_to)]
    return out.reset_index(drop=True)


def load_dataset(
    dataset_type: str,
    *,
    weekly_1w_path: Path | None = None,
    weekly_2w_path: Path | None = None,
    daily_csv_path: Path | None = None,
    demand_col: str | None = None,
    sumber: str | None = None,
    scenarios: Sequence[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> LoadedDataset:
    """Load and normalize 1-week, 2-week, and 2-week-cover evaluation tables."""
    if dataset_type == "benchmark_weekly":
        p1 = BENCHMARK_DIR / "ae_weekly_1minggu.csv"
        p2 = BENCHMARK_DIR / "ae_weekly_2minggu.csv"
        w1 = pd.read_csv(p1, parse_dates=["date"])
        w2 = pd.read_csv(p2, parse_dates=["date"])
        desc = f"{p1.relative_to(TRAIN_DIR)} & {p2.relative_to(TRAIN_DIR)}"
    elif dataset_type == "benchmark_daily":
        pd_path = BENCHMARK_DIR / "ae_daily.csv"
        col = demand_col or "demand_skala_bryan"
        w1, w2 = _build_weekly_lags_from_daily(pd.read_csv(pd_path), demand_col=col)
        desc = f"{pd_path.relative_to(TRAIN_DIR)} (demand_col={col})"
    elif dataset_type == "train_test_holdout":
        p1 = TRAIN_TEST_DIR / "weekly_1minggu.csv"
        p2 = TRAIN_TEST_DIR / "weekly_2minggu.csv"
        cut = pd.Timestamp(pf.HOLDOUT_CUT_DATE)
        w1 = pd.read_csv(p1, parse_dates=["date"])
        w2 = pd.read_csv(p2, parse_dates=["date"])
        w1 = w1[w1["date"] >= cut].reset_index(drop=True)
        w2 = w2[w2["date"] >= cut].reset_index(drop=True)
        desc = f"{p1.relative_to(TRAIN_DIR)} & {p2.relative_to(TRAIN_DIR)} (>= {pf.HOLDOUT_CUT_DATE})"
    elif dataset_type == "custom_weekly":
        if weekly_1w_path is None or weekly_2w_path is None:
            raise ValueError("custom_weekly requires both --weekly-1w and --weekly-2w.")
        w1 = pd.read_csv(weekly_1w_path, parse_dates=["date"])
        w2 = pd.read_csv(weekly_2w_path, parse_dates=["date"])
        desc = f"{weekly_1w_path} & {weekly_2w_path}"
    elif dataset_type == "custom_daily":
        if daily_csv_path is None:
            raise ValueError("custom_daily requires --daily-csv.")
        col = demand_col or "demand"
        w1, w2 = _build_weekly_lags_from_daily(pd.read_csv(daily_csv_path), demand_col=col)
        desc = f"{daily_csv_path} (demand_col={col})"
    else:
        raise ValueError(f"Unsupported dataset_type {dataset_type!r}.")

    w1 = _apply_filters(w1, sumber, scenarios, date_from, date_to)
    w2 = _apply_filters(w2, sumber, scenarios, date_from, date_to)
    if w1.empty or w2.empty:
        raise ValueError(f"Filtered dataset {dataset_type!r} produced empty rows (1w={len(w1)}, 2w={len(w2)}).")

    meta_cols = [c for c in ("sumber", "skenario", "kategori") if c in w1.columns]

    # Build canonical 2-week cover index pairs on origin_date = w1.date - 7d == w2.date - 14d
    w1_key = w1[["sku", "date", "demand", *meta_cols]].copy()
    w1_key["origin_date"] = w1_key["date"] - pd.Timedelta(days=7)
    w1_key["idx_1"] = w1.index.to_numpy()

    w2_key = w2[["sku", "date", "demand"]].copy()
    w2_key["origin_date"] = w2_key["date"] - pd.Timedelta(days=14)
    w2_key["idx_2"] = w2.index.to_numpy()

    cover_base = w1_key.merge(w2_key, on=["sku", "origin_date"], suffixes=("_1", "_2"), how="inner")
    cover_base["actual_cover"] = cover_base["demand_1"] + cover_base["demand_2"]

    return LoadedDataset(
        dataset_type=dataset_type,
        description=desc,
        df_1w=w1,
        df_2w=w2,
        cover_base=cover_base,
        meta_cols=meta_cols,
    )


# ---------------------------------------------------------------------------
# 3. Feature Mapping, Prediction Adapters & Leakage Checks
# ---------------------------------------------------------------------------
def _month_dummies(months: pd.Series) -> pd.DataFrame:
    dummies = pd.get_dummies(months.astype(int), prefix="m", dtype=float)
    return dummies.reindex(columns=pf.MONTH_COLUMNS, fill_value=0.0).reset_index(drop=True)


def _load_artifacts(spec: ModelSpec) -> tuple[dict[str, Any], float, int]:
    t0 = time.perf_counter()
    loaded = {k: joblib.load(path) for k, path in spec.artifacts.items()}
    load_ms = (time.perf_counter() - t0) * 1000.0
    disk_bytes = sum(Path(path).stat().st_size for path in spec.artifacts.values())
    return loaded, load_ms, disk_bytes


def _check_leakage(spec: ModelSpec, loaded: dict[str, Any], ds: LoadedDataset) -> str:
    if spec.adapter == "naive_r4":
        return "[BASELINE]"
    if not loaded:
        return "[UNKNOWN]"

    test_skus = set(ds.df_1w["sku"].unique()) | set(ds.df_2w["sku"].unique())
    sku_overlap = len(test_skus & KNOWN_TRAIN_SKUS) > 0

    trained_to_dates = [
        pd.Timestamp(art["trained_to"]) for art in loaded.values() if isinstance(art, dict) and art.get("trained_to")
    ]
    if not trained_to_dates:
        return "[UNSEEN SKUs]" if not sku_overlap else "[CHECK METADATA]"

    max_trained_to = max(trained_to_dates)
    min_test_date = min(ds.df_1w["date"].min(), ds.df_2w["date"].min())
    dates_after_train = min_test_date > max_trained_to

    if not sku_overlap and dates_after_train:
        return "[UNSEEN SKUs & DATES]"
    if not sku_overlap:
        return f"[UNSEEN SKUs (overlap dates <= {max_trained_to.date()})]"
    if dates_after_train:
        return "[UNSEEN DATES]"
    return f"[IN-SAMPLE WARNING (SKUs & dates <= {max_trained_to.date()})]"


def _build_pooled_ratio_matrix(
    df: pd.DataFrame, horizon: int, cols: Sequence[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    if horizon == 1:
        r4 = df["roll4"].to_numpy(dtype=float)
        a0, a1, a3 = df["lag_1"], df["lag_2"], df["lag_4"]
    else:
        r4 = df["roll4_h2"].to_numpy(dtype=float)
        a0, a1, a3 = df["lag_2"], df["lag_3"], df["lag_5"]

    if np.any(r4 <= pf.ZERO_HISTORY_EPS):
        raise ValueError(f"Zero/near-zero rolling mean detected in horizon {horizon} dataset.")

    a0_r4 = a0.to_numpy(dtype=float) / r4
    a1_r4 = a1.to_numpy(dtype=float) / r4
    a3_r4 = a3.to_numpy(dtype=float) / r4
    a2_r4 = 4.0 - a0_r4 - a1_r4 - a3_r4

    feat = pd.DataFrame(
        {
            "early_days": df["early_days"].to_numpy(dtype=float),
            "a0_r4": a0_r4,
            "a1_r4": a1_r4,
            "a2_r4": a2_r4,
            "a3_r4": a3_r4,
            "h2": np.full(len(df), 1.0 if horizon == 2 else 0.0, dtype=float),
        }
    )
    feat = pd.concat([feat, _month_dummies(df["month"])], axis=1)
    return feat[list(cols)], r4


def _build_pooled_additive_matrix(
    df: pd.DataFrame, horizon: int, cols: Sequence[str]
) -> pd.DataFrame:
    if horizon == 1:
        a0, a1, a3, r4 = df["lag_1"], df["lag_2"], df["lag_4"], df["roll4"]
    else:
        a0, a1, a3, r4 = df["lag_2"], df["lag_3"], df["lag_5"], df["roll4_h2"]

    feat = pd.DataFrame(
        {
            "early_days": df["early_days"].to_numpy(dtype=float),
            "a0": a0.to_numpy(dtype=float),
            "a1": a1.to_numpy(dtype=float),
            "a3": a3.to_numpy(dtype=float),
            "r4": r4.to_numpy(dtype=float),
            "h2": np.full(len(df), 1.0 if horizon == 2 else 0.0, dtype=float),
        }
    )
    feat = pd.concat([feat, _month_dummies(df["month"])], axis=1)
    return feat[list(cols)]


def _predict_with_spec(
    spec: ModelSpec,
    loaded: dict[str, Any],
    ds: LoadedDataset,
) -> dict[str, Any]:
    """Run batch inference on df_1w and df_2w for a single ModelSpec."""
    raw_1w: np.ndarray | None = None
    raw_2w: np.ndarray | None = None
    infer_1w_ms = 0.0
    infer_2w_ms = 0.0

    months_1w = _month_dummies(ds.df_1w["month"])
    months_2w = _month_dummies(ds.df_2w["month"])

    if spec.adapter == "separate_additive":
        if 1 in spec.supported_horizons:
            art1 = loaded["h1"]
            cols1 = list(art1["x_columns"])
            X1 = pd.concat(
                [ds.df_1w[["early_days", "lag_1", "lag_2", "lag_4", "roll4"]].astype(float).reset_index(drop=True), months_1w],
                axis=1,
            )[cols1]
            t0 = time.perf_counter()
            raw_1w = np.asarray(art1["model"].predict(X1), dtype=float)
            infer_1w_ms = (time.perf_counter() - t0) * 1000.0
        if 2 in spec.supported_horizons:
            art2 = loaded["h2"]
            cols2 = list(art2["x_columns"])
            X2 = pd.concat(
                [ds.df_2w[["early_days", "lag_2", "lag_3", "lag_5", "roll4_h2"]].astype(float).reset_index(drop=True), months_2w],
                axis=1,
            )[cols2]
            t0 = time.perf_counter()
            raw_2w = np.asarray(art2["model"].predict(X2), dtype=float)
            infer_2w_ms = (time.perf_counter() - t0) * 1000.0

    elif spec.adapter == "pooled_ratio":
        art = loaded["model"]
        cols = list(art.get("feature_columns") or art["x_columns"])
        model = art["model"]
        if 1 in spec.supported_horizons:
            X1, r4_1 = _build_pooled_ratio_matrix(ds.df_1w, 1, cols)
            t0 = time.perf_counter()
            raw_1w = np.asarray(model.predict(X1), dtype=float) * r4_1
            infer_1w_ms = (time.perf_counter() - t0) * 1000.0
        if 2 in spec.supported_horizons:
            X2, r4_2 = _build_pooled_ratio_matrix(ds.df_2w, 2, cols)
            t0 = time.perf_counter()
            raw_2w = np.asarray(model.predict(X2), dtype=float) * r4_2
            infer_2w_ms = (time.perf_counter() - t0) * 1000.0

    elif spec.adapter == "pooled_additive":
        art = loaded["model"]
        cols = list(art.get("feature_columns") or art["x_columns"])
        model = art["model"]
        if 1 in spec.supported_horizons:
            X1 = _build_pooled_additive_matrix(ds.df_1w, 1, cols)
            t0 = time.perf_counter()
            raw_1w = np.asarray(model.predict(X1), dtype=float)
            infer_1w_ms = (time.perf_counter() - t0) * 1000.0
        if 2 in spec.supported_horizons:
            X2 = _build_pooled_additive_matrix(ds.df_2w, 2, cols)
            t0 = time.perf_counter()
            raw_2w = np.asarray(model.predict(X2), dtype=float)
            infer_2w_ms = (time.perf_counter() - t0) * 1000.0

    elif spec.adapter == "naive_r4":
        if 1 in spec.supported_horizons:
            t0 = time.perf_counter()
            raw_1w = ds.df_1w["roll4"].to_numpy(dtype=float).copy()
            infer_1w_ms = (time.perf_counter() - t0) * 1000.0
        if 2 in spec.supported_horizons:
            t0 = time.perf_counter()
            raw_2w = ds.df_2w["roll4_h2"].to_numpy(dtype=float).copy()
            infer_2w_ms = (time.perf_counter() - t0) * 1000.0

    elif spec.adapter == "custom":
        if spec.custom_predict_fn is None:
            raise ValueError(f"ModelSpec {spec.name!r} uses 'custom' adapter without custom_predict_fn.")
        t0 = time.perf_counter()
        raw_1w, raw_2w = spec.custom_predict_fn(ds.df_1w, ds.df_2w)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        infer_1w_ms = elapsed_ms / 2.0
        infer_2w_ms = elapsed_ms / 2.0
    else:
        raise ValueError(f"Unknown adapter {spec.adapter!r} in ModelSpec {spec.name!r}.")

    for label, arr in (("1w", raw_1w), ("2w", raw_2w)):
        if arr is not None and np.isnan(arr).any():
            raise ValueError(f"NaN predictions produced by {spec.name} on {label}.")

    scored_1w = np.maximum(0, np.rint(raw_1w)).astype(int) if raw_1w is not None else None
    scored_2w = np.maximum(0, np.rint(raw_2w)).astype(int) if raw_2w is not None else None

    return {
        "raw_1w": raw_1w,
        "raw_2w": raw_2w,
        "scored_1w": scored_1w,
        "scored_2w": scored_2w,
        "infer_1w_ms": infer_1w_ms,
        "infer_2w_ms": infer_2w_ms,
    }


# ---------------------------------------------------------------------------
# 4. Evaluation Checks 1-4
# ---------------------------------------------------------------------------
def _calc_metrics(
    y: np.ndarray,
    scored: np.ndarray,
    dates: pd.Series,
    raw: np.ndarray | None = None,
) -> dict[str, Any]:
    err = scored.astype(float) - y.astype(float)
    abs_err = np.abs(err)
    mae_dus = float(abs_err.mean())
    mae_pct = float(abs_err.sum() / y.sum() * 100.0)
    rmse = float(np.sqrt(np.mean(err**2)))
    bias = float(err.mean())

    tot = pd.DataFrame({"date": dates.to_numpy(), "y": y, "p": scored}).groupby("date", sort=True)[
        ["y", "p"]
    ].sum()
    total_mae_pct = float(np.abs(tot["p"] - tot["y"]).sum() / tot["y"].sum() * 100.0)

    out: dict[str, Any] = {
        "n_rows": int(len(y)),
        "mae_dus": mae_dus,
        "mae_pct": mae_pct,
        "rmse": rmse,
        "bias": bias,
        "total_mae_pct": total_mae_pct,
    }
    if raw is not None:
        out["raw_min"] = float(np.min(raw))
        out["n_neg_raw"] = int(np.sum(raw < 0.0))
    return out


def _evaluate_model_run(spec: ModelSpec, ds: LoadedDataset) -> dict[str, Any]:
    loaded, load_ms, disk_bytes = _load_artifacts(spec)
    leakage_tag = _check_leakage(spec, loaded, ds)
    preds = _predict_with_spec(spec, loaded, ds)

    raw_1w, scored_1w = preds["raw_1w"], preds["scored_1w"]
    raw_2w, scored_2w = preds["raw_2w"], preds["scored_2w"]

    overall_1w = (
        _calc_metrics(ds.df_1w["demand"].to_numpy(), scored_1w, ds.df_1w["date"], raw_1w)
        if scored_1w is not None
        else None
    )
    overall_2w = (
        _calc_metrics(ds.df_2w["demand"].to_numpy(), scored_2w, ds.df_2w["date"], raw_2w)
        if scored_2w is not None
        else None
    )

    overall_cov = None
    cov_df = None
    if scored_1w is not None and scored_2w is not None and not ds.cover_base.empty:
        p1_cov = scored_1w[ds.cover_base["idx_1"].to_numpy()]
        p2_cov = scored_2w[ds.cover_base["idx_2"].to_numpy()]
        raw_cov = raw_1w[ds.cover_base["idx_1"].to_numpy()] + raw_2w[ds.cover_base["idx_2"].to_numpy()]
        cov_pred = p1_cov + p2_cov
        overall_cov = _calc_metrics(
            ds.cover_base["actual_cover"].to_numpy(),
            cov_pred,
            ds.cover_base["origin_date"],
            raw_cov,
        )
        cov_df = ds.cover_base.assign(pred_cover=cov_pred, actual=ds.cover_base["actual_cover"])

    # Breakdown slices (Check 2)
    slice_rows: list[dict[str, Any]] = []
    for col in ds.meta_cols:
        for val, grp1 in ds.df_1w.groupby(col, sort=True):
            row: dict[str, Any] = {"group_col": col, "group_val": val}
            if scored_1w is not None:
                m1 = _calc_metrics(grp1["demand"].to_numpy(), scored_1w[grp1.index], grp1["date"])
                row.update(
                    {
                        "n_1w": m1["n_rows"],
                        "mae_pct_1w": m1["mae_pct"],
                        "bias_1w": m1["bias"],
                    }
                )
            if scored_2w is not None:
                grp2 = ds.df_2w[ds.df_2w[col] == val]
                m2 = _calc_metrics(grp2["demand"].to_numpy(), scored_2w[grp2.index], grp2["date"])
                row.update(
                    {
                        "n_2w": m2["n_rows"],
                        "mae_pct_2w": m2["mae_pct"],
                        "bias_2w": m2["bias"],
                    }
                )
            if cov_df is not None and col in cov_df.columns:
                grpc = cov_df[cov_df[col] == val]
                if not grpc.empty:
                    mc = _calc_metrics(
                        grpc["actual"].to_numpy(), grpc["pred_cover"].to_numpy(), grpc["origin_date"]
                    )
                    row.update(
                        {
                            "n_cov": mc["n_rows"],
                            "mae_pct_cov": mc["mae_pct"],
                            "bias_cov": mc["bias"],
                        }
                    )
            slice_rows.append(row)

    # Demand scale buckets (Check 3)
    scale_rows: list[dict[str, Any]] = []
    if scored_1w is not None:
        b1 = pd.cut(ds.df_1w["roll4"], bins=SCALE_BINS, labels=SCALE_LABELS, right=False)
        for lbl in SCALE_LABELS:
            mask = (b1 == lbl).to_numpy()
            if np.any(mask):
                m = _calc_metrics(ds.df_1w.loc[mask, "demand"].to_numpy(), scored_1w[mask], ds.df_1w.loc[mask, "date"])
                scale_rows.append({"horizon": "1w", "scale_bin": lbl, **m})
    if scored_2w is not None:
        b2 = pd.cut(ds.df_2w["roll4_h2"], bins=SCALE_BINS, labels=SCALE_LABELS, right=False)
        for lbl in SCALE_LABELS:
            mask = (b2 == lbl).to_numpy()
            if np.any(mask):
                m = _calc_metrics(ds.df_2w.loc[mask, "demand"].to_numpy(), scored_2w[mask], ds.df_2w.loc[mask, "date"])
                scale_rows.append({"horizon": "2w", "scale_bin": lbl, **m})

    total_rows = (len(ds.df_1w) if scored_1w is not None else 0) + (len(ds.df_2w) if scored_2w is not None else 0)
    total_infer_ms = preds["infer_1w_ms"] + preds["infer_2w_ms"]
    us_per_row = (total_infer_ms * 1000.0 / total_rows) if total_rows > 0 else 0.0

    return {
        "spec": spec,
        "dataset": ds,
        "leakage_tag": leakage_tag,
        "overall_1w": overall_1w,
        "overall_2w": overall_2w,
        "overall_cov": overall_cov,
        "slices": pd.DataFrame(slice_rows),
        "scales": pd.DataFrame(scale_rows),
        "runtime": {
            "n_files": len(spec.artifacts),
            "disk_bytes": disk_bytes,
            "load_ms": load_ms,
            "infer_1w_ms": preds["infer_1w_ms"],
            "infer_2w_ms": preds["infer_2w_ms"],
            "us_per_row": us_per_row,
        },
    }


def _run_predict_api_smoke_test(
    smoke_spec: ModelSpec | None = None,
) -> tuple[pd.DataFrame, str] | tuple[None, str]:
    """Run end-to-end pooled_forecaster.predict() on 3 unseen SKUs from ae_daily.csv."""
    ae_daily_path = BENCHMARK_DIR / "ae_daily.csv"
    ae_w1_path = BENCHMARK_DIR / "ae_weekly_1minggu.csv"
    if (
        smoke_spec is not None
        and smoke_spec.adapter == "pooled_ratio"
        and "model" in smoke_spec.artifacts
    ):
        model_path = smoke_spec.artifacts["model"]
        model_desc = f"{smoke_spec.name} ({model_path.name})"
    else:
        model_path = MODELS_DIR / "model.joblib"
        model_desc = model_path.name
    if not (ae_daily_path.exists() and ae_w1_path.exists() and model_path.exists()):
        return None, f"Skipped (ae_daily.csv or {model_path.name} not found)."

    daily = pd.read_csv(ae_daily_path)
    w1 = pd.read_csv(ae_w1_path, parse_dates=["date"])
    if "demand_skala_bryan" in daily.columns:
        daily = daily.rename(columns={"demand_skala_bryan": "demand"})

    # Pick 3 representative unseen SKUs active through 2024-12-29
    active_end = set(w1[w1["date"] == pd.Timestamp("2024-12-29")]["sku"].unique())
    active_15 = set(w1[w1["date"] == pd.Timestamp("2024-12-15")]["sku"].unique())
    eligible = active_end & active_15

    asli_sku = sorted(w1[(w1["sumber"] == "asli") & (w1["sku"].isin(eligible))]["sku"].unique())[0]
    bolong_sku = sorted(w1[(w1["skenario"] == "bolong") & (w1["sku"].isin(eligible))]["sku"].unique())[0]
    lebar_sub = w1[(w1["skenario"] == "level_lebar") & (w1["sku"].isin(eligible))]
    lebar_sku = str(lebar_sub.groupby("sku")["demand"].mean().idxmax())

    sample_skus = [asli_sku, bolong_sku, lebar_sku]
    sample_daily = daily[daily["sku"].isin(sample_skus)].copy()
    origin_week = "2024-12-15"
    pred_df = pf.predict(
        sample_daily,
        sample_skus,
        last_known_week=origin_week,
        cover_weeks=2,
        model_path=model_path,
    )

    # Attach actuals from ae_weekly_1minggu.csv for 2024-12-22 (h=1) and 2024-12-29 (h=2)
    actual_lookup = {
        (row.sku, row.date.strftime("%Y-%m-%d")): int(row.demand)
        for row in w1[w1["sku"].isin(sample_skus) & w1["date"].isin([pd.Timestamp("2024-12-22"), pd.Timestamp("2024-12-29")])].itertuples()
    }
    actuals: list[Any] = []
    for row in pred_df.itertuples():
        if row.sku == "TOTAL":
            if row.horizon in (1, 2):
                actuals.append(sum(actual_lookup[(s, row.target_week)] for s in sample_skus))
            else:
                actuals.append(
                    sum(actual_lookup[(s, d)] for s in sample_skus for d in ("2024-12-22", "2024-12-29"))
                )
        elif row.horizon in (1, 2):
            actuals.append(actual_lookup.get((row.sku, row.target_week), pd.NA))
        else:
            actuals.append(
                actual_lookup[(row.sku, "2024-12-22")] + actual_lookup[(row.sku, "2024-12-29")]
            )

    pred_df["actual_dus"] = pd.Series(actuals, dtype="Int64")
    pred_df["abs_err"] = (pred_df["forecast_dus"] - pred_df["actual_dus"]).abs()
    note = (
        f"Model `{model_desc}` on sample SKUs from ae_daily.csv (`last_known_week={origin_week}`): "
        f"`{asli_sku}` (asli), `{bolong_sku}` (bolong/gap weeks), `{lebar_sku}` (high-volume level_lebar)."
    )
    return pred_df, note


# ---------------------------------------------------------------------------
# 5. Formatting & Markdown Report Builder
# ---------------------------------------------------------------------------
def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _format_overall_table(results: list[dict[str, Any]], key: str) -> pd.DataFrame:
    base_mae_pct = next(
        (
            r[key]["mae_pct"]
            for r in results
            if r["spec"].name == "pooled_ratio" and r[key] is not None
        ),
        None,
    )
    rows = []
    for r in results:
        m = r[key]
        if m is None:
            continue
        entry: dict[str, Any] = {
            "Model": r["spec"].label,
            "Rows": m["n_rows"],
            "MAE (dus)": f"{m['mae_dus']:.2f}",
            "MAE%": f"{m['mae_pct']:.2f}%",
        }
        if base_mae_pct is not None:
            entry["Delta vs pooled_ratio"] = (
                "baseline"
                if r["spec"].name == "pooled_ratio"
                else f"{m['mae_pct'] - base_mae_pct:+.2f} pp"
            )
        entry.update(
            {
                "RMSE": f"{m['rmse']:.2f}",
                "Bias (dus)": f"{m['bias']:+.2f}",
                "Weekly-Total MAE%": f"{m['total_mae_pct']:.2f}%",
                "Raw Min": f"{m['raw_min']:.1f}",
                "Raw < 0": m["n_neg_raw"],
            }
        )
        rows.append(entry)
    return pd.DataFrame(rows)


def _format_slice_table(results: list[dict[str, Any]], group_col: str) -> pd.DataFrame | None:
    frames = []
    for r in results:
        sdf = r["slices"]
        if sdf.empty:
            continue
        sub = sdf[sdf["group_col"] == group_col].copy()
        if sub.empty:
            continue
        sub["model"] = r["spec"].name
        frames.append(sub)
    if not frames:
        return None
    comb = pd.concat(frames, ignore_index=True)

    rows = []
    for val, grp in comb.groupby("group_val", sort=True):
        entry: dict[str, Any] = {group_col: val}
        n_1w = grp["n_1w"].dropna().iloc[0] if "n_1w" in grp and grp["n_1w"].notna().any() else "-"
        entry["1w Rows"] = int(n_1w) if n_1w != "-" else "-"
        for r in results:
            mname = r["spec"].name
            sub = grp[grp["model"] == mname]
            if sub.empty:
                continue
            s = sub.iloc[0]
            if "mae_pct_1w" in s and pd.notna(s["mae_pct_1w"]):
                entry[f"{mname} 1w%"] = f"{s['mae_pct_1w']:.2f}%"
            if "mae_pct_2w" in s and pd.notna(s["mae_pct_2w"]):
                entry[f"{mname} 2w%"] = f"{s['mae_pct_2w']:.2f}%"
            if "mae_pct_cov" in s and pd.notna(s["mae_pct_cov"]):
                entry[f"{mname} cov%"] = f"{s['mae_pct_cov']:.2f}%"
        rows.append(entry)
    return pd.DataFrame(rows)


def _format_scale_table(results: list[dict[str, Any]], horizon: str) -> pd.DataFrame | None:
    frames = []
    for r in results:
        sc = r["scales"]
        if sc.empty:
            continue
        sub = sc[sc["horizon"] == horizon].copy()
        if sub.empty:
            continue
        sub["model"] = r["spec"].name
        frames.append(sub)
    if not frames:
        return None
    comb = pd.concat(frames, ignore_index=True)

    rows = []
    for lbl in SCALE_LABELS:
        grp = comb[comb["scale_bin"] == lbl]
        if grp.empty:
            continue
        entry: dict[str, Any] = {
            f"roll4 bin ({horizon})": lbl,
            "Rows": int(grp["n_rows"].iloc[0]),
        }
        for r in results:
            mname = r["spec"].name
            sub = grp[grp["model"] == mname]
            if sub.empty:
                continue
            s = sub.iloc[0]
            entry[f"{mname} MAE%"] = f"{s['mae_pct']:.2f}%"
            entry[f"{mname} Bias"] = f"{s['bias']:+.2f}"
        rows.append(entry)
    return pd.DataFrame(rows)


def _format_runtime_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        rt = r["runtime"]
        rows.append(
            {
                "Model": r["spec"].label,
                "Artifacts": rt["n_files"],
                "Disk Size (bytes)": rt["disk_bytes"],
                "Load (ms)": f"{rt['load_ms']:.2f}",
                "1w Infer (ms)": f"{rt['infer_1w_ms']:.2f}",
                "2w Infer (ms)": f"{rt['infer_2w_ms']:.2f}",
                "Per-Row (us)": f"{rt['us_per_row']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def build_markdown_report(
    run_ts: datetime,
    args: argparse.Namespace,
    results: list[dict[str, Any]],
    smoke_df: pd.DataFrame | None,
    smoke_note: str,
) -> str:
    """Render full benchmark results into Markdown."""
    lines: list[str] = [
        f"# Model Benchmark Report — {run_ts.strftime('%Y-%m-%d')}",
        "",
        f"- **Generated:** `{run_ts.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Default Dataset Option:** `{args.dataset}`",
        f"- **Active Filters:** `sumber={args.sumber or 'all'}`, `scenarios={args.scenarios or 'all'}`, `date_from={args.date_from or 'min'}`, `date_to={args.date_to or 'max'}`",
        "- **Scoring Parity:** All models scored on the identical rows using `max(0, round(pred))` integer dus.",
        "",
        "## Registered Models & Data Leakage Status",
        "",
    ]

    reg_rows = []
    for r in results:
        ds = r["dataset"]
        reg_rows.append(
            {
                "Key": r["spec"].name,
                "Model": r["spec"].label,
                "Adapter": r["spec"].adapter,
                "Dataset": f"{ds.dataset_type} ({ds.description})",
                "1w / 2w / Cover Rows": f"{len(ds.df_1w)} / {len(ds.df_2w)} / {len(ds.cover_base)}",
                "SKUs": ds.df_1w["sku"].nunique(),
                "Date Span": f"{ds.df_1w['date'].min().date()} to {ds.df_1w['date'].max().date()}",
                "Leakage Check": r["leakage_tag"],
            }
        )
    lines.append(_df_to_markdown(pd.DataFrame(reg_rows)))
    lines.append("")

    # Check 1
    lines.extend(["## Check 1 — Overall Accuracy Comparison", ""])
    for title, key in (
        ("### 1-Week Horizon", "overall_1w"),
        ("### 2-Week Horizon", "overall_2w"),
        ("### 2-Week Cover (`h=1 + h=2` per origin)", "overall_cov"),
    ):
        tbl = _format_overall_table(results, key)
        if not tbl.empty:
            lines.extend([title, "", _df_to_markdown(tbl), ""])

    # Check 2
    meta_cols_present = []
    for r in results:
        for col in r["dataset"].meta_cols:
            if col not in meta_cols_present:
                meta_cols_present.append(col)
    if meta_cols_present:
        lines.extend(["## Check 2 — Breakdown by Source, Scenario, and Category", ""])
        for col in meta_cols_present:
            tbl = _format_slice_table(results, col)
            if tbl is not None and not tbl.empty:
                lines.extend([f"### By `{col}`", "", _df_to_markdown(tbl), ""])

    # Check 3
    lines.extend(["## Check 3 — Breakdown by Demand Scale (`roll4` buckets)", ""])
    for horizon in ("1w", "2w"):
        tbl = _format_scale_table(results, horizon)
        if tbl is not None and not tbl.empty:
            lines.extend([f"### Scale Buckets ({horizon})", "", _df_to_markdown(tbl), ""])

    # Check 4
    lines.extend(
        [
            "## Check 4 — Runtime, Artifact Footprint & `predict()` Smoke Test",
            "",
            _df_to_markdown(_format_runtime_table(results)),
            "",
            "### End-to-End `pooled_forecaster.predict()` Smoke Test (`ae_daily.csv`)",
            "",
            smoke_note,
            "",
        ]
    )
    if smoke_df is not None:
        lines.extend([_df_to_markdown(smoke_df), ""])

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark saved demand-forecasting models across pluggable datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=DATASET_CHOICES,
        default="benchmark_weekly",
        help="Testing dataset preset (default: benchmark_weekly).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Subset of MODEL_REGISTRY keys to evaluate, or 'all' (default).",
    )
    parser.add_argument("--sumber", choices=("asli", "sintetis"), default=None)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--date-from", default=None)
    parser.add_argument("--date-to", default=None)
    parser.add_argument("--weekly-1w", type=Path, default=None, help="Path for custom_weekly 1w CSV.")
    parser.add_argument("--weekly-2w", type=Path, default=None, help="Path for custom_weekly 2w CSV.")
    parser.add_argument("--daily-csv", type=Path, default=None, help="Path for custom_daily CSV.")
    parser.add_argument("--demand-col", default=None, help="Demand column name for daily CSVs.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom markdown output path (default: train/results/benchmark/BENCHMARK_RESULTS_<YYYY-MM-DD>.md).",
    )
    parser.add_argument(
        "--smoke-model",
        default="pooled_ratio",
        help="MODEL_REGISTRY key (pooled_ratio adapter) used for the end-to-end predict() smoke test.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print benchmark results to stdout without writing the Markdown file.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_ts = datetime.now()

    registry_map = {m.name: m for m in MODEL_REGISTRY}
    if args.models == ["all"]:
        selected_specs = list(MODEL_REGISTRY)
    else:
        missing = [m for m in args.models if m not in registry_map]
        if missing:
            raise ValueError(f"Unknown model key(s) {missing}; available: {list(registry_map)}")
        selected_specs = [registry_map[m] for m in args.models]

    if args.smoke_model not in registry_map:
        raise ValueError(
            f"Unknown --smoke-model {args.smoke_model!r}; available: {list(registry_map)}"
        )
    smoke_spec = registry_map[args.smoke_model]
    if smoke_spec.adapter != "pooled_ratio":
        raise ValueError(
            f"--smoke-model {args.smoke_model!r} must use 'pooled_ratio' adapter, got {smoke_spec.adapter!r}."
        )

    dataset_cache: dict[str, LoadedDataset] = {}
    results: list[dict[str, Any]] = []
    for spec in selected_specs:
        ds_type = spec.dataset_type or args.dataset
        if ds_type not in dataset_cache:
            dataset_cache[ds_type] = load_dataset(
                ds_type,
                weekly_1w_path=args.weekly_1w,
                weekly_2w_path=args.weekly_2w,
                daily_csv_path=args.daily_csv,
                demand_col=args.demand_col,
                sumber=args.sumber,
                scenarios=args.scenarios,
                date_from=args.date_from,
                date_to=args.date_to,
            )
        results.append(_evaluate_model_run(spec, dataset_cache[ds_type]))

    smoke_df, smoke_note = _run_predict_api_smoke_test(smoke_spec)

    # Terminal summary output
    print(f"=== Benchmark Run ({run_ts.strftime('%Y-%m-%d %H:%M:%S')}) | dataset={args.dataset} ===")
    for r in results:
        print(f"  - {r['spec'].name:14s}: {r['leakage_tag']} | rows(1w/2w/cov)={len(r['dataset'].df_1w)}/{len(r['dataset'].df_2w)}/{len(r['dataset'].cover_base)}")
    print("\n--- Check 1: 1-Week Horizon ---")
    print(_format_overall_table(results, "overall_1w").to_string(index=False))
    print("\n--- Check 1: 2-Week Horizon ---")
    print(_format_overall_table(results, "overall_2w").to_string(index=False))
    cov_tbl = _format_overall_table(results, "overall_cov")
    if not cov_tbl.empty:
        print("\n--- Check 1: 2-Week Cover ---")
        print(cov_tbl.to_string(index=False))

    for col in ("sumber", "skenario"):
        stbl = _format_slice_table(results, col)
        if stbl is not None and not stbl.empty:
            print(f"\n--- Check 2: By {col} ---")
            print(stbl.to_string(index=False))

    sc1 = _format_scale_table(results, "1w")
    if sc1 is not None:
        print("\n--- Check 3: Scale Buckets (1w) ---")
        print(sc1.to_string(index=False))

    print("\n--- Check 4: Runtime & Footprint ---")
    print(_format_runtime_table(results).to_string(index=False))
    if smoke_df is not None:
        print(f"\n--- Check 4: predict() Smoke Test ({smoke_note}) ---")
        print(smoke_df.to_string(index=False))

    if not args.no_write:
        out_path = args.output or (
            BENCHMARK_RESULTS_DIR / f"BENCHMARK_RESULTS_{run_ts.strftime('%Y-%m-%d')}.md"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        md_text = build_markdown_report(run_ts, args, results, smoke_df, smoke_note)
        out_path.write_text(md_text, encoding="utf-8")
        print(f"\nSaved Markdown report: {out_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
