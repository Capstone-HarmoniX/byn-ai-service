"""Deterministic restock recommendation calculations from forecast outputs.

Aligns with BYN's 2-week hold-or-top-up policy: compare current on-hand stock
against expected 2-week demand (``horizon="1+2"``) without relying on a static
``min_stock`` floor by default — hold shipment (``HOLD``) when stock covers 2
weeks, top up just enough (``REORDER`` / ``STOCKOUT_RISK``) when short.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

RESTOCK_COLUMNS: list[str] = [
    "sku",
    "target_week",
    "horizon",
    "forecast_dus",
    "forecast_status",
    "stock_dus",
    "buffer_dus",
    "restock_dus",
    "projected_ending_stock_dus",
    "days_of_cover",
    "restock_status",
]

VALID_BUFFER_POLICIES: tuple[str, ...] = ("none", "min_stock", "calibrated", "max")

_REQUIRED_FORECAST_COLUMNS: frozenset[str] = frozenset(
    {"sku", "target_week", "horizon", "forecast_dus", "status"}
)
_COMPUTABLE_STATUSES: frozenset[str] = frozenset({"STOCKOUT_RISK", "REORDER", "HOLD"})


def _is_missing(value: Any) -> bool:
    """Return True for scalar NA/None/NaN/NaT values without array ambiguity."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, (np.datetime64, np.timedelta64, pd.Timestamp, pd.Timedelta)):
        return bool(pd.isna(value))
    return False


def _validate_non_negative_int(value: Any, field_name: str) -> int:
    """Validate and convert an integer-valued non-negative quantity.

    Rejects booleans, fractional floats, NaN/Inf, strings, and negative values.
    Accepts ``int``, ``np.integer``, and finite whole-number floats produced when
    pandas upcasts nullable integer columns containing ``NaN`` to ``float64``.
    """
    if not isinstance(value, (bool, np.bool_)):
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            if iv < 0:
                raise ValueError(f"{field_name} must be >= 0, got {value!r}.")
            return iv
        if isinstance(value, (float, np.floating)):
            fv = float(value)
            if not math.isfinite(fv) or not fv.is_integer():
                raise ValueError(
                    f"{field_name} must be a finite whole integer, got {value!r}."
                )
            iv = int(fv)
            if iv < 0:
                raise ValueError(f"{field_name} must be >= 0, got {value!r}.")
            return iv
    raise ValueError(
        f"{field_name} must be a non-negative integer, got {type(value).__name__} ({value!r})."
    )


def _validate_sku(value: Any, field_name: str = "sku") -> str:
    """Validate that a SKU identifier is a non-null, non-blank string."""
    if _is_missing(value) or not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


def _normalize_target_horizon(target_horizon: Any) -> Literal["1+2", 1, "auto"]:
    """Validate and normalize target_horizon without treating bool True as 1."""
    if not isinstance(target_horizon, (bool, np.bool_)):
        if target_horizon == "1+2":
            return "1+2"
        if target_horizon == "auto":
            return "auto"
        if isinstance(target_horizon, (int, np.integer)) and int(target_horizon) == 1:
            return 1
    raise ValueError(
        f"target_horizon must be '1+2', 1, or 'auto', got {target_horizon!r}."
    )


def _validate_parameters(
    buffer_policy: Any,
    safety_pct: Any,
    target_horizon: Any,
) -> tuple[str, float, Literal["1+2", 1, "auto"]]:
    """Validate public configuration parameters for ``compute_restock``."""
    if not isinstance(buffer_policy, str) or buffer_policy not in VALID_BUFFER_POLICIES:
        raise ValueError(
            f"buffer_policy must be one of {VALID_BUFFER_POLICIES}, got {buffer_policy!r}."
        )

    is_numeric_safety = not isinstance(safety_pct, (bool, np.bool_)) and isinstance(
        safety_pct, (int, float, np.integer, np.floating)
    )
    safety_float = float(safety_pct) if is_numeric_safety else math.nan
    if not math.isfinite(safety_float) or safety_float < 0.0:
        raise ValueError(f"safety_pct must be finite and >= 0.0, got {safety_pct!r}.")

    return buffer_policy, safety_float, _normalize_target_horizon(target_horizon)


def _resolve_stock_keys(keys: Iterable[Any]) -> tuple[str, str, str | None]:
    """Resolve snake_case or camelCase stock keys and reject ambiguous aliases."""
    key_set = set(keys)

    has_sku = "sku" in key_set
    has_product_id = "productId" in key_set
    if has_sku and has_product_id:
        raise ValueError("Stock input must not contain both 'sku' and 'productId'.")
    if not has_sku and not has_product_id:
        raise ValueError("Stock input must contain either 'sku' or 'productId'.")
    sku_key = "sku" if has_sku else "productId"

    has_stock_snake = "stock_dus" in key_set
    has_stock_camel = "stockDus" in key_set
    if has_stock_snake and has_stock_camel:
        raise ValueError(
            "Stock input must not contain both 'stock_dus' and 'stockDus'."
        )
    if not has_stock_snake and not has_stock_camel:
        raise ValueError("Stock input must contain either 'stock_dus' or 'stockDus'.")
    stock_key = "stock_dus" if has_stock_snake else "stockDus"

    has_min_snake = "min_stock_dus" in key_set
    has_min_camel = "minStockDus" in key_set
    if has_min_snake and has_min_camel:
        raise ValueError(
            "Stock input must not contain both 'min_stock_dus' and 'minStockDus'."
        )
    min_key = (
        "min_stock_dus" if has_min_snake else ("minStockDus" if has_min_camel else None)
    )
    return sku_key, stock_key, min_key


def _normalize_stock(
    stock: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, int],
) -> dict[str, tuple[int | None, int]]:
    """Normalize supported stock shapes to ``{sku: (stock_dus_or_None, min_stock_dus)}``."""
    if isinstance(stock, pd.DataFrame):
        if stock.columns.has_duplicates:
            raise ValueError("Stock DataFrame must not have duplicate column names.")
        if stock.empty and len(stock.columns) == 0:
            return {}
        sku_col, stock_col, min_col = _resolve_stock_keys(stock.columns)
        if stock.empty:
            return {}

        sku_vals = stock[sku_col].tolist()
        stock_vals = stock[stock_col].tolist()
        min_vals = (
            stock[min_col].tolist() if min_col is not None else [0] * len(sku_vals)
        )

        normalized: dict[str, tuple[int | None, int]] = {}
        for raw_sku, raw_stock, raw_min in zip(sku_vals, stock_vals, min_vals):
            sku = _validate_sku(raw_sku, sku_col)
            if sku in normalized:
                raise ValueError(f"Duplicate SKU in stock input: {sku!r}.")
            stock_dus = (
                None
                if _is_missing(raw_stock)
                else _validate_non_negative_int(raw_stock, stock_col)
            )
            min_stock_dus = (
                0
                if min_col is None or _is_missing(raw_min)
                else _validate_non_negative_int(raw_min, min_col)
            )
            normalized[sku] = (stock_dus, min_stock_dus)
        return normalized

    # Check Mapping before Sequence so dict-like inputs don't fall through.
    if isinstance(stock, Mapping):
        normalized = {}
        for raw_sku, raw_stock in stock.items():
            sku = _validate_sku(raw_sku, "stock sku")
            if sku in normalized:
                raise ValueError(f"Duplicate SKU in stock input: {sku!r}.")
            if _is_missing(raw_stock):
                stock_dus = None
            else:
                stock_dus = _validate_non_negative_int(raw_stock, "stock_dus")
            normalized[sku] = (stock_dus, 0)
        return normalized

    if isinstance(stock, Sequence) and not isinstance(stock, (str, bytes, bytearray)):
        normalized = {}
        for idx, item in enumerate(stock):
            item_keys = item.keys() if isinstance(item, Mapping) else None
            if item_keys is None:
                raise ValueError(
                    f"Stock item at index {idx} must be a mapping, "
                    f"got {type(item).__name__}."
                )
            sku_key, stock_key, min_key = _resolve_stock_keys(item_keys)
            sku = _validate_sku(item[sku_key], sku_key)
            if sku in normalized:
                raise ValueError(f"Duplicate SKU in stock input: {sku!r}.")
            raw_stock = item[stock_key]
            stock_dus = (
                None
                if _is_missing(raw_stock)
                else _validate_non_negative_int(raw_stock, stock_key)
            )
            if min_key is None or _is_missing(item[min_key]):
                min_stock_dus = 0
            else:
                min_stock_dus = _validate_non_negative_int(item[min_key], min_key)
            normalized[sku] = (stock_dus, min_stock_dus)
        return normalized

    raise ValueError(f"Unsupported stock input type: {type(stock).__name__}.")


def _normalize_horizon(value: Any) -> int | str | None:
    """Normalize forecast horizon values across ints, np.integers, and '1+2'."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        return iv if iv in (1, 2) else None
    if isinstance(value, str) and value == "1+2":
        return "1+2"
    return None


def _select_forecast_rows(
    forecast_df: pd.DataFrame,
    target_horizon: Literal["1+2", 1, "auto"],
) -> tuple[pd.DataFrame, int | str, int, str | None, dict[str, int | None]]:
    """Select non-TOTAL SKU rows, TOTAL status, and Week-1 baselines for 2w cover."""
    if not isinstance(forecast_df, pd.DataFrame) or forecast_df.columns.has_duplicates:
        raise ValueError(
            "forecast_df must be a pandas DataFrame with unique column names."
        )
    missing_cols = sorted(_REQUIRED_FORECAST_COLUMNS - set(forecast_df.columns))
    if missing_cols:
        raise ValueError(f"forecast_df is missing required columns: {missing_cols}.")

    clean_skus = [_validate_sku(s, "forecast sku") for s in forecast_df["sku"].tolist()]
    norm_horizons = [_normalize_horizon(h) for h in forecast_df["horizon"].tolist()]
    is_total = [sku == "TOTAL" for sku in clean_skus]

    non_total_indices = [idx for idx, tot in enumerate(is_total) if not tot]
    available_horizons = {
        norm_horizons[idx]
        for idx in non_total_indices
        if norm_horizons[idx] is not None
    }

    if target_horizon == "auto":
        if "1+2" in available_horizons:
            selected_horizon: int | str = "1+2"
            cover_days = 14
        elif 1 in available_horizons:
            selected_horizon = 1
            cover_days = 7
        elif 2 in available_horizons:
            raise ValueError(
                "Standalone horizon=2 (Week +2 without Week +1) is invalid for on-hand "
                "stock subtraction; pass horizon=1 or cover_weeks=2."
            )
        else:
            raise ValueError("No selectable forecast rows found in forecast_df.")
    else:
        selected_horizon = target_horizon
        cover_days = 7 if selected_horizon == 1 else 14

    selected_indices = [
        idx for idx in non_total_indices if norm_horizons[idx] == selected_horizon
    ]
    if not selected_indices:
        if selected_horizon == "1+2":
            raise ValueError(
                "No selectable non-TOTAL forecast rows for target_horizon='1+2'. "
                "Pass a cover_weeks=2 forecast or explicitly set target_horizon=1."
            )
        raise ValueError(
            f"No selectable non-TOTAL forecast rows for target_horizon={selected_horizon!r}."
        )

    seen_skus: set[str] = set()
    for idx in selected_indices:
        sku = clean_skus[idx]
        if sku in seen_skus:
            raise ValueError(
                f"Duplicate SKU {sku!r} in selected forecast rows for horizon={selected_horizon!r}."
            )
        seen_skus.add(sku)

    raw_weeks = forecast_df["target_week"].tolist()
    unique_weeks: set[str] = set()
    clean_weeks: list[str] = []
    for idx in selected_indices:
        raw_week = raw_weeks[idx]
        if _is_missing(raw_week):
            raise ValueError(
                f"target_week must not be missing for SKU {clean_skus[idx]!r}."
            )
        week_str = str(raw_week).strip()
        if not week_str:
            raise ValueError(
                f"target_week must not be blank for SKU {clean_skus[idx]!r}."
            )
        unique_weeks.add(week_str)
        clean_weeks.append(week_str)
    if len(unique_weeks) > 1:
        raise ValueError(
            "Selected forecast rows must share a single target_week, "
            f"got {sorted(unique_weeks)}."
        )

    selected_df = forecast_df.iloc[selected_indices].copy()
    selected_df["sku"] = [clean_skus[idx] for idx in selected_indices]
    selected_df["target_week"] = clean_weeks

    upstream_total_status: str | None = None
    statuses = forecast_df["status"].tolist()
    for idx, tot in enumerate(is_total):
        if (
            tot
            and norm_horizons[idx] == selected_horizon
            and not _is_missing(statuses[idx])
        ):
            upstream_total_status = str(statuses[idx])
            break

    week1_forecasts: dict[str, int | None] = {}
    if selected_horizon == "1+2":
        raw_forecasts = forecast_df["forecast_dus"].tolist()
        for idx in non_total_indices:
            if norm_horizons[idx] != 1:
                continue
            sku = clean_skus[idx]
            if sku in week1_forecasts:
                raise ValueError(
                    f"Duplicate SKU {sku!r} in horizon=1 rows while evaluating "
                    "target_horizon='1+2'."
                )
            raw_val = raw_forecasts[idx]
            week1_forecasts[sku] = (
                None
                if _is_missing(raw_val)
                else _validate_non_negative_int(raw_val, "forecast_dus")
            )

    return (
        selected_df,
        selected_horizon,
        cover_days,
        upstream_total_status,
        week1_forecasts,
    )


def _compute_buffer(
    forecast_dus: int,
    min_stock_dus: int,
    buffer_policy: str,
    safety_pct: float,
) -> int:
    """Compute policy buffer in dus, avoiding IEEE-754 ceil drift on products."""
    if buffer_policy == "min_stock":
        return min_stock_dus
    if buffer_policy == "none":
        return 0
    calibrated = (
        0 if forecast_dus == 0 else math.ceil(round(safety_pct * forecast_dus, 9))
    )
    if buffer_policy == "calibrated":
        return calibrated
    return max(min_stock_dus, calibrated)


def _derive_total_forecast_status(statuses: Iterable[str]) -> str:
    """Derive TOTAL forecast_status when no matching upstream TOTAL row exists."""
    status_set = set(statuses)
    for candidate in ("SCALED_TO_CAP", "CAP_EXCEEDED", "OK"):
        if candidate in status_set:
            return candidate
    return "NO_VALID_FORECASTS"


def _build_sku_row(
    sku: str,
    raw_target_week: Any,
    raw_forecast_dus: Any,
    raw_status: Any,
    stock_map: dict[str, tuple[int | None, int]],
    selected_horizon: int | str,
    cover_days: int,
    buffer_policy: str,
    safety_pct: float,
    week1_forecast_dus: int | None = None,
) -> dict[str, Any]:
    """Build one per-SKU restock output record."""
    if _is_missing(raw_target_week):
        raise ValueError(f"target_week must not be missing for SKU {sku!r}.")
    if _is_missing(raw_status):
        raise ValueError(f"status must not be missing for SKU {sku!r}.")

    target_week = str(raw_target_week)
    forecast_status = str(raw_status)
    has_forecast = not _is_missing(raw_forecast_dus)
    stock_entry = stock_map.get(sku)
    stock_dus = stock_entry[0] if stock_entry is not None else None
    min_stock_dus = stock_entry[1] if stock_entry is not None else 0

    if not has_forecast:
        return {
            "sku": sku,
            "target_week": target_week,
            "horizon": selected_horizon,
            "forecast_dus": pd.NA,
            "forecast_status": forecast_status,
            "stock_dus": stock_dus if stock_dus is not None else pd.NA,
            "buffer_dus": pd.NA,
            "restock_dus": pd.NA,
            "projected_ending_stock_dus": pd.NA,
            "days_of_cover": pd.NA,
            "restock_status": "NO_FORECAST",
        }

    forecast_dus = _validate_non_negative_int(raw_forecast_dus, "forecast_dus")
    if (
        selected_horizon == "1+2"
        and week1_forecast_dus is not None
        and week1_forecast_dus > forecast_dus
    ):
        raise ValueError(
            f"horizon=1 forecast ({week1_forecast_dus}) exceeds horizon='1+2' "
            f"forecast ({forecast_dus}) for SKU {sku!r}."
        )

    if stock_dus is None:
        return {
            "sku": sku,
            "target_week": target_week,
            "horizon": selected_horizon,
            "forecast_dus": forecast_dus,
            "forecast_status": forecast_status,
            "stock_dus": pd.NA,
            "buffer_dus": pd.NA,
            "restock_dus": pd.NA,
            "projected_ending_stock_dus": pd.NA,
            "days_of_cover": pd.NA,
            "restock_status": "MISSING_STOCK",
        }
    buffer_dus = _compute_buffer(forecast_dus, min_stock_dus, buffer_policy, safety_pct)
    restock_dus = max(0, forecast_dus + buffer_dus - stock_dus)
    ending_stock = stock_dus - forecast_dus
    days_of_cover: float | Any = (
        round(stock_dus * cover_days / forecast_dus, 1) if forecast_dus > 0 else pd.NA
    )
    if selected_horizon == 1:
        below_week1 = stock_dus < forecast_dus
    elif week1_forecast_dus is not None:
        below_week1 = stock_dus < week1_forecast_dus
    else:
        # Without companion horizon=1 rows, flag STOCKOUT_RISK only under <7 days (<50% of 2w demand).
        below_week1 = stock_dus * 2 < forecast_dus

    if below_week1:
        restock_status = "STOCKOUT_RISK"
    elif ending_stock < buffer_dus:
        restock_status = "REORDER"
    else:
        restock_status = "HOLD"

    return {
        "sku": sku,
        "target_week": target_week,
        "horizon": selected_horizon,
        "forecast_dus": forecast_dus,
        "forecast_status": forecast_status,
        "stock_dus": stock_dus,
        "buffer_dus": buffer_dus,
        "restock_dus": restock_dus,
        "projected_ending_stock_dus": ending_stock,
        "days_of_cover": days_of_cover,
        "restock_status": restock_status,
    }


def _build_total_row(
    sku_rows: list[dict[str, Any]],
    target_week: str,
    selected_horizon: int | str,
    upstream_total_status: str | None,
) -> dict[str, Any]:
    """Build the TOTAL summary row strictly summing computable per-SKU rows."""
    computable = [
        row for row in sku_rows if row["restock_status"] in _COMPUTABLE_STATUSES
    ]
    forecast_status = (
        upstream_total_status
        if upstream_total_status is not None
        else _derive_total_forecast_status(row["forecast_status"] for row in sku_rows)
    )

    if not computable:
        return {
            "sku": "TOTAL",
            "target_week": target_week,
            "horizon": selected_horizon,
            "forecast_dus": pd.NA,
            "forecast_status": forecast_status,
            "stock_dus": pd.NA,
            "buffer_dus": pd.NA,
            "restock_dus": pd.NA,
            "projected_ending_stock_dus": pd.NA,
            "days_of_cover": pd.NA,
            "restock_status": "NO_COMPUTABLE_SKUS",
        }

    return {
        "sku": "TOTAL",
        "target_week": target_week,
        "horizon": selected_horizon,
        "forecast_dus": sum(int(row["forecast_dus"]) for row in computable),
        "forecast_status": forecast_status,
        "stock_dus": sum(int(row["stock_dus"]) for row in computable),
        "buffer_dus": sum(int(row["buffer_dus"]) for row in computable),
        "restock_dus": sum(int(row["restock_dus"]) for row in computable),
        "projected_ending_stock_dus": pd.NA,
        "days_of_cover": pd.NA,
        "restock_status": "OK" if len(computable) == len(sku_rows) else "PARTIAL",
    }


def compute_restock(
    forecast_df: pd.DataFrame,
    stock: pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, int],
    *,
    buffer_policy: Literal["none", "min_stock", "calibrated", "max"] = "none",
    safety_pct: float = 0.10,
    target_horizon: Literal["1+2", 1, "auto"] = "1+2",
) -> pd.DataFrame:
    """Compute per-SKU restock recommendations and a TOTAL summary row.

    Defaults to BYN's 2-week hold-or-top-up policy (``target_horizon="1+2"``,
    ``buffer_policy="none"``): ``HOLD`` when stock covers 2 weeks, ``REORDER``
    when stock survives Week +1 but falls short of 2 weeks, and
    ``STOCKOUT_RISK`` when stock falls below Week +1 demand.
    """
    validated_policy, validated_safety, validated_horizon = _validate_parameters(
        buffer_policy=buffer_policy,
        safety_pct=safety_pct,
        target_horizon=target_horizon,
    )
    stock_map = _normalize_stock(stock)
    (
        selected_rows,
        selected_horizon,
        cover_days,
        upstream_total_status,
        week1_forecasts,
    ) = _select_forecast_rows(forecast_df, validated_horizon)

    sku_rows = [
        _build_sku_row(
            sku=sku,
            raw_target_week=raw_target_week,
            raw_forecast_dus=raw_forecast_dus,
            raw_status=raw_status,
            stock_map=stock_map,
            selected_horizon=selected_horizon,
            cover_days=cover_days,
            buffer_policy=validated_policy,
            safety_pct=validated_safety,
            week1_forecast_dus=week1_forecasts.get(sku),
        )
        for sku, raw_target_week, raw_forecast_dus, raw_status in zip(
            selected_rows["sku"].tolist(),
            selected_rows["target_week"].tolist(),
            selected_rows["forecast_dus"].tolist(),
            selected_rows["status"].tolist(),
        )
    ]

    total_row = _build_total_row(
        sku_rows=sku_rows,
        target_week=str(selected_rows["target_week"].iloc[0]),
        selected_horizon=selected_horizon,
        upstream_total_status=upstream_total_status,
    )

    result = pd.DataFrame([*sku_rows, total_row], columns=RESTOCK_COLUMNS)
    for col in (
        "forecast_dus",
        "stock_dus",
        "buffer_dus",
        "restock_dus",
        "projected_ending_stock_dus",
    ):
        result[col] = result[col].astype("Int64")
    result["days_of_cover"] = result["days_of_cover"].astype("Float64")
    return result
