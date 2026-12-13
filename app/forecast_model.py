"""Load and run the weekly demand model exported by the DS notebook.

The model directory holds `model.joblib` (a fitted scikit-learn estimator) and
`metadata.json`. joblib files are pickles, so only load files from this repo.
"""

import hashlib
import io
import json
import logging
import math
import os
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

import joblib
import numpy as np
import sklearn

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "stock_forecast"
HISTORY_WEEKS = 4
ZERO_HISTORY_EPS = 1e-6
TargetType = Literal["additive", "ratio_r4"]
TARGET_TYPES: frozenset[str] = frozenset({"additive", "ratio_r4"})
HorizonMode = Literal["single_horizon", "pooled_two_week"]
HORIZON_MODES: frozenset[str] = frozenset({"single_horizon", "pooled_two_week"})


class Sale(Protocol):
    date: date
    qtyDus: int


def weekly_totals(history: Sequence[Sale], weeks: int = HISTORY_WEEKS) -> list[int]:
    """Dus sold per 7-day block ending on the last history date, newest first."""
    last = max(entry.date for entry in history)
    totals = [0] * weeks
    for entry in history:
        index = (last - entry.date).days // 7
        if index < weeks:
            totals[index] += entry.qtyDus
    return totals


def covers_weeks(history: Sequence[Sale], weeks: int = HISTORY_WEEKS) -> bool:
    first = min(entry.date for entry in history)
    last = max(entry.date for entry in history)
    return (last - first).days + 1 >= weeks * 7


def count_early_days(week_end: date) -> int:
    """Count calendar days with day <= 10 in the 7-day block ending on week_end."""
    start = week_end - timedelta(days=6)
    return sum(1 for offset in range(7) if (start + timedelta(days=offset)).day <= 10)


@dataclass(frozen=True)
class _FeatureContext:
    weeks: Sequence[float]
    r4: float
    target_start: date
    week_end: date
    horizon: int


Feature = Callable[[_FeatureContext], float]


def _lag_ratio(idx: int) -> Feature:
    def getter(ctx: _FeatureContext) -> float:
        return 0.0 if ctx.r4 <= ZERO_HISTORY_EPS else ctx.weeks[idx] / ctx.r4

    return getter


def _month_dummy(month: int) -> Feature:
    def getter(ctx: _FeatureContext) -> float:
        return 1.0 if ctx.week_end.month == month else 0.0

    return getter


FEATURES: dict[str, Feature] = {
    "lag_1": lambda ctx: ctx.weeks[0],
    "lag_2": lambda ctx: ctx.weeks[1],
    "lag_3": lambda ctx: ctx.weeks[2],
    "lag_4": lambda ctx: ctx.weeks[3],
    "roll4": lambda ctx: ctx.r4,
    "week_of_year": lambda ctx: ctx.target_start.isocalendar().week,
    "month": lambda ctx: ctx.target_start.month,
    "quarter": lambda ctx: (ctx.target_start.month - 1) // 3 + 1,
    "year": lambda ctx: ctx.target_start.year,
    "early_days": lambda ctx: count_early_days(ctx.week_end),
    "a0_r4": _lag_ratio(0),
    "a1_r4": _lag_ratio(1),
    "a2_r4": _lag_ratio(2),
    "a3_r4": _lag_ratio(3),
    **{f"m_{m}": _month_dummy(m) for m in range(1, 13)},
    "h2": lambda ctx: 1.0 if ctx.horizon == 2 else 0.0,
}


@dataclass(frozen=True)
class ForecastModel:
    name: str
    version: str
    features: list[str]
    horizon_weeks: int
    estimator: Any
    target_type: TargetType = "additive"
    horizon_mode: HorizonMode = "single_horizon"

    def _feature_row_from_weeks(
        self, weeks: Sequence[float], target_start: date, horizon: int = 1
    ) -> tuple[list[float], float]:
        r4 = sum(weeks[:HISTORY_WEEKS]) / HISTORY_WEEKS
        ctx = _FeatureContext(
            weeks=weeks,
            r4=r4,
            target_start=target_start,
            week_end=target_start + timedelta(days=6),
            horizon=horizon,
        )
        return [float(FEATURES[name](ctx)) for name in self.features], r4

    def predict_total(
        self, weeks: Sequence[float], target: date, horizon: int = 1
    ) -> float:
        row_vals, r4 = self._feature_row_from_weeks(weeks, target, horizon=horizon)
        if self.target_type == "ratio_r4" and r4 <= ZERO_HISTORY_EPS:
            return 0.0
        row = np.array([row_vals], dtype=float)
        with warnings.catch_warnings():
            # Estimators fitted on a DataFrame warn when given a plain array.
            warnings.filterwarnings("ignore", message="X does not have valid feature")
            predicted = float(self.estimator.predict(row)[0])
        if self.target_type == "ratio_r4":
            predicted *= r4
        if not math.isfinite(predicted):
            raise ValueError("Forecast model returned a non-finite prediction")
        return max(0.0, predicted)

    def predict_demand(self, history: Sequence[Sale], horizon_days: int) -> int:
        weeks = weekly_totals(history)
        first_week = max(entry.date for entry in history) + timedelta(days=1)
        if self.horizon_mode == "pooled_two_week":
            w1 = self.predict_total(weeks, first_week, horizon=1)
            if horizon_days <= 7:
                return round(w1 * horizon_days / 7.0)
            w1_int = round(w1)
            w2 = self.predict_total(weeks, first_week + timedelta(weeks=1), horizon=2)
            if horizon_days <= 14:
                return w1_int + round(w2 * (horizon_days - 7) / 7.0)
            return w1_int + round(w2) + round((w1 + w2) * (horizon_days - 14) / 14.0)
        per_day = self.predict_total(weeks, first_week) / (7 * self.horizon_weeks)
        return math.ceil(round(per_day * horizon_days, 6))

    def predict_weekly_demand(
        self,
        demand: Sequence[int],
        first_week: date,
        lead_weeks: int,
        horizon_weeks: int,
    ) -> int:
        """Forecast total weekly demand across the requested calendar weeks."""
        lags: list[float] = list(reversed(demand))
        if self.horizon_mode == "pooled_two_week":
            if lead_weeks not in (0, 1) or horizon_weeks not in (1, 2):
                raise ValueError(
                    "pooled_two_week supports lead_weeks in (0, 1) and "
                    "horizon_weeks in (1, 2)"
                )
            if lead_weeks == 0 and horizon_weeks == 1:
                return round(self.predict_total(lags, first_week, horizon=1))
            w2 = self.predict_total(lags, first_week + timedelta(weeks=1), horizon=2)
            if lead_weeks == 1 and horizon_weeks == 1:
                return round(w2)
            w1 = self.predict_total(lags, first_week, horizon=1)
            if lead_weeks == 0 and horizon_weeks == 2:
                return round(w1) + round(w2)
            # lead_weeks == 1, horizon_weeks == 2: direct week +2 + 1-step roll into h2=1 for week +3
            rolled_lags = [w1, *lags[:-1]]
            w3 = self.predict_total(
                rolled_lags, first_week + timedelta(weeks=2), horizon=2
            )
            return round(w2) + round(w3)
        predictions = []
        for offset in range(lead_weeks + horizon_weeks):
            target = first_week + timedelta(weeks=offset)
            prediction = self.predict_total(lags, target)
            predictions.append(prediction)
            lags = [prediction, *lags[:-1]]
        return math.ceil(round(sum(predictions[lead_weeks:]), 6))


# Update these pins only after reviewing the exported DS artifacts.
MODEL_HASH = "61c5a04b0c53bdb0d449f8ac7c1b6371cd94ba93a1c01726a42bbb238dea58fb"
METADATA_HASH = "788a9d89e0a9c702e42d8837e4445276ad47d3ba67f0281d214e60b3b9dda72f"


def read_model(directory: Path, *, verify: bool = False) -> ForecastModel:
    raw = (directory / "metadata.json").read_bytes().replace(b"\r\n", b"\n")
    binary = (directory / "model.joblib").read_bytes()
    if verify and (
        hashlib.sha256(binary).hexdigest() != MODEL_HASH
        or hashlib.sha256(raw).hexdigest() != METADATA_HASH
    ):
        raise ValueError("Forecast artifact checksum mismatch")
    metadata = json.loads(raw)
    features = metadata["features"]
    if not isinstance(features, list) or not features:
        raise ValueError("features must be a non-empty list")
    unknown = [name for name in features if name not in FEATURES]
    if unknown:
        raise ValueError(f"unsupported features {unknown}")
    horizon_weeks = metadata.get("horizonWeeks", 1)
    if type(horizon_weeks) is not int or horizon_weeks < 1:
        raise ValueError("horizonWeeks must be a positive integer")
    target_type = metadata.get("targetType", "additive")
    if not isinstance(target_type, str) or target_type not in TARGET_TYPES:
        raise ValueError(f"unsupported targetType {target_type!r}")
    resolved_target_type: TargetType = (
        "ratio_r4" if target_type == "ratio_r4" else "additive"
    )
    horizon_mode = metadata.get("horizonMode", "single_horizon")
    if not isinstance(horizon_mode, str) or horizon_mode not in HORIZON_MODES:
        raise ValueError(f"unsupported horizonMode {horizon_mode!r}")
    if horizon_mode == "pooled_two_week" and "h2" not in features:
        raise ValueError("horizonMode 'pooled_two_week' requires 'h2' in features")
    resolved_horizon_mode: HorizonMode = (
        "pooled_two_week" if horizon_mode == "pooled_two_week" else "single_horizon"
    )

    trained_with = metadata.get("sklearnVersion")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning(
            "Model trained with scikit-learn %s, running %s",
            trained_with,
            sklearn.__version__,
        )
    estimator = joblib.load(io.BytesIO(binary))
    if not callable(getattr(estimator, "predict", None)):
        raise TypeError("model.joblib has no predict()")
    expected = getattr(estimator, "n_features_in_", len(features))
    if expected != len(features):
        raise ValueError(
            f"model expects {expected} features, metadata lists {len(features)}"
        )
    names = getattr(estimator, "feature_names_in_", None)
    if names is not None and list(names) != features:
        raise ValueError(f"model feature order {list(names)} differs from metadata")

    return ForecastModel(
        name=str(metadata["modelName"]),
        version=str(metadata["modelVersion"]),
        features=features,
        horizon_weeks=horizon_weeks,
        estimator=estimator,
        target_type=resolved_target_type,
        horizon_mode=resolved_horizon_mode,
    )


def load_forecast_model(*, verify: bool = False) -> ForecastModel | None:
    directory = Path(os.getenv("MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR)
    if verify:
        return read_model(directory, verify=True)
    try:
        if not (directory / "model.joblib").is_file():
            logger.info("No forecast model in %s; using baseline", directory)
            return None
        model = read_model(directory)
    except Exception as error:  # noqa: BLE001 - unpickling can raise anything
        logger.error(
            "Could not load forecast model (%s: %s); using baseline",
            type(error).__name__,
            error,
        )
        return None
    logger.info("Loaded forecast model %s %s", model.name, model.version)
    return model
