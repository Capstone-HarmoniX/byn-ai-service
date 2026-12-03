"""Load and run the weekly demand model exported by the DS notebook.

The model directory holds `model.joblib` (a fitted scikit-learn estimator) and
`metadata.json`. joblib files are pickles, so only load files from this repo.
"""

import json
import logging
import math
import os
import pickle
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
import sklearn

logger = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "stock_forecast"
HISTORY_WEEKS = 4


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


Feature = Callable[[list[int], date], float]
FEATURES: dict[str, Feature] = {
    "lag_1": lambda weeks, _target: weeks[0],
    "lag_2": lambda weeks, _target: weeks[1],
    "lag_3": lambda weeks, _target: weeks[2],
    "lag_4": lambda weeks, _target: weeks[3],
    "roll4": lambda weeks, _target: sum(weeks[:4]) / 4,
    "week_of_year": lambda _weeks, target: target.isocalendar().week,
    "month": lambda _weeks, target: target.month,
    "quarter": lambda _weeks, target: (target.month - 1) // 3 + 1,
    "year": lambda _weeks, target: target.year,
}


@dataclass(frozen=True)
class ForecastModel:
    name: str
    version: str
    features: list[str]
    horizon_weeks: int
    estimator: Any

    def feature_row(self, history: Sequence[Sale]) -> list[float]:
        weeks = weekly_totals(history)
        target = max(entry.date for entry in history) + timedelta(days=1)
        return [float(FEATURES[name](weeks, target)) for name in self.features]

    def predict_demand(self, history: Sequence[Sale], horizon_days: int) -> int:
        row = np.array([self.feature_row(history)])
        with warnings.catch_warnings():
            # Estimators fitted on a DataFrame warn when given a plain array.
            warnings.filterwarnings("ignore", message="X does not have valid feature")
            predicted = float(self.estimator.predict(row)[0])
        per_day = max(0.0, predicted) / (7 * self.horizon_weeks)
        return math.ceil(round(per_day * horizon_days, 6))


def read_model(directory: Path) -> ForecastModel:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    features = metadata["features"]
    if not isinstance(features, list) or not features:
        raise ValueError("features must be a non-empty list")
    unknown = [name for name in features if name not in FEATURES]
    if unknown:
        raise ValueError(f"unsupported features {unknown}")
    horizon_weeks = metadata.get("horizonWeeks", 1)
    if not isinstance(horizon_weeks, int) or horizon_weeks < 1:
        raise ValueError("horizonWeeks must be a positive integer")

    trained_with = metadata.get("sklearnVersion")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning(
            "Model trained with scikit-learn %s, running %s",
            trained_with,
            sklearn.__version__,
        )
    estimator = joblib.load(directory / "model.joblib")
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
    )


def load_forecast_model() -> ForecastModel | None:
    directory = Path(os.getenv("MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR)
    try:
        if not (directory / "model.joblib").is_file():
            logger.info("No forecast model in %s; using baseline", directory)
            return None
        model = read_model(directory)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        logger.error(
            "Could not load forecast model (%s: %s); using baseline",
            type(error).__name__,
            error,
        )
        return None
    logger.info("Loaded forecast model %s %s", model.name, model.version)
    return model
