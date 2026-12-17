"""Classify a question into one of six intents without an LLM.

Trained by `training/intent/train.py`. Every question goes through `route` first, so
orders and complaints reach their own flow. `business_topic` picks the data to answer
from when every LLM is unavailable and no keyword matches.
"""

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import joblib

from .chat_models import ChatIntent, Intent

logger = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "intent"
# joblib files are pickles. Update this pin only after retraining and reviewing.
MODEL_HASH = "57a33f67a691bdd9d95dc7125d2460e9c4d713040c1d611a0f23fdb8435b8ea4"


Route = Literal["pemesanan", "keluhan"]
TOPIC_INTENTS = {"stok", "penjualan", "pembayaran"}


@dataclass(frozen=True)
class IntentModel:
    estimator: Any
    threshold: float
    routes: dict[Route, float]

    def classify(self, question: str) -> tuple[ChatIntent, float]:
        scores = self.estimator.predict_proba([question])[0]
        best = scores.argmax()
        return self.estimator.classes_[best], float(scores[best])

    def business_topic(self, question: str) -> Intent | None:
        """The topic to answer from, or None when unsure or out of scope."""
        intent, confidence = self.classify(question)
        if intent not in TOPIC_INTENTS or confidence < self.threshold:
            return None
        return intent

    def route(self, question: str) -> tuple[Route | None, bool]:
        """The flow to use, and whether the model is sure enough to act on it."""
        intent, confidence = self.classify(question)
        if intent not in self.routes:
            return None, False
        return intent, confidence >= self.routes[intent]


def read_intent_model(directory: Path) -> IntentModel:
    binary = (directory / "model.joblib").read_bytes()
    if hashlib.sha256(binary).hexdigest() != MODEL_HASH:
        raise ValueError("Intent model checksum mismatch")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    threshold = float(metadata["confidenceThreshold"])
    routes = {
        name: float(metadata["routes"][name]["threshold"]) for name in get_args(Route)
    }
    if not all(0 < value <= 1 for value in (threshold, *routes.values())):
        raise ValueError("Thresholds must be between 0 and 1")
    estimator = joblib.load(io.BytesIO(binary))
    if set(estimator.classes_) != set(get_args(ChatIntent)):
        raise ValueError("Intent model labels differ from the chat contract")
    return IntentModel(estimator, threshold, routes)


def load_intent_model(directory: Path = MODEL_DIR) -> IntentModel | None:
    """The chatbot still works without this model, so a bad file is not fatal."""
    try:
        model = read_intent_model(directory)
    except Exception as error:  # noqa: BLE001 - unpickling can raise anything
        logger.error("Could not load intent model (%s)", type(error).__name__)
        return None
    logger.info("Loaded intent model, threshold %.2f", model.threshold)
    return model
