"""Classify a question as stok, penjualan, pembayaran, or lainnya without an LLM.

Trained by `training/intent/train.py`. The chatbot uses it when every LLM is
unavailable and no keyword matches the question.
"""

import hashlib
import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import joblib

from .chat_models import Intent

logger = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "intent"
# joblib files are pickles. Update this pin only after retraining and reviewing.
MODEL_HASH = "7a434863607be2e39bc0093fb04192a46aa401c0e949da658e6039b1a66bf239"


@dataclass(frozen=True)
class IntentModel:
    estimator: Any
    threshold: float

    def classify(self, question: str) -> tuple[Intent, float]:
        scores = self.estimator.predict_proba([question])[0]
        best = scores.argmax()
        return self.estimator.classes_[best], float(scores[best])

    def business_topic(self, question: str) -> Intent | None:
        """The topic to answer from, or None when unsure or out of scope."""
        intent, confidence = self.classify(question)
        if intent == "lainnya" or confidence < self.threshold:
            return None
        return intent


def read_intent_model(directory: Path) -> IntentModel:
    binary = (directory / "model.joblib").read_bytes()
    if hashlib.sha256(binary).hexdigest() != MODEL_HASH:
        raise ValueError("Intent model checksum mismatch")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    threshold = float(metadata["confidenceThreshold"])
    if not 0 < threshold <= 1:
        raise ValueError("confidenceThreshold must be between 0 and 1")
    estimator = joblib.load(io.BytesIO(binary))
    if set(estimator.classes_) != set(get_args(Intent)):
        raise ValueError("Intent model labels differ from the chat contract")
    return IntentModel(estimator, threshold)


def load_intent_model(directory: Path = MODEL_DIR) -> IntentModel | None:
    """The chatbot still works without this model, so a bad file is not fatal."""
    try:
        model = read_intent_model(directory)
    except Exception as error:  # noqa: BLE001 - unpickling can raise anything
        logger.error("Could not load intent model (%s)", type(error).__name__)
        return None
    logger.info("Loaded intent model, threshold %.2f", model.threshold)
    return model
