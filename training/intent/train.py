"""Train and evaluate the question intent classifier.

Run from the repository root:

    uv run python -m training.intent.train

Models are compared with cross-validation on train.csv only. The test files never
choose a model. Version 1.2.0 added pemesanan and panduan. test_alur.csv was written
before its final training run and scored once, so it is the stricter score.
"""

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_union
from sklearn.svm import LinearSVC

from app.fallback import TOPICS

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / "models" / "intent"
LABELS = ["stok", "penjualan", "pembayaran", "pemesanan", "panduan", "lainnya"]
SEED = 42
# The chatbot acts on a prediction only when it is right this often in
# cross-validation.
TARGET_PRECISION = 0.95
# Every question passes through these two routes first.
ROUTE_PRECISION = {"pemesanan": 0.90, "panduan": 0.90}
# panduan only adds a guide search and the LLM can still refuse, so the mistake that
# counts is sending a question about live figures there.
HARMLESS = {"pemesanan": set(), "panduan": {"pemesanan", "lainnya"}}


def read_questions(name: str) -> tuple[list[str], list[str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    unknown = {row["intent"] for row in rows} - set(LABELS)
    if unknown:
        raise ValueError(f"{name}: unknown intents {sorted(unknown)}")
    return [row["text"] for row in rows], [row["intent"] for row in rows]


def text_features():
    """Whole words plus character chunks, which survive typos and short forms."""
    return make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    )


def candidates() -> dict[str, GridSearchCV]:
    estimators = {
        "Naive Bayes": (MultinomialNB(), {"model__alpha": [0.05, 0.1, 0.3, 1.0]}),
        "Linear SVM": (
            LinearSVC(class_weight="balanced", random_state=SEED),
            {"model__C": [0.1, 0.3, 1.0, 3.0]},
        ),
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=2000),
            {"model__C": [1.0, 3.0, 10.0, 30.0]},
        ),
    }
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return {
        name: GridSearchCV(
            Pipeline([("features", text_features()), ("model", model)]),
            grid,
            scoring="f1_macro",
            cv=inner,
        )
        for name, (model, grid) in estimators.items()
    }


def keyword_rules(texts: list[str]) -> list[str]:
    """What the chatbot did before this model: the first matching keyword topic."""
    return [
        next((name for name, rule in TOPICS.items() if rule.search(text)), "lainnya")
        for text in texts
    ]


def macro_f1(truth, predicted) -> float:
    return round(float(f1_score(truth, predicted, average="macro")), 4)


def lowest_threshold(chosen, correct, confidence, target: float) -> float:
    for threshold in np.arange(0.40, 0.96, 0.05):
        kept = chosen & (confidence >= threshold)
        # Float noise must not turn 0.9499 into a failed 0.95.
        if kept.any() and correct[kept].mean() >= target - 1e-9:
            return round(float(threshold), 2)
    raise ValueError("No threshold reaches the target precision")


def confidence_thresholds(model, texts, truth) -> tuple[float, dict[str, dict]]:
    """Lowest confidence at which out-of-fold predictions are reliable."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = cross_val_predict(model, texts, truth, cv=folds, method="predict_proba")
    classes = np.array(sorted(set(truth)))
    predicted, confidence = classes[scores.argmax(axis=1)], scores.max(axis=1)
    correct = predicted == np.array(truth)
    # The outage fallback asks the model only when no keyword matches.
    no_keyword = np.array(keyword_rules(texts)) == "lainnya"
    topics = lowest_threshold(
        np.isin(predicted, list(TOPICS)) & no_keyword,
        correct,
        confidence,
        TARGET_PRECISION,
    )
    routes = {}
    for name, target in ROUTE_PRECISION.items():
        acceptable = correct | np.isin(truth, list(HARMLESS[name]))
        threshold = lowest_threshold(predicted == name, acceptable, confidence, target)
        kept = (predicted == name) & (confidence >= threshold)
        routes[name] = {
            "threshold": threshold,
            "cvRouted": int(kept.sum()),
            "cvCorrect": int(correct[kept].sum()),
            "cvHarmful": int((~acceptable[kept]).sum()),
            "cvTotal": truth.count(name),
        }
    return topics, routes


def routed(model, texts, truth, routes) -> dict[str, dict[str, int]]:
    """Questions sent down each route in a held-out file."""
    scores = model.predict_proba(texts)
    labels, confidence = model.classes_[scores.argmax(axis=1)], scores.max(axis=1)
    result = {}
    for name, route in routes.items():
        kept = (labels == name) & (confidence >= route["threshold"])
        result[name] = {
            "total": truth.count(name),
            "routed": int(kept.sum()),
            "correct": int((kept & (np.array(truth) == name)).sum()),
            "harmful": int((kept & ~np.isin(truth, [name, *HARMLESS[name]])).sum()),
        }
    return result


def acted_on(predicted, confidence, truth, threshold) -> dict[str, int]:
    """How often the chatbot would answer from data, and how often correctly."""
    acted = np.isin(predicted, list(TOPICS)) & (confidence >= threshold)
    correct = predicted == np.array(truth)
    return {"actedOn": int(acted.sum()), "actedOnCorrect": int(correct[acted].sum())}


def main() -> None:
    texts, truth = read_questions("train.csv")
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    comparison = {
        "Aturan kata kunci": {"cvMacroF1": macro_f1(truth, keyword_rules(texts))}
    }
    searches = candidates()
    for name, search in searches.items():
        # The grid search runs inside every fold, so tuning never sees that fold.
        scores = cross_val_score(search, texts, truth, cv=folds, scoring="f1_macro")
        comparison[name] = {
            "cvMacroF1": round(float(scores.mean()), 4),
            "cvStd": round(float(scores.std()), 4),
        }
        print(name, comparison[name], flush=True)

    # Only Logistic Regression and Naive Bayes give the probabilities the chatbot needs.
    usable = ["Naive Bayes", "Logistic Regression"]
    winner = max(usable, key=lambda name: comparison[name]["cvMacroF1"])
    best = searches[winner].fit(texts, truth)
    threshold, routes = confidence_thresholds(clone(best.best_estimator_), texts, truth)
    model = best.best_estimator_

    test_texts, test_truth = read_questions("test.csv")
    lookalikes, lookalike_truth = read_questions("test_mirip.csv")
    route_texts, route_truth = read_questions("test_alur.csv")
    route_labels = model.predict(route_texts)
    comparison["Aturan kata kunci"]["testMacroF1"] = macro_f1(
        test_truth, keyword_rules(test_texts)
    )
    for name, search in searches.items():
        fitted = search if name == winner else search.fit(texts, truth)
        comparison[name]["testMacroF1"] = macro_f1(
            test_truth, fitted.predict(test_texts)
        )
    predicted = model.predict(test_texts)
    confidence = model.predict_proba(test_texts).max(axis=1)
    audit_texts, audit_truth = read_questions("test_audit.csv")
    audit_labels = model.predict(audit_texts)
    audit_confidence = model.predict_proba(audit_texts).max(axis=1)
    lookalike_scores = model.predict_proba(lookalikes)
    lookalike_labels = model.classes_[lookalike_scores.argmax(axis=1)]
    metadata = {
        "modelName": "question_intent",
        "modelVersion": "1.2.0",
        "algorithm": winner,
        "parameters": best.best_params_,
        "labels": LABELS,
        "confidenceThreshold": threshold,
        "routes": routes,
        "sklearnVersion": sklearn.__version__,
        "trainedAt": datetime.now(UTC).date().isoformat(),
        "trainingData": "Pertanyaan buatan tim, belum dari pengguna BYN",
        "trainingCounts": {label: truth.count(label) for label in LABELS},
        "testCounts": {label: test_truth.count(label) for label in LABELS},
        "comparison": comparison,
        "test": {
            "macroF1": macro_f1(test_truth, predicted),
            "report": classification_report(
                test_truth, predicted, labels=LABELS, output_dict=True, zero_division=0
            ),
            "confusionMatrix": confusion_matrix(
                test_truth, predicted, labels=LABELS
            ).tolist(),
            **acted_on(predicted, confidence, test_truth, threshold),
        },
        "audit": {
            "total": len(audit_texts),
            "macroF1": macro_f1(audit_truth, audit_labels),
            **acted_on(audit_labels, audit_confidence, audit_truth, threshold),
        },
        "routing": {
            "total": len(route_texts),
            "macroF1": macro_f1(route_truth, route_labels),
            "testAlur": routed(model, route_texts, route_truth, routes),
            "test": routed(model, test_texts, test_truth, routes),
            "audit": routed(model, audit_texts, audit_truth, routes),
            "lookalikes": routed(model, lookalikes, lookalike_truth, routes),
        },
        "lookalikes": {
            "total": len(lookalikes),
            "rejected": int((lookalike_labels == "lainnya").sum()),
            "actedOn": int(
                (
                    np.isin(lookalike_labels, list(TOPICS))
                    & (lookalike_scores.max(axis=1) >= threshold)
                ).sum()
            ),
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT / "model.joblib", compress=3)
    text = json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
    (OUTPUT / "metadata.json").write_bytes(text.encode())

    print(text)
    for question, label, guess, score in zip(
        [*test_texts, *audit_texts, *route_texts],
        [*test_truth, *audit_truth, *route_truth],
        [*predicted, *audit_labels, *route_labels],
        [
            *confidence,
            *audit_confidence,
            *model.predict_proba(route_texts).max(axis=1),
        ],
        strict=True,
    ):
        if label != guess:
            print(
                f"salah: {question!r} seharusnya {label}, ditebak {guess} ({score:.2f})"
            )
    for name in ("model.joblib", "metadata.json"):
        print(name, hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
