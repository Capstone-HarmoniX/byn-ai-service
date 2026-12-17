import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from sklearn.metrics import f1_score

from app.intent_model import MODEL_DIR, load_intent_model

DATA = Path(__file__).resolve().parent.parent / "training" / "intent" / "data"


def read_questions(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return [(row["text"], row["intent"]) for row in csv.DictReader(file)]


class IntentModelTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "intent"
        shutil.copytree(MODEL_DIR, self.folder)

    def rejected(self):
        with self.assertLogs("app.intent_model", "ERROR"):
            return load_intent_model(self.folder) is None

    def test_shipped_model_reproduces_the_reported_score(self):
        model = load_intent_model()
        self.assertIsNotNone(model)
        questions = read_questions("test.csv")
        predicted = [model.classify(text)[0] for text, _ in questions]
        score = f1_score([label for _, label in questions], predicted, average="macro")
        metadata = json.loads((MODEL_DIR / "metadata.json").read_text("utf-8"))
        self.assertAlmostEqual(score, metadata["test"]["macroF1"], places=3)

    def test_out_of_scope_and_unsure_questions_have_no_topic(self):
        model = load_intent_model()
        for question in (
            "Buatkan puisi tentang hujan.",
            "siapa yang menang pemilu",
        ):
            with self.subTest(question=question):
                self.assertIsNone(model.business_topic(question))

    def test_test_questions_are_not_in_the_training_data(self):
        train = {text.casefold() for text, _ in read_questions("train.csv")}
        for name in ("test.csv", "test_mirip.csv", "test_audit.csv", "test_alur.csv"):
            held_out = {text.casefold() for text, _ in read_questions(name)}
            self.assertFalse(train & held_out)

    def test_changed_model_file_is_rejected(self):
        with (self.folder / "model.joblib").open("ab") as file:
            file.write(b"x")
        self.assertTrue(self.rejected())

    def test_invalid_threshold_is_rejected(self):
        (self.folder / "metadata.json").write_text(
            '{"confidenceThreshold": 2, "routes": {"pemesanan": {"threshold": 0.6},'
            ' "keluhan": {"threshold": 0.7}}}'
        )
        self.assertTrue(self.rejected())

    def test_missing_model_is_not_fatal(self):
        shutil.rmtree(self.folder)
        self.assertTrue(self.rejected())
