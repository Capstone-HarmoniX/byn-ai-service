import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2
from fastapi.testclient import TestClient

from app import chat, complaints
from app.contracts import ContractError
from app.main import app
from app.rag.chunking import RagDocument

TOKEN = "123456:test-only_token"
PAYLOAD = {
    "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "context": {
        "stock": [
            {
                "productId": "P1",
                "productName": "Teh Tarik",
                "stockDus": 9,
                "minStockDus": 19,
            }
        ]
    },
}
GUIDE = RagDocument(
    "panduan-aplikasi.md", "Bagaimana cara mencatat pesanan?\nBuka tab Pesanan."
)
COMPLAINT = "barang yang dikirim rusak semua"
ORDER = "Bagaimana cara mencatat pesanan?"


def telegram(status=200, body=None):
    return httpx2.Response(status, json=body or {"ok": status == 200})


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        env = {
            "APP_ENV": "development",
            "AI_SERVICE_API_KEY": "test-key",
            "LLM_PROVIDER": "gemini",
            "LLM_API_KEY": "test",
            "RAG_INDEX_PATH": "",
            "CHAT_FALLBACK": "",
            "TELEGRAM_BOT_TOKEN": TOKEN,
            "TELEGRAM_OWNER_CHAT_ID": "42",
        }
        self.enterContext(patch.dict(os.environ, env))
        self.client = self.enterContext(TestClient(app))
        app.state.rag = Mock(search=Mock(return_value=[GUIDE]))
        self.addCleanup(setattr, app.state, "rag", None)
        self.post = self.enterContext(
            patch("app.complaints.httpx2.post", return_value=telegram())
        )

    def ask(self, question, reply=None, error=None):
        """Send a question. `reply` is what the LLM says; None means it must not run."""
        text = json.dumps(reply) if reply else None
        with patch(
            "app.gemini.generate_reply", return_value=text, side_effect=error
        ) as llm:
            response = self.client.post(
                "/api/v1/chat",
                json=PAYLOAD | {"question": question},
                headers={"X-API-Key": "test-key"},
            )
        if reply is None and error is None:
            llm.assert_not_called()
        return response

    def test_complaint_reaches_the_owner_without_an_llm(self):
        data = self.ask(COMPLAINT).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("keluhan", "data"))
        self.assertEqual(data["answer"], chat.COMPLAINT_SENT)
        url, body = self.post.call_args.args[0], self.post.call_args.kwargs["json"]
        self.assertEqual(url, f"https://api.telegram.org/bot{TOKEN}/sendMessage")
        self.assertEqual(body["chat_id"], "42")
        self.assertIn(COMPLAINT, body["text"])

    def test_prefix_always_forwards_and_contacts_are_hidden(self):
        self.ask("Keluhan: tolong hubungi 081234567890 ya")
        text = self.post.call_args.kwargs["json"]["text"]
        self.assertIn("tolong hubungi [telepon] ya", text)
        self.assertNotIn("Keluhan: ", text)

    def test_failed_delivery_is_never_reported_as_sent(self):
        cases = {
            "rejected": {"return_value": telegram(403)},
            "not ok": {"return_value": telegram(200, {"ok": False})},
            "timeout": {"side_effect": httpx2.ReadTimeout(f"bot{TOKEN}")},
        }
        for name, behaviour in cases.items():
            with (
                self.subTest(name),
                patch("app.complaints.httpx2.post", **behaviour),
                self.assertLogs("app") as logs,
            ):
                data = self.ask(COMPLAINT).json()["data"]
                self.assertEqual(
                    (data["intent"], data["answerType"]), ("keluhan", "no_data")
                )
                self.assertEqual(data["answer"], chat.COMPLAINT_NOT_SENT)
                self.assertNotIn(TOKEN, "".join(logs.output))

    def test_without_telegram_nothing_is_sent(self):
        with patch.dict(
            os.environ, {"TELEGRAM_BOT_TOKEN": "", "TELEGRAM_OWNER_CHAT_ID": ""}
        ):
            data = self.ask(COMPLAINT).json()["data"]
        self.assertEqual(data["answer"], chat.COMPLAINT_NOT_SENT)
        self.post.assert_not_called()

    def test_incomplete_or_unsafe_telegram_settings_are_rejected(self):
        for token, chat_id in ((TOKEN, ""), ("1:a/../b", "42"), (TOKEN, "@owner")):
            env = {"TELEGRAM_BOT_TOKEN": token, "TELEGRAM_OWNER_CHAT_ID": chat_id}
            with (
                self.subTest(env),
                patch.dict(os.environ, env),
                self.assertRaises(ValueError),
            ):
                complaints.telegram_settings()

    def test_unsure_complaint_is_not_sent_but_offers_the_prefix(self):
        refused = {"intent": "lainnya", "answerType": "out_of_scope", "answer": "x"}
        classifier = Mock(route=Mock(return_value=("keluhan", False)))
        with patch.object(app.state, "intent", classifier):
            data = self.ask("aneh nih", refused).json()["data"]
        self.assertEqual(data["answer"], chat.OUT_OF_SCOPE + chat.COMPLAINT_HINT)
        self.post.assert_not_called()

    def test_order_question_is_answered_from_the_guide(self):
        reply = {
            "intent": "lainnya",
            "answerType": "data",
            "answer": "x",
            "referenceId": 1,
        }
        data = self.ask(ORDER, reply).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("pemesanan", "data"))
        self.assertIn("Sumber: panduan-aplikasi.md", data["answer"])

    def test_order_guide_still_answers_when_the_llm_is_down(self):
        down = ContractError(503, "14", "down")
        data = self.ask(ORDER, error=down).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("pemesanan", "data"))

    def test_order_without_a_guide_points_to_the_app(self):
        app.state.rag.search.return_value = []
        reply = {"intent": "lainnya", "answerType": "no_data", "answer": "x"}
        data = self.ask("saya mau pesan 5 dus jus apel", reply).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("pemesanan", "no_data"))
        self.assertEqual(data["answer"], chat.ORDER_IN_APP)

    def test_held_out_questions_never_message_the_owner_by_mistake(self):
        folder = Path(__file__).resolve().parent.parent / "training/intent/data"
        for name in ("test.csv", "test_audit.csv", "test_mirip.csv", "test_alur.csv"):
            for line in (folder / name).read_text("utf-8").splitlines()[1:]:
                label, question = line.split(",", 1)
                if label != "keluhan":
                    self.assertNotEqual(
                        app.state.intent.route(question), ("keluhan", True), question
                    )
