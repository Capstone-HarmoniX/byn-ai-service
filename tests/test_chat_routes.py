import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import chat
from app.contracts import ContractError
from app.fallback import TOPICS
from app.llm import should_search_documents
from app.main import app
from app.rag.chunking import RagDocument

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
ORDER = "Bagaimana cara mencatat pesanan?"


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        env = {
            "APP_ENV": "development",
            "AI_SERVICE_API_KEY": "test-key",
            "LLM_PROVIDER": "gemini",
            "LLM_API_KEY": "test",
            "RAG_INDEX_PATH": "",
            "CHAT_FALLBACK": "",
        }
        self.enterContext(patch.dict(os.environ, env))
        self.client = self.enterContext(TestClient(app))
        app.state.rag = Mock(search=Mock(return_value=[GUIDE]))
        self.addCleanup(setattr, app.state, "rag", None)

    def ask(self, question, reply=None, error=None):
        text = json.dumps(reply) if reply else None
        with patch("app.gemini.generate_reply", return_value=text, side_effect=error):
            response = self.client.post(
                "/api/v1/chat",
                json=PAYLOAD | {"question": question},
                headers={"X-API-Key": "test-key"},
            )
        return response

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

    def test_guide_question_without_a_wording_rule_finds_the_guide(self):
        question = "barang masuk diinput di mana"
        self.assertFalse(should_search_documents(question))
        reply = {
            "intent": "stok",
            "answerType": "data",
            "answer": "x",
            "referenceId": 1,
        }
        data = self.ask(question, reply).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("panduan", "data"))
        self.assertIn("Sumber: panduan-aplikasi.md", data["answer"])

    def test_guide_route_can_still_answer_from_app_data(self):
        reply = {
            "intent": "stok",
            "answerType": "data",
            "answer": "Stok Teh Tarik 9 dus.",
            "referenceId": None,
        }
        with patch.object(
            app.state, "intent", Mock(route=Mock(return_value="panduan"))
        ):
            data = self.ask("teh tarik", reply).json()["data"]
        self.assertEqual((data["intent"], data["answerType"]), ("stok", "data"))
        self.assertIn("9 dus", data["answer"])

    def test_live_figures_never_use_a_guide_route(self):
        classifier = Mock(route=Mock(return_value="pemesanan"))
        self.assertIsNone(chat.find_route("Berapa stok teh?", classifier))

    def test_held_out_data_questions_are_not_sent_to_the_guides(self):
        folder = Path(__file__).resolve().parent.parent / "training/intent/data"
        for name in ("test.csv", "test_audit.csv", "test_alur.csv"):
            for line in (folder / name).read_text("utf-8").splitlines()[1:]:
                label, question = line.split(",", 1)
                if label in TOPICS:
                    self.assertNotEqual(
                        app.state.intent.route(question), "panduan", question
                    )
