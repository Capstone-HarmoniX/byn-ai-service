import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.contracts import ContractError
from app.main import app

CHAT = "/api/v1/chat"
HEADERS = {"X-API-Key": "test-service-key"}
SESSION = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
CONTEXT = {
    "stock": [
        {
            "productId": "PRD-A",
            "productName": "Produk A",
            "stockDus": 35,
            "minStockDus": 10,
        },
        {
            "productId": "PRD-B",
            "productName": "Produk B",
            "stockDus": 6,
            "minStockDus": 10,
        },
    ],
    "receivables": [
        {
            "customerRef": "TOKO-001",
            "totalBonRp": 300000,
            "oldestBonDate": "2026-11-16",
        },
        {
            "customerRef": "TOKO-002",
            "totalBonRp": 480000,
            "oldestBonDate": "2026-11-14",
        },
    ],
    "salesSummary": {
        "periodStart": "2026-11-23",
        "periodEnd": "2026-11-29",
        "totalDus": 88,
        "topProducts": [{"productName": "Produk A", "soldDus": 40}],
    },
}


def llm_down(code="14", status=503):
    return patch("app.chat.ask_llm", side_effect=ContractError(status, code, "down"))


class ChatFallbackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AI_SERVICE_API_KEY": "test-service-key",
                    "LLM_PROVIDER": "",
                    "LLM_API_KEY": "",
                    "GEMINI_API_KEY": "test-provider-key",
                    "CHAT_FALLBACK": "true",
                    "RAG_INDEX_PATH": "",
                    "MODEL_DIR": "tests/no-model",
                },
            )
        )
        self.client = self.enterContext(TestClient(app))

    def ask(self, question, context=CONTEXT):
        body = {"sessionId": SESSION, "question": question, "context": context}
        return self.client.post(CHAT, json=body, headers=HEADERS)

    def answer(self, question, context=CONTEXT, **kwargs):
        with llm_down(**kwargs):
            response = self.ask(question, context)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def test_answers_named_product_stock_from_context(self):
        data = self.answer("Berapa dus stok Produk A sekarang?")
        self.assertEqual((data["intent"], data["answerType"]), ("stok", "data"))
        self.assertIn("Stok Produk A: 35 dus (stok minimum 10 dus).", data["answer"])
        self.assertNotIn("Produk B", data["answer"])
        self.assertIn("layanan AI sedang tidak tersedia", data["answer"])

    def test_lists_products_below_minimum_and_all_stock(self):
        low = self.answer("Produk mana yang stoknya di bawah minimum?")["answer"]
        self.assertIn("Produk B (6 dus, minimum 10 dus)", low)
        self.assertNotIn("Produk A", low)
        everything = self.answer("Stok semua barang gimana?")["answer"]
        self.assertIn("Produk A 35 dus, Produk B 6 dus", everything)

    def test_no_product_below_minimum(self):
        context = {"stock": [CONTEXT["stock"][0]]}
        data = self.answer("Ada yang stoknya menipis?", context)
        self.assertIn("Tidak ada produk di bawah stok minimum.", data["answer"])

    def test_answers_receivables_with_total(self):
        data = self.answer("Toko mana yang masih bon?", code="15", status=429)
        self.assertEqual((data["intent"], data["answerType"]), ("pembayaran", "data"))
        self.assertIn("2 toko masih bon dengan total Rp780.000", data["answer"])
        self.assertIn("TOKO-001 Rp300.000 (sejak 16 Nov 2026)", data["answer"])

    def test_answers_sales_summary(self):
        data = self.answer("Berapa total dus terjual minggu lalu?")
        self.assertEqual((data["intent"], data["answerType"]), ("penjualan", "data"))
        self.assertIn("23 Nov 2026 sampai 29 Nov 2026: total 88 dus", data["answer"])
        self.assertIn("Produk terlaris: Produk A 40 dus", data["answer"])

    def test_combines_topics_in_one_question(self):
        data = self.answer("Berapa stok Produk A dan toko mana yang masih bon?")
        self.assertIn("Stok Produk A: 35 dus", data["answer"])
        self.assertIn("2 toko masih bon", data["answer"])

    def test_missing_context_for_matched_topic_is_no_data(self):
        data = self.answer(
            "Berapa stok Produk A?", {"receivables": CONTEXT["receivables"]}
        )
        self.assertEqual(data["answerType"], "no_data")
        self.assertEqual(
            data["answer"], "Maaf, data tersebut tidak tersedia di aplikasi."
        )

    def test_unrelated_question_keeps_the_llm_error(self):
        with llm_down():
            response = self.ask("Ceritakan sejarah sepak bola.")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["responseCode"], "14")

    def test_disabled_by_default_keeps_contract_errors(self):
        with patch.dict(os.environ, {"CHAT_FALLBACK": ""}), llm_down("15", 429):
            response = self.ask("Berapa stok Produk A?")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["responseCode"], "15")

    def test_unconfigured_llm_is_not_hidden_by_fallback(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), llm_down():
            response = self.ask("Berapa stok Produk A?")
        self.assertEqual(response.status_code, 503)

    def test_other_errors_are_not_masked(self):
        with llm_down("99", 500):
            response = self.ask("Berapa stok Produk A?")
        self.assertEqual(response.status_code, 500)
