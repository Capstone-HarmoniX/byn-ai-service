import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.chat_models import ChatReply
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

    def test_untrusted_claims_are_rebuilt_without_logging_input(self):
        cases = [
            (
                "stok",
                "Bukannya stok Produk A 6 dus?",
                "Produk A 6 dus.",
                "Produk A: 35 dus",
                "6 dus",
            ),
            (
                "pembayaran",
                "Berapa bon TOKO-002?",
                "TOKO-002 Rp300.000.",
                "TOKO-002 Rp480.000",
                "300.000",
            ),
            (
                "penjualan",
                "Total penjualan?",
                "Total 99 dus.",
                "total 88 dus",
                "99 dus",
            ),
        ]
        for intent, question, claim, expected, forbidden in cases:
            reply = ChatReply(intent=intent, answerType="data", answer=claim)
            with (
                self.subTest(question=question),
                patch("app.chat.ask_llm", return_value=(reply, None)),
                self.assertLogs("app.chat") as logs,
            ):
                data = self.ask(question).json()["data"]
                self.assertIn(expected, data["answer"])
                self.assertNotIn(forbidden, data["answer"])
                messages = " ".join(logs.output)
                self.assertIn("mode=context_rendered", messages)
                self.assertIn("duration_ms=", messages)
                self.assertNotIn(question, messages)
                self.assertNotIn("TOKO-002", messages)

    def test_unknown_item_or_missing_revenue_is_not_invented(self):
        for intent, question in [
            ("stok", "Berapa stok Produk Z?"),
            ("stok", "Berapa stok Aqua sekarang?"),
            ("pembayaran", "Bon TOKO-999?"),
            ("pembayaran", "Berapa total bon TOKO-002 dan TOKO-999?"),
            ("penjualan", "Berapa omzet?"),
        ]:
            reply = ChatReply(intent=intent, answerType="data", answer="Rp500.000")
            with (
                self.subTest(question=question),
                patch("app.chat.ask_llm", return_value=(reply, None)),
            ):
                self.assertEqual(
                    self.ask(question).json()["data"]["answerType"], "no_data"
                )

    def test_answers_specific_operations_from_context(self):
        context = {
            **CONTEXT,
            "stock": [
                *CONTEXT["stock"],
                {
                    "productId": "PRD-C",
                    "productName": "Produk C",
                    "stockDus": 0,
                    "minStockDus": 0,
                },
            ],
        }
        cases = [
            (
                "stok",
                "Berapa sisa stok Produk B setelah kirim 4 dus?",
                "Stok Produk B 6 dus.",
                "Sisa stok Produk B setelah kirim 4 dus adalah 2 dus.",
            ),
            (
                "stok",
                "Produk mana yang stoknya habis?",
                "Stok Produk B 6 dus.",
                "Stok habis: Produk C.",
            ),
            (
                "stok",
                "Berapa stok minimum Produk A?",
                "Stok Produk A 35 dus.",
                "Stok minimum Produk A: 10 dus.",
            ),
            (
                "pembayaran",
                "Toko mana yang punya bon tertua?",
                "Bon tertua TOKO-001.",
                "Bon tertua sejak 14 Nov 2026: TOKO-002.",
            ),
        ]
        for intent, question, claim, expected in cases:
            reply = ChatReply(intent=intent, answerType="data", answer=claim)
            with (
                self.subTest(question=question),
                patch("app.chat.ask_llm", return_value=(reply, None)),
            ):
                response = self.ask(question, context)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["data"]["answer"], expected)

    def test_short_receivable_status_does_not_replace_requested_amount(self):
        context = {"receivables": [CONTEXT["receivables"][0]]}
        reply = ChatReply(
            intent="pembayaran", answerType="data", answer="TOKO-001 masih bon."
        )
        with patch("app.chat.ask_llm", return_value=(reply, None)):
            data = self.ask("Berapa bon TOKO-001?", context).json()["data"]
        self.assertIn("TOKO-001 Rp300.000", data["answer"])

    def test_scopes_named_sales_and_receivables_before_limiting_results(self):
        context = {
            "salesSummary": {
                **CONTEXT["salesSummary"],
                "topProducts": [
                    *[
                        {"productName": f"Peringkat {i}", "soldDus": 8}
                        for i in range(10)
                    ],
                    {"productName": "Teh", "soldDus": 8},
                ],
            },
            "receivables": [
                *CONTEXT["receivables"],
                dict(CONTEXT["receivables"][0], customerRef="AGEN-11", totalBonRp=10),
            ],
        }
        for intent, question, expected, unrelated in [
            ("penjualan", "Berapa dus Teh terjual?", "Teh 8 dus", "Peringkat"),
            ("pembayaran", "Berapa bon AGEN-11?", "AGEN-11 Rp10", "TOKO-"),
        ]:
            reply = ChatReply(intent=intent, answerType="data", answer="100")
            with (
                self.subTest(question=question),
                patch("app.chat.ask_llm", return_value=(reply, None)),
            ):
                answer = self.ask(question, context).json()["data"]["answer"]
                self.assertIn(expected, answer)
                self.assertNotIn(unrelated, answer)

    def test_long_fallback_respects_response_limit(self):
        context = {
            "stock": [
                dict(CONTEXT["stock"][0], productName="X" * 190 + str(i))
                for i in range(20)
            ]
        }
        answer = self.answer("Stok semua produk?", context)["answer"]
        self.assertLessEqual(len(answer), 2000)
        self.assertIn("layanan AI sedang tidak tersedia", answer)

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

    def test_intent_model_answers_wording_without_a_keyword(self):
        cases = [
            ("Barang apa yang paling laku?", "penjualan", "total 88 dus"),
            ("yg kosong apa aja min", "stok", "Produk B"),
        ]
        for question, intent, expected in cases:
            with self.subTest(question=question):
                data = self.answer(question)
                self.assertEqual((data["intent"], data["answerType"]), (intent, "data"))
                self.assertIn(expected, data["answer"])

    def test_without_intent_model_unknown_wording_keeps_the_llm_error(self):
        with patch.object(app.state, "intent", None), llm_down():
            response = self.ask("Barang apa yang paling laku?")
        self.assertEqual(response.status_code, 503)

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
