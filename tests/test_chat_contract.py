import json
import os
import unittest
from datetime import datetime
from unittest.mock import patch

import httpx2
from fastapi.testclient import TestClient
from google import genai
from google.genai import types

from app.main import app

CHAT = "/api/v1/chat"
HEALTH = "/api/v1/health"
HEADERS = {"X-API-Key": "test-service-key"}
PAYLOAD = {
    "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "question": "Toko mana yang masih bon?",
    "context": {
        "receivables": [
            {
                "customerRef": "TOKO-001",
                "totalBonRp": 300000,
                "oldestBonDate": "2026-11-16",
            }
        ]
    },
}


def gemini_result(intent, answer_type, answer):
    text = json.dumps({"intent": intent, "answerType": answer_type, "answer": answer})
    return httpx2.Response(
        200,
        json={"candidates": [{"content": {"parts": [{"text": text}]}}]},
    )


class ChatContractTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AI_SERVICE_API_KEY": "test-service-key",
                    "LLM_PROVIDER": "",
                    "LLM_API_KEY": "",
                    "LLM_MODEL": "",
                    "LLM_BASE_URL": "",
                    "GEMINI_API_KEY": "",
                    "GEMINI_MODEL": "",
                    "RAG_INDEX_PATH": "",
                    "MODEL_DIR": "tests/no-model",
                },
            )
        )
        self.client = self.enterContext(TestClient(app))

    def assert_api_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(set(body), {"responseMessage", "responseCode", "data"})
        self.assertEqual(body["responseCode"], code)
        self.assertIsNone(body["data"])

    def test_health_reports_configured_llm_and_unloaded_forecast(self):
        response = self.client.get(HEALTH)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "responseMessage": "Layanan aktif.",
                "responseCode": "00",
                "data": {
                    "status": "ok",
                    "modelLoaded": False,
                    "llmConfigured": False,
                    "ragLoaded": False,
                    "embeddingProvider": None,
                },
            },
        )
        with patch.dict(os.environ, {"GEMINI_API_KEY": "provider-key"}):
            self.assertTrue(self.client.get(HEALTH).json()["data"]["llmConfigured"])

    def test_openapi_describes_contract_error_codes(self):
        schema = self.client.get("/openapi.json").json()
        self.assertIn(HEALTH, schema["paths"])
        responses = schema["paths"][CHAT]["post"]["responses"]
        self.assertTrue(
            {"200", "400", "401", "415", "429", "500", "503"} <= responses.keys()
        )
        self.assertNotIn("422", responses)

    def test_requires_service_key_and_provider_configuration(self):
        self.assert_api_error(self.client.post(CHAT, json=PAYLOAD), 401, "16")
        self.assert_api_error(
            self.client.post(CHAT, json=PAYLOAD, headers=HEADERS), 503, "14"
        )

    def test_rejects_incorrect_content_type_and_invalid_requests(self):
        self.assert_api_error(
            self.client.post(CHAT, content="{}", headers=HEADERS), 415, "12"
        )
        for payload, code in (
            (PAYLOAD | {"question": "  "}, "11"),
            (PAYLOAD | {"sessionId": "invalid"}, "12"),
            (PAYLOAD | {"context": {}}, "12"),
            (PAYLOAD | {"question": "x" * 501}, "12"),
        ):
            with self.subTest(code=code, payload=payload):
                self.assert_api_error(
                    self.client.post(CHAT, json=payload, headers=HEADERS), 400, code
                )
        headers = HEADERS | {"Content-Type": "application/json; charset=utf-8"}
        self.assert_api_error(
            self.client.post(CHAT, content="{", headers=headers), 400, "12"
        )
        too_many = [
            {
                "productId": f"P{index}",
                "productName": "Produk",
                "stockDus": 1,
                "minStockDus": 0,
            }
            for index in range(51)
        ]
        self.assert_api_error(
            self.client.post(
                CHAT,
                json=PAYLOAD | {"context": {"stock": too_many}},
                headers=HEADERS,
            ),
            400,
            "12",
        )

    def test_preserves_session_and_sends_only_question_and_context_to_gemini(self):
        def respond(request):
            self.assertTrue(request.url.path.endswith(":generateContent"))
            body = json.loads(request.content)
            self.assertEqual(
                json.loads(body["contents"][0]["parts"][0]["text"]),
                {"question": PAYLOAD["question"], "context": PAYLOAD["context"]},
            )
            self.assertEqual(
                body["generationConfig"]["responseMimeType"], "application/json"
            )
            return gemini_result(
                "pembayaran", "data", "TOKO-001 memiliki bon Rp300.000."
            )

        response = self.call_with_mock_gemini(respond)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["responseCode"], "00")
        generated = datetime.fromisoformat(result["data"].pop("generatedAt"))
        self.assertIsNotNone(generated.tzinfo)
        self.assertEqual(
            result["data"],
            {
                "sessionId": PAYLOAD["sessionId"],
                "intent": "pembayaran",
                "answerType": "data",
                "answer": "TOKO-001 memiliki bon Rp300.000.",
            },
        )

    def test_missing_relevant_data_and_out_of_scope_return_fixed_replies(self):
        cases = [
            ("stok", "data", "no_data"),
            ("lainnya", "data", "out_of_scope"),
            ("pembayaran", "no_data", "no_data"),
        ]
        for intent, upstream_type, expected_type in cases:
            with self.subTest(intent=intent, upstream_type=upstream_type):
                reply = gemini_result(intent, upstream_type, "Upstream text")
                response = self.call_with_mock_gemini(
                    lambda _request, reply=reply: reply
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["data"]["answerType"], expected_type)
                self.assertNotIn("Upstream text", response.json()["data"]["answer"])

    def test_maps_quota_timeout_and_invalid_provider_output_to_contract_errors(self):
        def quota(_request):
            return httpx2.Response(
                429, json={"error": {"code": 429, "message": "Quota"}}
            )

        def timeout(request):
            raise httpx2.ReadTimeout("Timed out", request=request)

        self.assert_api_error(self.call_with_mock_gemini(quota), 429, "15")
        self.assert_api_error(self.call_with_mock_gemini(timeout), 503, "14")
        invalid = self.call_with_mock_gemini(
            lambda _request: gemini_result("invalid", "data", "Bad intent")
        )
        self.assert_api_error(invalid, 503, "14")

    def test_chat_uses_configured_openai_compatible_provider(self):
        def respond(request):
            self.assertEqual(str(request.url), "https://llm.test/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-other-key")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "test-other-model")
            self.assertEqual(body["response_format"]["type"], "json_schema")
            assert "sessionId" not in json.loads(body["messages"][1]["content"])
            reply = json.dumps(
                {
                    "intent": "pembayaran",
                    "answerType": "data",
                    "answer": "TOKO-001 masih bon.",
                }
            )
            return httpx2.Response(
                200, json={"choices": [{"message": {"content": reply}}]}
            )

        env = {
            "LLM_PROVIDER": "openai-compatible",
            "LLM_API_KEY": "test-other-key",
            "LLM_MODEL": "test-other-model",
            "LLM_BASE_URL": "https://llm.test/v1/",
        }
        with (
            patch.dict(os.environ, env),
            patch(
                "app.llm.httpx2.AsyncClient",
                return_value=httpx2.AsyncClient(
                    transport=httpx2.MockTransport(respond)
                ),
            ),
        ):
            self.assertTrue(self.client.get(HEALTH).json()["data"]["llmConfigured"])
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["answer"], "TOKO-001 masih bon.")

    def test_selected_provider_does_not_reuse_legacy_gemini_key(self):
        env = {
            "LLM_PROVIDER": "openai-compatible",
            "LLM_MODEL": "test-other-model",
            "LLM_BASE_URL": "https://llm.test/v1",
            "GEMINI_API_KEY": "legacy-test-key",
        }
        with patch.dict(os.environ, env), patch("app.llm.httpx2.AsyncClient") as post:
            self.assertFalse(self.client.get(HEALTH).json()["data"]["llmConfigured"])
            self.assert_api_error(
                self.client.post(CHAT, json=PAYLOAD, headers=HEADERS), 503, "14"
            )
            post.assert_not_called()

    def test_general_condition_is_summarized_when_the_model_refuses(self):
        payload = {
            "sessionId": PAYLOAD["sessionId"],
            "question": "Gimana kondisinya?",
            "context": {
                "stock": [
                    {
                        "productId": "PRD-A",
                        "productName": "Produk A",
                        "stockDus": 35,
                        "minStockDus": 10,
                    }
                ],
                "receivables": PAYLOAD["context"]["receivables"],
            },
        }
        reply = gemini_result("lainnya", "out_of_scope", "Di luar cakupan.")
        response = self.call_with_mock_gemini(lambda _request: reply, payload)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["answerType"], "data")
        self.assertIn("Produk A", data["answer"])
        self.assertIn("35 dus", data["answer"])
        self.assertIn("TOKO-001", data["answer"])
        self.assertNotIn("Di luar cakupan", data["answer"])
        self.assertNotIn("bisa membantu menjawab", data["answer"])

        empty = self.call_with_mock_gemini(
            lambda _request: reply,
            payload | {"context": {"stock": []}},
        )
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["data"]["answerType"], "no_data")

    def call_with_mock_gemini(self, respond, payload=None):
        with httpx2.Client(transport=httpx2.MockTransport(respond)) as transport_client:
            provider = genai.Client(
                api_key="test-provider-key",
                vertexai=False,
                http_options=types.HttpOptions(
                    base_url="https://gemini.test",
                    httpx_client=transport_client,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-provider-key"}),
                patch("app.gemini.genai.Client", return_value=provider),
            ):
                return self.client.post(CHAT, json=payload or PAYLOAD, headers=HEADERS)
