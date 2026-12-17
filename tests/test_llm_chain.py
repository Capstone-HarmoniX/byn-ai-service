import itertools
import json
import os
import threading
import time
import unittest
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import httpx2
from fastapi.testclient import TestClient

from app import llm
from app.chat_models import ChatReply
from app.contracts import ContractError
from app.main import app

CHAT = "/api/v1/chat"
HEADERS = {"X-API-Key": "test-service-key"}
PAYLOAD = {
    "sessionId": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
    "question": "Stok Produk A berapa?",
    "context": {
        "stock": [
            {
                "productId": "P1",
                "productName": "Produk A",
                "stockDus": 35,
                "minStockDus": 10,
            }
        ]
    },
}
REPLY = {"intent": "stok", "answerType": "data", "answer": "Stok Produk A 35 dus."}
CLEARED = {
    f"{prefix}{suffix}": ""
    for prefix in ["LLM_"] + [f"LLM_FALLBACK_{n}_" for n in range(1, 4)]
    for suffix in ("PROVIDER", "API_KEY", "MODEL", "BASE_URL")
} | {"LLM_STRATEGY": "", "GEMINI_API_KEY": "", "GEMINI_MODEL": ""}
THREE_PROVIDERS = {
    "LLM_PROVIDER": "openrouter",
    "LLM_API_KEY": "key-a",
    "LLM_MODEL": "model-a",
    "LLM_FALLBACK_1_PROVIDER": "openai",
    "LLM_FALLBACK_1_API_KEY": "key-b",
    "LLM_FALLBACK_1_MODEL": "model-b",
    "LLM_FALLBACK_2_PROVIDER": "anthropic",
    "LLM_FALLBACK_2_API_KEY": "key-c",
    "LLM_FALLBACK_2_MODEL": "model-c",
}


def completion(reply=REPLY):
    return httpx2.Response(
        200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
    )


class LLMChainTests(unittest.TestCase):
    def setUp(self):
        env = CLEARED | {
            "AI_SERVICE_API_KEY": "test-service-key",
            "CHAT_FALLBACK": "",
            "RAG_INDEX_PATH": "",
            "MODEL_DIR": "tests/no-model",
        }
        self.enterContext(patch.dict(os.environ, env))
        self.enterContext(patch("app.llm._rotation", itertools.count()))
        self.client = self.enterContext(TestClient(app))
        self.requests = []

    def upstream(self, respond):
        """Route Chat Completions calls to `respond` and record each request."""

        def record(request):
            self.requests.append(
                json.loads(request.content) | {"_url": str(request.url)}
            )
            return respond(request)

        self.enterContext(
            patch(
                "app.llm.httpx2.AsyncClient",
                side_effect=partial(
                    httpx2.AsyncClient, transport=httpx2.MockTransport(record)
                ),
            )
        )

    def models_tried(self):
        return [request["model"] for request in self.requests]

    def test_oversized_upstream_response_is_rejected(self):
        self.upstream(lambda _request: httpx2.Response(200, content=b"x" * 262145))
        with (
            patch.dict(os.environ, THREE_PROVIDERS),
            self.assertRaises(ContractError) as caught,
        ):
            llm.openai_compatible_reply(
                llm.read_llm_chain()[0], "{}", "x", ChatReply, timeout=2
            )
        self.assertEqual(caught.exception.status, 503)
        self.assertIn("terlalu besar", caught.exception.body.responseMessage)

    def test_named_providers_fill_in_their_base_url(self):
        with patch.dict(os.environ, THREE_PROVIDERS):
            chain = llm.read_llm_chain()
        self.assertEqual(
            [(config.name, config.completions_url) for config in chain],
            [
                ("openrouter", "https://openrouter.ai/api/v1/chat/completions"),
                ("openai", "https://api.openai.com/v1/chat/completions"),
                ("anthropic", "https://api.anthropic.com/v1/chat/completions"),
            ],
        )
        self.assertTrue(all(config.provider == "openai-compatible" for config in chain))

    def test_incomplete_or_unknown_extra_providers_are_skipped(self):
        env = {
            "LLM_PROVIDER": "openai",
            "LLM_API_KEY": "key-a",
            "LLM_MODEL": "model-a",
            # A named provider still needs a model.
            "LLM_FALLBACK_1_PROVIDER": "anthropic",
            "LLM_FALLBACK_1_API_KEY": "key-b",
            "LLM_FALLBACK_2_PROVIDER": "unknown",
            "LLM_FALLBACK_2_API_KEY": "key-c",
            "LLM_FALLBACK_2_MODEL": "model-c",
            # Extra Gemini entries do not borrow the legacy GEMINI_API_KEY.
            "LLM_FALLBACK_3_PROVIDER": "gemini",
            "GEMINI_API_KEY": "legacy-key",
        }
        with patch.dict(os.environ, env):
            chain = llm.read_llm_chain()
        self.assertEqual([config.label for config in chain], ["openai model-a"])

    def test_next_provider_answers_when_one_fails(self):
        def respond(request):
            model = json.loads(request.content)["model"]
            if model == "model-a":
                return httpx2.Response(429, json={})
            if model == "model-b":
                return completion({"intent": "invalid"})
            return completion()

        self.upstream(respond)
        with (
            patch.dict(os.environ, THREE_PROVIDERS),
            self.assertLogs("app.llm") as logs,
        ):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["answer"], REPLY["answer"])
        self.assertEqual(self.models_tried(), ["model-a", "model-b", "model-c"])
        self.assertIn(
            "answered by anthropic model-c after 2 failure(s)", logs.output[-1]
        )
        self.assertNotIn("key-", "".join(logs.output))

    def test_non_text_content_advances_to_next_provider(self):
        contents = iter(([{"text": "bad"}], {"text": "bad"}, json.dumps(REPLY)))
        self.upstream(
            lambda _: httpx2.Response(
                200, json={"choices": [{"message": {"content": next(contents)}}]}
            )
        )
        with patch.dict(os.environ, THREE_PROVIDERS):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["answer"], REPLY["answer"])
        self.assertEqual(self.models_tried(), ["model-a", "model-b", "model-c"])

    def test_last_error_is_returned_when_every_provider_fails(self):
        def respond(request):
            model = json.loads(request.content)["model"]
            return httpx2.Response(503 if model == "model-a" else 429, json={})

        self.upstream(respond)
        with patch.dict(os.environ, THREE_PROVIDERS), self.assertLogs("app.llm"):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["responseCode"], "15")
        self.assertEqual(len(self.requests), 3)

    def test_fallback_strategy_always_starts_with_the_primary(self):
        self.upstream(lambda _request: completion())
        with patch.dict(os.environ, THREE_PROVIDERS):
            for _ in range(3):
                self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(self.models_tried(), ["model-a"] * 3)

    def test_round_robin_rotates_the_first_provider(self):
        self.upstream(lambda _request: completion())
        env = THREE_PROVIDERS | {"LLM_STRATEGY": "round-robin"}
        with patch.dict(os.environ, env):
            for _ in range(4):
                response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
                self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.models_tried(), ["model-a", "model-b", "model-c", "model-a"]
        )

    def test_round_robin_still_falls_back_after_a_failure(self):
        def respond(request):
            model = json.loads(request.content)["model"]
            return httpx2.Response(503, json={}) if model == "model-b" else completion()

        self.upstream(respond)
        env = THREE_PROVIDERS | {"LLM_STRATEGY": "round-robin"}
        with patch.dict(os.environ, env), self.assertLogs("app.llm"):
            self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.models_tried(), ["model-a", "model-b", "model-c"])

    def test_local_model_is_always_tried_last(self):
        def respond(request):
            local = json.loads(request.content)["model"] == llm.LOCAL_MODEL
            return completion() if local else httpx2.Response(429, json={})

        self.upstream(respond)
        env = THREE_PROVIDERS | {"LLM_FALLBACK_1_PROVIDER": "local"}
        for strategy in ("fallback", "round-robin"):
            self.requests.clear()
            with (
                self.subTest(strategy=strategy),
                patch.dict(os.environ, env | {"LLM_STRATEGY": strategy}),
                self.assertLogs("app.llm"),
            ):
                for _ in range(2):
                    response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
                    self.assertEqual(response.status_code, 200)
                self.assertEqual(self.models_tried()[2::3], [llm.LOCAL_MODEL] * 2)
                self.assertEqual(self.requests[2]["_url"], llm.LOCAL_COMPLETIONS_URL)
                self.assertEqual(self.requests[2]["temperature"], 0)
                self.assertNotIn("temperature", self.requests[0])

    def test_unknown_strategy_means_fallback(self):
        with patch.dict(os.environ, {"LLM_STRATEGY": "random"}):
            self.assertEqual(llm.read_strategy(), "fallback")

    def test_schema_sent_to_providers_has_no_length_limits(self):
        self.upstream(lambda _request: completion())
        with patch.dict(os.environ, THREE_PROVIDERS):
            self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        schema = self.requests[0]["response_format"]["json_schema"]["schema"]
        self.assertNotIn("minLength", json.dumps(schema))
        self.assertNotIn("maxLength", json.dumps(schema))
        self.assertEqual(schema["properties"]["answer"]["type"], "string")

    def test_reply_longer_than_the_contract_is_rejected(self):
        self.upstream(lambda _request: completion(REPLY | {"answer": "x" * 2001}))
        with patch.dict(os.environ, THREE_PROVIDERS), self.assertLogs("app.llm"):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["responseCode"], "14")

    def test_slow_reply_is_cut_off_at_the_attempt_deadline(self):
        class Trickle(BaseHTTPRequestHandler):
            # Like OpenRouter: keep the connection alive with whitespace.
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                try:
                    for _ in range(40):
                        self.wfile.write(b"\n")
                        self.wfile.flush()
                        time.sleep(0.1)
                except OSError:
                    pass

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        config = llm.LLMConfig(
            "openai-compatible",
            "model-a",
            "key-a",
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
        )
        started = time.monotonic()
        with self.assertRaises(ContractError) as raised:
            llm.openai_compatible_reply(config, "{}", "x", ChatReply, timeout=0.5)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(raised.exception.body.responseCode, "14")
        self.assertEqual(
            raised.exception.body.responseMessage, "Layanan LLM terlalu lama merespons."
        )

    def test_headers_and_body_share_one_deadline(self):
        class DelayedCompletion(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep(0.35)
                self.send_response(200)
                self.end_headers()
                time.sleep(0.35)
                try:
                    self.wfile.write(completion().content)
                except OSError:
                    pass

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), DelayedCompletion) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            config = llm.LLMConfig(
                "openai-compatible",
                "test",
                "key",
                f"http://127.0.0.1:{server.server_port}",
            )
            try:
                with self.assertRaises(ContractError) as raised:
                    llm.openai_compatible_reply(
                        config, "{}", "x", ChatReply, timeout=0.6
                    )
                self.assertEqual(
                    raised.exception.body.responseMessage,
                    "Layanan LLM terlalu lama merespons.",
                )
            finally:
                server.shutdown()

    def test_request_disables_streaming_and_describes_the_schema(self):
        self.upstream(lambda _request: completion())
        with patch.dict(os.environ, THREE_PROVIDERS):
            self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        body = self.requests[0]
        self.assertIs(body["stream"], False)
        self.assertEqual(body["max_tokens"], 2048)
        self.assertNotIn("productId", body["messages"][1]["content"])
        system = body["messages"][0]["content"]
        self.assertIn("Balas hanya dengan satu objek JSON", system)
        self.assertIn('"answerType"', system)
        self.assertIn(llm.FEW_SHOT_EXAMPLES, system)

    def test_few_shot_replies_fit_the_schema_and_cover_every_label(self):
        replies = [
            ChatReply.model_validate_json(line.removeprefix("Balasan: "))
            for line in llm.FEW_SHOT_EXAMPLES.splitlines()
            if line.startswith("Balasan: ")
        ]
        self.assertEqual(
            {reply.intent for reply in replies},
            {"stok", "penjualan", "pembayaran", "lainnya"},
        )
        self.assertEqual(
            {reply.answerType for reply in replies}, {"data", "no_data", "out_of_scope"}
        )

    def test_reply_wrapped_in_a_code_fence_is_accepted(self):
        fenced = f"```json\n{json.dumps(REPLY)}\n```"
        self.upstream(
            lambda _request: httpx2.Response(
                200, json={"choices": [{"message": {"content": fenced}}]}
            )
        )
        with patch.dict(os.environ, THREE_PROVIDERS):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["answer"], REPLY["answer"])

    def test_time_budget_skips_remaining_providers(self):
        with patch.dict(os.environ, THREE_PROVIDERS):
            chain = llm.read_llm_chain()
        clock = iter([0.0, 0.0, 24.0])
        with (
            patch("app.llm.time", monotonic=lambda: next(clock)),
            patch(
                "app.llm.openai_compatible_reply",
                side_effect=ContractError(503, "14", "down"),
            ) as call,
            self.assertLogs("app.llm") as logs,
            self.assertRaises(ContractError),
        ):
            llm.ask_chain(chain, "{}", "x", ChatReply)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.args[-1], llm.ATTEMPT_TIMEOUT_SECONDS)
        self.assertIn("time budget used up after 1 attempt(s)", logs.output[-1])

    def test_last_provider_gets_the_remaining_time(self):
        with patch.dict(os.environ, THREE_PROVIDERS):
            chain = llm.read_llm_chain()
        with patch(
            "app.llm.openai_compatible_reply", return_value=json.dumps(REPLY)
        ) as call:
            llm.ask_chain(chain[-1:], "{}", "x", ChatReply)
        self.assertGreater(call.call_args.args[-1], llm.ATTEMPT_TIMEOUT_SECONDS)

    def test_gemini_extra_provider_receives_the_attempt_timeout(self):
        env = {
            "LLM_PROVIDER": "openai",
            "LLM_API_KEY": "key-a",
            "LLM_MODEL": "model-a",
            "LLM_FALLBACK_1_PROVIDER": "gemini",
            "LLM_FALLBACK_1_API_KEY": "key-g",
        }
        self.upstream(lambda _request: httpx2.Response(503, json={}))
        with (
            patch.dict(os.environ, env),
            patch("app.gemini.generate_reply", return_value=json.dumps(REPLY)) as gen,
            self.assertLogs("app.llm"),
        ):
            response = self.client.post(CHAT, json=PAYLOAD, headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(gen.call_args.kwargs["api_key"], "key-g")
        self.assertGreater(gen.call_args.kwargs["timeout"], 0)

    def test_health_counts_extra_providers_as_configured(self):
        env = {
            "LLM_FALLBACK_1_PROVIDER": "openai",
            "LLM_FALLBACK_1_API_KEY": "key-b",
            "LLM_FALLBACK_1_MODEL": "model-b",
        }
        health = "/api/v1/health"
        self.assertFalse(self.client.get(health).json()["data"]["llmConfigured"])
        with patch.dict(os.environ, env):
            self.assertTrue(self.client.get(health).json()["data"]["llmConfigured"])


if __name__ == "__main__":
    unittest.main()
