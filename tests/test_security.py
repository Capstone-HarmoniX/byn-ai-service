import os
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.chat_models import StockItem
from app.dashboard import DashboardError, dashboard_source
from app.forecast_model import DEFAULT_MODEL_DIR, read_model
from app.llm import LOCAL_COMPLETIONS_URL, read_llm_chain, redact_contact
from app.main import create_app
from app.security import MAX_BODY, TrafficGuard

TEST_KEY = "test-only-fixture-0123456789-abcdef"


class SecurityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {"APP_ENV": "production", "AI_SERVICE_API_KEY": TEST_KEY},
                clear=True,
            )
        )

    def test_demo_swagger_with_auth(self):
        os.environ.update(APP_ENV="demo", ENABLE_DOCS="true")
        with TestClient(create_app()) as client:
            self.assertIn("Swagger UI", client.get("/docs").text)
            paths = client.get("/openapi.json").json()["paths"]
            self.assertEqual(sum(k.startswith("/api/v1/dashboard/") for k in paths), 8)
            self.assertTrue(paths["/api/v1/chat"]["post"]["security"])
            self.assertEqual(client.get("/api/v1/health").status_code, 200)
            self.assertEqual(client.post("/api/v1/chat", json={}).status_code, 401)

    def test_production_health(self):
        with TestClient(create_app()) as client:
            for path in ["/docs", "/redoc", "/openapi.json"]:
                self.assertEqual(client.get(path).status_code, 404)
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            self.assertEqual(client.get("/api/v1/health").status_code, 401)
            result = client.get("/api/v1/health", headers={"X-API-Key": TEST_KEY})
            self.assertTrue(result.json()["data"]["modelLoaded"])
            self.assertEqual(result.headers["cache-control"], "no-store")
            self.assertEqual(result.headers["x-content-type-options"], "nosniff")

    def test_key_rotation(self):
        old = TEST_KEY + "-old"
        os.environ["AI_SERVICE_PREVIOUS_KEY"] = old
        with TestClient(create_app()) as client:
            for key in [TEST_KEY, old]:
                self.assertEqual(
                    client.get(
                        "/api/v1/health", headers={"X-API-Key": key}
                    ).status_code,
                    200,
                )
            del os.environ["AI_SERVICE_PREVIOUS_KEY"]
            self.assertEqual(
                client.get("/api/v1/health", headers={"X-API-Key": old}).status_code,
                401,
            )

    def test_fail_closed_configuration(self):
        for changes in [
            {"AI_SERVICE_API_KEY": "short"},
            {"APP_ENV": "typo"},
            {"ENABLE_DOCS": "maybe"},
            {
                "SUPABASE_URL": "http://example.org",
                "ALLOWED_UPSTREAM_HOSTS": "example.org",
            },
            {
                "LLM_FALLBACK_1_API_KEY": "test",
                "LLM_FALLBACK_1_MODEL": "test",
                "LLM_FALLBACK_1_PROVIDER": "openrouter",
            },
            {"TELEGRAM_BOT_TOKEN": "1:test", "TELEGRAM_OWNER_CHAT_ID": "42"},
            {
                "TELEGRAM_BOT_TOKEN": "1:test",
                "ALLOWED_UPSTREAM_HOSTS": "api.telegram.org",
            },
        ]:
            with (
                self.subTest(fields=list(changes)),
                patch.dict(os.environ, changes),
                self.assertRaises(ValueError),
            ):
                create_app()

    def test_allowlisted_provider(self):
        os.environ.update(
            LLM_PROVIDER="openrouter",
            LLM_API_KEY="test",
            LLM_MODEL="test",
            ALLOWED_UPSTREAM_HOSTS="openrouter.ai",
        )
        create_app()

    def test_local_model_needs_no_allowlist_entry(self):
        os.environ["LLM_FALLBACK_1_PROVIDER"] = "local"
        # The address is fixed, so this cannot open another plain HTTP upstream.
        os.environ["LLM_FALLBACK_1_BASE_URL"] = "http://example.org/v1"
        create_app()
        self.assertEqual(
            [config.completions_url for config in read_llm_chain()],
            [LOCAL_COMPLETIONS_URL],
        )

    def test_rate_limit_does_not_block_liveness(self):
        os.environ["API_RPM"] = "1"
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/v1/health").status_code, 401)
            result = client.get("/api/v1/health")
            self.assertEqual(result.status_code, 429)
            self.assertIn("retry-after", result.headers)
            self.assertEqual(client.get("/health").status_code, 200)

    def test_capacity_guard(self):
        guard = TrafficGuard(create_app(), mode="production")
        guard.active = guard.capacity
        client = TestClient(guard)
        self.assertEqual(client.get("/api/v1/health").status_code, 503)
        self.assertEqual(client.get("/health").status_code, 200)

    def test_request_size(self):
        with TestClient(create_app()) as client:
            for body in [b" " * (MAX_BODY + 1), iter([b" " * MAX_BODY, b"x"])]:
                self.assertEqual(
                    client.post("/api/v1/chat", content=body).status_code, 413
                )

    def test_dashboard_access_before_data(self):
        authorized = UUID(int=1)
        os.environ["DASHBOARD_USER_IDS"] = str(authorized)
        service = create_app()
        factory = service.state.dashboard_source_factory = Mock()
        request = Request({"type": "http", "app": service})
        with self.assertRaises(DashboardError) as caught:
            dashboard_source(request, UUID(int=2))
        self.assertEqual(caught.exception.status, 403)
        factory.assert_not_called()
        dashboard_source(request, authorized)
        factory.assert_called_once_with(authorized)

    def test_integrity_before_deserialization(self):
        for pin in ["MODEL_HASH", "METADATA_HASH"]:
            with (
                patch("app.forecast_model." + pin, "invalid"),
                patch("app.forecast_model.joblib.load") as load,
                self.assertRaises(ValueError),
            ):
                read_model(DEFAULT_MODEL_DIR, verify=True)
            load.assert_not_called()

    def test_contact_masking(self):
        self.assertEqual(
            redact_contact("a@example.org +62 812-3456-7890 300 dus"),
            "[email] [telepon] 300 dus",
        )

    def test_chat_field_limits(self):
        with self.assertRaises(ValidationError):
            StockItem(productId="id", productName="X" * 201, stockDus=2, minStockDus=1)
