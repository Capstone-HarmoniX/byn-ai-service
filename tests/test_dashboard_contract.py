import os
import unittest
from datetime import date
from functools import partial
from unittest.mock import Mock, patch
from uuid import UUID

import httpx
from fastapi.testclient import TestClient

from app.dashboard_models import (
    AvailableStock,
    DashboardDataSource,
    FinanceSummary,
    PaymentTotals,
    ProductSales,
    ReceivablesBucket,
    StockSummary,
)
from app.main import app

PREFIX = "/api/v1/dashboard"
HEADERS = {"Authorization": "Bearer test-user-token"}
USER = UUID("dbdbc544-1ca5-499c-98a1-5742a5901faa")
PRODUCT = UUID("cf881e49-93d1-4a7d-a150-4a8f9449a0a1")
PERIOD = "?startDate=2026-10-02&endDate=2026-12-03&storeType=agen"
ROUTES = {
    "stock/summary": "",
    "stock/product-ranking": "?period=quarter&sort=desc",
    "stock/available-vs-prediction": f"?productId={PRODUCT}&horizonWeeks=2",
    "stock/monthly-demand-heatmap": f"?productId={PRODUCT}&year=2026",
    "finance/summary": "",
    "finance/sales-trend": PERIOD,
    "finance/payment-methods": PERIOD,
    "finance/receivables/aging": "",
}


class DashboardContractTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SUPABASE_URL": "https://dashboard.example",
                    "SUPABASE_PUBLISHABLE_KEY": "test-publishable-key",
                    "MODEL_DIR": "tests/no-model",
                },
            )
        )
        self.enterContext(patch("app.dashboard.today", return_value=date(2026, 12, 9)))
        self.auth_response = httpx.Response(200, json={"id": str(USER)})
        auth_client = partial(
            httpx.AsyncClient, transport=httpx.MockTransport(self.auth_request)
        )
        self.enterContext(patch("app.dashboard.httpx.AsyncClient", auth_client))
        self.client = self.enterContext(TestClient(app))

    def auth_request(self, request):
        self.assertEqual(str(request.url), "https://dashboard.example/auth/v1/user")
        self.assertEqual(request.headers["Authorization"], HEADERS["Authorization"])
        self.assertEqual(request.headers["apikey"], "test-publishable-key")
        return self.auth_response

    def dashboard(self, path, query=None, headers=HEADERS):
        url = f"{PREFIX}/{path}{ROUTES[path] if query is None else query}"
        return self.client.get(url, headers=headers)

    def test_openapi_exposes_all_eight_authenticated_get_routes(self):
        schema = self.client.get("/openapi.json").json()
        dashboard_paths = {
            path: methods
            for path, methods in schema["paths"].items()
            if path.startswith(PREFIX)
        }
        self.assertEqual(set(dashboard_paths), {f"{PREFIX}/{path}" for path in ROUTES})
        for methods in dashboard_paths.values():
            self.assertEqual(set(methods), {"get"})
            self.assertEqual(methods["get"]["security"], [{"SupabaseJWT": []}])
            self.assertNotIn("422", methods["get"]["responses"])

    def test_all_eight_routes_require_auth_and_fail_explicitly_without_source(self):
        for path in ROUTES:
            with self.subTest(path=path):
                unauthorized = self.dashboard(path, headers={})
                self.assertEqual(unauthorized.status_code, 401)
                self.assertEqual(unauthorized.headers["WWW-Authenticate"], "Bearer")
                response = self.dashboard(path)
                self.assertEqual(response.status_code, 501, response.text)
                self.assertEqual(response.json()["error"]["code"], "NOT_IMPLEMENTED")

    def test_invalid_anonymous_and_unverifiable_users_cannot_load_data(self):
        for auth_response, status, code in (
            (httpx.Response(401), 401, "UNAUTHORIZED"),
            (httpx.Response(503), 503, "AUTH_UNAVAILABLE"),
            (httpx.Response(200, json={}), 503, "AUTH_UNAVAILABLE"),
            (
                httpx.Response(200, json={"id": str(USER), "is_anonymous": True}),
                403,
                "FORBIDDEN",
            ),
        ):
            with self.subTest(error=code):
                self.auth_response = auth_response
                response = self.dashboard("finance/summary")
                self.assertEqual(response.status_code, status, response.text)
                self.assertEqual(response.json()["error"]["code"], code)

    def test_query_validation_uses_dashboard_error_shape(self):
        for path, query, field in (
            ("stock/product-ranking", "?period=decade&sort=desc", "period"),
            ("stock/product-ranking", "?period=week&sort=desc&limit=101", "limit"),
            (
                "stock/available-vs-prediction",
                f"?productId={PRODUCT}&horizonWeeks=3",
                "horizonWeeks",
            ),
            (
                "stock/monthly-demand-heatmap",
                "?productId=invalid&year=2026",
                "productId",
            ),
            (
                "finance/sales-trend",
                "?startDate=2026-12-03&endDate=2026-12-02&storeType=agen",
                "endDate",
            ),
            ("finance/payment-methods", PERIOD + "&groupBy=quarter", "groupBy"),
            ("finance/receivables/aging", "?ageBuckets=0-7,9%2B", "ageBuckets"),
        ):
            with self.subTest(path=path, field=field):
                response = self.dashboard(path, query=query)
                self.assertEqual(response.status_code, 400, response.text)
                error = response.json()["error"]
                self.assertEqual(error["code"], "VALIDATION_ERROR")
                self.assertEqual(error["details"], {"field": field})

    def test_successful_queries_match_all_dashboard_response_shapes(self):
        source = Mock(spec=DashboardDataSource)
        source.stock_summary.return_value = StockSummary(
            totalDemandWeeklyDus=1250,
            totalWarehouseStockDus=4200,
            productsNeedRestock=3,
        )
        source.product_ranking.return_value = [
            ProductSales(productId=PRODUCT, productName="Beras", soldDus=240)
        ]
        source.available_stock.return_value = AvailableStock(
            productName="Beras", availableStockDus=120
        )
        source.monthly_demand.return_value = {1: 82, 3: 105}
        source.finance_summary.return_value = FinanceSummary(
            salesThisWeekRp=24500000, totalReceivablesRp=8750000
        )
        source.sales_trend.return_value = {"2026-10": 48200000, "2026-12": 24500000}
        source.payment_methods.return_value = [
            PaymentTotals(
                period="2026-10",
                cashAmountRp=32,
                bonAmountRp=12,
                cashCount=45,
                bonCount=18,
            )
        ]
        source.receivables_aging.return_value = [
            ReceivablesBucket(bucket="8-30", receivableRp=3200000, paymentCount=7)
        ]
        factory = Mock(return_value=source)
        payloads = {}
        with patch.object(app.state, "dashboard_source_factory", factory, create=True):
            for path in ROUTES:
                response = self.dashboard(path)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                payloads[path] = response.json()

        factory.assert_called_with(USER)
        self.assertEqual(factory.call_count, 8)
        week = {
            "weekStart": "2026-12-07",
            "weekEnd": "2026-12-13",
            "timezone": "Asia/Jakarta",
        }
        stock = payloads["stock/summary"]
        self.assertEqual(stock["meta"], week)
        self.assertIsNone(stock["data"]["predictedDemandNextWeekDus"])
        self.assertEqual(payloads["stock/product-ranking"]["data"][0]["rank"], 1)
        source.product_ranking.assert_called_once_with(
            date(2026, 10, 1), date(2026, 12, 31), "desc", 5
        )
        comparison = payloads["stock/available-vs-prediction"]["data"]
        self.assertEqual(comparison["horizonWeeks"], 2)
        self.assertEqual(comparison["availableStockDus"], 120)
        self.assertEqual(comparison["predictionStatus"], "unavailable")
        self.assertIsNone(comparison["predictedDemandDus"])
        heatmap = payloads["stock/monthly-demand-heatmap"]
        self.assertEqual(len(heatmap["data"]), 12)
        self.assertEqual(heatmap["data"][1], {"month": 2, "demandDus": 0})
        self.assertEqual(payloads["finance/summary"]["meta"], week)
        trend = payloads["finance/sales-trend"]["data"]
        self.assertEqual(trend[1], {"month": "2026-11", "salesRp": 0})
        self.assertEqual(
            payloads["finance/payment-methods"]["meta"]["groupBy"], "month"
        )
        aging = payloads["finance/receivables/aging"]
        self.assertEqual(aging["meta"]["asOfDate"], "2026-12-09")
        self.assertEqual(
            aging["data"][0], {"bucket": "0-7", "receivableRp": 0, "paymentCount": 0}
        )
        self.assertEqual(aging["data"][1]["receivableRp"], 3200000)

    def test_missing_products_and_query_failures_have_controlled_errors(self):
        source = Mock(spec=DashboardDataSource)
        source.available_stock.return_value = None
        source.monthly_demand.return_value = None
        source.finance_summary.side_effect = RuntimeError("connection failed")
        with patch.object(
            app.state,
            "dashboard_source_factory",
            Mock(return_value=source),
            create=True,
        ):
            for path in (
                "stock/available-vs-prediction",
                "stock/monthly-demand-heatmap",
            ):
                response = self.dashboard(path)
                self.assertEqual(response.status_code, 404, response.text)
                self.assertEqual(response.json()["error"]["code"], "PRODUCT_NOT_FOUND")
            with self.assertLogs("app.dashboard", "ERROR"):
                failure = self.dashboard("finance/summary")
            self.assertEqual(failure.status_code, 500, failure.text)
            self.assertEqual(failure.json()["error"]["code"], "INTERNAL_ERROR")
