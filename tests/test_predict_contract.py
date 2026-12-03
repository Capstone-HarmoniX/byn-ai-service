import os
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.predict import SalesEntry, forecast_demand

PREDICT = "/api/v1/predict/stock"
HEADERS = {"X-API-Key": "test-service-key"}


def history(quantities, start=date(2026, 11, 1), step=1):
    return [
        {"date": (start + timedelta(days=i * step)).isoformat(), "qtyDus": qty}
        for i, qty in enumerate(quantities)
    ]


def product(product_id, current, minimum, sales=None):
    return {
        "productId": product_id,
        "productName": f"Produk {product_id}",
        "currentStockDus": current,
        "minStockDus": minimum,
        "salesHistory": history([2] * 14) if sales is None else sales,
    }


class PredictContractTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AI_SERVICE_API_KEY": "test-service-key",
                    "MODEL_DIR": "tests/no-model",
                },
            )
        )
        self.client = self.enterContext(TestClient(app))

    def post(self, payload, headers=HEADERS):
        return self.client.post(PREDICT, json=payload, headers=headers)

    def assert_api_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(set(body), {"responseMessage", "responseCode", "data"})
        self.assertEqual(body["responseCode"], code)
        self.assertIsNone(body["data"])

    def test_returns_demand_restock_and_status_per_product(self):
        payload = {
            "horizonDays": 7,
            "products": [
                product("P001", 50, 10),
                product("P002", 8, 10),
                product("P003", 20, 10),
            ],
        }
        response = self.post(payload)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["responseCode"], "00")
        data = body["data"]
        generated = datetime.fromisoformat(data.pop("generatedAt"))
        self.assertIsNotNone(generated.tzinfo)
        self.assertEqual(
            data,
            {
                "modelName": "baseline_moving_average",
                "modelVersion": "0.1.0",
                "horizonDays": 7,
                "predictions": [
                    {
                        "productId": "P001",
                        "predictedDemandDus": 14,
                        "recommendedRestockDus": 0,
                        "stockStatus": "aman",
                    },
                    {
                        "productId": "P002",
                        "predictedDemandDus": 14,
                        "recommendedRestockDus": 16,
                        "stockStatus": "kritis",
                    },
                    {
                        "productId": "P003",
                        "predictedDemandDus": 14,
                        "recommendedRestockDus": 4,
                        "stockStatus": "menipis",
                    },
                ],
            },
        )

    def test_forecast_uses_last_28_calendar_days_and_rounds_up(self):
        def entries(rows):
            return [SalesEntry.model_validate(row) for row in rows]

        old_then_recent = entries(history([100] * 12 + [1] * 28))
        self.assertEqual(forecast_demand(old_then_recent, 7), 7)

        # Delivery every 3–4 days: 5 dus per entry over 14 entries spanning 46 days,
        # but only the last 28 days count (8 entries, 40 dus).
        sparse = entries(
            history([5] * 14, step=3)[:-1] + history([5], date(2026, 12, 16))
        )
        self.assertEqual(forecast_demand(sparse, 7), 10)
        self.assertEqual(forecast_demand(entries(history([1] * 14)), 1), 1)
        self.assertEqual(forecast_demand(entries(history([0] * 14)), 30), 0)

    def test_requires_service_key(self):
        payload = {"horizonDays": 7, "products": [product("P001", 50, 10)]}
        self.assert_api_error(self.post(payload, headers={}), 401, "16")

    def test_rejects_short_history_with_code_13(self):
        payload = {
            "horizonDays": 7,
            "products": [
                product("P001", 50, 10),
                product("P002", 8, 10, history([3] * 13)),
            ],
        }
        response = self.post(payload)
        self.assert_api_error(response, 400, "13")
        self.assertIn("minimal 14 entri", response.json()["responseMessage"])

    def test_rejects_invalid_requests(self):
        valid = product("P001", 50, 10)
        bad_date = product(
            "P001", 50, 10, history([2] * 13) + [{"date": "2026-13-01", "qtyDus": 1}]
        )
        negative = product("P001", 50, 10, history([2] * 13 + [-1]))
        duplicate = product("P001", 50, 10, history([2] * 13) + history([2])[:1])
        cases = [
            ({"products": [valid]}, "11"),
            ({"horizonDays": 7}, "11"),
            ({"horizonDays": 7, "products": []}, "11"),
            ({"horizonDays": 0, "products": [valid]}, "12"),
            ({"horizonDays": 31, "products": [valid]}, "12"),
            ({"horizonDays": "7", "products": [valid]}, "12"),
            ({"horizonDays": 7, "products": [valid] * 51}, "12"),
            ({"horizonDays": 7, "products": [valid | {"currentStockDus": -1}]}, "12"),
            ({"horizonDays": 7, "products": [negative]}, "12"),
            ({"horizonDays": 7, "products": [bad_date]}, "12"),
            ({"horizonDays": 7, "products": [duplicate]}, "12"),
            ({"horizonDays": 7, "products": [valid | {"productId": "x" * 37}]}, "12"),
        ]
        for payload, code in cases:
            with self.subTest(code=code, payload=str(payload)[:80]):
                self.assert_api_error(self.post(payload), 400, code)

        self.assert_api_error(
            self.client.post(PREDICT, content="{}", headers=HEADERS), 415, "12"
        )

    def test_min_stock_defaults_to_zero(self):
        item = product("P001", 10, 0)
        del item["minStockDus"], item["productName"]
        response = self.post({"horizonDays": 7, "products": [item]})
        self.assertEqual(response.status_code, 200)
        prediction = response.json()["data"]["predictions"][0]
        self.assertEqual(prediction["recommendedRestockDus"], 4)
        self.assertEqual(prediction["stockStatus"], "menipis")

    def test_openapi_lists_predict_endpoint_errors(self):
        responses = self.client.get("/openapi.json").json()["paths"][PREDICT]["post"][
            "responses"
        ]
        self.assertTrue({"200", "400", "401", "415", "500"} <= responses.keys())
        self.assertNotIn("422", responses)
