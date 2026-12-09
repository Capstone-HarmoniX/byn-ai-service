import json
import os
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from app.forecast_model import (
    DEFAULT_MODEL_DIR,
    count_early_days,
    read_model,
    weekly_totals,
)
from app.main import app
from app.predict import SalesEntry

PREDICT = "/api/v1/predict/stock"
PREDICT_WEEKLY = "/api/v1/predict/stock/weekly"
HEALTH = "/api/v1/health"
HEADERS = {"X-API-Key": "test-service-key"}
FEATURES = ["lag_1", "lag_2", "lag_4", "roll4", "week_of_year"]
RATIO_FEATURES = [
    "early_days",
    "a0_r4",
    "a1_r4",
    "a2_r4",
    "a3_r4",
    *[f"m_{m}" for m in range(1, 13)],
    "h2",
]
GOLDEN = DEFAULT_MODEL_DIR / "golden.json"
WEEKLY_REQUEST = {
    "historyWeekEnd": "2026-12-06",
    "forecastWeekStart": "2026-12-07",
    "horizonWeeks": 1,
    "products": [
        {
            "productId": "cf881e49-93d1-4a7d-a150-4a8f9449a0a1",
            "weeklyDemandDus": [28, 21, 14, 7],
        }
    ],
}


def four_weeks(start=date(2026, 11, 1)):
    """28 daily entries; the newest week sells 1 dus/day, the oldest 4 dus/day."""
    return [
        {"date": (start + timedelta(days=day)).isoformat(), "qtyDus": 4 - day // 7}
        for day in range(28)
    ]


def save_model(directory, features=FEATURES, **metadata):
    """Linear model fitted to weekly demand = lag_1 + 0.5 * roll4 + 1."""
    rng = np.random.default_rng(7)
    x = rng.integers(0, 60, size=(80, len(FEATURES))).astype(float)
    y = x[:, 0] + 0.5 * x[:, 3] + 1
    joblib.dump(LinearRegression().fit(x, y), directory / "model.joblib")
    meta = {
        "modelName": "stock_forecast_linear",
        "modelVersion": "1.0.0",
        "features": features,
        "horizonWeeks": 1,
    }
    (directory / "metadata.json").write_text(json.dumps(meta | metadata))


class ForecastModelTests(unittest.TestCase):
    def setUp(self):
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AI_SERVICE_API_KEY": "test-service-key",
                    "MODEL_DIR": str(self.model_dir),
                },
            )
        )

    def start(self):
        return self.enterContext(TestClient(app))

    def predict(self, client, history, horizon=7, current=10, minimum=5):
        product = {
            "productId": "P001",
            "currentStockDus": current,
            "minStockDus": minimum,
            "salesHistory": history,
        }
        response = client.post(
            PREDICT,
            json={"horizonDays": horizon, "products": [product]},
            headers=HEADERS,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def test_weekly_totals_count_back_from_last_date(self):
        entries = [SalesEntry.model_validate(row) for row in four_weeks()]
        self.assertEqual(weekly_totals(entries), [7, 14, 21, 28])
        self.assertEqual(weekly_totals(entries[-10:]), [7, 6, 0, 0])

    def test_count_early_days(self):
        self.assertEqual(count_early_days(date(2025, 1, 5)), 5)
        self.assertEqual(count_early_days(date(2025, 1, 12)), 5)
        self.assertEqual(count_early_days(date(2025, 1, 26)), 0)
        self.assertEqual(count_early_days(date(2025, 2, 9)), 7)

    def test_pooled_ratio_model_predictions_and_horizons(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(0.0, 2.0, size=(120, len(RATIO_FEATURES)))
        x[:, 0] = rng.integers(0, 8, size=120)  # early_days
        x[:, 17] = rng.integers(0, 2, size=120)  # h2
        y = 0.90 + 0.04 * x[:, 0] + 0.05 * x[:, 1] - 0.03 * x[:, 3] - 0.06 * x[:, 17]
        joblib.dump(LinearRegression().fit(x, y), self.model_dir / "model.joblib")
        meta = {
            "modelName": "stock_forecast_ratio_test",
            "modelVersion": "1.0.0",
            "horizonWeeks": 1,
            "targetType": "ratio_r4",
            "horizonMode": "pooled_two_week",
            "features": RATIO_FEATURES,
        }
        (self.model_dir / "metadata.json").write_text(json.dumps(meta))

        client = self.start()
        self.assertTrue(client.get(HEALTH).json()["data"]["modelLoaded"])
        history = four_weeks(start=date(2024, 12, 2))
        preds = [
            self.predict(client, history, horizon=h)["predictions"][0][
                "predictedDemandDus"
            ]
            for h in (1, 7, 10, 14, 30)
        ]
        self.assertEqual(preds, sorted(preds))
        self.assertGreater(preds[3], preds[1])
        self.assertGreater(preds[4], preds[3])

        zero_history = [
            {"date": (date(2024, 12, 2) + timedelta(days=day)).isoformat(), "qtyDus": 0}
            for day in range(28)
        ]
        zero_resp = self.predict(client, zero_history, horizon=14)
        self.assertEqual(zero_resp["modelName"], "stock_forecast_ratio_test")
        self.assertEqual(zero_resp["predictions"][0]["predictedDemandDus"], 0)

    def test_weekly_pooled_two_week_uses_direct_h2_and_handles_zero_history(self):
        rng = np.random.default_rng(19)
        x = rng.uniform(0.0, 2.0, size=(80, len(RATIO_FEATURES)))
        x[:, 17] = rng.integers(0, 2, size=80)  # h2
        # Exact ratio model: y / r4 = 1.0 + 0.5 * h2 (1.0 for week +1, 1.5 for week +2)
        y = 1.0 + 0.5 * x[:, 17]
        joblib.dump(LinearRegression().fit(x, y), self.model_dir / "model.joblib")
        meta = {
            "modelName": "stock_forecast_ratio_weekly_test",
            "modelVersion": "1.0.0",
            "horizonWeeks": 1,
            "targetType": "ratio_r4",
            "horizonMode": "pooled_two_week",
            "features": RATIO_FEATURES,
        }
        (self.model_dir / "metadata.json").write_text(json.dumps(meta))

        client = self.start()
        product_id = WEEKLY_REQUEST["products"][0]["productId"]
        base_req = {
            "historyWeekEnd": "2026-12-06",
            "products": [
                {"productId": product_id, "weeklyDemandDus": [20, 20, 20, 20]}
            ],
        }
        # Rolling h2=0 would predict 20/40/20/40; direct h2=1 predicts 20/50/30/60.
        for start, horizon, expected in (
            ("2026-12-07", 1, 20),
            ("2026-12-07", 2, 50),
            ("2026-12-14", 1, 30),
            ("2026-12-14", 2, 60),
        ):
            with self.subTest(start=start, horizon=horizon):
                payload = base_req | {
                    "forecastWeekStart": start,
                    "horizonWeeks": horizon,
                }
                response = client.post(PREDICT_WEEKLY, json=payload, headers=HEADERS)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json()["data"]["predictions"][0]["predictedDemandDus"],
                    expected,
                )

        zero_payload = {
            "historyWeekEnd": "2026-12-06",
            "forecastWeekStart": "2026-12-14",
            "horizonWeeks": 2,
            "products": [{"productId": product_id, "weeklyDemandDus": [0, 0, 0, 0]}],
        }
        zero_resp = client.post(PREDICT_WEEKLY, json=zero_payload, headers=HEADERS)
        self.assertEqual(zero_resp.status_code, 200, zero_resp.text)
        self.assertEqual(
            zero_resp.json()["data"]["predictions"][0]["predictedDemandDus"], 0
        )

        loaded = read_model(self.model_dir)
        with self.assertRaises(ValueError):
            loaded.predict_weekly_demand([20, 20, 20, 20], date(2026, 12, 7), 2, 1)

    def test_loaded_model_serves_predictions_and_reports_health(self):
        save_model(self.model_dir)
        client = self.start()
        self.assertTrue(client.get(HEALTH).json()["data"]["modelLoaded"])

        # lag_1 = 7, roll4 = 17.5 -> 7 + 8.75 + 1 = 16.75 dus per week.
        data = self.predict(client, four_weeks())
        self.assertEqual(
            (data["modelName"], data["modelVersion"]),
            ("stock_forecast_linear", "1.0.0"),
        )
        self.assertEqual(
            data["predictions"][0],
            {
                "productId": "P001",
                "predictedDemandDus": 17,
                "recommendedRestockDus": 12,
                "stockStatus": "menipis",
            },
        )
        self.assertEqual(
            self.predict(client, four_weeks(), horizon=14)["predictions"][0][
                "predictedDemandDus"
            ],
            34,
        )
        self.assertEqual(
            self.predict(client, four_weeks(), horizon=1)["predictions"][0][
                "predictedDemandDus"
            ],
            3,
        )

    def test_short_history_uses_baseline_even_with_model(self):
        save_model(self.model_dir)
        data = self.predict(self.start(), four_weeks()[-14:])
        self.assertEqual(data["modelName"], "baseline_moving_average")
        self.assertEqual(data["predictions"][0]["predictedDemandDus"], 11)

    def test_weekly_model_uses_requested_calendar_weeks(self):
        save_model(self.model_dir)
        client = self.start()
        for start, horizon, expected in (
            ("2026-12-07", 1, 17),
            ("2026-12-07", 2, 42),
            ("2026-12-14", 1, 26),
            ("2026-12-14", 2, 60),
        ):
            with self.subTest(start=start, horizon=horizon):
                payload = WEEKLY_REQUEST | {
                    "forecastWeekStart": start,
                    "horizonWeeks": horizon,
                }
                response = client.post(PREDICT_WEEKLY, json=payload, headers=HEADERS)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(
                    response.json()["data"],
                    {
                        "modelName": "stock_forecast_linear",
                        "modelVersion": "1.0.0",
                        "forecastWeekStart": start,
                        "horizonWeeks": horizon,
                        "predictions": [
                            {
                                "productId": payload["products"][0]["productId"],
                                "predictedDemandDus": expected,
                            }
                        ],
                    },
                )

    def test_weekly_validates_history_horizon_and_authentication(self):
        client = self.start()
        product = WEEKLY_REQUEST["products"][0]
        for changes in (
            {"horizonWeeks": 3},
            {"horizonWeeks": "2"},
            {"forecastWeekStart": "2026-12-21"},
            {"historyWeekEnd": "2026-12-05"},
            {"products": [product, product]},
            {"products": [product | {"productId": "P001"}]},
            {"products": [product | {"weeklyDemandDus": [1, 2, 3]}]},
            {"products": [product | {"weeklyDemandDus": [1, 2, 3, -1]}]},
        ):
            with self.subTest(changes=changes):
                response = client.post(
                    PREDICT_WEEKLY, json=WEEKLY_REQUEST | changes, headers=HEADERS
                )
                self.assertEqual(response.status_code, 400, response.text)
        response = client.post(PREDICT_WEEKLY, json=WEEKLY_REQUEST)
        self.assertEqual(response.status_code, 401)

    def test_weekly_returns_unavailable_when_no_compatible_model_is_loaded(self):
        for horizon in (None, 2):
            if horizon is not None:
                save_model(self.model_dir, horizonWeeks=horizon)
            with self.subTest(model_horizon=horizon), TestClient(app) as client:
                response = client.post(
                    PREDICT_WEEKLY, json=WEEKLY_REQUEST, headers=HEADERS
                )
                self.assertEqual(response.status_code, 503, response.text)
                self.assertEqual(response.json()["responseCode"], "14")
                self.assertIsNone(response.json()["data"])

    def test_weekly_returns_unavailable_when_model_inference_fails(self):
        save_model(self.model_dir)
        client = self.start()
        with (
            patch(
                "sklearn.linear_model.LinearRegression.predict", return_value=[np.nan]
            ),
            self.assertLogs("app.predict", "ERROR"),
        ):
            response = client.post(PREDICT_WEEKLY, json=WEEKLY_REQUEST, headers=HEADERS)
        self.assertEqual(response.status_code, 503, response.text)
        self.assertIsNone(response.json()["data"])

    def test_invalid_model_files_fall_back_to_baseline(self):
        cases = {
            "corrupt joblib": lambda: (self.model_dir / "model.joblib").write_bytes(
                b"not a model"
            ),
            "unknown feature": lambda: save_model(
                self.model_dir, features=[*FEATURES[:4], "promo"]
            ),
            "feature count": lambda: save_model(self.model_dir, features=FEATURES[:4]),
            "missing metadata": lambda: (self.model_dir / "metadata.json").unlink(),
            "unsupported targetType": lambda: save_model(
                self.model_dir, targetType="unknown_target"
            ),
            "unsupported horizonMode": lambda: save_model(
                self.model_dir, horizonMode="unknown_mode"
            ),
            "pooled_two_week without h2": lambda: save_model(
                self.model_dir, horizonMode="pooled_two_week"
            ),
            "boolean horizonWeeks": lambda: save_model(
                self.model_dir, horizonWeeks=True
            ),
        }
        for label, break_model in cases.items():
            with self.subTest(label):
                save_model(self.model_dir)
                break_model()
                with (
                    self.assertLogs("app.forecast_model", "ERROR"),
                    TestClient(app) as client,
                ):
                    self.assertFalse(client.get(HEALTH).json()["data"]["modelLoaded"])
                    data = self.predict(client, four_weeks())
                self.assertEqual(data["modelName"], "baseline_moving_average")

    def test_model_failure_at_request_time_falls_back_to_baseline(self):
        save_model(self.model_dir)
        client = self.start()
        with (
            patch(
                "app.forecast_model.ForecastModel.predict_demand",
                side_effect=ValueError,
            ),
            self.assertLogs("app.predict", "ERROR"),
        ):
            data = self.predict(client, four_weeks())
        self.assertEqual(data["modelName"], "baseline_moving_average")

    def test_non_finite_prediction_falls_back_to_baseline(self):
        save_model(self.model_dir)
        client = self.start()
        for bad_value in (np.nan, np.inf, -np.inf):
            with (
                self.subTest(bad_value=bad_value),
                patch(
                    "sklearn.linear_model.LinearRegression.predict",
                    return_value=np.array([bad_value]),
                ),
                self.assertLogs("app.predict", "ERROR"),
            ):
                data = self.predict(client, four_weeks())
            self.assertEqual(data["modelName"], "baseline_moving_average")

    def test_unexpected_load_errors_fall_back_to_baseline(self):
        save_model(self.model_dir)
        with (
            patch("app.forecast_model.joblib.load", side_effect=IndexError),
            self.assertLogs("app.forecast_model", "ERROR"),
        ):
            self.assertFalse(self.start().get(HEALTH).json()["data"]["modelLoaded"])

    def test_warns_when_sklearn_version_differs(self):
        save_model(self.model_dir, sklearnVersion="0.0.1")
        with self.assertLogs("app.forecast_model", "WARNING") as logs:
            self.assertTrue(self.start().get(HEALTH).json()["data"]["modelLoaded"])
        self.assertIn("0.0.1", "\n".join(logs.output))


@unittest.skipUnless(GOLDEN.is_file(), "no committed model with golden.json")
class CommittedModelGoldenTest(unittest.TestCase):
    """Compares the API with predictions the DS team recorded from the notebook."""

    def _assert_golden_case(self, client: TestClient, case: dict) -> None:
        payload = case["request"]
        endpoint = PREDICT_WEEKLY if "horizonWeeks" in payload else PREDICT
        response = client.post(endpoint, json=payload, headers=HEADERS)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["modelName"], "stock_forecast_pooled_huber")
        actual = {p["productId"]: p["predictedDemandDus"] for p in data["predictions"]}
        self.assertEqual(actual, case["predictedDemandDus"])

        if "predictedDemandDus7Days" in case:
            req_7 = payload | {"horizonDays": 7}
            resp_7 = client.post(PREDICT, json=req_7, headers=HEADERS)
            self.assertEqual(resp_7.status_code, 200, resp_7.text)
            self.assertEqual(
                resp_7.json()["data"]["modelName"], "stock_forecast_pooled_huber"
            )
            actual_7 = {
                p["productId"]: p["predictedDemandDus"]
                for p in resp_7.json()["data"]["predictions"]
            }
            self.assertEqual(actual_7, case["predictedDemandDus7Days"])

    def test_api_matches_notebook_predictions(self):
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        env = {
            "AI_SERVICE_API_KEY": "test-service-key",
            "MODEL_DIR": str(DEFAULT_MODEL_DIR),
        }
        with patch.dict(os.environ, env), TestClient(app) as client:
            self.assertTrue(client.get(HEALTH).json()["data"]["modelLoaded"])
            with self.subTest(anchor="sunday"):
                self._assert_golden_case(client, golden)
            if "nonSunday" in golden:
                non_sunday = golden["nonSunday"]
                last_date = date.fromisoformat(
                    non_sunday["request"]["products"][0]["salesHistory"][-1]["date"]
                )
                self.assertNotEqual(last_date.weekday(), 6)
                with self.subTest(anchor="nonSunday"):
                    self._assert_golden_case(client, non_sunday)
            for idx, weekly_case in enumerate(golden.get("weekly", [])):
                with self.subTest(weekly=idx):
                    self._assert_golden_case(client, weekly_case)
