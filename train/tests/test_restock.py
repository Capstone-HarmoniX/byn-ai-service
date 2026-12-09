"""Unit and integration tests for deterministic restock calculations."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRAIN_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = TRAIN_DIR / "outputs"
if str(OUTPUTS_DIR) not in sys.path:
    sys.path.insert(0, str(OUTPUTS_DIR))

import pooled_forecaster
from restock import RESTOCK_COLUMNS, VALID_BUFFER_POLICIES, compute_restock


def _make_forecast_df(
    rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build a forecast DataFrame matching pooled_forecaster.OUTPUT_COLUMNS."""
    df = pd.DataFrame(rows, columns=pooled_forecaster.OUTPUT_COLUMNS)
    df["forecast_dus"] = df["forecast_dus"].astype("Int64")
    return df


class RestockGoldenTests(unittest.TestCase):
    """Golden tests for 2-week default hold-or-top-up and opt-in 1w min_stock."""

    def test_two_week_hold_or_top_up_default_golden_case(self) -> None:
        forecast_df = _make_forecast_df(
            [
                # SKU A (stock 40 < w1=50) -> STOCKOUT_RISK, restock = 110 - 40 = 70
                {
                    "sku": "SKU-RISK",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "SKU-RISK",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 60,
                    "status": "OK",
                },
                {
                    "sku": "SKU-RISK",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
                # SKU B (stock 50 == w1=50, < 2w=110) -> REORDER, restock = 60
                {
                    "sku": "SKU-EQ-W1",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "SKU-EQ-W1",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 60,
                    "status": "OK",
                },
                {
                    "sku": "SKU-EQ-W1",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
                # SKU C (w1=40 < stock 70 < 2w=90) -> REORDER, restock = 20
                {
                    "sku": "SKU-MID",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "SKU-MID",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "SKU-MID",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 90,
                    "status": "OK",
                },
                # SKU D (stock 80 == 2w=80) -> HOLD, restock = 0
                {
                    "sku": "SKU-EQ-2W",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "SKU-EQ-2W",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "SKU-EQ-2W",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
                # SKU E (stock 100 > 2w=80) -> HOLD, restock = 0
                {
                    "sku": "SKU-OVER",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "SKU-OVER",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "SKU-OVER",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
                # SKU F (missing forecast) -> NO_FORECAST, excluded from TOTAL
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 470,
                    "status": "OK",
                },
            ]
        )
        stock = [
            {"productId": "SKU-RISK", "stockDus": 40, "minStockDus": 25},
            {"productId": "SKU-EQ-W1", "stockDus": 50, "minStockDus": 25},
            {"productId": "SKU-MID", "stockDus": 70, "minStockDus": 25},
            {"productId": "SKU-EQ-2W", "stockDus": 80, "minStockDus": 25},
            {"productId": "SKU-OVER", "stockDus": 100, "minStockDus": 25},
            {"productId": "MI-099", "stockDus": 30, "minStockDus": 10},
        ]

        out = compute_restock(forecast_df, stock)

        self.assertEqual(list(out.columns), RESTOCK_COLUMNS)
        self.assertEqual(
            out["sku"].tolist(),
            [
                "SKU-RISK",
                "SKU-EQ-W1",
                "SKU-MID",
                "SKU-EQ-2W",
                "SKU-OVER",
                "MI-099",
                "TOTAL",
            ],
        )
        self.assertEqual(out["horizon"].tolist(), ["1+2"] * 7)
        # Default buffer_policy="none" ignores static minStockDus completely.
        self.assertEqual(out["buffer_dus"].iloc[:5].tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(out["restock_dus"].iloc[:5].tolist(), [70, 60, 20, 0, 0])
        self.assertTrue(pd.isna(out["restock_dus"].iloc[5]))
        # TOTAL restock is 70 + 60 + 20 + 0 + 0 = 150 (not pooled net 470 - 340 = 130).
        self.assertEqual(int(out["restock_dus"].iloc[6]), 150)
        self.assertNotEqual(int(out["restock_dus"].iloc[6]), 130)

        self.assertEqual(
            out["restock_status"].tolist(),
            [
                "STOCKOUT_RISK",
                "REORDER",
                "REORDER",
                "HOLD",
                "HOLD",
                "NO_FORECAST",
                "PARTIAL",
            ],
        )
        self.assertEqual(
            out["projected_ending_stock_dus"].iloc[:5].tolist(),
            [-70, -60, -20, 0, 20],
        )
        self.assertEqual(
            out["days_of_cover"].iloc[:5].tolist(),
            [5.1, 6.4, 10.9, 14.0, 17.5],
        )
        self.assertTrue(pd.isna(out["days_of_cover"].iloc[5]))
        self.assertTrue(pd.isna(out["days_of_cover"].iloc[6]))

        # MI-099 stock stays visible on its row, excluded from TOTAL computable sums.
        self.assertEqual(int(out["stock_dus"].iloc[5]), 30)
        self.assertEqual(int(out["stock_dus"].iloc[6]), 340)
        self.assertEqual(int(out["forecast_dus"].iloc[6]), 470)
        self.assertEqual(int(out["buffer_dus"].iloc[6]), 0)

        for col in (
            "forecast_dus",
            "stock_dus",
            "buffer_dus",
            "restock_dus",
            "projected_ending_stock_dus",
        ):
            self.assertEqual(str(out[col].dtype), "Int64")
        self.assertEqual(str(out["days_of_cover"].dtype), "Float64")

    def test_sample_sketch_golden_case(self) -> None:
        forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 72,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 60,
                    "status": "OK",
                },
                {
                    "sku": "MI-006",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 55,
                    "status": "OK",
                },
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 187,
                    "status": "OK",
                },
            ]
        )
        stock = [
            {
                "productId": "MI-002",
                "productName": "Mie Goreng",
                "stockDus": 40,
                "minStockDus": 20,
            },
            {
                "productId": "JU-021",
                "productName": "Jus Jeruk",
                "stockDus": 70,
                "minStockDus": 16,
            },
            {
                "productId": "MI-006",
                "productName": "Mie Soto",
                "stockDus": 80,
                "minStockDus": 15,
            },
            {
                "productId": "MI-099",
                "productName": "Mie Baru",
                "stockDus": 25,
                "minStockDus": 10,
            },
        ]

        out = compute_restock(
            forecast_df, stock, buffer_policy="min_stock", target_horizon=1
        )

        self.assertEqual(list(out.columns), RESTOCK_COLUMNS)
        self.assertEqual(
            out["sku"].tolist(),
            ["MI-002", "JU-021", "MI-006", "MI-099", "TOTAL"],
        )
        self.assertEqual(out["restock_dus"].iloc[:3].tolist(), [52, 6, 0])
        self.assertTrue(pd.isna(out["restock_dus"].iloc[3]))
        self.assertEqual(int(out["restock_dus"].iloc[4]), 58)
        # Pooled net across SKUs would be max(0, 187 + 51 - 190) = 48 != 58.
        self.assertNotEqual(int(out["restock_dus"].iloc[4]), 48)

        self.assertEqual(
            out["restock_status"].tolist(),
            ["STOCKOUT_RISK", "REORDER", "HOLD", "NO_FORECAST", "PARTIAL"],
        )
        self.assertEqual(out["days_of_cover"].iloc[:3].tolist(), [3.9, 8.2, 10.2])
        self.assertTrue(pd.isna(out["days_of_cover"].iloc[3]))
        self.assertTrue(pd.isna(out["days_of_cover"].iloc[4]))

        # MI-099 stock is shown on its own row, but excluded from TOTAL computable sum.
        self.assertEqual(int(out["stock_dus"].iloc[3]), 25)
        self.assertEqual(int(out["stock_dus"].iloc[4]), 190)
        self.assertEqual(int(out["forecast_dus"].iloc[4]), 187)
        self.assertEqual(int(out["buffer_dus"].iloc[4]), 51)
        self.assertEqual(
            out["projected_ending_stock_dus"].iloc[:3].tolist(), [-32, 10, 25]
        )
        self.assertTrue(pd.isna(out["projected_ending_stock_dus"].iloc[3]))
        self.assertTrue(pd.isna(out["projected_ending_stock_dus"].iloc[4]))

        for col in (
            "forecast_dus",
            "stock_dus",
            "buffer_dus",
            "restock_dus",
            "projected_ending_stock_dus",
        ):
            self.assertEqual(str(out[col].dtype), "Int64")
        self.assertEqual(str(out["days_of_cover"].dtype), "Float64")


class StockShapeTests(unittest.TestCase):
    """Tests covering all accepted stock input representations and aliases."""

    def setUp(self) -> None:
        self.forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
            ]
        )

    def test_camelcase_stockitem_dicts(self) -> None:
        stock = [
            {
                "productId": "MI-002",
                "productName": "Mie Goreng",
                "stockDus": 40,
                "minStockDus": 10,
            },
            {
                "productId": "JU-021",
                "productName": "Jus Jeruk",
                "stockDus": 60,
                "minStockDus": 15,
            },
        ]
        out = compute_restock(
            self.forecast_df, stock, buffer_policy="min_stock", target_horizon=1
        )
        self.assertEqual(out["buffer_dus"].tolist(), [10, 15, 25])
        self.assertEqual(out["restock_dus"].tolist(), [20, 0, 20])
        self.assertEqual(
            out["restock_status"].tolist(), ["STOCKOUT_RISK", "HOLD", "OK"]
        )

        # Default buffer_policy="none" ignores minStockDus even on "1+2" inputs.
        forecast_2w = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 100,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
            ]
        )
        out_default = compute_restock(forecast_2w, stock)
        self.assertEqual(out_default["buffer_dus"].tolist(), [0, 0, 0])
        self.assertEqual(out_default["restock_dus"].tolist(), [60, 20, 80])

    def test_snake_case_dataframe_and_missing_min_stock_defaults_to_zero(self) -> None:
        stock_df = pd.DataFrame(
            [
                {"sku": "MI-002", "stock_dus": 40, "min_stock_dus": 10},
                {"sku": "JU-021", "stock_dus": 60, "min_stock_dus": np.nan},
            ]
        )
        out = compute_restock(
            self.forecast_df, stock_df, buffer_policy="min_stock", target_horizon=1
        )
        self.assertEqual(out["buffer_dus"].tolist(), [10, 0, 10])
        self.assertEqual(out["restock_dus"].tolist(), [20, 0, 20])

        stock_no_min = pd.DataFrame(
            [
                {"sku": "MI-002", "stock_dus": 40},
                {"sku": "JU-021", "stock_dus": 60},
            ]
        )
        out_no_min = compute_restock(
            self.forecast_df, stock_no_min, buffer_policy="min_stock", target_horizon=1
        )
        self.assertEqual(out_no_min["buffer_dus"].tolist(), [0, 0, 0])
        self.assertEqual(out_no_min["restock_dus"].tolist(), [10, 0, 10])

    def test_shorthand_mapping_defaults_min_stock_to_zero(self) -> None:
        stock_map = {"MI-002": 40, "JU-021": None}
        out = compute_restock(self.forecast_df, stock_map, target_horizon=1)
        self.assertEqual(int(out["buffer_dus"].iloc[0]), 0)
        self.assertEqual(int(out["restock_dus"].iloc[0]), 10)
        self.assertEqual(
            out["restock_status"].tolist(),
            ["STOCKOUT_RISK", "MISSING_STOCK", "PARTIAL"],
        )

        out_nan = compute_restock(
            self.forecast_df, {"MI-002": 40, "JU-021": np.nan}, target_horizon=1
        )
        self.assertTrue(pd.isna(out_nan["stock_dus"].iloc[1]))
        self.assertEqual(
            out_nan["restock_status"].tolist(),
            ["STOCKOUT_RISK", "MISSING_STOCK", "PARTIAL"],
        )

    def test_dataframe_float_coerced_int_and_nan_stock(self) -> None:
        stock_df = pd.DataFrame(
            {
                "sku": ["MI-002", "JU-021"],
                "stock_dus": [40.0, np.nan],
            }
        )
        out = compute_restock(self.forecast_df, stock_df, target_horizon=1)
        self.assertEqual(int(out["stock_dus"].iloc[0]), 40)
        self.assertTrue(pd.isna(out["stock_dus"].iloc[1]))
        self.assertEqual(
            out["restock_status"].tolist(),
            ["STOCKOUT_RISK", "MISSING_STOCK", "PARTIAL"],
        )


class BufferPolicyTests(unittest.TestCase):
    """Tests for all four buffer policies and IEEE-754 ceil boundary."""

    def setUp(self) -> None:
        self.forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 100,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
            ]
        )
        self.stock = [
            {"sku": "MI-002", "stock_dus": 95, "min_stock_dus": 10},
            {"sku": "JU-021", "stock_dus": 55, "min_stock_dus": 12},
        ]

    def test_all_four_buffer_policies_and_ieee754_boundary(self) -> None:
        self.assertEqual(
            VALID_BUFFER_POLICIES, ("none", "min_stock", "calibrated", "max")
        )

        # Default buffer_policy equals "none".
        out_default = compute_restock(self.forecast_df, self.stock, target_horizon=1)
        out_none = compute_restock(
            self.forecast_df, self.stock, buffer_policy="none", target_horizon=1
        )
        pd.testing.assert_frame_equal(out_default, out_none)
        self.assertEqual(out_none["buffer_dus"].tolist(), [0, 0, 0])
        self.assertEqual(out_none["restock_dus"].tolist(), [5, 0, 5])

        out_min = compute_restock(
            self.forecast_df, self.stock, buffer_policy="min_stock", target_horizon=1
        )
        self.assertEqual(out_min["buffer_dus"].tolist(), [10, 12, 22])
        self.assertEqual(out_min["restock_dus"].tolist(), [15, 7, 22])

        # Verify math.ceil(round(0.14 * 100, 9)) == 14 (naive math.ceil(0.14 * 100) == 15).
        self.assertEqual(math.ceil(0.14 * 100), 15)
        out_cal = compute_restock(
            self.forecast_df,
            self.stock,
            buffer_policy="calibrated",
            safety_pct=0.14,
            target_horizon=1,
        )
        self.assertEqual(out_cal["buffer_dus"].tolist(), [14, 7, 21])
        self.assertEqual(out_cal["restock_dus"].tolist(), [19, 2, 21])

        out_max = compute_restock(
            self.forecast_df,
            self.stock,
            buffer_policy="max",
            safety_pct=0.14,
            target_horizon=1,
        )
        self.assertEqual(out_max["buffer_dus"].tolist(), [14, 12, 26])
        self.assertEqual(out_max["restock_dus"].tolist(), [19, 7, 26])


class HorizonSelectionTests(unittest.TestCase):
    """Tests for 2-week default horizon selection, Week-1 boundaries, and guards."""

    def setUp(self) -> None:
        self.cover2_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 60,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 45,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 85,
                    "status": "OK",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 90,
                    "status": "OK",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 105,
                    "status": "OK",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 195,
                    "status": "OK",
                },
            ]
        )
        self.h1_only_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
            ]
        )
        self.stock = {"MI-002": 55, "JU-021": 40}

    def test_default_selects_1_plus_2_without_double_counting(self) -> None:
        out = compute_restock(self.cover2_df, self.stock)
        self.assertEqual(out["sku"].tolist(), ["MI-002", "JU-021", "TOTAL"])
        self.assertEqual(out["horizon"].tolist(), ["1+2", "1+2", "1+2"])
        self.assertEqual(out["forecast_dus"].tolist(), [110, 85, 195])
        # cover_days = 14 -> 55 * 14 / 110 = 7.0, 40 * 14 / 85 = 6.588 -> 6.6
        self.assertEqual(out["days_of_cover"].iloc[:2].tolist(), [7.0, 6.6])
        self.assertEqual(out["restock_status"].tolist(), ["REORDER", "REORDER", "OK"])

        out_three_states = compute_restock(self.cover2_df, {"MI-002": 49, "JU-021": 85})
        self.assertEqual(
            out_three_states["restock_status"].tolist(),
            ["STOCKOUT_RISK", "HOLD", "OK"],
        )
        self.assertEqual(out_three_states["restock_dus"].tolist(), [61, 0, 61])

    def test_default_requires_1_plus_2_and_auto_allows_1w_fallback(self) -> None:
        with self.assertRaises(ValueError):
            compute_restock(self.h1_only_df, self.stock)

        out_auto_2w = compute_restock(self.cover2_df, self.stock, target_horizon="auto")
        self.assertEqual(out_auto_2w["horizon"].tolist(), ["1+2", "1+2", "1+2"])

        out_auto_1w = compute_restock(
            self.h1_only_df, self.stock, target_horizon="auto"
        )
        self.assertEqual(out_auto_1w["horizon"].tolist(), [1, 1, 1])
        self.assertEqual(out_auto_1w["restock_status"].tolist(), ["HOLD", "HOLD", "OK"])

    def test_1_plus_2_only_uses_half_demand_midpoint_for_stockout_risk(self) -> None:
        cover_only = _make_forecast_df(
            [
                {
                    "sku": "SKU-RISK",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
                {
                    "sku": "SKU-HALF",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
                {
                    "sku": "SKU-HOLD",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
            ]
        )
        out = compute_restock(
            cover_only,
            {"SKU-RISK": 54, "SKU-HALF": 55, "SKU-HOLD": 110},
        )
        self.assertEqual(
            out["restock_status"].tolist(),
            ["STOCKOUT_RISK", "REORDER", "HOLD", "OK"],
        )
        self.assertEqual(out["restock_dus"].tolist(), [56, 55, 0, 111])

    def test_companion_week1_duplicate_exceeds_and_na_fallback(self) -> None:
        dup_w1 = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 52,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaises(ValueError):
            compute_restock(dup_w1, {"MI-002": 55})

        w1_exceeds = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 120,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaises(ValueError):
            compute_restock(w1_exceeds, {"MI-002": 55})

        na_cover_with_w1 = _make_forecast_df(
            [
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 50,
                    "status": "OK",
                },
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
            ]
        )
        out_na_cov = compute_restock(na_cover_with_w1, {"MI-099": 30})
        self.assertEqual(
            out_na_cov["restock_status"].tolist(),
            ["NO_FORECAST", "NO_COMPUTABLE_SKUS"],
        )

        na_w1_valid_cover = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 110,
                    "status": "OK",
                },
            ]
        )
        out_fallback = compute_restock(na_w1_valid_cover, {"MI-002": 55})
        self.assertEqual(out_fallback["restock_status"].tolist(), ["REORDER", "OK"])

    def test_explicit_target_horizon_1_uses_7_days_of_cover(self) -> None:
        out = compute_restock(self.cover2_df, self.stock, target_horizon=1)
        self.assertEqual(out["sku"].tolist(), ["MI-002", "JU-021", "TOTAL"])
        self.assertEqual(out["horizon"].tolist(), [1, 1, 1])
        self.assertEqual(out["forecast_dus"].tolist(), [50, 40, 90])
        # cover_days = 7 -> 55 * 7 / 50 = 7.7, 40 * 7 / 40 = 7.0
        self.assertEqual(out["days_of_cover"].iloc[:2].tolist(), [7.7, 7.0])

    def test_standalone_horizon_2_raises_value_error(self) -> None:
        h2_only = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 60,
                    "status": "OK",
                },
                {
                    "sku": "TOTAL",
                    "target_week": "2025-01-12",
                    "horizon": 2,
                    "forecast_dus": 60,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaises(ValueError):
            compute_restock(h2_only, self.stock)
        with self.assertRaises(ValueError):
            compute_restock(h2_only, self.stock, target_horizon="auto")

    def test_bool_target_horizon_and_bool_row_horizon_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_restock(self.cover2_df, self.stock, target_horizon=True)  # type: ignore[arg-type]

        bool_horizon_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": True,
                    "forecast_dus": 50,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaises(ValueError):
            compute_restock(bool_horizon_df, self.stock, target_horizon=1)


class EdgeCaseTests(unittest.TestCase):
    """Tests for precedence, zero forecasts, cap statuses, empty/extra stock."""

    def test_no_forecast_precedes_missing_stock_and_missing_stock_alone(self) -> None:
        forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
            ]
        )
        out = compute_restock(forecast_df, {}, target_horizon=1)
        self.assertEqual(
            out["restock_status"].tolist(),
            ["NO_FORECAST", "MISSING_STOCK", "NO_COMPUTABLE_SKUS"],
        )
        self.assertTrue(out["stock_dus"].isna().all())
        self.assertTrue(out["restock_dus"].isna().all())
        self.assertEqual(
            out["forecast_status"].tolist(), ["INSUFFICIENT_HISTORY", "OK", "OK"]
        )

    def test_zero_forecast_days_of_cover_is_na_and_calibrated_buffer_zero(self) -> None:
        forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 0,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 0,
                    "status": "OK",
                },
            ]
        )
        stock = [
            {"sku": "MI-002", "stock_dus": 3, "min_stock_dus": 5},
            {"sku": "JU-021", "stock_dus": 5, "min_stock_dus": 5},
        ]
        out = compute_restock(
            forecast_df, stock, buffer_policy="min_stock", target_horizon=1
        )
        self.assertTrue(out["days_of_cover"].isna().all())
        self.assertEqual(out["restock_status"].tolist(), ["REORDER", "HOLD", "OK"])
        self.assertEqual(out["restock_dus"].tolist(), [2, 0, 2])

        out_cal = compute_restock(
            forecast_df,
            stock,
            buffer_policy="calibrated",
            safety_pct=0.25,
            target_horizon=1,
        )
        self.assertEqual(out_cal["buffer_dus"].tolist(), [0, 0, 0])

        forecast_zero_2w = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 0,
                    "status": "OK",
                }
            ]
        )
        out_zero_2w = compute_restock(forecast_zero_2w, {"MI-002": 0})
        self.assertTrue(out_zero_2w["days_of_cover"].isna().all())
        self.assertEqual(out_zero_2w["restock_status"].tolist(), ["HOLD", "OK"])
        self.assertEqual(out_zero_2w["restock_dus"].tolist(), [0, 0])

    def test_cap_statuses_preserved_and_derived_total_status(self) -> None:
        for status_val in ("CAP_EXCEEDED", "SCALED_TO_CAP"):
            forecast_df = _make_forecast_df(
                [
                    {
                        "sku": "MI-002",
                        "target_week": "2025-01-05",
                        "horizon": 1,
                        "forecast_dus": 40,
                        "status": status_val,
                    },
                    {
                        "sku": "JU-021",
                        "target_week": "2025-01-05",
                        "horizon": 1,
                        "forecast_dus": 30,
                        "status": "OK",
                    },
                ]
            )
            out = compute_restock(
                forecast_df, {"MI-002": 50, "JU-021": 50}, target_horizon=1
            )
            self.assertEqual(
                out["forecast_status"].tolist(), [status_val, "OK", status_val]
            )

    def test_all_uncomputable_total_is_no_computable_skus(self) -> None:
        forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-099",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "ZERO_HISTORY",
                },
                {
                    "sku": "MI-098",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": pd.NA,
                    "status": "INSUFFICIENT_HISTORY",
                },
            ]
        )
        out = compute_restock(forecast_df, {"MI-099": 10}, target_horizon=1)
        total = out.iloc[-1]
        self.assertEqual(total["sku"], "TOTAL")
        self.assertEqual(total["restock_status"], "NO_COMPUTABLE_SKUS")
        self.assertEqual(total["forecast_status"], "NO_VALID_FORECASTS")
        for col in (
            "forecast_dus",
            "stock_dus",
            "buffer_dus",
            "restock_dus",
            "projected_ending_stock_dus",
            "days_of_cover",
        ):
            self.assertTrue(pd.isna(total[col]))

    def test_empty_stock_and_extra_stock_skus_ignored(self) -> None:
        forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05",
                    "horizon": 1,
                    "forecast_dus": 40,
                    "status": "OK",
                },
            ]
        )
        out_empty = compute_restock(forecast_df, [], target_horizon=1)
        self.assertEqual(
            out_empty["restock_status"].tolist(),
            ["MISSING_STOCK", "NO_COMPUTABLE_SKUS"],
        )

        out_extra = compute_restock(
            forecast_df,
            {"MI-002": 50, "EXTRA-1": 999, "EXTRA-2": 100},
            target_horizon=1,
        )
        self.assertEqual(out_extra["sku"].tolist(), ["MI-002", "TOTAL"])
        self.assertEqual(int(out_extra["stock_dus"].iloc[1]), 50)


class ValidationErrorTests(unittest.TestCase):
    """Tests ensuring invalid inputs raise explicit ValueError."""

    def setUp(self) -> None:
        self.forecast_df = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 85,
                    "status": "OK",
                },
            ]
        )

    def test_invalid_stock_values(self) -> None:
        bad_stocks: list[Any] = [
            {"MI-002": -1},
            {"MI-002": 40.5},
            {"MI-002": True},
            {"MI-002": np.bool_(True)},
            [{"sku": "MI-002", "stock_dus": 10, "min_stock_dus": -2}],
            [{"sku": "MI-002", "stock_dus": 10, "min_stock_dus": 1.5}],
            [{"sku": "MI-002", "stock_dus": 10}, {"sku": "MI-002", "stock_dus": 20}],
            "MI-002",
            b"MI-002",
            [123],
            {"": 10},
        ]
        for bad in bad_stocks:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compute_restock(self.forecast_df, bad)

    def test_conflicting_and_missing_alias_columns(self) -> None:
        conflict_seq = [{"sku": "MI-002", "productId": "MI-002", "stock_dus": 10}]
        with self.assertRaises(ValueError):
            compute_restock(self.forecast_df, conflict_seq)

        conflict_df = pd.DataFrame(columns=["sku", "productId", "stock_dus"])
        with self.assertRaises(ValueError):
            compute_restock(self.forecast_df, conflict_df)

        bad_zero_row_df = pd.DataFrame(columns=["productName"])
        with self.assertRaises(ValueError):
            compute_restock(self.forecast_df, bad_zero_row_df)

    def test_duplicate_forecast_skus_and_missing_columns(self) -> None:
        dup_forecast = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-12..2025-01-19",
                    "horizon": "1+2",
                    "forecast_dus": 90,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "Duplicate SKU"):
            compute_restock(dup_forecast, {"MI-002": 50})

        missing_col_df = self.forecast_df.drop(columns=["status"])
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            compute_restock(missing_col_df, {"MI-002": 50})

    def test_mismatched_or_blank_target_weeks_raise_value_error(self) -> None:
        mismatched_weeks = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "2025-01-05..2025-01-12",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
                {
                    "sku": "JU-021",
                    "target_week": "2025-01-12..2025-01-19",
                    "horizon": "1+2",
                    "forecast_dus": 90,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "single target_week"):
            compute_restock(mismatched_weeks, {"MI-002": 50, "JU-021": 50})

        blank_week = _make_forecast_df(
            [
                {
                    "sku": "MI-002",
                    "target_week": "   ",
                    "horizon": "1+2",
                    "forecast_dus": 80,
                    "status": "OK",
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "must not be blank"):
            compute_restock(blank_week, {"MI-002": 50})

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            compute_restock(self.forecast_df, {"MI-002": 50}, buffer_policy="invalid")  # type: ignore[arg-type]
        for bad_safety in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_restock(
                    self.forecast_df,
                    {"MI-002": 50},
                    safety_pct=bad_safety,  # type: ignore[arg-type]
                )


class ForecasterIntegrationTests(unittest.TestCase):
    """End-to-end smoke test linking pooled_forecaster.predict() to compute_restock()."""

    def test_end_to_end_daily_csv_and_model_joblib(self) -> None:
        daily_path = TRAIN_DIR / "datasets" / "train_test" / "daily.csv"
        model_path = TRAIN_DIR / "models" / "model_pooled_huber.joblib"
        daily_df = pd.read_csv(daily_path)
        skus = sorted(daily_df["sku"].unique().tolist())

        stock_items = [
            {
                "productId": sku,
                "productName": f"Product {sku}",
                "stockDus": 50 + idx * 10,
                "minStockDus": 15,
            }
            for idx, sku in enumerate(skus)
        ]

        forecast_1w = pooled_forecaster.predict(
            history=daily_df,
            sku=skus,
            last_known_week="2024-12-29",
            horizon=1,
            cover_weeks=1,
            model_path=model_path,
        )
        restock_1w = compute_restock(
            forecast_1w,
            stock_items,
            buffer_policy="min_stock",
            target_horizon=1,
        )
        self.assertEqual(list(restock_1w.columns), RESTOCK_COLUMNS)
        self.assertEqual(len(restock_1w), len(skus) + 1)
        self.assertEqual(restock_1w["horizon"].tolist(), [1] * (len(skus) + 1))
        self.assertEqual(restock_1w.iloc[-1]["sku"], "TOTAL")
        self.assertEqual(restock_1w.iloc[-1]["restock_status"], "OK")
        self.assertEqual(
            int(restock_1w.iloc[-1]["restock_dus"]),
            int(restock_1w.iloc[:-1]["restock_dus"].sum()),
        )

        forecast_2w = pooled_forecaster.predict(
            history=daily_df,
            sku=skus,
            last_known_week="2024-12-29",
            cover_weeks=2,
            model_path=model_path,
        )
        restock_default_2w = compute_restock(forecast_2w, stock_items)
        self.assertEqual(len(restock_default_2w), len(skus) + 1)
        self.assertEqual(
            restock_default_2w["horizon"].tolist(), ["1+2"] * (len(skus) + 1)
        )
        self.assertEqual(
            restock_default_2w["buffer_dus"].tolist(), [0] * (len(skus) + 1)
        )
        self.assertTrue(
            set(restock_default_2w["restock_status"].iloc[:-1]).issubset(
                {"STOCKOUT_RISK", "REORDER", "HOLD"}
            )
        )
        self.assertEqual(restock_default_2w.iloc[-1]["restock_status"], "OK")
        self.assertEqual(
            int(restock_default_2w.iloc[-1]["restock_dus"]),
            int(restock_default_2w.iloc[:-1]["restock_dus"].sum()),
        )

        restock_2w = compute_restock(
            forecast_2w,
            stock_items,
            buffer_policy="max",
            safety_pct=0.10,
        )
        self.assertEqual(len(restock_2w), len(skus) + 1)
        self.assertEqual(restock_2w["horizon"].tolist(), ["1+2"] * (len(skus) + 1))
        self.assertEqual(restock_2w.iloc[-1]["sku"], "TOTAL")
        self.assertEqual(restock_2w.iloc[-1]["restock_status"], "OK")
        self.assertEqual(
            int(restock_2w.iloc[-1]["restock_dus"]),
            int(restock_2w.iloc[:-1]["restock_dus"].sum()),
        )


if __name__ == "__main__":
    unittest.main()
