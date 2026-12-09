"""Unit tests for Stage 0 pooled ratio feature parity, evaluation, and benchmark prep."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge

TRAIN_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = TRAIN_DIR / "outputs"
if str(OUTPUTS_DIR) not in sys.path:
    sys.path.insert(0, str(OUTPUTS_DIR))

import benchmark_models as bm
import pooled_forecaster as pf
from restock import RESTOCK_COLUMNS, compute_restock


class Stage0BenchmarkPrepTests(unittest.TestCase):
    """Tests covering 17/18-col ratio parity, evaluate_estimator, and log-ratio round-trip."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.daily = pd.read_csv(TRAIN_DIR / "datasets" / "train_test" / "daily.csv")
        cls.weekly = pf.build_weekly_series(cls.daily)
        cls.tbl = pf.build_training_table(cls.weekly)
        cls.w1 = pd.read_csv(
            TRAIN_DIR / "datasets" / "train_test" / "weekly_1minggu.csv",
            parse_dates=["date"],
        )
        cls.w2 = pd.read_csv(
            TRAIN_DIR / "datasets" / "train_test" / "weekly_2minggu.csv",
            parse_dates=["date"],
        )

    def test_ratio_features_17_and_18_lag_parity(self) -> None:
        X17 = pf.make_features_ratio(self.tbl)
        self.assertEqual(list(X17.columns), pf.RATIO_FEATURE_COLUMNS)
        self.assertEqual(len(X17.columns), 17)

        X18 = pf.make_features_ratio(self.tbl, pf.RATIO_FEATURE_COLUMNS_4LAG)
        self.assertEqual(list(X18.columns), pf.RATIO_FEATURE_COLUMNS_4LAG)
        self.assertEqual(len(X18.columns), 18)

        # Verify a2_r4 matches direct lag_3/roll4 (h=1) and lag_4/roll4_h2 (h=2) to 1e-12.
        w = self.weekly.sort_values(["sku", "date"]).copy()
        w["lag_3"] = w.groupby("sku")["demand"].shift(3)
        w["lag_4"] = w.groupby("sku")["demand"].shift(4)

        tbl_with_a2 = self.tbl.assign(a2_r4=X18["a2_r4"].to_numpy())
        m1 = tbl_with_a2[tbl_with_a2["h"] == 1].merge(
            w[["sku", "date", "lag_3"]], on=["sku", "date"]
        )
        m2 = tbl_with_a2[tbl_with_a2["h"] == 2].merge(
            w[["sku", "date", "lag_4"]], on=["sku", "date"]
        )
        self.assertLess(
            float(np.max(np.abs(m1["a2_r4"] - m1["lag_3"] / m1["r4"]))), 1e-12
        )
        self.assertLess(
            float(np.max(np.abs(m2["a2_r4"] - m2["lag_4"] / m2["r4"]))), 1e-12
        )

    def test_benchmark_matrix_matches_make_features_ratio(self) -> None:
        for cols in (pf.RATIO_FEATURE_COLUMNS, pf.RATIO_FEATURE_COLUMNS_4LAG):
            Xb_1w, r4_1w = bm._build_pooled_ratio_matrix(self.w1, 1, cols)
            self.assertEqual(list(Xb_1w.columns), cols)
            w1_ord = self.w1.sort_values(["sku", "date"]).index.to_numpy()
            t1_ord = self.tbl[self.tbl["h"] == 1].sort_values(["sku", "date"])
            self.assertLess(
                float(
                    np.max(
                        np.abs(
                            Xb_1w.to_numpy()[w1_ord]
                            - pf.make_features_ratio(
                                t1_ord, feature_columns=cols
                            ).to_numpy()
                        )
                    )
                ),
                1e-12,
            )
            self.assertLess(
                float(np.max(np.abs(r4_1w[w1_ord] - t1_ord["r4"].to_numpy()))), 1e-12
            )

            Xb_2w, r4_2w = bm._build_pooled_ratio_matrix(self.w2, 2, cols)
            w2_ord = self.w2.sort_values(["sku", "date"]).index.to_numpy()
            t2_ord = self.tbl[self.tbl["h"] == 2].sort_values(["sku", "date"])
            self.assertLess(
                float(
                    np.max(
                        np.abs(
                            Xb_2w.to_numpy()[w2_ord]
                            - pf.make_features_ratio(
                                t2_ord, feature_columns=cols
                            ).to_numpy()
                        )
                    )
                ),
                1e-12,
            )
            self.assertLess(
                float(np.max(np.abs(r4_2w[w2_ord] - t2_ord["r4"].to_numpy()))), 1e-12
            )

    def test_evaluate_estimator_matches_variant_d(self) -> None:
        wf_ref, _, _ = pf.evaluate_walk_forward(self.tbl, variants=("d",))
        ho_ref, _, _ = pf.evaluate_holdout(self.tbl, variants=("d",))
        cov_ref = pf.evaluate_two_week_cover(self.tbl, variants=("d",)).iloc[0]

        est_res = pf.evaluate_estimator(self.tbl, LinearRegression)

        wf_new = est_res["wf_summary"].sort_values("horizon").reset_index(drop=True)
        wf_ref_s = wf_ref.sort_values("horizon").reset_index(drop=True)
        for col in ("mae_dus", "mae_pct", "bias", "total_mae_pct"):
            self.assertTrue(np.allclose(wf_new[col], wf_ref_s[col], atol=1e-12))

        ho_new = (
            est_res["holdout_summary"].sort_values("horizon").reset_index(drop=True)
        )
        ho_ref_s = ho_ref.sort_values("horizon").reset_index(drop=True)
        for col in ("mae_dus", "mae_pct", "bias", "total_mae_pct"):
            self.assertTrue(np.allclose(ho_new[col], ho_ref_s[col], atol=1e-12))

        cov_new = est_res["cover_summary"]
        for key in (
            "n_sku_origins",
            "n_origins",
            "cover_mae_dus",
            "cover_mae_pct",
            "cover_bias",
            "total_cover_mae_pct",
        ):
            self.assertAlmostEqual(float(cov_new[key]), float(cov_ref[key]), places=12)

    def test_transformed_target_ridge_roundtrip_predict_restock_and_benchmark(
        self,
    ) -> None:
        forecaster = pf.PooledRatioForecaster(
            estimator_fn=lambda: TransformedTargetRegressor(
                regressor=Ridge(alpha=3.0), func=np.log, inverse_func=np.exp
            ),
            feature_columns=pf.RATIO_FEATURE_COLUMNS_4LAG,
            model_name="Pooled Log-Ratio Ridge",
            target_definition="log(y / r4)",
        ).fit(self.tbl)

        skus = sorted(self.daily["sku"].unique().tolist())
        with tempfile.TemporaryDirectory() as tmpdir:
            art_path = Path(tmpdir) / "model_ridge_test.joblib"
            forecaster.save(art_path)
            reloaded = pf.PooledRatioForecaster.load(art_path)

            self.assertEqual(reloaded.feature_columns_, pf.RATIO_FEATURE_COLUMNS_4LAG)
            self.assertEqual(reloaded.model_name_, "Pooled Log-Ratio Ridge")
            self.assertEqual(reloaded.target_definition_, "log(y / r4)")

            fc_mem = pf.predict(
                self.daily,
                skus,
                last_known_week="2024-12-29",
                cover_weeks=2,
                forecaster=forecaster,
            )
            fc_disk = pf.predict(
                self.daily,
                skus,
                last_known_week="2024-12-29",
                cover_weeks=2,
                model_path=art_path,
            )
            pd.testing.assert_frame_equal(fc_mem, fc_disk)

            restock_df = compute_restock(fc_disk, {s: 50 for s in skus})
            self.assertEqual(list(restock_df.columns), RESTOCK_COLUMNS)
            self.assertEqual(restock_df.iloc[-1]["restock_status"], "OK")

            ds = bm.load_dataset("train_test_holdout")
            spec = bm.ModelSpec(
                name="ridge_tmp",
                label="Ridge Tmp",
                adapter="pooled_ratio",
                artifacts={"model": art_path},
            )
            loaded, _, _ = bm._load_artifacts(spec)
            pred_out = bm._predict_with_spec(spec, loaded, ds)
            self.assertFalse(np.isnan(pred_out["raw_1w"]).any())
            self.assertFalse(np.isnan(pred_out["raw_2w"]).any())
            self.assertGreater(float(pred_out["raw_1w"].min()), 0.0)
            self.assertGreater(float(pred_out["raw_2w"].min()), 0.0)

    def test_existing_pooled_huber_model_unchanged(self) -> None:
        skus = ["JU-021", "MI-002", "MI-006"]
        fc = pf.predict(
            self.daily,
            skus,
            last_known_week="2024-12-29",
            cover_weeks=2,
            model_path=TRAIN_DIR / "models" / "model_pooled_huber.joblib",
        )
        cov = fc[fc["horizon"] == "1+2"].set_index("sku")["forecast_dus"].to_dict()
        self.assertEqual(int(cov["JU-021"]), 101)
        self.assertEqual(int(cov["MI-002"]), 142)
        self.assertEqual(int(cov["MI-006"]), 108)
        self.assertEqual(int(cov["TOTAL"]), 351)

    def test_format_overall_table_delta_column(self) -> None:
        mock_results = [
            {
                "spec": bm.ModelSpec(
                    name="pooled_ratio", label="Pooled Ratio", adapter="pooled_ratio"
                ),
                "overall_1w": {
                    "n_rows": 100,
                    "mae_dus": 5.0,
                    "mae_pct": 8.74,
                    "rmse": 6.5,
                    "bias": 0.19,
                    "total_mae_pct": 3.10,
                    "raw_min": 20.0,
                    "n_neg_raw": 0,
                },
            },
            {
                "spec": bm.ModelSpec(
                    name="candidate", label="Candidate", adapter="pooled_ratio"
                ),
                "overall_1w": {
                    "n_rows": 100,
                    "mae_dus": 4.9,
                    "mae_pct": 8.50,
                    "rmse": 6.3,
                    "bias": 0.05,
                    "total_mae_pct": 3.00,
                    "raw_min": 21.0,
                    "n_neg_raw": 0,
                },
            },
        ]
        tbl = bm._format_overall_table(mock_results, "overall_1w")
        self.assertIn("Delta vs pooled_ratio", tbl.columns)
        self.assertEqual(tbl.loc[0, "Delta vs pooled_ratio"], "baseline")
        self.assertEqual(tbl.loc[1, "Delta vs pooled_ratio"], "-0.24 pp")


if __name__ == "__main__":
    unittest.main()
