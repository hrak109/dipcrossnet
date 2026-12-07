import unittest
import numpy as np
import pandas as pd

from src.data.labeling import compute_atr, compute_dynamic_horizon, label_triple_barrier


class TestLabeling(unittest.TestCase):
    def test_dynamic_horizon_scales_inversely_with_volatility(self):
        self.assertEqual(compute_dynamic_horizon(0.02, base_horizon_days=15, min_horizon_days=10, max_horizon_days=25, reference_atr_pct=0.02), 15)
        self.assertEqual(compute_dynamic_horizon(0.05, base_horizon_days=15, min_horizon_days=10, max_horizon_days=25, reference_atr_pct=0.02), 10)
        self.assertEqual(compute_dynamic_horizon(0.01, base_horizon_days=15, min_horizon_days=10, max_horizon_days=25, reference_atr_pct=0.02), 25)

    def test_triple_barrier_identifies_pullbacks_and_labels(self):
        dates = pd.date_range("2024-01-01", periods=70, freq="B")
        close, high, low = np.full(70, 100.0), np.full(70, 101.0), np.full(70, 99.0)
        high[15], close[20], high[24] = 110.0, 98.0, 112.0
        ohlcv = pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": np.full(70, 1_000_000.0)}, index=dates)

        self.assertEqual(len(compute_atr(ohlcv, period=14)), 70)
        labeled = label_triple_barrier(ohlcv, horizon_days=15, pullback_pct=0.03, rolling_peak_window=20)
        for col in ("is_pullback", "label", "horizon_days"):
            self.assertIn(col, labeled.columns)
        self.assertTrue(bool(labeled["is_pullback"].iloc[20]))
        self.assertEqual(labeled["label"].iloc[20], 1.0)
        self.assertEqual(labeled["exit_day"].iloc[20], 4.0)
        self.assertGreaterEqual(labeled["horizon_days"].iloc[20], 10)
        self.assertLessEqual(labeled["horizon_days"].iloc[20], 25)
