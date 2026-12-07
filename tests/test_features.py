import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.data.features import compute_bollinger_bands, compute_rsi, extract_macro_features, extract_stock_features


def build_synthetic_ohlcv(num_days: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=num_days, freq="B")
    rng = np.random.default_rng(42)
    close = np.maximum(100.0 + np.cumsum(rng.normal(0.0, 1.5, size=num_days)), 10.0)
    open_p = close + rng.normal(0.0, 0.5, size=num_days)
    high = np.maximum(open_p, close) + rng.uniform(0.2, 1.5, size=num_days)
    low = np.minimum(open_p, close) - rng.uniform(0.2, 1.5, size=num_days)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": rng.integers(1_000_000, 5_000_000, size=num_days).astype(float)},
        index=dates,
    )


class TestFeatures(unittest.TestCase):
    def test_extract_stock_features_without_and_with_benchmark(self):
        stock_df, benchmark_df = build_synthetic_ohlcv(80), build_synthetic_ohlcv(80)
        base_features = extract_stock_features(stock_df)
        self.assertEqual(base_features.shape, (80, 13))
        self.assertFalse(base_features.isna().any().any())

        rel_features = extract_stock_features(stock_df, benchmark_df=benchmark_df)
        self.assertEqual(rel_features.shape, (80, 16))
        self.assertFalse(rel_features.isna().any().any())

        smart_features = extract_stock_features(stock_df, benchmark_df=benchmark_df, include_smart_money=True)
        self.assertEqual(smart_features.shape, (80, 23))
        for col in ("clv", "cmf_20", "idio_ret_5d"):
            self.assertIn(col, smart_features.columns)
        self.assertFalse(smart_features.isna().any().any())

    def test_rsi_and_bollinger_bounds(self):
        stock_df = build_synthetic_ohlcv(60)
        rsi = compute_rsi(stock_df["Close"], period=14).dropna()
        bandwidth, percent_b = compute_bollinger_bands(stock_df["Close"], period=20)
        self.assertTrue(((rsi >= 0.0) & (rsi <= 1.0)).all())
        self.assertTrue((bandwidth.dropna() >= 0.0).all())
        self.assertEqual(len(percent_b), len(stock_df))

    def test_extract_macro_features_with_selected_columns(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="B")
        fred_df = pd.DataFrame(
            {"DGS10": np.linspace(3.5, 4.2, 60), "T10Y2Y": np.linspace(-0.4, 0.1, 60), "BAMLH0A0HYM2": np.linspace(3.0, 3.8, 60)},
            index=dates,
        )
        market_dict = {"^VIX": build_synthetic_ohlcv(60).reindex(dates).ffill().bfill()}
        macro_all = extract_macro_features(fred_df, market_dict)
        self.assertIn("dgs10_d1", macro_all.columns)
        self.assertIn("vix_level", macro_all.columns)
        self.assertFalse(macro_all.isna().any().any())
        self.assertEqual(list(extract_macro_features(fred_df, market_dict, selected_cols=["dgs10_d1", "vix_level"]).columns), ["dgs10_d1", "vix_level"])

    def test_no_bfill_and_weekly_fred_lag(self):
        import src.data.fred_fetcher as fred_fetcher
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pd.DataFrame({"DATE": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-08", "2024-01-10"], "DGS10": [4.0, 4.1, 4.2, 4.3, 4.4]}).to_csv(tmp_path / "DGS10.csv", index=False)
            pd.DataFrame({"DATE": ["2024-01-03", "2024-01-10"], "WALCL": [7500.0, 7600.0]}).to_csv(tmp_path / "WALCL.csv", index=False)
            with patch.object(fred_fetcher, "FRED_DATA_DIR", tmp_path):
                aligned = fred_fetcher.load_aligned_fred_data(series_map={"DGS10": "10Y", "WALCL": "Fed"}, start_date="2024-01-01", end_date="2024-01-10")
            self.assertTrue(pd.isna(aligned.loc["2024-01-01", "WALCL"]))
            self.assertTrue(pd.isna(aligned.loc["2024-01-03", "WALCL"]))
            self.assertEqual(aligned.loc["2024-01-10", "WALCL"], 7500.0)
