from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.data.labeling import compute_atr


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    return (100.0 - 100.0 / (1.0 + gain / (loss + 1e-9))) / 100.0


def compute_bollinger_bands(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> Tuple[pd.Series, pd.Series]:
    ma, std = series.rolling(window=period).mean(), series.rolling(window=period).std()
    upper, lower = ma + num_std * std, ma - num_std * std
    return (upper - lower) / (ma + 1e-9), (series - lower) / ((upper - lower) + 1e-9)


def extract_stock_features(
    df: pd.DataFrame, benchmark_df: Optional[pd.DataFrame] = None, include_smart_money: bool = False,
) -> pd.DataFrame:
    open_p, high_p, low_p, close_p, vol = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    features = pd.DataFrame(index=df.index)

    with np.errstate(invalid="ignore", divide="ignore"):
        for lag in (1, 3, 5, 20):
            features[f"ret_{lag}d"] = np.log(close_p / close_p.shift(lag))

    features["candle_body"] = (close_p - open_p) / (close_p + 1e-9)
    features["candle_upper_wick"] = (high_p - np.maximum(open_p, close_p)) / (close_p + 1e-9)
    features["candle_lower_wick"] = (np.minimum(open_p, close_p) - low_p) / (close_p + 1e-9)

    features["atr_norm"] = compute_atr(df, period=14) / (close_p + 1e-9)
    bb_width, percent_b = compute_bollinger_bands(close_p, period=20)
    features["bb_width"], features["percent_b"] = bb_width, percent_b
    features["rel_vol"] = vol / (vol.rolling(window=20).mean() + 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        features["vol_ret_1d"] = np.log((vol + 1.0) / (vol.shift(1) + 1.0))
    features["rsi_norm"] = compute_rsi(close_p, period=14)

    if include_smart_money:
        hl_range = (high_p - low_p).replace(0.0, np.nan)
        clv = (((close_p - low_p) - (high_p - close_p)) / hl_range).fillna(0.0).clip(-1.0, 1.0)
        features["clv"] = clv
        features["cmf_20"] = ((clv * vol).rolling(20, min_periods=5).sum() / (vol.rolling(20, min_periods=5).sum() + 1e-9)).clip(-1.0, 1.0)
        is_up = (close_p >= open_p).astype(float)
        up_vol = (vol * is_up).rolling(10, min_periods=3).sum()
        down_vol = (vol * (1.0 - is_up)).rolling(10, min_periods=3).sum()
        features["up_down_vol_10"] = np.log((up_vol + 1.0) / (down_vol + 1.0)).clip(-3.0, 3.0)
        ret_1d = features["ret_1d"]
        neg_sq = (ret_1d.where(ret_1d < 0.0, 0.0)) ** 2
        features["downside_skew_20d"] = (neg_sq.rolling(20, min_periods=5).mean() / ((ret_1d ** 2).rolling(20, min_periods=5).mean() + 1e-9)).clip(0.0, 1.0)

    if benchmark_df is not None:
        bench_close = benchmark_df["Close"].reindex(df.index).ffill()
        bench_vol = benchmark_df["Volume"].reindex(df.index).ffill()
        with np.errstate(invalid="ignore", divide="ignore"):
            bench_ret_1d = np.log(bench_close / bench_close.shift(1))
            bench_ret_5d = np.log(bench_close / bench_close.shift(5))
        bench_rel_vol = bench_vol / (bench_vol.rolling(window=20).mean() + 1e-9)

        features["rel_ret_1d"] = features["ret_1d"] - bench_ret_1d
        features["rel_ret_5d"] = features["ret_5d"] - bench_ret_5d
        features["rel_vol_diff"] = features["rel_vol"] - bench_rel_vol

        if include_smart_money:
            cov = features["ret_1d"].rolling(60, min_periods=20).cov(bench_ret_1d)
            var = bench_ret_1d.rolling(60, min_periods=20).var()
            beta = (cov / (var + 1e-9)).shift(1).clip(0.2, 3.0).fillna(1.0)
            idio_1d = features["ret_1d"] - beta * bench_ret_1d
            features["idio_ret_1d"] = idio_1d.clip(-0.5, 0.5)
            features["idio_ret_5d"] = idio_1d.rolling(5, min_periods=1).sum().clip(-0.8, 0.8)
            features["idio_ret_20d"] = idio_1d.rolling(20, min_periods=5).sum().clip(-1.2, 1.2)

    return features.ffill().fillna(0.0)


def extract_macro_features(
    fred_df: pd.DataFrame, market_dict: Dict[str, pd.DataFrame], selected_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    macro = pd.DataFrame(index=fred_df.index)

    if "DGS10" in fred_df:
        macro["dgs10_d1"], macro["dgs10_d5"] = fred_df["DGS10"].diff(1), fred_df["DGS10"].diff(5)
    if "DGS2" in fred_df:
        macro["dgs2_d5"] = fred_df["DGS2"].diff(5)
    if "T10Y2Y" in fred_df:
        macro["t10y2y_level"], macro["t10y2y_d5"] = fred_df["T10Y2Y"] / 10.0, fred_df["T10Y2Y"].diff(5)
    if "T10Y3M" in fred_df:
        macro["t10y3m_level"], macro["t10y3m_d5"] = fred_df["T10Y3M"] / 10.0, fred_df["T10Y3M"].diff(5)
    if "BAMLH0A0HYM2" in fred_df:
        macro["hy_oas_d5"], macro["hy_oas_d20"] = fred_df["BAMLH0A0HYM2"].diff(5), fred_df["BAMLH0A0HYM2"].diff(20)
    if "BAMLC0A0CM" in fred_df:
        macro["ig_oas_d5"] = fred_df["BAMLC0A0CM"].diff(5)
    if "BAMLH0A0HYM2" in fred_df and "BAMLC0A0CM" in fred_df:
        macro["credit_spread_diff_d5"] = (fred_dataframe_diff := fred_df["BAMLH0A0HYM2"] - fred_df["BAMLC0A0CM"]).diff(5)
        del fred_dataframe_diff
    if "STLFSI4" in fred_df:
        macro["stlfsi_level"], macro["stlfsi_d5"] = fred_df["STLFSI4"] / 5.0, fred_df["STLFSI4"].diff(5)
    if "T5YIE" in fred_df:
        macro["t5yie_d5"] = fred_df["T5YIE"].diff(5)

    with np.errstate(invalid="ignore", divide="ignore"):
        if "WALCL" in fred_df:
            macro["fed_assets_ret20d"] = np.log(np.maximum(fred_df["WALCL"], 1.0) / np.maximum(fred_df["WALCL"].shift(20), 1.0))
        if "WALCL" in fred_df and "WTREGEN" in fred_df and "RRPONTSYD" in fred_df:
            net_liq = fred_df["WALCL"] - (fred_df["WTREGEN"] * 1000) - (fred_df["RRPONTSYD"] * 1000)
            net_liq = net_liq.where(net_liq > 0, 1e6)
            macro["net_liq_ret20d"] = np.log(net_liq / net_liq.shift(20))

        for ticker, col, scale in (("^VIX", "vix", 50.0), ("^VXN", "vxn", 50.0), ("^VVIX", "vvix", 100.0)):
            if ticker in market_dict:
                close = market_dict[ticker]["Close"]
                macro[f"{col}_level"], macro[f"{col}_ret5d"] = close / scale, np.log(close / close.shift(5))
        for ticker, col in (("UUP", "uup_ret5d"), ("CL=F", "oil_ret5d"), ("TLT", "tlt_ret5d")):
            if ticker in market_dict:
                close = market_dict[ticker]["Close"]
                macro[col] = np.log(close / close.shift(5))
        for num, den, col in (("HG=F", "GLD", "copper_gold_ret5d"), ("HYG", "LQD", "hyg_lqd_ret5d"), ("XLY", "XLP", "xly_xlp_ret5d")):
            if num in market_dict and den in market_dict:
                ratio = market_dict[num]["Close"] / (market_dict[den]["Close"] + 1e-9)
                macro[col] = np.log(ratio / ratio.shift(5))

    macro = macro.ffill().fillna(0.0)
    if selected_cols is not None:
        valid = [col for col in selected_cols if col in macro.columns]
        if valid:
            macro = macro[valid]
    return macro
