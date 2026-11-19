import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def compute_dynamic_horizon(
    atr_ratio: float, base_horizon_days: int = 15, reference_atr_pct: float = 0.02,
    min_horizon_days: int = 10, max_horizon_days: int = 25,
) -> int:
    effective_atr = reference_atr_pct if (np.isnan(atr_ratio) or atr_ratio <= 0) else float(atr_ratio)
    scaled_days = int(round(base_horizon_days * (reference_atr_pct / effective_atr)))
    return max(min_horizon_days, min(max_horizon_days, scaled_days))


def label_triple_barrier(
    df: pd.DataFrame, horizon_days: int = 15, pullback_pct: float = 0.03,
    rolling_peak_window: int = 20, upper_mult: float = 2.0, lower_mult: float = 1.0,
    min_upper_pct: float = 0.04, max_lower_pct: float = 0.025,
    atr_pullback_mult: float | None = None, min_horizon_days: int = 10,
    max_horizon_days: int = 25, reference_atr_pct: float = 0.02,
) -> pd.DataFrame:
    labeled_df = df.copy()
    close, high, low = labeled_df["Close"], labeled_df["High"], labeled_df["Low"]
    atr_ratio_series = compute_atr(labeled_df, period=14) / close
    rolling_peak = high.rolling(window=rolling_peak_window).max()
    pullback_ratio = (close - rolling_peak) / rolling_peak

    if atr_pullback_mult is not None:
        is_pullback = pullback_ratio <= -np.maximum(pullback_pct, atr_pullback_mult * atr_ratio_series.fillna(0.02))
    else:
        is_pullback = pullback_ratio <= -pullback_pct

    total_rows = len(labeled_df)
    labels, exit_days, horizon_used = np.full(total_rows, np.nan), np.full(total_rows, np.nan), np.full(total_rows, np.nan)
    effective_min_upper = 0.02 if atr_pullback_mult is not None else min_upper_pct

    for i in range(total_rows - max(horizon_days, max_horizon_days)):
        if not is_pullback.iloc[i]:
            continue
        entry_price, atr_val = close.iloc[i], atr_ratio_series.iloc[i]
        norm_atr = 0.02 if np.isnan(atr_val) or atr_val <= 0 else atr_val

        upper_pct = max(effective_min_upper, upper_mult * norm_atr)
        lower_pct = max(0.01, lower_mult * norm_atr) if atr_pullback_mult is not None else min(max_lower_pct, lower_mult * norm_atr)
        upper_price, lower_price = entry_price * (1.0 + upper_pct), entry_price * (1.0 - lower_pct)
        dyn_horizon = compute_dynamic_horizon(atr_val, horizon_days, reference_atr_pct, min_horizon_days, max_horizon_days)

        start, end = i + 1, i + 1 + dyn_horizon
        fwd_high, fwd_low, fwd_close = high.iloc[start:end].values, low.iloc[start:end].values, close.iloc[start:end].values

        label, exit_day = None, dyn_horizon
        for day_idx in range(len(fwd_high)):
            hit_upper, hit_lower = fwd_high[day_idx] >= upper_price, fwd_low[day_idx] <= lower_price
            if hit_upper and not hit_lower:
                label, exit_day = 1, day_idx + 1
                break
            if hit_lower:
                label, exit_day = 0, day_idx + 1
                break

        if label is None:
            final_ret = (fwd_close[-1] - entry_price) / entry_price
            max_adverse = (np.min(fwd_low) - entry_price) / entry_price
            label = 1 if final_ret > 0 and max_adverse > -lower_pct else 0

        labels[i], exit_days[i], horizon_used[i] = label, exit_day, dyn_horizon

    labeled_df["is_pullback"] = is_pullback
    labeled_df["label"] = labels
    labeled_df["exit_day"] = exit_days
    labeled_df["horizon_days"] = horizon_used
    return labeled_df
