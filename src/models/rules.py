from typing import Dict
import numpy as np
import pandas as pd
from src.data.features import compute_bollinger_bands, compute_rsi
from src.training.metrics import compute_ml_metrics


class RuleBasedDipDetector:
    def predict_proba(self, stock_df: pd.DataFrame) -> np.ndarray:
        close = stock_df["Close"]
        rsi_vals = compute_rsi(close, period=14).values
        _, percent_b_vals = compute_bollinger_bands(close, period=20)
        rsi_conf = np.clip((0.50 - rsi_vals) / 0.50, 0.0, 1.0)
        bb_conf = np.clip((0.20 - percent_b_vals.values) / 0.20, 0.0, 1.0)
        return 0.5 * rsi_conf + 0.5 * bb_conf

    def evaluate(self, stock_df: pd.DataFrame) -> Dict[str, float]:
        valid = stock_df["is_pullback"] & (~stock_df["label"].isna())
        if not valid.any():
            return {"roc_auc": 0.5, "pr_auc": 0.0, "brier_score": 0.25}
        return compute_ml_metrics(stock_df.loc[valid, "label"].values.astype(int), self.predict_proba(stock_df)[valid])
