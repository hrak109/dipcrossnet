import argparse
import json
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.config import MARKET_TICKERS, PipelineConfig, TARGET_TICKERS
from src.data.features import extract_macro_features
from src.data.fred_fetcher import load_aligned_fred_data
from src.data.labeling import label_triple_barrier
from src.data.yfinance_fetcher import load_ticker_data

CUTOFF_DATE = "2020-12-31"
CORR_THRESHOLD = 0.85


def run_macro_feature_selection(top_k: int = 14) -> List[str]:
    config = PipelineConfig()
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    fred_df = load_aligned_fred_data(start_date=config.start_date, end_date=config.end_date)
    market_map = {t: load_ticker_data(t) for t in MARKET_TICKERS}
    macro_features = extract_macro_features(fred_df, market_map)
    feature_names = list(macro_features.columns)

    macro_rows, label_arrays = [], []
    for ticker in TARGET_TICKERS:
        try:
            raw_stock = load_ticker_data(ticker)
            if len(raw_stock) < config.lookback_window + config.max_horizon_days:
                continue
            labeled = label_triple_barrier(
                raw_stock, horizon_days=config.horizon_days, pullback_pct=config.pullback_threshold,
                rolling_peak_window=config.rolling_peak_window, atr_pullback_mult=config.atr_pullback_mult,
                min_horizon_days=config.min_horizon_days, max_horizon_days=config.max_horizon_days,
                reference_atr_pct=config.reference_atr_pct,
            )
            dates = labeled.index.intersection(macro_features.index)
            dates = dates[dates <= CUTOFF_DATE]
            valid = labeled.loc[dates, "is_pullback"] & (~labeled.loc[dates, "label"].isna())
            if valid.sum() > 0:
                macro_rows.append(macro_features.loc[dates].loc[valid].values)
                label_arrays.append(labeled.loc[dates].loc[valid, "label"].values)
        except Exception:
            pass

    X, y = np.vstack(macro_rows), np.concatenate(label_arrays)
    mi_scores = np.nan_to_num(mutual_info_classif(X, y, random_state=42, n_neighbors=5), nan=0.0)
    report_df = pd.DataFrame({"Feature": feature_names, "Mutual_Information": mi_scores}).sort_values(
        by="Mutual_Information", ascending=False
    ).reset_index(drop=True)

    corr_matrix = pd.DataFrame(X, columns=feature_names).corr().abs()
    selected: List[str] = []
    for candidate in report_df["Feature"]:
        if not any(corr_matrix.loc[candidate, kept] > CORR_THRESHOLD for kept in selected):
            selected.append(candidate)
        if len(selected) >= top_k:
            break

    report_df.to_csv(results_dir / "macro_feature_selection_report.csv", index=False)
    (results_dir / "selected_macro_features.json").write_text(json.dumps(selected, indent=2))
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mutual-Information Macro Feature Selection for DipCrossNet.")
    parser.add_argument("--top-k", type=int, default=14)
    run_macro_feature_selection(top_k=parser.parse_args().top_k)
