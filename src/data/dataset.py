import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import MARKET_TICKERS, PipelineConfig
from src.data.features import extract_macro_features, extract_stock_features
from src.data.fred_fetcher import load_aligned_fred_data
from src.data.labeling import label_triple_barrier
from src.data.yfinance_fetcher import load_ticker_data
from src.models.rules import RuleBasedDipDetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class CapitulationDipDataset(Dataset):
    def __init__(self, stock_seqs: np.ndarray, macro_seqs: np.ndarray, labels: np.ndarray, meta_info: List[Dict]):
        self.x_stock = torch.tensor(stock_seqs, dtype=torch.float32)
        self.x_macro = torch.tensor(macro_seqs, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)
        self.meta = meta_info

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        return self.x_stock[index], self.x_macro[index], self.labels[index], self.meta[index]


def build_sequences_for_ticker(
    stock_df: pd.DataFrame, stock_feats: pd.DataFrame, macro_feats: pd.DataFrame,
    ticker: str, lookback: int = 60, pullback_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
    common_dates = stock_feats.index.intersection(macro_feats.index).intersection(stock_df.index).sort_values()
    aligned = stock_df.loc[common_dates]
    stock_mat, macro_mat = stock_feats.loc[common_dates].values, macro_feats.loc[common_dates].values
    labels, is_pullback = aligned["label"].values, aligned["is_pullback"].values

    stock_seqs, macro_seqs, seq_labels, seq_meta = [], [], [], []
    for i in range(lookback, len(common_dates)):
        if np.isnan(labels[i]) or (pullback_only and not is_pullback[i]):
            continue
        stock_seqs.append(stock_mat[i - lookback : i])
        macro_seqs.append(macro_mat[i - lookback : i])
        seq_labels.append(labels[i])
        seq_meta.append({"ticker": ticker, "date": str(common_dates.values[i])[:10]})

    if not stock_seqs:
        return np.empty((0, lookback, stock_feats.shape[1])), np.empty((0, lookback, macro_feats.shape[1])), np.empty((0,)), []
    return np.array(stock_seqs, dtype=np.float32), np.array(macro_seqs, dtype=np.float32), np.array(seq_labels, dtype=np.float32), seq_meta


def _ticker_worker(task: Tuple) -> Optional[Tuple]:
    ticker, macro_features, cfg, rule_detector, benchmark_df, include_smart_money = task
    try:
        raw_stock = load_ticker_data(ticker)
        if len(raw_stock) < cfg.lookback_window + cfg.max_horizon_days:
            return None
        labeled_stock = label_triple_barrier(
            raw_stock, horizon_days=cfg.horizon_days, pullback_pct=cfg.pullback_threshold,
            rolling_peak_window=cfg.rolling_peak_window, atr_pullback_mult=cfg.atr_pullback_mult,
            min_horizon_days=cfg.min_horizon_days, max_horizon_days=cfg.max_horizon_days,
            reference_atr_pct=cfg.reference_atr_pct,
        )
        stock_feats = extract_stock_features(raw_stock, benchmark_df=benchmark_df, include_smart_money=include_smart_money)
        seqs = build_sequences_for_ticker(labeled_stock, stock_feats, macro_features, ticker, lookback=cfg.lookback_window)
        return (*seqs, rule_detector.evaluate(labeled_stock)) if len(seqs[0]) else None
    except Exception:
        return None


def _embargo_start(metadata: List[Dict], boundary_end: int, embargo_days: int) -> int:
    total = len(metadata)
    if boundary_end <= 0 or boundary_end >= total or embargo_days <= 0:
        return min(boundary_end, total)
    cutoff = pd.Timestamp(metadata[boundary_end - 1]["date"]) + pd.Timedelta(days=embargo_days)
    for idx in range(boundary_end, total):
        if pd.Timestamp(metadata[idx]["date"]) >= cutoff:
            return idx
    return total


def split_dataset_chronologically(
    stock_sequences: np.ndarray, macro_sequences: np.ndarray, labels: np.ndarray,
    metadata: List[Dict], config: PipelineConfig,
) -> Tuple[CapitulationDipDataset, CapitulationDipDataset, CapitulationDipDataset]:
    total = len(labels)
    train_end = int(total * config.train_ratio)
    val_start = _embargo_start(metadata, train_end, config.embargo_days)
    val_end = max(val_start, int(total * (config.train_ratio + config.val_ratio)))
    test_start = _embargo_start(metadata, val_end, config.embargo_days)
    return (
        CapitulationDipDataset(stock_sequences[:train_end], macro_sequences[:train_end], labels[:train_end], metadata[:train_end]),
        CapitulationDipDataset(stock_sequences[val_start:val_end], macro_sequences[val_start:val_end], labels[val_start:val_end], metadata[val_start:val_end]),
        CapitulationDipDataset(stock_sequences[test_start:], macro_sequences[test_start:], labels[test_start:], metadata[test_start:]),
    )


def create_dataloader(dataset: Dataset, batch_size: int, shuffle: bool = False, num_workers: Optional[int] = None) -> DataLoader:
    workers = min(4, os.cpu_count() or 1) if num_workers is None else num_workers
    kwargs = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    if workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)


def build_full_chronological_sequences(
    tickers: List[str], cfg: Optional[PipelineConfig] = None,
    use_benchmark_relative: bool = False, include_smart_money: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict], Dict[str, float]]:
    cfg = cfg or PipelineConfig()
    fred_df = load_aligned_fred_data(start_date=cfg.start_date, end_date=cfg.end_date)
    market_map = {t: load_ticker_data(t) for t in MARKET_TICKERS}
    sel_path = PROJECT_ROOT / "results" / "selected_macro_features.json"
    selected_cols = json.loads(sel_path.read_text()) if sel_path.exists() else None
    macro_features = extract_macro_features(fred_df, market_map, selected_cols=selected_cols)
    benchmark_df = market_map.get("SPY") if (use_benchmark_relative or include_smart_money) else None

    tasks = [(t, macro_features, cfg, RuleBasedDipDetector(), benchmark_df, include_smart_money) for t in tickers]
    workers = min(6, os.cpu_count() or 1, max(1, len(tickers)))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            outputs = [r for r in executor.map(_ticker_worker, tasks) if r is not None]
    else:
        outputs = [r for r in (_ticker_worker(t) for t in tasks) if r is not None]
    if not outputs:
        raise ValueError("No valid sequences were extracted. Check ticker data and configs.")

    stock_all = np.concatenate([o[0] for o in outputs], axis=0)
    macro_all = np.concatenate([o[1] for o in outputs], axis=0)
    labels_all = np.concatenate([o[2] for o in outputs], axis=0)
    meta_all = [m for o in outputs for m in o[3]]
    rule_results = [o[4] for o in outputs]

    sort_idx = np.argsort([m["date"] for m in meta_all])
    rule_summary = {k: float(np.mean([r[k] for r in rule_results if k in r])) for k in ("roc_auc", "pr_auc", "brier_score")}
    return stock_all[sort_idx], macro_all[sort_idx], labels_all[sort_idx], [meta_all[i] for i in sort_idx], rule_summary


def prepare_dataset(
    tickers: List[str], cfg: Optional[PipelineConfig] = None,
    use_benchmark_relative: bool = False, include_smart_money: bool = True,
):
    cfg = cfg or PipelineConfig()
    stock_seqs, macro_seqs, labels, metadata, rule_summary = build_full_chronological_sequences(
        tickers, cfg=cfg, use_benchmark_relative=use_benchmark_relative, include_smart_money=include_smart_money
    )
    train_ds, val_ds, test_ds = split_dataset_chronologically(stock_seqs, macro_seqs, labels, metadata, cfg)
    return train_ds, val_ds, test_ds, rule_summary
