from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import PipelineConfig


# todo: implement these temporary mocks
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


def create_dataloader(dataset: Dataset, batch_size: int, shuffle: bool = False, num_workers: Optional[int] = None) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def build_full_chronological_sequences(
    tickers: List[str], cfg: Optional[PipelineConfig] = None,
    use_benchmark_relative: bool = False, include_smart_money: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict], Dict[str, float]]:
    cfg = cfg or PipelineConfig()
    n, lookback = 64, cfg.lookback_window
    stock_seqs = np.zeros((n, lookback, 23), dtype=np.float32)
    macro_seqs = np.zeros((n, lookback, 14), dtype=np.float32)
    labels = np.array([i % 2 for i in range(n)], dtype=np.float32)
    meta = [{"ticker": (tickers or ["NVDA"])[0], "date": f"2020-01-{(i % 28) + 1:02d}"} for i in range(n)]
    return stock_seqs, macro_seqs, labels, meta, {"roc_auc": 0.5, "pr_auc": 0.5, "brier_score": 0.25}


def prepare_dataset(
    tickers: List[str], cfg: Optional[PipelineConfig] = None,
    use_benchmark_relative: bool = False, include_smart_money: bool = True,
):
    stock_seqs, macro_seqs, labels, meta, rule_summary = build_full_chronological_sequences(tickers, cfg=cfg)
    ds = CapitulationDipDataset(stock_seqs, macro_seqs, labels, meta)
    return ds, ds, ds, rule_summary
