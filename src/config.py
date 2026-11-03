from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_random_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


TARGET_TICKERS = [
    "NVDA", "AMD", "TSM", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX", "INTC",
    "KLAC", "MRVL", "NXPI", "MCHP", "ADI", "ON", "SMCI", "ASML", "MPWR", "TER",
    "WDC", "SWKS", "ENTG", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "ADBE",
    "CRM", "ORCL", "PANW", "CSCO", "SNPS", "CDNS", "ANET", "FTNT", "NOW", "INTU",
]


@dataclass
class PipelineConfig:
    start_date: str = "2004-01-01"
    end_date: str = "2026-11-01"
    lookback_window: int = 60
    pullback_threshold: float = 0.02
    atr_pullback_mult: float = 1.5
    rolling_peak_window: int = 20
    horizon_days: int = 15
    min_horizon_days: int = 10
    max_horizon_days: int = 25
    reference_atr_pct: float = 0.02
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    embargo_days: int = 30


@dataclass
class ModelConfig:
    stock_input_dim: int = 23
    macro_input_dim: int = 14
    hidden_dim: int = 128
    num_heads: int = 8
    dropout: float = 0.3
    batch_size: int = 64
    learning_rate: float = 5e-4
    weight_decay: float = 1e-3
    epochs: int = 10
    patience: int = 10
    focal_gamma: float = 2.0
    focal_alpha: float = 0.65
