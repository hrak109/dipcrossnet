from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FRED_DATA_DIR = RAW_DATA_DIR / "fred"
YFINANCE_DATA_DIR = RAW_DATA_DIR / "yfinance"


def set_random_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_project_directories() -> None:
    for d in (DATA_DIR, RAW_DATA_DIR, FRED_DATA_DIR, YFINANCE_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


ensure_project_directories()

FRED_SERIES = {
    "DGS10": "10-Year Treasury Constant Maturity Rate",
    "DGS2": "2-Year Treasury Constant Maturity Rate",
    "T10Y2Y": "10-Year Treasury Constant Maturity Minus 2-Year Treasury",
    "DTB3": "3-Month Treasury Bill Secondary Market Rate",
    "T10Y3M": "10-Year Treasury Constant Maturity Minus 3-Month Treasury",
    "BAMLH0A0HYM2": "ICE BofA US High Yield Index Option-Adjusted Spread",
    "BAMLC0A0CM": "ICE BofA US Corporate Index Option-Adjusted Spread",
    "STLFSI4": "St. Louis Fed Financial Stress Index",
    "T5YIE": "5-Year Breakeven Inflation Rate",
    "WALCL": "Federal Reserve Total Assets (Less Eliminations)",
    "WTREGEN": "Treasury General Account (TGA) Balance",
    "RRPONTSYD": "Overnight Reverse Repurchase Agreements (RRP)",
}

MARKET_TICKERS = {
    "^VIX": "CBOE Volatility Index", "^VXN": "CBOE Nasdaq-100 Volatility Index",
    "^VVIX": "CBOE VIX of VIX Index", "UUP": "Invesco DB US Dollar Index Bullish Fund",
    "CL=F": "Crude Oil Futures", "GLD": "SPDR Gold Shares", "HG=F": "Copper Futures",
    "SPY": "SPDR S&P 500 ETF Trust", "TLT": "iShares 20+ Year Treasury Bond ETF",
    "HYG": "iShares iBoxx $ High Yield Corporate Bond ETF",
    "LQD": "iShares iBoxx $ Investment Grade Corporate Bond ETF",
    "XLY": "Consumer Discretionary Select Sector SPDR Fund",
    "XLP": "Consumer Staples Select Sector SPDR Fund",
}

TARGET_TICKERS = [
    "NVDA", "AMD", "TSM", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX", "INTC",
    "KLAC", "MRVL", "NXPI", "MCHP", "ADI", "ON", "SMCI", "ASML", "MPWR", "TER",
    "WDC", "SWKS", "ENTG", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "ADBE",
    "CRM", "ORCL", "PANW", "CSCO", "SNPS", "CDNS", "ANET", "FTNT", "NOW", "INTU",
]

ALL_YFINANCE_TICKERS = list(MARKET_TICKERS) + TARGET_TICKERS


@dataclass
class PipelineConfig:
    start_date: str = "2004-01-01"
    end_date: str = "2026-11-08"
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
    dropout: float = 0.35
    batch_size: int = 64
    learning_rate: float = 2.5e-4
    weight_decay: float = 2e-3
    epochs: int = 10
    patience: int = 8
    focal_gamma: float = 2.5
    focal_alpha: float = 0.65
