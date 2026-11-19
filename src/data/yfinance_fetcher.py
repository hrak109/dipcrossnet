from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import yfinance as yf

from src.config import ALL_YFINANCE_TICKERS, YFINANCE_DATA_DIR


def _cache_path(ticker: str, save_dir: Path) -> Path:
    return save_dir / f"{ticker.replace('^', '').replace('=', '_').replace('-', '_')}.csv"


def download_ticker_data(
    ticker: str, start_date: str = "2004-01-01", end_date: Optional[str] = "2026-11-08",
    save_dir: Path = YFINANCE_DATA_DIR, force: bool = False,
) -> Path:
    save_path = _cache_path(ticker, save_dir)
    if save_path.exists() and not force:
        return save_path
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
    if df.empty:
        return save_path
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df.index.name = "Date"
    df.to_csv(save_path)
    return save_path


def download_all_market_data(
    tickers: Optional[List[str]] = None, start_date: str = "2004-01-01",
    end_date: Optional[str] = "2026-11-08", force: bool = False,
) -> Dict[str, Path]:
    paths = {}
    for ticker in (tickers or ALL_YFINANCE_TICKERS):
        try:
            paths[ticker] = download_ticker_data(ticker, start_date=start_date, end_date=end_date, force=force)
        except Exception:
            pass
    return paths


def load_ticker_data(ticker: str, save_dir: Path = YFINANCE_DATA_DIR) -> pd.DataFrame:
    save_path = _cache_path(ticker, save_dir)
    if not save_path.exists():
        download_ticker_data(ticker, save_dir=save_dir)
    df = pd.read_csv(save_path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
    df = df.sort_index()
    return df.rename(columns={c: c.capitalize() for c in df.columns})
