import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALL_YFINANCE_TICKERS
from src.data.fred_fetcher import download_all_fred_series, load_aligned_fred_data
from src.data.yfinance_fetcher import download_all_market_data


def sync_data(tickers: Optional[List[str]] = None, refresh_fred: bool = True) -> None:
    if refresh_fred:
        download_all_fred_series()
        load_aligned_fred_data()
    download_all_market_data(tickers=tickers or ALL_YFINANCE_TICKERS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synchronize FRED macro and Yahoo Finance equity data.")
    parser.add_argument("--tickers", nargs="+", default=None)
    parser.add_argument("--no-fred", action="store_true")
    args = parser.parse_args()
    sync_data(tickers=args.tickers, refresh_fred=not args.no_fred)
