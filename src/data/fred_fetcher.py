import io
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
import requests

from src.config import FRED_DATA_DIR, FRED_SERIES

WEEKLY_FRED_SERIES = {"WALCL", "WTREGEN", "STLFSI4"}


def download_fred_series(series_id: str, save_dir: Path = FRED_DATA_DIR, force: bool = False) -> Path:
    save_path = save_dir / f"{series_id}.csv"
    if save_path.exists() and not force:
        return save_path
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if df.empty or ("DATE" not in df.columns and "observation_date" not in df.columns):
        raise ValueError(f"Invalid FRED CSV returned for {series_id}")
    save_path.write_text(resp.text, encoding="utf-8")
    return save_path


def download_all_fred_series(series_map: Dict[str, str] = FRED_SERIES, force: bool = False) -> Dict[str, Path]:
    return {sid: download_fred_series(sid, force=force) for sid in series_map}


def load_aligned_fred_data(
    series_map: Dict[str, str] = FRED_SERIES, start_date: str = "2004-01-01", end_date: str = "2026-11-08",
) -> pd.DataFrame:
    aligned: Optional[pd.DataFrame] = None
    for sid in series_map:
        csv_path = FRED_DATA_DIR / f"{sid}.csv"
        if not csv_path.exists():
            download_fred_series(sid, save_dir=FRED_DATA_DIR)
        df = pd.read_csv(csv_path)
        date_col = "DATE" if "DATE" in df.columns else "observation_date"
        val_col = [c for c in df.columns if c != date_col][0]
        df["Date"] = pd.to_datetime(df[date_col])
        df[sid] = pd.to_numeric(df[val_col], errors="coerce")
        series_df = df.set_index("Date")[[sid]]
        if sid in WEEKLY_FRED_SERIES:
            series_df[sid] = series_df[sid].shift(1)
        aligned = series_df if aligned is None else aligned.join(series_df, how="outer")
    return aligned.sort_index().loc[start_date:end_date].ffill()
