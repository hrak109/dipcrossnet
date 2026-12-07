import unittest
import numpy as np
import pandas as pd

from src.config import PipelineConfig
from src.data.dataset import split_dataset_chronologically


class TestDataset(unittest.TestCase):
    def test_calendar_day_embargo_purges_by_date_not_row_count(self):
        dates = ["2020-03-16"] * 40 + ["2020-03-25"] * 20 + ["2020-04-20"] * 20 + ["2020-06-15"] * 20
        total = len(dates)
        metadata = [{"ticker": f"T{i % 10}", "date": d} for i, d in enumerate(dates)]
        cfg = PipelineConfig(train_ratio=0.40, val_ratio=0.30, test_ratio=0.30, embargo_days=30)
        train_ds, val_ds, test_ds = split_dataset_chronologically(
            np.zeros((total, 10, 4), dtype=np.float32),
            np.zeros((total, 10, 3), dtype=np.float32),
            np.zeros(total, dtype=np.float32),
            metadata,
            cfg,
        )
        self.assertGreaterEqual((pd.Timestamp(val_ds.meta[0]["date"]) - pd.Timestamp(train_ds.meta[-1]["date"])).days, 30)
        self.assertGreaterEqual((pd.Timestamp(test_ds.meta[0]["date"]) - pd.Timestamp(val_ds.meta[-1]["date"])).days, 30)
