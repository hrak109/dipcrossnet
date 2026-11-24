import argparse
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import PipelineConfig, TARGET_TICKERS, set_random_seed
from src.data.dataset import CapitulationDipDataset, build_full_chronological_sequences, create_dataloader
from src.models.dipcrossnet import build_dipcrossnet
from src.training.calibration import calibrate_model_predictions
from src.training.trainer import DipCrossTrainer

WALK_FORWARD_FOLDS = [
    ("2020 (COVID)", "2020-01-01", "2020-12-31"),
    ("2021", "2021-01-01", "2021-12-31"),
    ("2022 (Bear)", "2022-01-01", "2022-12-31"),
    ("2023", "2023-01-01", "2023-12-31"),
    ("2024", "2024-01-01", "2024-12-31"),
    ("2025-2026", "2025-01-01", "2026-12-31"),
]


def make_subset(stock_seqs: np.ndarray, macro_seqs: np.ndarray, labels: np.ndarray, metadata: List[Dict], mask: np.ndarray) -> CapitulationDipDataset:
    idx = np.nonzero(mask)[0]
    return CapitulationDipDataset(stock_seqs[idx], macro_seqs[idx], labels[idx], [metadata[i] for i in idx])


def run_walk_forward(epochs: int = 10, batch_size: int = 64, seed: int = 42) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PipelineConfig()
    stock_seqs, macro_seqs, labels, metadata, _ = build_full_chronological_sequences(TARGET_TICKERS, cfg=config)
    event_dates = pd.to_datetime([entry["date"] for entry in metadata])
    embargo = pd.Timedelta(days=config.embargo_days)

    fold_rows = []
    for fold_name, test_start_str, test_end_str in WALK_FORWARD_FOLDS:
        test_start, test_end = pd.Timestamp(test_start_str), pd.Timestamp(test_end_str)
        val_end = test_start - embargo
        val_start = val_end - pd.Timedelta(days=365)
        train_end = val_start - embargo

        train_ds = make_subset(stock_seqs, macro_seqs, labels, metadata, event_dates <= train_end)
        val_ds = make_subset(stock_seqs, macro_seqs, labels, metadata, (event_dates >= val_start) & (event_dates <= val_end))
        test_ds = make_subset(stock_seqs, macro_seqs, labels, metadata, (event_dates >= test_start) & (event_dates <= test_end))

        set_random_seed(seed)
        train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = create_dataloader(val_ds, batch_size=max(batch_size, 512), shuffle=False)
        test_loader = create_dataloader(test_ds, batch_size=max(batch_size, 512), shuffle=False)

        model = build_dipcrossnet(train_ds.x_stock.shape[-1], train_ds.x_macro.shape[-1]).to(device)
        DipCrossTrainer(
            model=model, device=device, learning_rate=2.5e-4, weight_decay=2e-3,
            focal_alpha=0.65, focal_gamma=2.5, patience=6, use_bce=False,
        ).fit(train_loader, val_loader, epochs=epochs)
        test_y, test_raw, test_cal = calibrate_model_predictions(model, val_loader, test_loader, device)

        fold_rows.append({
            "Fold": fold_name, "Test Events": int(len(test_y)), "Base Rate": float(np.mean(test_y)),
            "ROC-AUC": float(roc_auc_score(test_y, test_cal)),
            "PR-AUC": float(average_precision_score(test_y, test_cal)),
            "Brier (Raw)": float(brier_score_loss(test_y, test_raw)),
            "Brier (Platt)": float(brier_score_loss(test_y, test_cal)),
        })

    fold_df = pd.DataFrame(fold_rows)
    weights = fold_df["Test Events"].values.astype(float)
    summary = {
        "Fold": "WEIGHTED MEAN OOS (2020-2026)", "Test Events": int(weights.sum()),
        **{col: float(np.average(fold_df[col].values, weights=weights)) for col in ("Base Rate", "ROC-AUC", "PR-AUC", "Brier (Raw)", "Brier (Platt)")},
    }
    fold_df = pd.concat([fold_df, pd.DataFrame([summary])], ignore_index=True)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(results_dir / "walk_forward_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_walk_forward(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
