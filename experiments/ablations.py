import argparse
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import PipelineConfig, TARGET_TICKERS, set_random_seed
from src.data.dataset import CapitulationDipDataset, create_dataloader, prepare_dataset
from src.models.dipcrossnet import build_dipcrossnet, build_dipcrossnet_lite
from src.training.calibration import apply_platt_scaler, calibrate_model_predictions, fit_platt_scaler, probs_to_logits
from src.training.trainer import DipCrossTrainer

PRIMARY_SEED = 42


def compute_metrics_row(
    name: str, params: int, targets: np.ndarray, raw_probs: np.ndarray, cal_probs: np.ndarray
) -> Dict[str, object]:
    top20_mask = cal_probs >= np.quantile(cal_probs, 0.80)
    return {
        "Model": name, "Params": params,
        "ROC-AUC": float(roc_auc_score(targets, cal_probs)),
        "PR-AUC": float(average_precision_score(targets, cal_probs)),
        "Brier (Raw)": float(brier_score_loss(targets, raw_probs)),
        "Brier (Platt)": float(brier_score_loss(targets, cal_probs)),
        "Top20% Precision": float(np.mean(targets[top20_mask])),
    }


def extract_tabular_features(x_stock: np.ndarray, x_macro: np.ndarray) -> np.ndarray:
    seq = np.concatenate([x_stock, x_macro], axis=-1)
    feats = [
        seq[:, -1, :], np.mean(seq[:, -5:, :], axis=1), np.std(seq[:, -5:, :], axis=1),
        np.mean(seq[:, -20:, :], axis=1), np.std(seq[:, -20:, :], axis=1),
        np.mean(seq, axis=1), np.std(seq, axis=1), np.min(seq, axis=1), np.max(seq, axis=1),
        seq[:, -1, :] - seq[:, -5, :], seq[:, -1, :] - seq[:, -20, :],
    ]
    return np.nan_to_num(np.concatenate(feats, axis=-1), nan=0.0, posinf=0.0, neginf=0.0)


def evaluate_gbdt_baseline(
    train_ds: CapitulationDipDataset, val_ds: CapitulationDipDataset, test_ds: CapitulationDipDataset
) -> Dict[str, object]:
    X_tr = extract_tabular_features(train_ds.x_stock.numpy(), train_ds.x_macro.numpy())
    X_va = extract_tabular_features(val_ds.x_stock.numpy(), val_ds.x_macro.numpy())
    X_te = extract_tabular_features(test_ds.x_stock.numpy(), test_ds.x_macro.numpy())
    y_tr, y_va, y_te = train_ds.labels.numpy().ravel(), val_ds.labels.numpy().ravel(), test_ds.labels.numpy().ravel()

    clf = HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.05, max_iter=250, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=PRIMARY_SEED,
    ).fit(X_tr, y_tr)
    val_raw, test_raw = clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_te)[:, 1]
    scaler = fit_platt_scaler(probs_to_logits(val_raw), y_va)
    return compute_metrics_row("HistGradientBoosting (23+14)", 0, y_te, test_raw, apply_platt_scaler(scaler, probs_to_logits(test_raw)))


def evaluate_neural_variant(
    builder, name: str, train_ds: CapitulationDipDataset, val_ds: CapitulationDipDataset,
    test_ds: CapitulationDipDataset, device: torch.device, epochs: int, batch_size: int, lr: float, use_bce: bool
) -> Dict[str, object]:
    set_random_seed(PRIMARY_SEED)
    train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_ds, batch_size=max(batch_size, 512), shuffle=False)
    test_loader = create_dataloader(test_ds, batch_size=max(batch_size, 512), shuffle=False)

    model = builder(train_ds.x_stock.shape[-1], train_ds.x_macro.shape[-1])
    DipCrossTrainer(
        model=model, device=device, learning_rate=lr, weight_decay=2e-3,
        focal_alpha=0.65, focal_gamma=2.5, patience=6, use_bce=use_bce,
    ).fit(train_loader, val_loader, epochs=epochs)
    test_y, test_raw, test_cal = calibrate_model_predictions(model, val_loader, test_loader, device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return compute_metrics_row(name, params, test_y, test_raw, test_cal)


def run_all_dynamic_atr_ablations(epochs: int = 10, batch_size: int = 64) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PipelineConfig()
    base_datasets = prepare_dataset(TARGET_TICKERS, config, include_smart_money=False)[:3]
    full_datasets = prepare_dataset(TARGET_TICKERS, config, include_smart_money=True)[:3]

    variants = [
        ("DipCrossNet-Lite (1L, 23+14, BCE)", build_dipcrossnet_lite, full_datasets, 128, 5e-4, True),
        ("DipCrossNet (3L, w/o Macro, Focal)", lambda s, m: build_dipcrossnet(s, m, depth=3, use_macro=False), full_datasets, batch_size, 2.5e-4, False),
        ("DipCrossNet (3L, Base 13+14, Focal)", lambda s, m: build_dipcrossnet(s, m, depth=3), base_datasets, batch_size, 2.5e-4, False),
        ("DipCrossNet (3L, +FiLM, Focal)", lambda s, m: build_dipcrossnet(s, m, depth=3, use_film=True), full_datasets, batch_size, 2.5e-4, False),
        ("DipCrossNet (3L, 23+14, Focal)", lambda s, m: build_dipcrossnet(s, m, depth=3), full_datasets, batch_size, 2.5e-4, False),
        ("DipCrossNet (5L, 23+14, Focal)", lambda s, m: build_dipcrossnet(s, m, depth=5), full_datasets, batch_size, 2.5e-4, False),
    ]

    rows: List[Dict[str, object]] = [evaluate_gbdt_baseline(*full_datasets)]
    for name, builder, ds_tuple, bs, lr, use_bce in variants:
        rows.append(evaluate_neural_variant(builder, name, *ds_tuple, device, epochs, bs, lr, use_bce))

    results_df = pd.DataFrame(rows)
    results_df.to_csv(PROJECT_ROOT / "results" / "ablation_summary.csv", index=False)
    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run_all_dynamic_atr_ablations(epochs=args.epochs, batch_size=args.batch_size)
