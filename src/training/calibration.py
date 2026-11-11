from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_scaler(logits: np.ndarray, targets: np.ndarray) -> Optional[LogisticRegression]:
    y = np.asarray(targets, dtype=np.int64).ravel()
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(np.asarray(logits, dtype=np.float64).reshape(-1, 1), y)


def apply_platt_scaler(scaler: Optional[LogisticRegression], logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64).ravel()
    if scaler is None:
        return 1.0 / (1.0 + np.exp(-np.clip(arr, -50.0, 50.0)))
    return scaler.predict_proba(arr.reshape(-1, 1))[:, 1]


def collect_model_logits(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list, targets_list = [], []
    with torch.no_grad():
        for stock_b, macro_b, label_b, _ in data_loader:
            logits, _ = model(stock_b.to(device), macro_b.to(device))
            logits_list.extend(logits.cpu().numpy().ravel())
            targets_list.extend(label_b.cpu().numpy().ravel())
    return np.asarray(logits_list, dtype=np.float64), np.asarray(targets_list, dtype=np.float64)


def calibrate_model_predictions(
    model: nn.Module, val_loader: DataLoader, test_loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    val_logits, val_targets = collect_model_logits(model, val_loader, device)
    test_logits, test_targets = collect_model_logits(model, test_loader, device)
    scaler = fit_platt_scaler(val_logits, val_targets)
    return test_targets, apply_platt_scaler(None, test_logits), apply_platt_scaler(scaler, test_logits)
