import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.loss import FocalLoss
from src.training.metrics import compute_ml_metrics


class DipCrossTrainer:
    def __init__(
        self, model: nn.Module, device: torch.device, learning_rate: float = 5e-4, weight_decay: float = 1e-3,
        focal_alpha: float = 0.65, focal_gamma: float = 2.0, patience: int = 10, use_bce: bool = True,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion: nn.Module = nn.BCEWithLogitsLoss() if use_bce else FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.patience = patience
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "val_roc_auc": []}

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        for stock_b, macro_b, label_b, _ in train_loader:
            stock_b, macro_b, label_b = stock_b.to(self.device), macro_b.to(self.device), label_b.to(self.device)
            self.optimizer.zero_grad()
            logits, _ = self.model(stock_b, macro_b)
            loss = self.criterion(logits, label_b)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return {"train_loss": total_loss / max(1, len(train_loader))}

    def evaluate(self, val_loader: DataLoader) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss, all_probs, all_targets = 0.0, [], []
        with torch.no_grad():
            for stock_b, macro_b, label_b, _ in val_loader:
                stock_b, macro_b, label_b = stock_b.to(self.device), macro_b.to(self.device), label_b.to(self.device)
                logits, _ = self.model(stock_b, macro_b)
                total_loss += self.criterion(logits, label_b).item()
                all_probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                all_targets.extend(label_b.cpu().numpy().flatten())

        probs_arr, targets_arr = np.array(all_probs), np.array(all_targets)
        ml_metrics = compute_ml_metrics(targets_arr, probs_arr)
        return {"val_loss": total_loss / max(1, len(val_loader)), **{f"val_{k}": v for k, v in ml_metrics.items()}}, probs_arr, targets_arr

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 10) -> Dict[str, List[float]]:
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_val, no_improve = -1.0, 0
        for _ in range(1, epochs + 1):
            train_m = self.train_epoch(train_loader)
            val_m, _, _ = self.evaluate(val_loader)

            self.history["train_loss"].append(train_m["train_loss"])
            for k in ("val_loss", "val_pr_auc", "val_roc_auc"):
                self.history[k].append(val_m.get(k, 0.0))

            score = val_m["val_roc_auc"]
            if score > best_val:
                best_val, no_improve = score, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self.history
