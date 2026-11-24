import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.loss import FocalLoss
from src.training.metrics import compute_ml_metrics


def average_state_dicts(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        key: (torch.stack([sd[key] for sd in state_dicts], dim=0).mean(dim=0) if state_dicts[0][key].is_floating_point() else state_dicts[0][key].clone())
        for key in state_dicts[0]
    }


def compute_recency_weights(dates: List[str], max_year: float, half_life_years: float, device: torch.device) -> torch.Tensor:
    years = np.array([int(d[:4]) + (int(d[5:7]) - 1) / 12.0 for d in dates], dtype=np.float32)
    weights = np.power(0.5, np.maximum(0.0, max_year - years) / half_life_years)
    weights = weights / np.maximum(np.mean(weights), 1e-8)
    return torch.tensor(weights, dtype=torch.float32, device=device).unsqueeze(1)


class DipCrossTrainer:
    def __init__(
        self, model: nn.Module, device: torch.device, learning_rate: float = 5e-4, weight_decay: float = 2e-3,
        focal_alpha: float = 0.65, focal_gamma: float = 2.0, patience: int = 10,
        use_bce: bool = True, label_smoothing: float = 0.05, recency_half_life_years: float = 10.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.label_smoothing = label_smoothing if use_bce else 0.0
        self.recency_half_life_years = recency_half_life_years
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion: nn.Module = nn.BCEWithLogitsLoss(reduction="none") if use_bce else FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction="none")
        self.patience = patience
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "val_roc_auc": []}

    def train_epoch(self, train_loader: DataLoader, max_year: float) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        for stock_b, macro_b, label_b, meta_b in train_loader:
            stock_b, macro_b, label_b = stock_b.to(self.device), macro_b.to(self.device), label_b.to(self.device)
            targets = label_b * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing if self.label_smoothing > 0.0 else label_b

            self.optimizer.zero_grad()
            logits, _ = self.model(stock_b, macro_b)
            per_sample = self.criterion(logits, targets)
            if self.recency_half_life_years > 0.0 and isinstance(meta_b, dict) and "date" in meta_b:
                loss = (per_sample * compute_recency_weights(meta_b["date"], max_year, self.recency_half_life_years, self.device)).mean()
            else:
                loss = per_sample.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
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
                total_loss += self.criterion(logits, label_b).mean().item()
                all_probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                all_targets.extend(label_b.cpu().numpy().flatten())

        probs_arr, targets_arr = np.array(all_probs), np.array(all_targets)
        ml_metrics = compute_ml_metrics(targets_arr, probs_arr)
        return {"val_loss": total_loss / max(1, len(val_loader)), **{f"val_{k}": v for k, v in ml_metrics.items()}}, probs_arr, targets_arr

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 10) -> Dict[str, List[float]]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(1, epochs))
        meta = getattr(getattr(train_loader, "dataset", None), "meta", None)
        max_year = float(max(int(e["date"][:4]) + (int(e["date"][5:7]) - 1) / 12.0 for e in meta)) if meta else 2020.0

        top_ckpts: List[Tuple[float, Dict[str, torch.Tensor]]] = []
        best_val, no_improve = -1.0, 0
        for _ in range(1, epochs + 1):
            train_m = self.train_epoch(train_loader, max_year)
            val_m, _, _ = self.evaluate(val_loader)
            scheduler.step()

            self.history["train_loss"].append(train_m["train_loss"])
            for k in ("val_loss", "val_pr_auc", "val_roc_auc"):
                self.history[k].append(val_m.get(k, 0.0))

            score = val_m["val_roc_auc"]
            top_ckpts.append((score, copy.deepcopy(self.model.state_dict())))
            top_ckpts.sort(key=lambda item: item[0], reverse=True)
            top_ckpts = top_ckpts[:3]

            if score > best_val:
                best_val, no_improve = score, 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        if top_ckpts:
            self.model.load_state_dict(average_state_dicts([s for _, s in top_ckpts]))
        return self.history
