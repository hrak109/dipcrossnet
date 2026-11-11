from typing import Dict
import numpy as np
from sklearn.metrics import auc, brier_score_loss, precision_recall_curve, roc_auc_score


def compute_ml_metrics(true_labels: np.ndarray, predicted_probs: np.ndarray) -> Dict[str, float]:
    try:
        roc = float(roc_auc_score(true_labels, predicted_probs))
    except Exception:
        roc = 0.5
    try:
        prec, rec, _ = precision_recall_curve(true_labels, predicted_probs)
        pr = float(auc(rec, prec))
    except Exception:
        pr = 0.0
    return {"roc_auc": roc, "pr_auc": pr, "brier_score": float(brier_score_loss(true_labels, predicted_probs))}
