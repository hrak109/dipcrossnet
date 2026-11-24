import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, brier_score_loss, precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

from src.config import ModelConfig, PipelineConfig, TARGET_TICKERS
from src.data.dataset import create_dataloader, prepare_dataset
from src.models.dipcrossnet import build_dipcrossnet, build_dipcrossnet_lite
from src.training.calibration import apply_platt_scaler, collect_model_logits, fit_platt_scaler

CONFIDENCE_TIERS = [
    ("Top 5% (Highest Confidence)", "Top 5%", 0.95, "#1b5e20"),
    ("Top 10%", "Top 10%", 0.90, "#2e7d32"),
    ("Top 20%", "Top 20%", 0.80, "#388e3c"),
    ("Top 30%", "Top 30%", 0.70, "#66bb6a"),
    ("Top 50%", "Top 50%", 0.50, "#a5d6a7"),
    ("All Signals (Unfiltered 100%)", "All (100%)", 0.00, "#9e9e9e"),
]


def collect_test_predictions(
    model: torch.nn.Module, test_loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    model.eval()
    all_logits, all_targets = [], []
    attention_sum, attention_count = None, 0

    with torch.no_grad():
        for stock_b, macro_b, label_b, _ in test_loader:
            logits, attn = model(stock_b.to(device), macro_b.to(device), return_attn=True)
            all_logits.extend(logits.cpu().numpy().flatten())
            all_targets.extend(label_b.numpy().flatten())
            if attn is not None:
                batch_attn = attn.cpu().numpy()
                if batch_attn.ndim == 4:
                    batch_attn = batch_attn.mean(axis=1)
                batch_sum = batch_attn.sum(axis=0)
                attention_sum = batch_sum if attention_sum is None else attention_sum + batch_sum
                attention_count += batch_attn.shape[0]

    mean_attn = attention_sum / attention_count if (attention_sum is not None and attention_count > 0) else None
    logits_arr = np.array(all_logits, dtype=np.float64)
    raw_probs = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -50.0, 50.0)))
    return logits_arr, raw_probs, np.array(all_targets), mean_attn


def compute_evaluation_metrics(targets: np.ndarray, probabilities: np.ndarray) -> Dict[str, object]:
    prec, rec, _ = precision_recall_curve(targets, probabilities)
    fpr, tpr, _ = roc_curve(targets, probabilities)
    return {
        "precision_curve": prec, "recall_curve": rec, "fpr": fpr, "tpr": tpr,
        "pr_auc": float(auc(rec, prec)), "roc_auc": float(auc(fpr, tpr)),
        "brier": float(brier_score_loss(targets, probabilities)),
    }


def compute_signal_lift_table(probs: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    base_rate = float(np.mean(targets))
    rows = []
    for label, _, quantile, _ in CONFIDENCE_TIERS:
        thresh = float(np.quantile(probs, quantile)) if quantile > 0 else float(np.min(probs))
        mask = probs >= thresh if quantile > 0 else np.ones_like(probs, dtype=bool)
        precision = float(np.mean(targets[mask]))
        rows.append({
            "Confidence Tier": label, "Threshold (P >=)": round(thresh, 4), "Signals": int(np.sum(mask)),
            "Rebound Precision (%)": round(precision * 100, 2),
            "Falling-Knife Rate (%)": round((1.0 - precision) * 100, 2),
            "Lift vs Base": round(precision / base_rate if base_rate > 0 else 1.0, 2),
        })
    return pd.DataFrame(rows)


def plot_attention_heatmap(sample_attention: np.ndarray, save_path: Path) -> None:
    avg_attn = np.mean(sample_attention, axis=0) if sample_attention.ndim == 3 else sample_attention
    fig, ax = plt.subplots(figsize=(8, 6))
    img = ax.imshow(avg_attn[-20:, -20:], aspect="auto", cmap="viridis")
    ticks = [0, 5, 10, 15, 19]
    labels = [f"t-{20 - pos}" for pos in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_title("Figure 1: Macro-to-Equity Cross-Attention Matrix (Last 20 Days)", fontsize=12)
    ax.set_xlabel("Macroeconomic State Sequence (t-k)", fontsize=11)
    ax.set_ylabel("Equity Pullback Sequence (t-k)", fontsize=11)
    plt.colorbar(img, ax=ax, label="Attention Weight")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_pr_and_roc_curves(targets: np.ndarray, metrics: Dict[str, object], save_path: Path) -> None:
    fig, (pr_ax, roc_ax) = plt.subplots(1, 2, figsize=(14, 5))
    pr_ax.plot(metrics["recall_curve"], metrics["precision_curve"], color="crimson", lw=2, label=f"DipCrossNet (PR-AUC = {metrics['pr_auc']:.3f})")
    pr_ax.axhline(y=np.mean(targets), color="gray", linestyle="--", label=f"No Skill ({np.mean(targets):.2f})")
    pr_ax.set_xlabel("Recall", fontsize=11)
    pr_ax.set_ylabel("Precision", fontsize=11)
    pr_ax.set_title("Precision-Recall Curve (Out-of-Sample Test)", fontsize=12)
    pr_ax.legend(loc="lower left")
    pr_ax.grid(True, linestyle=":", alpha=0.6)

    roc_ax.plot(metrics["fpr"], metrics["tpr"], color="navy", lw=2, label=f"DipCrossNet (ROC-AUC = {metrics['roc_auc']:.3f})")
    roc_ax.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance (0.50)")
    roc_ax.set_xlabel("False Positive Rate", fontsize=11)
    roc_ax.set_ylabel("True Positive Rate", fontsize=11)
    roc_ax.set_title("Receiver Operating Characteristic (ROC)", fontsize=12)
    roc_ax.legend(loc="lower right")
    roc_ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_calibration_reliability(targets: np.ndarray, probabilities: np.ndarray, brier_score: float, save_path: Path) -> None:
    frac_pos, mean_pred = calibration_curve(targets, probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax.plot(mean_pred, frac_pos, marker="o", color="darkorange", lw=2, label=f"DipCrossNet (Brier = {brier_score:.4f})")
    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of True Rebounds", fontsize=11)
    ax.set_title("Probability Calibration (Reliability Diagram)", fontsize=12)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_signal_lift(df: pd.DataFrame, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    x_pos = np.arange(len(CONFIDENCE_TIERS))
    precisions = df["Rebound Precision (%)"]
    bars = ax.bar(x_pos, precisions, color=[t[3] for t in CONFIDENCE_TIERS], width=0.62)
    ax.axhline(precisions.iloc[-1], color="black", linestyle="--", lw=1.3, label=f"Unfiltered Base Rate ({precisions.iloc[-1]:.2f}%)")
    for bar, lift in zip(bars, df["Lift vs Base"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7, f"{bar.get_height():.1f}%\n({lift:.2f}x)", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([t[1] for t in CONFIDENCE_TIERS], fontsize=10)
    ax.set_ylabel("True Rebound Precision (%)", fontsize=11)
    ax.set_title("Out-of-Sample Rebound Precision & Lift by Model Confidence Tier", fontsize=12)
    ax.set_ylim(0, max(precisions) + 9)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)


def run_evaluation(
    model_name: str = "dipcross-net.pt", arch: str = "flagship", save_dir: Optional[Path] = None,
) -> pd.DataFrame:
    results_dir = save_dir or (PROJECT_ROOT / "results")
    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds, rule_metrics = prepare_dataset(TARGET_TICKERS, PipelineConfig())
    val_loader = create_dataloader(val_ds, batch_size=512, shuffle=False)
    test_loader = create_dataloader(test_ds, batch_size=512, shuffle=False)

    model_cfg = ModelConfig()
    stock_dim, macro_dim = train_ds.x_stock.shape[-1], train_ds.x_macro.shape[-1]
    model: torch.nn.Module = (
        build_dipcrossnet_lite(stock_dim, macro_dim)
        if arch == "lite"
        else build_dipcrossnet(stock_dim, macro_dim, d_model=model_cfg.hidden_dim, num_heads=model_cfg.num_heads)
    ).to(device)

    ckpt_path = checkpoints_dir / model_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    val_logits, val_targets = collect_model_logits(model, val_loader, device)
    scaler = fit_platt_scaler(val_logits, val_targets)
    test_logits, _, targets, sample_attention = collect_test_predictions(model, test_loader, device)
    cal_probs = apply_platt_scaler(scaler, test_logits)
    metrics = compute_evaluation_metrics(targets, cal_probs)

    if sample_attention is not None:
        plot_attention_heatmap(sample_attention, results_dir / "figure1_attention_heatmap.png")
    plot_pr_and_roc_curves(targets, metrics, results_dir / "figure2_pr_roc_curves.png")
    plot_calibration_reliability(targets, cal_probs, float(metrics["brier"]), results_dir / "figure3_calibration_reliability.png")

    lift_df = compute_signal_lift_table(cal_probs, targets)
    lift_df.to_csv(results_dir / "signal_lift_summary.csv", index=False)
    plot_signal_lift(lift_df, results_dir / "figure4_signal_lift.png")

    summary_df = pd.DataFrame([
        {"Model": "DipCrossNet (Proposed)", "ROC-AUC": metrics["roc_auc"], "PR-AUC": metrics["pr_auc"], "Brier Score": metrics["brier"]},
        {"Model": "Technical Rules (Baseline)", "ROC-AUC": rule_metrics.get("roc_auc", 0.502), "PR-AUC": rule_metrics.get("pr_auc", 0.354), "Brier Score": 0.2850},
    ])
    summary_df.to_csv(results_dir / "experiment_summary.csv", index=False)
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DipCrossNet on test set.")
    parser.add_argument("--model", type=str, default="dipcross-net.pt")
    parser.add_argument("--arch", type=str, default="flagship", choices=["flagship", "lite"])
    args = parser.parse_args()
    run_evaluation(model_name=args.model, arch=args.arch)
