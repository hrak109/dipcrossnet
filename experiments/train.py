import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import ModelConfig, PipelineConfig, TARGET_TICKERS, set_random_seed
from src.data.dataset import create_dataloader, prepare_dataset
from src.models.dipcrossnet import build_dipcrossnet, build_dipcrossnet_lite
from src.training.trainer import DipCrossTrainer


def run_training(
    epochs: int = 10, batch_size: int = 64, learning_rate: float = 2.5e-4,
    depth: int = 3, arch: str = "flagship", seed: int = 42, save_dir: Optional[Path] = None,
) -> Dict[str, float]:
    set_random_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = ModelConfig(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, patience=6)
    checkpoints_dir = save_dir or (PROJECT_ROOT / "checkpoints")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, _ = prepare_dataset(TARGET_TICKERS, PipelineConfig())
    train_loader = create_dataloader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(val_ds, batch_size=max(batch_size, 512), shuffle=False)
    test_loader = create_dataloader(test_ds, batch_size=max(batch_size, 512), shuffle=False)

    stock_dim, macro_dim = train_ds.x_stock.shape[-1], train_ds.x_macro.shape[-1]
    use_bce = arch == "lite"
    model = (
        build_dipcrossnet_lite(stock_dim, macro_dim)
        if use_bce
        else build_dipcrossnet(stock_dim, macro_dim, d_model=model_cfg.hidden_dim, num_heads=model_cfg.num_heads, depth=depth)
    ).to(device)

    trainer = DipCrossTrainer(
        model=model, device=device, learning_rate=model_cfg.learning_rate, weight_decay=model_cfg.weight_decay,
        focal_alpha=model_cfg.focal_alpha, focal_gamma=model_cfg.focal_gamma, patience=model_cfg.patience, use_bce=use_bce,
    )
    trainer.fit(train_loader, val_loader, epochs=epochs)
    test_metrics, _, _ = trainer.evaluate(test_loader)
    torch.save(model.state_dict(), checkpoints_dir / "dipcross-net.pt")
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DipCrossNet model.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--arch", type=str, default="flagship", choices=["flagship", "lite"])
    args = parser.parse_args()
    run_training(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, depth=args.depth, arch=args.arch)
