import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python run.py", description="DipCrossNet: Macro-Conditioned Deep Learning for Equity Dip Detection")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=5e-4)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--model", type=str, default="dipcross-net.pt")

    args = parser.parse_args()
    if args.subcommand == "train":
        from experiments.train import run_training
        run_training(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
    elif args.subcommand == "eval":
        from experiments.evaluate import run_evaluation
        run_evaluation(model_name=args.model)


if __name__ == "__main__":
    main()
