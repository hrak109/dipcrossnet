import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python run.py", description="DipCrossNet: Macro-Conditioned Deep Learning for Equity Dip Detection")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_data = sub.add_parser("data")
    p_data.add_argument("--tickers", nargs="+", default=None)
    p_data.add_argument("--no-fred", action="store_true")

    p_feat = sub.add_parser("features")
    p_feat.add_argument("--top-k", type=int, default=14)

    p_train = sub.add_parser("train")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=5e-4)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--model", type=str, default="dipcross-net.pt")

    args = parser.parse_args()
    if args.subcommand == "data":
        from experiments.sync_data import sync_data
        sync_data(tickers=args.tickers, refresh_fred=not args.no_fred)
    elif args.subcommand == "features":
        from experiments.select_features import run_macro_feature_selection
        run_macro_feature_selection(top_k=args.top_k)
    elif args.subcommand == "train":
        from experiments.train import run_training
        run_training(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
    elif args.subcommand == "eval":
        from experiments.evaluate import run_evaluation
        run_evaluation(model_name=args.model)


if __name__ == "__main__":
    main()
