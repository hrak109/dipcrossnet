# DipCrossNet

Macro-conditioned PyTorch neural network for equity dip detection. Given an active stock pullback, DipCrossNet combines 60 days of equity price/volume features (Yahoo Finance) with 60 days of macroeconomic indicators (FRED) using multi-head cross-attention to predict whether the stock will rebound before hitting a volatility-scaled stop-loss.

## Setup

```bash
conda env create -f environment.yml
conda activate cs7643
```

## Running Experiments

Download Yahoo Finance and FRED data, select macro features, train, evaluate (generates Figures 1-4 and summary CSVs), and run ablation and walk-forward studies:

```bash
python run.py data
python run.py features
python run.py train
python run.py eval
python run.py ablation --study all
```

## Unit Tests

```bash
python -m unittest discover -s tests -v
```
