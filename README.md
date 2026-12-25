<div align="center">

# DipCrossNet

### *Macro-Conditioned Deep Learning for Equity Dip Detection*

A 3-layer PyTorch neural network that fuses 60 days of equity price/volume trajectories with 60 days of macroeconomic indicators via multi-head cross-attention to distinguish temporary **capitulation dips** from **falling knives**.

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment.yml)
[![Technical Report](https://img.shields.io/badge/Technical_Report-report%2Fmain.tex-6366f1?style=for-the-badge&logo=latex&logoColor=white)](report/main.tex)

</div>

---

## 📄 Technical Report

* **Full Report (LaTeX Source):** [`report/main.tex`](report/main.tex) — [https://github.com/hrak109/dipcrossnet/blob/main/report/main.tex](https://github.com/hrak109/dipcrossnet/blob/main/report/main.tex)
* Covers problem motivation, Dynamic-ATR Triple-Barrier labeling, anti-leakage design, full architecture details, controlled ablations, calibration analysis, and 6-fold walk-forward evaluation across 2020–2026.

---

## 🏆 Key Performance Highlights

Evaluated chronologically on **$N = 16,052$ out-of-sample test pullbacks** (42.34% base rate, 30-day calendar embargo, Platt-calibrated):

| Metric | Value | Why It Matters |
| :--- | :---: | :--- |
| **ROC-AUC** | **`0.5574`** | Matches validation (`0.5546`); outperforms Technical Rules (`0.5061`) & HistGradientBoosting (`0.5207`) |
| **PR-AUC** | **`0.4855`** | +6.10 pts above Technical Rules (`0.4245`) and +2.17 pts above HistGradientBoosting (`0.4638`) |
| **Platt Brier Score** | **`0.2422`** | Lowest calibration error across all tested models (vs. `0.2441` base-rate Brier) |
| **Top-5% Rebound Precision** | **`59.15%`** | **1.40× lift** over the 42.34% base rate (`803` signals) with monotonic lift across all 6 tiers |
| **2022 Bear Market ROC-AUC** | **`0.6182`** | Peak separation during systemic macro stress (`6,730` bear-market pullbacks) |
| **Walk-Forward Mean ROC-AUC** | **`0.5423`** | Positive separation in **5 of 6 annual regimes (2020–2026)** across **`36,343` OOS events** |
| **Macro Stream Ablation** | **`0.4985` vs `0.5574`** | Removing macro cross-attention collapses AUC to near-random, proving macro conditioning is essential |

---

## 🧠 Architecture & Training

DipCrossNet (`1.08M` parameters) consumes two strictly historical 60-day sequences over `[t−60, t−1]`:

* **Stock Tensor (`[B, 60, 23]`):** 13 price, candlestick, volatility, and momentum indicators + 4 smart-money accumulation proxies + 6 market-relative residual return features.
* **Macro Tensor (`[B, 60, 14]`):** 14 stationary macroeconomic and cross-asset series selected via Mutual Information and collinearity pruning (`|r| > 0.85`) strictly on data through `2020-12-31`.
* **Dual Sequence Encoders:**
  * *Equity stream:* Multi-scale Conv1D (`k=3, 5`) + LayerNorm/GELU → 3-layer residual BiGRU → 8-head self-attention.
  * *Macro stream:* Conv1D (`k=3`) → 3-layer residual BiLSTM.
* **3-Layer 8-Head Macro-to-Equity Cross-Attention:** Equity states act as **Queries** attending over macro states as **Keys/Values** with pre-norm residual FFN blocks, concentrating attention on recent macro transitions (`t−5` to `t−2`).
* **Classification Head & Regularization:** Dual temporal pooling (`t−1` + 60-day mean) → 3-layer MLP head, trained with **Focal Loss** (`α=0.65, γ=2.5`), **10-year half-life exponential recency weighting**, AdamW, cosine annealing, **top-3 epoch weight averaging** by validation ROC-AUC, and **post-hoc Platt calibration**.

<p align="center">
  <img src="results/figure1_attention_heatmap.png" alt="Mean Macro-to-Equity Cross-Attention Heatmap" width="76%" />
</p>

---

## 📊 Data & Anti-Leakage Design

* **Sources (`2004-01-01` – `2026-11-08`):**
  * **Yahoo Finance:** Daily OHLCV for 39 semiconductor and mega-cap technology stocks plus 13 cross-asset benchmarks (equity, volatility, Treasury, credit, dollar, commodity, and defensive/cyclical sectors).
  * **FRED:** 12 macroeconomic series (Treasury yields/spreads, corporate & high-yield credit spreads, financial stress, inflation expectations, Fed liquidity balances).
* **Dynamic-ATR Triple-Barrier Labeling:**
  * Active pullback triggered when `Close_t` drops at least `max(2.0%, 1.5 × ATR_14 / Close_t)` below its 20-day rolling high.
  * Volatility-adaptive horizon: `H_t = clip(round(15 × 0.02 / ATR%_t), 10, 25)` trading days.
  * Profit target **`+2 × ATR%`** vs. stop-loss **`−1 × ATR%`** (~110k labeled pullback events). Because the stop-loss is half the distance of the target, the empirical test base rate sits at **42.34%**.
* **Strict Leakage Prevention:** Chronological `70% / 15% / 15%` split with a **30-calendar-day embargo**, forward-fill only (no backward fill), 1-observation lag on weekly FRED releases, and feature selection strictly bounded to `<= 2020-12-31`.

---

## 📈 Experimental Results

### Model Comparison & Controlled Ablations (`N = 16,052`)

| Model | Params | ROC-AUC | PR-AUC | Brier (Raw) | Brier (Platt) | Top-20% Prec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Technical Rules (RSI + BB) | — | 0.5061 | 0.4245 | 0.2850 | — | — |
| HistGradientBoosting (23+14) | — | 0.5207 | 0.4638 | 0.2534 | 0.2446 | 47.09% |
| DipCrossNet-Lite (1L, 23+14, BCE) | 56.3k | 0.5368 | 0.4530 | 0.2655 | 0.2441 | 48.55% |
| DipCrossNet (3L, w/o Macro, Focal) | 377.5k | 0.4985 | 0.4262 | 0.2546 | 0.2453 | 43.44% |
| DipCrossNet (3L, Base 13+14, Focal) | 1.08M | **0.5587** | **0.4933** | 0.2541 | 0.2434 | 49.05% |
| DipCrossNet (3L, +FiLM, Focal) | 1.16M | 0.5568 | 0.4780 | 0.2590 | 0.2430 | 48.89% |
| **DipCrossNet (Chosen 3L, 23+14, Focal)** | **1.08M** | **0.5574** | **0.4855** | 0.2566 | **0.2422** | **50.86%** |
| DipCrossNet (5L, 23+14, Focal) | 1.69M | 0.5358 | 0.4819 | 0.2549 | 0.2427 | 50.73% |

*Generalization follows an inverted-U depth curve (1L `0.5368` → 3L `0.5574` → 5L `0.5358`). While the reduced `13+14` feature set edges slightly higher on global AUC, the full `23+14` model achieves the best Platt calibration (`0.2422`) and highest Top-20% precision (`50.86%`).*

<p align="center">
  <img src="results/figure2_pr_roc_curves.png" alt="Precision-Recall and ROC Curves" width="95%" />
</p>

### Confidence-Tier Signal Lift (`N = 16,052`)

| Confidence Tier | Threshold (`P >=`) | Signals | Rebound Precision | Falling-Knife Rate | Lift vs. Base |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top 5% (Highest Confidence)** | `0.4660` | 803 | **59.15%** | 40.85% | **1.40×** |
| Top 10% | `0.4516` | 1,606 | 52.55% | 47.45% | 1.24× |
| Top 20% | `0.4296` | 3,211 | 50.86% | 49.14% | 1.20× |
| Top 30% | `0.4191` | 4,816 | 50.50% | 49.50% | 1.19× |
| Top 50% | `0.3976` | 8,026 | 46.44% | 53.56% | 1.10× |
| All Signals (Unfiltered 100%) | `0.3018` | 16,052 | 42.34% | 57.66% | 1.00× |

<p align="center">
  <img src="results/figure3_calibration_reliability.png" alt="Platt Calibration Reliability Diagram" width="48%" />
  <img src="results/figure4_signal_lift.png" alt="Signal Lift Across Confidence Tiers" width="48%" />
</p>

### 6-Fold Expanding Walk-Forward (2020–2026)

| Fold (Regime) | Test Events | Base Rate | ROC-AUC | PR-AUC | Brier (Raw) | Brier (Platt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2020 (COVID) | 4,540 | 50.31% | 0.5672 | 0.5542 | 0.2493 | 0.2493 |
| 2021 | 4,790 | 44.70% | 0.5395 | 0.5019 | 0.2519 | 0.2470 |
| **2022 (Bear)** | **6,730** | **33.68%** | **0.6182** | **0.4725** | 0.2867 | 0.2799 |
| 2023 | 4,934 | 45.93% | 0.5693 | 0.5474 | 0.2552 | 0.2645 |
| 2024 | 5,777 | 45.30% | 0.5011 | 0.4701 | 0.2514 | 0.2537 |
| 2025–2026 | 9,572 | 39.21% | 0.4894 | 0.3901 | 0.2582 | 0.2458 |
| **Weighted Mean OOS** | **36,343** | **42.18%** | **0.5423** | **0.4747** | **0.2600** | **0.2565** |

---

## 🔮 Future Possibilities & Research Directions

* **Multi-Year & Multi-Regime Validation Windows:** Replace single calm-year checkpoint selection (which softened `2025–2026` AUC when tuned solely on `2024`) with rolling multi-regime validation.
* **Multi-Seed & Regime-Conditional Ensembling:** Combine diverse random seeds and regime-aware weights to reduce variance and sharpen tail-tier probability calibration.
* **Cross-Sector & Global Equity Expansion:** Expand beyond the 39 semiconductor and mega-cap tech universe to mitigate sector concentration and survivorship bias.
* **Richer Market Feeds:** Integrate intraday order-flow/microstructure signals, earnings-calendar catalysts, and options-implied skew alongside daily Yahoo Finance and FRED data.
* **End-to-End Portfolio & Execution Integration:** Pair DipCrossNet's top-decile dip ranking with learned exit policies, dynamic position sizing (e.g., risk-budgeted or Kelly-scaled execution), and live quantitative inference pipelines.

---

## ⚙️ Setup

```bash
conda env create -f environment.yml
conda activate dipcrossnet
```

## 🚀 Running Experiments

Download Yahoo Finance and FRED data, select macro features, train, evaluate (generates Figures 1–4 and summary CSVs in `results/`), and run ablation and walk-forward studies:

```bash
python run.py data
python run.py features
python run.py train
python run.py eval
python run.py ablation --study all
```

## 🧪 Unit Tests

```bash
python -m unittest discover -s tests -v
```
