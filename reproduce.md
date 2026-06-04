# FinRL Reproduction Pipeline

This repository contains a end-to-end reproduction pipeline for the FinRL paper  
*"Deep reinforcement learning for automated stock trading: An ensemble strategy"* (NeurIPS 2018 workshop).

## Pipeline Overview

| Step | Script | Purpose |
|------|--------|---------|
| 1 | [`reproduce/01_download_data.py`](reproduce/01_download_data.py) | Download 10 years of DOW-30 market data from Yahoo Finance |
| 2 | [`reproduce/02_feature_engineering.py`](reproduce/02_feature_engineering.py) | Compute technical indicators, VIX and turbulence index |
| 3 | [`reproduce/03_train_agents.py`](reproduce/03_train_agents.py) | Train 5 DRL agents (A2C, DDPG, PPO, SAC, TD3) |
| 4 | [`reproduce/04_backtest.py`](reproduce/04_backtest.py) | Backtest trained agents against DJIA & Min-Variance baselines |

---

## Data Configuration

- **Universe**: DOW 30 constituents
- **Period**: 10 years (`2014-01-01` → `2024-01-01`)
- **Split** (chronological by trading days):
  - **Train** – 70% (`2014-01-01` → `~2020-12-31`)
  - **Validation** – 15% (`~2021-01-01` → `~2022-06-30`)
  - **Test / Trade** – 15% (`~2022-07-01` → `2024-01-01`)
- **Indicators**: `macd`, `boll_ub`, `boll_lb`, `rsi_30`, `cci_30`, `dx_30`, `close_30_sma`, `close_60_sma`, `vix`, `turbulence`

---

## Agent Training

All agents are trained with **50,000 timesteps** for improved convergence and performance over the default 10K setting.

| Agent | Algorithm Class | Key Hyperparameters |
|-------|-----------------|---------------------|
| A2C   | `stable_baselines3.A2C`  | `n_steps=5`, `lr=7e-4` |
| DDPG  | `stable_baselines3.DDPG` | `buffer_size=10K`, `lr=1e-3` |
| PPO   | `stable_baselines3.PPO`  | `n_steps=2048`, `batch_size=64`, `lr=2.5e-4` |
| SAC   | `stable_baselines3.SAC`  | `buffer_size=100K`, `lr=1e-4` |
| TD3   | `stable_baselines3.TD3`  | `buffer_size=100K`, `lr=1e-3` |

*Environment*: Custom `StockTradingEnv` (continuous action space, reward = daily P&L, transaction cost = 0.1%).

---

## Backtest Results

### Performance Summary (Test Period)

```
================================================================================
BACKTEST RESULTS SUMMARY
================================================================================
Strategy         Final Value Ann.Return    Ann.Std   Sharpe     Max DD
--------------------------------------------------------------------------------
PPO             $ 1,244,642     15.75%     14.98%    1.051    -16.60%
DDPG            $ 1,295,942     18.92%     16.14%    1.154    -16.62%
TD3             $ 1,369,384     23.38%     17.91%    1.263    -19.51%
A2C             $ 1,181,693     11.81%     15.55%    0.795    -12.60%
SAC             $ 1,302,108     19.30%     16.20%    1.170    -17.85%
DJIA            $ 1,224,663     14.51%     14.59%    1.001    -15.89%
MIN_VARIANCE    $ 1,108,465      7.13%     12.92%    0.597    -14.52%
================================================================================
```

### Key Takeaways
- **TD3** delivered the highest absolute return (~23.4% annualised) and Sharpe ratio (1.263).
- **SAC** and **DDPG** also outperformed the DJIA benchmark with strong risk-adjusted returns.
- **A2C** underperformed relative to the other DRL agents but still achieved a positive Sharpe.
- All DRL agents (except A2C) beat the DJIA buy-and-hold benchmark on both return and Sharpe ratio.

---

## Result Visualizations

### Portfolio Value Over Time

![Portfolio Value Over Time](reproduce/results/backtest_result.png)

*All DRL agents (particularly TD3, SAC, and DDPG) end the test period above the DJIA benchmark.*

### Backtest Results Table

![Backtest Results Table](reproduce/results/backtest_table.png)

---

## Quick Start

```bash
# 1. Sync dependencies
uv sync

# 2. Download market data
uv run reproduce/01_download_data.py

# 3. (Optional) Re-run feature engineering with custom indicators
uv run reproduce/02_feature_engineering.py

# 4. Train all agents (~50K timesteps each)
uv run reproduce/03_train_agents.py

# 5. Backtest & generate plots
uv run reproduce/04_backtest.py
```

Trained model checkpoints are saved to `trained_models/` and result artifacts (plots + JSON metrics) are written to `reproduce/results/`.

---

## File Descriptions

| File | Description |
|------|-------------|
| `reproduce/01_download_data.py` | Fetches DOW-30 OHLCV via `YahooDownloader`, applies FinRL `FeatureEngineer`, splits 70:15:15, saves `datasets/{train,val,trade}_data.csv` plus `dow30_raw.csv`. |
| `reproduce/02_feature_engineering.py` | Stand-alone feature-engineering script using `stockstats`. Reads `dow30_raw.csv`, adds technical indicators / VIX / turbulence, splits 70:15:15. |
| `reproduce/03_train_agents.py` | Trains A2C, DDPG, PPO, SAC, TD3 on the training set with 50K timesteps. Saves models to `trained_models/`. |
| `reproduce/04_backtest.py` | Evaluates each trained agent on the trade set, computes Sharpe, max-drawdown, annualised return, and renders comparison plots against DJIA & min-variance baselines. |
| `reproduce/env_stocktrading.py` | Gymnasium-compatible custom trading environment compatible with `stable-baselines3`. |

---

## References

- Liu, Xiao-Yang, et al. "FinRL: Deep reinforcement learning framework to automate trading in quantitative finance." *ACM International Conference on AI in Finance (ICAIF)*. 2021.
- Zhang, Zhengyao, et al. "Deep reinforcement learning for automated stock trading: An ensemble strategy." *ACM ICAIF*. 2020.
