#!/usr/bin/env python3
"""
Step 4: Backtest trained agents and compare with baselines
Reproduction of FinRL paper (arXiv:2011.09607)
"""

# ============================================================================
# %% Part 1. Imports & Configuration
# ============================================================================
import os
import sys
import json

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_stocktrading import StockTradingEnv


INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30",
    "cci_30", "dx_30", "close_30_sma", "close_60_sma",
]
TRAINED_MODEL_DIR = "trained_models"
RESULTS_DIR = "results"


# ============================================================================
# %% Part 2. Environment & DRL Helpers
# ============================================================================
def create_env(df, stock_dim, initial_amount=1_000_000):
    """Create StockTradingEnv with proper parameters."""
    state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim + 2
    env_kwargs = {
        "hmax": 100,
        "initial_amount": initial_amount,
        "num_stock_shares": [0] * stock_dim,
        "buy_cost_pct": [0.001] * stock_dim,
        "sell_cost_pct": [0.001] * stock_dim,
        "state_space": state_space,
        "stock_dim": stock_dim,
        "tech_indicator_list": INDICATORS,
        "action_space": stock_dim,
        "reward_scaling": 1e-4,
    }
    return StockTradingEnv(df=df, **env_kwargs), env_kwargs


def drl_prediction(model, env):
    """Run DRL agent on environment and collect results."""
    obs, _ = env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    return env.save_asset_memory(), env.save_action_memory(), info


# ============================================================================
# %% Part 3. Metrics & Baseline Strategies
# ============================================================================
def calculate_metrics(df_values):
    """Calculate standard performance metrics."""
    df = df_values.copy()
    df['daily_return'] = df['account_value'].pct_change(1)

    returns = df['daily_return'].dropna()

    if len(returns) == 0 or returns.std() == 0:
        return {
            'final_value': df['account_value'].iloc[-1],
            'ann_return': 0,
            'ann_std': 0,
            'sharpe': 0,
            'max_drawdown': 0,
            'total_return': 0,
        }

    # Sharpe ratio (annualized)
    sharpe = (252 ** 0.5) * returns.mean() / returns.std()

    # Max drawdown
    cumulative = (1 + returns).cumprod()
    peak = cumulative.expanding(min_periods=1).max()
    drawdown = (cumulative - peak) / peak
    max_drawdown = drawdown.min()

    # Annualized return
    n_days = len(returns)
    total_return = df['account_value'].iloc[-1] / df['account_value'].iloc[0] - 1
    ann_return = (1 + total_return) ** (252 / n_days) - 1

    # Annualized std
    ann_std = returns.std() * (252 ** 0.5)

    return {
        'final_value': df['account_value'].iloc[-1],
        'ann_return': ann_return,
        'ann_std': ann_std,
        'sharpe': sharpe,
        'max_drawdown': max_drawdown,
        'total_return': total_return,
    }


def buy_and_hold_baseline(df_trade, stock_dim, initial_amount=1_000_000):
    """Buy and hold equal-weight portfolio."""
    tickers = df_trade.tic.unique()
    daily_values = []

    for date in sorted(df_trade.date.unique()):
        day_data = df_trade[df_trade.date == date]
        if len(day_data) != stock_dim:
            continue

        first_day = df_trade[df_trade.date == sorted(df_trade.date.unique())[0]]
        shares = (initial_amount / stock_dim) / first_day.close.values
        day_value = (shares * day_data.close.values).sum()
        daily_values.append({'date': date, 'account_value': day_value})

    return pd.DataFrame(daily_values)


def djia_baseline(trade_start, trade_end, initial_amount=1_000_000):
    """DJIA index as benchmark."""
    import yfinance as yf

    dji = yf.download("^DJI", start=trade_start, end=trade_end, progress=False)
    dji = dji.reset_index()

    if isinstance(dji.columns, pd.MultiIndex):
        dji.columns = [
            ' '.join(col).strip() if col[1] not in ['', ' '] else col[0]
            for col in dji.columns.values
        ]

    dji = dji.rename(columns={'Date': 'date', 'Close': 'close'})
    dji['date'] = pd.to_datetime(dji['date']).dt.strftime('%Y-%m-%d')

    if 'close' not in dji.columns:
        close_cols = [c for c in dji.columns if 'close' in c.lower() or 'Close' in c]
        if close_cols:
            dji = dji.rename(columns={close_cols[0]: 'close'})

    fst = dji['close'].iloc[0]
    dji['account_value'] = initial_amount * (dji['close'] / fst)
    return dji[['date', 'account_value']]


def min_variance_portfolio(train_df, trade_df, stock_dim, initial_amount=1_000_000):
    """Minimum variance portfolio allocation."""
    # Calculate returns from training data
    pivot = train_df.pivot(index='date', columns='tic', values='close')
    returns = pivot.pct_change().dropna()

    # Mean and covariance
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    try:
        # Simple minimum variance: equal risk contribution
        inv_cov = np.linalg.inv(cov_matrix)
        ones = np.ones(len(mean_returns))
        weights = inv_cov.dot(ones) / ones.dot(inv_cov).dot(ones)
        weights = np.maximum(weights, 0)          # No short selling
        weights = weights / weights.sum()          # Normalize
    except Exception:
        weights = np.ones(stock_dim) / stock_dim   # Fallback to equal weight

    # Apply to trade period
    trade_pivot = trade_df.pivot(index='date', columns='tic', values='close')
    first_prices = trade_pivot.iloc[0].values
    shares = (initial_amount * weights) / first_prices

    portfolio_values = []
    for date in trade_pivot.index:
        prices = trade_pivot.loc[date].values
        value = (shares * prices).sum()
        portfolio_values.append({'date': date, 'account_value': value})

    return pd.DataFrame(portfolio_values)


# ============================================================================
# %% Part 4. Load Data
# ============================================================================
if __name__ == "__main__":
    print("Loading data...")
    trade = pd.read_csv('datasets/trade_data.csv', index_col=0)
    trade.index.names = [""]

    train = pd.read_csv('datasets/train_data.csv', index_col=0)
    train.index.names = [""]

    # Validation data is available if needed for analysis
    if os.path.exists('datasets/val_data.csv'):
        val = pd.read_csv('datasets/val_data.csv', index_col=0)
        val.index.names = [""]
        print(f"Validation data: {len(val)} rows ({val.date.nunique()} days)")

    stock_dim = len(trade.tic.unique())
    print(f"Trade data: {len(trade)} rows, {stock_dim} stocks")

    # Create trade environment
    env_trade, env_kwargs = create_env(trade, stock_dim)


# ============================================================================
# %% Part 5. Backtest DRL Agents
# ============================================================================
    results = {}
    portfolio_values = {}

    algorithms = {
        "ppo": PPO,
        "ddpg": DDPG,
        "td3": TD3,
        "a2c": A2C,
        "sac": SAC,
    }

    for name, ModelClass in algorithms.items():
        model_path = os.path.join(TRAINED_MODEL_DIR, f"agent_{name}")
        if os.path.exists(f"{model_path}.zip"):
            print(f"\nTesting {name.upper()}...")
            try:
                model = ModelClass.load(model_path)
                env_test, _ = create_env(trade, stock_dim)
                df_value, df_actions, info = drl_prediction(model, env_test)
                metrics = calculate_metrics(df_value)
                results[name] = metrics
                portfolio_values[name] = df_value[['date', 'account_value']].copy()
                print(
                    f"  Final: ${metrics['final_value']:,.2f} | "
                    f"Sharpe: {metrics['sharpe']:.3f} | "
                    f"Return: {metrics['total_return']*100:.2f}%"
                )
            except Exception as e:
                print(f"  {name.upper()} FAILED: {e}")
        else:
            print(f"  {name.upper()} model not found at {model_path}")


# ============================================================================
# %% Part 6. Baseline Strategies
# ============================================================================
    print("\n--- Baselines ---")

    # DJIA
    try:
        # Use actual trade period from data (yfinance end date is exclusive)
        trade_start = trade['date'].min()
        trade_end = (pd.to_datetime(trade['date'].max()) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        dji = djia_baseline(trade_start, trade_end)
        dji['daily_return'] = dji['account_value'].pct_change(1)
        sharpe_dji = (
            (252 ** 0.5) * dji['daily_return'].mean() / dji['daily_return'].std()
            if dji['daily_return'].std() > 0 else 0
        )
        cum = (1 + dji['daily_return'].dropna()).cumprod()
        peak = cum.expanding(min_periods=1).max()
        dd = (cum - peak) / peak
        total_ret = dji['account_value'].iloc[-1] / dji['account_value'].iloc[0] - 1
        n_days = len(dji) - 1
        ann_ret = (1 + total_ret) ** (252 / n_days) - 1
        ann_std = dji['daily_return'].std() * (252 ** 0.5)

        results['djia'] = {
            'final_value': dji['account_value'].iloc[-1],
            'ann_return': ann_ret,
            'ann_std': ann_std,
            'sharpe': sharpe_dji,
            'max_drawdown': dd.min(),
            'total_return': total_ret,
        }
        portfolio_values['djia'] = dji[['date', 'account_value']].copy()
        print(f"  DJIA: Final ${dji['account_value'].iloc[-1]:,.2f} | Sharpe {sharpe_dji:.3f}")
    except Exception as e:
        print(f"  DJIA failed: {e}")

    # Min Variance
    try:
        mv = min_variance_portfolio(train, trade, stock_dim)
        mv['daily_return'] = mv['account_value'].pct_change(1)
        sharpe_mv = (
            (252 ** 0.5) * mv['daily_return'].mean() / mv['daily_return'].std()
            if mv['daily_return'].std() > 0 else 0
        )
        cum = (1 + mv['daily_return'].dropna()).cumprod()
        peak = cum.expanding(min_periods=1).max()
        dd = (cum - peak) / peak
        total_ret = mv['account_value'].iloc[-1] / mv['account_value'].iloc[0] - 1
        n_days = len(mv) - 1
        ann_ret = (1 + total_ret) ** (252 / n_days) - 1
        ann_std = mv['daily_return'].std() * (252 ** 0.5)

        results['min_variance'] = {
            'final_value': mv['account_value'].iloc[-1],
            'ann_return': ann_ret,
            'ann_std': ann_std,
            'sharpe': sharpe_mv,
            'max_drawdown': dd.min(),
            'total_return': total_ret,
        }
        portfolio_values['min_variance'] = mv[['date', 'account_value']].copy()
        print(
            f"  Min-Variance: Final ${mv['account_value'].iloc[-1]:,.2f} | "
            f"Sharpe {sharpe_mv:.3f}"
        )
    except Exception as e:
        print(f"  Min-Variance failed: {e}")


# ============================================================================
# %% Part 7. Save & Display Results
# ============================================================================
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open('datasets/backtest_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=float)

    print("\n" + "=" * 80)
    print("BACKTEST RESULTS SUMMARY")
    print("=" * 80)
    print(
        f"{'Strategy':<15} {'Final Value':>12} {'Ann.Return':>10} "
        f"{'Ann.Std':>10} {'Sharpe':>8} {'Max DD':>10}"
    )
    print("-" * 80)
    for name, m in results.items():
        print(
            f"{name.upper():<15} ${m['final_value']:>10,.0f} "
            f"{m['ann_return']*100:>9.2f}% {m['ann_std']*100:>9.2f}% "
            f"{m['sharpe']:>8.3f} {m['max_drawdown']*100:>9.2f}%"
        )
    print("=" * 80)


# ============================================================================
# %% Part 8. Plot & Export Visualizations
# ============================================================================
    # Merge all portfolio value series on date
    result = None
    for name, df in portfolio_values.items():
        df = df.copy()
        df = df.rename(columns={'account_value': name.upper()})
        if result is None:
            result = df
        else:
            result = pd.merge(result, df, on='date', how='outer')

    if result is not None and len(result.columns) > 1:
        result['date'] = pd.to_datetime(result['date'])
        result = result.sort_values('date').set_index('date')

        plt.rcParams["figure.figsize"] = (15, 5)
        plt.figure()
        result.plot()
        plt.title("Portfolio Value Over Time")
        plt.xlabel("Date")
        plt.ylabel("Portfolio Value ($)")
        plt.legend(title="Strategy")
        plt.tight_layout()
        plot_path = os.path.join(RESULTS_DIR, "backtest_result.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\nPlot saved to {plot_path}")

    # Save summary table as image
    summary_df = pd.DataFrame(results).T
    summary_df = summary_df[
        ['final_value', 'ann_return', 'ann_std', 'sharpe', 'max_drawdown', 'total_return']
    ]
    summary_df = summary_df.round(4)

    fig, ax = plt.subplots(figsize=(12, max(2, len(summary_df) * 0.5)))
    ax.axis('off')

    table_data = [
        ['Strategy', 'Final Value', 'Ann.Return', 'Ann.Std', 'Sharpe', 'Max DD', 'Total Return']
    ]
    for name, row in summary_df.iterrows():
        table_data.append([
            name.upper(),
            f"${row['final_value']:,.0f}",
            f"{row['ann_return']*100:.2f}%",
            f"{row['ann_std']*100:.2f}%",
            f"{row['sharpe']:.3f}",
            f"{row['max_drawdown']*100:.2f}%",
            f"{row['total_return']*100:.2f}%",
        ])

    table = ax.table(
        cellText=table_data,
        cellLoc='center',
        loc='center',
        colWidths=[0.15, 0.15, 0.13, 0.13, 0.11, 0.13, 0.13],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='w')

    for i in range(1, len(table_data)):
        for j in range(len(table_data[0])):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')

    plt.title("Backtest Results Summary", fontsize=14, weight='bold', pad=20)
    table_path = os.path.join(RESULTS_DIR, "backtest_table.png")
    plt.savefig(table_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Table saved to {table_path}")
