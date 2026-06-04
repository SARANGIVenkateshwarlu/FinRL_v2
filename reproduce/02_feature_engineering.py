#!/usr/bin/env python3
"""
Step 2: Feature Engineering - Technical Indicators + VIX + Turbulence Index
Reproduction of FinRL paper (arXiv:2011.09607)
"""
import os
import sys

# Allow imports from the project root (FinRL package).
# We try cwd first (works with uv run) then fall back to __file__.
for _path in {os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}:
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd
import numpy as np
from stockstats import StockDataFrame as Sdf

from finrl.config import INDICATORS


def add_technical_indicators(df):
    """Add technical indicators using stockstats."""
    df = df.copy()
    df = df.sort_values(by=["tic", "date"])
    stock = Sdf.retype(df.copy())
    unique_ticker = stock.tic.unique()

    for indicator in INDICATORS:
        indicator_df = pd.DataFrame()
        for tic in unique_ticker:
            try:
                temp = stock[stock.tic == tic][indicator]
                temp = pd.DataFrame(temp)
                temp["tic"] = tic
                temp["date"] = df[df.tic == tic]["date"].to_list()
                indicator_df = pd.concat([indicator_df, temp], axis=0, ignore_index=True)
            except Exception as e:
                print(f"  Warning: {indicator} for {tic}: {e}")
        df = df.merge(indicator_df[["tic", "date", indicator]], on=["tic", "date"], how="left")
    df = df.sort_values(by=["date", "tic"])
    return df


def add_vix(df):
    """Add VIX volatility index."""
    import yfinance as yf

    df_vix = yf.download("^VIX", start=df.date.min(), end=df.date.max(), progress=False)
    df_vix = df_vix.reset_index()

    # Flatten multi-index columns if present
    if isinstance(df_vix.columns, pd.MultiIndex):
        df_vix.columns = df_vix.columns.droplevel(1)

    # Rename date column
    df_vix = df_vix.rename(columns={"Date": "date"})

    # Find the appropriate close-price column (prefer Adj Close, fall back to Close)
    close_col = None
    for candidate in ("Adj Close", "Close"):
        if candidate in df_vix.columns:
            close_col = candidate
            break

    if close_col is None:
        raise ValueError(
            f"Could not find close price column in VIX data. Columns: {list(df_vix.columns)}"
        )

    df_vix = df_vix.rename(columns={close_col: "vix"})
    df_vix["date"] = pd.to_datetime(df_vix["date"]).dt.strftime("%Y-%m-%d")
    df_vix = df_vix[["date", "vix"]]

    df = df.merge(df_vix, on="date", how="left")
    df["vix"] = df["vix"].ffill().bfill()
    return df


def calculate_turbulence(df):
    """Calculate financial turbulence index (Mahalanobis distance)."""
    df_price = df.pivot(index="date", columns="tic", values="close")
    df_returns = df_price.pct_change()
    unique_date = df.date.unique()
    start = 252  # 1-year lookback
    turbulence_index = [0] * start

    for i in range(start, len(unique_date)):
        current_price = df_returns[df_returns.index == unique_date[i]]
        hist_price = df_returns[
            (df_returns.index < unique_date[i])
            & (df_returns.index >= unique_date[i - 252])
        ]
        filtered_hist = hist_price.iloc[hist_price.isna().sum().min() :].dropna(axis=1)
        if len(filtered_hist.columns) < 2:
            turbulence_index.append(0)
            continue
        cov_temp = filtered_hist.cov()
        current_temp = current_price[[x for x in filtered_hist.columns]] - np.mean(
            filtered_hist, axis=0
        )
        temp = current_temp.values.dot(np.linalg.pinv(cov_temp)).dot(current_temp.values.T)
        if temp > 0:
            turbulence_temp = temp[0][0] if i > start + 2 else 0
        else:
            turbulence_temp = 0
        turbulence_index.append(turbulence_temp)

    turbulence_df = pd.DataFrame({"date": unique_date, "turbulence": turbulence_index})
    return turbulence_df


def data_split(df, start, end):
    """Split data by date range."""
    data = df[(df.date >= start) & (df.date < end)].copy()
    data = data.sort_values(["date", "tic"], ignore_index=True)
    data.index = data.date.factorize()[0]
    return data


def time_based_split(df, train_ratio=0.70, val_ratio=0.15):
    """Split dataframe into train / validation / trade by chronological date ratios."""
    unique_dates = sorted(df["date"].unique())
    n = len(unique_dates)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_dates = unique_dates[:train_end]
    val_dates = unique_dates[train_end:val_end]
    trade_dates = unique_dates[val_end:]

    train = df[df["date"].isin(train_dates)].copy()
    train = train.sort_values(["date", "tic"], ignore_index=True)
    train.index = train.date.factorize()[0]

    val = df[df["date"].isin(val_dates)].copy()
    val = val.sort_values(["date", "tic"], ignore_index=True)
    val.index = val.date.factorize()[0]

    trade = df[df["date"].isin(trade_dates)].copy()
    trade = trade.sort_values(["date", "tic"], ignore_index=True)
    trade.index = trade.date.factorize()[0]

    return train, val, trade


if __name__ == "__main__":
    print("Loading raw data...")
    df = pd.read_csv("datasets/dow30_raw.csv")
    print(f"Raw: {len(df)} rows, {df.tic.nunique()} tickers")

    # Add technical indicators
    print("\nAdding technical indicators...")
    df = add_technical_indicators(df)
    print(f"Added: {INDICATORS}")

    # Add VIX
    print("\nAdding VIX...")
    df = add_vix(df)

    # Add turbulence
    print("\nCalculating turbulence index...")
    turbulence_df = calculate_turbulence(df)
    df = df.merge(turbulence_df, on="date", how="left")

    # Fill missing values
    df = df.ffill().bfill()

    # Save processed data
    df.to_csv("datasets/dow30_processed.csv", index=False)
    print(f"\nProcessed data saved: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")

    # Split into train / validation / trade (70% / 15% / 15%)
    print("\nSplitting data (70% train / 15% val / 15% trade)...")
    train, val, trade = time_based_split(df, train_ratio=0.70, val_ratio=0.15)

    train.to_csv("datasets/train_data.csv")
    val.to_csv("datasets/val_data.csv")
    trade.to_csv("datasets/trade_data.csv")

    print(
        f"\nTrain:  {len(train)} rows  ({train.date.min()} to {train.date.max()})  "
        f"{train.date.nunique()} days"
    )
    print(
        f"Val:    {len(val)} rows    ({val.date.min()} to {val.date.max()})  "
        f"{val.date.nunique()} days"
    )
    print(
        f"Trade:  {len(trade)} rows  ({trade.date.min()} to {trade.date.max()})  "
        f"{trade.date.nunique()} days"
    )
