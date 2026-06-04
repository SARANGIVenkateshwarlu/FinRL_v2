#!/usr/bin/env python3
"""
Stock NeurIPS2018 Part 1. Data

This series is a reproduction of paper "Deep reinforcement learning for automated stock trading: An ensemble strategy".

Introduce how to use FinRL to fetch and process data that we need for ML/RL trading.
"""
from __future__ import annotations

import itertools
import os
import sys

# Allow imports from the project root (FinRL package)
for _path in {os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}:
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd
import yfinance as yf

from finrl import config_tickers
from finrl.config import INDICATORS
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten multi-index columns from newer yfinance versions."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df


# ============================================================================
# Configuration: 10 years of data with 70:15:15 split
# ============================================================================
START_DATE = "2014-01-01"
END_DATE = "2024-01-01"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def date_ratio_split(df, start_date, end_date, train_ratio=0.70, val_ratio=0.15):
    """Split dataframe into train / validation / test by chronological date ratios."""
    df_period = df[(df.date >= start_date) & (df.date < end_date)].copy()
    unique_dates = sorted(df_period["date"].unique())
    n = len(unique_dates)

    train_end_idx = int(n * train_ratio)
    val_end_idx = int(n * (train_ratio + val_ratio))

    train_end = unique_dates[train_end_idx]
    val_end = unique_dates[val_end_idx]

    train = df_period[df_period["date"] < train_end].copy()
    val = df_period[(df_period["date"] >= train_end) & (df_period["date"] < val_end)].copy()
    test = df_period[df_period["date"] >= val_end].copy()

    for split_df in (train, val, test):
        split_df.sort_values(["date", "tic"], ignore_index=True, inplace=True)
        split_df.index = split_df.date.factorize()[0]

    return train, val, test


# ============================================================================
# %% Part 1. Fetch data - Single ticker (demo)
# ============================================================================
if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)

    # Using yfinance directly
    aapl_df_yf = yf.download(
        tickers="AAPL",
        start="2020-01-01",
        end="2020-01-31",
        progress=False,
    )
    aapl_df_yf = _flatten_yf_columns(aapl_df_yf)
    print("=== yfinance download ===")
    print(aapl_df_yf.head())

    # Using FinRL's YahooDownloader
    aapl_df_finrl = YahooDownloader(
        start_date="2020-01-01",
        end_date="2020-01-31",
        ticker_list=["AAPL"],
    ).fetch_data()
    print("\n=== FinRL YahooDownloader ===")
    print(aapl_df_finrl.head())


# ============================================================================
# %% Part 2. Fetch data - DOW 30 tickers (10 years)
# ============================================================================
    print("\n=== DOW 30 Tickers ===")
    print(config_tickers.DOW_30_TICKER)

    df_raw = YahooDownloader(
        start_date=START_DATE,
        end_date=END_DATE,
        ticker_list=config_tickers.DOW_30_TICKER,
    ).fetch_data()
    print("\n=== Raw data ===")
    print(df_raw.head())
    print(f"Shape: {df_raw.shape}")
    print(f"Date range: {df_raw['date'].min()} to {df_raw['date'].max()}")
    print(f"Tickers: {df_raw['tic'].nunique()}")

    # Save raw data for the feature-engineering pipeline
    df_raw.to_csv("datasets/dow30_raw.csv", index=False)
    print("\nRaw data saved to datasets/dow30_raw.csv")


# ============================================================================
# %% Part 3. Preprocess data
# ============================================================================
    fe = FeatureEngineer(
        use_technical_indicator=True,
        tech_indicator_list=INDICATORS,
        use_vix=True,
        use_turbulence=True,
        user_defined_feature=False,
    )

    processed = fe.preprocess_data(df_raw)

    list_ticker = processed["tic"].unique().tolist()
    list_date = list(
        pd.date_range(processed["date"].min(), processed["date"].max()).astype(str)
    )
    combination = list(itertools.product(list_date, list_ticker))

    processed_full = pd.DataFrame(combination, columns=["date", "tic"]).merge(
        processed, on=["date", "tic"], how="left"
    )
    processed_full = processed_full[processed_full["date"].isin(processed["date"])]
    processed_full = processed_full.sort_values(["date", "tic"])
    processed_full = processed_full.fillna(0)

    print("\n=== Processed data ===")
    print(processed_full.head())
    print(f"Shape: {processed_full.shape}")


# ============================================================================
# %% Part 4. Split and save data (70:15:15)
# ============================================================================
    train, val, trade = date_ratio_split(
        processed_full, START_DATE, END_DATE, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO
    )

    train.to_csv("datasets/train_data.csv")
    val.to_csv("datasets/val_data.csv")
    trade.to_csv("datasets/trade_data.csv")

    print(f"\nTrain data length: {len(train)}  ({train.date.min()} to {train.date.max()})")
    print(f"Val data length:   {len(val)}    ({val.date.min()} to {val.date.max()})")
    print(f"Trade data length: {len(trade)}  ({trade.date.min()} to {trade.date.max()})")
    print("Data saved to datasets/train_data.csv, datasets/val_data.csv, datasets/trade_data.csv")
