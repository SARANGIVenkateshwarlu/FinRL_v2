#!/usr/bin/env python3
"""
Step 2: Feature Engineering - Technical Indicators + Turbulence Index
Reproduction of FinRL paper (arXiv:2011.09607)
"""
import pandas as pd
import numpy as np
from stockstats import StockDataFrame as Sdf

# 8 technical indicators as specified in config.py
INDICATORS = [
    "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30",
    "close_30_sma", "close_60_sma"
]

TRAIN_START = "2014-01-06"
TRAIN_END = "2021-12-31"
TRADE_START = "2022-01-01"
TRADE_END = "2022-06-30"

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
    if isinstance(df_vix.columns, pd.MultiIndex):
        df_vix.columns = [' '.join(col).strip() if col[1] not in ['', ' '] else col[0] 
                         for col in df_vix.columns.values]
    df_vix = df_vix.rename(columns={'Date': 'date', 'Close': 'vix', 
                                     'Adj Close': 'vix', 'Close': 'vix'})
    df_vix['date'] = pd.to_datetime(df_vix['date']).dt.strftime('%Y-%m-%d')
    # Keep only date and vix
    if 'vix' not in df_vix.columns:
        close_col = [c for c in df_vix.columns if 'close' in c.lower() or 'Close' in c][0]
        df_vix = df_vix.rename(columns={close_col: 'vix'})
    df_vix = df_vix[['date', 'vix']]
    df = df.merge(df_vix, on='date', how='left')
    df['vix'] = df['vix'].ffill().bfill()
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
            (df_returns.index < unique_date[i]) & 
            (df_returns.index >= unique_date[i - 252])
        ]
        filtered_hist = hist_price.iloc[hist_price.isna().sum().min():].dropna(axis=1)
        if len(filtered_hist.columns) < 2:
            turbulence_index.append(0)
            continue
        cov_temp = filtered_hist.cov()
        current_temp = current_price[[x for x in filtered_hist.columns]] - np.mean(filtered_hist, axis=0)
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

if __name__ == "__main__":
    print("Loading raw data...")
    df = pd.read_csv('datasets/dow30_raw.csv')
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
    df.to_csv('datasets/dow30_processed.csv', index=False)
    print(f"\nProcessed data saved: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    
    # Split into train and trade
    train = data_split(df, TRAIN_START, TRAIN_END)
    trade = data_split(df, TRADE_START, TRADE_END)
    train.to_csv('datasets/train_data.csv')
    trade.to_csv('datasets/trade_data.csv')
    print(f"\nTrain: {len(train)} rows ({train.date.min()} to {train.date.max()})")
    print(f"Trade: {len(trade)} rows ({trade.date.min()} to {trade.date.max()})")
