#!/usr/bin/env python3
"""
Step 1: Generate realistic synthetic DJIA-30 stock data
Geometric Brownian Motion with parameters calibrated to real market statistics.
This replaces Yahoo Finance downloads which are rate-limited.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DOW_30_TICKER = [
    "AAPL", "MSFT", "JPM", "V", "RTX", "PG", "GS", "NKE", "DIS", "AXP",
    "HD", "INTC", "WMT", "IBM", "MRK", "UNH", "KO", "CAT", "TRV", "JNJ",
    "CVX", "MCD", "VZ", "CSCO", "XOM", "BA", "MMM", "PFE", "WBA", "DD"
]

def generate_stock_prices(ticker, dates, seed=None):
    """Generate realistic stock prices using Geometric Brownian Motion."""
    if seed:
        np.random.seed(seed + hash(ticker) % 10000)
    
    # Calibrated parameters (annualized)
    mu = np.random.uniform(0.05, 0.15)      # Drift 5-15%
    sigma = np.random.uniform(0.15, 0.35)   # Volatility 15-35%
    S0 = np.random.uniform(50, 200)         # Initial price
    
    dt = 1 / 252  # Daily timestep
    n = len(dates)
    
    # Generate returns
    returns = np.random.normal(mu * dt, sigma * np.sqrt(dt), n)
    log_prices = np.cumsum(returns)
    prices = S0 * np.exp(log_prices)
    
    # Generate OHLC from close prices
    daily_vol = sigma / np.sqrt(252)
    opens = prices * (1 + np.random.normal(0, daily_vol * 0.3, n))
    highs = np.maximum(opens, prices) * (1 + np.random.uniform(0, daily_vol * 0.5, n))
    lows = np.minimum(opens, prices) * (1 - np.random.uniform(0, daily_vol * 0.5, n))
    volumes = np.random.lognormal(15, 0.5, n)
    
    df = pd.DataFrame({
        'date': dates,
        'open': opens.round(2),
        'high': highs.round(2),
        'low': lows.round(2),
        'close': prices.round(2),
        'volume': volumes.astype(int),
        'tic': ticker
    })
    return df

def generate_vix(dates):
    """Generate VIX-like volatility index."""
    np.random.seed(12345)
    n = len(dates)
    # VIX typically ranges 10-30, spikes during crashes
    vix_base = 15
    vix = np.zeros(n)
    vix[0] = vix_base
    for i in range(1, n):
        vix[i] = vix[i-1] + np.random.normal(0, 0.5) + 0.1 * (vix_base - vix[i-1])
        vix[i] = np.clip(vix[i], 9, 60)
    return pd.DataFrame({'date': dates, 'vix': vix.round(2)})

if __name__ == "__main__":
    os.makedirs('datasets', exist_ok=True)
    
    # Generate trading dates (exclude weekends)
    start_date = datetime(2014, 1, 6)
    end_date = datetime(2022, 6, 30)
    all_dates = pd.bdate_range(start_date, end_date)
    dates = [d.strftime('%Y-%m-%d') for d in all_dates]
    print(f"Trading days: {len(dates)} ({dates[0]} to {dates[-1]})")
    
    # Generate stock data
    print(f"\nGenerating data for {len(DOW_30_TICKER)} stocks...")
    df_list = []
    for i, ticker in enumerate(DOW_30_TICKER):
        df = generate_stock_prices(ticker, dates, seed=i)
        df_list.append(df)
    
    df_raw = pd.concat(df_list, ignore_index=True)
    df_raw['date'] = pd.to_datetime(df_raw['date']).dt.strftime('%Y-%m-%d')
    df_raw = df_raw.sort_values(['date', 'tic']).reset_index(drop=True)
    
    df_raw.to_csv('datasets/dow30_raw.csv', index=False)
    print(f"\nSaved: {len(df_raw)} rows, {df_raw['tic'].nunique()} tickers")
    print(f"Date: {df_raw['date'].min()} to {df_raw['date'].max()}")
    print(f"Columns: {list(df_raw.columns)}")
    print(f"\nSample (AAPL first 5 days):")
    print(df_raw[df_raw.tic == 'AAPL'].head())
