#!/usr/bin/env python3
"""
Step 3: Train DRL Agents (PPO, DDPG, TD3, A2C, SAC)
Reproduction of FinRL paper (arXiv:2011.09607)
"""
import os
import sys
import pandas as pd
import numpy as np
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

# Add path to our custom env
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from env_stocktrading import StockTradingEnv

# Configuration
INDICATORS = ["macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"]
TRAINED_MODEL_DIR = "trained_models"
os.makedirs(TRAINED_MODEL_DIR, exist_ok=True)

# Algorithm hyperparameters (from config.py)
PPO_PARAMS = {"n_steps": 2048, "ent_coef": 0.01, "learning_rate": 0.00025, "batch_size": 64}
DDPG_PARAMS = {"batch_size": 128, "buffer_size": 10000, "learning_rate": 0.001}
TD3_PARAMS = {"batch_size": 100, "buffer_size": 100000, "learning_rate": 0.001}
A2C_PARAMS = {"n_steps": 5, "ent_coef": 0.01, "learning_rate": 0.0007}
SAC_PARAMS = {"batch_size": 64, "buffer_size": 100000, "learning_rate": 0.0001, "learning_starts": 100, "ent_coef": "auto_0.1"}

def create_env(df, stock_dim, initial_amount=1000000):
    """Create StockTradingEnv with proper parameters."""
    state_space = 1 + 2 * stock_dim + len(INDICATORS) * stock_dim + 2  # +2 for vix and turbulence
    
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
    
    env = StockTradingEnv(df=df, **env_kwargs)
    return env, env_kwargs

def train_agent(algo_name, env, total_timesteps=50000, seed=42):
    """Train a single DRL agent."""
    print(f"\n{'='*50}")
    print(f"Training {algo_name.upper()} - {total_timesteps} timesteps")
    print(f"{'='*50}")
    
    n_actions = env.action_space.shape[-1]
    
    if algo_name == "ppo":
        model = PPO("MlpPolicy", env, verbose=0, seed=seed, **PPO_PARAMS)
    elif algo_name == "ddpg":
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        model = DDPG("MlpPolicy", env, verbose=0, seed=seed, action_noise=action_noise, **DDPG_PARAMS)
    elif algo_name == "td3":
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        model = TD3("MlpPolicy", env, verbose=0, seed=seed, action_noise=action_noise, **TD3_PARAMS)
    elif algo_name == "a2c":
        model = A2C("MlpPolicy", env, verbose=0, seed=seed, **A2C_PARAMS)
    elif algo_name == "sac":
        model = SAC("MlpPolicy", env, verbose=0, seed=seed, **SAC_PARAMS)
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")
    
    model.learn(total_timesteps=total_timesteps)
    
    save_path = os.path.join(TRAINED_MODEL_DIR, f"agent_{algo_name}")
    model.save(save_path)
    print(f"Saved to {save_path}")
    
    return model

if __name__ == "__main__":
    # Load datasets
    print("Loading training data...")
    train = pd.read_csv('datasets/train_data.csv', index_col=0)
    train.index.names = [""]

    # Validation set is available at datasets/val_data.csv for hyper-parameter tuning
    # if needed; here we train on the full training set.
    if os.path.exists('datasets/val_data.csv'):
        val = pd.read_csv('datasets/val_data.csv', index_col=0)
        val.index.names = [""]
        print(f"Validation set: {len(val)} rows ({val.date.nunique()} days)")

    stock_dim = len(train.tic.unique())
    print(f"Stocks: {stock_dim}, Tickers: {train.tic.unique().tolist()}")

    # Create environment
    env_train, env_kwargs = create_env(train, stock_dim)
    env_train_sb, _ = env_train.get_sb_env()

    print(f"State space: {env_kwargs['state_space']}")
    print(f"Action space: {env_kwargs['action_space']}")

    # Train all agents
    algorithms = ["ppo", "ddpg", "td3", "a2c", "sac"]
    timesteps = {"ppo": 50000, "ddpg": 50000, "td3": 50000, "a2c": 50000, "sac": 50000}

    for algo in algorithms:
        try:
            model = train_agent(algo, env_train_sb, total_timesteps=timesteps[algo], seed=42)
            print(f"  {algo.upper()} training complete!")
        except Exception as e:
            print(f"  {algo.upper()} FAILED: {e}")

    # Save env kwargs for backtest
    import json
    with open(f'{TRAINED_MODEL_DIR}/env_kwargs.json', 'w') as f:
        # Convert numpy types to Python types for JSON
        json_kwargs = {k: (int(v) if isinstance(v, (np.integer, np.int64)) else
                          float(v) if isinstance(v, (np.floating, np.float64)) else
                          v.tolist() if isinstance(v, np.ndarray) else v)
                      for k, v in env_kwargs.items()}
        json.dump(json_kwargs, f, indent=2)

    print("\n=== All training complete! ===")
