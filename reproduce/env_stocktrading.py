#!/usr/bin/env python3
"""
Stock Trading Environment for FinRL Reproduction
Compatible with Gymnasium API (stable-baselines3)
"""
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv


class StockTradingEnv(gym.Env):
    """
    Stock trading environment for DRL training.
    State: [cash_balance, stock_prices, stock_holdings, technical_indicators, vix, turbulence]
    Action: continuous vector of portfolio weights (-1 to 1 per stock)
    Reward: change in portfolio value
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df,
        stock_dim,
        hmax,
        initial_amount,
        num_stock_shares,
        buy_cost_pct,
        sell_cost_pct,
        reward_scaling,
        state_space,
        action_space,
        tech_indicator_list,
        turbulence_threshold=None,
        risk_indicator_col="turbulence",
        day=0,
        initial=True,
        previous_state=None,
        model_name="",
        mode="",
        iteration="",
    ):
        self.day = day
        self.df = df
        self.stock_dim = stock_dim
        self.hmax = hmax
        self.num_stock_shares = num_stock_shares
        self.initial_amount = initial_amount
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.reward_scaling = reward_scaling
        self.state_space = state_space
        self.tech_indicator_list = tech_indicator_list
        self.turbulence_threshold = turbulence_threshold
        self.risk_indicator_col = risk_indicator_col
        self.initial = initial
        self.previous_state = previous_state or []
        self.model_name = model_name
        self.mode = mode
        self.iteration = iteration

        # Action space: continuous [-1, 1] for each stock
        self.action_space = spaces.Box(low=-1, high=1, shape=(action_space,))
        # Observation space
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_space,))

        self.data = self.df.loc[self.day, :]
        self.terminal = False
        self.state = self._initiate_state()
        self.reward = 0
        self.turbulence = 0
        self.cost = 0
        self.trades = 0
        self.asset_memory = [self._get_total_asset()]
        self.rewards_memory = []
        self.actions_memory = []
        self.date_memory = [self._get_date()]
        self.episode = 0
        self._seed()

    def _seed(self, seed=None):
        self.np_random = np.random.default_rng(seed)
        return [seed]

    def _get_total_asset(self):
        return self.state[0] + sum(
            np.array(self.state[1:self.stock_dim + 1]) *
            np.array(self.state[self.stock_dim + 1:2 * self.stock_dim + 1])
        )

    def _get_date(self):
        if len(self.df.tic.unique()) > 1:
            return self.data.date.unique()[0] if hasattr(self.data.date, 'unique') else self.data.date
        return self.data.date

    def _initiate_state(self):
        if self.initial:
            if len(self.df.tic.unique()) > 1:
                state = (
                    [self.initial_amount]
                    + self.data.close.values.tolist()
                    + self.num_stock_shares
                    + sum((self.data[tech].values.tolist() for tech in self.tech_indicator_list), [])
                    + [self.data.vix.values[0] if hasattr(self.data.vix, 'values') else self.data.vix]
                    + [self.data.turbulence.values[0] if hasattr(self.data.turbulence, 'values') else self.data.turbulence]
                )
            else:
                state = (
                    [self.initial_amount]
                    + [self.data.close]
                    + [0] * self.stock_dim
                    + sum(([self.data[tech]] for tech in self.tech_indicator_list), [])
                    + [self.data.vix]
                    + [self.data.turbulence]
                )
        else:
            if len(self.df.tic.unique()) > 1:
                state = (
                    [self.previous_state[0]]
                    + self.data.close.values.tolist()
                    + self.previous_state[self.stock_dim + 1:2 * self.stock_dim + 1]
                    + sum((self.data[tech].values.tolist() for tech in self.tech_indicator_list), [])
                    + [self.data.vix.values[0] if hasattr(self.data.vix, 'values') else self.data.vix]
                    + [self.data.turbulence.values[0] if hasattr(self.data.turbulence, 'values') else self.data.turbulence]
                )
            else:
                state = (
                    [self.previous_state[0]]
                    + [self.data.close]
                    + self.previous_state[self.stock_dim + 1:2 * self.stock_dim + 1]
                    + sum(([self.data[tech]] for tech in self.tech_indicator_list), [])
                    + [self.data.vix]
                    + [self.data.turbulence]
                )
        return state

    def _update_state(self):
        if len(self.df.tic.unique()) > 1:
            state = (
                [self.state[0]]
                + self.data.close.values.tolist()
                + list(self.state[self.stock_dim + 1:2 * self.stock_dim + 1])
                + sum((self.data[tech].values.tolist() for tech in self.tech_indicator_list), [])
                + [self.data.vix.values[0] if hasattr(self.data.vix, 'values') else self.data.vix]
                + [self.data.turbulence.values[0] if hasattr(self.data.turbulence, 'values') else self.data.turbulence]
            )
        else:
            state = (
                [self.state[0]]
                + [self.data.close]
                + list(self.state[self.stock_dim + 1:2 * self.stock_dim + 1])
                + sum(([self.data[tech]] for tech in self.tech_indicator_list), [])
                + [self.data.vix]
                + [self.data.turbulence]
            )
        return state

    def _sell_stock(self, index, action):
        if self.state[index + self.stock_dim + 1] > 0:
            sell_num_shares = min(abs(action), self.state[index + self.stock_dim + 1])
            sell_amount = self.state[index + 1] * sell_num_shares * (1 - self.sell_cost_pct[index])
            self.state[0] += sell_amount
            self.state[index + self.stock_dim + 1] -= sell_num_shares
            self.cost += self.state[index + 1] * sell_num_shares * self.sell_cost_pct[index]
            self.trades += 1
            return sell_num_shares
        return 0

    def _buy_stock(self, index, action):
        available_amount = self.state[0] // (self.state[index + 1] * (1 + self.buy_cost_pct[index]))
        buy_num_shares = min(available_amount, action)
        buy_amount = self.state[index + 1] * buy_num_shares * (1 + self.buy_cost_pct[index])
        self.state[0] -= buy_amount
        self.state[index + self.stock_dim + 1] += buy_num_shares
        self.cost += self.state[index + 1] * buy_num_shares * self.buy_cost_pct[index]
        self.trades += 1
        return buy_num_shares

    def step(self, actions):
        self.terminal = self.day >= len(self.df.index.unique()) - 1
        
        if self.terminal:
            end_total_asset = self._get_total_asset()
            df_total_value = pd.DataFrame(self.asset_memory, columns=["account_value"])
            df_total_value["daily_return"] = df_total_value["account_value"].pct_change(1)
            
            sharpe = 0
            if df_total_value["daily_return"].std() != 0:
                sharpe = (252 ** 0.5) * df_total_value["daily_return"].mean() / df_total_value["daily_return"].std()
            
            print(f"\n=== Episode {self.episode} Summary ===")
            print(f"Initial: ${self.asset_memory[0]:,.2f}")
            print(f"Final:   ${end_total_asset:,.2f}")
            print(f"Return:  {(end_total_asset/self.asset_memory[0]-1)*100:.2f}%")
            print(f"Sharpe:  {sharpe:.3f}")
            print(f"Trades:  {self.trades}")
            
            return self.state, self.reward, True, False, {
                "final_value": end_total_asset,
                "sharpe": sharpe,
                "total_trades": self.trades
            }
        
        # Scale actions and convert to integers
        actions = actions * self.hmax
        actions = actions.astype(int)
        
        # Turbulence-based risk control: liquidate if threshold exceeded
        if self.turbulence_threshold is not None:
            if self.turbulence >= self.turbulence_threshold:
                actions = np.array([-self.hmax] * self.stock_dim)
        
        begin_total_asset = self._get_total_asset()
        
        # Execute sells first, then buys
        argsort_actions = np.argsort(actions)
        sell_index = argsort_actions[:np.where(actions < 0)[0].shape[0]]
        buy_index = argsort_actions[::-1][:np.where(actions > 0)[0].shape[0]]
        
        for index in sell_index:
            actions[index] = self._sell_stock(index, abs(actions[index])) * (-1)
        
        for index in buy_index:
            actions[index] = self._buy_stock(index, actions[index])
        
        self.actions_memory.append(actions.copy())
        
        # Advance to next day
        self.day += 1
        self.data = self.df.loc[self.day, :]
        
        # Update turbulence
        if self.turbulence_threshold is not None:
            if len(self.df.tic.unique()) == 1:
                self.turbulence = self.data[self.risk_indicator_col]
            elif len(self.df.tic.unique()) > 1:
                self.turbulence = self.data[self.risk_indicator_col].values[0] if hasattr(self.data[self.risk_indicator_col], 'values') else self.data[self.risk_indicator_col]
        
        self.state = self._update_state()
        end_total_asset = self._get_total_asset()
        self.asset_memory.append(end_total_asset)
        self.date_memory.append(self._get_date())
        
        self.reward = end_total_asset - begin_total_asset
        self.rewards_memory.append(self.reward)
        self.reward = self.reward * self.reward_scaling
        
        return self.state, self.reward, False, False, {}

    def reset(self, seed=None, options=None):
        self.day = 0
        self.data = self.df.loc[self.day, :]
        self.state = self._initiate_state()
        
        if self.initial:
            self.asset_memory = [self._get_total_asset()]
        else:
            previous_total = self.previous_state[0] + sum(
                np.array(self.state[1:self.stock_dim + 1]) *
                np.array(self.previous_state[self.stock_dim + 1:2 * self.stock_dim + 1])
            )
            self.asset_memory = [previous_total]
        
        self.turbulence = 0
        self.cost = 0
        self.trades = 0
        self.terminal = False
        self.rewards_memory = []
        self.actions_memory = []
        self.date_memory = [self._get_date()]
        self.episode += 1
        
        return self.state, {}

    def save_asset_memory(self):
        return pd.DataFrame({"date": self.date_memory, "account_value": self.asset_memory})

    def save_action_memory(self):
        if len(self.df.tic.unique()) > 1:
            actions_df = pd.DataFrame(self.actions_memory)
            actions_df.columns = self.data.tic.values
            actions_df.index = pd.Series(self.date_memory[:-1])
        else:
            actions_df = pd.DataFrame({"date": self.date_memory[:-1], "actions": self.actions_memory})
        return actions_df

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs
