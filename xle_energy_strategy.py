import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass
class StrategyConfig:
    symbol: str = "XLE"
    lookback: int = 60
    zscore_window: int = 20
    entry_threshold: float = 1.4
    exit_threshold: float = 0.3
    use_volatility_filter: bool = True
    volatility_window: int = 20
    max_position: float = 1.0


class XLEEnergyStrategy:
    def __init__(self, config: Optional[StrategyConfig] = None):
        self.config = config or StrategyConfig()

    def fetch_data(self, start: str = "2018-01-01", end: Optional[str] = None) -> pd.DataFrame:
        if end is None:
            end = pd.Timestamp.today().strftime("%Y-%m-%d")
        df = yf.download(self.config.symbol, start=start, end=end, auto_adjust=False, progress=False)
        if df.empty:
            raise ValueError(f"No data downloaded for {self.config.symbol}")
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index)
        return df

    def _compute_features(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        close_series = out["Close"]
        if isinstance(close_series, pd.DataFrame):
            close_series = close_series.iloc[:, 0]

        out["log_ret"] = np.log(close_series).diff()
        out["rolling_mean"] = close_series.rolling(self.config.lookback).mean()
        out["rolling_std"] = close_series.rolling(self.config.lookback).std()
        out["zscore"] = (close_series - out["rolling_mean"]) / out["rolling_std"]
        out["momentum"] = close_series.pct_change(20)
        out["volatility"] = close_series.pct_change(1).rolling(self.config.volatility_window).std() * np.sqrt(252)
        out["energy_regime"] = np.where(out["zscore"].rolling(self.config.zscore_window).mean() > 0, 1, -1)
        out["signal"] = 0
        out.loc[out["zscore"] < -self.config.entry_threshold, "signal"] = 1
        out.loc[out["zscore"] > self.config.exit_threshold, "signal"] = -1
        out["signal"] = out["signal"].replace(0, np.nan)
        out["signal"] = out["signal"].ffill().fillna(0)

        if self.config.use_volatility_filter:
            high_vol = out["volatility"] > 0.55
            low_vol_exit = (out["volatility"] < 0.25) & (out["signal"] < 0)
            out.loc[high_vol, "signal"] = 0
            out.loc[low_vol_exit, "signal"] = 0

        out["position"] = out["signal"].shift(1).fillna(0)
        out.loc[out["position"] == 0, "position"] = 0
        out["position"] = np.clip(out["position"], -self.config.max_position, self.config.max_position)
        return out

    def backtest(self, data: pd.DataFrame) -> pd.DataFrame:
        features = self._compute_features(data)
        features["daily_ret"] = features["Close"].pct_change()
        features["strategy_ret"] = features["position"].shift(1) * features["daily_ret"]
        features["cum_return"] = (1 + features["strategy_ret"]).cumprod()
        features["equity"] = features["cum_return"] * 100
        return features

    def summary(self, features: pd.DataFrame) -> dict:
        strategy_ret = features["strategy_ret"].dropna()
        total_return = (1 + strategy_ret).prod() - 1
        annualized = (1 + strategy_ret.mean()) ** 252 - 1
        sharpe = strategy_ret.mean() / strategy_ret.std() * np.sqrt(252) if strategy_ret.std() > 0 else np.nan
        max_drawdown = 1 - (1 + strategy_ret).cumprod().div((1 + strategy_ret).cumprod().cummax()).min()
        return {
            "total_return": total_return,
            "annualized_return": annualized,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "trade_count": int((features["position"] != features["position"].shift(1)).sum()),
        }


def run_demo(output_path: Optional[str] = None) -> None:
    strategy = XLEEnergyStrategy()
    data = strategy.fetch_data(start="2018-01-01")
    features = strategy.backtest(data)
    summary = strategy.summary(features)

    print("XLE strategy summary")
    print("=" * 28)
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    if output_path:
        features.to_csv(output_path)
        print(f"Saved detailed backtest to {output_path}")


if __name__ == "__main__":
    run_demo("Code/xle_backtest.csv")
