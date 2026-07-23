import os
import pandas as pd
import matplotlib.pyplot as plt

from xle_energy_strategy import XLEEnergyStrategy


def plot_strategy(output_path: str = "Code/xle_strategy_plot.png") -> None:
    strategy = XLEEnergyStrategy()
    data = strategy.fetch_data(start="2018-01-01")
    features = strategy.backtest(data)
    features = features.dropna(subset=["strategy_ret"])

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(features.index, features["Close"], label="XLE Close", color="tab:blue", linewidth=1.2)
    ax2 = ax.twinx()
    ax2.plot(features.index, features["equity"], label="Strategy Equity", color="tab:orange", linewidth=1.2)
    ax.set_title("XLE price and strategy equity")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax2.set_ylabel("Equity")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved chart to {output_path}")


if __name__ == "__main__":
    plot_strategy()
