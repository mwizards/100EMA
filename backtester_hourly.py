#!/usr/bin/env python3
"""
100/400 EMA Dual-Anchor Strategy Backtester - HOURLY BARS
Uses Tiingo IEX hourly data (~10 months max history)
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Dict, List, Tuple
import json

from config import TICKERS, EMA_PERIOD, SLOW_EMA_PERIOD, PROXIMITY_PCT
from data_fetcher import fetch_all_tickers
from metrics import Trade, PerformanceMetrics, calculate_all_metrics


@dataclass
class BacktestConfig:
    """Backtest configuration"""
    initial_capital: float = 100_000
    fast_ema: int = EMA_PERIOD  # 100
    slow_ema: int = SLOW_EMA_PERIOD  # 400
    proximity_pct: float = PROXIMITY_PCT
    slippage_bps: float = 5
    strategy: str = "B"
    max_adds: int = 3
    trend_lookback: int = 5


@dataclass
class Position:
    """Active position"""
    ticker: str
    entry_date: datetime
    entry_price: float
    shares: float
    add_count: int = 0


class HourlyBacktester:
    """
    Hourly EMA Backtester - Long Only

    EXECUTION: Signal at bar N close -> Execute at bar N+1 open
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.cash = config.initial_capital
        self.pending_entries: Dict[str, bool] = {}
        self.pending_exits: set = set()

    def _apply_slippage(self, price: float, is_buy: bool) -> float:
        mult = 1 + (self.config.slippage_bps / 10000)
        return price * mult if is_buy else price / mult

    def _get_position_size(self, price: float) -> float:
        max_positions = len(TICKERS)
        target_value = self.config.initial_capital / max_positions
        available = min(target_value, self.cash)
        return available / price if price > 0 else 0

    def _enter_long(self, ticker: str, date: datetime, price: float, is_add: bool = False):
        exec_price = self._apply_slippage(price, is_buy=True)

        if is_add and ticker in self.positions:
            pos = self.positions[ticker]
            if pos.add_count >= self.config.max_adds:
                return

            add_shares = self._get_position_size(exec_price) * 0.5
            if add_shares <= 0:
                return

            add_value = add_shares * exec_price
            if add_value > self.cash:
                return

            self.cash -= add_value
            total_shares = pos.shares + add_shares
            total_cost = (pos.shares * pos.entry_price) + (add_shares * exec_price)
            pos.entry_price = total_cost / total_shares
            pos.shares = total_shares
            pos.add_count += 1
        else:
            shares = self._get_position_size(exec_price)
            if shares <= 0:
                return

            entry_value = shares * exec_price
            if entry_value > self.cash:
                return

            self.cash -= entry_value
            self.positions[ticker] = Position(
                ticker=ticker,
                entry_date=date,
                entry_price=exec_price,
                shares=shares
            )

    def _exit_long(self, ticker: str, date: datetime, price: float, bar_idx: int):
        if ticker not in self.positions:
            return

        pos = self.positions.pop(ticker)
        exec_price = self._apply_slippage(price, is_buy=False)

        pnl = (exec_price - pos.entry_price) * pos.shares
        pnl_pct = (exec_price - pos.entry_price) / pos.entry_price

        exit_value = pos.shares * exec_price
        self.cash += exit_value

        self.trades.append(Trade(
            ticker=ticker,
            direction="LONG",
            entry_date=pos.entry_date,
            entry_price=pos.entry_price,
            exit_date=date,
            exit_price=exec_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            bars_held=bar_idx
        ))

    def _portfolio_value(self, prices: Dict[str, float]) -> float:
        position_value = sum(
            pos.shares * prices.get(ticker, pos.entry_price)
            for ticker, pos in self.positions.items()
        )
        return self.cash + position_value

    def run(self, data: Dict[str, pd.DataFrame]) -> Tuple[PerformanceMetrics, pd.DataFrame]:
        """Run backtest on hourly data"""
        print("\n" + "=" * 70)
        print(f"  HOURLY EMA BACKTEST - VARIANT {self.config.strategy} (LONG ONLY)")
        print("=" * 70)
        print(f"  Fast EMA: {self.config.fast_ema} | Slow EMA: {self.config.slow_ema}")
        print(f"  Capital: ${self.config.initial_capital:,.0f}")
        print("=" * 70)

        # Prepare data with EMAs
        prepared = {}
        for ticker, df in data.items():
            df = df.copy()
            df["ema_fast"] = df["close"].ewm(span=self.config.fast_ema, adjust=False).mean()
            df["ema_slow"] = df["close"].ewm(span=self.config.slow_ema, adjust=False).mean()
            prepared[ticker] = df

        # Get aligned timestamps
        all_times = set()
        for df in prepared.values():
            all_times.update(df["date"].tolist())
        all_times = sorted(all_times)

        # Need enough bars for slow EMA warmup
        warmup = self.config.slow_ema + 10

        print(f"\nSimulating {len(all_times)} hourly bars (warmup: {warmup})...\n")

        for bar_num, timestamp in enumerate(all_times):
            current_prices = {}

            # PHASE 1: Execute pending signals at OPEN
            for ticker, df in prepared.items():
                mask = df["date"] == timestamp
                if not mask.any():
                    continue

                idx = df[mask].index[0]
                if idx < warmup:
                    continue

                open_price = df.loc[idx, "open"]

                if ticker in self.pending_exits:
                    self._exit_long(ticker, timestamp, open_price, bar_num)
                    self.pending_exits.discard(ticker)

                if ticker in self.pending_entries:
                    is_add = self.pending_entries.pop(ticker)
                    self._enter_long(ticker, timestamp, open_price, is_add=is_add)

            # PHASE 2: Generate signals at CLOSE
            for ticker, df in prepared.items():
                mask = df["date"] == timestamp
                if not mask.any():
                    continue

                idx = df[mask].index[0]
                if idx < warmup:
                    continue

                close = df.loc[idx, "close"]
                ema_fast = df.loc[idx, "ema_fast"]
                ema_slow = df.loc[idx, "ema_slow"]
                current_prices[ticker] = close

                prev_ema_fast = df.loc[idx - 1, "ema_fast"] if idx > 0 else ema_fast
                prev_ema_slow = df.loc[idx - 1, "ema_slow"] if idx > 0 else ema_slow

                bull_regime = ema_fast > ema_slow
                was_bull = prev_ema_fast > prev_ema_slow

                crossed_up = bull_regime and not was_bull
                crossed_down = not bull_regime and was_bull

                near_fast_ema = abs(close - ema_fast) / ema_fast <= self.config.proximity_pct

                # Strategy logic
                if self.config.strategy == "B":
                    if ticker not in self.positions and ticker not in self.pending_entries:
                        if crossed_up:
                            self.pending_entries[ticker] = False
                    elif ticker in self.positions and ticker not in self.pending_exits:
                        if crossed_down:
                            self.pending_exits.add(ticker)
                        elif bull_regime and near_fast_ema:
                            self.pending_entries[ticker] = True

                elif self.config.strategy == "A":
                    if ticker not in self.positions and ticker not in self.pending_entries:
                        if bull_regime and near_fast_ema:
                            self.pending_entries[ticker] = False
                    elif ticker in self.positions and ticker not in self.pending_exits:
                        if crossed_down:
                            self.pending_exits.add(ticker)

            # Record equity
            if current_prices:
                portfolio_val = self._portfolio_value(current_prices)
                self.equity_curve.append((timestamp, portfolio_val))

            if bar_num % 500 == 0:
                pv = self._portfolio_value(current_prices) if current_prices else self.cash
                print(f"  Bar {bar_num}: {timestamp} | ${pv:,.0f} | Pos: {len(self.positions)}")

        # Close remaining positions
        for ticker in list(self.positions.keys()):
            df = prepared[ticker]
            self._exit_long(ticker, df["date"].iloc[-1], df["close"].iloc[-1], len(all_times))

        # Build results
        equity_df = pd.DataFrame(self.equity_curve, columns=["date", "equity"]).set_index("date")

        # Need position series for metrics
        position_counts = [(t, len(self.positions)) for t, _ in self.equity_curve]
        position_df = pd.DataFrame(position_counts, columns=["date", "positions"]).set_index("date")

        metrics = calculate_all_metrics(
            equity_curve=equity_df["equity"],
            trades=self.trades,
            initial_capital=self.config.initial_capital,
            position_series=position_df["positions"]
        )

        return metrics, equity_df


def print_results(metrics: PerformanceMetrics, trades: List[Trade], variant: str):
    print("\n" + "=" * 70)
    print(f"  BACKTEST RESULTS - VARIANT {variant} (HOURLY)")
    print("=" * 70)

    print(f"\n{'RETURNS':-^40}")
    print(f"  Total Return:      {metrics.total_return * 100:>10.2f}%")
    print(f"  CAGR:              {metrics.cagr * 100:>10.2f}%")

    print(f"\n{'RISK-ADJUSTED':-^40}")
    print(f"  Sharpe Ratio:      {metrics.sharpe_ratio:>10.2f}")
    print(f"  Sortino Ratio:     {metrics.sortino_ratio:>10.2f}")
    print(f"  Calmar Ratio:      {metrics.calmar_ratio:>10.2f}")

    print(f"\n{'DRAWDOWN':-^40}")
    print(f"  Max Drawdown:      {metrics.max_drawdown * 100:>10.2f}%")

    print(f"\n{'TRADE STATISTICS':-^40}")
    print(f"  Total Trades:      {metrics.total_trades:>10}")
    print(f"  Win Rate:          {metrics.win_rate * 100:>10.2f}%")
    print(f"  Profit Factor:     {metrics.profit_factor:>10.2f}")
    print(f"  Avg Win:           ${metrics.avg_win:>10,.2f}")
    print(f"  Avg Loss:          ${metrics.avg_loss:>10,.2f}")
    print(f"  Avg Trade:         ${metrics.avg_trade:>10,.2f}")

    print(f"\n{'EXPOSURE':-^40}")
    print(f"  Time in Market:    {metrics.exposure_pct * 100:>10.2f}%")

    print("\n" + "=" * 70)

    if trades:
        print("\nTOP 5 TRADES:")
        for t in sorted(trades, key=lambda x: x.pnl, reverse=True)[:5]:
            print(f"  {t.ticker:6} ${t.pnl:>10,.2f} ({t.pnl_pct*100:>+6.2f}%)")


def run_hourly_backtest(days_back: int = 300, variant: str = "B"):
    """Run backtest with hourly data"""

    # Fetch hourly data (max ~10 months from Tiingo IEX)
    data = fetch_all_tickers(TICKERS, days_back=days_back)

    if not data:
        print("ERROR: No data!")
        return None

    # Check how many bars we have
    sample_ticker = list(data.keys())[0]
    sample_bars = len(data[sample_ticker])
    print(f"\nData range: ~{sample_bars} hourly bars per ticker")

    if sample_bars < 450:
        print(f"WARNING: Only {sample_bars} bars. Need 410+ for 400 EMA warmup.")
        print("Results may be limited.\n")

    config = BacktestConfig(strategy=variant)
    bt = HourlyBacktester(config)
    metrics, equity_df = bt.run(data)

    print_results(metrics, bt.trades, variant)

    return metrics, equity_df, bt.trades


if __name__ == "__main__":
    # Fetch max available hourly data
    run_hourly_backtest(days_back=365, variant="B")
