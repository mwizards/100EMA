#!/usr/bin/env python3
"""
100/400 EMA Dual-Anchor Strategy Backtester
Long-only trend-following with higher timeframe filter.

Two strategy variants:
- Variant A: Enter on bounce to 100 EMA when 100 > 400 (bull regime)
- Variant B: Enter on 100/400 crossover, add on pullbacks to 100 EMA
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json

from config import TICKERS, TIINGO_API_KEY, EMA_PERIOD, SLOW_EMA_PERIOD, PROXIMITY_PCT
from metrics import Trade, PerformanceMetrics, calculate_all_metrics
from backtester import DataFetcher


@dataclass
class BacktestConfig:
    """Backtest configuration"""
    start_date: datetime
    end_date: datetime
    initial_capital: float = 100_000
    fast_ema: int = 100
    slow_ema: int = 400
    proximity_pct: float = 0.005  # 0.5% for bounce detection
    slippage_bps: float = 5
    strategy: str = "A"  # "A" = anchor filter, "B" = crossover + adds, "C" = tighter exit
    max_adds: int = 3  # Max pyramid adds for variant B/C
    trend_lookback: int = 5  # Bars to check for EMA trend direction


@dataclass
class Position:
    """Active position"""
    ticker: str
    entry_date: datetime
    entry_price: float
    shares: float
    add_count: int = 0  # For pyramiding


class DualEMABacktester:
    """
    Dual EMA Backtester - Long Only

    EXECUTION: Signal on bar N close -> Execute at bar N+1 open

    Variant A (Anchor Filter):
    - Bull regime: 100 EMA > 400 EMA
    - Entry: Price pulls back to within 0.5% of 100 EMA in bull regime
    - Exit: 100 EMA crosses below 400 EMA (regime change)

    Variant B (Crossover + Adds):
    - Entry: 100 EMA crosses above 400 EMA
    - Add: Price pulls back to 100 EMA while still in bull regime
    - Exit: 100 EMA crosses below 400 EMA
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.position_counts: List[Tuple[datetime, int]] = []
        self.cash = config.initial_capital
        # Pending signals for next-bar execution
        self.pending_entries: Dict[str, bool] = {}  # ticker -> is_add
        self.pending_exits: set = set()  # tickers to exit

    def _apply_slippage(self, price: float, is_buy: bool) -> float:
        """Apply slippage"""
        mult = 1 + (self.config.slippage_bps / 10000)
        return price * mult if is_buy else price / mult

    def _get_position_size(self, price: float) -> float:
        """Equal weight position sizing"""
        max_positions = len(TICKERS)
        target_value = self.config.initial_capital / max_positions
        available = min(target_value, self.cash)
        return available / price if price > 0 else 0

    def _enter_long(self, ticker: str, date: datetime, price: float, is_add: bool = False):
        """Enter or add to long position"""
        exec_price = self._apply_slippage(price, is_buy=True)

        if is_add and ticker in self.positions:
            # Adding to existing position
            pos = self.positions[ticker]
            if pos.add_count >= self.config.max_adds:
                return  # Max adds reached

            add_shares = self._get_position_size(exec_price) * 0.5  # Smaller add size
            if add_shares <= 0:
                return

            add_value = add_shares * exec_price
            if add_value > self.cash:
                return

            self.cash -= add_value
            # Update position with average price
            total_shares = pos.shares + add_shares
            total_cost = (pos.shares * pos.entry_price) + (add_shares * exec_price)
            pos.entry_price = total_cost / total_shares
            pos.shares = total_shares
            pos.add_count += 1

        else:
            # New position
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
        """Exit long position"""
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
        """Calculate total portfolio value"""
        position_value = sum(
            pos.shares * prices.get(ticker, pos.entry_price)
            for ticker, pos in self.positions.items()
        )
        return self.cash + position_value

    def run(self, data: Dict[str, pd.DataFrame]) -> Tuple[PerformanceMetrics, pd.DataFrame]:
        """Run backtest"""
        print("\n" + "=" * 70)
        print(f"  DUAL EMA BACKTEST - VARIANT {self.config.strategy} (LONG ONLY)")
        print("=" * 70)
        print(f"  Fast EMA: {self.config.fast_ema} | Slow EMA: {self.config.slow_ema}")
        print(f"  Period: {self.config.start_date.date()} to {self.config.end_date.date()}")
        print(f"  Capital: ${self.config.initial_capital:,.0f}")
        print("=" * 70)

        # Prepare data with EMAs
        prepared = {}
        for ticker, df in data.items():
            df = df.copy()
            df["ema_fast"] = df["close"].ewm(span=self.config.fast_ema, adjust=False).mean()
            df["ema_slow"] = df["close"].ewm(span=self.config.slow_ema, adjust=False).mean()
            prepared[ticker] = df

        # Get aligned dates
        all_dates = set()
        for df in prepared.values():
            all_dates.update(df["date"].tolist())
        all_dates = sorted([d for d in all_dates
                           if self.config.start_date <= d <= self.config.end_date])

        # Need 400+ bars for slow EMA warmup
        warmup = self.config.slow_ema + 10

        print(f"\nSimulating {len(all_dates)} days (warmup: {warmup} bars)...\n")

        for bar_num, date in enumerate(all_dates):
            current_prices = {}
            current_opens = {}

            # ==================== PHASE 1: EXECUTE PENDING SIGNALS AT OPEN ====================
            for ticker, df in prepared.items():
                mask = df["date"] == date
                if not mask.any():
                    continue

                idx = df[mask].index[0]
                if idx < warmup:
                    continue

                open_price = df.loc[idx, "open"]
                current_opens[ticker] = open_price

                # Execute pending exits first
                if ticker in self.pending_exits:
                    self._exit_long(ticker, date, open_price, bar_num)
                    self.pending_exits.discard(ticker)

                # Execute pending entries
                if ticker in self.pending_entries:
                    is_add = self.pending_entries.pop(ticker)
                    self._enter_long(ticker, date, open_price, is_add=is_add)

            # ==================== PHASE 2: GENERATE SIGNALS AT CLOSE ====================
            for ticker, df in prepared.items():
                mask = df["date"] == date
                if not mask.any():
                    continue

                idx = df[mask].index[0]
                if idx < warmup:
                    continue

                close = df.loc[idx, "close"]
                ema_fast = df.loc[idx, "ema_fast"]
                ema_slow = df.loc[idx, "ema_slow"]
                current_prices[ticker] = close

                # Previous bar for crossover detection
                prev_ema_fast = df.loc[idx - 1, "ema_fast"] if idx > 0 else ema_fast
                prev_ema_slow = df.loc[idx - 1, "ema_slow"] if idx > 0 else ema_slow

                # Regime detection
                bull_regime = ema_fast > ema_slow
                was_bull = prev_ema_fast > prev_ema_slow

                # Crossover detection
                crossed_up = bull_regime and not was_bull
                crossed_down = not bull_regime and was_bull

                # Bounce detection
                near_fast_ema = abs(close - ema_fast) / ema_fast <= self.config.proximity_pct

                # ==================== STRATEGY LOGIC (queue signals) ====================

                if self.config.strategy == "A":
                    # VARIANT A: Anchor Filter
                    if ticker not in self.positions and ticker not in self.pending_entries:
                        if bull_regime and near_fast_ema:
                            self.pending_entries[ticker] = False  # New entry
                    elif ticker in self.positions and ticker not in self.pending_exits:
                        if crossed_down:
                            self.pending_exits.add(ticker)

                elif self.config.strategy == "B":
                    # VARIANT B: Crossover + Adds
                    if ticker not in self.positions and ticker not in self.pending_entries:
                        if crossed_up:
                            self.pending_entries[ticker] = False  # New entry
                    elif ticker in self.positions and ticker not in self.pending_exits:
                        if crossed_down:
                            self.pending_exits.add(ticker)
                        elif bull_regime and near_fast_ema:
                            self.pending_entries[ticker] = True  # Add

                elif self.config.strategy == "C":
                    # VARIANT C: Crossover + Adds with TIGHTER EXIT
                    lookback = self.config.trend_lookback
                    ema_fast_prev = df.loc[idx - lookback, "ema_fast"] if idx >= lookback else ema_fast
                    ema_slow_prev = df.loc[idx - lookback, "ema_slow"] if idx >= lookback else ema_slow

                    ema_slow_uptrend = ema_slow > ema_slow_prev
                    ema_fast_downtrend = ema_fast < ema_fast_prev
                    below_fast_ema = close < ema_fast
                    strict_bull = bull_regime and ema_slow_uptrend

                    if ticker not in self.positions and ticker not in self.pending_entries:
                        if crossed_up and ema_slow_uptrend:
                            self.pending_entries[ticker] = False
                        elif strict_bull and near_fast_ema:
                            self.pending_entries[ticker] = False
                    elif ticker in self.positions and ticker not in self.pending_exits:
                        if ema_fast_downtrend and below_fast_ema:
                            self.pending_exits.add(ticker)
                        elif strict_bull and near_fast_ema:
                            self.pending_entries[ticker] = True

            # Record equity
            portfolio_val = self._portfolio_value(current_prices)
            self.equity_curve.append((date, portfolio_val))
            self.position_counts.append((date, len(self.positions)))

            if bar_num % 100 == 0:
                print(f"  Day {bar_num}: {date.date()} | ${portfolio_val:,.0f} | Pos: {len(self.positions)}")

        # Close remaining positions
        for ticker in list(self.positions.keys()):
            df = prepared[ticker]
            self._exit_long(ticker, df["date"].iloc[-1], df["close"].iloc[-1], len(all_dates))

        # Build results
        equity_df = pd.DataFrame(self.equity_curve, columns=["date", "equity"]).set_index("date")
        position_df = pd.DataFrame(self.position_counts, columns=["date", "positions"]).set_index("date")

        metrics = calculate_all_metrics(
            equity_curve=equity_df["equity"],
            trades=self.trades,
            initial_capital=self.config.initial_capital,
            position_series=position_df["positions"]
        )

        return metrics, equity_df


def print_results(metrics: PerformanceMetrics, trades: List[Trade], variant: str):
    """Print results"""
    print("\n" + "=" * 70)
    print(f"  BACKTEST RESULTS - VARIANT {variant}")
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
    print(f"  Avg Drawdown:      {metrics.avg_drawdown * 100:>10.2f}%")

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


def save_results(metrics: PerformanceMetrics, equity_df: pd.DataFrame, trades: List[Trade], variant: str):
    """Save results"""
    out_dir = "backtest_results"
    os.makedirs(out_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M")

    equity_df.to_csv(f"{out_dir}/equity_v2_{variant}_{ts}.csv")
    pd.DataFrame([{
        "ticker": t.ticker, "entry": t.entry_date, "exit": t.exit_date,
        "pnl": t.pnl, "pnl_pct": t.pnl_pct
    } for t in trades]).to_csv(f"{out_dir}/trades_v2_{variant}_{ts}.csv", index=False)

    with open(f"{out_dir}/summary_v2_{variant}_{ts}.json", "w") as f:
        json.dump({
            "variant": variant,
            "total_return": metrics.total_return,
            "cagr": metrics.cagr,
            "sharpe": metrics.sharpe_ratio,
            "calmar": metrics.calmar_ratio,
            "max_dd": metrics.max_drawdown,
            "win_rate": metrics.win_rate,
            "profit_factor": metrics.profit_factor,
            "trades": metrics.total_trades
        }, f, indent=2)

    print(f"\nResults saved to {out_dir}/")


def run_backtest(years: int = 2, variant: str = "A"):
    """Run backtest for specified variant"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)

    config = BacktestConfig(
        start_date=start_date,
        end_date=end_date,
        strategy=variant
    )

    # Fetch data (uses cache from previous runs)
    fetcher = DataFetcher(TIINGO_API_KEY)
    data = fetcher.fetch_all(TICKERS, start_date, end_date)

    if not data:
        print("ERROR: No data!")
        return None

    # Run backtest
    bt = DualEMABacktester(config)
    metrics, equity_df = bt.run(data)

    print_results(metrics, bt.trades, variant)
    save_results(metrics, equity_df, bt.trades, variant)

    return metrics, equity_df, bt.trades


def compare_variants(years: int = 2, variants: List[str] = None):
    """Run variants and compare"""
    if variants is None:
        variants = ["B", "C"]  # Default to B vs C comparison

    print("\n" + "=" * 70)
    print(f"  RUNNING COMPARISON: {' vs '.join([f'VARIANT {v}' for v in variants])}")
    print("=" * 70)

    results = {}
    for v in variants:
        results[v] = run_backtest(years, v)

    if all(results.values()):
        print("\n" + "=" * 70)
        print("  COMPARISON SUMMARY")
        print("=" * 70)

        # Header
        header = f"{'Metric':<20}"
        for v in variants:
            header += f" {'Variant ' + v:>15}"
        print(header)
        print("-" * (20 + 16 * len(variants)))

        # Metrics
        metrics_rows = [
            ("Total Return", lambda m: f"{m.total_return*100:>14.2f}%"),
            ("CAGR", lambda m: f"{m.cagr*100:>14.2f}%"),
            ("Sharpe", lambda m: f"{m.sharpe_ratio:>15.2f}"),
            ("Calmar", lambda m: f"{m.calmar_ratio:>15.2f}"),
            ("Max Drawdown", lambda m: f"{m.max_drawdown*100:>14.2f}%"),
            ("Win Rate", lambda m: f"{m.win_rate*100:>14.2f}%"),
            ("Profit Factor", lambda m: f"{m.profit_factor:>15.2f}"),
            ("Trades", lambda m: f"{m.total_trades:>15}"),
        ]

        for name, fmt_func in metrics_rows:
            row = f"{name:<20}"
            for v in variants:
                row += f" {fmt_func(results[v][0])}"
            print(row)


if __name__ == "__main__":
    # Compare Variant B (death cross exit) vs C (tighter exit)
    # Need 5+ years to get enough data after 400 EMA warmup
    compare_variants(years=5, variants=["B", "C"])
