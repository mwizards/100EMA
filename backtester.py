#!/usr/bin/env python3
"""
100 EMA Trend Bounce Strategy Backtester
Professional-grade backtesting engine with full performance analytics.
"""
import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import json

from config import TICKERS, TIINGO_API_KEY, EMA_PERIOD, TREND_LOOKBACK
from metrics import (
    Trade, PerformanceMetrics, calculate_all_metrics,
    drawdown_series, calculate_returns
)


@dataclass
class BacktestConfig:
    """Backtest configuration parameters"""
    start_date: datetime
    end_date: datetime
    initial_capital: float = 100_000
    position_sizing: str = "equal_weight"  # equal_weight, fixed_dollar
    fixed_position_size: float = 10_000  # Used if position_sizing = fixed_dollar
    slippage_bps: float = 5  # 0.05% slippage per trade
    include_shorts: bool = True


@dataclass
class Position:
    """Active position tracker"""
    ticker: str
    direction: str  # LONG or SHORT
    entry_date: datetime
    entry_price: float
    shares: float
    entry_value: float


class DataFetcher:
    """Fetch historical daily data from Tiingo EOD API"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.tiingo.com/tiingo/daily"
        self.cache_dir = "data_cache"
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_ticker(
        self,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        """Fetch daily OHLCV data for a single ticker"""

        cache_file = os.path.join(
            self.cache_dir,
            f"{ticker}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.csv"
        )

        # Check cache first
        if use_cache and os.path.exists(cache_file):
            df = pd.read_csv(cache_file, parse_dates=["date"])
            return df

        url = f"{self.base_url}/{ticker}/prices"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Token {self.api_key}"
        }

        params = {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d")
        }

        try:
            response = requests.get(url, headers=headers, params=params, timeout=30)

            if response.status_code == 200:
                data = response.json()
                if not data:
                    return None

                df = pd.DataFrame(data)

                # Use adjusted prices for proper backtesting (splits/dividends adjusted)
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

                # Build clean dataframe with only what we need
                clean_df = pd.DataFrame({
                    "date": df["date"],
                    "open": df["adjOpen"] if "adjOpen" in df.columns else df["open"],
                    "high": df["adjHigh"] if "adjHigh" in df.columns else df["high"],
                    "low": df["adjLow"] if "adjLow" in df.columns else df["low"],
                    "close": df["adjClose"] if "adjClose" in df.columns else df["close"],
                    "volume": df["adjVolume"] if "adjVolume" in df.columns else df["volume"]
                })
                df = clean_df
                df = df.sort_values("date").reset_index(drop=True)

                # Cache it
                df.to_csv(cache_file, index=False)

                return df

            elif response.status_code == 404:
                print(f"  [{ticker}] Not found")
                return None
            else:
                print(f"  [{ticker}] HTTP {response.status_code}")
                return None

        except Exception as e:
            print(f"  [{ticker}] Error: {e}")
            return None

    def fetch_all(
        self,
        tickers: List[str],
        start_date: datetime,
        end_date: datetime
    ) -> Dict[str, pd.DataFrame]:
        """Fetch data for all tickers"""

        results = {}
        total = len(tickers)

        print(f"\nFetching {total} tickers from {start_date.date()} to {end_date.date()}...")

        for i, ticker in enumerate(tickers, 1):
            print(f"  [{i}/{total}] {ticker}...", end=" ")

            df = self.fetch_ticker(ticker, start_date, end_date)

            if df is not None and len(df) > 0:
                results[ticker] = df
                print(f"OK ({len(df)} bars)")
            else:
                print("FAILED")

            time.sleep(0.1)

        print(f"\nLoaded: {len(results)}/{total} tickers")
        return results


class Backtester:
    """
    Core backtesting engine for 100 EMA trend-following strategy.

    Strategy Rules:
    - LONG: Enter when EMA trending UP and price > EMA
    - Exit LONG: When EMA trends DOWN AND price < EMA
    - SHORT: Enter when EMA trending DOWN and price < EMA
    - Exit SHORT: When EMA trends UP AND price > EMA
    """

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Tuple[datetime, float]] = []
        self.position_counts: List[Tuple[datetime, int]] = []
        self.cash = config.initial_capital

    def _calculate_ema(self, prices: pd.Series) -> pd.Series:
        """Calculate EMA"""
        return prices.ewm(span=EMA_PERIOD, adjust=False).mean()

    def _is_ema_trending_up(self, ema: pd.Series, idx: int) -> bool:
        """Check if EMA is trending up (current > N bars ago)"""
        if idx < TREND_LOOKBACK:
            return False
        return ema.iloc[idx] > ema.iloc[idx - TREND_LOOKBACK]

    def _apply_slippage(self, price: float, is_buy: bool) -> float:
        """Apply slippage to execution price"""
        slippage_mult = 1 + (self.config.slippage_bps / 10000)
        if is_buy:
            return price * slippage_mult  # Pay more when buying
        else:
            return price / slippage_mult  # Receive less when selling

    def _calculate_position_size(self, price: float, num_positions: int) -> float:
        """Calculate number of shares for new position"""
        if self.config.position_sizing == "equal_weight":
            # Equal weight across all potential positions
            max_positions = len(TICKERS)
            target_value = self.config.initial_capital / max_positions
        else:
            target_value = self.config.fixed_position_size

        # Don't exceed available cash
        available = min(target_value, self.cash)
        shares = available / price

        return shares

    def _enter_position(
        self,
        ticker: str,
        direction: str,
        date: datetime,
        price: float
    ):
        """Enter a new position"""
        exec_price = self._apply_slippage(price, direction == "LONG")
        shares = self._calculate_position_size(exec_price, len(self.positions))

        if shares <= 0:
            return

        entry_value = shares * exec_price
        self.cash -= entry_value

        self.positions[ticker] = Position(
            ticker=ticker,
            direction=direction,
            entry_date=date,
            entry_price=exec_price,
            shares=shares,
            entry_value=entry_value
        )

    def _exit_position(
        self,
        ticker: str,
        date: datetime,
        price: float,
        bar_index: int
    ):
        """Exit an existing position"""
        pos = self.positions.pop(ticker)

        is_buy = pos.direction == "SHORT"  # Buy to close short
        exec_price = self._apply_slippage(price, is_buy)

        if pos.direction == "LONG":
            pnl = (exec_price - pos.entry_price) * pos.shares
        else:
            pnl = (pos.entry_price - exec_price) * pos.shares

        exit_value = pos.shares * exec_price
        self.cash += exit_value if pos.direction == "LONG" else pos.entry_value + pnl

        pnl_pct = pnl / pos.entry_value

        trade = Trade(
            ticker=ticker,
            direction=pos.direction,
            entry_date=pos.entry_date,
            entry_price=pos.entry_price,
            exit_date=date,
            exit_price=exec_price,
            pnl=pnl,
            pnl_pct=pnl_pct,
            bars_held=bar_index  # Will be calculated properly
        )

        self.trades.append(trade)

    def _calculate_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculate total portfolio value (cash + positions)"""
        position_value = 0

        for ticker, pos in self.positions.items():
            if ticker in current_prices:
                current_price = current_prices[ticker]
                if pos.direction == "LONG":
                    position_value += pos.shares * current_price
                else:
                    # Short: profit when price drops
                    pnl = (pos.entry_price - current_price) * pos.shares
                    position_value += pos.entry_value + pnl

        return self.cash + position_value

    def run(self, data: Dict[str, pd.DataFrame]) -> Tuple[PerformanceMetrics, pd.DataFrame]:
        """
        Run the full backtest simulation.

        Args:
            data: Dict mapping ticker -> DataFrame with OHLCV data

        Returns:
            (PerformanceMetrics, equity_curve DataFrame)
        """
        print("\n" + "=" * 70)
        print("  RUNNING BACKTEST")
        print("=" * 70)
        print(f"  Period: {self.config.start_date.date()} to {self.config.end_date.date()}")
        print(f"  Capital: ${self.config.initial_capital:,.0f}")
        print(f"  Tickers: {len(data)}")
        print(f"  Shorts: {'Enabled' if self.config.include_shorts else 'Disabled'}")
        print("=" * 70)

        # Prepare data with EMAs
        prepared_data = {}
        for ticker, df in data.items():
            df = df.copy()
            # Ensure close is a Series, not DataFrame
            close_series = df["close"].squeeze() if hasattr(df["close"], 'squeeze') else df["close"]
            df["ema"] = self._calculate_ema(close_series)
            prepared_data[ticker] = df

        # Get all unique dates across all tickers
        all_dates = set()
        for df in prepared_data.values():
            all_dates.update(df["date"].tolist())

        all_dates = sorted(all_dates)
        all_dates = [d for d in all_dates if self.config.start_date <= d <= self.config.end_date]

        print(f"\nSimulating {len(all_dates)} trading days...")

        # Skip first 100 bars for EMA warmup
        warmup_bars = EMA_PERIOD + TREND_LOOKBACK

        # Bar-by-bar simulation
        for bar_num, date in enumerate(all_dates):
            current_prices = {}

            for ticker, df in prepared_data.items():
                # Find this date in the ticker's data
                mask = df["date"] == date
                if not mask.any():
                    continue

                idx = df[mask].index[0]

                # Skip warmup period
                if idx < warmup_bars:
                    continue

                close = df.loc[idx, "close"]
                ema = df.loc[idx, "ema"]
                current_prices[ticker] = close

                ema_up = self._is_ema_trending_up(df["ema"], idx)
                price_above_ema = close > ema
                price_below_ema = close < ema

                # Check for exits first
                if ticker in self.positions:
                    pos = self.positions[ticker]

                    if pos.direction == "LONG":
                        # Exit long: EMA down AND price below EMA
                        if not ema_up and price_below_ema:
                            self._exit_position(ticker, date, close, bar_num)

                    elif pos.direction == "SHORT":
                        # Exit short: EMA up AND price above EMA
                        if ema_up and price_above_ema:
                            self._exit_position(ticker, date, close, bar_num)

                # Check for entries
                elif ticker not in self.positions:
                    # Long entry: EMA up AND price above EMA
                    if ema_up and price_above_ema:
                        self._enter_position(ticker, "LONG", date, close)

                    # Short entry: EMA down AND price below EMA
                    elif self.config.include_shorts and not ema_up and price_below_ema:
                        self._enter_position(ticker, "SHORT", date, close)

            # Record equity and position count
            portfolio_value = self._calculate_portfolio_value(current_prices)
            self.equity_curve.append((date, portfolio_value))
            self.position_counts.append((date, len(self.positions)))

            # Progress indicator
            if bar_num % 100 == 0:
                print(f"  Day {bar_num}: {date.date()} | Equity: ${portfolio_value:,.0f} | Positions: {len(self.positions)}")

        # Close any remaining positions at end
        for ticker in list(self.positions.keys()):
            df = prepared_data[ticker]
            last_price = df["close"].iloc[-1]
            last_date = df["date"].iloc[-1]
            self._exit_position(ticker, last_date, last_price, len(all_dates))

        # Build results
        equity_df = pd.DataFrame(self.equity_curve, columns=["date", "equity"])
        equity_df = equity_df.set_index("date")

        position_df = pd.DataFrame(self.position_counts, columns=["date", "positions"])
        position_df = position_df.set_index("date")

        # Calculate metrics
        metrics = calculate_all_metrics(
            equity_curve=equity_df["equity"],
            trades=self.trades,
            initial_capital=self.config.initial_capital,
            position_series=position_df["positions"]
        )

        return metrics, equity_df


def print_results(metrics: PerformanceMetrics, trades: List[Trade]):
    """Print formatted backtest results"""
    print("\n" + "=" * 70)
    print("  BACKTEST RESULTS")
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
    print(f"  Max DD Period:     {metrics.max_dd_start.date()} to {metrics.max_dd_end.date()}")

    print(f"\n{'TRADE STATISTICS':-^40}")
    print(f"  Total Trades:      {metrics.total_trades:>10}")
    print(f"  Winning Trades:    {metrics.winning_trades:>10}")
    print(f"  Losing Trades:     {metrics.losing_trades:>10}")
    print(f"  Win Rate:          {metrics.win_rate * 100:>10.2f}%")
    print(f"  Profit Factor:     {metrics.profit_factor:>10.2f}")
    print(f"  Avg Win:           ${metrics.avg_win:>10,.2f}")
    print(f"  Avg Loss:          ${metrics.avg_loss:>10,.2f}")
    print(f"  Avg Trade:         ${metrics.avg_trade:>10,.2f}")
    print(f"  Avg Bars Held:     {metrics.avg_bars_held:>10.1f}")

    print(f"\n{'EXPOSURE':-^40}")
    print(f"  Time in Market:    {metrics.exposure_pct * 100:>10.2f}%")
    print(f"  Trading Days:      {metrics.trading_days:>10}")

    print("\n" + "=" * 70)

    # Top trades
    if trades:
        print("\nTOP 5 WINNERS:")
        sorted_trades = sorted(trades, key=lambda t: t.pnl, reverse=True)[:5]
        for t in sorted_trades:
            print(f"  {t.ticker:6} {t.direction:5} ${t.pnl:>10,.2f} ({t.pnl_pct*100:>+6.2f}%)")

        print("\nTOP 5 LOSERS:")
        sorted_trades = sorted(trades, key=lambda t: t.pnl)[:5]
        for t in sorted_trades:
            print(f"  {t.ticker:6} {t.direction:5} ${t.pnl:>10,.2f} ({t.pnl_pct*100:>+6.2f}%)")


def save_results(
    metrics: PerformanceMetrics,
    equity_df: pd.DataFrame,
    trades: List[Trade],
    output_dir: str = "backtest_results"
):
    """Save backtest results to files"""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    # Equity curve CSV
    equity_file = os.path.join(output_dir, f"equity_curve_{timestamp}.csv")
    equity_df.to_csv(equity_file)
    print(f"\nEquity curve saved: {equity_file}")

    # Trades CSV
    trades_file = os.path.join(output_dir, f"trades_{timestamp}.csv")
    trades_data = []
    for t in trades:
        trades_data.append({
            "ticker": t.ticker,
            "direction": t.direction,
            "entry_date": t.entry_date,
            "entry_price": t.entry_price,
            "exit_date": t.exit_date,
            "exit_price": t.exit_price,
            "pnl": t.pnl,
            "pnl_pct": t.pnl_pct,
            "bars_held": t.bars_held
        })
    pd.DataFrame(trades_data).to_csv(trades_file, index=False)
    print(f"Trades saved: {trades_file}")

    # Summary JSON
    summary_file = os.path.join(output_dir, f"summary_{timestamp}.json")
    summary = {
        "total_return": metrics.total_return,
        "cagr": metrics.cagr,
        "sharpe_ratio": metrics.sharpe_ratio,
        "sortino_ratio": metrics.sortino_ratio,
        "calmar_ratio": metrics.calmar_ratio,
        "max_drawdown": metrics.max_drawdown,
        "win_rate": metrics.win_rate,
        "profit_factor": metrics.profit_factor,
        "total_trades": metrics.total_trades,
        "exposure_pct": metrics.exposure_pct,
        "start_date": str(metrics.start_date.date()),
        "end_date": str(metrics.end_date.date())
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_file}")


def run_backtest(years: int = 2, include_shorts: bool = True):
    """
    Run the full backtest workflow.

    Args:
        years: Number of years to backtest
        include_shorts: Whether to include short positions
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)

    config = BacktestConfig(
        start_date=start_date,
        end_date=end_date,
        initial_capital=100_000,
        include_shorts=include_shorts
    )

    # Fetch data
    fetcher = DataFetcher(TIINGO_API_KEY)
    data = fetcher.fetch_all(TICKERS, start_date, end_date)

    if not data:
        print("ERROR: No data fetched!")
        return

    # Run backtest
    backtester = Backtester(config)
    metrics, equity_df = backtester.run(data)

    # Print results
    print_results(metrics, backtester.trades)

    # Save results
    save_results(metrics, equity_df, backtester.trades)

    print("\nBacktest complete!")

    return metrics, equity_df, backtester.trades


if __name__ == "__main__":
    run_backtest(years=2, include_shorts=True)
