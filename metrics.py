"""
Performance Metrics for Backtesting
Professional quant-grade calculations for Sharpe, Calmar, drawdown analysis.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


@dataclass
class Trade:
    """Individual trade record"""
    ticker: str
    direction: str  # "LONG" or "SHORT"
    entry_date: datetime
    entry_price: float
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    bars_held: int = 0


@dataclass
class PerformanceMetrics:
    """Complete performance summary"""
    # Returns
    total_return: float
    cagr: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown
    max_drawdown: float
    max_dd_start: datetime
    max_dd_end: datetime
    avg_drawdown: float

    # Trade stats
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    avg_trade: float
    avg_bars_held: float

    # Exposure
    exposure_pct: float

    # Time period
    start_date: datetime
    end_date: datetime
    trading_days: int


def calculate_returns(equity_curve: pd.Series) -> pd.Series:
    """Calculate period-over-period returns from equity curve"""
    return equity_curve.pct_change().dropna()


def sharpe_ratio(returns: pd.Series, rf_annual: float = 0.0, periods_per_year: float = 252) -> float:
    """
    Calculate annualized Sharpe ratio.

    Args:
        returns: Series of period returns
        rf_annual: Annual risk-free rate (e.g., 0.05 for 5%)
        periods_per_year: 252 for daily, 52 for weekly, 12 for monthly

    Returns:
        Annualized Sharpe ratio
    """
    if len(returns) < 2 or returns.std() == 0:
        return 0.0

    # Convert annual rf to period rf
    rf_period = (1 + rf_annual) ** (1 / periods_per_year) - 1

    excess_returns = returns - rf_period

    return np.sqrt(periods_per_year) * excess_returns.mean() / excess_returns.std()


def sortino_ratio(returns: pd.Series, rf_annual: float = 0.0, periods_per_year: float = 252) -> float:
    """
    Calculate annualized Sortino ratio (uses downside deviation).

    More appropriate than Sharpe for strategies with asymmetric returns.
    """
    if len(returns) < 2:
        return 0.0

    rf_period = (1 + rf_annual) ** (1 / periods_per_year) - 1
    excess_returns = returns - rf_period

    # Downside deviation - only negative returns
    downside = excess_returns[excess_returns < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float('inf') if excess_returns.mean() > 0 else 0.0

    downside_std = np.sqrt((downside ** 2).mean())

    return np.sqrt(periods_per_year) * excess_returns.mean() / downside_std


def max_drawdown(equity_curve: pd.Series) -> Tuple[float, datetime, datetime]:
    """
    Calculate maximum drawdown and its duration.

    Returns:
        (max_dd_pct, peak_date, trough_date)
    """
    if len(equity_curve) < 2:
        return 0.0, equity_curve.index[0], equity_curve.index[0]

    # Running maximum
    running_max = equity_curve.expanding().max()

    # Drawdown series
    drawdown = (equity_curve - running_max) / running_max

    # Find max drawdown
    max_dd = drawdown.min()
    max_dd_idx = drawdown.idxmin()

    # Find the peak before the max drawdown
    peak_idx = equity_curve[:max_dd_idx].idxmax()

    return abs(max_dd), peak_idx, max_dd_idx


def drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """Return the full drawdown series for charting"""
    running_max = equity_curve.expanding().max()
    return (equity_curve - running_max) / running_max


def calmar_ratio(cagr: float, max_dd: float) -> float:
    """
    Calculate Calmar ratio (CAGR / Max Drawdown).

    Higher is better. >3.0 is excellent.
    """
    if max_dd == 0:
        return float('inf') if cagr > 0 else 0.0
    return cagr / max_dd


def cagr(start_value: float, end_value: float, years: float) -> float:
    """
    Calculate Compound Annual Growth Rate.
    """
    if start_value <= 0 or years <= 0:
        return 0.0
    return (end_value / start_value) ** (1 / years) - 1


def win_rate(trades: List[Trade]) -> float:
    """Calculate percentage of winning trades"""
    if not trades:
        return 0.0
    winners = sum(1 for t in trades if t.pnl > 0)
    return winners / len(trades)


def profit_factor(trades: List[Trade]) -> float:
    """
    Calculate profit factor (gross profits / gross losses).

    >1.0 means profitable, >2.0 is good, >3.0 is excellent.
    """
    gross_profit = sum(t.pnl for t in trades if t.pnl > 0)
    gross_loss = abs(sum(t.pnl for t in trades if t.pnl < 0))

    if gross_loss == 0:
        return float('inf') if gross_profit > 0 else 0.0

    return gross_profit / gross_loss


def avg_trade_stats(trades: List[Trade]) -> Tuple[float, float, float]:
    """
    Calculate average win, average loss, and average trade.

    Returns:
        (avg_win, avg_loss, avg_trade) as dollar amounts
    """
    if not trades:
        return 0.0, 0.0, 0.0

    winners = [t.pnl for t in trades if t.pnl > 0]
    losers = [t.pnl for t in trades if t.pnl < 0]

    avg_win = np.mean(winners) if winners else 0.0
    avg_loss = np.mean(losers) if losers else 0.0
    avg_trade = np.mean([t.pnl for t in trades])

    return avg_win, avg_loss, avg_trade


def avg_bars_held(trades: List[Trade]) -> float:
    """Calculate average holding period in bars"""
    if not trades:
        return 0.0
    return np.mean([t.bars_held for t in trades])


def exposure_pct(position_series: pd.Series) -> float:
    """
    Calculate percentage of time in market.

    Args:
        position_series: Series of position counts per bar (0 = flat)
    """
    if len(position_series) == 0:
        return 0.0
    return (position_series != 0).sum() / len(position_series)


def calculate_all_metrics(
    equity_curve: pd.Series,
    trades: List[Trade],
    initial_capital: float,
    position_series: pd.Series
) -> PerformanceMetrics:
    """
    Calculate all performance metrics from backtest results.
    """
    returns = calculate_returns(equity_curve)

    # Time calculations
    start_date = equity_curve.index[0]
    end_date = equity_curve.index[-1]
    trading_days = len(equity_curve)
    years = trading_days / 252

    # Return metrics
    total_return = (equity_curve.iloc[-1] - initial_capital) / initial_capital
    cagr_val = cagr(initial_capital, equity_curve.iloc[-1], years)

    # Risk metrics
    max_dd, dd_start, dd_end = max_drawdown(equity_curve)
    avg_dd = abs(drawdown_series(equity_curve).mean())

    # Risk-adjusted metrics
    sharpe = sharpe_ratio(returns)
    sortino = sortino_ratio(returns)
    calmar = calmar_ratio(cagr_val, max_dd)

    # Trade stats
    winning = sum(1 for t in trades if t.pnl > 0)
    losing = sum(1 for t in trades if t.pnl < 0)
    wr = win_rate(trades)
    pf = profit_factor(trades)
    avg_win, avg_loss, avg_trade = avg_trade_stats(trades)
    avg_bars = avg_bars_held(trades)

    # Exposure
    exp = exposure_pct(position_series)

    return PerformanceMetrics(
        total_return=total_return,
        cagr=cagr_val,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        max_dd_start=dd_start,
        max_dd_end=dd_end,
        avg_drawdown=avg_dd,
        total_trades=len(trades),
        winning_trades=winning,
        losing_trades=losing,
        win_rate=wr,
        profit_factor=pf,
        avg_win=avg_win,
        avg_loss=avg_loss,
        avg_trade=avg_trade,
        avg_bars_held=avg_bars,
        exposure_pct=exp,
        start_date=start_date,
        end_date=end_date,
        trading_days=trading_days
    )
