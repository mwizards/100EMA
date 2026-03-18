"""
100/400 Dual EMA Signal Generation - Variant A (Bounce Entries)

Strategy:
- BULL regime: 100 EMA > 400 EMA
- BEAR regime: 100 EMA < 400 EMA
- Only trade longs in BULL regime
- Entry on pullbacks/bounces to 100 EMA (within 0.5%)
- Exit on death cross (100 crosses below 400)

Hourly Backtest: 16.72% return, 1.04 Sharpe, 3.35% max DD
"""
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from config import EMA_PERIOD, SLOW_EMA_PERIOD, PROXIMITY_PCT


@dataclass
class SignalResult:
    """Container for signal analysis results"""
    ticker: str
    signal: str  # LONG, LONG_ADD, WATCH, OUT
    regime: str  # BULL, BEAR
    ema_fast: float  # 100 EMA value
    ema_slow: float  # 400 EMA value
    price_vs_ema_pct: float  # % above/below fast EMA
    last_close: float
    timestamp: str


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average"""
    return series.ewm(span=period, adjust=False).mean()


def analyze_ticker(ticker: str, df: pd.DataFrame) -> Optional[SignalResult]:
    """
    Analyze a single ticker with dual EMA logic (Variant A - Bounce Entries).

    Signals:
    - LONG_ADD: In BULL regime, price near 100 EMA - ENTRY opportunity (bounce)
    - LONG: In BULL regime, price above 100 EMA - hold/maintain position
    - WATCH: In BULL regime but price below 100 EMA - caution
    - OUT: In BEAR regime - no position, stay flat

    Regime:
    - BULL: 100 EMA > 400 EMA
    - BEAR: 100 EMA < 400 EMA
    """
    min_bars = max(EMA_PERIOD, SLOW_EMA_PERIOD) + 10

    if df is None or len(df) < min_bars:
        return None

    df = df.copy()

    # Calculate both EMAs
    df["ema_fast"] = calculate_ema(df["close"], EMA_PERIOD)
    df["ema_slow"] = calculate_ema(df["close"], SLOW_EMA_PERIOD)

    # Get current values
    current_close = df["close"].iloc[-1]
    ema_fast = df["ema_fast"].iloc[-1]
    ema_slow = df["ema_slow"].iloc[-1]
    timestamp = df["date"].iloc[-1]

    # Determine regime
    bull_regime = ema_fast > ema_slow
    regime = "BULL" if bull_regime else "BEAR"

    # Calculate proximity to fast EMA
    price_vs_ema_pct = (current_close - ema_fast) / ema_fast if ema_fast > 0 else 0
    near_ema = abs(price_vs_ema_pct) <= PROXIMITY_PCT
    above_ema = current_close > ema_fast

    # Generate signal based on Variant A logic (Bounce Entries)
    if bull_regime:
        if near_ema:
            signal = "LONG_ADD"  # Bounce opportunity - THIS IS THE ENTRY
        elif above_ema:
            signal = "LONG"  # Already in position, riding trend
        else:
            signal = "WATCH"  # Below 100 EMA, caution
    else:
        signal = "OUT"  # Bear regime, no longs

    return SignalResult(
        ticker=ticker,
        signal=signal,
        regime=regime,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        price_vs_ema_pct=price_vs_ema_pct * 100,
        last_close=current_close,
        timestamp=str(timestamp)
    )


def analyze_all(data: dict) -> list:
    """
    Analyze all tickers and return list of SignalResults.

    Returns:
        List of SignalResult objects, sorted by signal priority
    """
    results = []

    for ticker, df in data.items():
        result = analyze_ticker(ticker, df)
        if result:
            results.append(result)

    # Sort by signal priority
    signal_priority = {
        "LONG_ADD": 0,  # Actionable - add opportunity
        "LONG": 1,  # Active position
        "WATCH": 2,  # Caution
        "OUT": 3,  # No trade
    }

    results.sort(key=lambda x: signal_priority.get(x.signal, 99))

    return results
