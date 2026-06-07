# 100/400 EMA Scanner Project Notes

## CRITICAL: ALWAYS USE HOURLY BARS

This project uses **HOURLY bars** for everything:
- Live scanner: hourly data from Tiingo IEX
- Backtesting: hourly data (use `backtester_hourly.py`)
- Signal generation: 100/400 EMAs calculated on hourly bars

**DO NOT use daily bars** for the 100/400 EMA strategy. It is designed for hourly timeframe:
- 400 hourly bars ≈ 2-3 months (reasonable trend filter)
- 400 daily bars ≈ 1.5 years (way too slow, useless)

**Exception:** `weekly_sma.py` (weekly 100 SMA break-below alerts) is a separate,
long-term signal that *must* use weekly bars. A 100-week SMA needs ~2 years of
history, which the IEX hourly endpoint can't provide, so that module uses the
Tiingo EOD endpoint (`tiingo/daily`) resampled to weekly. This is intentional and
does not affect the hourly 100/400 EMA strategy.

## Data Source
- Tiingo IEX API for hourly data
- Max history: ~10-12 months (API limitation)
- Use `data_fetcher.py` for hourly data
- DO NOT use `backtester.py` (uses daily EOD data)

## Active Strategy: Variant A (Bounce Entries)
- Enter on bounce to 100 EMA (within 0.5%) when in bull regime (100 > 400)
- Exit on death cross (100 crosses below 400)
- Scanner and dashboard use this version

## Backtest Results (Hourly, ~8 months)
| Metric | Variant A | Variant B |
|--------|-----------|-----------|
| Return | **16.72%** | 12.91% |
| Sharpe | **1.04** | 0.58 |
| Max DD | **3.35%** | 11.21% |
| Trades | 51 | 25 |

Variant A is the better strategy on hourly bars.
