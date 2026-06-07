"""
Weekly 100 SMA break-below alerts.

This is a SEPARATE signal from the hourly 100/400 EMA strategy. It watches each
ETF's WEEKLY 100-period SMA (a slow, long-term trend line) and fires an SMS when
an ETF *breaks below* it — i.e., transitions from at/above the weekly 100 SMA to
closing below it.

Data note (intentional exception to the "hourly only" project rule):
A 100-week SMA needs ~2 years of weekly bars. The Tiingo IEX hourly endpoint only
serves ~10-12 months, which is nowhere near enough, so this module uses the Tiingo
EOD endpoint (tiingo/daily) resampled to weekly bars. The hourly 100/400 EMA
strategy is untouched and still runs on hourly data.

De-duplication:
The scanner runs hourly, but a weekly-timeframe break should alert ONCE, not every
hour. A small committed state file (weekly_sma_state.json) records each ticker's
last known side (above/below). We only alert on a fresh above->below transition,
and we only re-fetch weekly data once per calendar day (the weekly SMA barely
moves intraday, and this keeps API usage modest).
"""
import os
import json
import time
from datetime import datetime, timedelta
from typing import Optional

import requests
import pandas as pd

from config import TIINGO_API_KEY, TICKERS

WEEKLY_SMA_PERIOD = 100
TIINGO_EOD_URL = "https://api.tiingo.com/tiingo/daily"
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weekly_sma_state.json")


def fetch_weekly_bars(ticker: str, weeks_back: int = 170, retries: int = 3) -> Optional[pd.DataFrame]:
    """
    Fetch weekly OHLC bars from the Tiingo EOD endpoint (resampled to weekly).

    Returns a DataFrame with columns [date, close] sorted oldest->newest, or None.
    weeks_back defaults to 170 so there is a comfortable buffer above the 100 weeks
    required for the SMA.
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(weeks=weeks_back)

    url = f"{TIINGO_EOD_URL}/{ticker}/prices"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Token {TIINGO_API_KEY}",
    }
    params = {
        "startDate": start_date.strftime("%Y-%m-%d"),
        "endDate": end_date.strftime("%Y-%m-%d"),
        "resampleFreq": "weekly",
    }

    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=30)

            if response.status_code == 200:
                data = response.json()
                if not data:
                    print(f"  [{ticker}] No weekly data returned")
                    return None

                df = pd.DataFrame(data)
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

                # Prefer adjusted close (splits/dividends) when available.
                close = df["adjClose"] if "adjClose" in df.columns else df["close"]
                out = pd.DataFrame({"date": df["date"], "close": close})
                out = out.sort_values("date").reset_index(drop=True)
                return out

            elif response.status_code == 404:
                print(f"  [{ticker}] Not found on Tiingo EOD")
                return None

            elif response.status_code == 429:
                wait_time = 60 * (attempt + 1)
                print(f"  [{ticker}] Rate limited, waiting {wait_time}s...")
                time.sleep(wait_time)

            else:
                print(f"  [{ticker}] HTTP {response.status_code}: {response.text[:100]}")

        except requests.exceptions.RequestException as e:
            print(f"  [{ticker}] Request error: {e}")
            time.sleep(5)

    return None


def weekly_sma_status(ticker: str, df: Optional[pd.DataFrame]) -> Optional[dict]:
    """
    Compute the latest weekly 100 SMA and which side price is on.

    Returns a dict {ticker, side, close, sma, pct, date} or None if there isn't
    enough weekly history to form a 100-period SMA.
    """
    if df is None or len(df) < WEEKLY_SMA_PERIOD + 1:
        return None

    df = df.copy()
    df["sma"] = df["close"].rolling(WEEKLY_SMA_PERIOD).mean()

    last = df.iloc[-1]
    if pd.isna(last["sma"]) or last["sma"] <= 0:
        return None

    side = "below" if last["close"] < last["sma"] else "above"
    pct = (last["close"] - last["sma"]) / last["sma"] * 100.0

    return {
        "ticker": ticker,
        "side": side,
        "close": float(last["close"]),
        "sma": float(last["sma"]),
        "pct": float(pct),
        "date": str(last["date"].date()),
    }


def _load_state() -> dict:
    """Load the persisted weekly-SMA state, or an empty dict if absent/corrupt."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            print("Weekly SMA: state file unreadable, starting fresh.")
            return {}
    return {}


def _save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def _alert_breaks(breaks: list) -> bool:
    """Send an SMS for fresh weekly 100 SMA breaks (reuses the SMS gateway)."""
    from alerter import send_sms

    lines = [f"{b['ticker']} ${b['close']:.2f} (wk100 {b['pct']:+.1f}%)" for b in breaks]
    message = "WEEKLY SMA BREAK\n" + ", ".join(lines) + "\nbroke below weekly 100 SMA"
    return send_sms(message)


def check_weekly_sma_breaks(tickers: Optional[list] = None, alert: bool = True, force: bool = False) -> list:
    """
    Check each ETF's weekly 100 SMA and alert on fresh above->below breaks.

    - Re-fetches weekly data at most once per calendar day (unless force=True).
    - On the very first run (no prior state) it only records each ticker's side
      and sends NO alerts, so you don't get a flood for things already below.
    - Persists state to weekly_sma_state.json so the alert fires once per break.

    Returns the list of fresh break status dicts (empty if none / skipped).
    """
    tickers = tickers or TICKERS
    state = _load_state()
    sides = state.get("sides", {})
    today = datetime.now().strftime("%Y-%m-%d")

    # Weekly SMA moves slowly — only do the (heavier) EOD fetch once per day.
    if not force and state.get("checked_date") == today:
        print("\nWeekly SMA: already checked today, skipping.")
        return []

    first_run = not sides  # no prior knowledge of any ticker's side
    breaks = []

    print(f"\nChecking weekly 100 SMA for {len(tickers)} ETFs...")
    for i, ticker in enumerate(tickers, 1):
        df = fetch_weekly_bars(ticker)
        status = weekly_sma_status(ticker, df)

        if status is None:
            print(f"  [{i}/{len(tickers)}] {ticker}: insufficient weekly history")
            time.sleep(0.1)
            continue

        prev_side = sides.get(ticker)
        cur_side = status["side"]
        print(f"  [{i}/{len(tickers)}] {ticker}: {cur_side} weekly 100 SMA ({status['pct']:+.1f}%)")

        if not first_run and prev_side == "above" and cur_side == "below":
            breaks.append(status)

        sides[ticker] = cur_side
        time.sleep(0.1)

    state["sides"] = sides
    state["checked_date"] = today
    state["updated_at"] = datetime.now().isoformat()
    _save_state(state)

    if first_run:
        print("Weekly SMA: first run — state initialized, no alerts sent.")
    elif breaks:
        print(f"Weekly SMA: {len(breaks)} fresh break(s) below.")
        if alert:
            _alert_breaks(breaks)
    else:
        print("Weekly SMA: no new breaks below.")

    return breaks


if __name__ == "__main__":
    # Manual run: force a fresh check regardless of the once-per-day guard.
    check_weekly_sma_breaks(force=True)
