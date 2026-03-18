"""
Tiingo API data fetcher for hourly bars
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import time

from config import TIINGO_API_KEY, TIINGO_BASE_URL


def fetch_hourly_data(
    ticker: str,
    days_back: int = 30,
    retries: int = 3
) -> Optional[pd.DataFrame]:
    """
    Fetch hourly OHLCV data from Tiingo IEX endpoint.

    Args:
        ticker: Stock/ETF symbol
        days_back: Number of days of historical data
        retries: Number of retry attempts on failure

    Returns:
        DataFrame with columns: date, open, high, low, close, volume
        Returns None if fetch fails
    """
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)

    url = f"{TIINGO_BASE_URL}/{ticker}/prices"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Token {TIINGO_API_KEY}"
    }

    params = {
        "startDate": start_date.strftime("%Y-%m-%d"),
        "endDate": end_date.strftime("%Y-%m-%d"),
        "resampleFreq": "1hour"
    }

    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=30)

            if response.status_code == 200:
                data = response.json()

                if not data:
                    print(f"  [{ticker}] No data returned")
                    return None

                df = pd.DataFrame(data)

                # Normalize column names
                df = df.rename(columns={
                    "date": "date",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "volume": "volume"
                })

                # Parse dates
                df["date"] = pd.to_datetime(df["date"])
                df = df.sort_values("date").reset_index(drop=True)

                return df

            elif response.status_code == 404:
                print(f"  [{ticker}] Not found on Tiingo IEX")
                return None

            elif response.status_code == 429:
                wait_time = 60 * (attempt + 1)
                print(f"  [{ticker}] Rate limited, waiting {wait_time}s...")
                time.sleep(wait_time)

            else:
                print(f"  [{ticker}] HTTP {response.status_code}: {response.text[:100]}")

        except requests.exceptions.Timeout:
            print(f"  [{ticker}] Timeout (attempt {attempt + 1}/{retries})")
            time.sleep(5)

        except requests.exceptions.RequestException as e:
            print(f"  [{ticker}] Request error: {e}")
            time.sleep(5)

    return None


def fetch_all_tickers(tickers: list, days_back: int = 30) -> dict:
    """
    Fetch hourly data for multiple tickers.

    Args:
        tickers: List of ticker symbols
        days_back: Days of historical data

    Returns:
        Dict mapping ticker -> DataFrame
    """
    results = {}
    total = len(tickers)

    print(f"\nFetching data for {total} tickers...")

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i}/{total}] {ticker}...", end=" ")

        df = fetch_hourly_data(ticker, days_back)

        if df is not None:
            results[ticker] = df
            print(f"OK ({len(df)} bars)")
        else:
            print("FAILED")

        # Small delay to avoid rate limits
        if i < total:
            time.sleep(0.2)

    print(f"\nSuccessfully fetched: {len(results)}/{total} tickers")

    return results
