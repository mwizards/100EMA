"""
Configuration for 100 EMA Trend Bounce Scanner
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Tiingo API
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY", "YOUR_API_KEY_HERE")
TIINGO_BASE_URL = "https://api.tiingo.com/iex"

# Assets to scan
TICKERS = [
    # US Equity Indices
    "QQQ",   # Nasdaq 100
    "VOO",   # S&P 500
    # US Sectors / Thematic
    "XLF",   # Financials
    "XLE",   # Energy
    "XLV",   # Healthcare
    "XBI",   # Biotech
    "XOP",   # Oil & Gas Exploration
    "PAVE",  # US Infrastructure
    "AMLP",  # MLPs / Energy Infrastructure
    # Precious Metals & Miners
    "GLD",   # Gold
    "SLV",   # Silver
    "GDX",   # Gold Miners
    "SILJ",  # Junior Silver Miners
    "COPX",  # Copper Miners
    "REMX",  # Rare Earth / Strategic Metals
    "URNM",  # Uranium Miners
    # Fixed Income
    "TLT",   # 20+ Year Treasury
    "IEF",   # 7-10 Year Treasury
    "EMB",   # Emerging Market Bonds
    # International Equity
    "EFA",   # EAFE (Developed ex-US)
    "EEM",   # Emerging Markets
    "IEMG",  # Core Emerging Markets
    "EWJ",   # Japan
    "EWY",   # South Korea
    "EWZ",   # Brazil
    "INDA",  # India
    "KWEB",  # China Internet
    # Crypto
    "IBIT",  # Bitcoin ETF
    # Commodities
    "UNG",   # Natural Gas
    "USO",   # Oil
    # Currencies
    "FXY",   # Japanese Yen
    "UUP",   # US Dollar Index
    "FXE",   # Euro
]

# Strategy Parameters
EMA_PERIOD = 100           # Fast EMA period (trading EMA)
SLOW_EMA_PERIOD = 400      # Slow EMA period (higher timeframe anchor)
TREND_LOOKBACK = 5         # Bars to compare for trend direction
PROXIMITY_PCT = 0.005      # 0.5% proximity to EMA for bounce detection

# Output
OUTPUT_DIR = "output"
