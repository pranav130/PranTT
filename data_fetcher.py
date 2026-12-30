"""
Phase 1: Multi-Timeframe Futures Data Engine & 10m Resampler.

Sources:
- Crypto Futures (BTCUSDT, ETHUSDT, SOLUSDT, PAXGUSDT, etc.):
  Binance Futures Public REST API (klines, openInterest, premiumIndex) — no key needed.
- Gold & US Index Futures (XAU_USD / GC=F, NAS100_USD / NQ=F, US30_USD / YM=F, SPX500_USD / ES=F):
  OANDA v20 practice REST API when OANDA_API_KEY is set in `.env`,
  with automatic zero-key fallback to yfinance.
- Automatic `10m` candle generation via 5m OHLCV resampling.
- Macro & crypto news headlines via feedparser (CoinDesk, ForexFactory, Investing.com).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import feedparser
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Constants & Symbol Maps
# ------------------------------------------------------------------------------

BINANCE_FAPI_BASE = "https://fapi.binance.com"
OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com"
OANDA_LIVE_BASE = "https://api-fxtrade.oanda.com"
TWELVEDATA_BASE = "https://api.twelvedata.com"

TWELVEDATA_INTERVAL_MAP: Dict[str, str] = {
    "1w": "1week",
    "1d": "1day",
    "4h": "4h",
    "1h": "1h",
    "15m": "15min",
    "5m": "5min",
}

TWELVEDATA_SYMBOL_MAP: Dict[str, str] = {
    "XAU_USD": "XAU/USD",
    "XAUUSD": "XAU/USD",
    "GC=F": "XAU/USD",
    "GOLD": "XAU/USD",
}

CRYPTO_SYMBOLS: List[str] = ["BTCUSDT", "ETHUSDT"]

# Fallback Yahoo Finance tickers when Binance Futures API is geo-blocked (e.g. Streamlit Cloud HTTP 451)
CRYPTO_YFINANCE_MAP: Dict[str, str] = {
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
    "SOLUSDT": "SOL-USD",
    "PAXGUSDT": "PAXG-USD",
}

# Maps canonical display / user symbols -> (OANDA instrument, yfinance ticker)
TRADFI_SYMBOL_MAP: Dict[str, Dict[str, str]] = {
    "GC=F": {"oanda": "XAU_USD", "yfinance": "GC=F", "label": "Gold Futures (GC=F / XAU_USD)"},
    "XAU_USD": {"oanda": "XAU_USD", "yfinance": "GC=F", "label": "Gold (XAU_USD / GC=F)"},
    "XAUUSD": {"oanda": "XAU_USD", "yfinance": "GC=F", "label": "Gold (XAUUSD / XAU/USD)"},
    "GOLD": {"oanda": "XAU_USD", "yfinance": "GC=F", "label": "Gold (GOLD / XAU/USD)"},
    "NQ=F": {"oanda": "NAS100_USD", "yfinance": "NQ=F", "label": "Nasdaq 100 Futures (NQ=F / NAS100_USD)"},
    "NAS100_USD": {"oanda": "NAS100_USD", "yfinance": "NQ=F", "label": "Nasdaq 100 (NAS100_USD / NQ=F)"},
    "YM=F": {"oanda": "US30_USD", "yfinance": "YM=F", "label": "Dow Jones Futures (YM=F / US30_USD)"},
    "US30_USD": {"oanda": "US30_USD", "yfinance": "YM=F", "label": "US30 (US30_USD / YM=F)"},
    "ES=F": {"oanda": "SPX500_USD", "yfinance": "ES=F", "label": "S&P 500 Futures (ES=F / SPX500_USD)"},
    "SPX500_USD": {"oanda": "SPX500_USD", "yfinance": "ES=F", "label": "S&P 500 (SPX500_USD / ES=F)"},
}

TRADFI_SYMBOLS: List[str] = ["XAU_USD"]
SUPPORTED_SYMBOLS: List[str] = CRYPTO_SYMBOLS + TRADFI_SYMBOLS

BASE_TIMEFRAMES: List[str] = ["1w", "1d", "4h", "1h", "15m", "5m"]
ALL_TIMEFRAMES: List[str] = ["1w", "1d", "4h", "1h", "15m", "10m", "5m"]

DEFAULT_LIMITS: Dict[str, int] = {
    "1w": 120,
    "1d": 180,
    "4h": 250,
    "1h": 300,
    "15m": 300,
    "5m": 400,
}

OANDA_GRANULARITY_MAP: Dict[str, str] = {
    "1w": "W",
    "1d": "D",
    "4h": "H4",
    "1h": "H1",
    "15m": "M15",
    "5m": "M5",
}

# yfinance does not support native 4h; we fetch 1h and resample to 4h.
YFINANCE_INTERVAL_MAP: Dict[str, Dict[str, str]] = {
    "1w": {"interval": "1wk", "period": "5y"},
    "1d": {"interval": "1d", "period": "2y"},
    "4h": {"interval": "1h", "period": "730d"},  # resampled to 4h
    "1h": {"interval": "1h", "period": "730d"},
    "15m": {"interval": "15m", "period": "60d"},
    "5m": {"interval": "5m", "period": "30d"},
}

NEWS_FEEDS: List[Dict[str, str]] = [
    {"name": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/"},
    {"name": "ForexFactory", "url": "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"},
    {"name": "Investing.com", "url": "https://www.investing.com/rss/news.rss"},
]

# Strict High-Impact (Red-Folder) News Filter for XAUUSD & BTCUSD
USD_HIGH_IMPACT_KEYWORDS = (
    "fomc", "fed ", "federal reserve", "powell", "fed chair", "fed speech",
    "cpi", "core cpi", "nfp", "non-farm", "nonfarm", "payroll", "pce", "core pce",
    "gdp", "ppi", "interest rate", "rate cut", "rate hike", "rate decision",
    "unemployment", "jobless claims", "retail sales", "ism ", "treasury",
    "yield", "inflation", "tariff", "xau", "gold", "us dollar", "dxy",
)

BTC_HIGH_IMPACT_KEYWORDS = (
    "bitcoin", "btc", "spot etf", "bitcoin etf", "sec ", "cftc", "regulatory",
    "regulation", "crackdown", "ban", "treasury reserve", "strategic reserve",
    "halving", "macro", "fomc", "fed ", "powell", "cpi", "pce", "rate cut",
    "rate hike", "tariff",
)

GLOBAL_CB_SHOCK_KEYWORDS = (
    "emergency rate", "surprise rate", "central bank shock", "rate shock",
    "emergency cut", "emergency hike", "currency intervention", "bank collapse",
    "sovereign default", "systemic risk", "emergency liquidity",
)

UNRELATED_CURRENCIES = {
    "AUD", "NZD", "CAD", "CHF", "GBP", "JPY", "EUR",
    "CNY", "CNH", "SEK", "NOK", "MXN", "SGD", "HKD",
}

FF_TIMEZONE = ZoneInfo("America/New_York")

OHLCV_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}

HTTP_HEADERS = {
    "User-Agent": "ict-futures-intel/1.0 (personal-research-tool)",
    "Accept": "application/json, application/xml, text/xml, */*",
}


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

def _empty_ohlcv_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df.index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return df


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV columns, UTC DatetimeIndex, numeric types, and ordering."""
    if df is None or df.empty:
        return _empty_ohlcv_df()

    out = df.copy()
    # Handle yfinance MultiIndex columns cleanly
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] if isinstance(col, tuple) else col for col in out.columns]

    out.columns = [str(c).strip().lower() for c in out.columns]
    for col in ("open", "high", "low", "close"):
        if col not in out.columns:
            return _empty_ohlcv_df()
    if "volume" not in out.columns:
        out["volume"] = 0.0

    out = out[["open", "high", "low", "close", "volume"]].copy()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out.dropna(subset=["open", "high", "low", "close"], inplace=True)
    out["volume"] = out["volume"].fillna(0.0)

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True)
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    out.index.name = "timestamp"
    out = out[~out.index.duplicated(keep="last")]
    out.sort_index(inplace=True)
    return out


def is_crypto_symbol(symbol: str) -> bool:
    sym = symbol.upper().strip()
    return sym in CRYPTO_SYMBOLS or sym.endswith("USDT") or sym.endswith("BUSD") or sym.endswith("USDC")


def resample_to_10m(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Resample 5m OHLCV candles into 10m OHLCV candles."""
    if df_5m is None or df_5m.empty:
        return _empty_ohlcv_df()
    df_std = _standardize_ohlcv(df_5m)
    if df_std.empty:
        return _empty_ohlcv_df()
    return df_std.resample("10min").agg(OHLCV_AGG).dropna()


def _resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1h OHLCV candles into 4h OHLCV candles (for yfinance fallback)."""
    if df_1h is None or df_1h.empty:
        return _empty_ohlcv_df()
    df_std = _standardize_ohlcv(df_1h)
    if df_std.empty:
        return _empty_ohlcv_df()
    return df_std.resample("4h").agg(OHLCV_AGG).dropna()


# ------------------------------------------------------------------------------
# Binance Futures Public API (Crypto)
# ------------------------------------------------------------------------------

def fetch_binance_klines(
    symbol: str,
    interval: str,
    limit: int = 300,
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance Futures public REST API."""
    url = f"{BINANCE_FAPI_BASE}/fapi/v1/klines"
    params = {"symbol": symbol.upper().strip(), "interval": interval, "limit": min(int(limit), 1500)}
    resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        return _empty_ohlcv_df()

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("timestamp", inplace=True)
    return _standardize_ohlcv(df)


def fetch_binance_flow(symbol: str, timeout: int = 10) -> Dict[str, Any]:
    """Fetch Open Interest and Funding Rate / Mark Price from Binance Futures."""
    sym = symbol.upper().strip()
    flow: Dict[str, Any] = {
        "symbol": sym,
        "source": "binance_futures",
        "open_interest": None,
        "open_interest_value_usd": None,
        "funding_rate": None,
        "funding_rate_pct": None,
        "mark_price": None,
        "index_price": None,
        "next_funding_time": None,
        "errors": [],
    }

    # Open Interest
    try:
        oi_resp = requests.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/openInterest",
            params={"symbol": sym},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        oi_resp.raise_for_status()
        oi_data = oi_resp.json()
        flow["open_interest"] = float(oi_data["openInterest"])
    except Exception as exc:
        flow["errors"].append(f"openInterest: {exc}")

    # Funding Rate & Mark/Index Price
    try:
        pi_resp = requests.get(
            f"{BINANCE_FAPI_BASE}/fapi/v1/premiumIndex",
            params={"symbol": sym},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        pi_resp.raise_for_status()
        pi_data = pi_resp.json()
        funding_rate = float(pi_data["lastFundingRate"])
        mark_price = float(pi_data["markPrice"])
        flow["funding_rate"] = funding_rate
        flow["funding_rate_pct"] = round(funding_rate * 100.0, 5)
        flow["mark_price"] = mark_price
        flow["index_price"] = float(pi_data["indexPrice"])
        if pi_data.get("nextFundingTime"):
            flow["next_funding_time"] = datetime.fromtimestamp(
                int(pi_data["nextFundingTime"]) / 1000.0, tz=timezone.utc
            ).isoformat()
        if flow["open_interest"] is not None:
            flow["open_interest_value_usd"] = round(flow["open_interest"] * mark_price, 2)
    except Exception as exc:
        flow["errors"].append(f"premiumIndex: {exc}")

    if not flow["errors"]:
        flow.pop("errors")
    return flow


# ------------------------------------------------------------------------------
# Twelve Data Spot Gold (XAU/USD) Primary Feed
# ------------------------------------------------------------------------------

def _get_twelvedata_api_key() -> str:
    """Read TWELVEDATA_API_KEY from environment, falling back to Streamlit st.secrets."""
    val = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if "TWELVEDATA_API_KEY" in st.secrets:
            return str(st.secrets["TWELVEDATA_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def fetch_twelvedata_candles(
    symbol: str,
    timeframe: str,
    count: int = 300,
    timeout: int = 12,
) -> pd.DataFrame:
    """
    Fetch OHLCV candles from Twelve Data REST API (e.g. spot XAU/USD).
    Uses lightweight outputsize (120 for 1d/1w, 300 for intraday) and enforces
    UTC timestamps sorted ascending (oldest -> newest).
    """
    api_key = _get_twelvedata_api_key()
    if not api_key:
        raise RuntimeError("TWELVEDATA_API_KEY is not configured in environment.")

    interval = TWELVEDATA_INTERVAL_MAP.get(timeframe)
    if not interval:
        raise ValueError(f"Unsupported Twelve Data timeframe: {timeframe}")

    max_size = 120 if timeframe in ("1d", "1w") else 300
    outputsize = min(int(count), max_size)
    url = f"{TWELVEDATA_BASE}/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "order": "ASC",
        "apikey": api_key,
    }
    resp = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict) or payload.get("status") == "error":
        code = payload.get("code", "?") if isinstance(payload, dict) else "?"
        msg = payload.get("message", "Unknown Twelve Data error") if isinstance(payload, dict) else str(payload)[:200]
        raise RuntimeError(f"Twelve Data error ({code}): {msg}")

    values = payload.get("values") or []
    if not values:
        raise RuntimeError(f"Twelve Data returned empty values for {symbol} {interval}.")

    records = []
    for row in values:
        records.append({
            "timestamp": row["datetime"],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row.get("volume", 0.0) or 0.0),
        })

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.set_index("timestamp", inplace=True)
    return _standardize_ohlcv(df)


# ------------------------------------------------------------------------------
# OANDA v20 Practice API & yfinance Fallback (Gold & US Indices)
# ------------------------------------------------------------------------------

def _get_oanda_base_url() -> str:
    env = os.getenv("OANDA_ENV", "practice").strip().lower()
    return OANDA_LIVE_BASE if env == "live" else OANDA_PRACTICE_BASE


def fetch_oanda_candles(
    instrument: str,
    timeframe: str,
    count: int = 300,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch OHLCV candles from OANDA v20 REST API (requires OANDA_API_KEY)."""
    api_key = os.getenv("OANDA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OANDA_API_KEY is not configured in environment.")

    granularity = OANDA_GRANULARITY_MAP.get(timeframe)
    if not granularity:
        raise ValueError(f"Unsupported OANDA timeframe: {timeframe}")

    url = f"{_get_oanda_base_url()}/v3/instruments/{instrument}/candles"
    headers = {**HTTP_HEADERS, "Authorization": f"Bearer {api_key}"}
    params = {
        "granularity": granularity,
        "count": min(int(count), 5000),
        "price": "M",
    }
    resp = requests.get(url, headers=headers, params=params, timeout=timeout)
    resp.raise_for_status()
    candles = resp.json().get("candles", [])
    if not candles:
        return _empty_ohlcv_df()

    records = []
    for c in candles:
        mid = c.get("mid", {})
        records.append({
            "timestamp": c["time"],
            "open": float(mid["o"]),
            "high": float(mid["h"]),
            "low": float(mid["l"]),
            "close": float(mid["c"]),
            "volume": float(c.get("volume", 0.0)),
        })

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.set_index("timestamp", inplace=True)
    return _standardize_ohlcv(df)


def fetch_yfinance_candles(
    ticker: str,
    timeframe: str,
    limit: int = 300,
) -> pd.DataFrame:
    """Fetch OHLCV candles via yfinance as a zero-key fallback for Gold/Indices."""
    cfg = YFINANCE_INTERVAL_MAP.get(timeframe)
    if not cfg:
        raise ValueError(f"Unsupported yfinance timeframe: {timeframe}")

    df = yf.download(
        tickers=ticker,
        period=cfg["period"],
        interval=cfg["interval"],
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    df = _standardize_ohlcv(df)
    if df.empty:
        return df

    if timeframe == "4h":
        df = _resample_to_4h(df)

    if limit and len(df) > limit:
        df = df.iloc[-int(limit):].copy()
    return df


# ------------------------------------------------------------------------------
# Unified Multi-Timeframe Fetcher
# ------------------------------------------------------------------------------

def resolve_tradfi_symbol(symbol: str) -> Dict[str, str]:
    """Resolve user-supplied TradFi symbol to both OANDA and yfinance identifiers."""
    key = symbol.strip().upper()
    if key in TRADFI_SYMBOL_MAP:
        return TRADFI_SYMBOL_MAP[key]
    return {"oanda": key, "yfinance": key, "label": key}


def fetch_multi_timeframe(
    symbol: str,
    limits: Optional[Dict[str, int]] = None,
    include_flow: bool = True,
) -> Dict[str, Any]:
    """
    Fetch synchronized OHLCV DataFrames across `1w`, `1d`, `4h`, `1h`, `15m`, `5m`
    plus automatically resampled `10m` candles.
    """
    sym = symbol.strip().upper()
    tf_limits = {**DEFAULT_LIMITS, **(limits or {})}
    crypto = is_crypto_symbol(sym)
    data_source = "binance_futures" if crypto else "yfinance"
    errors: Dict[str, str] = {}
    timeframes: Dict[str, pd.DataFrame] = {}

    if crypto:
        binance_failures = 0
        yf_crypto_ticker = CRYPTO_YFINANCE_MAP.get(
            sym, f"{sym[:-4]}-USD" if sym.endswith("USDT") else sym
        )
        for tf in BASE_TIMEFRAMES:
            try:
                timeframes[tf] = fetch_binance_klines(sym, tf, limit=tf_limits[tf])
            except Exception as exc:
                binance_failures += 1
                logger.warning(
                    "Binance fetch failed for %s %s (%s); falling back to yfinance (%s).",
                    sym, tf, exc, yf_crypto_ticker,
                )
                try:
                    timeframes[tf] = fetch_yfinance_candles(
                        yf_crypto_ticker, tf, limit=tf_limits[tf]
                    )
                    if data_source == "binance_futures":
                        data_source = "binance+yfinance_fallback"
                except Exception as yf_exc:
                    errors[tf] = f"binance: {exc}; yfinance: {yf_exc}"
                    timeframes[tf] = _empty_ohlcv_df()
        if binance_failures == len(BASE_TIMEFRAMES):
            data_source = "yfinance"
        flow = fetch_binance_flow(sym) if (include_flow and data_source != "yfinance") else {
            "symbol": sym,
            "source": data_source,
            "open_interest": None,
            "funding_rate": None,
            "funding_rate_pct": None,
            "note": "Binance Futures API unavailable (e.g., geo-blocked on cloud host); showing yfinance OHLCV.",
        }
    else:
        resolved = resolve_tradfi_symbol(sym)
        td_symbol = TWELVEDATA_SYMBOL_MAP.get(sym)
        td_key = _get_twelvedata_api_key()
        use_twelvedata = bool(td_symbol and td_key)
        oanda_key = os.getenv("OANDA_API_KEY", "").strip()
        use_oanda = bool(oanda_key) and not use_twelvedata
        used_unified = False

        if use_twelvedata:
            data_source = "twelvedata"
            td_failures = 0
            for tf in BASE_TIMEFRAMES:
                try:
                    tf_count = 120 if tf in ("1d", "1w") else min(int(tf_limits[tf]), 300)
                    timeframes[tf] = fetch_twelvedata_candles(
                        td_symbol, tf, count=tf_count
                    )
                except Exception as exc:
                    td_failures += 1
                    logger.warning(
                        "Twelve Data fetch failed for %s %s (%s); keeping unified source check.",
                        td_symbol, tf, exc,
                    )
                    errors[tf] = f"twelvedata: {exc}"
                    timeframes[tf] = _empty_ohlcv_df()
                    break
            if td_failures > 0:
                logger.warning(
                    "Falling back ALL timeframes of %s to unified yfinance ticker %s to prevent spot/futures basis mismatch.",
                    sym, resolved["yfinance"],
                )
                timeframes = {}
                use_twelvedata = False
                use_oanda = bool(oanda_key)
            else:
                used_unified = True

        if not used_unified and use_oanda:
            data_source = "oanda"
            oanda_failures = 0
            for tf in BASE_TIMEFRAMES:
                try:
                    timeframes[tf] = fetch_oanda_candles(
                        resolved["oanda"], tf, count=tf_limits[tf]
                    )
                except Exception as exc:
                    oanda_failures += 1
                    logger.warning(
                        "OANDA fetch failed for %s %s (%s); keeping unified source check.",
                        resolved["oanda"], tf, exc,
                    )
                    errors[tf] = f"oanda: {exc}"
                    timeframes[tf] = _empty_ohlcv_df()
            # Avoid mixing spot OANDA (XAU_USD) and futures yfinance (GC=F) prices across TFs:
            # if ANY timeframe fails on OANDA, re-fetch all timeframes from yfinance GC=F so
            # PDH/PDL and 1H/15m POIs align to the exact same ticker to the decimal.
            if oanda_failures > 0:
                logger.warning(
                    "Falling back ALL timeframes of %s to unified yfinance ticker %s to prevent spot/futures basis mismatch.",
                    sym, resolved["yfinance"],
                )
                data_source = "yfinance"
                use_oanda = False
                timeframes = {}
            else:
                used_unified = True

        if not used_unified:
            data_source = "yfinance"
            # Optimization: fetch 1h once and derive 4h cleanly via resampling
            yf_1h_cache: Optional[pd.DataFrame] = None
            for tf in BASE_TIMEFRAMES:
                try:
                    if tf == "4h":
                        if yf_1h_cache is None:
                            yf_1h_cache = fetch_yfinance_candles(
                                resolved["yfinance"], "1h", limit=max(tf_limits["1h"], tf_limits["4h"] * 4)
                            )
                        df_4h = _resample_to_4h(yf_1h_cache)
                        timeframes["4h"] = df_4h.iloc[-tf_limits["4h"]:].copy() if len(df_4h) > tf_limits["4h"] else df_4h
                    elif tf == "1h":
                        if yf_1h_cache is None:
                            yf_1h_cache = fetch_yfinance_candles(
                                resolved["yfinance"], "1h", limit=tf_limits["1h"]
                            )
                        timeframes["1h"] = (
                            yf_1h_cache.iloc[-tf_limits["1h"]:].copy()
                            if len(yf_1h_cache) > tf_limits["1h"]
                            else yf_1h_cache
                        )
                    else:
                        timeframes[tf] = fetch_yfinance_candles(
                            resolved["yfinance"], tf, limit=tf_limits[tf]
                        )
                except Exception as exc:
                    logger.warning("yfinance fetch failed for %s %s: %s", resolved["yfinance"], tf, exc)
                    errors[tf] = str(exc)
                    timeframes[tf] = _empty_ohlcv_df()

        flow = {
            "symbol": sym,
            "source": data_source,
            "open_interest": None,
            "funding_rate": None,
            "funding_rate_pct": None,
            "note": "Open Interest & Funding Rate are only published natively for Binance crypto perpetuals.",
        }

    # Always derive 10m candles from 5m OHLCV
    timeframes["10m"] = resample_to_10m(timeframes.get("5m", _empty_ohlcv_df()))

    result: Dict[str, Any] = {
        "symbol": sym,
        "asset_class": "crypto" if crypto else "tradfi",
        "data_source": data_source,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "timeframes": timeframes,
        "flow": flow,
    }
    if errors:
        result["errors"] = errors
    return result


# ------------------------------------------------------------------------------
# Macro & Crypto News via RSS (Strict High-Impact USD & BTC Filter)
# ------------------------------------------------------------------------------

def _is_global_cb_shock(text: str) -> bool:
    lower = f" {text.lower()} "
    return any(kw in lower for kw in GLOBAL_CB_SHOCK_KEYWORDS)


def _mentions_unrelated_currency_only(text: str) -> bool:
    upper = text.upper()
    has_unrelated = any(
        (f" {cur} " in f" {upper} ") or (f"{cur}/" in upper) or (f"/{cur}" in upper) or (f"[{cur}" in upper)
        for cur in UNRELATED_CURRENCIES
    )
    if not has_unrelated:
        return False
    lower = f" {text.lower()} "
    has_target_asset = any(tok in lower for tok in ("usd", "xau", "gold", "btc", "bitcoin", "fomc", "fed ", "powell"))
    return not has_target_asset


def _classify_headline_scope(title: str, summary: str, source: str) -> Optional[str]:
    """
    Return 'USD', 'BTC', 'GLOBAL_SHOCK', or None if the headline should be dropped.
    Drops all Low/Medium chatter and unrelated currencies unless tied to a global
    central bank shock.
    """
    combined = f"{title} {summary}".strip()
    lower = f" {combined.lower()} "

    if _is_global_cb_shock(combined):
        return "GLOBAL_SHOCK"

    if _mentions_unrelated_currency_only(combined):
        return None

    is_btc = any(kw in lower for kw in BTC_HIGH_IMPACT_KEYWORDS)
    is_usd = any(kw in lower for kw in USD_HIGH_IMPACT_KEYWORDS)

    if source == "CoinDesk":
        return "BTC" if is_btc else None

    if is_usd:
        return "USD"
    if is_btc and any(tok in lower for tok in ("bitcoin", "btc", "sec ", "cftc", "etf", "regulatory", "regulation")):
        return "BTC"
    return None


def _parse_ff_event_datetime_utc(date_str: str, time_str: str) -> Optional[str]:
    """Parse ForexFactory `<date>` (MM-DD-YYYY) and `<time>` (e.g. '8:30am') into UTC ISO-8601."""
    d = (date_str or "").strip()
    t = (time_str or "").strip().lower()
    if not d:
        return None
    if not t or t in ("all day", "tentative"):
        return None
    for fmt in ("%m-%d-%Y %I:%M%p", "%m-%d-%Y %H:%M", "%Y-%m-%d %I:%M%p", "%Y-%m-%d %H:%M"):
        try:
            dt_local = datetime.strptime(f"{d} {t}", fmt).replace(tzinfo=FF_TIMEZONE)
            return dt_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
    return None


def _parse_rss_datetime_utc(raw: str) -> Optional[str]:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass
    try:
        ts = pd.Timestamp(text)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return None


def _is_high_impact(text: str) -> bool:
    return _classify_headline_scope(text, "", "") is not None


def check_news_warning(
    news_items: Optional[List[Dict[str, Any]]],
    reference_time: Any = None,
    window_minutes: int = 30,
) -> Dict[str, Any]:
    """
    Return a structured warning dict whenever a High-Impact USD, BTC, or Global CB Shock
    event is scheduled within ±`window_minutes` (default 30 min) of `reference_time`.
    """
    if reference_time is None:
        ref_dt = datetime.now(timezone.utc)
    elif isinstance(reference_time, datetime):
        ref_dt = reference_time if reference_time.tzinfo is not None else reference_time.replace(tzinfo=timezone.utc)
        ref_dt = ref_dt.astimezone(timezone.utc)
    else:
        try:
            ts = pd.Timestamp(reference_time)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            ref_dt = ts.tz_convert("UTC").to_pydatetime()
        except Exception:
            ref_dt = datetime.now(timezone.utc)

    matched: List[Dict[str, Any]] = []
    window_sec = int(window_minutes) * 60

    for item in news_items or []:
        if not item.get("high_impact"):
            continue
        scope = str(item.get("asset_scope") or "").upper()
        if scope not in ("USD", "BTC", "GLOBAL_SHOCK"):
            continue
        sched_raw = item.get("scheduled_at") or item.get("published")
        iso = _parse_rss_datetime_utc(str(sched_raw)) if sched_raw else None
        if not iso:
            continue
        try:
            ev_dt = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        delta_sec = (ev_dt - ref_dt).total_seconds()
        if abs(delta_sec) <= window_sec:
            matched.append({
                "source": item.get("source"),
                "title": item.get("title"),
                "currency": item.get("currency") or scope,
                "scheduled_at": iso,
                "minutes_delta": round(delta_sec / 60.0, 1),
            })

    if not matched:
        return {
            "active": False,
            "window_minutes": int(window_minutes),
            "events": [],
            "summary": "",
        }

    matched.sort(key=lambda e: abs(e["minutes_delta"]))
    top = matched[0]
    rel = f"in {abs(top['minutes_delta']):.0f}m" if top["minutes_delta"] >= 0 else f"{abs(top['minutes_delta']):.0f}m ago"
    summary = f"High-impact {top['currency']} event {rel}: {top['title']}"
    return {
        "active": True,
        "window_minutes": int(window_minutes),
        "events": matched,
        "summary": summary,
    }


def get_macro_news(
    limit_per_feed: int = 8,
    max_total: int = 12,
    timeout: int = 8,
) -> List[Dict[str, Any]]:
    """
    Fetch ONLY High-Impact (Red-Folder) macro & crypto events affecting Gold (XAUUSD)
    and Bitcoin (BTCUSD):
    - ForexFactory: ONLY `High` impact `USD` events (or unrelated currencies if tied
      to a major global central bank shock). Drops all Low & Medium impact events.
    - CoinDesk / Investing.com: ONLY High-Impact USD/Gold or BTC/Crypto regulatory
      and macro headlines.
    """
    items: List[Dict[str, Any]] = []

    for feed_cfg in NEWS_FEEDS:
        name = feed_cfg["name"]
        url = feed_cfg["url"]
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)

            if name == "ForexFactory" and not parsed.entries:
                # ForexFactory weekly calendar is custom XML (<event> tags)
                import xml.etree.ElementTree as ET

                root = ET.fromstring(resp.content)
                count = 0
                for ev in root.findall("event"):
                    impact = (ev.findtext("impact") or "").strip()
                    if impact.lower() != "high":
                        continue
                    title = (ev.findtext("title") or "").strip()
                    country = (ev.findtext("country") or "").strip().upper()
                    if country != "USD" and not _is_global_cb_shock(title):
                        continue
                    date_str = (ev.findtext("date") or "").strip()
                    time_str = (ev.findtext("time") or "").strip()
                    forecast = (ev.findtext("forecast") or "").strip()
                    previous = (ev.findtext("previous") or "").strip()
                    scheduled_at = _parse_ff_event_datetime_utc(date_str, time_str)
                    items.append({
                        "source": name,
                        "title": f"[{country} HIGH] {title}",
                        "currency": country,
                        "impact": "High",
                        "asset_scope": "USD" if country == "USD" else "GLOBAL_SHOCK",
                        "published": f"{date_str} {time_str}".strip(),
                        "scheduled_at": scheduled_at,
                        "summary": f"Forecast: {forecast or 'N/A'} | Previous: {previous or 'N/A'}",
                        "link": ev.findtext("url") or url,
                        "high_impact": True,
                    })
                    count += 1
                    if count >= limit_per_feed:
                        break
                continue

            count = 0
            for entry in parsed.entries:
                title = (entry.get("title") or "").strip()
                summary = (entry.get("summary") or "").strip()
                scope = _classify_headline_scope(title, summary, name)
                if scope is None:
                    continue
                published = (entry.get("published") or entry.get("updated") or "").strip()
                scheduled_at = _parse_rss_datetime_utc(published)
                link = (entry.get("link") or url).strip()
                items.append({
                    "source": name,
                    "title": title,
                    "currency": scope,
                    "impact": "High",
                    "asset_scope": scope,
                    "published": published,
                    "scheduled_at": scheduled_at,
                    "summary": summary[:280],
                    "link": link,
                    "high_impact": True,
                })
                count += 1
                if count >= limit_per_feed:
                    break
        except Exception as exc:
            logger.debug("Feed %s skipped: %s", name, exc)

    # Prioritize scheduled ForexFactory USD Red-Folder events first
    items.sort(key=lambda x: (x["source"] != "ForexFactory", x.get("scheduled_at") or "9999"))
    return items[:max_total]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=== Testing data_fetcher.py ===")
    sample = fetch_multi_timeframe("BTCUSDT", limits={"1w": 20, "1d": 30, "4h": 40, "1h": 50, "15m": 50, "5m": 60})
    print(f"Symbol: {sample['symbol']} | Source: {sample['data_source']}")
    for tf, df in sample["timeframes"].items():
        print(f"  {tf:>3}: {len(df):>3} candles | last close = {df['close'].iloc[-1] if not df.empty else 'EMPTY'}")
    print(f"Flow: {sample['flow']}")
    news = get_macro_news(limit_per_feed=3, max_total=6)
    print(f"News items fetched: {len(news)}")
    for n in news[:3]:
        print(f"  [{n['source']}] {n['title']}")
