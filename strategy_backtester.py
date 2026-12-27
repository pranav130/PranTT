"""
Phase 4: ICT/SMC Strategy Backtester (`backtesting.py`) & Watchlist Manager.

Encodes your deterministic Order Block tap + LTF displacement (+ optional MSS)
rules into a `backtesting.py` Strategy class so you can evaluate historical
Win Rate, Profit Factor, Max Drawdown, and Equity Curve on any futures symbol.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
try:
    from backtesting.lib import FractionalBacktest
except ImportError:
    FractionalBacktest = Backtest

from data_fetcher import fetch_multi_timeframe
from smc_detector import (
    ATR_PERIOD,
    DISPLACEMENT_ATR_MULT,
    DISPLACEMENT_BODY_RATIO,
    compute_atr,
    detect_displacement_and_fvg,
    detect_order_blocks,
)

PROJECT_DIR = Path(__file__).resolve().parent
WATCHLIST_PATH = PROJECT_DIR / "watchlist.json"
DEFAULT_WATCHLIST = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "GC=F", "NQ=F"]


# ------------------------------------------------------------------------------
# Watchlist Persistence (`watchlist.json`)
# ------------------------------------------------------------------------------

def load_watchlist() -> List[str]:
    if not WATCHLIST_PATH.exists():
        save_watchlist(DEFAULT_WATCHLIST)
        return list(DEFAULT_WATCHLIST)
    try:
        data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            cleaned = [str(s).strip().upper() for s in data if str(s).strip()]
            return cleaned or list(DEFAULT_WATCHLIST)
    except Exception:
        pass
    return list(DEFAULT_WATCHLIST)


def save_watchlist(symbols: List[str]) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    for s in symbols:
        sym = str(s).strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    WATCHLIST_PATH.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    return cleaned


# ------------------------------------------------------------------------------
# Precompute Causal ICT/SMC Entry Signals on LTF DataFrame
# ------------------------------------------------------------------------------

def build_signal_frame(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    atr_mult: float = DISPLACEMENT_ATR_MULT,
    body_ratio: float = DISPLACEMENT_BODY_RATIO,
    require_mss: bool = False,
    swing_lookback: int = 8,
    tap_window: int = 12,
) -> pd.DataFrame:
    """
    Create a causal (no look-ahead) `backtesting.py`-ready DataFrame with:
    - Open, High, Low, Close, Volume
    - BullSignal / BearSignal (1 when price tapped an already-confirmed active HTF OB
      and LTF printed displacement [+ optional MSS body close])
    - StopLevel (distal edge of the trigger leg / OB)
    """
    if ltf_df is None or ltf_df.empty:
        return pd.DataFrame()

    df = ltf_df.copy().sort_index()
    # Strip timezone for clean backtesting.py / bokeh plotting
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    htf = htf_df.copy().sort_index() if htf_df is not None and not htf_df.empty else pd.DataFrame()
    if not htf.empty and htf.index.tz is not None:
        htf.index = htf.index.tz_convert("UTC").tz_localize(None)

    # Precompute HTF Order Blocks and the earliest timestamp they are known (causal!)
    htf_obs_causal: List[Dict[str, Any]] = []
    if len(htf) >= ATR_PERIOD + 6:
        disp_fvg = detect_displacement_and_fvg(
            htf, atr_mult=atr_mult, body_ratio_thresh=body_ratio
        )
        raw_obs = detect_order_blocks(htf, disp_fvg_result=disp_fvg)
        for ob in raw_obs:
            avail_ts = pd.Timestamp(ob["fvg_timestamp"])
            if avail_ts.tzinfo is not None:
                avail_ts = avail_ts.tz_convert("UTC").tz_localize(None)
            mit_ts = None
            if ob.get("mitigated_at"):
                mit_ts = pd.Timestamp(ob["mitigated_at"])
                if mit_ts.tzinfo is not None:
                    mit_ts = mit_ts.tz_convert("UTC").tz_localize(None)
            htf_obs_causal.append({
                "direction": ob["direction"],
                "top": float(ob["top"]),
                "bottom": float(ob["bottom"]),
                "distal": float(ob["distal_edge"]),
                "avail_ts": avail_ts,
                "mit_ts": mit_ts,
            })

    atr = compute_atr(df, period=ATR_PERIOD).to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    times = df.index

    n = len(df)
    bull_sig = np.zeros(n, dtype=int)
    bear_sig = np.zeros(n, dtype=int)
    stop_lvl = np.full(n, np.nan, dtype=float)

    for i in range(max(ATR_PERIOD + 2, swing_lookback + 1), n):
        a = atr[i]
        if math.isnan(a) or a <= 0:
            continue

        body = abs(closes[i] - opens[i])
        rng = max(highs[i] - lows[i], 1e-12)
        if not (body > atr_mult * a and (body / rng) > body_ratio):
            continue

        direction = "BULLISH" if closes[i] > opens[i] else "BEARISH"
        ts = times[i]

        # Optional MSS: full candle body close beyond recent opposing swing high/low
        if require_mss:
            if direction == "BULLISH":
                prior_high = float(np.max(highs[i - swing_lookback : i]))
                if closes[i] <= prior_high:
                    continue
            else:
                prior_low = float(np.min(lows[i - swing_lookback : i]))
                if closes[i] >= prior_low:
                    continue

        # Check whether price tapped an active, already-known HTF OB in `tap_window`
        win_start = max(0, i - tap_window)
        win_low = float(np.min(lows[win_start : i + 1]))
        win_high = float(np.max(highs[win_start : i + 1]))

        matched_ob = None
        for ob in htf_obs_causal:
            if ob["direction"] != direction:
                continue
            if ts < ob["avail_ts"]:
                continue
            if ob["mit_ts"] is not None and ts >= ob["mit_ts"]:
                continue
            if win_low <= ob["top"] and win_high >= ob["bottom"]:
                matched_ob = ob
                break

        if matched_ob is not None:
            if direction == "BULLISH":
                bull_sig[i] = 1
                stop_lvl[i] = min(win_low, matched_ob["distal"])
            else:
                bear_sig[i] = 1
                stop_lvl[i] = max(win_high, matched_ob["distal"])

    out = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": df["volume"].to_numpy(dtype=float),
            "BullSignal": bull_sig,
            "BearSignal": bear_sig,
            "StopLevel": stop_lvl,
        },
        index=times,
    )
    return out


# ------------------------------------------------------------------------------
# Backtesting.py Strategy Class
# ------------------------------------------------------------------------------

class ICTSMCStrategy(Strategy):
    """
    Executes OB Tap + LTF Displacement (+ optional MSS) entries with fixed R:R
    targets and structural Stop-Loss invalidation.
    """

    rr_ratio: float = 2.0
    sl_buffer_pct: float = 0.001  # 0.10% cushion beyond structural extreme
    max_risk_pct: float = 0.05    # skip outlier stops > 5% away
    skip_reasons: Dict[str, int] = {}

    def init(self) -> None:
        self.bull = self.I(lambda x: x, self.data.BullSignal, plot=False)
        self.bear = self.I(lambda x: x, self.data.BearSignal, plot=False)
        self.stop_delta = self.I(lambda x: x, self.data.StopDeltaPct, plot=False)

    def _record_skip(self, reason: str) -> None:
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1

    def next(self) -> None:
        has_bull = int(self.bull[-1]) == 1
        has_bear = int(self.bear[-1]) == 1
        if not has_bull and not has_bear:
            return

        if self.position:
            self._record_skip("already_in_position")
            return

        price = float(self.data.Close[-1])
        delta_pct = float(self.stop_delta[-1]) if not np.isnan(self.stop_delta[-1]) else np.nan
        if np.isnan(delta_pct):
            self._record_skip("missing_stop_level")
            return

        if has_bull:
            if delta_pct <= 0:
                self._record_skip("invalid_stop_distance")
                return
            sl = price * (1.0 - delta_pct) * (1.0 - self.sl_buffer_pct)
            risk = price - sl
            if risk <= 0:
                self._record_skip("invalid_stop_distance")
            elif (risk / price) > self.max_risk_pct:
                self._record_skip(f"stop_exceeds_{int(self.max_risk_pct * 100)}pct_max_risk")
            else:
                tp = price + risk * self.rr_ratio
                self.buy(sl=sl, tp=tp)

        elif has_bear:
            bear_pct = -delta_pct
            if bear_pct <= 0:
                self._record_skip("invalid_stop_distance")
                return
            sl = price * (1.0 + bear_pct) * (1.0 + self.sl_buffer_pct)
            risk = sl - price
            if risk <= 0:
                self._record_skip("invalid_stop_distance")
            elif (risk / price) > self.max_risk_pct:
                self._record_skip(f"stop_exceeds_{int(self.max_risk_pct * 100)}pct_max_risk")
            else:
                tp = price - risk * self.rr_ratio
                self.sell(sl=sl, tp=tp)


# ------------------------------------------------------------------------------
# Runner Function
# ------------------------------------------------------------------------------

def run_smc_backtest(
    symbol: str,
    mode: str = "INTRADAY",
    atr_mult: float = DISPLACEMENT_ATR_MULT,
    body_ratio: float = DISPLACEMENT_BODY_RATIO,
    rr_ratio: float = 2.0,
    require_mss: bool = False,
    initial_cash: float = 10_000.0,
    commission: float = 0.0004,
    ltf_bars: int = 2400,
    htf_bars: int = 600,
    market_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fetch historical candles (or reuse `market_data`), build causal OB+LTF signals,
    and run `backtesting.py` for either `INTRADAY` (1H OB -> 15m) or `SWING` (4H OB -> 15m).
    """
    norm_mode = mode.strip().upper()
    htf_tf = "1h" if norm_mode == "INTRADAY" else "4h"
    ltf_tf = "15m"

    if market_data is None:
        market_data = fetch_multi_timeframe(
            symbol,
            limits={"1w": 60, "1d": 120, "4h": htf_bars, "1h": htf_bars, "15m": ltf_bars, "5m": 120},
            include_flow=False,
        )

    ltf_df = market_data.get("timeframes", {}).get(ltf_tf, pd.DataFrame())
    htf_df = market_data.get("timeframes", {}).get(htf_tf, pd.DataFrame())

    if ltf_df is None or len(ltf_df) < 50:
        return {"error": f"Insufficient {ltf_tf} data for {symbol} backtest ({len(ltf_df) if ltf_df is not None else 0} bars)."}

    sig_df = build_signal_frame(
        ltf_df=ltf_df,
        htf_df=htf_df,
        atr_mult=atr_mult,
        body_ratio=body_ratio,
        require_mss=require_mss,
    )

    total_signals = int(sig_df["BullSignal"].sum() + sig_df["BearSignal"].sum())

    # Dimensionless signed distance to stop so FractionalBacktest price scaling never corrupts risk math
    sig_df = sig_df.copy()
    sig_df["StopDeltaPct"] = (
        (sig_df["Close"] - sig_df["StopLevel"]) / sig_df["Close"].replace(0, np.nan)
    )

    # Shared mutable dict so FractionalBacktest subclasses report back cleanly
    skip_log: Dict[str, int] = {}

    class ConfiguredICTStrategy(ICTSMCStrategy):
        pass

    ConfiguredICTStrategy.rr_ratio = float(rr_ratio)
    ConfiguredICTStrategy.skip_reasons = skip_log

    bt_cls = FractionalBacktest if FractionalBacktest is not Backtest else Backtest
    bt = bt_cls(
        sig_df,
        ConfiguredICTStrategy,
        cash=float(initial_cash),
        commission=float(commission),
        exclusive_orders=True,
        trade_on_close=True,
    )
    stats = bt.run()

    def _safe_num(key: str, default: float = 0.0) -> float:
        val = stats.get(key, default)
        try:
            f = float(val)
            return default if (math.isnan(f) or math.isinf(f)) else round(f, 2)
        except (TypeError, ValueError):
            return default

    equity_curve = stats["_equity_curve"][["Equity"]].copy() if "_equity_curve" in stats else pd.DataFrame()
    trades_df = stats["_trades"].copy() if "_trades" in stats else pd.DataFrame()

    return {
        "symbol": symbol.upper(),
        "data_source": market_data.get("data_source", "unknown"),
        "mode": norm_mode,
        "htf_tf": htf_tf,
        "ltf_tf": ltf_tf,
        "bars_tested": int(len(sig_df)),
        "signals_detected": total_signals,
        "skip_reasons": dict(skip_log),
        "return_pct": _safe_num("Return [%]"),
        "win_rate_pct": _safe_num("Win Rate [%]"),
        "profit_factor": _safe_num("Profit Factor"),
        "max_drawdown_pct": _safe_num("Max. Drawdown [%]"),
        "sharpe_ratio": _safe_num("Sharpe Ratio"),
        "num_trades": int(_safe_num("# Trades", 0)),
        "avg_trade_pct": _safe_num("Avg. Trade [%]"),
        "equity_curve": equity_curve,
        "trades": trades_df,
    }


if __name__ == "__main__":
    print("=== Smoke testing strategy_backtester.py on BTCUSDT ===")
    res = run_smc_backtest("BTCUSDT", mode="INTRADAY", ltf_bars=500, htf_bars=250)
    if "error" in res:
        print("Error:", res["error"])
    else:
        for k in ("symbol", "mode", "bars_tested", "signals_detected", "num_trades", "win_rate_pct", "profit_factor", "max_drawdown_pct", "return_pct"):
            print(f"  {k}: {res[k]}")
