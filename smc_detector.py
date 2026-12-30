"""
Phase 2: Deterministic ICT / SMC Market Structure Engine.

Mathematically detects institutional price-action structures across
`1w`, `1d`, `4h`, `1h`, `15m`, and `10m` OHLCV DataFrames:
1. Liquidity Levels (`detect_liquidity`):
   - PWH / PWL from `1w` candles and PDH / PDL from `1d` candles (plus sweep status).
   - Unmitigated fractal swing highs/lows (3-candle pivots) on `1w`, `1d`, `4h`, `1h`.
   - Equal Highs / Equal Lows (EQH / EQL) within 0.05% tolerance.
2. Displacement & Fair Value Gaps (`detect_displacement_and_fvg`):
   - Wilder's ATR(14). Displacement when abs(close - open) > 1.5 * ATR(14)
     AND body-to-range ratio > 0.65.
   - 3-candle Bullish FVG (low[i] > high[i-2]) & Bearish FVG (high[i] < low[i-2])
     with mitigation tracking.
3. Order Blocks (`detect_order_blocks`):
   - Last opposite-colored candle immediately preceding a confirmed
     Displacement + FVG leg on `1w`, `1d`, `4h`, `1h`.
   - ACTIVE only if price has NOT closed past its distal edge.
   - Tracks 50% mean threshold violation & `is_price_inside_ob`.
4. Lower-Timeframe Trigger (`detect_ltf_trigger`):
   - On `15m` and `10m`, checks if price recently tapped an active `1h` OB (Intraday)
     or `4h` OB (Swing), and detects LTF Displacement and MSS (full body close beyond
     the most recent opposing internal swing high/low).
5. Unified `analyze_all_timeframes(symbol)` returning a clean JSON-serializable dict.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_fetcher import fetch_multi_timeframe
import shadow_logger

# ------------------------------------------------------------------------------
# Configuration Defaults
# ------------------------------------------------------------------------------

ATR_PERIOD = 14
DISPLACEMENT_ATR_MULT = 1.5
DISPLACEMENT_BODY_RATIO = 0.65
# Post-sweep / FVG-backed 1H/4H expansion leg thresholds (catches valid continuation
# OBs higher up in a leg when prior volatility inflates ATR(14))
EXPANSION_FVG_ATR_MULT = 0.85
EXPANSION_FVG_BODY_RATIO = 0.60
TWO_BAR_EXPANSION_ATR_MULT = 1.2
EQ_TOLERANCE = 0.0005  # 0.05% tolerance for Equal Highs / Equal Lows
HTF_OB_TIMEFRAMES = ("1w", "1d", "4h", "1h")
LIQUIDITY_TIMEFRAMES = ("1w", "1d", "4h", "1h")
OB_FVG_LOOKAHEAD = 2      # FVG may complete on displacement bar or up to +2 bars after
OB_SEARCH_LOOKBACK = 4    # Look back up to 4 bars for the last opposite-colored candle
LTF_TAP_LOOKBACK = 24     # Recent LTF candles scanned for an OB tap
LTF_SWEEP_LOOKBACK = 5    # Recent HTF candles scanned for PDH/PDL or PWH/PWL sweeps
MIN_TARGET_RR = 3.0


# ------------------------------------------------------------------------------
# Numeric / JSON Helpers
# ------------------------------------------------------------------------------

def _py_float(value: Any, ndigits: Optional[int] = None) -> Optional[float]:
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return round(val, ndigits) if ndigits is not None else val


def _ts_str(ts: Any) -> Optional[str]:
    if ts is None:
        return None
    if isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC").isoformat()
    return str(ts)


def _price_decimals(price: float) -> int:
    if price <= 0:
        return 4
    if price >= 1000:
        return 2
    if price >= 10:
        return 3
    if price >= 1:
        return 4
    return 6


# ------------------------------------------------------------------------------
# Indicators & Core Pivots
# ------------------------------------------------------------------------------

def compute_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    """Compute Wilder's ATR(14) on a standardized OHLCV DataFrame."""
    if df is None or df.empty:
        return pd.Series(dtype=float)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _find_fractal_pivots(df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Detect 3-candle fractal swing highs and swing lows.
    - Swing High at i: high[i] > high[i-1] and high[i] > high[i+1]
    - Swing Low  at i: low[i]  < low[i-1]  and low[i]  < low[i+1]
    Returns (swing_highs, swing_lows) with positional index, timestamp, and price.
    """
    highs: List[Dict[str, Any]] = []
    lows: List[Dict[str, Any]] = []
    if df is None or len(df) < 3:
        return highs, lows

    h_arr = df["high"].to_numpy(dtype=float)
    l_arr = df["low"].to_numpy(dtype=float)
    idx = df.index

    for i in range(1, len(df) - 1):
        if h_arr[i] > h_arr[i - 1] and h_arr[i] > h_arr[i + 1]:
            highs.append({"index": i, "timestamp": idx[i], "price": float(h_arr[i])})
        if l_arr[i] < l_arr[i - 1] and l_arr[i] < l_arr[i + 1]:
            lows.append({"index": i, "timestamp": idx[i], "price": float(l_arr[i])})

    return highs, lows


def _detect_equal_levels(
    levels: List[Dict[str, Any]],
    kind: str,
    timeframe: str,
    tolerance: float = EQ_TOLERANCE,
    decimals: int = 2,
) -> List[Dict[str, Any]]:
    """Cluster unmitigated swing highs/lows within `tolerance` (0.05% default) into EQH/EQL."""
    clusters: List[Dict[str, Any]] = []
    used = set()
    for i in range(len(levels)):
        if i in used:
            continue
        p1 = levels[i]["price"]
        group = [levels[i]]
        for j in range(i + 1, len(levels)):
            if j in used:
                continue
            p2 = levels[j]["price"]
            denom = max(abs(p1), abs(p2), 1e-12)
            if abs(p1 - p2) / denom <= tolerance:
                group.append(levels[j])
                used.add(j)
        if len(group) >= 2:
            used.add(i)
            avg_price = sum(g["price"] for g in group) / len(group)
            clusters.append({
                "type": kind,
                "timeframe": timeframe,
                "price": _py_float(avg_price, decimals),
                "touches": len(group),
                "timestamps": [_ts_str(g["timestamp"]) for g in group],
            })
    return clusters


# ------------------------------------------------------------------------------
# 1. Liquidity Levels (PWH/PWL, PDH/PDL, Unmitigated 3-bar Fractals, EQH/EQL)
# ------------------------------------------------------------------------------

def _extract_prev_period_hl(
    df: pd.DataFrame,
    high_label: str,
    low_label: str,
    decimals: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if df is None or len(df) < 2:
        return None, None

    prev_bar = df.iloc[-2]
    curr_bar = df.iloc[-1]
    prev_ts = _ts_str(df.index[-2])

    prev_high = float(prev_bar["high"])
    prev_low = float(prev_bar["low"])
    curr_high = float(curr_bar["high"])
    curr_low = float(curr_bar["low"])
    curr_close = float(curr_bar["close"])

    high_swept = curr_high > prev_high
    low_swept = curr_low < prev_low

    high_info = {
        "label": high_label,
        "price": _py_float(prev_high, decimals),
        "timestamp": prev_ts,
        "swept_by_current": bool(high_swept),
        "rejected_back_inside": bool(high_swept and curr_close < prev_high),
    }
    low_info = {
        "label": low_label,
        "price": _py_float(prev_low, decimals),
        "timestamp": prev_ts,
        "swept_by_current": bool(low_swept),
        "rejected_back_inside": bool(low_swept and curr_close > prev_low),
    }
    return high_info, low_info


def detect_liquidity(
    timeframes: Dict[str, pd.DataFrame],
    current_price: Optional[float] = None,
    max_pools_per_side: int = 8,
) -> Dict[str, Any]:
    """
    Detect:
    - PWH / PWL from `1w` candles
    - PDH / PDL from `1d` candles
    - Unmitigated 3-candle fractal swing highs/lows on `1w`, `1d`, `4h`, `1h`
    - Equal Highs / Equal Lows (EQH/EQL within 0.05%)
    - Recent liquidity sweeps on `1d` and `1w` for HTF bias alignment
    """
    if current_price is None:
        for tf in ("5m", "10m", "15m", "1h", "4h", "1d", "1w"):
            df_ref = timeframes.get(tf)
            if df_ref is not None and not df_ref.empty:
                current_price = float(df_ref["close"].iloc[-1])
                break
    current_price = float(current_price or 0.0)
    decimals = _price_decimals(current_price)

    pwh, pwl = _extract_prev_period_hl(timeframes.get("1w", pd.DataFrame()), "PWH", "PWL", decimals)
    pdh, pdl = _extract_prev_period_hl(timeframes.get("1d", pd.DataFrame()), "PDH", "PDL", decimals)

    pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    equal_levels: List[Dict[str, Any]] = []

    for tf in LIQUIDITY_TIMEFRAMES:
        df = timeframes.get(tf)
        if df is None or len(df) < 3:
            pools[tf] = {"bsl_highs": [], "ssl_lows": []}
            continue

        h_arr = df["high"].to_numpy(dtype=float)
        l_arr = df["low"].to_numpy(dtype=float)
        swing_highs, swing_lows = _find_fractal_pivots(df)

        # Keep only unmitigated highs/lows (never swept by a subsequent candle wick)
        unmit_highs_raw: List[Dict[str, Any]] = []
        for sh in swing_highs:
            idx = sh["index"]
            if idx + 1 >= len(df) or float(np.max(h_arr[idx + 1:])) < sh["price"]:
                unmit_highs_raw.append(sh)

        unmit_lows_raw: List[Dict[str, Any]] = []
        for sl in swing_lows:
            idx = sl["index"]
            if idx + 1 >= len(df) or float(np.min(l_arr[idx + 1:])) > sl["price"]:
                unmit_lows_raw.append(sl)

        equal_levels.extend(_detect_equal_levels(unmit_highs_raw, "EQH", tf, EQ_TOLERANCE, decimals))
        equal_levels.extend(_detect_equal_levels(unmit_lows_raw, "EQL", tf, EQ_TOLERANCE, decimals))

        # Sort nearest to current price
        bsl_sorted = sorted(unmit_highs_raw, key=lambda x: abs(x["price"] - current_price))[:max_pools_per_side]
        ssl_sorted = sorted(unmit_lows_raw, key=lambda x: abs(x["price"] - current_price))[:max_pools_per_side]

        pools[tf] = {
            "bsl_highs": [
                {
                    "type": "BSL",
                    "timeframe": tf,
                    "price": _py_float(p["price"], decimals),
                    "timestamp": _ts_str(p["timestamp"]),
                    "distance_pct": _py_float(((p["price"] - current_price) / current_price) * 100, 3)
                    if current_price else None,
                }
                for p in bsl_sorted
            ],
            "ssl_lows": [
                {
                    "type": "SSL",
                    "timeframe": tf,
                    "price": _py_float(p["price"], decimals),
                    "timestamp": _ts_str(p["timestamp"]),
                    "distance_pct": _py_float(((p["price"] - current_price) / current_price) * 100, 3)
                    if current_price else None,
                }
                for p in ssl_sorted
            ],
        }

    # Detect recent HTF sweeps (on 1d and 1w)
    recent_sweeps: List[Dict[str, Any]] = []
    for tf, label_hi, label_lo in (("1d", "PDH", "PDL"), ("1w", "PWH", "PWL")):
        df = timeframes.get(tf)
        if df is None or len(df) < 3:
            continue
        start_i = max(1, len(df) - LTF_SWEEP_LOOKBACK)
        for i in range(start_i, len(df)):
            bar = df.iloc[i]
            prev = df.iloc[i - 1]
            hi = float(bar["high"])
            lo = float(bar["low"])
            cl = float(bar["close"])
            prev_hi = float(prev["high"])
            prev_lo = float(prev["low"])
            ts = _ts_str(df.index[i])
            if hi > prev_hi and cl < prev_hi:
                recent_sweeps.append({
                    "timeframe": tf,
                    "type": "BSL_SWEEP",
                    "level_name": f"prior_{tf}_high" if i < len(df) - 1 else label_hi,
                    "swept_level": _py_float(prev_hi, decimals),
                    "sweep_extreme": _py_float(hi, decimals),
                    "close": _py_float(cl, decimals),
                    "bias_implication": "BEARISH",
                    "timestamp": ts,
                })
            if lo < prev_lo and cl > prev_lo:
                recent_sweeps.append({
                    "timeframe": tf,
                    "type": "SSL_SWEEP",
                    "level_name": f"prior_{tf}_low" if i < len(df) - 1 else label_lo,
                    "swept_level": _py_float(prev_lo, decimals),
                    "sweep_extreme": _py_float(lo, decimals),
                    "close": _py_float(cl, decimals),
                    "bias_implication": "BULLISH",
                    "timestamp": ts,
                })

    return {
        "pwh": pwh,
        "pwl": pwl,
        "pdh": pdh,
        "pdl": pdl,
        "pools": pools,
        "equal_levels": equal_levels,
        "recent_sweeps": recent_sweeps,
    }


# ------------------------------------------------------------------------------
# 2. Displacement & Fair Value Gaps (FVG)
# ------------------------------------------------------------------------------

def detect_displacement_and_fvg(
    df: pd.DataFrame,
    timeframe: str = "",
    atr_mult: float = DISPLACEMENT_ATR_MULT,
    body_ratio_thresh: float = DISPLACEMENT_BODY_RATIO,
    atr_period: int = ATR_PERIOD,
) -> Dict[str, Any]:
    """
    Detect:
    - ATR(14)
    - Displacement candles: abs(close - open) > 1.5 * ATR(14) AND body/range > 0.65
    - 3-candle Bullish FVGs (low[i] > high[i-2]) and Bearish FVGs (high[i] < low[i-2]),
      tracking whether each FVG is still unmitigated.
    """
    if df is None or len(df) < atr_period + 3:
        return {
            "timeframe": timeframe,
            "atr14": None,
            "displacements": [],
            "fvgs": [],
            "active_fvgs": [],
        }

    atr = compute_atr(df, period=atr_period)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)
    idx = df.index
    decimals = _price_decimals(float(closes[-1]))

    # Compute FVGs first so expansion-leg displacements can be confirmed by a same-dir FVG
    fvgs: List[Dict[str, Any]] = []
    for i in range(2, len(df)):
        fvg_type: Optional[str] = None
        top = 0.0
        bottom = 0.0

        # Bullish FVG: candle[i].low > candle[i-2].high
        if lows[i] > highs[i - 2]:
            fvg_type = "BULLISH"
            bottom = float(highs[i - 2])
            top = float(lows[i])
        # Bearish FVG: candle[i].high < candle[i-2].low
        elif highs[i] < lows[i - 2]:
            fvg_type = "BEARISH"
            bottom = float(highs[i])
            top = float(lows[i - 2])

        if not fvg_type:
            continue

        gap_size = max(top - bottom, 1e-12)
        mitigated = False
        fill_pct = 0.0
        mitigated_at: Optional[str] = None

        if i + 1 < len(df):
            for j in range(i + 1, len(df)):
                if fvg_type == "BULLISH":
                    if lows[j] < top:
                        depth = min(top - lows[j], gap_size)
                        fill_pct = max(fill_pct, (depth / gap_size) * 100.0)
                    if lows[j] <= bottom:
                        mitigated = True
                        mitigated_at = _ts_str(idx[j])
                        fill_pct = 100.0
                        break
                else:
                    if highs[j] > bottom:
                        depth = min(highs[j] - bottom, gap_size)
                        fill_pct = max(fill_pct, (depth / gap_size) * 100.0)
                    if highs[j] >= top:
                        mitigated = True
                        mitigated_at = _ts_str(idx[j])
                        fill_pct = 100.0
                        break

        fvgs.append({
            "index": i,
            "middle_index": i - 1,
            "timestamp": _ts_str(idx[i]),
            "direction": fvg_type,
            "top": _py_float(top, decimals),
            "bottom": _py_float(bottom, decimals),
            "midpoint": _py_float((top + bottom) / 2.0, decimals),
            "size": _py_float(gap_size, decimals),
            "mitigated": bool(mitigated),
            "fill_pct": _py_float(fill_pct, 1),
            "mitigated_at": mitigated_at,
        })

    fvg_mid_by_dir: Dict[str, set] = {"BULLISH": set(), "BEARISH": set()}
    for f in fvgs:
        fvg_mid_by_dir[f["direction"]].add(f["middle_index"])

    def _has_nearby_fvg(bar_i: int, direction: str) -> bool:
        mids = fvg_mid_by_dir[direction]
        return any((bar_i + off) in mids for off in (-1, 0, 1, 2))

    displacements: List[Dict[str, Any]] = []
    for i in range(len(df)):
        atr_val = atr_arr[i]
        if math.isnan(atr_val) or atr_val <= 0:
            continue
        body = abs(closes[i] - opens[i])
        candle_range = max(highs[i] - lows[i], 1e-12)
        body_ratio = body / candle_range
        direction = "BULLISH" if closes[i] > opens[i] else "BEARISH"

        is_std_disp = body > atr_mult * atr_val and body_ratio > body_ratio_thresh
        is_fvg_expansion = (
            timeframe in HTF_OB_TIMEFRAMES
            and body >= EXPANSION_FVG_ATR_MULT * atr_val
            and body_ratio >= EXPANSION_FVG_BODY_RATIO
            and _has_nearby_fvg(i, direction)
        )
        is_two_bar_exp = False
        if not is_std_disp and not is_fvg_expansion and timeframe in HTF_OB_TIMEFRAMES and i >= 1:
            same_dir_prev = (
                (direction == "BULLISH" and closes[i - 1] > opens[i - 1])
                or (direction == "BEARISH" and closes[i - 1] < opens[i - 1])
            )
            if same_dir_prev:
                leg_body = abs(closes[i] - opens[i - 1])
                if leg_body >= TWO_BAR_EXPANSION_ATR_MULT * atr_val and _has_nearby_fvg(i, direction):
                    is_two_bar_exp = True

        if is_std_disp or is_fvg_expansion or is_two_bar_exp:
            disp_kind = (
                "STANDARD"
                if is_std_disp
                else ("FVG_EXPANSION" if is_fvg_expansion else "TWO_BAR_EXPANSION")
            )
            displacements.append({
                "index": i,
                "timestamp": _ts_str(idx[i]),
                "direction": direction,
                "displacement_type": disp_kind,
                "open": _py_float(opens[i], decimals),
                "high": _py_float(highs[i], decimals),
                "low": _py_float(lows[i], decimals),
                "close": _py_float(closes[i], decimals),
                "body_size": _py_float(body, decimals),
                "atr14": _py_float(atr_val, decimals),
                "atr_multiple": _py_float(body / atr_val, 2),
                "body_to_range_ratio": _py_float(body_ratio, 3),
            })

    active_fvgs = [f for f in fvgs if not f["mitigated"]]
    return {
        "timeframe": timeframe,
        "atr14": _py_float(atr.iloc[-1], decimals),
        "displacements": displacements,
        "fvgs": fvgs,
        "active_fvgs": active_fvgs,
    }


# ------------------------------------------------------------------------------
# 3. Order Blocks (Last Opposite Candle Before Displacement + FVG)
# ------------------------------------------------------------------------------

def _ob_has_prior_swing_sweep(
    highs: np.ndarray,
    lows: np.ndarray,
    ob_idx: int,
    d_idx: int,
    direction: str,
    swing_highs: List[Dict[str, Any]],
    swing_lows: List[Dict[str, Any]],
    window_back: int = 2,
) -> bool:
    """
    Read-only Origin OB check for shadow continuation logging:
    Returns True if the OB window [ob_idx - window_back .. d_idx] swept any
    prior 3-candle fractal swing low (BULLISH) or swing high (BEARISH).
    Does NOT alter live OB detection or filtering.
    """
    start_w = max(0, ob_idx - window_back)
    end_w = min(len(highs) - 1, d_idx)
    if direction == "BULLISH":
        prior_lows = [sl["price"] for sl in swing_lows if sl["index"] < start_w]
        if not prior_lows:
            return False
        window_low = float(np.min(lows[start_w : end_w + 1]))
        return any(window_low < lvl for lvl in prior_lows)
    else:
        prior_highs = [sh["price"] for sh in swing_highs if sh["index"] < start_w]
        if not prior_highs:
            return False
        window_high = float(np.max(highs[start_w : end_w + 1]))
        return any(window_high > lvl for lvl in prior_highs)


def detect_order_blocks(
    df: pd.DataFrame,
    timeframe: str = "",
    disp_fvg_result: Optional[Dict[str, Any]] = None,
    tap_lookback: int = 10,
    symbol: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Identify the last opposite-colored candle immediately preceding a confirmed
    Displacement + FVG leg.
    Marks an OB as ACTIVE only if no subsequent candle has CLOSED past its
    distal edge (low of Bullish OB / high of Bearish OB).
    """
    if df is None or len(df) < ATR_PERIOD + 5:
        return []

    if disp_fvg_result is None:
        disp_fvg_result = detect_displacement_and_fvg(df, timeframe=timeframe)

    displacements = disp_fvg_result.get("displacements", [])
    fvgs = disp_fvg_result.get("fvgs", [])
    if not displacements or not fvgs:
        return []

    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    idx = df.index
    current_price = float(closes[-1])
    decimals = _price_decimals(current_price)

    # Index FVGs by middle candle position for quick confirmation matching
    fvgs_by_dir: Dict[str, List[Dict[str, Any]]] = {"BULLISH": [], "BEARISH": []}
    for f in fvgs:
        fvgs_by_dir[f["direction"]].append(f)

    obs: List[Dict[str, Any]] = []
    seen_ob_indices = set()

    # Precompute fractal swings once for silent 1H continuation OB shadow logging
    shadow_swing_highs: List[Dict[str, Any]] = []
    shadow_swing_lows: List[Dict[str, Any]] = []
    log_shadow_1h = bool(symbol and str(timeframe).lower() == "1h")
    if log_shadow_1h:
        shadow_swing_highs, shadow_swing_lows = _find_fractal_pivots(df)

    for disp in displacements:
        d_idx = disp["index"]
        direction = disp["direction"]

        # Confirm displacement leg created an FVG in the same direction
        confirming_fvg = None
        for f in fvgs_by_dir[direction]:
            if d_idx - 1 <= f["middle_index"] <= d_idx + OB_FVG_LOOKAHEAD:
                confirming_fvg = f
                break
        if confirming_fvg is None:
            continue

        # Walk backward from the displacement candle to find the last opposite-colored candle
        ob_idx: Optional[int] = None
        for back in range(1, OB_SEARCH_LOOKBACK + 1):
            k = d_idx - back
            if k < 0:
                break
            if direction == "BULLISH" and closes[k] < opens[k]:
                ob_idx = k
                break
            if direction == "BEARISH" and closes[k] > opens[k]:
                ob_idx = k
                break

        if ob_idx is None or ob_idx in seen_ob_indices:
            continue
        seen_ob_indices.add(ob_idx)

        ob_top = float(highs[ob_idx])
        ob_bottom = float(lows[ob_idx])
        mean_threshold = (ob_top + ob_bottom) / 2.0

        # Silent shadow-logger hook: 1H OB with opposing candle + displacement/FVG
        # that lacks a prior swing sweep (mid-leg continuation candle).
        # Strictly read-only — does NOT filter or modify live `obs`.
        if log_shadow_1h:
            try:
                is_origin_ob = _ob_has_prior_swing_sweep(
                    highs, lows, ob_idx, d_idx, direction,
                    shadow_swing_highs, shadow_swing_lows,
                )
                if not is_origin_ob:
                    shadow_logger.log_shadow_continuation_ob(
                        symbol=symbol,  # type: ignore[arg-type]
                        timeframe="1h",
                        direction=direction,
                        ob_top=ob_top,
                        ob_bottom=ob_bottom,
                        formed_at=idx[ob_idx],
                    )
            except Exception:
                pass

        # Active check: NO candle after the displacement leg has CLOSED past the distal edge
        # (wick taps inside or slightly past the edge do NOT invalidate an active OB).
        distal_edge = ob_bottom if direction == "BULLISH" else ob_top
        start_check = max(d_idx + 1, confirming_fvg["index"] + 1)

        status = "ACTIVE"
        mitigated_at: Optional[str] = None
        mt_violated = False
        ever_tapped = False
        last_tap_ts: Optional[str] = None

        for j in range(start_check, len(df)):
            if direction == "BULLISH":
                if lows[j] <= ob_top and highs[j] >= ob_bottom:
                    ever_tapped = True
                    last_tap_ts = _ts_str(idx[j])
                if closes[j] < mean_threshold:
                    mt_violated = True
                if closes[j] < distal_edge:
                    status = "MITIGATED"
                    mitigated_at = _ts_str(idx[j])
                    break
            else:
                if highs[j] >= ob_bottom and lows[j] <= ob_top:
                    ever_tapped = True
                    last_tap_ts = _ts_str(idx[j])
                if closes[j] > mean_threshold:
                    mt_violated = True
                if closes[j] > distal_edge:
                    status = "MITIGATED"
                    mitigated_at = _ts_str(idx[j])
                    break

        is_price_inside_ob = (status == "ACTIVE") and (ob_bottom <= current_price <= ob_top)

        recently_tapped = False
        if status == "ACTIVE":
            tap_start = max(start_check, len(df) - tap_lookback)
            for j in range(tap_start, len(df)):
                if lows[j] <= ob_top and highs[j] >= ob_bottom:
                    recently_tapped = True
                    last_tap_ts = _ts_str(idx[j])

        # Distance from current price to OB edge (0 if inside)
        if ob_bottom <= current_price <= ob_top:
            distance_pct = 0.0
        elif current_price > ob_top:
            distance_pct = ((current_price - ob_top) / current_price) * 100.0
        else:
            distance_pct = ((ob_bottom - current_price) / current_price) * 100.0

        obs.append({
            "timeframe": timeframe,
            "direction": direction,
            "status": status,
            "ob_candle_index": ob_idx,
            "ob_timestamp": _ts_str(idx[ob_idx]),
            "top": _py_float(ob_top, decimals),
            "bottom": _py_float(ob_bottom, decimals),
            "mean_threshold": _py_float(mean_threshold, decimals),
            "distal_edge": _py_float(distal_edge, decimals),
            "mt_violated": bool(mt_violated),
            "is_price_inside_ob": bool(is_price_inside_ob),
            "ever_tapped": bool(ever_tapped),
            "recently_tapped": bool(recently_tapped),
            "last_tap_timestamp": last_tap_ts,
            "distance_pct": _py_float(distance_pct, 3),
            "displacement_timestamp": disp["timestamp"],
            "displacement_atr_mult": disp["atr_multiple"],
            "fvg_top": confirming_fvg["top"],
            "fvg_bottom": confirming_fvg["bottom"],
            "fvg_timestamp": confirming_fvg["timestamp"],
            "mitigated_at": mitigated_at,
        })

    # Active OBs first, then nearest to current price, then newest
    obs.sort(
        key=lambda x: (
            x["status"] != "ACTIVE",
            not x["is_price_inside_ob"],
            x["distance_pct"] if x["distance_pct"] is not None else 999.0,
        )
    )
    return obs


# ------------------------------------------------------------------------------
# Premium / Discount Dealing Range
# ------------------------------------------------------------------------------

def compute_dealing_range(
    df: pd.DataFrame,
    timeframe: str,
    lookback: int = 40,
) -> Dict[str, Any]:
    """Compute 50% equilibrium of the recent dealing range (Premium vs Discount)."""
    if df is None or df.empty:
        return {"timeframe": timeframe, "zone": "UNKNOWN"}

    window = df.iloc[-min(lookback, len(df)):]
    range_high = float(window["high"].max())
    range_low = float(window["low"].min())
    current_price = float(df["close"].iloc[-1])
    decimals = _price_decimals(current_price)
    span = max(range_high - range_low, 1e-12)
    equilibrium = (range_high + range_low) / 2.0
    position_pct = ((current_price - range_low) / span) * 100.0

    if position_pct < 48.0:
        zone = "DISCOUNT"
    elif position_pct > 52.0:
        zone = "PREMIUM"
    else:
        zone = "EQUILIBRIUM"

    return {
        "timeframe": timeframe,
        "range_high": _py_float(range_high, decimals),
        "range_low": _py_float(range_low, decimals),
        "equilibrium": _py_float(equilibrium, decimals),
        "position_pct": _py_float(position_pct, 1),
        "zone": zone,
    }


# ------------------------------------------------------------------------------
# 4. Lower-Timeframe Trigger (OB Tap + LTF Displacement + MSS)
# ------------------------------------------------------------------------------

def detect_ltf_trigger(
    ltf_df: pd.DataFrame,
    ltf_name: str,
    active_htf_ob: Optional[Dict[str, Any]],
    tap_lookback: int = LTF_TAP_LOOKBACK,
) -> Dict[str, Any]:
    """
    On `15m` or `10m`, verify:
    1) Whether price recently tapped or is inside the given active `1h`/`4h` OB.
    2) After (or at) that tap, whether there is:
       a) `ltf_displacement = True` in the OB's direction, and
       b) `ltf_mss = True` (full candle body close beyond the most recent opposing
          internal swing high/low).
    """
    base: Dict[str, Any] = {
        "ltf_timeframe": ltf_name,
        "htf_ob_timeframe": active_htf_ob["timeframe"] if active_htf_ob else None,
        "direction": active_htf_ob["direction"] if active_htf_ob else None,
        "ob_range": (
            [active_htf_ob["bottom"], active_htf_ob["top"]] if active_htf_ob else None
        ),
        "ob_tapped": False,
        "is_price_inside_ob_now": False,
        "tap_timestamp": None,
        "ltf_displacement": False,
        "ltf_displacement_detail": None,
        "ltf_mss": False,
        "mss_level": None,
        "mss_timestamp": None,
        "trigger_leg_extreme": None,
        "latest_candle_timestamp": _ts_str(ltf_df.index[-1]) if (ltf_df is not None and not ltf_df.empty) else None,
        "confirmed": False,
        "prefilter_ready": False,
    }

    if active_htf_ob is None or active_htf_ob.get("status") != "ACTIVE":
        return base
    if ltf_df is None or len(ltf_df) < ATR_PERIOD + 6:
        return base

    ob_top = float(active_htf_ob["top"])
    ob_bottom = float(active_htf_ob["bottom"])
    direction = active_htf_ob["direction"]

    highs = ltf_df["high"].to_numpy(dtype=float)
    lows = ltf_df["low"].to_numpy(dtype=float)
    closes = ltf_df["close"].to_numpy(dtype=float)
    idx = ltf_df.index
    current_price = float(closes[-1])
    decimals = _price_decimals(current_price)

    base["is_price_inside_ob_now"] = bool(ob_bottom <= current_price <= ob_top)

    # 1. Locate OB tap in recent LTF candles
    start_scan = max(0, len(ltf_df) - tap_lookback)
    tap_indices = [
        i for i in range(start_scan, len(ltf_df))
        if lows[i] <= ob_top and highs[i] >= ob_bottom
    ]
    if not tap_indices and not base["is_price_inside_ob_now"]:
        return base

    base["ob_tapped"] = True
    first_tap_idx = tap_indices[0] if tap_indices else len(ltf_df) - 1
    last_tap_idx = tap_indices[-1] if tap_indices else len(ltf_df) - 1
    base["tap_timestamp"] = _ts_str(idx[last_tap_idx])

    # Trigger leg structural extreme since the tap (useful for Stop-Loss placement)
    if direction == "BULLISH":
        leg_extreme = float(np.min(lows[first_tap_idx:]))
    else:
        leg_extreme = float(np.max(highs[first_tap_idx:]))
    base["trigger_leg_extreme"] = _py_float(leg_extreme, decimals)

    # 2a. LTF Displacement in the HTF OB direction at or after the tap
    ltf_df_disp = detect_displacement_and_fvg(ltf_df, timeframe=ltf_name)
    matching_disps = [
        d for d in ltf_df_disp["displacements"]
        if d["direction"] == direction and d["index"] >= first_tap_idx
    ]
    if matching_disps:
        latest_disp = matching_disps[-1]
        base["ltf_displacement"] = True
        base["ltf_displacement_detail"] = {
            "timestamp": latest_disp["timestamp"],
            "atr_multiple": latest_disp["atr_multiple"],
            "body_to_range_ratio": latest_disp["body_to_range_ratio"],
            "close": latest_disp["close"],
        }

    # 2b. LTF Market Structure Shift (MSS):
    # Full candle body close beyond the most recent opposing internal swing high/low
    # established on or before the tap.
    swing_highs, swing_lows = _find_fractal_pivots(ltf_df)
    if direction == "BULLISH":
        prior_highs = [sh for sh in swing_highs if sh["index"] < last_tap_idx]
        if prior_highs:
            ref_swing = prior_highs[-1]
            mss_level = ref_swing["price"]
            base["mss_level"] = _py_float(mss_level, decimals)
            for j in range(first_tap_idx, len(ltf_df)):
                if closes[j] > mss_level:
                    base["ltf_mss"] = True
                    base["mss_timestamp"] = _ts_str(idx[j])
                    break
    else:
        prior_lows = [sl for sl in swing_lows if sl["index"] < last_tap_idx]
        if prior_lows:
            ref_swing = prior_lows[-1]
            mss_level = ref_swing["price"]
            base["mss_level"] = _py_float(mss_level, decimals)
            for j in range(first_tap_idx, len(ltf_df)):
                if closes[j] < mss_level:
                    base["ltf_mss"] = True
                    base["mss_timestamp"] = _ts_str(idx[j])
                    break

    # Trigger confirmed when OB tapped AND (LTF displacement OR MSS in OB direction)
    base["confirmed"] = bool(base["ob_tapped"] and (base["ltf_displacement"] or base["ltf_mss"]))
    # Prefilter aligned with Step 3 ("Displacement / MSS") so confirmed MSS triggers are not dropped
    base["prefilter_ready"] = base["confirmed"]
    return base


# ------------------------------------------------------------------------------
# Model-Level Context Builders (Intraday & Swing)
# ------------------------------------------------------------------------------

def _infer_htf_bias(
    htf_name: str,
    liquidity: Dict[str, Any],
    htf_obs: List[Dict[str, Any]],
    dealing_range: Dict[str, Any],
) -> Tuple[str, str]:
    """
    Determine deterministic HTF bias hint from liquidity sweeps + active HTF OB taps.
    Returns (bias, reason) where bias is BULLISH | BEARISH | NEUTRAL | CONFLICTING.
    """
    bull_signals: List[str] = []
    bear_signals: List[str] = []

    if htf_name == "1d":
        pdl = liquidity.get("pdl")
        pdh = liquidity.get("pdh")
        if pdl and pdl.get("rejected_back_inside"):
            bull_signals.append(f"Swept & rejected PDL ({pdl['price']})")
        if pdh and pdh.get("rejected_back_inside"):
            bear_signals.append(f"Swept & rejected PDH ({pdh['price']})")
    elif htf_name == "1w":
        pwl = liquidity.get("pwl")
        pwh = liquidity.get("pwh")
        if pwl and pwl.get("rejected_back_inside"):
            bull_signals.append(f"Swept & rejected PWL ({pwl['price']})")
        if pwh and pwh.get("rejected_back_inside"):
            bear_signals.append(f"Swept & rejected PWH ({pwh['price']})")

    for sweep in liquidity.get("recent_sweeps", [])[-4:]:
        if sweep["timeframe"] == htf_name:
            msg = f"Recent {htf_name} {sweep['type']} at {sweep['swept_level']}"
            if sweep["bias_implication"] == "BULLISH" and msg not in bull_signals:
                bull_signals.append(msg)
            elif sweep["bias_implication"] == "BEARISH" and msg not in bear_signals:
                bear_signals.append(msg)

    for ob in htf_obs:
        if ob["status"] == "ACTIVE" and (ob["is_price_inside_ob"] or ob["recently_tapped"]):
            msg = f"Price tapping active {htf_name} {ob['direction']} OB ({ob['bottom']}–{ob['top']})"
            if ob["direction"] == "BULLISH":
                bull_signals.append(msg)
            else:
                bear_signals.append(msg)

    if bull_signals and not bear_signals:
        return "BULLISH", "; ".join(bull_signals)
    if bear_signals and not bull_signals:
        return "BEARISH", "; ".join(bear_signals)
    if bull_signals and bear_signals:
        return "CONFLICTING", f"Bull: {'; '.join(bull_signals)} | Bear: {'; '.join(bear_signals)}"

    zone = dealing_range.get("zone", "UNKNOWN")
    return "NEUTRAL", f"No fresh {htf_name} sweep or {htf_name} OB tap detected (dealing range: {zone})."


def _select_intermediate_ob(
    obs: List[Dict[str, Any]],
    htf_bias: str,
) -> Optional[Dict[str, Any]]:
    """
    Pick the highest-priority active intermediate OB (`1h` for Intraday, `4h` for Swing).

    Strict directional lock (Step 1 -> Step 2):
    - When `htf_bias` is `BULLISH`, ONLY return an active `BULLISH` OB (ignore all Bearish OBs).
    - When `htf_bias` is `BEARISH`, ONLY return an active `BEARISH` OB (ignore all Bullish OBs).
    - If no aligned active OB exists, return `None` rather than falling back to an opposing OB.
    """
    active = [ob for ob in obs if ob["status"] == "ACTIVE"]
    if not active:
        return None

    if htf_bias in ("BULLISH", "BEARISH"):
        aligned = [ob for ob in active if ob["direction"] == htf_bias]
        if not aligned:
            return None
        aligned.sort(
            key=lambda x: (
                not x.get("is_price_inside_ob", False),
                not x.get("recently_tapped", False),
                x["distance_pct"] if x.get("distance_pct") is not None else 999.0,
            )
        )
        return aligned[0]

    # When HTF bias is NEUTRAL or CONFLICTING, return nearest tapped/active OB for context only.
    tapped = [ob for ob in active if ob["is_price_inside_ob"] or ob["recently_tapped"]]
    return tapped[0] if tapped else active[0]


def _pick_target_liquidity(
    direction: Optional[str],
    current_price: float,
    mode: str,
    liquidity: Dict[str, Any],
    tf_obs: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Return nearest directionally aligned unmitigated liquidity levels / POIs for Take-Profit:
    - BULLISH: ONLY upside targets above current_price (PDH, PWH, EQH, BSL, opposing Bearish OBs).
    - BEARISH: ONLY downside targets below current_price (PDL, PWL, EQL, SSL, opposing Bullish OBs).
    """
    targets: List[Dict[str, Any]] = []
    if direction not in ("BULLISH", "BEARISH"):
        return targets

    is_bull = direction == "BULLISH"
    eq_kind = "EQH" if is_bull else "EQL"
    opp_dir = "BEARISH" if is_bull else "BULLISH"

    def _is_valid_side(price: Any) -> bool:
        if price is None:
            return False
        p = float(price)
        return (p > current_price) if is_bull else (p < current_price)

    if mode == "INTRADAY":
        daily_key = liquidity.get("pdh") if is_bull else liquidity.get("pdl")
        if daily_key and _is_valid_side(daily_key.get("price")):
            targets.append({
                "source": daily_key["label"],
                "price": daily_key["price"],
                "type": "DAILY_LIQUIDITY",
            })
        weekly_key = liquidity.get("pwh") if is_bull else liquidity.get("pwl")
        if weekly_key and _is_valid_side(weekly_key.get("price")):
            targets.append({
                "source": weekly_key["label"],
                "price": weekly_key["price"],
                "type": "WEEKLY_LIQUIDITY",
            })
        pool_key = "bsl_highs" if is_bull else "ssl_lows"
        for p in liquidity.get("pools", {}).get("1d", {}).get(pool_key, []):
            if _is_valid_side(p.get("price")):
                targets.append({"source": f"1d_{p['type']}", "price": p["price"], "type": "DAILY_POOL"})
        for eq in liquidity.get("equal_levels", []):
            if eq["timeframe"] in ("1d", "4h") and eq["type"] == eq_kind and _is_valid_side(eq.get("price")):
                targets.append({"source": f"{eq['timeframe']}_{eq_kind}", "price": eq["price"], "type": "EQUAL_LEVEL"})
        for ob in tf_obs.get("1d", []):
            if ob["status"] == "ACTIVE" and ob["direction"] == opp_dir:
                ref = ob["bottom"] if is_bull else ob["top"]
                if _is_valid_side(ref):
                    targets.append({"source": f"1d_{opp_dir}_OB", "price": ref, "type": "OPPOSING_POI"})
    else:  # SWING
        pool_key = "bsl_highs" if is_bull else "ssl_lows"
        for p in liquidity.get("pools", {}).get("4h", {}).get(pool_key, [])[:3]:
            if _is_valid_side(p.get("price")):
                targets.append({"source": f"4h_{p['type']}", "price": p["price"], "type": "4H_POOL"})
        weekly_key = liquidity.get("pwh") if is_bull else liquidity.get("pwl")
        if weekly_key and _is_valid_side(weekly_key.get("price")):
            targets.append({
                "source": weekly_key["label"],
                "price": weekly_key["price"],
                "type": "WEEKLY_LIQUIDITY",
            })
        for eq in liquidity.get("equal_levels", []):
            if eq["timeframe"] in ("4h", "1w") and eq["type"] == eq_kind and _is_valid_side(eq.get("price")):
                targets.append({"source": f"{eq['timeframe']}_{eq_kind}", "price": eq["price"], "type": "EQUAL_LEVEL"})
        for tf_poi in ("4h", "1w"):
            for ob in tf_obs.get(tf_poi, []):
                if ob["status"] == "ACTIVE" and ob["direction"] == opp_dir:
                    ref = ob["bottom"] if is_bull else ob["top"]
                    if _is_valid_side(ref):
                        targets.append({"source": f"{tf_poi}_{opp_dir}_OB", "price": ref, "type": "OPPOSING_POI"})

    targets.sort(key=lambda x: abs(x["price"] - current_price))
    return targets[:6]


def _estimate_rr(
    direction: Optional[str],
    current_price: float,
    active_ob: Optional[Dict[str, Any]],
    targets: List[Dict[str, Any]],
    ltf_triggers: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_obs: Optional[List[Dict[str, Any]]] = None,
    ltf_atr: Optional[float] = None,
    symbol: str = "",
    min_rr: float = MIN_TARGET_RR,
) -> Dict[str, Any]:
    """
    Compute deterministic structural stop-loss + R:R against the nearest target
    that clears `min_rr` (default 3.0).

    Stop-loss anchors:
    - BULLISH: lowest of active OB bottom (distal_edge), LTF `trigger_leg_extreme`
      values below entry, and any active aligned 30m+ OB bottom passed via `extra_obs`
      below entry — minus protective buffer `max(0.25 * ltf_atr, 2.0 for Gold)`.
    - BEARISH: highest of active OB top (distal_edge), LTF `trigger_leg_extreme`
      values above entry, and any active aligned 30m+ OB top passed via `extra_obs`
      above entry — plus protective buffer `max(0.25 * ltf_atr, 2.0 for Gold)`.
    """
    empty = {
        "entry": None,
        "stop_loss": None,
        "structural_anchor": None,
        "sl_buffer": None,
        "target": None,
        "target_source": None,
        "rr": None,
        "rr_valid_3r": False,
    }
    if direction not in ("BULLISH", "BEARISH") or not active_ob or not targets or current_price <= 0:
        return empty

    is_bull = direction == "BULLISH"
    sym_u = (symbol or "").upper()
    is_gold = any(tok in sym_u for tok in ("XAU", "GC=F", "GOLD"))
    atr_buf = (0.25 * float(ltf_atr)) if (ltf_atr is not None and float(ltf_atr) > 0) else 0.0
    min_buf = 2.0 if is_gold else 0.0
    sl_buffer = max(atr_buf, min_buf)

    anchor_candidates: List[float] = [
        float(active_ob["bottom"]) if is_bull else float(active_ob["top"])
    ]
    if ltf_triggers:
        for trig in ltf_triggers.values():
            if not isinstance(trig, dict):
                continue
            ext = trig.get("trigger_leg_extreme")
            if ext is None:
                continue
            ext_f = float(ext)
            if (is_bull and ext_f < current_price) or (not is_bull and ext_f > current_price):
                anchor_candidates.append(ext_f)
    if extra_obs:
        for ob in extra_obs:
            if not isinstance(ob, dict):
                continue
            if ob.get("status") != "ACTIVE" or ob.get("direction") != direction:
                continue
            edge = float(ob["bottom"]) if is_bull else float(ob["top"])
            if (is_bull and edge < current_price) or (not is_bull and edge > current_price):
                anchor_candidates.append(edge)

    structural_anchor = min(anchor_candidates) if is_bull else max(anchor_candidates)
    sl = (structural_anchor - sl_buffer) if is_bull else (structural_anchor + sl_buffer)
    risk = (current_price - sl) if is_bull else (sl - current_price)
    if risk <= 0:
        return empty

    decimals = _price_decimals(current_price)
    best = None
    best_rr = 0.0
    for t in targets:
        tp = float(t["price"])
        reward = (tp - current_price) if is_bull else (current_price - tp)
        rr = reward / risk
        if rr >= min_rr:
            return {
                "entry": _py_float(current_price, decimals),
                "stop_loss": _py_float(sl, decimals),
                "structural_anchor": _py_float(structural_anchor, decimals),
                "sl_buffer": _py_float(sl_buffer, decimals),
                "target": _py_float(tp, decimals),
                "target_source": t["source"],
                "rr": _py_float(rr, 2),
                "rr_valid_3r": True,
            }
        if rr > best_rr:
            best_rr = rr
            best = t
    return {
        "entry": _py_float(current_price, decimals),
        "stop_loss": _py_float(sl, decimals),
        "structural_anchor": _py_float(structural_anchor, decimals),
        "sl_buffer": _py_float(sl_buffer, decimals),
        "target": _py_float(best["price"], decimals) if best else None,
        "target_source": best["source"] if best else None,
        "rr": _py_float(best_rr, 2) if best else None,
        "rr_valid_3r": False,
    }


# ------------------------------------------------------------------------------
# 5. Unified Multi-Timeframe Analyzer
# ------------------------------------------------------------------------------

def analyze_all_timeframes(
    symbol: str,
    market_data: Optional[Dict[str, Any]] = None,
    max_recent_displacements: int = 8,
    max_recent_fvgs: int = 8,
    max_obs_per_tf: int = 6,
) -> Dict[str, Any]:
    """
    Run the complete deterministic ICT/SMC detection suite across
    `1w`, `1d`, `4h`, `1h`, `15m`, and `10m` and return a JSON-serializable summary.
    """
    if market_data is None:
        market_data = fetch_multi_timeframe(symbol)

    timeframes: Dict[str, pd.DataFrame] = market_data.get("timeframes", {})
    current_price = 0.0
    for tf in ("5m", "10m", "15m", "1h", "4h", "1d", "1w"):
        df_ref = timeframes.get(tf)
        if df_ref is not None and not df_ref.empty:
            current_price = float(df_ref["close"].iloc[-1])
            break
    decimals = _price_decimals(current_price)

    liquidity = detect_liquidity(timeframes, current_price=current_price)

    tf_summaries: Dict[str, Any] = {}
    tf_obs_all: Dict[str, List[Dict[str, Any]]] = {}

    resolved_symbol = market_data.get("symbol", symbol.upper().strip())
    for tf in ("1w", "1d", "4h", "1h", "15m", "10m"):
        df = timeframes.get(tf, pd.DataFrame())
        disp_fvg = detect_displacement_and_fvg(df, timeframe=tf)
        obs = (
            detect_order_blocks(
                df,
                timeframe=tf,
                disp_fvg_result=disp_fvg,
                symbol=resolved_symbol if tf == "1h" else None,
            )
            if tf in HTF_OB_TIMEFRAMES
            else []
        )
        tf_obs_all[tf] = obs
        active_obs = [ob for ob in obs if ob["status"] == "ACTIVE"]

        # Strip internal `index` keys before JSON serialization
        recent_disps = [
            {k: v for k, v in d.items() if k != "index"}
            for d in disp_fvg["displacements"][-max_recent_displacements:]
        ]
        active_fvgs = [
            {k: v for k, v in f.items() if k not in ("index", "middle_index")}
            for f in disp_fvg["active_fvgs"][-max_recent_fvgs:]
        ]

        tf_summaries[tf] = {
            "candle_count": int(len(df)),
            "last_candle_timestamp": _ts_str(df.index[-1]) if not df.empty else None,
            "last_close": _py_float(df["close"].iloc[-1], decimals) if not df.empty else None,
            "atr14": disp_fvg["atr14"],
            "recent_displacements": recent_disps,
            "active_fvgs_count": len(disp_fvg["active_fvgs"]),
            "active_fvgs": active_fvgs,
            "active_order_blocks_count": len(active_obs),
            "active_order_blocks": active_obs[:max_obs_per_tf],
        }

    dealing_ranges = {
        "1d": compute_dealing_range(timeframes.get("1d", pd.DataFrame()), "1d"),
        "1w": compute_dealing_range(timeframes.get("1w", pd.DataFrame()), "1w"),
    }

    # --- Model A: INTRADAY (1D -> 1H OB -> 10m/15m) ---
    intraday_bias, intraday_bias_reason = _infer_htf_bias(
        "1d", liquidity, tf_obs_all.get("1d", []), dealing_ranges["1d"]
    )
    intraday_ob = _select_intermediate_ob(tf_obs_all.get("1h", []), intraday_bias)
    intraday_ltf_10m = detect_ltf_trigger(timeframes.get("10m", pd.DataFrame()), "10m", intraday_ob)
    intraday_ltf_15m = detect_ltf_trigger(timeframes.get("15m", pd.DataFrame()), "15m", intraday_ob)
    # Lock target direction strictly to HTF bias when directional (Step 1 -> Step 4)
    intraday_dir = intraday_bias if intraday_bias in ("BULLISH", "BEARISH") else (
        intraday_ob["direction"] if intraday_ob else None
    )
    intraday_targets = _pick_target_liquidity(intraday_dir, current_price, "INTRADAY", liquidity, tf_obs_all)
    intraday_rr_info = _estimate_rr(
        intraday_dir,
        current_price,
        intraday_ob,
        intraday_targets,
        ltf_triggers={"10m": intraday_ltf_10m, "15m": intraday_ltf_15m},
        extra_obs=tf_obs_all.get("30m", []),
        ltf_atr=tf_summaries.get("15m", {}).get("atr14"),
        symbol=resolved_symbol,
    )
    intraday_prefilter = bool(
        intraday_bias in ("BULLISH", "BEARISH")
        and intraday_ob is not None
        and intraday_ob["status"] == "ACTIVE"
        and intraday_ob["direction"] == intraday_bias
        and (intraday_ob["is_price_inside_ob"] or intraday_ob["recently_tapped"])
        and (intraday_ltf_10m["prefilter_ready"] or intraday_ltf_15m["prefilter_ready"])
        and bool(intraday_targets)
    )

    # --- Model B: SWING (1W -> 4H OB -> 1H Displacement) ---
    swing_bias, swing_bias_reason = _infer_htf_bias(
        "1w", liquidity, tf_obs_all.get("1w", []), dealing_ranges["1w"]
    )
    swing_ob = _select_intermediate_ob(tf_obs_all.get("4h", []), swing_bias)
    swing_ltf_1h = detect_ltf_trigger(timeframes.get("1h", pd.DataFrame()), "1h", swing_ob)
    # Lock target direction strictly to HTF bias when directional (Step 1 -> Step 4)
    swing_dir = swing_bias if swing_bias in ("BULLISH", "BEARISH") else (
        swing_ob["direction"] if swing_ob else None
    )
    swing_targets = _pick_target_liquidity(swing_dir, current_price, "SWING", liquidity, tf_obs_all)
    swing_rr_info = _estimate_rr(
        swing_dir,
        current_price,
        swing_ob,
        swing_targets,
        ltf_triggers={"1h": swing_ltf_1h},
        extra_obs=tf_obs_all.get("30m", []),
        ltf_atr=tf_summaries.get("1h", {}).get("atr14"),
        symbol=resolved_symbol,
    )
    swing_prefilter = bool(
        swing_bias in ("BULLISH", "BEARISH")
        and swing_ob is not None
        and swing_ob["status"] == "ACTIVE"
        and swing_ob["direction"] == swing_bias
        and (swing_ob["is_price_inside_ob"] or swing_ob["recently_tapped"])
        and swing_ltf_1h["prefilter_ready"]
        and bool(swing_targets)
    )

    return {
        "symbol": market_data.get("symbol", symbol.upper().strip()),
        "asset_class": market_data.get("asset_class", "unknown"),
        "data_source": market_data.get("data_source", "unknown"),
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "current_price": _py_float(current_price, decimals),
        "flow": market_data.get("flow", {}),
        "liquidity": liquidity,
        "dealing_ranges": dealing_ranges,
        "timeframes": tf_summaries,
        "models": {
            "INTRADAY": {
                "sequence": "1D -> 1H OB -> 10m/15m",
                "htf_bias": intraday_bias,
                "htf_bias_reason": intraday_bias_reason,
                "dealing_range_zone": dealing_ranges["1d"].get("zone"),
                "active_intermediate_ob": intraday_ob,
                "ob_tap_status": {
                    "has_active_ob": intraday_ob is not None,
                    "is_price_inside_ob": bool(intraday_ob["is_price_inside_ob"]) if intraday_ob else False,
                    "recently_tapped": bool(intraday_ob["recently_tapped"]) if intraday_ob else False,
                },
                "ltf_triggers": {
                    "10m": intraday_ltf_10m,
                    "15m": intraday_ltf_15m,
                },
                "target_liquidity": intraday_targets,
                "estimated_rr": intraday_rr_info,
                "prefilter_pass": intraday_prefilter,
            },
            "SWING": {
                "sequence": "1W -> 4H OB -> 1H Displacement",
                "htf_bias": swing_bias,
                "htf_bias_reason": swing_bias_reason,
                "dealing_range_zone": dealing_ranges["1w"].get("zone"),
                "active_intermediate_ob": swing_ob,
                "ob_tap_status": {
                    "has_active_ob": swing_ob is not None,
                    "is_price_inside_ob": bool(swing_ob["is_price_inside_ob"]) if swing_ob else False,
                    "recently_tapped": bool(swing_ob["recently_tapped"]) if swing_ob else False,
                },
                "ltf_triggers": {
                    "1h": swing_ltf_1h,
                },
                "target_liquidity": swing_targets,
                "estimated_rr": swing_rr_info,
                "prefilter_pass": swing_prefilter,
            },
        },
    }


def format_analysis_json(analysis: Dict[str, Any]) -> str:
    """Serialize analysis output to strict, formatted JSON."""
    return json.dumps(analysis, indent=2, allow_nan=False)


if __name__ == "__main__":
    sym = "BTCUSDT"
    print(f"=== Running SMC Detector on {sym} ===")
    res = analyze_all_timeframes(sym)
    print(f"Current Price: {res['current_price']} | Source: {res['data_source']}")
    print(f"PWH/PWL: {res['liquidity']['pwh']} / {res['liquidity']['pwl']}")
    print(f"PDH/PDL: {res['liquidity']['pdh']} / {res['liquidity']['pdl']}")
    for mode in ("INTRADAY", "SWING"):
        m = res["models"][mode]
        print(f"\n[{mode}] {m['sequence']}")
        print(f"  HTF Bias: {m['htf_bias']} — {m['htf_bias_reason']}")
        print(f"  Active OB: {m['active_intermediate_ob']}")
        print(f"  OB Tap Status: {m['ob_tap_status']}")
        print(f"  Prefilter Pass: {m['prefilter_pass']}")
        print(f"  Targets: {m['target_liquidity'][:2]}")
    # Confirm strict JSON serialization
    _ = format_analysis_json(res)
    print("\nJSON serialization: OK")
