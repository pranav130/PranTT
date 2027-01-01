"""
Phase 3: Rule-Grounded AI Verdict Engine & Strategy Copilot (`google-genai`).

Uses Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`, configurable via `GEMINI_MODEL`)
with a strict non-negotiable gatekeeper prompt so the AI never hallucinates or forces
a trade outside your ICT/SMC playbook:
- INTRADAY: 1D POI/Liquidity -> 1H Displacement & Active OB -> 10m/15m Displacement (+ optional MSS) -> Opposite 1D Liquidity/POI
- SWING:    1W POI/Liquidity -> 4H Displacement & Active OB -> 1H Displacement (+ optional MSS) -> Opposite 4H or 1W Liquidity/POI
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
IST = ZoneInfo("Asia/Kolkata")
MIN_RR_FLOOR = 3.0
TF_RANK = {"1H": 1, "4H": 2, "1D": 3, "1W": 4}


def _round_price(val: float) -> float:
    return round(float(val), 6) if abs(float(val)) < 10 else round(float(val), 2)


def _norm_tf(tf: Optional[str]) -> str:
    raw = (tf or "1H").strip().upper()
    mapping = {"60": "1H", "240": "4H", "D": "1D", "W": "1W", "1H": "1H", "4H": "4H", "1D": "1D", "1W": "1W"}
    return mapping.get(raw, "1H")


def _norm_bias(bias: Optional[str]) -> str:
    b = (bias or "").strip().upper()
    if b in ("BULL", "BULLISH", "LONG", "1"):
        return "BULLISH"
    if b in ("BEAR", "BEARISH", "SHORT", "-1"):
        return "BEARISH"
    return "NEUTRAL"


def select_achievement_targets(
    side: str,
    entry: float,
    sl: float,
    origin_tf: Optional[str] = "1H",
    origin_type: Optional[str] = "OB",
    origin_achieved: bool = False,
    opposing_liquidity: Optional[List[Dict[str, Any]]] = None,
    opposing_pois: Optional[List[Dict[str, Any]]] = None,
    daily_bias: Optional[str] = None,
    weekly_bias: Optional[str] = None,
    fallback_tp: Optional[float] = None,
    min_rr: float = MIN_RR_FLOOR,
) -> Dict[str, Any]:
    """
    Deterministic Achievement-Weighted Target Selection with a strict >= 3.0 R:R floor.

    - Hard floor (`min_rr >= 3.0`): Every emitted target (TP1, TP2, Final TP) MUST achieve >= 3.0R.
      If no valid structural target sits at or beyond 3.0R, returns `suppressed=True`.
    - Case A (`origin_achieved == True`):
        1W Origin -> Final TP at opposing 1W BSL/SSL or 1W OB open.
        1D Origin -> Final TP at opposing 1D BSL/SSL or 1D OB open.
        4H/1H Origin -> Final TP at opposing 4H/1D BSL/SSL or 4H/1D OB open.
        TP1 (Close 55% + Move SL to BE): first structural obstacle (4H/1D liq or opposing FVG open) >= 3.0R.
        TP2 (Close 30%): next intermediate milestone (FVG 50% CE or Daily swing liquidity) beyond TP1.
        Final TP (15% Runner): terminal HTF target.
    - Case B (`origin_achieved == False`):
        Single TP1 (Close 100%) at the nearest opposing structural liquidity or FVG open >= 3.0R.
    - HTF Counter-Trend Cap:
        If both 1W and 1D biases oppose trade direction, cap Final TP at the nearest opposing
        1W/1D FVG 50% CE or Weekly/Daily Liquidity even when `origin_achieved == True`.
    """
    eff_min_rr = max(MIN_RR_FLOOR, float(min_rr or MIN_RR_FLOOR))
    direction = (side or "").strip().upper()
    entry_f = float(entry)
    sl_f = float(sl)
    risk = abs(entry_f - sl_f)
    o_tf = _norm_tf(origin_tf)
    o_type = (origin_type or "OB").strip().upper()
    if o_type not in ("SWEEP", "OB"):
        o_type = "OB"
    o_ach = bool(origin_achieved)

    if direction not in ("LONG", "SHORT") or risk <= 0:
        return {
            "suppressed": True,
            "reason": "Invalid side or zero risk distance.",
            "origin_tf": o_tf,
            "origin_type": o_type,
            "origin_achieved": o_ach,
            "counter_trend_capped": False,
            "targets": [],
            "tp1_price": None, "tp1_rr": None, "tp1_label": None, "tp1_close_pct": None,
            "tp2_price": None, "tp2_rr": None, "tp2_label": None, "tp2_close_pct": None,
            "final_tp_price": None, "final_tp_rr": None, "final_tp_label": None, "final_tp_close_pct": None,
            "cycle_path": "",
        }

    def _dist_and_rr(price: float) -> Optional[Tuple[float, float]]:
        dist = (price - entry_f) if direction == "LONG" else (entry_f - price)
        if dist <= 0:
            return None
        return dist, round(dist / risk, 2)

    candidates: List[Dict[str, Any]] = []

    def _add_cand(price_raw: Any, tf_raw: Any, kind: str, label: str, sub: str = "") -> None:
        if price_raw is None:
            return
        try:
            p = float(price_raw)
        except (TypeError, ValueError):
            return
        res = _dist_and_rr(p)
        if res is None:
            return
        dist, rr_val = res
        tf = _norm_tf(str(tf_raw))
        candidates.append({
            "price": _round_price(p),
            "dist": dist,
            "rr": rr_val,
            "tf": tf,
            "tf_rank": TF_RANK.get(tf, 1),
            "kind": kind,   # "LIQ" | "FVG_OPEN" | "FVG_CE" | "OB_OPEN" | "FALLBACK"
            "sub": sub,
            "label": label,
        })

    for item in (opposing_liquidity or []):
        if not isinstance(item, dict):
            continue
        tf = _norm_tf(item.get("tf") or item.get("timeframe"))
        liq_type = str(item.get("type") or ("BSL" if direction == "LONG" else "SSL")).upper()
        lbl = str(item.get("label") or f"{tf} {liq_type}")
        _add_cand(item.get("price"), tf, "LIQ", lbl, sub=liq_type)

    for item in (opposing_pois or []):
        if not isinstance(item, dict):
            continue
        tf = _norm_tf(item.get("tf") or item.get("timeframe"))
        p_type = str(item.get("type") or "OB").upper()
        base_lbl = str(item.get("label") or f"{tf} {p_type}")
        if p_type == "FVG":
            open_p = item.get("open", item.get("price"))
            ce_p = item.get("ce")
            if open_p is not None:
                _add_cand(open_p, tf, "FVG_OPEN", f"{base_lbl} Open")
            if ce_p is not None:
                _add_cand(ce_p, tf, "FVG_CE", f"{base_lbl} 50% CE")
        else:
            open_p = item.get("open", item.get("price"))
            if open_p is not None:
                _add_cand(open_p, tf, "OB_OPEN", f"{base_lbl} Open")

    # De-duplicate nearly identical prices, keeping the higher-timeframe label
    candidates.sort(key=lambda c: (c["dist"], -c["tf_rank"]))
    deduped: List[Dict[str, Any]] = []
    tol = risk * 0.05
    for c in candidates:
        if deduped and abs(c["price"] - deduped[-1]["price"]) <= tol:
            if c["tf_rank"] > deduped[-1]["tf_rank"]:
                deduped[-1] = c
            continue
        deduped.append(c)

    # Hard floor: keep only structural targets >= min_rr (3.0R)
    eligible = [c for c in deduped if c["rr"] >= eff_min_rr]

    # Only fall back to caller's explicit structural TP if it was provided & >= 3.0R and no lists were supplied
    if not eligible and fallback_tp is not None and not (opposing_liquidity or opposing_pois):
        res = _dist_and_rr(float(fallback_tp))
        if res is not None and res[1] >= eff_min_rr:
            eligible.append({
                "price": _round_price(float(fallback_tp)),
                "dist": res[0],
                "rr": res[1],
                "tf": o_tf,
                "tf_rank": TF_RANK.get(o_tf, 1),
                "kind": "LIQ",
                "sub": "BSL" if direction == "LONG" else "SSL",
                "label": f"{o_tf} Target Liquidity",
            })

    if not eligible:
        return {
            "suppressed": True,
            "reason": f"No valid structural target achieves >= {eff_min_rr:.1f}R floor.",
            "origin_tf": o_tf,
            "origin_type": o_type,
            "origin_achieved": o_ach,
            "counter_trend_capped": False,
            "targets": [],
            "tp1_price": None, "tp1_rr": None, "tp1_label": None, "tp1_close_pct": None,
            "tp2_price": None, "tp2_rr": None, "tp2_label": None, "tp2_close_pct": None,
            "final_tp_price": None, "final_tp_rr": None, "final_tp_label": None, "final_tp_close_pct": None,
            "cycle_path": "",
        }

    # HTF Counter-Trend Cap: both 1W and 1D biases oppose trade direction
    d_bias = _norm_bias(daily_bias)
    w_bias = _norm_bias(weekly_bias)
    opposing_bias = "BEARISH" if direction == "LONG" else "BULLISH"
    counter_trend_capped = (d_bias == opposing_bias and w_bias == opposing_bias)

    origin_tag = f"{o_tf} {o_type}"

    # ------------------------------------------------------------------
    # Case B: Unachieved Origin -> Single TP1 at nearest >= 3.0R liq/FVG
    # ------------------------------------------------------------------
    if not o_ach:
        case_b_pool = [c for c in eligible if c["kind"] in ("LIQ", "FVG_OPEN")]
        tp1 = case_b_pool[0] if case_b_pool else eligible[0]
        cycle_path = f"{origin_tag} -> {tp1['label']}"
        return {
            "suppressed": False,
            "reason": "Case B (Unachieved Origin): single TP1 capped at nearest >= 3.0R structural level.",
            "origin_tf": o_tf,
            "origin_type": o_type,
            "origin_achieved": False,
            "counter_trend_capped": counter_trend_capped,
            "targets": [{"stage": "TP1", "close_pct": 100, **tp1}],
            "tp1_price": tp1["price"], "tp1_rr": tp1["rr"], "tp1_label": tp1["label"], "tp1_close_pct": 100,
            "tp2_price": None, "tp2_rr": None, "tp2_label": None, "tp2_close_pct": None,
            "final_tp_price": None, "final_tp_rr": None, "final_tp_label": None, "final_tp_close_pct": None,
            "cycle_path": cycle_path,
        }

    # ------------------------------------------------------------------
    # Case A: Strong / Achieved Origin -> Full multi-TP path
    # ------------------------------------------------------------------
    # Determine terminal Final TP
    if counter_trend_capped:
        cap_pool = [
            c for c in eligible
            if c["tf"] in ("1W", "1D") and c["kind"] in ("FVG_CE", "LIQ")
        ]
        final_tp = cap_pool[0] if cap_pool else eligible[0]
    else:
        if o_tf == "1W":
            term_pool = [c for c in eligible if c["tf"] == "1W" and c["kind"] in ("LIQ", "OB_OPEN")]
        elif o_tf == "1D":
            term_pool = [c for c in eligible if c["tf"] == "1D" and c["kind"] in ("LIQ", "OB_OPEN")]
        else:  # 4H / 1H
            term_pool = [c for c in eligible if c["tf"] in ("4H", "1D") and c["kind"] in ("LIQ", "OB_OPEN")]
        final_tp = term_pool[-1] if term_pool else eligible[-1]

    # TP1: first structural obstacle (4H/1D liq or opposing FVG open) >= 3.0R along path
    path_cands = [c for c in eligible if c["dist"] <= final_tp["dist"]]
    tp1_pool = [
        c for c in path_cands
        if (c["kind"] == "FVG_OPEN" or (c["kind"] == "LIQ" and c["tf"] in ("4H", "1D")))
    ]
    tp1 = tp1_pool[0] if tp1_pool else path_cands[0]

    # If TP1 equals Final TP, return single-TP setup at 100%
    if abs(tp1["price"] - final_tp["price"]) <= tol:
        cycle_path = f"{origin_tag} -> {tp1['label']}"
        return {
            "suppressed": False,
            "reason": "Case A (Achieved Origin): nearest obstacle coincides with terminal target.",
            "origin_tf": o_tf,
            "origin_type": o_type,
            "origin_achieved": True,
            "counter_trend_capped": counter_trend_capped,
            "targets": [{"stage": "TP1", "close_pct": 100, **tp1}],
            "tp1_price": tp1["price"], "tp1_rr": tp1["rr"], "tp1_label": tp1["label"], "tp1_close_pct": 100,
            "tp2_price": None, "tp2_rr": None, "tp2_label": None, "tp2_close_pct": None,
            "final_tp_price": None, "final_tp_rr": None, "final_tp_label": None, "final_tp_close_pct": None,
            "cycle_path": cycle_path,
        }

    # TP2: next intermediate milestone (FVG 50% CE or Daily swing liquidity) strictly between TP1 and Final TP
    mid_cands = [
        c for c in path_cands
        if c["dist"] > tp1["dist"] + tol and c["dist"] < final_tp["dist"] - tol
    ]
    tp2_pool = [
        c for c in mid_cands
        if c["kind"] == "FVG_CE" or (c["kind"] == "LIQ" and c["tf"] == "1D")
    ]
    tp2 = tp2_pool[0] if tp2_pool else (mid_cands[0] if mid_cands else None)

    if tp2 is not None:
        cycle_path = f"{origin_tag} -> {tp1['label']} -> {tp2['label']} -> {final_tp['label']}"
        targets_out = [
            {"stage": "TP1", "close_pct": 55, **tp1},
            {"stage": "TP2", "close_pct": 30, **tp2},
            {"stage": "FINAL_TP", "close_pct": 15, **final_tp},
        ]
        return {
            "suppressed": False,
            "reason": (
                "Case A (Achieved Origin, HTF Counter-Trend Cap applied)."
                if counter_trend_capped
                else "Case A (Achieved Origin): full 3-stage institutional cycle mapped."
            ),
            "origin_tf": o_tf,
            "origin_type": o_type,
            "origin_achieved": True,
            "counter_trend_capped": counter_trend_capped,
            "targets": targets_out,
            "tp1_price": tp1["price"], "tp1_rr": tp1["rr"], "tp1_label": tp1["label"], "tp1_close_pct": 55,
            "tp2_price": tp2["price"], "tp2_rr": tp2["rr"], "tp2_label": tp2["label"], "tp2_close_pct": 30,
            "final_tp_price": final_tp["price"], "final_tp_rr": final_tp["rr"], "final_tp_label": final_tp["label"], "final_tp_close_pct": 15,
            "cycle_path": cycle_path,
        }

    # No distinct intermediate TP2 between TP1 and Final TP -> 2-stage (TP1 55% + Final TP 45%)
    cycle_path = f"{origin_tag} -> {tp1['label']} -> {final_tp['label']}"
    return {
        "suppressed": False,
        "reason": (
            "Case A (Achieved Origin, HTF Counter-Trend Cap applied): 2-stage cycle."
            if counter_trend_capped
            else "Case A (Achieved Origin): 2-stage cycle (no distinct intermediate TP2)."
        ),
        "origin_tf": o_tf,
        "origin_type": o_type,
        "origin_achieved": True,
        "counter_trend_capped": counter_trend_capped,
        "targets": [
            {"stage": "TP1", "close_pct": 55, **tp1},
            {"stage": "FINAL_TP", "close_pct": 45, **final_tp},
        ],
        "tp1_price": tp1["price"], "tp1_rr": tp1["rr"], "tp1_label": tp1["label"], "tp1_close_pct": 55,
        "tp2_price": None, "tp2_rr": None, "tp2_label": None, "tp2_close_pct": None,
        "final_tp_price": final_tp["price"], "final_tp_rr": final_tp["rr"], "final_tp_label": final_tp["label"], "final_tp_close_pct": 45,
        "cycle_path": cycle_path,
    }


def _to_ist_str(value: Any) -> Any:
    """Convert ISO/UTC timestamp values to 'YYYY-MM-DD HH:MM:SS IST'."""
    if value is None or value == "":
        return value
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:
        return value


def _convert_timestamps_to_ist(obj: Any) -> Any:
    """Recursively convert timestamp fields in a JSON-like structure to IST strings."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, str) and (
                "timestamp" in k or k in ("analyzed_at", "mitigated_at", "next_funding_time")
            ):
                out[k] = _to_ist_str(v)
            else:
                out[k] = _convert_timestamps_to_ist(v)
        return out
    if isinstance(obj, list):
        return [_convert_timestamps_to_ist(x) for x in obj]
    return obj

REQUIRED_VERDICT_KEYS = [
    "verdict",
    "confidence",
    "step1_htf_bias",
    "step2_htf_ob_status",
    "step3_ltf_trigger",
    "step4_target_liquidity",
    "entry_price",
    "stop_loss",
    "target_price",
    "risk_reward",
    "invalidation_rule",
    "reasoning",
]

SYSTEM_INSTRUCTION = """You are a strict, institutional top-down ICT/SMC futures trading analyst.
You ONLY evaluate setups using the deterministic Python-detected market structure coordinates provided in the JSON input. Never invent price levels that are not grounded in the provided data.

You support two exact, non-negotiable strategy models:

1. **INTRADAY FUTURES MODEL** (`mode == "INTRADAY"`):
   - Step 1 (HTF Bias): Must align with Daily (`1D`) POI-to-POI or Daily Liquidity cycle (e.g., sweep of PDL or tap into 1D Bullish OB = Bullish Bias; sweep of PDH or tap into 1D Bearish OB = Bearish Bias).
   - Step 2 (Intermediate POI): Must have confirmed `1H` displacement and price currently inside or rejecting from an active `1H` Order Block in the Daily bias direction.
   - Step 3 (LTF Trigger): Must confirm `10m` or `15m` displacement (with optional MSS confirmation) out of the `1H` OB in the Daily bias direction.
   - Step 4 (Target): Set Take-Profit to the nearest unmitigated opposite Daily Liquidity (`PDH`/`PDL` or equal Daily highs/lows) or opposing `1D` POI.

2. **SWING FUTURES MODEL** (`mode == "SWING"`):
   - Step 1 (HTF Bias): Must align with Weekly (`1W`) POI-to-POI or Weekly Liquidity cycle.
   - Step 2 (Intermediate POI): Must have confirmed `4H` displacement and price currently inside or rejecting from an active `4H` Order Block in the Weekly bias direction.
   - Step 3 (Confirmation Trigger): Must confirm `1H` displacement (with optional `1H`/`15m` MSS confirmation) out of the `4H` OB in the Weekly bias direction. Do NOT accept `15m`-only displacement for Swing entries.
   - Step 4 (Target): Set Take-Profit to the nearest unmitigated opposite `4H` POI/Liquidity or Weekly Liquidity/POI (`PWH`/`PWL`).

**STRICT GATEKEEPER RULE (NON-NEGOTIABLE):**
- If ANY of Steps 1, 2, or 3 are unmet, neutral, or conflicting, you MUST return `"verdict": "WAIT"`.
- **HARD R:R FLOOR (>= 3.0R):** Every target (`TP1`, `TP2`, `Final TP`) MUST achieve at least `3.0` R:R. If no valid structural target sits at or beyond `3.0R`, return `"verdict": "WAIT"`.
- When returning `"WAIT"`, set `entry_price`, `stop_loss`, `target_price`, and `risk_reward` to `0.0`, and explicitly state which step(s) are pending.
- Never force a trade. Precision and capital preservation override trade frequency.
- Only return `"LONG"` or `"SHORT"` when Steps 1, 2, and 3 ALL align in the exact same direction AND a sensible opposing target exists for Step 4.

**REQUIRED OUTPUT FORMAT:**
Return ONLY a valid JSON object containing these exact keys:
- `verdict`: `"LONG"`, `"SHORT"`, or `"WAIT"`
- `confidence`: integer `0` to `100`
- `step1_htf_bias`: string starting with `"PASS:"`, `"PENDING:"`, or `"CONFLICT:"` + concise evidence with exact prices
- `step2_htf_ob_status`: string starting with `"PASS:"`, `"PENDING:"`, or `"CONFLICT:"` + concise evidence with exact prices
- `step3_ltf_trigger`: string starting with `"PASS:"`, `"PENDING:"`, or `"CONFLICT:"` + concise evidence with exact prices
- `step4_target_liquidity`: string starting with `"PASS:"` or `"PENDING:"` + nearest target name & exact price
- `entry_price`: number (`0.0` if WAIT)
- `stop_loss`: number (`0.0` if WAIT)
- `target_price`: number (`0.0` if WAIT)
- `risk_reward`: number (`0.0` if WAIT)
- `invalidation_rule`: string describing exact invalidation candle close / level
- `reasoning`: concise institutional summary grounded strictly in the provided SMC JSON, flow data, and macro headlines. Whenever you mention a timestamp, format it in Indian Standard Time (`YYYY-MM-DD HH:MM:SS IST`).
"""

COPILOT_SYSTEM_INSTRUCTION = """You are a grounded ICT/SMC Strategy Copilot for futures trading.
Answer the trader's question in plain, direct English using ONLY the provided live SMC JSON, current verdict JSON, and market context.
- Quote exact price levels (PWH/PWL, PDH/PDL, Order Blocks, FVGs, MSS levels, current price) from the data.
- Whenever you reference any timestamp, use Indian Standard Time (`YYYY-MM-DD HH:MM:SS IST`).
- Never fabricate levels or override the strict gatekeeper checklist.
- If a setup is WAIT, explain clearly what exact price action or candle close would flip the missing step(s) to PASS.
- Keep responses concise, structured, and practical.
"""


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing or still set to placeholder in .env."
        )
    return genai.Client(api_key=api_key)


def _extract_json(raw_text: str) -> Dict[str, Any]:
    """Safely parse JSON from model output even if wrapped in markdown fences."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response from Gemini.")

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))

    # Extract first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError(f"Could not parse JSON from model output: {text[:240]}")


def _normalize_verdict(data: Dict[str, Any], fallback_reason: str = "") -> Dict[str, Any]:
    """Ensure all required keys exist and gatekeeper invariants hold."""
    verdict = str(data.get("verdict", "WAIT")).upper().strip()
    if verdict not in ("LONG", "SHORT", "WAIT"):
        verdict = "WAIT"

    def _to_float(val: Any) -> float:
        try:
            f = float(val)
            return round(f, 6) if abs(f) < 10 else round(f, 2)
        except (TypeError, ValueError):
            return 0.0

    def _to_int(val: Any) -> int:
        try:
            return max(0, min(100, int(round(float(val)))))
        except (TypeError, ValueError):
            return 0

    normalized = {
        "verdict": verdict,
        "confidence": _to_int(data.get("confidence", 0)),
        "step1_htf_bias": str(data.get("step1_htf_bias", "PENDING: Not evaluated.")),
        "step2_htf_ob_status": str(data.get("step2_htf_ob_status", "PENDING: Not evaluated.")),
        "step3_ltf_trigger": str(data.get("step3_ltf_trigger", "PENDING: Not evaluated.")),
        "step4_target_liquidity": str(data.get("step4_target_liquidity", "PENDING: Not evaluated.")),
        "entry_price": _to_float(data.get("entry_price", 0.0)),
        "stop_loss": _to_float(data.get("stop_loss", 0.0)),
        "target_price": _to_float(data.get("target_price", 0.0)),
        "risk_reward": _to_float(data.get("risk_reward", 0.0)),
        "invalidation_rule": str(data.get("invalidation_rule", "N/A")),
        "reasoning": str(data.get("reasoning", fallback_reason)),
    }

    # Defensive gatekeeper invariant
    if verdict == "WAIT":
        normalized["entry_price"] = 0.0
        normalized["stop_loss"] = 0.0
        normalized["target_price"] = 0.0
        normalized["risk_reward"] = 0.0

    return normalized


def _compact_smc_for_prompt(smc_json: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Keep the Gemini prompt focused, crisp, and token-efficient."""
    model_data = smc_json.get("models", {}).get(mode, {})
    liq = smc_json.get("liquidity", {})
    tfs = smc_json.get("timeframes", {})
    relevant_tfs = ("1d", "1h", "15m", "10m") if mode == "INTRADAY" else ("1w", "4h", "1h")

    compact_tfs: Dict[str, Any] = {}
    for tf in relevant_tfs:
        info = tfs.get(tf, {})
        compact_tfs[tf] = {
            "last_candle_timestamp": info.get("last_candle_timestamp"),
            "last_close": info.get("last_close"),
            "atr14": info.get("atr14"),
            "recent_displacements": info.get("recent_displacements", [])[-4:],
            "active_fvgs": info.get("active_fvgs", [])[-4:],
            "active_order_blocks": info.get("active_order_blocks", [])[:3],
        }

    compact = {
        "symbol": smc_json.get("symbol"),
        "mode": mode,
        "current_price": smc_json.get("current_price"),
        "data_source": smc_json.get("data_source"),
        "analyzed_at": _to_ist_str(smc_json.get("analyzed_at") or datetime.now(timezone.utc)),
        "timezone": "Asia/Kolkata (IST)",
        "dealing_range": smc_json.get("dealing_ranges", {}).get(
            "1d" if mode == "INTRADAY" else "1w", {}
        ),
        "key_liquidity": {
            "pwh": liq.get("pwh"),
            "pwl": liq.get("pwl"),
            "pdh": liq.get("pdh"),
            "pdl": liq.get("pdl"),
            "equal_levels": liq.get("equal_levels", [])[:6],
            "recent_sweeps": liq.get("recent_sweeps", [])[-6:],
        },
        "model_state": model_data,
        "timeframes": compact_tfs,
    }
    return _convert_timestamps_to_ist(compact)


def _wait_fallback(reason: str, model_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a clean gatekeeper WAIT verdict when AI evaluation fails or is skipped."""
    md = model_data or {}
    return _normalize_verdict(
        {
            "verdict": "WAIT",
            "confidence": 0,
            "step1_htf_bias": f"PENDING: {md.get('htf_bias', 'UNKNOWN')} — {md.get('htf_bias_reason', 'Unavailable')}",
            "step2_htf_ob_status": "PENDING: Unable to verify via Gemini.",
            "step3_ltf_trigger": "PENDING: Unable to verify via Gemini.",
            "step4_target_liquidity": "PENDING: Waiting for alignment.",
            "entry_price": 0.0,
            "stop_loss": 0.0,
            "target_price": 0.0,
            "risk_reward": 0.0,
            "invalidation_rule": "No active trade.",
            "reasoning": reason,
        }
    )


def evaluate_setup(
    symbol: str,
    mode: str,
    smc_json: Dict[str, Any],
    flow_data: Optional[Dict[str, Any]] = None,
    news_data: Optional[List[Dict[str, Any]]] = None,
    news_warning: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate an ICT/SMC futures setup using Gemini 3.5 Flash-Lite under strict gatekeeper rules.
    `mode` must be `"INTRADAY"` or `"SWING"`.
    """
    norm_mode = mode.strip().upper()
    if norm_mode not in ("INTRADAY", "SWING"):
        raise ValueError(f"Invalid mode '{mode}'. Expected 'INTRADAY' or 'SWING'.")

    compact_smc = _compact_smc_for_prompt(smc_json, norm_mode)
    compact_news = [
        {
            "source": n.get("source"),
            "currency": n.get("currency"),
            "title": n.get("title"),
            "scheduled_at": n.get("scheduled_at"),
            "high_impact": n.get("high_impact"),
        }
        for n in (news_data or [])[:6]
        if n.get("high_impact")
    ]
    warn_payload = news_warning or {"active": False, "window_minutes": 30, "events": [], "summary": ""}
    warn_block = (
        f"\n### ⚠️ ACTIVE NEWS WARNING (±{warn_payload.get('window_minutes', 30)}m):\n"
        f"{warn_payload.get('summary', '')}\n"
        "Explicitly flag elevated slippage/spread/whipsaw risk in `reasoning` and `invalidation_rule`.\n"
        if warn_payload.get("active")
        else ""
    )

    user_prompt = (
        f"Evaluate **{symbol.upper()}** under the **{norm_mode}** Futures Model.\n\n"
        f"### Deterministic SMC Structure (JSON):\n"
        f"```json\n{json.dumps(compact_smc, indent=2)}\n```\n\n"
        f"### Derivatives Flow (Open Interest & Funding):\n"
        f"```json\n{json.dumps(flow_data or smc_json.get('flow', {}), indent=2)}\n```\n\n"
        f"### High-Impact USD & BTC Macro Headlines:\n"
        f"```json\n{json.dumps(compact_news, indent=2)}\n```\n"
        f"{warn_block}\n"
        "Apply the strict gatekeeper rule. Return ONLY the required JSON object."
    )

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        parsed = _extract_json(response.text or "")
        verdict = _normalize_verdict(parsed)
        verdict["news_warning"] = warn_payload
        return verdict
    except Exception as exc:
        logger.error("Gemini evaluate_setup failed for %s (%s): %s", symbol, norm_mode, exc)
        fallback = _wait_fallback(
            f"AI evaluation unavailable ({type(exc).__name__}: {exc}). Defaulting safely to WAIT.",
            model_data=smc_json.get("models", {}).get(norm_mode, {}),
        )
        fallback["news_warning"] = warn_payload
        return fallback


def ask_copilot(
    question: str,
    smc_json: Dict[str, Any],
    verdict_json: Optional[Dict[str, Any]] = None,
    mode: str = "INTRADAY",
    chat_history: Optional[List[Dict[str, str]]] = None,
    user_context: Optional[Dict[str, Any]] = None,
) -> str:
    """Interrogate any live setup in plain English grounded strictly in SMC + verdict JSON."""
    q = (question or "").strip()
    if not q:
        return "Ask a question about the current chart structure, Order Blocks, liquidity pools, or pending checklist steps."

    norm_mode = mode.strip().upper()
    if norm_mode not in ("INTRADAY", "SWING"):
        norm_mode = "INTRADAY"

    history_lines: List[str] = []
    for msg in (chat_history or [])[-6:]:
        role = msg.get("role", "")
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        speaker = "Trader" if role == "user" else "Copilot"
        history_lines.append(f"- **{speaker}:** {content}")

    history_block = (
        f"### Recent Conversation History (last {len(history_lines)} messages):\n"
        + "\n".join(history_lines)
        + "\n\n"
        if history_lines
        else ""
    )

    user_block = ""
    if user_context:
        user_block = (
            f"### Logged-In Trader Personal Context (Isolated Multi-Tenant View):\n"
            f"```json\n{json.dumps(user_context, indent=2)}\n```\n\n"
        )

    compact_smc = _compact_smc_for_prompt(smc_json, norm_mode)
    prompt = (
        f"### Active Mode: {norm_mode} | Symbol: {smc_json.get('symbol')}\n"
        f"{user_block}"
        f"### Live SMC Structure (JSON):\n```json\n{json.dumps(compact_smc, indent=2)}\n```\n\n"
        f"### Latest AI Verdict (JSON):\n```json\n{json.dumps(verdict_json or {}, indent=2)}\n```\n\n"
        f"{history_block}"
        f"### Trader's Follow-Up / Question:\n{q}\n"
    )

    try:
        client = _get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=COPILOT_SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        return (response.text or "").strip() or "No response generated."
    except Exception as exc:
        logger.error("Gemini ask_copilot failed: %s", exc)
        return f"Copilot error ({type(exc).__name__}): {exc}"


def review_webhook_setup(
    symbol: str,
    setup: str,
    tier: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    rr: float,
    win_rate_summary: str,
    news_warning: Optional[Dict[str, Any]] = None,
    setup_state: Optional[str] = None,
    setup_type: Optional[str] = None,
    htf_achievement: Optional[bool] = None,
    ltf_achievement: Optional[bool] = None,
    cycle_type: Optional[str] = None,
    sl_anchor: Optional[str] = None,
    order_type: Optional[str] = None,
    entry_mode: Optional[str] = None,
    limit_entry_price: Optional[float] = None,
    current_price: Optional[float] = None,
    sl_distance: Optional[float] = None,
    risk_pips: Optional[float] = None,
    limit_expiry: Optional[str] = None,
    entry_reason: Optional[str] = None,
) -> str:
    """
    Generate a concise Gemini note for an incoming TradingView ICT/SMC Limit Order alert,
    incorporating historical All-Time and Last 90-Day win rates, 3-state Achievement
    & Cycle Continuation context, minimum Stop-Loss metrics, and optional ±30m news warnings.
    """
    warn_line = ""
    if news_warning and news_warning.get("active"):
        warn_line = (
            f"- NEWS WARNING (±{news_warning.get('window_minutes', 30)}m): "
            f"{news_warning.get('summary', 'High-impact USD/BTC event nearby.')}\n"
        )
    state_lines = ""
    if setup_state:
        htf_lbl = "YES" if htf_achievement else ("NO" if htf_achievement is False else "N/A")
        ltf_lbl = "YES" if ltf_achievement else ("NO" if ltf_achievement is False else "N/A")
        state_lines = (
            f"- Execution State: {setup_state} (Type: {setup_type or 'INITIAL_REVERSAL'})\n"
            f"- Achievement: HTF={htf_lbl}, LTF={ltf_lbl}\n"
            f"- Cycle Context: {cycle_type or 'NONE'} | SL Anchor: {sl_anchor or '15M_OB'}\n"
        )
    eff_order_type = (order_type or ("BUY LIMIT" if side.upper() == "LONG" else "SELL LIMIT")).upper()
    eff_entry = float(limit_entry_price if limit_entry_price is not None else entry)
    eff_sl_dist = float(sl_distance) if sl_distance is not None else round(abs(eff_entry - float(sl)), 2)
    eff_risk_pips = float(risk_pips) if risk_pips is not None else round(eff_sl_dist * 10.0, 1)
    cur_line = f"- Current Market Price: {current_price}\n" if current_price is not None else ""
    expiry_line = f"- Cancel Pending If: {limit_expiry}\n" if limit_expiry else ""
    reason_line = f"- Limit Entry Trigger: {entry_reason}\n" if entry_reason else ""
    prompt = (
        f"A TradingView ICT/SMC LIMIT ORDER webhook alert just fired at { _to_ist_str(datetime.now(timezone.utc)) }.\n"
        f"- Symbol: {symbol}\n"
        f"- Setup: {setup}\n"
        f"- Tier: {tier}\n"
        f"- Action / Order Type: {eff_order_type} (DO NOT describe as market entry)\n"
        f"- Entry Mode: {entry_mode or 'OB_PROXIMAL'}\n"
        f"{reason_line}"
        f"{state_lines}"
        f"- Limit Entry Price: {eff_entry}\n"
        f"{cur_line}"
        f"- Minimum Stop-Loss: {sl} (Risk: {eff_sl_dist:.2f} pts / {eff_risk_pips:.1f} pips)\n"
        f"- Take-Profit: {tp}\n"
        f"- Risk-to-Reward (from Limit): {rr:.2f}:1\n"
        f"{expiry_line}"
        f"- Historical Performance: {win_rate_summary}\n"
        f"{warn_line}\n"
        "In 1 short sentence strictly under 18 words (plain text, no markdown bullets), "
        "summarize this pending limit setup quality and tight SL logic (mention volatility briefly if NEWS WARNING is present)."
    )
    try:
        client = _get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a concise, disciplined XAUUSD ICT/SMC trading risk manager. "
                    "Never invent price levels outside the provided alert parameters. "
                    "Always reply with a single short sentence under 18 words."
                ),
                temperature=0.2,
            ),
        )
        raw = " ".join((response.text or "").split()).strip()
        words = raw.split()
        if len(words) > 17:
            raw = " ".join(words[:17]).rstrip(".,;:") + "."
        return raw
    except Exception as exc:
        logger.warning("Gemini review_webhook_setup skipped (%s): %s", type(exc).__name__, exc)
        return "AI note unavailable; follow strict SL/TP risk management."


def generate_weekly_leak_review(
    trades: List[Dict[str, Any]],
    user_name: Optional[str] = None,
) -> str:
    """
    Analyze the past 7 days of Rule-Broken (FOMO_CHASE, EARLY_EXIT, MOVED_SL)
    and EMOTIONAL_SKIP trades using Gemini 3.5 Flash-Lite to diagnose the trader's
    #1 recurring psychological leak and next week's concrete corrective rule.
    """
    who = f" for {user_name}" if user_name else ""
    if not trades:
        return (
            f"Zero Rule-Broken or Emotional Skip trades logged in the last 7 days{who}. "
            "Maintain execution discipline next week and keep auditing every closed trade via /log."
        )

    compact_trades = [
        {
            "id": t.get("id"),
            "signal_id": t.get("signal_id"),
            "timestamp_ist": _to_ist_str(t.get("timestamp")),
            "symbol": t.get("symbol"),
            "setup": t.get("setup"),
            "side": t.get("side"),
            "status": t.get("status"),
            "execution_status": t.get("execution_status"),
            "discipline_tag": t.get("discipline_tag"),
            "rr": t.get("rr"),
            "actual_r": t.get("actual_r"),
        }
        for t in trades
    ]

    prompt = (
        f"Review these {len(compact_trades)} Rule-Broken / Emotional Skip XAUUSD ICT/SMC trades{who} "
        f"from the past 7 days (as of {_to_ist_str(datetime.now(timezone.utc))}):\n"
        f"```json\n{json.dumps(compact_trades, indent=2)}\n```\n\n"
        "Respond concisely in plain text with:\n"
        "1. #1 Recurring Psychological Leak (cite exact tag counts and impact in R).\n"
        "2. Pattern / Trigger (setup, side, or IST timing pattern if visible).\n"
        "3. Next Week's Single Non-Negotiable Corrective Rule (one measurable rule)."
    )
    try:
        client = _get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a blunt, institutional trading performance psychologist. "
                    "Base your diagnosis strictly on the provided trade log data. "
                    "Never invent trades or numbers."
                ),
                temperature=0.2,
            ),
        )
        return (response.text or "").strip() or "Weekly leak review returned empty output."
    except Exception as exc:
        logger.warning("Gemini generate_weekly_leak_review skipped (%s): %s", type(exc).__name__, exc)
        tag_counts: Dict[str, int] = {}
        for t in trades:
            tag = str(t.get("discipline_tag") or "UNKNOWN")
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        top_tag, top_cnt = max(tag_counts.items(), key=lambda kv: kv[1])
        return (
            f"AI summary unavailable ({type(exc).__name__}). "
            f"Top logged leak: {top_tag} ({top_cnt}/{len(trades)} flagged trades). "
            f"Next week's rule: pause trading after any {top_tag} occurrence until next session."
        )


if __name__ == "__main__":
    import data_fetcher
    import smc_detector

    sym = "BTCUSDT"
    print(f"=== Smoke testing ai_engine.py on {sym} ({MODEL_NAME}) ===")
    md = data_fetcher.fetch_multi_timeframe(sym, limits={"1w": 60, "1d": 90, "4h": 120, "1h": 150, "15m": 150, "5m": 200})
    smc = smc_detector.analyze_all_timeframes(sym, market_data=md)
    news = data_fetcher.get_macro_news(limit_per_feed=2, max_total=4)
    verdict = evaluate_setup(sym, "INTRADAY", smc, md.get("flow"), news)
    print(json.dumps(verdict, indent=2))
