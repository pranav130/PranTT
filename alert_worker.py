"""
Phase 5: Automated 24/7 Telegram Signal Scanner (`alert_worker.py`).

Monitors every symbol in `watchlist.json` for BOTH `INTRADAY` and `SWING` models:
1. Runs `smc_detector.py` FIRST in pure Python (0 Gemini API tokens if price is NOT
   inside/tapping an active `1h`/`4h` OB or if LTF displacement is False).
2. Calls `ai_engine.evaluate_setup()` ONLY when `prefilter_pass == True`.
3. Deduplicates alerts per `(model, symbol, candle_timestamp, verdict)` in `alert_history.json`.
4. Logs every alerted trade setup into `trade_journal.csv`.
5. Sends formatted Telegram alerts with robust timeout & exponential backoff retries
   in case the local ISP throttles `api.telegram.org`.

CLI Usage:
    python alert_worker.py --once          # run a single scan cycle and exit
    python alert_worker.py --test-telegram # send a test delivery message and exit
    python alert_worker.py                 # run continuous loop aligned to 10m/15m closes
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import csv
import html
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

import ai_engine
import data_fetcher
import db_manager
import shadow_logger
import smc_detector
from strategy_backtester import load_watchlist

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
ALERT_HISTORY_PATH = PROJECT_DIR / "alert_history.json"
TRADE_JOURNAL_PATH = PROJECT_DIR / "trade_journal.csv"

IST = ZoneInfo("Asia/Kolkata")


def format_ist(value: Any = None) -> str:
    """Format a datetime/ISO timestamp string in Indian Standard Time (YYYY-MM-DD HH:MM:SS IST)."""
    if value is None:
        return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:
        return str(value)


def format_ist_hhmm(value: Any = None) -> str:
    """Format a datetime/ISO timestamp string as HH:MM in Indian Standard Time."""
    if value is None:
        return datetime.now(IST).strftime("%H:%M")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST).strftime("%H:%M")
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(IST).strftime("%H:%M")
    except Exception:
        return str(value)


JOURNAL_COLUMNS = [
    "Date",
    "Model",
    "Symbol",
    "Direction",
    "Entry",
    "SL",
    "TP",
    "RR",
    "Outcome",
    "Notes",
]

# ------------------------------------------------------------------------------
# Persistence Helpers (`alert_history.json` & `trade_journal.csv`)
# ------------------------------------------------------------------------------

def load_alert_history() -> Dict[str, Any]:
    if not ALERT_HISTORY_PATH.exists():
        return {}
    try:
        data = json.loads(ALERT_HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_alert_history(history: Dict[str, Any]) -> None:
    ALERT_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")


def append_trade_journal(
    model: str,
    symbol: str,
    verdict: Dict[str, Any],
    notes: str = "",
) -> None:
    file_exists = TRADE_JOURNAL_PATH.exists()
    with TRADE_JOURNAL_PATH.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not file_exists:
            writer.writerow(JOURNAL_COLUMNS)
        writer.writerow([
            format_ist(),
            model,
            symbol,
            verdict.get("verdict", ""),
            verdict.get("entry_price", 0.0),
            verdict.get("stop_loss", 0.0),
            verdict.get("target_price", 0.0),
            verdict.get("risk_reward", 0.0),
            "OPEN",
            notes,
        ])


# ------------------------------------------------------------------------------
# Resilient Telegram Delivery (ISP throttling / timeout retries)
# ------------------------------------------------------------------------------

def _get_env_or_st_secret(key: str) -> str:
    """Read a config value from os.environ, falling back to Streamlit st.secrets if available."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def _parse_telegram_chat_ids() -> List[str]:
    """Parse one or more comma-separated Chat IDs from TELEGRAM_CHAT_ID."""
    raw = _get_env_or_st_secret("TELEGRAM_CHAT_ID")
    return [cid.strip() for cid in raw.split(",") if cid.strip() and cid.strip() != "your_telegram_chat_id_here"]


def load_user_directory() -> List[Dict[str, str]]:
    """
    Load the registered multi-tenant user directory from `USER_DIRECTORY` env/secret
    (JSON dict: {"123456789": {"name": "Pranav", "pin": "1234"}, ...}).
    Falls back cleanly to the comma-separated `TELEGRAM_CHAT_ID` list.
    """
    raw_dir = _get_env_or_st_secret("USER_DIRECTORY")
    default_pin = _get_env_or_st_secret("ADMIN_PIN") or "1234"
    users: List[Dict[str, str]] = []

    if raw_dir:
        try:
            parsed = json.loads(raw_dir)
            if isinstance(parsed, dict):
                for uid, meta in parsed.items():
                    uid_str = str(uid).strip()
                    if not uid_str:
                        continue
                    if isinstance(meta, dict):
                        name = str(meta.get("name") or f"User {uid_str[-4:]}").strip()
                        pin = str(meta.get("pin") or default_pin).strip()
                    else:
                        name = str(meta).strip() or f"User {uid_str[-4:]}"
                        pin = default_pin
                    users.append({"user_id": uid_str, "user_name": name, "pin": pin})
            elif isinstance(parsed, list):
                for idx, entry in enumerate(parsed, start=1):
                    if isinstance(entry, dict) and entry.get("user_id"):
                        uid_str = str(entry["user_id"]).strip()
                        users.append({
                            "user_id": uid_str,
                            "user_name": str(entry.get("name") or f"Trader {idx}").strip(),
                            "pin": str(entry.get("pin") or default_pin).strip(),
                        })
        except Exception as exc:
            logger.warning("Failed to parse USER_DIRECTORY JSON (%s); falling back to TELEGRAM_CHAT_ID.", exc)

    if not users:
        for idx, cid in enumerate(_parse_telegram_chat_ids(), start=1):
            users.append({
                "user_id": cid,
                "user_name": "Pranav" if idx == 1 else f"Trader {idx}",
                "pin": default_pin if idx == 1 else cid[-4:].zfill(4),
            })

    return users


def get_primary_user_id() -> str:
    """Return the primary (first) registered Telegram Chat ID for historical migration."""
    chat_ids = _parse_telegram_chat_ids()
    if chat_ids:
        return chat_ids[0]
    users = load_user_directory()
    return users[0]["user_id"] if users else "default"


def _telegram_error_description(resp: requests.Response) -> str:
    """Extract Telegram Bot API `description` field for clear diagnostics."""
    try:
        desc = resp.json().get("description")
        if desc:
            return str(desc)
    except Exception:
        pass
    return resp.text[:240]


def _send_single_telegram_message(
    url: str,
    chat_id: str,
    text: str,
    parse_mode: str,
    max_retries: int,
    timeouts: Tuple[int, ...],
    backoff_seconds: Tuple[float, ...],
    reply_markup: Optional[Dict[str, Any]] = None,
    reply_to_message_id: Optional[int] = None,
) -> Tuple[bool, str, Optional[int]]:
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    if reply_to_message_id is not None:
        payload["reply_parameters"] = {
            "message_id": int(reply_to_message_id),
            "allow_sending_without_reply": True,
        }
    last_error = "Unknown error"
    for attempt in range(1, max_retries + 1):
        timeout = timeouts[min(attempt - 1, len(timeouts) - 1)]
        try:
            resp = requests.post(url, json=payload, timeout=(timeout, timeout))
            if resp.status_code == 200:
                msg_id: Optional[int] = None
                try:
                    msg_id = int(resp.json().get("result", {}).get("message_id"))
                except Exception:
                    msg_id = None
                logger.info("Telegram sendMessage [%s] -> HTTP 200 OK (attempt %d/%d)", chat_id, attempt, max_retries)
                return True, f"{chat_id}: OK (HTTP 200, attempt {attempt}/{max_retries})", msg_id

            desc = _telegram_error_description(resp)
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = 0.0
                try:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 0))
                except Exception:
                    pass
                last_error = f"HTTP {resp.status_code}: {desc}"
                logger.warning("Telegram sendMessage [%s] -> %s (retrying...)", chat_id, last_error)
                if attempt < max_retries:
                    wait = max(retry_after, backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)])
                    time.sleep(wait)
                    continue
                logger.error("Telegram sendMessage [%s] -> FAILED %s", chat_id, last_error)
                return False, f"{chat_id}: {last_error}", None

            err = f"HTTP {resp.status_code}: {desc}"
            logger.error("Telegram sendMessage [%s] -> FAILED %s", chat_id, err)
            return False, f"{chat_id}: {err}", None

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                wait = backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)]
                logger.warning("Telegram sendMessage [%s] attempt %d/%d failed (%s). Retrying in %.1fs...", chat_id, attempt, max_retries, last_error, wait)
                time.sleep(wait)
                continue
        except requests.exceptions.RequestException as exc:
            err = f"RequestException: {exc}"
            logger.error("Telegram sendMessage [%s] -> FAILED %s", chat_id, err)
            return False, f"{chat_id}: {err}", None

    logger.error("Telegram sendMessage [%s] -> FAILED after %d attempts: %s", chat_id, max_retries, last_error)
    return False, f"{chat_id}: Failed after {max_retries} attempts ({last_error})", None


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    max_retries: int = 3,
    timeouts: Tuple[int, ...] = (12, 20, 30),
    backoff_seconds: Tuple[float, ...] = (2.0, 5.0, 10.0),
    reply_markup: Optional[Dict[str, Any]] = None,
    target_chat_ids: Optional[List[str]] = None,
    reply_to_message_id: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Send a Telegram message to one or more comma-separated Chat IDs in TELEGRAM_CHAT_ID
    (or an explicit `target_chat_ids` override).
    Each recipient is sent independently so one failed/blocked chat never stops the others.
    """
    ok, detail, _ = send_telegram_message_with_id(
        text=text,
        parse_mode=parse_mode,
        max_retries=max_retries,
        timeouts=timeouts,
        backoff_seconds=backoff_seconds,
        reply_markup=reply_markup,
        target_chat_ids=target_chat_ids,
        reply_to_message_id=reply_to_message_id,
    )
    return ok, detail


def send_telegram_message_with_id(
    text: str,
    parse_mode: str = "HTML",
    max_retries: int = 3,
    timeouts: Tuple[int, ...] = (12, 20, 30),
    backoff_seconds: Tuple[float, ...] = (2.0, 5.0, 10.0),
    reply_markup: Optional[Dict[str, Any]] = None,
    target_chat_ids: Optional[List[str]] = None,
    reply_to_message_id: Optional[int] = None,
) -> Tuple[bool, str, Optional[int]]:
    """Same as `send_telegram_message`, also returning the first delivered `message_id`."""
    token = _get_env_or_st_secret("TELEGRAM_BOT_TOKEN")
    chat_ids = (
        [str(cid).strip() for cid in target_chat_ids if str(cid).strip()]
        if target_chat_ids is not None
        else _parse_telegram_chat_ids()
    )

    if not token or token == "your_telegram_bot_token_here":
        return False, "TELEGRAM_BOT_TOKEN is missing or placeholder in .env.", None
    if not chat_ids:
        return False, "TELEGRAM_CHAT_ID is missing or placeholder in .env.", None

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    delivered = 0
    first_msg_id: Optional[int] = None
    details: List[str] = []
    for cid in chat_ids:
        ok, detail, msg_id = _send_single_telegram_message(
            url,
            cid,
            text,
            parse_mode,
            max_retries,
            timeouts,
            backoff_seconds,
            reply_markup=reply_markup,
            reply_to_message_id=reply_to_message_id,
        )
        if ok:
            delivered += 1
            if first_msg_id is None and msg_id is not None:
                first_msg_id = msg_id
        details.append(detail)

    return (delivered > 0), f"Delivered {delivered}/{len(chat_ids)} | " + "; ".join(details), first_msg_id


# ------------------------------------------------------------------------------
# Two-Way Telegram Webhook & Inline Keyboard Helpers
# ------------------------------------------------------------------------------

DEFAULT_WEBHOOK_URL = "https://prantt.onrender.com/telegram-webhook"


def build_outcome_keyboard(trade_id: int) -> Dict[str, Any]:
    """Tap 1 inline keyboard: trade outcome selection."""
    return {
        "inline_keyboard": [
            [
                {"text": "Won (TP)", "callback_data": f"out:{trade_id}:WIN"},
                {"text": "Lost (SL)", "callback_data": f"out:{trade_id}:LOSS"},
            ],
            [
                {"text": "Breakeven", "callback_data": f"out:{trade_id}:BE"},
                {"text": "Skipped", "callback_data": f"out:{trade_id}:SKIPPED"},
            ],
        ]
    }


def build_discipline_keyboard(trade_id: int) -> Dict[str, Any]:
    """Tap 2 inline keyboard: post-trade discipline tag selection."""
    return {
        "inline_keyboard": [
            [
                {"text": "Followed Rules 100%", "callback_data": f"disc:{trade_id}:RULE_FOLLOWED"},
            ],
            [
                {"text": "Chased / FOMO", "callback_data": f"disc:{trade_id}:FOMO_CHASE"},
                {"text": "Closed Early (Fear)", "callback_data": f"disc:{trade_id}:EARLY_EXIT"},
            ],
            [
                {"text": "Moved SL", "callback_data": f"disc:{trade_id}:MOVED_SL"},
                {"text": "Emotional Skip", "callback_data": f"disc:{trade_id}:EMOTIONAL_SKIP"},
            ],
        ]
    }


def build_trade_picker_keyboard(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Inline keyboard listing recent UNLOGGED / OPEN / UNAUDITED trades for `/log`."""
    rows: List[List[Dict[str, str]]] = []
    for t in trades:
        tid = int(t.get("signal_id") if t.get("signal_id") is not None else t["id"])
        side = str(t.get("side") or "").upper()
        status = str(t.get("status") or "").upper()
        exec_st = str(t.get("execution_status") or "").upper()
        badge = "UNLOGGED" if exec_st == "UNLOGGED" else status
        setup = str(t.get("setup") or "")
        short_setup = setup if len(setup) <= 22 else setup[:21] + "…"
        rows.append([
            {
                "text": f"#{tid} {side} {short_setup} [{badge}]",
                "callback_data": f"pick:{tid}",
            }
        ])
    return {"inline_keyboard": rows}


def _telegram_api_post(method: str, payload: Dict[str, Any], timeout: int = 15) -> Tuple[bool, str]:
    token = _get_env_or_st_secret("TELEGRAM_BOT_TOKEN")
    if not token or token == "your_telegram_bot_token_here":
        return False, "TELEGRAM_BOT_TOKEN is missing or placeholder in .env."
    url = f"https://api.telegram.org/bot{token}/{method}"
    try:
        resp = requests.post(url, json=payload, timeout=(timeout, timeout))
        if resp.status_code == 200:
            logger.info("Telegram %s -> HTTP 200 OK", method)
            return True, f"OK (HTTP 200)"
        desc = _telegram_error_description(resp)
        err = f"HTTP {resp.status_code}: {desc}"
        logger.error("Telegram %s -> FAILED %s", method, err)
        return False, err
    except requests.RequestException as exc:
        err = f"{type(exc).__name__}: {exc}"
        logger.error("Telegram %s -> FAILED %s", method, err)
        return False, err


def set_telegram_webhook(webhook_url: str = DEFAULT_WEBHOOK_URL) -> Tuple[bool, str]:
    """Register the Render webhook URL via Telegram Bot API `setWebhook`."""
    return _telegram_api_post(
        "setWebhook",
        {
            "url": webhook_url,
            "allowed_updates": ["message", "callback_query"],
        },
    )


def answer_callback_query(callback_query_id: str, text: str = "") -> Tuple[bool, str]:
    payload: Dict[str, Any] = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text[:200]
    return _telegram_api_post("answerCallbackQuery", payload, timeout=10)


def edit_telegram_message(
    chat_id: str | int,
    message_id: int,
    text: str,
    reply_markup: Optional[Dict[str, Any]] = None,
    parse_mode: str = "HTML",
) -> Tuple[bool, str]:
    payload: Dict[str, Any] = {
        "chat_id": str(chat_id),
        "message_id": int(message_id),
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    return _telegram_api_post("editMessageText", payload, timeout=12)


def edit_telegram_reply_markup(
    chat_id: str | int,
    message_id: int,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    payload: Dict[str, Any] = {
        "chat_id": str(chat_id),
        "message_id": int(message_id),
        "reply_markup": reply_markup if reply_markup is not None else {"inline_keyboard": []},
    }
    return _telegram_api_post("editMessageReplyMarkup", payload, timeout=12)


def test_telegram_connection() -> Tuple[bool, str]:
    """Send a quick verification ping to confirm Telegram delivery."""
    now_str = format_ist()
    msg = (
        "<b>✅ ICT/SMC Futures Intel — Telegram Connected</b>\n"
        f"Timestamp: <code>{html.escape(now_str)}</code>\n"
        "Models Active: <code>INTRADAY (1D→1H→10m/15m)</code> &amp; <code>SWING (1W→4H→1H)</code>\n"
        "Quota Mode: Pure-Python SMC pre-filter enabled."
    )
    return send_telegram_message(msg, parse_mode="HTML")


def _shorten_one_line(text: Any, max_len: int = 80) -> str:
    """Collapse whitespace to a single line and truncate cleanly."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _limit_words(text: Any, max_words: int = 20) -> str:
    """Collapse to one line and cap to at most `max_words` words."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    words = clean.split()
    if len(words) <= max_words:
        return clean
    return " ".join(words[:max_words]).rstrip(".,;:") + "."


def format_alert_message(
    model: str,
    symbol: str,
    verdict: Dict[str, Any],
    smc_json: Dict[str, Any],
    candle_ts: Optional[str] = None,
    news_warning: Optional[Dict[str, Any]] = None,
) -> str:
    direction = str(verdict.get("verdict", "WAIT")).upper()
    icon = "🟢" if direction == "LONG" else "🔴"
    order_type_disp = str(
        verdict.get("order_type")
        or ("BUY LIMIT" if direction == "LONG" else ("SELL LIMIT" if direction == "SHORT" else direction))
    ).upper()
    model_info = smc_json.get("models", {}).get(model, {}) or {}
    ob = model_info.get("active_intermediate_ob") or {}

    # Confidence & R:R
    conf = verdict.get("confidence", 0)
    rr_raw = verdict.get("risk_reward", "N/A")
    rr_str = f"{rr_raw:.2f}" if isinstance(rr_raw, (int, float)) else str(rr_raw)

    # Invalidation (non-truncated, built directly from HTF OB timeframe, direction, and distal edge)
    ob_tf = str(ob.get("timeframe") or ("1H" if model == "INTRADAY" else "4H")).upper()
    inval_op = "<" if direction == "LONG" else ">"
    distal_edge = ob.get("bottom") if direction == "LONG" else ob.get("top")
    inval_price = distal_edge if distal_edge is not None else verdict.get("stop_loss")
    sl_suffix = (
        f" ({html.escape(f'{ob_tf} close {inval_op} {inval_price}')})"
        if inval_price is not None
        else ""
    )

    # Target liquidity label
    targets = model_info.get("target_liquidity") or []
    target_label = (
        str(targets[0].get("source") or targets[0].get("label") or "").strip()
        if targets and isinstance(targets[0], dict)
        else ""
    )
    if not target_label:
        target_label = "PDH/PDL" if model == "INTRADAY" else "PWH/PWL"

    # Setup Context — Bullet 1: Bias & POI (strictly concise single line)
    htf_tf = "1D" if model == "INTRADAY" else "1W"
    htf_bias = str(model_info.get("htf_bias") or ("BULLISH" if direction == "LONG" else "BEARISH")).upper()
    sweep_note = ""
    recent_sweeps = (smc_json.get("liquidity") or {}).get("recent_sweeps") or []
    for sw in reversed(recent_sweeps):
        if (
            isinstance(sw, dict)
            and str(sw.get("timeframe", "")).lower() == htf_tf.lower()
            and str(sw.get("bias_implication", "")).upper() == htf_bias
        ):
            lvl = str(sw.get("level_name") or sw.get("type") or "").replace("_", " ").strip()
            if lvl:
                sweep_note = f" {lvl} sweep"
            break
    ob_range = (
        f"{str(ob.get('timeframe', '')).upper()} OB {ob.get('bottom')}–{ob.get('top')}"
        if ob and ob.get("bottom") is not None and ob.get("top") is not None
        else "No active OB"
    )
    bias_poi = f"{htf_tf} {htf_bias.title()}{sweep_note} | {ob_range}"

    # Setup Context — Bullet 2: LTF Trigger (10m/15m MSS or displacement level)
    ltf_triggers = model_info.get("ltf_triggers") or {}
    trigger_parts: List[str] = []
    chosen_tf = ""
    chosen_trig: Dict[str, Any] = {}
    for tf_key, trig in ltf_triggers.items():
        if not isinstance(trig, dict):
            continue
        if trig.get("ltf_mss"):
            chosen_tf, chosen_trig = tf_key, trig
            break
        if trig.get("ltf_displacement") and not chosen_trig:
            chosen_tf, chosen_trig = tf_key, trig
    if not chosen_trig and ltf_triggers:
        for tf_key, trig in ltf_triggers.items():
            if isinstance(trig, dict):
                chosen_tf, chosen_trig = tf_key, trig
                break
    if chosen_trig:
        if chosen_trig.get("ltf_mss") and chosen_trig.get("mss_level") is not None:
            trigger_parts.append(f"{chosen_tf} MSS @ {chosen_trig['mss_level']}")
        elif chosen_trig.get("ltf_displacement"):
            disp = chosen_trig.get("ltf_displacement_detail") or {}
            if disp.get("close") is not None:
                trigger_parts.append(f"{chosen_tf} Disp @ {disp['close']}")
            elif disp.get("atr_multiple") is not None:
                trigger_parts.append(f"{chosen_tf} Disp ({disp['atr_multiple']}x ATR)")
            else:
                trigger_parts.append(f"{chosen_tf} Disp")
        elif chosen_trig.get("mss_level") is not None:
            trigger_parts.append(f"{chosen_tf} MSS lvl {chosen_trig['mss_level']}")
        else:
            trigger_parts.append(f"{chosen_tf} pending")
    ltf_trigger_str = trigger_parts[0] if trigger_parts else "N/A"

    # 1-line explainer (strictly under 18 words, never truncated with ...)
    ob_tf = str(ob.get("timeframe", "")).upper() if ob else ""
    why_parts = [f"{htf_bias.title()}{sweep_note or ' bias'}"]
    if ob_tf:
        why_parts.append(f"into {ob_tf} OB")
    if chosen_trig:
        if chosen_trig.get("ltf_mss"):
            why_parts.append(f"with {chosen_tf} MSS confirmation")
        elif chosen_trig.get("ltf_displacement"):
            why_parts.append(f"with {chosen_tf} displacement")
    why_line = _limit_words(" ".join(why_parts) + ".", max_words=17)

    # Conditional News Warning (only if high-impact event active within ±30m)
    active_warn = news_warning or verdict.get("news_warning") or {}
    news_block = ""
    if active_warn.get("active"):
        events = [
            ev for ev in (active_warn.get("events") or [])
            if isinstance(ev, dict) and abs(float(ev.get("minutes_delta", 0) or 0)) <= 30
        ]
        if events:
            closest = min(events, key=lambda e: abs(float(e.get("minutes_delta", 0) or 0)))
            headline = _shorten_one_line(closest.get("title") or active_warn.get("summary") or "High-impact event", 70)
        else:
            headline = _shorten_one_line(active_warn.get("summary") or "High-impact event nearby", 70)
        news_block = f"⚠️ <b>NEWS WARNING:</b> {html.escape(headline)}\n\n"

    # Footer: single-line IST HH:MM timestamp
    alert_hhmm = format_ist_hhmm()
    footer = (
        f"🕒 {alert_hhmm} IST (Candle: {format_ist_hhmm(candle_ts)})"
        if candle_ts
        else f"🕒 {alert_hhmm} IST"
    )

    return (
        f"{icon} <b>{html.escape(order_type_disp)} | {html.escape(symbol)} ({html.escape(model)})</b>\n"
        f"<b>Confidence:</b> {html.escape(str(conf))}% | <b>R:R:</b> {html.escape(rr_str)}\n\n"
        f"<b>Execution Levels</b>\n"
        f"• <b>Limit Entry:</b> <code>{verdict.get('entry_price')}</code>\n"
        f"• <b>Minimum Stop Loss:</b> <code>{verdict.get('stop_loss')}</code>{sl_suffix}\n"
        f"• <b>Take Profit:</b> <code>{verdict.get('target_price')}</code> ({html.escape(target_label)})\n\n"
        f"<b>Setup Context</b>\n"
        f"• <b>Bias &amp; POI:</b> {html.escape(bias_poi)}\n"
        f"• <b>LTF Trigger:</b> {html.escape(ltf_trigger_str)}\n"
        f"💡 <b>Why:</b> {html.escape(why_line)}\n\n"
        f"{news_block}"
        f"{footer}"
    )


def _send_single_telegram_photo_with_id(
    url: str,
    chat_id: str,
    img_file: Path,
    safe_caption: str,
    parse_mode: str,
    max_retries: int,
    timeouts: Tuple[int, ...],
    backoff_seconds: Tuple[float, ...],
    reply_markup: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str, Optional[int]]:
    form_data: Dict[str, Any] = {
        "chat_id": chat_id,
        "caption": safe_caption,
        "parse_mode": parse_mode,
    }
    if reply_markup is not None:
        form_data["reply_markup"] = json.dumps(reply_markup)
    last_error = "Unknown error"
    for attempt in range(1, max_retries + 1):
        timeout = timeouts[min(attempt - 1, len(timeouts) - 1)]
        try:
            with img_file.open("rb") as fh:
                resp = requests.post(
                    url,
                    data=form_data,
                    files={"photo": (img_file.name, fh, "image/png")},
                    timeout=(timeout, timeout),
                )
            if resp.status_code == 200:
                msg_id: Optional[int] = None
                try:
                    raw_id = (resp.json().get("result") or {}).get("message_id")
                    if raw_id is not None:
                        msg_id = int(raw_id)
                except Exception:
                    msg_id = None
                logger.info("Telegram sendPhoto [%s] -> HTTP 200 OK (attempt %d/%d)", chat_id, attempt, max_retries)
                return True, f"{chat_id}: Photo OK (HTTP 200, attempt {attempt}/{max_retries})", msg_id

            desc = _telegram_error_description(resp)
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = 0.0
                try:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 0))
                except Exception:
                    pass
                last_error = f"HTTP {resp.status_code}: {desc}"
                logger.warning("Telegram sendPhoto [%s] -> %s (retrying...)", chat_id, last_error)
                if attempt < max_retries:
                    wait = max(retry_after, backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)])
                    time.sleep(wait)
                    continue
                logger.error("Telegram sendPhoto [%s] -> FAILED %s", chat_id, last_error)
                return False, f"{chat_id}: {last_error}", None

            err = f"HTTP {resp.status_code}: {desc}"
            logger.error("Telegram sendPhoto [%s] -> FAILED %s", chat_id, err)
            return False, f"{chat_id}: {err}", None

        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                wait = backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)]
                logger.warning("Telegram sendPhoto [%s] attempt %d/%d failed (%s). Retrying in %.1fs...", chat_id, attempt, max_retries, last_error, wait)
                time.sleep(wait)
                continue
        except requests.exceptions.RequestException as exc:
            err = f"RequestException: {exc}"
            logger.error("Telegram sendPhoto [%s] -> FAILED %s", chat_id, err)
            return False, f"{chat_id}: {err}", None

    logger.error("Telegram sendPhoto [%s] -> FAILED after %d attempts: %s", chat_id, max_retries, last_error)
    return False, f"{chat_id}: Failed after {max_retries} attempts ({last_error})", None


def _send_single_telegram_photo(
    url: str,
    chat_id: str,
    img_file: Path,
    safe_caption: str,
    parse_mode: str,
    max_retries: int,
    timeouts: Tuple[int, ...],
    backoff_seconds: Tuple[float, ...],
    reply_markup: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, str]:
    ok, detail, _ = _send_single_telegram_photo_with_id(
        url,
        chat_id,
        img_file,
        safe_caption,
        parse_mode,
        max_retries,
        timeouts,
        backoff_seconds,
        reply_markup=reply_markup,
    )
    return ok, detail


def send_telegram_photo_with_id(
    image_path: Path | str,
    caption: str,
    parse_mode: str = "HTML",
    max_retries: int = 3,
    timeouts: Tuple[int, ...] = (15, 25, 35),
    backoff_seconds: Tuple[float, ...] = (2.0, 5.0, 10.0),
    reply_markup: Optional[Dict[str, Any]] = None,
    target_chat_ids: Optional[List[str]] = None,
) -> Tuple[bool, str, Optional[int]]:
    """
    Send a PNG image with caption via Telegram Bot API `sendPhoto` to one or more
    comma-separated Chat IDs independently, returning `(ok, detail, primary_message_id)`.
    """
    token = _get_env_or_st_secret("TELEGRAM_BOT_TOKEN")
    chat_ids = (
        [str(cid).strip() for cid in target_chat_ids if str(cid).strip()]
        if target_chat_ids is not None
        else _parse_telegram_chat_ids()
    )

    if not token or token == "your_telegram_bot_token_here":
        return False, "TELEGRAM_BOT_TOKEN is missing or placeholder in .env.", None
    if not chat_ids:
        return False, "TELEGRAM_CHAT_ID is missing or placeholder in .env.", None

    img_file = Path(image_path)
    if not img_file.exists():
        return False, f"Image file not found: {img_file}", None

    # Guard against cutting HTML tags in half when Telegram enforces the 1024-char caption limit
    if len(caption) > 1024:
        safe_caption = caption[:1021] + "..."
        open_tags = re.findall(r"<(b|i|code|pre|u|s)>", safe_caption)
        close_tags = re.findall(r"</(b|i|code|pre|u|s)>", safe_caption)
        for tag in reversed(open_tags):
            if tag in close_tags:
                close_tags.remove(tag)
            else:
                safe_caption += f"</{tag}>"
    else:
        safe_caption = caption
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    delivered = 0
    details: List[str] = []
    primary_msg_id: Optional[int] = None
    for cid in chat_ids:
        ok, detail, msg_id = _send_single_telegram_photo_with_id(
            url,
            cid,
            img_file,
            safe_caption,
            parse_mode,
            max_retries,
            timeouts,
            backoff_seconds,
            reply_markup=reply_markup,
        )
        if ok:
            delivered += 1
            if primary_msg_id is None and msg_id is not None:
                primary_msg_id = msg_id
        details.append(detail)

    return (delivered > 0), f"Photo delivered {delivered}/{len(chat_ids)} | " + "; ".join(details), primary_msg_id


def send_telegram_photo(
    image_path: Path | str,
    caption: str,
    parse_mode: str = "HTML",
    max_retries: int = 3,
    timeouts: Tuple[int, ...] = (15, 25, 35),
    backoff_seconds: Tuple[float, ...] = (2.0, 5.0, 10.0),
    reply_markup: Optional[Dict[str, Any]] = None,
    target_chat_ids: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """
    Send a PNG image with caption via Telegram Bot API `sendPhoto` to one or more
    comma-separated Chat IDs in TELEGRAM_CHAT_ID independently.
    """
    ok, detail, _ = send_telegram_photo_with_id(
        image_path,
        caption=caption,
        parse_mode=parse_mode,
        max_retries=max_retries,
        timeouts=timeouts,
        backoff_seconds=backoff_seconds,
        reply_markup=reply_markup,
        target_chat_ids=target_chat_ids,
    )
    return ok, detail


def generate_setup_chart(
    symbol: str,
    setup: str,
    tier: str,
    entry: float,
    sl: float,
    tp: float,
    all_time_wr: float = 0.0,
    last_90d_wr: float = 0.0,
    output_path: Optional[Path | str] = None,
    df: Optional[pd.DataFrame] = None,
    chart_tf: str = "15m",
    ob_top: Optional[float] = None,
    ob_bottom: Optional[float] = None,
    ob_direction: Optional[str] = None,
    title_override: Optional[str] = None,
) -> Optional[Path]:
    """
    Render a lightweight dark-mode #0b0f19 candlestick chart PNG with Entry/SL/TP lines
    (and optional active OB box) via mplfinance (`Agg` backend, safe for Render 512MB RAM).

    If `df` is provided, reuses it directly with zero extra network calls; otherwise
    fetches the latest 100 candles for `symbol` on `chart_tf`.
    Returns Path on success, None on failure.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import mplfinance as mpf

        chart_df = df if (df is not None and not df.empty) else pd.DataFrame()
        if chart_df.empty:
            if data_fetcher.is_crypto_symbol(symbol):
                chart_df = data_fetcher.fetch_binance_klines(symbol, chart_tf, limit=100)
            else:
                oanda_key = os.getenv("OANDA_API_KEY", "").strip()
                lookup_sym = "XAU_USD" if symbol.upper().strip() in ("XAUUSD", "GOLD") else symbol.upper().strip()
                mapping = data_fetcher.resolve_tradfi_symbol(lookup_sym)
                if oanda_key:
                    try:
                        chart_df = data_fetcher.fetch_oanda_candles(mapping["oanda"], chart_tf, count=100)
                    except Exception as exc:
                        logger.warning("OANDA %s fetch failed for chart (%s); falling back.", chart_tf, exc)

                if chart_df is None or chart_df.empty:
                    chart_df = data_fetcher.fetch_yfinance_candles(mapping["yfinance"], chart_tf, limit=100)

        if chart_df is None or chart_df.empty:
            logger.warning("No candle data returned for chart (%s %s).", symbol, chart_tf)
            return None

        plot_df = chart_df.iloc[-100:].copy()
        if plot_df.index.tz is None:
            plot_df.index = plot_df.index.tz_localize("UTC")
        plot_df.index = plot_df.index.tz_convert(IST).tz_localize(None)
        plot_df.columns = [c.capitalize() for c in plot_df.columns]
        plot_df = plot_df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
        if plot_df.empty:
            return None

        mc = mpf.make_marketcolors(
            up="#22c55e",
            down="#ef4444",
            edge="inherit",
            wick="inherit",
            volume="in",
        )
        style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=mc,
            facecolor="#0b0f19",
            edgecolor="#1e293b",
            figcolor="#0b0f19",
            gridcolor="#1e293b",
            gridstyle="--",
            rc={
                "axes.labelcolor": "#cbd5e1",
                "xtick.color": "#94a3b8",
                "ytick.color": "#94a3b8",
                "text.color": "#f8fafc",
            },
        )

        out_file = Path(output_path) if output_path else (PROJECT_DIR / "temp_setup.png")
        title = title_override or (
            f"{symbol} | {setup} [{tier}] | "
            f"All-Time WR: {all_time_wr:.1f}% | 90d WR: {last_90d_wr:.1f}%"
        )

        line_vals: List[float] = []
        line_colors: List[str] = []
        line_styles: List[str] = []
        line_widths: List[float] = []
        legend_parts: List[str] = []
        for label, val, color, ls in (
            ("Entry", entry, "#3b82f6", "--"),
            ("SL", sl, "#ef4444", "-"),
            ("TP", tp, "#22c55e", "-"),
        ):
            if val is not None:
                fval = float(val)
                line_vals.append(fval)
                line_colors.append(color)
                line_styles.append(ls)
                line_widths.append(1.5)
                tag = "Blue --" if label == "Entry" else ("Red" if label == "SL" else "Green")
                legend_parts.append(f"{label}: {fval} ({tag})")

        plot_kwargs: Dict[str, Any] = dict(
            type="candle",
            style=style,
            title=title,
            volume=False,
            figsize=(12, 6.5),
            returnfig=True,
            datetime_format="%d %b %H:%M",
            xrotation=20,
        )
        if line_vals:
            plot_kwargs["hlines"] = dict(
                hlines=line_vals,
                colors=line_colors,
                linestyle=line_styles,
                linewidths=line_widths,
            )

        fig, axes = mpf.plot(plot_df, **plot_kwargs)
        ax = axes[0]

        # Highlight active Order Block zone when supplied
        if ob_top is not None and ob_bottom is not None and float(ob_top) > float(ob_bottom):
            ob_t, ob_b = float(ob_top), float(ob_bottom)
            is_bull = str(ob_direction or "").upper() == "BULLISH"
            ob_color = "#22c55e" if is_bull else "#ef4444"
            ax.axhspan(ob_b, ob_t, color=ob_color, alpha=0.14, zorder=0)
            ax.axhline(ob_t, color=ob_color, linestyle=":", linewidth=0.9, alpha=0.7)
            ax.axhline(ob_b, color=ob_color, linestyle=":", linewidth=0.9, alpha=0.7)
            legend_parts.append(f"OB: {ob_b}-{ob_t} ({str(ob_direction or '').upper() or 'ZONE'})")

        if legend_parts:
            ax.text(
                0.01,
                0.96,
                "   ".join(legend_parts),
                transform=ax.transAxes,
                fontsize=9,
                color="#e2e8f0",
                bbox=dict(facecolor="#111827", edgecolor="#334155", boxstyle="round,pad=0.3"),
            )

        out_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_file), dpi=130, bbox_inches="tight", facecolor="#0b0f19")
        plt.close(fig)
        return out_file
    except Exception as exc:
        logger.warning("Chart generation failed for %s (%s): %s", symbol, setup, exc)
        return None


SETUP_STATE_LABELS = {
    "STATE_A_HTF_ACH": "State A: Direct",
    "STATE_B_NO_ACH_MSS": "State B: 1H MSS Confirmed",
    "STATE_C_PYRAMID": "State C: Pyramid Add-on",
}

SL_ANCHOR_LABELS = {
    "10M_OB": "10m OB",
    "15M_OB": "15m OB",
    "1H_OB": "1H OB",
}

ENTRY_MODE_LABELS = {
    "OB_PROXIMAL": "OB Proximal Edge",
    "OB_50_CE": "OB 50% CE",
}


def format_webhook_alert_message(
    symbol: str,
    setup: str,
    tier: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    rr: float,
    win_rate_summary: str,
    ai_note: str = "",
    session: str = "",
    news_warning: Optional[Dict[str, Any]] = None,
    signal_id: Optional[int] = None,
    setup_state: Optional[str] = None,
    setup_type: Optional[str] = None,
    htf_achievement: Optional[bool] = None,
    ltf_achievement: Optional[bool] = None,
    cycle_type: Optional[str] = None,
    sl_anchor: Optional[str] = None,
    origin_tf: Optional[str] = None,
    origin_type: Optional[str] = None,
    origin_achieved: Optional[bool] = None,
    tp1_price: Optional[float] = None,
    tp2_price: Optional[float] = None,
    final_tp_price: Optional[float] = None,
    tp1_rr: Optional[float] = None,
    tp2_rr: Optional[float] = None,
    final_tp_rr: Optional[float] = None,
    cycle_path: Optional[str] = None,
    counter_trend_capped: bool = False,
    order_type: Optional[str] = None,
    entry_mode: Optional[str] = None,
    limit_entry_price: Optional[float] = None,
    current_price: Optional[float] = None,
    sl_distance: Optional[float] = None,
    risk_pips: Optional[float] = None,
    limit_expiry: Optional[str] = None,
    entry_reason: Optional[str] = None,
    sl_tight: Optional[float] = None,
    sl_safe: Optional[float] = None,
) -> str:
    """Build the clean, scannable HTML Telegram alert message for TradingView Limit Order webhooks."""
    direction = side.upper().strip()
    state_key = (setup_state or "").strip().upper()
    is_pyramid = state_key == "STATE_C_PYRAMID" or (setup_type or "").strip().upper() == "CONTINUATION_PYRAMID"
    icon = "🟢" if direction == "LONG" else "🔴"
    order_type_str = (order_type or ("BUY LIMIT" if direction == "LONG" else "SELL LIMIT")).strip().upper()
    header_prefix = "CONTINUATION / LOT-ADD — " if is_pyramid else ""
    model_label = setup or tier or "WEBHOOK"

    state_label = SETUP_STATE_LABELS.get(state_key, state_key or "State A: Direct")
    htf_ach_txt = "YES" if htf_achievement is True else ("NO" if htf_achievement is False else "N/A")
    ltf_ach_txt = "YES" if ltf_achievement is True else ("NO" if ltf_achievement is False else "N/A")
    anchor_key = (sl_anchor or "15M_OB").strip().upper()
    anchor_label = SL_ANCHOR_LABELS.get(anchor_key, anchor_key)
    cycle_label = (cycle_type or "NONE").strip() or "NONE"

    # Limit Entry Price, Entry Mode, and distance from current market price
    eff_limit = float(limit_entry_price if limit_entry_price is not None else entry)
    mode_key = (entry_mode or "OB_PROXIMAL").strip().upper()
    mode_label = ENTRY_MODE_LABELS.get(mode_key, mode_key)
    dist_note = ""
    if current_price is not None:
        diff = float(current_price) - eff_limit
        abs_diff = abs(diff)
        abs_pips = abs_diff * 10.0
        rel_word = "below market" if diff > 0 else ("above market" if diff < 0 else "at market")
        dist_note = f" | {abs_diff:.2f} pts ({abs_pips:.1f} pips) {rel_word}"

    # Minimum Stop-Loss distance
    eff_sl_dist = float(sl_distance) if sl_distance is not None else round(abs(eff_limit - float(sl)), 2)
    eff_risk_pips = float(risk_pips) if risk_pips is not None else round(eff_sl_dist * 10.0, 1)

    # Origin strength & achievement context
    o_tf = (origin_tf or "1H").strip().upper()
    o_type = (origin_type or "OB").strip().upper()
    dir_word = "Bullish" if direction == "LONG" else "Bearish"
    o_ach_bool = bool(origin_achieved) if origin_achieved is not None else bool(htf_achievement)
    o_ach_str = "YES — Broke Structure" if o_ach_bool else "NO — Unachieved (LTF MSS)"
    cap_tag = " [HTF Counter-Trend Cap]" if counter_trend_capped else ""
    cycle_path_str = (cycle_path or "").strip() or f"{o_tf} {o_type} -> {cycle_label}"
    origin_line = f"{o_tf} {dir_word} {o_type} (Achieved: {o_ach_str}){cap_tag} | Cycle: {cycle_path_str}"

    # Multi-TP Execution Lines (with exact R:R >= 3.0R & close percentages)
    tp_lines: List[str] = []
    if tp1_price is not None:
        eff_tp1_rr = float(tp1_rr) if tp1_rr is not None else float(rr)
        is_single = tp2_price is None and final_tp_price is None
        if is_single:
            tp_lines.append(f"• <b>Take Profit (TP1):</b> <code>{tp1_price}</code> ({eff_tp1_rr:.2f}R | Close 100%)")
        else:
            tp_lines.append(f"• <b>TP1:</b> <code>{tp1_price}</code> ({eff_tp1_rr:.2f}R | Close 55% + Move SL to BE)")
            if tp2_price is not None:
                eff_tp2_rr = float(tp2_rr) if tp2_rr is not None else 0.0
                tp_lines.append(f"• <b>TP2:</b> <code>{tp2_price}</code> ({eff_tp2_rr:.2f}R | Close 30%)")
            if final_tp_price is not None:
                eff_ftp_rr = float(final_tp_rr) if final_tp_rr is not None else 0.0
                runner_pct = 15 if tp2_price is not None else 45
                tp_lines.append(f"• <b>Final TP:</b> <code>{final_tp_price}</code> ({eff_ftp_rr:.2f}R | {runner_pct}% Runner)")
    else:
        tp_lines.append(f"• <b>Take Profit:</b> <code>{tp}</code> ({rr:.2f}R | {html.escape(cycle_label)})")

    # Setup Context — concise single-line summaries
    bias_poi = _shorten_one_line(f"{setup} [{tier}]" if tier else setup, max_len=45)
    ltf_trigger = (
        "1H MSS confirmed"
        if state_key == "STATE_B_NO_ACH_MSS"
        else ("Pyramid add-on" if is_pyramid else "Direct OB tap")
    )

    # Entry Logic & Pending Order Expiry / Invalidation
    expiry_txt = (limit_expiry or "").strip() or "Valid until opposing liquidity/POI hit or session end"
    entry_logic_txt = (entry_reason or "").strip() or f"{anchor_label} {mode_label}"
    inval_op = "<" if direction == "LONG" else ">"
    anchor_tf = re.split(r"[\s_]+", anchor_label)[0] if anchor_label else ("15m" if anchor_key == "15M_OB" else "1H")
    inval_note = f"{anchor_tf} close {inval_op} {sl}"

    # Optional State B Tight vs Safe SL comparison note
    sl_alt_note = ""
    if sl_tight is not None and sl_safe is not None and abs(float(sl_tight) - float(sl_safe)) > 0.01:
        sl_alt_note = f" | Tight 15m: {float(sl_tight):.2f} / Safe 1H: {float(sl_safe):.2f}"

    # 1-line explainer (strictly under 18 words, never truncated with ...)
    if ai_note and str(ai_note).strip():
        why_line = _limit_words(ai_note, max_words=17)
    else:
        cycle_desc = cycle_label.replace("_", " ").lower() if cycle_label != "NONE" else "setup"
        htf_desc = "proven" if htf_achievement is True else "active"
        ltf_desc = "1H MSS" if state_key == "STATE_B_NO_ACH_MSS" else ("LTF achievement" if ltf_achievement is True else "LTF trigger")
        if is_pyramid:
            raw_why = f"State C {order_type_str} in {cycle_desc} from {htf_desc} {anchor_label} with {ltf_desc}."
        elif state_key == "STATE_B_NO_ACH_MSS":
            raw_why = f"State B {order_type_str} in {cycle_desc} from {anchor_label} after 1H MSS."
        else:
            raw_why = f"State A {order_type_str} at {mode_label} from {htf_desc} {anchor_label}."
        why_line = _limit_words(raw_why, max_words=17)

    # Conditional News Warning (only if high-impact event active within ±30m)
    news_block = ""
    if news_warning and news_warning.get("active"):
        events = [
            ev for ev in (news_warning.get("events") or [])
            if isinstance(ev, dict) and abs(float(ev.get("minutes_delta", 0) or 0)) <= 30
        ]
        if events:
            closest = min(events, key=lambda e: abs(float(e.get("minutes_delta", 0) or 0)))
            headline = _shorten_one_line(closest.get("title") or news_warning.get("summary") or "High-impact event", 70)
        else:
            headline = _shorten_one_line(news_warning.get("summary") or "High-impact event nearby", 70)
        news_block = f"⚠️ <b>NEWS WARNING:</b> {html.escape(headline)}\n\n"

    alert_hhmm = format_ist_hhmm()
    footer = f"🕒 {alert_hhmm} IST"

    return (
        f"{icon} <b>{header_prefix}{html.escape(order_type_str)} | {html.escape(symbol)} ({html.escape(model_label)})</b>\n"
        f"<b>State:</b> {html.escape(state_label)} | <b>R:R (Limit):</b> {rr:.2f}:1\n\n"
        f"<b>Execution Levels</b>\n"
        f"• <b>Action / Order Type:</b> {icon} <b>{html.escape(order_type_str)}</b> (Pending Limit)\n"
        f"• <b>Limit Entry Price:</b> <code>{eff_limit:.2f}</code> ({html.escape(mode_label)}{html.escape(dist_note)})\n"
        f"• <b>Minimum Stop Loss:</b> <code>{float(sl):.2f}</code> (Risk: {eff_sl_dist:.2f} pts / {eff_risk_pips:.1f} pips | Anchor: {html.escape(anchor_label)}{html.escape(sl_alt_note)})\n"
        + "\n".join(tp_lines) + "\n\n"
        f"<b>Entry Logic &amp; Invalidation</b>\n"
        f"• <b>Trigger OB/FVG:</b> {html.escape(entry_logic_txt)}\n"
        f"• <b>Cancel Pending If:</b> {html.escape(expiry_txt)} | Invalidation: {html.escape(inval_note)}\n\n"
        f"<b>Setup Context</b>\n"
        f"• <b>Origin:</b> {html.escape(origin_line)}\n"
        f"• <b>Bias &amp; POI:</b> {html.escape(bias_poi)} (HTF Ach: {htf_ach_txt})\n"
        f"• <b>LTF Trigger:</b> {html.escape(ltf_trigger)} (LTF Ach: {ltf_ach_txt})\n"
        f"💡 <b>Why:</b> {html.escape(why_line)}\n\n"
        f"{news_block}"
        f"{footer}"
    )


def send_webhook_alert(
    symbol: str,
    setup: str,
    tier: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    rr: float,
    win_rate_summary: str,
    ai_note: str = "",
    session: str = "",
    all_time_wr: float = 0.0,
    last_90d_wr: float = 0.0,
    has_history: bool = True,
    news_warning: Optional[Dict[str, Any]] = None,
    signal_id: Optional[int] = None,
    target_chat_ids: Optional[List[str]] = None,
    setup_state: Optional[str] = None,
    setup_type: Optional[str] = None,
    htf_achievement: Optional[bool] = None,
    ltf_achievement: Optional[bool] = None,
    cycle_type: Optional[str] = None,
    sl_anchor: Optional[str] = None,
    origin_tf: Optional[str] = None,
    origin_type: Optional[str] = None,
    origin_achieved: Optional[bool] = None,
    tp1_price: Optional[float] = None,
    tp2_price: Optional[float] = None,
    final_tp_price: Optional[float] = None,
    tp1_rr: Optional[float] = None,
    tp2_rr: Optional[float] = None,
    final_tp_rr: Optional[float] = None,
    cycle_path: Optional[str] = None,
    counter_trend_capped: bool = False,
    order_type: Optional[str] = None,
    entry_mode: Optional[str] = None,
    limit_entry_price: Optional[float] = None,
    current_price: Optional[float] = None,
    sl_distance: Optional[float] = None,
    risk_pips: Optional[float] = None,
    limit_expiry: Optional[str] = None,
    entry_reason: Optional[str] = None,
    sl_tight: Optional[float] = None,
    sl_safe: Optional[float] = None,
) -> Tuple[bool, str, Optional[int]]:
    """
    Send a formatted Telegram alert for a TradingView webhook trade setup.
    Returns `(ok, detail, telegram_message_id)`.
    """
    msg = format_webhook_alert_message(
        symbol=symbol,
        setup=setup,
        tier=tier,
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        rr=rr,
        win_rate_summary=win_rate_summary,
        ai_note=ai_note,
        session=session,
        news_warning=news_warning,
        signal_id=signal_id,
        setup_state=setup_state,
        setup_type=setup_type,
        htf_achievement=htf_achievement,
        ltf_achievement=ltf_achievement,
        cycle_type=cycle_type,
        sl_anchor=sl_anchor,
        origin_tf=origin_tf,
        origin_type=origin_type,
        origin_achieved=origin_achieved,
        tp1_price=tp1_price,
        tp2_price=tp2_price,
        final_tp_price=final_tp_price,
        tp1_rr=tp1_rr,
        tp2_rr=tp2_rr,
        final_tp_rr=final_tp_rr,
        cycle_path=cycle_path,
        counter_trend_capped=counter_trend_capped,
        order_type=order_type,
        entry_mode=entry_mode,
        limit_entry_price=limit_entry_price,
        current_price=current_price,
        sl_distance=sl_distance,
        risk_pips=risk_pips,
        limit_expiry=limit_expiry,
        entry_reason=entry_reason,
        sl_tight=sl_tight,
        sl_safe=sl_safe,
    )

    state_key = (setup_state or "").strip().upper()
    state_label = SETUP_STATE_LABELS.get(state_key, state_key or "State A: Direct")
    anchor_key = (sl_anchor or "15M_OB").strip().upper()
    anchor_label = SL_ANCHOR_LABELS.get(anchor_key, anchor_key)
    chart_title = (
        f"{symbol} | {state_label} | SL: {anchor_label} | "
        f"All-Time WR: {all_time_wr:.1f}% | 90d WR: {last_90d_wr:.1f}%"
    )

    markup = build_outcome_keyboard(int(signal_id)) if signal_id is not None else None
    qualifies_photo = has_history and (
        (all_time_wr >= 60.0 or last_90d_wr >= 60.0)
        or (tier.strip().upper() == "A+" and max(all_time_wr, last_90d_wr) >= 80.0)
    )

    if qualifies_photo:
        chart_path = generate_setup_chart(
            symbol=symbol,
            setup=setup,
            tier=tier,
            entry=entry,
            sl=sl,
            tp=tp,
            all_time_wr=all_time_wr,
            last_90d_wr=last_90d_wr,
            output_path=PROJECT_DIR / "temp_setup.png",
            title_override=chart_title,
        )
        if chart_path is not None:
            try:
                ok, detail, msg_id = send_telegram_photo_with_id(
                    chart_path,
                    caption=msg,
                    parse_mode="HTML",
                    reply_markup=markup,
                    target_chat_ids=target_chat_ids,
                )
                if ok:
                    return True, detail, msg_id
                logger.warning("sendPhoto failed (%s); falling back to sendMessage.", detail)
            finally:
                try:
                    chart_path.unlink(missing_ok=True)
                except Exception:
                    pass

    return send_telegram_message_with_id(
        msg,
        parse_mode="HTML",
        reply_markup=markup,
        target_chat_ids=target_chat_ids,
    )


def format_lifecycle_alert_message(
    event_type: str,
    symbol: str,
    side: str,
    price: float,
    entry_price: float,
    tp1_rr: Optional[float] = None,
    tp2_rr: Optional[float] = None,
    final_tp_rr: Optional[float] = None,
    final_tp_price: Optional[float] = None,
    win_rate_pct: Optional[float] = None,
) -> str:
    """Format exact Telegram lifecycle alert templates for TP1, TP2, Final TP, SL, and BE."""
    ev = event_type.strip().upper()
    sym = symbol.strip().upper()
    direction = side.strip().upper()
    wr_str = f"{win_rate_pct:.1f}%" if win_rate_pct is not None else "N/A"
    p_str = f"{float(price):.2f}"
    e_str = f"{float(entry_price):.2f}"

    if ev == "LIMIT_FILLED":
        return (
            f"✅ LIMIT FILLED (NOW ACTIVE) | {sym} {direction} | "
            f"Filled at {e_str} | Monitoring SL/TP lifecycle"
        )
    if ev == "LIMIT_CANCELLED_MISSED":
        return (
            f"⏭️ LIMIT CANCELLED (MISSED) | {sym} {direction} | "
            f"Target ({p_str}) hit before limit entry ({e_str}) filled — excluded from win rate"
        )
    if ev == "TP1_HIT":
        rr_s = f"{float(tp1_rr or 0.0):.2f}"
        return (
            f"🎯 TP1 HIT (+{rr_s}R) | {sym} {direction} | Price: {p_str} | "
            f"Action: Close 55% &amp; Move SL to Breakeven ({e_str}) | "
            f"Updated Win-Rate: {wr_str}"
        )
    if ev == "TP2_HIT":
        rr_s = f"{float(tp2_rr or 0.0):.2f}"
        ftp_s = f"{float(final_tp_price):.2f}" if final_tp_price is not None else "N/A"
        return (
            f"🚀 TP2 HIT (+{rr_s}R) | {sym} {direction} | Price: {p_str} | "
            f"Action: Close 30%, Runner active to Final TP ({ftp_s})"
        )
    if ev == "FINAL_TP_HIT":
        rr_s = f"{float(final_tp_rr or 0.0):.2f}"
        return (
            f"🏆 FINAL TP HIT (+{rr_s}R) | {sym} {direction} | "
            f"Full HTF Cycle Completed at {p_str}!"
        )
    if ev == "SL_HIT":
        return (
            f"🛑 STOP-LOSS HIT (-1.0R) | {sym} {direction} | Stopped at {p_str} | "
            f"Updated Win-Rate: {wr_str}"
        )
    if ev == "BE_HIT":
        rr_s = f"{float(tp1_rr or 0.0):.2f}"
        return (
            f"🛡️ BREAKEVEN STOP HIT | {sym} {direction} | "
            f"Runner closed at entry ({e_str}) — TP1 (+{rr_s}R) Locked In!"
        )
    return f"ℹ️ {ev} | {sym} {direction} | Price: {p_str}"


def send_lifecycle_alert(
    event_type: str,
    symbol: str,
    side: str,
    price: float,
    entry_price: float,
    tp1_rr: Optional[float] = None,
    tp2_rr: Optional[float] = None,
    final_tp_rr: Optional[float] = None,
    final_tp_price: Optional[float] = None,
    win_rate_pct: Optional[float] = None,
    reply_to_message_id: Optional[int] = None,
    trade_id: Optional[int] = None,
) -> Tuple[bool, str]:
    """Send a reply-linked (or standalone) Telegram lifecycle alert."""
    msg = format_lifecycle_alert_message(
        event_type=event_type,
        symbol=symbol,
        side=side,
        price=price,
        entry_price=entry_price,
        tp1_rr=tp1_rr,
        tp2_rr=tp2_rr,
        final_tp_rr=final_tp_rr,
        final_tp_price=final_tp_price,
        win_rate_pct=win_rate_pct,
    )
    markup = (
        build_outcome_keyboard(int(trade_id))
        if (trade_id is not None and event_type.strip().upper() in ("FINAL_TP_HIT", "SL_HIT", "BE_HIT"))
        else None
    )
    return send_telegram_message(
        msg,
        parse_mode="HTML",
        reply_markup=markup,
        reply_to_message_id=reply_to_message_id,
    )


def send_webhook_close_alert(
    symbol: str,
    setup: str,
    side: str,
    status: str,
    entry: float,
    sl: float,
    tp: float,
    rr: float,
    win_rate_summary: str,
    trade_id: Optional[int] = None,
) -> Tuple[bool, str]:
    """
    Send a Telegram notification when an OPEN webhook trade hits TP or SL.
    When `trade_id` is supplied, attaches the Tap 1 inline keyboard to audit
    execution outcome and post-trade discipline.
    """
    icon = "✅" if status == "WIN" else "❌"
    alert_time = format_ist()
    audit_prompt = (
        f"\n\n<b>Tap 1 — Confirm Outcome for Trade #{trade_id}:</b>"
        if trade_id is not None
        else ""
    )
    msg = (
        f"{icon} <b>TRADE CLOSED — {html.escape(status)}</b>\n"
        f"Closed Time: <code>{html.escape(alert_time)}</code>\n"
        f"Symbol: <code>{html.escape(symbol)}</code> | Side: <code>{html.escape(side)}</code>\n"
        f"Setup: <code>{html.escape(setup)}</code>\n"
        f"Entry: <code>{entry}</code> | SL: <code>{sl}</code> | TP: <code>{tp}</code> | R:R: <code>{rr:.2f}:1</code>\n"
        f"Updated Win Rate: <code>{html.escape(win_rate_summary)}</code>"
        f"{audit_prompt}"
    )
    markup = build_outcome_keyboard(int(trade_id)) if trade_id is not None else None
    return send_telegram_message(msg, parse_mode="HTML", reply_markup=markup)


# ------------------------------------------------------------------------------
# Sunday Weekly AI Leak Review
# ------------------------------------------------------------------------------

RULE_BROKEN_TAGS = ("FOMO_CHASE", "EARLY_EXIT", "MOVED_SL")
LEAK_AUDIT_TAGS = ("FOMO_CHASE", "EARLY_EXIT", "MOVED_SL", "EMOTIONAL_SKIP")


def run_weekly_audit(
    db_path: Optional[Path | str] = None,
    notify: bool = True,
) -> Dict[str, Any]:
    """
    Personalized multi-tenant Sunday Weekly AI Leak Review.
    Loops over every registered user_id, queries ONLY that user's Rule-Broken
    (FOMO_CHASE, EARLY_EXIT, MOVED_SL) and EMOTIONAL_SKIP rows from `user_trades`
    in the last 7 days, generates a personalized Gemini leak review, and sends
    each report privately to that specific `user_id` only.
    """
    target_db = Path(db_path) if db_path else (PROJECT_DIR / "xauusd_trades.db")
    if not db_manager.is_postgres(target_db) and not target_db.exists():
        return {
            "status": "error",
            "error": f"Database not found: {target_db}",
            "total_users": 0,
            "total_flagged": 0,
            "flagged_count": 0,
            "users": {},
        }

    with db_manager.get_db(target_db) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "user_profiles" not in tables:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    user_name TEXT,
                    pin TEXT
                )
                """
            )
        if "user_trades" not in tables:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_trades (
                    id INTEGER PRIMARY KEY,
                    signal_id INTEGER,
                    user_id TEXT,
                    user_name TEXT,
                    timestamp TEXT,
                    symbol TEXT,
                    setup TEXT,
                    tier TEXT,
                    side TEXT,
                    entry REAL,
                    sl REAL,
                    tp REAL,
                    rr REAL,
                    status TEXT,
                    execution_status TEXT DEFAULT 'UNLOGGED',
                    discipline_tag TEXT DEFAULT 'UNAUDITED',
                    actual_r REAL,
                    UNIQUE(signal_id, user_id)
                )
                """
            )

        dir_map: Dict[str, str] = {}
        for u in load_user_directory():
            dir_map[u["user_id"]] = u["user_name"]
        for row in conn.execute("SELECT user_id, user_name FROM user_profiles").fetchall():
            uid = str(row["user_id"]).strip()
            if uid and uid not in dir_map:
                dir_map[uid] = str(row["user_name"] or f"User {uid[-4:]}")

        user_ids = list(dir_map.keys())
        now_ist = format_ist()
        per_user_results: Dict[str, Dict[str, Any]] = {}
        total_flagged = 0

        for uid in user_ids:
            uname = dir_map[uid]
            rows = conn.execute(
                """
                SELECT * FROM user_trades
                WHERE user_id = ?
                  AND discipline_tag IN ('FOMO_CHASE', 'EARLY_EXIT', 'MOVED_SL', 'EMOTIONAL_SKIP')
                  AND datetime(timestamp) >= datetime('now', '-7 days')
                ORDER BY datetime(timestamp) DESC, id DESC
                """,
                (uid,),
            ).fetchall()
            flagged = [dict(r) for r in rows]
            total_flagged += len(flagged)

            tag_counts: Dict[str, int] = {tag: 0 for tag in LEAK_AUDIT_TAGS}
            for t in flagged:
                tag = str(t.get("discipline_tag") or "").upper()
                if tag in tag_counts:
                    tag_counts[tag] += 1

            ai_review = ai_engine.generate_weekly_leak_review(flagged, user_name=uname)
            breakdown_lines = " | ".join(f"{k}: {v}" for k, v in tag_counts.items())
            msg = (
                f"<b>🧠 WEEKLY AI DISCIPLINE &amp; LEAK REVIEW — {html.escape(uname)}</b>\n"
                f"Report Time: <code>{html.escape(now_ist)}</code>\n"
                f"Window: <code>Last 7 Days</code> | Flagged Trades: <code>{len(flagged)}</code>\n"
                f"Breakdown: <code>{html.escape(breakdown_lines)}</code>\n\n"
                f"{html.escape(ai_review[:3200])}"
            )

            telegram_sent = False
            telegram_detail = "Skipped (notify=false)"
            if notify:
                telegram_sent, telegram_detail = send_telegram_message(
                    msg, parse_mode="HTML", target_chat_ids=[uid]
                )

            per_user_results[uid] = {
                "user_id": uid,
                "user_name": uname,
                "flagged_count": len(flagged),
                "tag_counts": tag_counts,
                "flagged_trades": flagged,
                "ai_review": ai_review,
                "telegram_sent": telegram_sent,
                "telegram_detail": telegram_detail,
            }

    return {
        "status": "ok",
        "db_path": str(target_db),
        "generated_at_ist": now_ist,
        "total_users": len(per_user_results),
        "total_flagged": total_flagged,
        "flagged_count": total_flagged,
        "users": per_user_results,
    }


# ------------------------------------------------------------------------------
# Single Scan Cycle & Candle-Close Scheduler
# ------------------------------------------------------------------------------

def _latest_ltf_timestamp(smc_json: Dict[str, Any], model: str) -> str:
    triggers = smc_json.get("models", {}).get(model, {}).get("ltf_triggers", {})
    ts_list = [
        t.get("latest_candle_timestamp")
        for t in triggers.values()
        if isinstance(t, dict) and t.get("latest_candle_timestamp")
    ]
    return max(ts_list) if ts_list else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")


def run_scan_once(symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run one pure-Python pre-filtered scan across all watchlist symbols."""
    watchlist = symbols or load_watchlist()
    history = load_alert_history()
    news = data_fetcher.get_macro_news(limit_per_feed=8, max_total=12)
    news_warning = data_fetcher.check_news_warning(news, window_minutes=30)

    stats = {
        "symbols_scanned": 0,
        "gemini_calls": 0,
        "alerts_sent": 0,
        "news_warning": news_warning,
        "errors": [],
    }

    for symbol in watchlist:
        try:
            market_data = data_fetcher.fetch_multi_timeframe(symbol)
            # Silent background evaluation of shadow 1H continuation OBs on latest candle
            # + live multi-stage TP1/TP2/Final TP/SL/BE lifecycle monitoring
            try:
                tfs = market_data.get("timeframes", {})
                ref_df = tfs.get("15m") if (tfs.get("15m") is not None and not tfs.get("15m").empty) else tfs.get("1h")
                if ref_df is not None and not ref_df.empty:
                    latest_bar = ref_df.iloc[-1]
                    bar_hi = float(latest_bar["high"])
                    bar_lo = float(latest_bar["low"])
                    shadow_logger.evaluate_shadow_obs(
                        symbol,
                        bar_hi,
                        bar_lo,
                        candle_time=ref_df.index[-1],
                    )
                    import webhook_tracker as _wt
                    _wt.evaluate_active_trades_lifecycle(
                        symbol=symbol,
                        candle_high=bar_hi,
                        candle_low=bar_lo,
                        notify=True,
                    )
            except Exception as shadow_exc:
                logger.debug("Shadow/lifecycle eval skipped for %s: %s", symbol, shadow_exc)
            smc_json = smc_detector.analyze_all_timeframes(symbol, market_data=market_data)
            stats["symbols_scanned"] += 1
        except Exception as exc:
            msg = f"{symbol} fetch/detect failed: {exc}"
            logger.error(msg)
            stats["errors"].append(msg)
            continue

        for mode in ("INTRADAY", "SWING"):
            model_state = smc_json.get("models", {}).get(mode, {})
            if not model_state.get("prefilter_pass"):
                bias = model_state.get("htf_bias", "NEUTRAL")
                ob = model_state.get("active_intermediate_ob")
                ob_desc = f"{ob['direction']}[{ob['bottom']}-{ob['top']}]" if ob else "None"
                targets = model_state.get("target_liquidity", [])
                tgt_desc = f"{targets[0]['source']}@{targets[0]['price']}" if targets else "None"
                ltf_trigs = model_state.get("ltf_triggers", {})
                ltf_ready = [k for k, t in ltf_trigs.items() if isinstance(t, dict) and t.get("prefilter_ready")]
                logger.info(
                    "[%s] %s: Pre-filter WAIT (bias=%s, ob=%s, ltf_ready=%s, target=%s; 0 Gemini tokens used).",
                    mode, symbol, bias, ob_desc, ltf_ready or "none", tgt_desc,
                )
                continue

            candle_ts = _latest_ltf_timestamp(smc_json, mode)
            dedup_prefix = f"{mode}|{symbol}|{candle_ts}|"
            if any(k.startswith(dedup_prefix) for k in history):
                logger.info("[%s] %s: Already evaluated/alerted for %s.", mode, symbol, candle_ts)
                continue

            logger.info("[%s] %s: OB tap + LTF displacement CONFIRMED -> calling Gemini...", mode, symbol)
            stats["gemini_calls"] += 1
            verdict = ai_engine.evaluate_setup(
                symbol=symbol,
                mode=mode,
                smc_json=smc_json,
                flow_data=market_data.get("flow"),
                news_data=news,
                news_warning=news_warning,
            )

            direction = verdict.get("verdict", "WAIT")
            if direction not in ("LONG", "SHORT"):
                logger.info("[%s] %s: Gemini gatekeeper returned WAIT.", mode, symbol)
                continue

            alert_key = f"{dedup_prefix}{direction}"
            message = format_alert_message(
                mode, symbol, verdict, smc_json, candle_ts=candle_ts, news_warning=news_warning
            )

            # Render lightweight mplfinance chart (reusing fetched candles) and send via sendPhoto
            tfs = market_data.get("timeframes", {})
            preferred_tfs = ("15m", "1h") if mode == "INTRADAY" else ("1h", "4h", "15m")
            chart_tf = preferred_tfs[0]
            chart_df = pd.DataFrame()
            for cand_tf in preferred_tfs:
                cand_df = tfs.get(cand_tf)
                if cand_df is not None and not cand_df.empty:
                    chart_tf = cand_tf
                    chart_df = cand_df
                    break

            ob_info = model_state.get("active_intermediate_ob") or {}
            safe_sym = re.sub(r"[^A-Za-z0-9_-]", "_", symbol)
            chart_out = PROJECT_DIR / f"temp_scan_{safe_sym}_{mode.lower()}.png"
            chart_title = (
                f"{symbol} ({chart_tf.upper()}) | {mode} {direction} | "
                f"Conf: {verdict.get('confidence', 0)}% | R:R: {verdict.get('risk_reward', 'N/A')}"
            )
            chart_path = generate_setup_chart(
                symbol=symbol,
                setup=mode,
                tier=direction,
                entry=verdict.get("entry_price"),
                sl=verdict.get("stop_loss"),
                tp=verdict.get("target_price"),
                output_path=chart_out,
                df=chart_df if not chart_df.empty else None,
                chart_tf=chart_tf,
                ob_top=ob_info.get("top"),
                ob_bottom=ob_info.get("bottom"),
                ob_direction=ob_info.get("direction"),
                title_override=chart_title,
            )

            ok = False
            detail = ""
            if chart_path is not None:
                try:
                    ok, detail = send_telegram_photo(
                        chart_path,
                        caption=message,
                        parse_mode="HTML",
                    )
                    if not ok:
                        logger.warning(
                            "[%s] %s: sendPhoto failed (%s); falling back to sendMessage.",
                            mode, symbol, detail,
                        )
                finally:
                    try:
                        chart_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            else:
                logger.warning("[%s] %s: Chart image unavailable; falling back to sendMessage.", mode, symbol)

            if not ok:
                ok, detail = send_telegram_message(message)
            if ok:
                stats["alerts_sent"] += 1
                history[alert_key] = {
                    "symbol": symbol,
                    "model": mode,
                    "verdict": direction,
                    "candle_timestamp": candle_ts,
                    "candle_timestamp_ist": format_ist(candle_ts),
                    "sent_at": format_ist(),
                    "entry_price": verdict.get("entry_price"),
                    "stop_loss": verdict.get("stop_loss"),
                    "target_price": verdict.get("target_price"),
                }
                save_alert_history(history)
                append_trade_journal(mode, symbol, verdict, notes=f"Candle {format_ist(candle_ts)}")
                logger.info("[%s] %s: Telegram alert sent (%s).", mode, symbol, detail)
            else:
                err_msg = f"[{mode}] {symbol} Telegram send failed: {detail}"
                logger.error(err_msg)
                stats["errors"].append(err_msg)

    return stats


def _seconds_until_next_close(buffer_seconds: int = 8) -> float:
    """
    Sleep until the next 10-minute or 15-minute UTC candle close (+ small buffer
    so exchange candles are finalized before fetching).
    """
    now = datetime.now(timezone.utc)
    # Candidate minutes: 0, 10, 15, 20, 30, 40, 45, 50
    marks = (0, 10, 15, 20, 30, 40, 45, 50, 60)
    next_min = next(m for m in marks if m > now.minute)
    target = now.replace(second=0, microsecond=0)
    if next_min == 60:
        target = target.replace(minute=0) + timedelta(hours=1)
    else:
        target = target.replace(minute=next_min)
    target += timedelta(seconds=buffer_seconds)
    return max(5.0, (target - now).total_seconds())


def run_forever() -> None:
    logger.info("Starting 24/7 ICT/SMC alert worker (aligned to 10m & 15m closes)...")
    while True:
        try:
            summary = run_scan_once()
            logger.info("Scan complete: %s", summary)
        except Exception as exc:
            logger.exception("Unhandled scanner error: %s", exc)
        wait_sec = _seconds_until_next_close()
        logger.info("Sleeping %.0f seconds until next 10m/15m candle close...", wait_sec)
        time.sleep(wait_sec)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="ICT/SMC Futures Telegram Alert Worker")
    parser.add_argument("--once", action="store_true", help="Run a single scan cycle and exit.")
    parser.add_argument("--test-telegram", action="store_true", help="Send a test Telegram message and exit.")
    parser.add_argument("--weekly-audit", action="store_true", help="Run the 7-day AI discipline leak review and send to Telegram.")
    parser.add_argument("--db-path", type=str, default=None, help="Optional SQLite DB path override for --weekly-audit.")
    parser.add_argument("--no-notify", action="store_true", help="Skip Telegram delivery for --weekly-audit dry runs.")
    args = parser.parse_args()

    if args.test_telegram:
        success, info = test_telegram_connection()
        print(f"Telegram Test: {'SUCCESS' if success else 'FAILED'} — {info}")
        raise SystemExit(0 if success else 1)

    if args.weekly_audit:
        result = run_weekly_audit(db_path=args.db_path, notify=not args.no_notify)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result.get("status") == "ok" else 1)

    if args.once:
        result = run_scan_once()
        print(json.dumps(result, indent=2))
    else:
        run_forever()
