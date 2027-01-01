"""
XAUUSD ICT/SMC TradingView Webhook Tracker (FastAPI + SQLite `xauusd_trades.db`).

Endpoints:
- POST /tv-webhook
    * action == "NEW_TRADE":
        Queries dual win rates for the exact `setup` tag (All-Time + Last 90 Days),
        logs the new trade as `OPEN` with ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`),
        and forwards the setup + tier + R:R + dual win-rate summary to the existing
        Gemini (`ai_engine.review_webhook_setup`) & Telegram (`alert_worker.send_webhook_alert`)
        pipeline.
    * action == "CLOSE_CHECK":
        Checks all `OPEN` trades against bar-close `high` and `low`:
        - LONG:  WIN if high >= tp, LOSS if low <= sl
        - SHORT: WIN if low <= tp, LOSS if high >= sl
- GET /stats:
    Returns All-Time and Last 90-Day win rates grouped by setup.
- GET /health:
    Health check endpoint.

Run locally:
    uvicorn webhook_tracker:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import html
import hmac
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel, Field

import ai_engine
import alert_worker
import data_fetcher
import db_manager
import shadow_logger

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "xauusd_trades.db"
IST = ZoneInfo("Asia/Kolkata")
SESSION_ORDER = ("Asian", "London", "New York", "Off-Hours / Rollover")

DEFAULT_SCAN_SECRET_KEY = "ict-smc-scan-7f9c2a8b"
SCAN_COOLDOWN_SECONDS = 60.0
MIN_RR_FILTER = 3.0
VALID_SETUP_STATES = (
    "STATE_A_HTF_ACH",
    "STATE_B_NO_ACH_MSS",
    "STATE_C_PYRAMID",
)
VALID_SL_ANCHORS = ("10M_OB", "15M_OB", "1H_OB")
DEFAULT_LIMIT_EXPIRY = "Valid until opposing liquidity/POI hit or session end"
VALID_ORDER_TYPES = ("BUY LIMIT", "SELL LIMIT", "MARKET")
VALID_ENTRY_MODES = ("OB_PROXIMAL", "OB_50_CE")
XAUUSD_PIP_MULT = 10.0
_scan_lock = threading.Lock()
_scan_running = False
_last_scan_started_ts = 0.0


def classify_model(setup: str) -> str:
    s = (setup or "").strip()
    if s.startswith("Daily_"):
        return "Intraday (1D/1H)"
    if s.startswith("Weekly_"):
        return "Swing (1W/4H)"
    return "Other"


def classify_ist_session(raw_ts: Any) -> Dict[str, Any]:
    """
    Classify a trade entry timestamp into ICT Killzones/Sessions in IST (Asia/Kolkata):
    - Asian Session:        05:30 - 12:29 IST
    - London Session:       12:30 - 17:59 IST
    - New York Session:     18:00 - 02:29 IST
    - Off-Hours / Rollover: 02:30 - 05:29 IST
    Also flags the trader's prime window: 12:00 - 15:00 IST.
    """
    try:
        ts = pd.Timestamp(raw_ts)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        dt_ist = ts.tz_convert(IST)
    except Exception:
        dt_ist = datetime.now(IST)

    mins = dt_ist.hour * 60 + dt_ist.minute
    if 330 <= mins <= 749:        # 05:30 - 12:29
        session = "Asian"
    elif 750 <= mins <= 1079:     # 12:30 - 17:59
        session = "London"
    elif mins >= 1080 or mins <= 149:  # 18:00 - 02:29
        session = "New York"
    else:                         # 02:30 - 05:29
        session = "Off-Hours / Rollover"

    # Prime window: 12:00 PM - 3:00 PM IST (inclusive of 12:00..15:00)
    is_prime = 720 <= mins <= 900
    label = f"{session} ★ (Prime 12–3 PM IST)" if is_prime else session
    return {
        "session": session,
        "label": label,
        "is_prime_window": is_prime,
        "ist_time": dt_ist.strftime("%Y-%m-%d %H:%M:%S IST"),
    }

app = FastAPI(
    title="XAUUSD ICT/SMC Webhook Tracker",
    version="1.0.0",
    description="Tracks TradingView ICT/SMC webhook trades with All-Time and Last 90-Day win rates.",
)


# ------------------------------------------------------------------------------
# SQLite Helpers
# ------------------------------------------------------------------------------

def utc_iso_now() -> str:
    """Return strict ISO-8601 UTC timestamp: YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_db(db_path: Path = DB_PATH) -> Iterator[Any]:
    with db_manager.get_db(db_path) as conn:
        yield conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY,
                timestamp TEXT,
                symbol TEXT,
                setup TEXT,
                tier TEXT,
                side TEXT,
                entry REAL,
                sl REAL,
                tp REAL,
                rr REAL,
                status TEXT
            )
            """
        )
        # Safe additive migrations on master `trades` preserving all existing historical rows
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(trades)").fetchall()
        }
        migrations = (
            ("execution_status", "ALTER TABLE trades ADD COLUMN execution_status TEXT DEFAULT 'EXECUTED'"),
            ("discipline_tag", "ALTER TABLE trades ADD COLUMN discipline_tag TEXT DEFAULT 'UNAUDITED'"),
            ("actual_r", "ALTER TABLE trades ADD COLUMN actual_r REAL"),
            ("setup_state", "ALTER TABLE trades ADD COLUMN setup_state TEXT"),
            ("htf_achievement", "ALTER TABLE trades ADD COLUMN htf_achievement INTEGER"),
            ("ltf_achievement", "ALTER TABLE trades ADD COLUMN ltf_achievement INTEGER"),
            ("cycle_type", "ALTER TABLE trades ADD COLUMN cycle_type TEXT"),
            ("sl_anchor", "ALTER TABLE trades ADD COLUMN sl_anchor TEXT"),
            ("origin_tf", "ALTER TABLE trades ADD COLUMN origin_tf TEXT"),
            ("origin_type", "ALTER TABLE trades ADD COLUMN origin_type TEXT"),
            ("origin_achieved", "ALTER TABLE trades ADD COLUMN origin_achieved INTEGER"),
            ("tp1_price", "ALTER TABLE trades ADD COLUMN tp1_price REAL"),
            ("tp2_price", "ALTER TABLE trades ADD COLUMN tp2_price REAL"),
            ("final_tp_price", "ALTER TABLE trades ADD COLUMN final_tp_price REAL"),
            ("tp1_rr", "ALTER TABLE trades ADD COLUMN tp1_rr REAL"),
            ("tp2_rr", "ALTER TABLE trades ADD COLUMN tp2_rr REAL"),
            ("final_tp_rr", "ALTER TABLE trades ADD COLUMN final_tp_rr REAL"),
            ("cycle_path", "ALTER TABLE trades ADD COLUMN cycle_path TEXT"),
            ("counter_trend_capped", "ALTER TABLE trades ADD COLUMN counter_trend_capped INTEGER"),
            ("tp1_hit", "ALTER TABLE trades ADD COLUMN tp1_hit INTEGER DEFAULT 0"),
            ("tp1_hit_at", "ALTER TABLE trades ADD COLUMN tp1_hit_at TEXT"),
            ("tp2_hit", "ALTER TABLE trades ADD COLUMN tp2_hit INTEGER DEFAULT 0"),
            ("tp2_hit_at", "ALTER TABLE trades ADD COLUMN tp2_hit_at TEXT"),
            ("final_tp_hit", "ALTER TABLE trades ADD COLUMN final_tp_hit INTEGER DEFAULT 0"),
            ("final_tp_hit_at", "ALTER TABLE trades ADD COLUMN final_tp_hit_at TEXT"),
            ("sl_hit", "ALTER TABLE trades ADD COLUMN sl_hit INTEGER DEFAULT 0"),
            ("sl_hit_at", "ALTER TABLE trades ADD COLUMN sl_hit_at TEXT"),
            ("active_sl", "ALTER TABLE trades ADD COLUMN active_sl REAL"),
            ("trade_status", "ALTER TABLE trades ADD COLUMN trade_status TEXT"),
            ("telegram_message_id", "ALTER TABLE trades ADD COLUMN telegram_message_id INTEGER"),
            ("order_type", "ALTER TABLE trades ADD COLUMN order_type TEXT"),
            ("entry_mode", "ALTER TABLE trades ADD COLUMN entry_mode TEXT"),
            ("fill_status", "ALTER TABLE trades ADD COLUMN fill_status TEXT"),
            ("limit_entry_price", "ALTER TABLE trades ADD COLUMN limit_entry_price REAL"),
            ("limit_expiry", "ALTER TABLE trades ADD COLUMN limit_expiry TEXT"),
            ("current_price_at_signal", "ALTER TABLE trades ADD COLUMN current_price_at_signal REAL"),
            ("sl_distance", "ALTER TABLE trades ADD COLUMN sl_distance REAL"),
            ("risk_pips", "ALTER TABLE trades ADD COLUMN risk_pips REAL"),
            ("rr_ratio", "ALTER TABLE trades ADD COLUMN rr_ratio REAL"),
            ("sl_tight", "ALTER TABLE trades ADD COLUMN sl_tight REAL"),
            ("sl_safe", "ALTER TABLE trades ADD COLUMN sl_safe REAL"),
            ("filled_at", "ALTER TABLE trades ADD COLUMN filled_at TEXT"),
            ("cancelled_at", "ALTER TABLE trades ADD COLUMN cancelled_at TEXT"),
            ("cancel_reason", "ALTER TABLE trades ADD COLUMN cancel_reason TEXT"),
        )
        for col_name, ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(ddl)
                logger.info("Migrated trades table: added column '%s'", col_name)

        # Safe backfill for historical rows without touching existing status/timestamps
        conn.execute("UPDATE trades SET active_sl = sl WHERE active_sl IS NULL AND sl IS NOT NULL")
        conn.execute(
            """
            UPDATE trades
            SET trade_status = CASE UPPER(COALESCE(status, 'OPEN'))
                WHEN 'WIN' THEN 'CLOSED_WIN'
                WHEN 'LOSS' THEN 'CLOSED_SL'
                WHEN 'BE' THEN 'CLOSED_BE'
                WHEN 'PENDING_LIMIT' THEN 'PENDING_LIMIT'
                WHEN 'CANCELLED_MISSED' THEN 'CANCELLED_MISSED'
                ELSE 'ACTIVE'
            END
            WHERE trade_status IS NULL OR TRIM(trade_status) = ''
            """
        )
        conn.execute("UPDATE trades SET tp1_hit = 0 WHERE tp1_hit IS NULL")
        conn.execute("UPDATE trades SET tp2_hit = 0 WHERE tp2_hit IS NULL")
        conn.execute("UPDATE trades SET final_tp_hit = 0 WHERE final_tp_hit IS NULL")
        conn.execute("UPDATE trades SET sl_hit = 0 WHERE sl_hit IS NULL")
        conn.execute("UPDATE trades SET order_type = 'MARKET' WHERE order_type IS NULL OR TRIM(order_type) = ''")
        conn.execute("UPDATE trades SET fill_status = 'FILLED' WHERE fill_status IS NULL OR TRIM(fill_status) = ''")
        conn.execute("UPDATE trades SET limit_entry_price = entry WHERE limit_entry_price IS NULL AND entry IS NOT NULL")

        # Multi-tenant user profiles table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                user_name TEXT,
                pin TEXT
            )
            """
        )
        directory = alert_worker.load_user_directory()
        for u in directory:
            conn.execute(
                """
                INSERT INTO user_profiles (user_id, user_name, pin)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    user_name = excluded.user_name,
                    pin = excluded.pin
                """,
                (u["user_id"], u["user_name"], u["pin"]),
            )

        # Multi-tenant isolated per-user trades table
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
                source TEXT DEFAULT 'LIVE',
                UNIQUE(signal_id, user_id)
            )
            """
        )

        # Safe additive migration on `user_trades` preserving all existing rows
        ut_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(user_trades)").fetchall()
        }
        added_source_col = False
        ut_migrations = (
            ("source", "ALTER TABLE user_trades ADD COLUMN source TEXT DEFAULT 'LIVE'"),
            ("setup_state", "ALTER TABLE user_trades ADD COLUMN setup_state TEXT"),
            ("htf_achievement", "ALTER TABLE user_trades ADD COLUMN htf_achievement INTEGER"),
            ("ltf_achievement", "ALTER TABLE user_trades ADD COLUMN ltf_achievement INTEGER"),
            ("cycle_type", "ALTER TABLE user_trades ADD COLUMN cycle_type TEXT"),
            ("sl_anchor", "ALTER TABLE user_trades ADD COLUMN sl_anchor TEXT"),
            ("origin_tf", "ALTER TABLE user_trades ADD COLUMN origin_tf TEXT"),
            ("origin_achieved", "ALTER TABLE user_trades ADD COLUMN origin_achieved INTEGER"),
            ("tp1_price", "ALTER TABLE user_trades ADD COLUMN tp1_price REAL"),
            ("tp2_price", "ALTER TABLE user_trades ADD COLUMN tp2_price REAL"),
            ("final_tp_price", "ALTER TABLE user_trades ADD COLUMN final_tp_price REAL"),
            ("tp1_rr", "ALTER TABLE user_trades ADD COLUMN tp1_rr REAL"),
            ("tp2_rr", "ALTER TABLE user_trades ADD COLUMN tp2_rr REAL"),
            ("final_tp_rr", "ALTER TABLE user_trades ADD COLUMN final_tp_rr REAL"),
            ("tp1_hit", "ALTER TABLE user_trades ADD COLUMN tp1_hit INTEGER DEFAULT 0"),
            ("tp2_hit", "ALTER TABLE user_trades ADD COLUMN tp2_hit INTEGER DEFAULT 0"),
            ("final_tp_hit", "ALTER TABLE user_trades ADD COLUMN final_tp_hit INTEGER DEFAULT 0"),
            ("sl_hit", "ALTER TABLE user_trades ADD COLUMN sl_hit INTEGER DEFAULT 0"),
            ("trade_status", "ALTER TABLE user_trades ADD COLUMN trade_status TEXT"),
            ("order_type", "ALTER TABLE user_trades ADD COLUMN order_type TEXT"),
            ("entry_mode", "ALTER TABLE user_trades ADD COLUMN entry_mode TEXT"),
            ("fill_status", "ALTER TABLE user_trades ADD COLUMN fill_status TEXT"),
            ("limit_entry_price", "ALTER TABLE user_trades ADD COLUMN limit_entry_price REAL"),
        )
        for col_name, ddl in ut_migrations:
            if col_name not in ut_cols:
                conn.execute(ddl)
                if col_name == "source":
                    added_source_col = True
                logger.info("Migrated user_trades table: added column '%s'", col_name)

        conn.execute("UPDATE user_trades SET order_type = 'MARKET' WHERE order_type IS NULL OR TRIM(order_type) = ''")
        conn.execute("UPDATE user_trades SET fill_status = 'FILLED' WHERE fill_status IS NULL OR TRIM(fill_status) = ''")
        conn.execute("UPDATE user_trades SET limit_entry_price = entry WHERE limit_entry_price IS NULL AND entry IS NOT NULL")

        # Mark the 112 pre-existing migrated backtest rows (id 1..142) as 'BACKTEST'
        if added_source_col:
            conn.execute(
                """
                UPDATE user_trades
                SET source = 'BACKTEST'
                WHERE signal_id IS NOT NULL AND signal_id <= 142
                """
            )

        # Migrate historical rows from `trades` into `user_trades` ONLY for primary TELEGRAM_CHAT_ID
        primary_uid = alert_worker.get_primary_user_id()
        if primary_uid and primary_uid != "default":
            name_row = conn.execute(
                "SELECT user_name FROM user_profiles WHERE user_id = ?",
                (primary_uid,),
            ).fetchone()
            primary_name = str(name_row["user_name"]) if name_row else "Pranav"
            conn.execute(
                """
                INSERT OR IGNORE INTO user_trades (
                    signal_id, user_id, user_name, timestamp, symbol, setup, tier,
                    side, entry, sl, tp, rr, status, execution_status, discipline_tag, actual_r, source
                )
                SELECT
                    id, ?, ?, timestamp, symbol, setup, tier,
                    side, entry, sl, tp, rr, status,
                    COALESCE(execution_status, 'EXECUTED'),
                    COALESCE(discipline_tag, 'UNAUDITED'),
                    actual_r,
                    CASE WHEN id <= 142 THEN 'BACKTEST' ELSE 'LIVE' END
                FROM trades
                """,
                (primary_uid, primary_name),
            )
            # Ensure pre-existing migrated baseline rows are tagged BACKTEST
            conn.execute(
                """
                UPDATE user_trades
                SET source = 'BACKTEST'
                WHERE signal_id IS NOT NULL
                  AND signal_id <= 142
                  AND (source IS NULL OR source = '' OR source = 'LIVE')
                  AND execution_status = 'EXECUTED'
                """
            )


def _calc_win_rate_bucket(wins: int, losses: int) -> Dict[str, Any]:
    total = wins + losses
    pct = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "wins": wins,
        "losses": losses,
        "total": total,
        "win_rate_pct": pct,
    }


def get_fill_rate_stats(
    conn: sqlite3.Connection,
    setup: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute fill-rate statistics separately from win-rate calculations:
    counts PENDING_LIMIT, FILLED, and CANCELLED_MISSED limit orders.
    """
    where_setup = " AND setup = ?" if setup else ""
    params: tuple[Any, ...] = (setup,) if setup else ()
    row = conn.execute(
        f"""
        SELECT
            SUM(CASE WHEN UPPER(COALESCE(fill_status, 'FILLED')) = 'PENDING_LIMIT' THEN 1 ELSE 0 END) AS pending,
            SUM(CASE WHEN UPPER(COALESCE(fill_status, 'FILLED')) = 'FILLED' THEN 1 ELSE 0 END) AS filled,
            SUM(CASE WHEN UPPER(COALESCE(fill_status, 'FILLED')) = 'CANCELLED_MISSED' THEN 1 ELSE 0 END) AS cancelled_missed
        FROM trades
        WHERE UPPER(COALESCE(order_type, '')) IN ('BUY LIMIT', 'SELL LIMIT'){where_setup}
        """,
        params,
    ).fetchone()
    pending = int(row["pending"] or 0)
    filled = int(row["filled"] or 0)
    cancelled = int(row["cancelled_missed"] or 0)
    resolved = filled + cancelled
    total_limits = pending + filled + cancelled
    fill_rate_pct = round((filled / resolved) * 100.0, 1) if resolved > 0 else 0.0
    return {
        "pending_limit": pending,
        "filled": filled,
        "cancelled_missed": cancelled,
        "resolved_limit_orders": resolved,
        "total_limit_orders": total_limits,
        "fill_rate_pct": fill_rate_pct,
    }


def get_setup_win_rates(conn: sqlite3.Connection, setup: str) -> Dict[str, Any]:
    """
    Compute BOTH:
    - All-Time Win Rate across all filled historical WIN/LOSS rows for `setup`
    - Last 90-Day Win Rate where timestamp >= datetime('now', '-90 days')
    Only trades that were actually filled (`fill_status = 'FILLED'`) are counted.
    Fill rate for pending limit orders is returned separately.
    """
    all_row = conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses
        FROM trades
        WHERE setup = ?
          AND status IN ('WIN', 'LOSS')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """,
        (setup,),
    ).fetchone()

    d90_row = conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses
        FROM trades
        WHERE setup = ?
          AND status IN ('WIN', 'LOSS')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
          AND datetime(timestamp) >= datetime('now', '-90 days')
        """,
        (setup,),
    ).fetchone()

    all_time = _calc_win_rate_bucket(int(all_row["wins"] or 0), int(all_row["losses"] or 0))
    last_90d = _calc_win_rate_bucket(int(d90_row["wins"] or 0), int(d90_row["losses"] or 0))
    fill_stats = get_fill_rate_stats(conn, setup=setup)

    pnl_row = conn.execute(
        """
        SELECT
            AVG(rr) AS avg_rr,
            SUM(CASE WHEN status = 'WIN' THEN rr WHEN status = 'LOSS' THEN -1.0 ELSE 0.0 END) AS net_r
        FROM trades
        WHERE setup = ?
          AND status IN ('WIN', 'LOSS')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """,
        (setup,),
    ).fetchone()
    avg_rr = round(float(pnl_row["avg_rr"] or 0.0), 2)
    net_r = round(float(pnl_row["net_r"] or 0.0), 2)

    all_str = (
        f"All-Time: {all_time['win_rate_pct']:.1f}% ({all_time['total']} trades)"
        if all_time["total"] > 0
        else "All-Time: N/A (0 trades)"
    )
    d90_str = (
        f"Last 90d: {last_90d['win_rate_pct']:.1f}% ({last_90d['total']} trades)"
        if last_90d["total"] > 0
        else "Last 90d: N/A (0 trades)"
    )

    return {
        "setup": setup,
        "model": classify_model(setup),
        "avg_rr": avg_rr,
        "net_r": net_r,
        "all_time": all_time,
        "last_90d": last_90d,
        "fill_rate": fill_stats,
        "formatted": f"{all_str} | {d90_str}",
    }


def get_setup_state_win_rates(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """
    Compute All-Time and Last 90-Day win rates, average R:R, and net R
    segmented by 3-state execution logic (`setup_state`).
    Historical rows without `setup_state` are grouped as `LEGACY_UNCLASSIFIED`.
    """
    rows = conn.execute(
        """
        SELECT DISTINCT COALESCE(NULLIF(TRIM(setup_state), ''), 'LEGACY_UNCLASSIFIED') AS state_key
        FROM trades
        ORDER BY state_key
        """
    ).fetchall()

    ordered_keys = list(VALID_SETUP_STATES)
    for r in rows:
        k = str(r["state_key"])
        if k not in ordered_keys:
            ordered_keys.append(k)

    results: List[Dict[str, Any]] = []
    for state_key in ordered_keys:
        if state_key == "LEGACY_UNCLASSIFIED":
            all_rows = conn.execute(
                """
                SELECT status, rr, actual_r FROM trades
                WHERE (setup_state IS NULL OR TRIM(setup_state) = '')
                  AND status IN ('WIN', 'LOSS', 'BE')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                """
            ).fetchall()
            d90_rows = conn.execute(
                """
                SELECT status, rr, actual_r FROM trades
                WHERE (setup_state IS NULL OR TRIM(setup_state) = '')
                  AND status IN ('WIN', 'LOSS', 'BE')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                  AND datetime(timestamp) >= datetime('now', '-90 days')
                """
            ).fetchall()
            avg_rr_row = conn.execute(
                """
                SELECT AVG(rr) AS avg_rr FROM trades
                WHERE (setup_state IS NULL OR TRIM(setup_state) = '')
                  AND status IN ('WIN', 'LOSS')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                """
            ).fetchone()
            open_cnt = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM trades
                WHERE (setup_state IS NULL OR TRIM(setup_state) = '')
                  AND status = 'OPEN'
                """
            ).fetchone()["cnt"]
        else:
            all_rows = conn.execute(
                """
                SELECT status, rr, actual_r FROM trades
                WHERE setup_state = ? AND status IN ('WIN', 'LOSS', 'BE')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                """,
                (state_key,),
            ).fetchall()
            d90_rows = conn.execute(
                """
                SELECT status, rr, actual_r FROM trades
                WHERE setup_state = ?
                  AND status IN ('WIN', 'LOSS', 'BE')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                  AND datetime(timestamp) >= datetime('now', '-90 days')
                """,
                (state_key,),
            ).fetchall()
            avg_rr_row = conn.execute(
                """
                SELECT AVG(rr) AS avg_rr FROM trades
                WHERE setup_state = ? AND status IN ('WIN', 'LOSS')
                  AND COALESCE(fill_status, 'FILLED') = 'FILLED'
                """,
                (state_key,),
            ).fetchone()
            open_cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM trades WHERE setup_state = ? AND status = 'OPEN'",
                (state_key,),
            ).fetchone()["cnt"]

        all_b = _bucket_from_rows(all_rows)
        d90_b = _bucket_from_rows(d90_rows)
        avg_rr = round(float(avg_rr_row["avg_rr"] or 0.0), 2)
        results.append({
            "setup_state": state_key,
            "label": alert_worker.SETUP_STATE_LABELS.get(state_key, "Legacy / Unclassified"),
            "open_trades": int(open_cnt or 0),
            "avg_rr": avg_rr,
            "all_time": all_b,
            "last_90d": d90_b,
        })
    return results


def get_user_setup_state_win_rates(
    conn: sqlite3.Connection,
    user_id: str,
    source: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Isolated per-user win-rate breakdown segmented by `setup_state`."""
    uid = str(user_id)
    src_clause = " AND COALESCE(source, 'LIVE') = ?" if source else ""
    src_params: tuple[Any, ...] = (source,) if source else ()

    results: List[Dict[str, Any]] = []
    for state_key in (*VALID_SETUP_STATES, "LEGACY_UNCLASSIFIED"):
        if state_key == "LEGACY_UNCLASSIFIED":
            state_clause = "(setup_state IS NULL OR TRIM(setup_state) = '')"
            base_params: tuple[Any, ...] = (uid,) + src_params
        else:
            state_clause = "setup_state = ?"
            base_params = (uid, state_key) + src_params

        all_rows = conn.execute(
            f"""
            SELECT status, rr, actual_r FROM user_trades
            WHERE user_id = ? AND {state_clause}{src_clause}
              AND status IN ('WIN', 'LOSS', 'BE')
            """,
            base_params,
        ).fetchall()
        d90_rows = conn.execute(
            f"""
            SELECT status, rr, actual_r FROM user_trades
            WHERE user_id = ? AND {state_clause}{src_clause}
              AND status IN ('WIN', 'LOSS', 'BE')
              AND datetime(timestamp) >= datetime('now', '-90 days')
            """,
            base_params,
        ).fetchall()
        total_cnt = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM user_trades WHERE user_id = ? AND {state_clause}{src_clause}",
            base_params,
        ).fetchone()["cnt"]
        avg_rr_row = conn.execute(
            f"""
            SELECT AVG(rr) AS avg_rr FROM user_trades
            WHERE user_id = ? AND {state_clause}{src_clause}
              AND status IN ('WIN', 'LOSS')
            """,
            base_params,
        ).fetchone()
        if state_key == "LEGACY_UNCLASSIFIED" and int(total_cnt or 0) == 0:
            continue
        results.append({
            "setup_state": state_key,
            "label": alert_worker.SETUP_STATE_LABELS.get(state_key, "Legacy / Unclassified"),
            "total_trades": int(total_cnt or 0),
            "avg_rr": round(float(avg_rr_row["avg_rr"] or 0.0), 2),
            "all_time": _bucket_from_rows(all_rows),
            "last_90d": _bucket_from_rows(d90_rows),
        })
    return results


def get_session_stats(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """Compute WIN/LOSS/Win-Rate/Net-R breakdown across IST ICT sessions."""
    buckets: Dict[str, Dict[str, Any]] = {
        name: {
            "session": name,
            "wins": 0,
            "losses": 0,
            "total": 0,
            "win_rate_pct": 0.0,
            "net_r": 0.0,
            "prime_trades": 0,
        }
        for name in SESSION_ORDER
    }

    rows = conn.execute(
        "SELECT timestamp, rr, status FROM trades WHERE status IN ('WIN', 'LOSS')"
    ).fetchall()

    for r in rows:
        info = classify_ist_session(r["timestamp"])
        b = buckets[info["session"]]
        status = str(r["status"]).upper()
        rr_val = float(r["rr"] or 0.0)
        b["total"] += 1
        if info["is_prime_window"]:
            b["prime_trades"] += 1
        if status == "WIN":
            b["wins"] += 1
            b["net_r"] += rr_val
        else:
            b["losses"] += 1
            b["net_r"] -= 1.0

    results: List[Dict[str, Any]] = []
    for name in SESSION_ORDER:
        b = buckets[name]
        b["win_rate_pct"] = round((b["wins"] / b["total"]) * 100.0, 1) if b["total"] > 0 else 0.0
        b["net_r"] = round(b["net_r"], 2)
        results.append(b)
    return results


def _realized_r(status: str, rr: Any, actual_r: Any) -> float:
    if actual_r is not None:
        return float(actual_r)
    s = (status or "").upper()
    if s == "WIN":
        return float(rr or 0.0)
    if s == "LOSS":
        return -1.0
    return 0.0


def _bucket_from_rows(rows: List[sqlite3.Row]) -> Dict[str, Any]:
    wins = 0
    losses = 0
    be = 0
    net_r = 0.0
    for r in rows:
        s = str(r["status"] or "").upper()
        if s == "WIN":
            wins += 1
            net_r += _realized_r(s, r["rr"], r["actual_r"])
        elif s == "LOSS":
            losses += 1
            net_r += _realized_r(s, r["rr"], r["actual_r"])
        elif s == "BE":
            be += 1
            net_r += _realized_r(s, r["rr"], r["actual_r"])
    decided = wins + losses
    pct = round((wins / decided) * 100.0, 1) if decided > 0 else 0.0
    return {
        "wins": wins,
        "losses": losses,
        "be": be,
        "total": decided,
        "total_with_be": decided + be,
        "win_rate_pct": pct,
        "net_r": round(net_r, 2),
    }


def get_overall_and_discipline_stats(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Compute All-Time, Last 90-Day (filled trades only), Rule-Followed vs. Rule-Broken stats + EMOTIONAL_SKIP count + separate fill rate."""
    all_rows = conn.execute(
        """
        SELECT status, rr, actual_r FROM trades
        WHERE status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """
    ).fetchall()
    d90_rows = conn.execute(
        """
        SELECT status, rr, actual_r FROM trades
        WHERE status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
          AND datetime(timestamp) >= datetime('now', '-90 days')
        """
    ).fetchall()
    followed_rows = conn.execute(
        """
        SELECT status, rr, actual_r FROM trades
        WHERE discipline_tag = 'RULE_FOLLOWED'
          AND status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """
    ).fetchall()
    broken_rows = conn.execute(
        """
        SELECT status, rr, actual_r FROM trades
        WHERE discipline_tag IN ('FOMO_CHASE', 'EARLY_EXIT', 'MOVED_SL')
          AND status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """
    ).fetchall()
    skip_row = conn.execute(
        "SELECT COUNT(*) AS cnt FROM trades WHERE discipline_tag = 'EMOTIONAL_SKIP'"
    ).fetchone()

    return {
        "all_time": _bucket_from_rows(all_rows),
        "last_90d": _bucket_from_rows(d90_rows),
        "fill_rate": get_fill_rate_stats(conn),
        "discipline": {
            "rule_followed": _bucket_from_rows(followed_rows),
            "rule_broken": _bucket_from_rows(broken_rows),
            "emotional_skips": int(skip_row["cnt"] or 0),
        },
    }


def get_user_name(conn: sqlite3.Connection, user_id: str) -> str:
    row = conn.execute(
        "SELECT user_name FROM user_profiles WHERE user_id = ?",
        (str(user_id),),
    ).fetchone()
    if row and row["user_name"]:
        return str(row["user_name"])
    return f"User {str(user_id)[-4:]}"


def ensure_user_trade_row(
    conn: sqlite3.Connection,
    signal_id: int,
    user_id: str,
) -> Optional[sqlite3.Row]:
    """Fetch a user's isolated `user_trades` row for `signal_id`, creating it from master `trades` if missing."""
    uid = str(user_id)
    row = conn.execute(
        "SELECT * FROM user_trades WHERE signal_id = ? AND user_id = ?",
        (signal_id, uid),
    ).fetchone()
    if row is not None:
        return row

    master = conn.execute("SELECT * FROM trades WHERE id = ?", (signal_id,)).fetchone()
    if master is None:
        return None

    uname = get_user_name(conn, uid)
    conn.execute(
        """
        INSERT OR IGNORE INTO user_trades (
            signal_id, user_id, user_name, timestamp, symbol, setup, tier,
            side, entry, sl, tp, rr, status, execution_status, discipline_tag, actual_r
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', 'UNLOGGED', 'UNAUDITED', NULL)
        """,
        (
            signal_id, uid, uname, master["timestamp"], master["symbol"],
            master["setup"], master["tier"], master["side"], master["entry"],
            master["sl"], master["tp"], master["rr"],
        ),
    )
    return conn.execute(
        "SELECT * FROM user_trades WHERE signal_id = ? AND user_id = ?",
        (signal_id, uid),
    ).fetchone()


def _compute_user_stats_bucket(
    conn: sqlite3.Connection,
    uid: str,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute performance & discipline stats for `uid`, optionally filtered by `source` ('LIVE' | 'BACKTEST')."""
    src_clause = " AND COALESCE(source, 'LIVE') = ?" if source else ""
    base_params: tuple[Any, ...] = (uid, source) if source else (uid,)

    all_rows = conn.execute(
        f"""
        SELECT status, rr, actual_r FROM user_trades
        WHERE user_id = ? AND status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'{src_clause}
        """,
        base_params,
    ).fetchall()
    d90_rows = conn.execute(
        f"""
        SELECT status, rr, actual_r FROM user_trades
        WHERE user_id = ?
          AND status IN ('WIN', 'LOSS', 'BE')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
          AND datetime(timestamp) >= datetime('now', '-90 days'){src_clause}
        """,
        base_params,
    ).fetchall()
    followed_rows = conn.execute(
        f"""
        SELECT status, rr, actual_r FROM user_trades
        WHERE user_id = ?
          AND discipline_tag = 'RULE_FOLLOWED'
          AND status IN ('WIN', 'LOSS', 'BE'){src_clause}
        """,
        base_params,
    ).fetchall()
    broken_rows = conn.execute(
        f"""
        SELECT status, rr, actual_r FROM user_trades
        WHERE user_id = ?
          AND discipline_tag IN ('FOMO_CHASE', 'EARLY_EXIT', 'MOVED_SL')
          AND status IN ('WIN', 'LOSS', 'BE'){src_clause}
        """,
        base_params,
    ).fetchall()
    skip_row = conn.execute(
        f"""
        SELECT COUNT(*) AS cnt FROM user_trades
        WHERE user_id = ? AND discipline_tag = 'EMOTIONAL_SKIP'{src_clause}
        """,
        base_params,
    ).fetchone()
    total_cnt = conn.execute(
        f"SELECT COUNT(*) AS cnt FROM user_trades WHERE user_id = ?{src_clause}",
        base_params,
    ).fetchone()["cnt"]
    open_cnt = conn.execute(
        f"""
        SELECT COUNT(*) AS cnt FROM user_trades
        WHERE user_id = ? AND (status = 'OPEN' OR execution_status = 'UNLOGGED'){src_clause}
        """,
        base_params,
    ).fetchone()["cnt"]

    return {
        "total_trades": int(total_cnt),
        "open_trades": int(open_cnt),
        "all_time": _bucket_from_rows(all_rows),
        "last_90d": _bucket_from_rows(d90_rows),
        "discipline": {
            "rule_followed": _bucket_from_rows(followed_rows),
            "rule_broken": _bucket_from_rows(broken_rows),
            "emotional_skips": int(skip_row["cnt"] or 0),
        },
    }


def get_user_stats(
    conn: sqlite3.Connection,
    user_id: str,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute strictly isolated performance & discipline stats for a single `user_id`.
    When `source` is provided ('LIVE' or 'BACKTEST'), top-level fields reflect that filter;
    `live` and `backtest` sub-buckets are always included for separated reporting.
    """
    uid = str(user_id)
    uname = get_user_name(conn, uid)
    live_bucket = _compute_user_stats_bucket(conn, uid, source="LIVE")
    backtest_bucket = _compute_user_stats_bucket(conn, uid, source="BACKTEST")
    if source == "LIVE":
        top = live_bucket
    elif source == "BACKTEST":
        top = backtest_bucket
    else:
        top = _compute_user_stats_bucket(conn, uid, source=None)

    return {
        "user_id": uid,
        "user_name": uname,
        "source_filter": source or "ALL",
        "total_trades": top["total_trades"],
        "open_trades": top["open_trades"],
        "all_time": top["all_time"],
        "last_90d": top["last_90d"],
        "discipline": top["discipline"],
        "live": live_bucket,
        "backtest": backtest_bucket,
    }


def format_stats_telegram_message(stats_data: Dict[str, Any]) -> str:
    """Format separated Live Logged Performance vs. Historical Backtest Baseline for Telegram `/stats`."""
    who = f" — {html.escape(str(stats_data['user_name']))}" if stats_data.get("user_name") else ""
    live = stats_data.get("live") or stats_data
    bt = stats_data.get("backtest")

    def _fmt(b: Dict[str, Any]) -> str:
        if b["total"] == 0 and b.get("be", 0) == 0:
            return "N/A (0 trades) | Net R: 0.00R"
        sign = "+" if b["net_r"] >= 0 else ""
        return f"{b['win_rate_pct']:.1f}% ({b['wins']}W/{b['losses']}L/{b.get('be', 0)}BE) | Net R: {sign}{b['net_r']:.2f}R"

    live_at = live["all_time"]
    live_d90 = live["last_90d"]
    live_disc = live["discipline"]
    rf = live_disc["rule_followed"]
    rb = live_disc["rule_broken"]
    skips = live_disc["emotional_skips"]

    lines = [
        f"<b>📊 XAUUSD PERFORMANCE &amp; DISCIPLINE STATS{who}</b>",
        f"Updated: <code>{html.escape(alert_worker.format_ist())}</code>",
        "",
        f"<b>🟢 Live Logged Performance</b> (<code>{live['total_trades']}</code> trades | <code>{live['open_trades']}</code> open/unlogged)",
        f"• All-Time: <code>{html.escape(_fmt(live_at))}</code>",
        f"• Last 90d: <code>{html.escape(_fmt(live_d90))}</code>",
        "",
        "<b>Discipline Audit (Live Only)</b>",
        f"• ✅ Rule-Followed: <code>{html.escape(_fmt(rf))}</code>",
        f"• ⚠️ Rule-Broken:   <code>{html.escape(_fmt(rb))}</code>",
        f"• 🚫 Emotional Skips: <code>{skips}</code>",
    ]

    if bt and bt.get("total_trades", 0) > 0:
        lines.extend([
            "",
            f"<b>📚 Historical Baseline (Backtest)</b> (<code>{bt['total_trades']}</code> trades)",
            f"• All-Time: <code>{html.escape(_fmt(bt['all_time']))}</code>",
            f"• Last 90d: <code>{html.escape(_fmt(bt['last_90d']))}</code>",
        ])

    return "\n".join(lines)


OUTCOME_LABELS = {
    "WIN": "Won (TP)",
    "LOSS": "Lost (SL)",
    "BE": "Breakeven",
    "SKIPPED": "Skipped",
}

DISCIPLINE_LABELS = {
    "RULE_FOLLOWED": "Followed Rules 100%",
    "FOMO_CHASE": "Chased / FOMO",
    "EARLY_EXIT": "Closed Early (Fear)",
    "MOVED_SL": "Moved SL",
    "EMOTIONAL_SKIP": "Emotional Skip",
}


def register_telegram_webhook(
    webhook_url: str = alert_worker.DEFAULT_WEBHOOK_URL,
) -> Dict[str, Any]:
    """Helper to register the Telegram webhook URL via `setWebhook`."""
    ok, detail = alert_worker.set_telegram_webhook(webhook_url)
    return {"ok": ok, "webhook_url": webhook_url, "detail": detail}


def _handle_log_command(
    chat_id: str | int,
    db_path: Path = DB_PATH,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    uid = str(user_id if user_id is not None else chat_id)
    with get_db(db_path) as conn:
        uname = get_user_name(conn, uid)
        rows = conn.execute(
            """
            SELECT id, signal_id, timestamp, symbol, setup, side, status, execution_status, discipline_tag, rr
            FROM user_trades
            WHERE user_id = ?
              AND (
                    execution_status = 'UNLOGGED'
                 OR status = 'OPEN'
                 OR discipline_tag = 'UNAUDITED'
                 OR discipline_tag IS NULL
              )
            ORDER BY COALESCE(signal_id, id) DESC, id DESC
            LIMIT 5
            """,
            (uid,),
        ).fetchall()
        trades = [dict(r) for r in rows]

    if not trades:
        msg = f"✅ {html.escape(uname)}, all your trades are audited and closed. Nothing pending in <code>/log</code>."
        ok, detail = alert_worker.send_telegram_message(
            msg, parse_mode="HTML", target_chat_ids=[str(chat_id)]
        )
        return {"action": "log", "user_id": uid, "count": 0, "telegram_sent": ok, "detail": detail}

    lines = [f"<b>📝 {html.escape(uname)} — Select a Trade to Log / Audit (Last 5):</b>"]
    for t in trades:
        sid = t.get("signal_id") if t.get("signal_id") is not None else t["id"]
        ist_ts = alert_worker.format_ist(t.get("timestamp"))
        badge = "UNLOGGED" if str(t.get("execution_status") or "").upper() == "UNLOGGED" else str(t["status"])
        lines.append(
            f"• <b>#{sid}</b> {html.escape(str(t['side']))} "
            f"<code>{html.escape(str(t['setup']))}</code> "
            f"[{html.escape(badge)}] — {html.escape(ist_ts)}"
        )
    keyboard = alert_worker.build_trade_picker_keyboard(trades)
    ok, detail = alert_worker.send_telegram_message(
        "\n".join(lines),
        parse_mode="HTML",
        reply_markup=keyboard,
        target_chat_ids=[str(chat_id)],
    )
    return {"action": "log", "user_id": uid, "count": len(trades), "telegram_sent": ok, "detail": detail}


def _handle_callback_query(cb: Dict[str, Any], db_path: Path = DB_PATH) -> Dict[str, Any]:
    cb_id = str(cb.get("id") or "")
    data = str(cb.get("data") or "").strip()
    message = cb.get("message") or {}
    chat_id = (message.get("chat") or {}).get("id")
    message_id = message.get("message_id")
    from_user = cb.get("from") or {}
    user_id = str(from_user.get("id") or chat_id or "").strip()

    if not user_id:
        if cb_id:
            alert_worker.answer_callback_query(cb_id, "Unable to identify user.")
        return {"ok": False, "error": "Missing user_id in callback_query"}

    parts = data.split(":")
    if len(parts) < 2:
        if cb_id:
            alert_worker.answer_callback_query(cb_id, "Invalid button payload.")
        return {"ok": False, "error": f"Invalid callback_data: {data}"}

    prefix = parts[0]
    try:
        signal_id = int(parts[1])
    except ValueError:
        if cb_id:
            alert_worker.answer_callback_query(cb_id, "Invalid signal ID.")
        return {"ok": False, "error": f"Invalid signal_id in callback_data: {data}"}

    if prefix == "pick":
        with get_db(db_path) as conn:
            row = ensure_user_trade_row(conn, signal_id, user_id)
            uname = get_user_name(conn, user_id)
        if row is None:
            if cb_id:
                alert_worker.answer_callback_query(cb_id, f"Signal #{signal_id} not found.")
            return {"ok": False, "error": f"Signal #{signal_id} not found"}

        if cb_id:
            alert_worker.answer_callback_query(cb_id, f"Signal #{signal_id} selected.")
        text = (
            f"<b>Tap 1 — Confirm Outcome for Signal #{signal_id} ({html.escape(uname)})</b>\n"
            f"Symbol: <code>{html.escape(str(row['symbol']))}</code> | Side: <code>{html.escape(str(row['side']))}</code>\n"
            f"Setup: <code>{html.escape(str(row['setup']))}</code>\n"
            f"Entry: <code>{row['entry']}</code> | SL: <code>{row['sl']}</code> | TP: <code>{row['tp']}</code> | R:R: <code>{float(row['rr'] or 0):.2f}:1</code>"
        )
        if chat_id is not None and message_id is not None:
            alert_worker.edit_telegram_message(
                chat_id,
                int(message_id),
                text,
                reply_markup=alert_worker.build_outcome_keyboard(signal_id),
            )
        return {"ok": True, "step": "pick", "user_id": user_id, "signal_id": signal_id, "trade_id": signal_id}

    if prefix == "out" and len(parts) == 3:
        outcome = parts[2].upper()
        if outcome not in OUTCOME_LABELS:
            if cb_id:
                alert_worker.answer_callback_query(cb_id, "Unsupported outcome.")
            return {"ok": False, "error": f"Unsupported outcome: {outcome}"}

        with get_db(db_path) as conn:
            row = ensure_user_trade_row(conn, signal_id, user_id)
            if row is None:
                if cb_id:
                    alert_worker.answer_callback_query(cb_id, f"Signal #{signal_id} not found.")
                return {"ok": False, "error": f"Signal #{signal_id} not found"}
            uname = get_user_name(conn, user_id)

            rr_val = float(row["rr"] or 0.0)
            if outcome == "WIN":
                new_status, exec_status, actual_r = "WIN", "EXECUTED", rr_val
            elif outcome == "LOSS":
                new_status, exec_status, actual_r = "LOSS", "EXECUTED", -1.0
            elif outcome == "BE":
                new_status, exec_status, actual_r = "BE", "EXECUTED", 0.0
            else:  # SKIPPED
                new_status, exec_status, actual_r = "SKIPPED", "SKIPPED", None

            conn.execute(
                """
                UPDATE user_trades
                SET status = ?, execution_status = ?, actual_r = ?
                WHERE signal_id = ? AND user_id = ?
                """,
                (new_status, exec_status, actual_r, signal_id, user_id),
            )

        if cb_id:
            alert_worker.answer_callback_query(cb_id, f"Saved: {OUTCOME_LABELS[outcome]}")

        r_str = f"{actual_r:+.2f}R" if actual_r is not None else "N/A"
        text = (
            f"<b>Outcome Saved ({html.escape(uname)}) — {html.escape(OUTCOME_LABELS[outcome])} ({r_str})</b>\n"
            f"Signal: <code>#{signal_id}</code> | <code>{html.escape(str(row['symbol']))}</code> {html.escape(str(row['side']))}\n"
            f"Setup: <code>{html.escape(str(row['setup']))}</code>\n\n"
            "<b>Tap 2 — Audit Your Discipline:</b>"
        )
        if chat_id is not None and message_id is not None:
            alert_worker.edit_telegram_message(
                chat_id,
                int(message_id),
                text,
                reply_markup=alert_worker.build_discipline_keyboard(signal_id),
            )
        return {
            "ok": True,
            "step": "outcome",
            "user_id": user_id,
            "signal_id": signal_id,
            "trade_id": signal_id,
            "status": new_status,
            "execution_status": exec_status,
            "actual_r": actual_r,
        }

    if prefix == "disc" and len(parts) == 3:
        tag = parts[2].upper()
        if tag not in DISCIPLINE_LABELS:
            if cb_id:
                alert_worker.answer_callback_query(cb_id, "Unsupported discipline tag.")
            return {"ok": False, "error": f"Unsupported discipline tag: {tag}"}

        with get_db(db_path) as conn:
            row = ensure_user_trade_row(conn, signal_id, user_id)
            if row is None:
                if cb_id:
                    alert_worker.answer_callback_query(cb_id, f"Signal #{signal_id} not found.")
                return {"ok": False, "error": f"Signal #{signal_id} not found"}
            uname = get_user_name(conn, user_id)

            conn.execute(
                "UPDATE user_trades SET discipline_tag = ? WHERE signal_id = ? AND user_id = ?",
                (tag, signal_id, user_id),
            )

        if cb_id:
            alert_worker.answer_callback_query(cb_id, f"Logged: {DISCIPLINE_LABELS[tag]}")

        ist_now = alert_worker.format_ist()
        actual_r = row["actual_r"]
        r_str = f"{float(actual_r):+.2f}R" if actual_r is not None else "N/A"
        confirm_text = (
            f"<b>✅ SIGNAL #{signal_id} AUDITED — {html.escape(uname)}</b>\n"
            f"Logged At: <code>{html.escape(ist_now)}</code>\n"
            f"Symbol: <code>{html.escape(str(row['symbol']))}</code> | Side: <code>{html.escape(str(row['side']))}</code>\n"
            f"Setup: <code>{html.escape(str(row['setup']))}</code>\n"
            f"Outcome: <code>{html.escape(str(row['status']))}</code> ({html.escape(r_str)})\n"
            f"Discipline: <code>{html.escape(DISCIPLINE_LABELS[tag])}</code> (<code>{tag}</code>)"
        )
        if chat_id is not None and message_id is not None:
            alert_worker.edit_telegram_message(
                chat_id,
                int(message_id),
                confirm_text,
                reply_markup={"inline_keyboard": []},
            )
        return {
            "ok": True,
            "step": "discipline",
            "user_id": user_id,
            "signal_id": signal_id,
            "trade_id": signal_id,
            "discipline_tag": tag,
            "logged_at_ist": ist_now,
        }

    if cb_id:
        alert_worker.answer_callback_query(cb_id, "Unknown action.")
    return {"ok": False, "error": f"Unhandled callback_data: {data}"}


# ------------------------------------------------------------------------------
# Request Schema
# ------------------------------------------------------------------------------

class WebhookPayload(BaseModel):
    action: str = Field(..., description="NEW_TRADE or CLOSE_CHECK")
    symbol: Optional[str] = Field(default="XAUUSD")
    setup: Optional[str] = None
    setup_type: Optional[str] = None
    setup_state: Optional[str] = Field(
        default=None,
        description="STATE_A_HTF_ACH | STATE_B_NO_ACH_MSS | STATE_C_PYRAMID",
    )
    tier: Optional[str] = Field(default="Standard")
    side: Optional[str] = None
    order_type: Optional[str] = Field(default=None, description="BUY LIMIT | SELL LIMIT")
    entry_mode: Optional[str] = Field(default=None, description="OB_PROXIMAL | OB_50_CE")
    limit_entry_price: Optional[float] = None
    entry: Optional[float] = None
    current_price: Optional[float] = None
    ob_top: Optional[float] = None
    ob_bottom: Optional[float] = None
    nested_fvg_edge: Optional[float] = None
    sl: Optional[float] = None
    sl_price: Optional[float] = None
    sl_tight: Optional[float] = None
    sl_safe: Optional[float] = None
    sl_distance: Optional[float] = None
    risk_pips: Optional[float] = None
    tp: Optional[float] = None
    rr: Optional[float] = None
    rr_ratio: Optional[float] = None
    limit_expiry: Optional[str] = None
    entry_reason: Optional[str] = None
    htf_achievement: Optional[bool] = None
    ltf_achievement: Optional[bool] = None
    cycle_type: Optional[str] = None
    sl_anchor: Optional[str] = None
    mss_1h_confirmed: Optional[bool] = None
    origin_tf: Optional[str] = None
    origin_type: Optional[str] = None
    origin_achieved: Optional[bool] = None
    daily_bias: Optional[str] = None
    weekly_bias: Optional[str] = None
    opposing_liquidity: Optional[List[Dict[str, Any]]] = None
    opposing_pois: Optional[List[Dict[str, Any]]] = None
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    final_tp_price: Optional[float] = None
    tp1_rr: Optional[float] = None
    tp2_rr: Optional[float] = None
    final_tp_rr: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    timestamp: Optional[str] = None
    notify: bool = Field(default=True, description="Set false for dry-run tests without Telegram/Gemini calls.")


def validate_3state_trade_payload(
    payload: WebhookPayload,
    setup: str,
    side: str,
    entry: float,
    sl: float,
    tp: float,
) -> Dict[str, Any]:
    """
    Strictly validate and normalize incoming NEW_TRADE payloads against the
    3-State Achievement & Cycle Continuation state machine:
      - STATE_A_HTF_ACH:    htf_achievement == true; direct 1H -> 15m OB DE (15M_OB anchor)
      - STATE_B_NO_ACH_MSS: htf_achievement == false; REQUIRES 1H disp/MSS + 1H_OB SL anchor + >= 3:1 R:R
      - STATE_C_PYRAMID:    CONTINUATION_PYRAMID scale-in; REQUIRES ltf_achievement == true
    """
    setup_u = setup.upper()
    raw_state = (payload.setup_state or "").strip().upper()
    raw_type = (payload.setup_type or "").strip().upper()

    if raw_state and raw_state not in VALID_SETUP_STATES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid setup_state '{raw_state}'. Expected one of: {', '.join(VALID_SETUP_STATES)}.",
        )

    # Infer state only when caller omits setup_state (backwards compatibility)
    if not raw_state:
        if raw_type == "CONTINUATION_PYRAMID" or "PYRAMID" in setup_u:
            raw_state = "STATE_C_PYRAMID"
        elif payload.htf_achievement is False:
            raw_state = "STATE_B_NO_ACH_MSS"
        else:
            raw_state = "STATE_A_HTF_ACH"

    htf_ach = payload.htf_achievement
    ltf_ach = payload.ltf_achievement
    mss_1h = payload.mss_1h_confirmed
    cycle_type = (payload.cycle_type or "NONE").strip().upper() or "NONE"
    sl_anchor = (payload.sl_anchor or "").strip().upper()

    if raw_state == "STATE_A_HTF_ACH":
        if htf_ach is False:
            raise HTTPException(
                status_code=400,
                detail=(
                    "REJECTED: htf_achievement is false — direct entry (STATE_A_HTF_ACH) is blocked. "
                    "Require 1H Displacement/MSS first and submit as STATE_B_NO_ACH_MSS."
                ),
            )
        htf_ach = True if htf_ach is None else bool(htf_ach)
        ltf_ach = bool(ltf_ach) if ltf_ach is not None else False
        setup_type = raw_type or "INITIAL_REVERSAL"
        sl_anchor = sl_anchor if sl_anchor in VALID_SL_ANCHORS else "15M_OB"

    elif raw_state == "STATE_B_NO_ACH_MSS":
        if htf_ach is True:
            raise HTTPException(
                status_code=400,
                detail="State mismatch: STATE_B_NO_ACH_MSS expects htf_achievement == false.",
            )
        # Strict check: reject any htf_achievement == false setup lacking confirmed 1H displacement/MSS
        has_mss_hint = ("1H_MSS" in setup_u) or ("1H_DISP" in setup_u)
        if mss_1h is False or (mss_1h is None and not has_mss_hint):
            raise HTTPException(
                status_code=400,
                detail=(
                    "REJECTED: HTF Achievement is false and 1H Displacement/MSS is NOT confirmed. "
                    "Do not trigger a direct entry on the initial tap."
                ),
            )
        htf_ach = False
        ltf_ach = bool(ltf_ach) if ltf_ach is not None else False
        mss_1h = True
        setup_type = raw_type or "MSS_REVERSAL"
        # Allow either tight 15M_OB or safe 1H_OB stop-loss anchor for State B (must still clear >= 3:1 R:R)
        sl_anchor = sl_anchor if sl_anchor in VALID_SL_ANCHORS else "1H_OB"

    else:  # STATE_C_PYRAMID
        if ltf_ach is False:
            raise HTTPException(
                status_code=400,
                detail=(
                    "REJECTED: STATE_C_PYRAMID requires local LTF Achievement "
                    "(ltf_achievement == true breaking a local swing or trendline)."
                ),
            )
        htf_ach = bool(htf_ach) if htf_ach is not None else False
        ltf_ach = True
        setup_type = "CONTINUATION_PYRAMID"
        sl_anchor = sl_anchor if sl_anchor in VALID_SL_ANCHORS else "15M_OB"
        if cycle_type == "NONE":
            cycle_type = "CONTINUATION"

    # Directional stop-loss sanity & risk-reward computation using enforced anchor
    risk = abs(entry - sl)
    if risk <= 0:
        raise HTTPException(status_code=400, detail="Invalid risk: entry and stop-loss cannot be equal.")
    if side == "LONG" and sl >= entry:
        raise HTTPException(status_code=400, detail=f"Invalid LONG SL ({sl}) >= entry ({entry}).")
    if side == "SHORT" and sl <= entry:
        raise HTTPException(status_code=400, detail=f"Invalid SHORT SL ({sl}) <= entry ({entry}).")

    computed_rr = round(abs(tp - entry) / risk, 2)
    # Enforce minimum 3:1 R:R filter strictly for STATE_B_NO_ACH_MSS (computed from 1H OB SL anchor)
    if raw_state == "STATE_B_NO_ACH_MSS" and computed_rr < MIN_RR_FILTER:
        raise HTTPException(
            status_code=400,
            detail=(
                f"REJECTED: STATE_B_NO_ACH_MSS R:R ({computed_rr:.2f}:1) using 1H_OB SL anchor ({sl}) "
                f"is below the minimum {MIN_RR_FILTER:.1f}:1 filter."
            ),
        )

    return {
        "setup_state": raw_state,
        "setup_type": setup_type,
        "htf_achievement": bool(htf_ach),
        "ltf_achievement": bool(ltf_ach),
        "cycle_type": cycle_type,
        "sl_anchor": sl_anchor,
        "mss_1h_confirmed": bool(mss_1h) if mss_1h is not None else False,
        "computed_rr": computed_rr,
    }


# ------------------------------------------------------------------------------
# Lifecycle & Routes
# ------------------------------------------------------------------------------

@app.on_event("startup")
def on_startup() -> None:
    init_db()
    backend = db_manager.db_backend_name(DB_PATH)
    logger.info("Initialized %s database (%s)", backend, DB_PATH if backend == "sqlite" else "DATABASE_URL")
    if os.getenv("AUTO_SET_TELEGRAM_WEBHOOK", "").strip().lower() in ("1", "true", "yes"):
        res = register_telegram_webhook()
        logger.info("Telegram setWebhook startup registration: %s", res)


@app.get("/")
def root() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/health")
def health() -> Dict[str, Any]:
    init_db()
    backend = db_manager.db_backend_name(DB_PATH)
    return {
        "status": "ok",
        "db_backend": backend,
        "db_path": str(DB_PATH) if backend == "sqlite" else "DATABASE_URL",
        "utc_time": utc_iso_now(),
        "ist_time": alert_worker.format_ist(),
    }


@app.get("/stats")
def stats(user_id: Optional[str] = None) -> Dict[str, Any]:
    init_db()
    with get_db() as conn:
        if user_id:
            return get_user_stats(conn, user_id)

        rows = conn.execute("SELECT DISTINCT setup FROM trades ORDER BY setup").fetchall()
        by_setup = [get_setup_win_rates(conn, r["setup"]) for r in rows]
        by_setup_state = get_setup_state_win_rates(conn)
        by_session = get_session_stats(conn)
        summary = get_overall_and_discipline_stats(conn)
        open_count = conn.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN'").fetchone()["cnt"]
        pending_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM trades WHERE COALESCE(trade_status, status) = 'PENDING_LIMIT'"
        ).fetchone()["cnt"]
        total_count = conn.execute("SELECT COUNT(*) AS cnt FROM trades").fetchone()["cnt"]
        profile_rows = conn.execute("SELECT user_id FROM user_profiles ORDER BY rowid ASC").fetchall()
        users_summary = {r["user_id"]: get_user_stats(conn, r["user_id"]) for r in profile_rows}
    return {
        "total_trades": int(total_count),
        "open_trades": int(open_count),
        "pending_limit_trades": int(pending_count),
        "all_time": summary["all_time"],
        "last_90d": summary["last_90d"],
        "fill_rate": summary["fill_rate"],
        "discipline": summary["discipline"],
        "setup_states": by_setup_state,
        "setups": by_setup,
        "sessions": by_session,
        "users": users_summary,
    }


@app.post("/setup-telegram-webhook")
def setup_telegram_webhook(url: str = alert_worker.DEFAULT_WEBHOOK_URL) -> Dict[str, Any]:
    """Register the public webhook URL with Telegram Bot API `setWebhook`."""
    return register_telegram_webhook(webhook_url=url)


@app.post("/telegram-webhook")
async def telegram_webhook(request: Request) -> Dict[str, Any]:
    """Handle incoming Telegram commands (`/log`, `/stats`) and 2-tap `callback_query` updates."""
    init_db()
    try:
        update = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}")

    if "callback_query" in update:
        return _handle_callback_query(update["callback_query"], db_path=DB_PATH)

    message = update.get("message") or update.get("edited_message") or {}
    text = str(message.get("text") or "").strip()
    chat_id = (message.get("chat") or {}).get("id")

    if not text or chat_id is None:
        return {"ok": True, "ignored": True}

    cmd = text.split()[0].split("@")[0].lower()
    if cmd == "/log":
        return _handle_log_command(chat_id, db_path=DB_PATH, user_id=str(chat_id))

    if cmd == "/stats":
        with get_db() as conn:
            stats_data = get_user_stats(conn, str(chat_id))
        reply = format_stats_telegram_message(stats_data)
        ok, detail = alert_worker.send_telegram_message(
            reply, parse_mode="HTML", target_chat_ids=[str(chat_id)]
        )
        return {"action": "stats", "user_id": str(chat_id), "telegram_sent": ok, "detail": detail, "stats": stats_data}

    return {"ok": True, "ignored": True, "text": text}


@app.get("/weekly-audit")
@app.post("/weekly-audit")
def weekly_audit(notify: bool = True) -> Dict[str, Any]:
    """Run the 7-day Rule-Broken / EMOTIONAL_SKIP AI leak review and send to Telegram."""
    init_db()
    return alert_worker.run_weekly_audit(db_path=DB_PATH, notify=notify)


@app.get("/run-scan")
@app.post("/run-scan")
def run_scan(key: Optional[str] = None) -> Dict[str, Any]:
    """
    Trigger `alert_worker.run_scan_once()` in a background thread so external
    schedulers (e.g. cron-job.org) receive an immediate 200 OK without timing out.
    Protected by `?key=` checked against `SCAN_SECRET_KEY`.
    """
    expected_key = os.getenv("SCAN_SECRET_KEY", "").strip() or DEFAULT_SCAN_SECRET_KEY
    if not key or not hmac.compare_digest(key.strip(), expected_key):
        raise HTTPException(status_code=403, detail="Forbidden: invalid or missing scan key.")

    global _scan_running, _last_scan_started_ts
    now_mono = time.monotonic()
    with _scan_lock:
        if _scan_running:
            return {
                "status": "scan_already_running",
                "cooldown_seconds": int(SCAN_COOLDOWN_SECONDS),
            }
        elapsed = now_mono - _last_scan_started_ts
        if _last_scan_started_ts > 0.0 and elapsed < SCAN_COOLDOWN_SECONDS:
            return {
                "status": "cooldown_active",
                "retry_after_seconds": int(max(1, SCAN_COOLDOWN_SECONDS - elapsed)),
            }
        _scan_running = True
        _last_scan_started_ts = now_mono

    def _bg_scan() -> None:
        global _scan_running
        try:
            summary = alert_worker.run_scan_once()
            logger.info("Scheduled /run-scan complete: %s", summary)
        except Exception as exc:
            logger.exception("Scheduled /run-scan failed: %s", exc)
        finally:
            with _scan_lock:
                _scan_running = False

    threading.Thread(target=_bg_scan, name="ict-smc-run-scan", daemon=True).start()
    return {"status": "scan_started"}


def _overall_win_rate_pct(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses
        FROM trades
        WHERE status IN ('WIN', 'LOSS')
          AND COALESCE(fill_status, 'FILLED') = 'FILLED'
        """
    ).fetchone()
    wins = int(row["wins"] or 0)
    losses = int(row["losses"] or 0)
    total = wins + losses
    return round((wins / total) * 100.0, 1) if total > 0 else 0.0


def evaluate_active_trades_lifecycle(
    symbol: str,
    candle_high: float,
    candle_low: float,
    db_path: Path = DB_PATH,
    notify: bool = True,
    now_iso: Optional[str] = None,
    alert_sender: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evaluate every ACTIVE, TP1_HIT, and TP2_HIT trade for `symbol` against incoming
    candle high/low prices with conservative SL-first priority and single-fire dedup:

    1. Stop-Loss Check First:
       - LONG: candle_low <= active_sl | SHORT: candle_high >= active_sl
       - Before TP1: sl_hit=1, trade_status='CLOSED_SL', status='LOSS', fire SL_HIT alert.
       - After TP1:  trade_status='CLOSED_BE', status='WIN' (TP1 banked), fire BE_HIT alert.
    2. Target Milestone Checks (TP1 -> TP2 -> Final TP):
       - TP1 Hit: tp1_hit=1, active_sl=entry, status='WIN' (counted immediately in stats).
                  Single-TP -> 'CLOSED_WIN'; Multi-TP -> 'TP1_HIT'. Fire TP1_HIT alert.
       - TP2 Hit: tp2_hit=1, trade_status='TP2_HIT'. Fire TP2_HIT alert.
       - Final TP Hit: final_tp_hit=1, trade_status='CLOSED_WIN'. Fire FINAL_TP_HIT alert.
    """
    sym = symbol.strip().upper()
    hi = float(candle_high)
    lo = float(candle_low)
    ts_now = now_iso or utc_iso_now()
    events: List[Dict[str, Any]] = []
    sender = alert_sender or alert_worker.send_lifecycle_alert

    with get_db(db_path) as conn:
        active_rows = conn.execute(
            """
            SELECT * FROM trades
            WHERE symbol = ?
              AND COALESCE(trade_status, CASE WHEN status = 'OPEN' THEN 'ACTIVE' ELSE status END)
                  IN ('PENDING_LIMIT', 'ACTIVE', 'TP1_HIT', 'TP2_HIT')
            ORDER BY id ASC
            """,
            (sym,),
        ).fetchall()

        for row in active_rows:
            tid = int(row["id"])
            side = str(row["side"]).upper()
            entry = float(row["limit_entry_price"] if row["limit_entry_price"] is not None else row["entry"])
            sl_orig = float(row["sl"])
            active_sl = float(row["active_sl"]) if row["active_sl"] is not None else sl_orig
            tp1_p = float(row["tp1_price"]) if row["tp1_price"] is not None else (float(row["tp"]) if row["tp"] is not None else None)
            tp2_p = float(row["tp2_price"]) if row["tp2_price"] is not None else None
            ftp_p = float(row["final_tp_price"]) if row["final_tp_price"] is not None else None
            rr_base = float(row["rr"] or 0.0)
            tp1_rr = float(row["tp1_rr"]) if row["tp1_rr"] is not None else rr_base
            tp2_rr = float(row["tp2_rr"]) if row["tp2_rr"] is not None else None
            ftp_rr = float(row["final_tp_rr"]) if row["final_tp_rr"] is not None else None

            tp1_hit = bool(row["tp1_hit"])
            tp2_hit = bool(row["tp2_hit"])
            ftp_hit = bool(row["final_tp_hit"])
            sl_hit = bool(row["sl_hit"])
            t_status = str(row["trade_status"] or "ACTIVE").upper()
            fill_status = str(row["fill_status"] or "FILLED").upper()
            reply_msg_id = row["telegram_message_id"]

            if side not in ("LONG", "SHORT"):
                continue

            # 0) Pending Limit Order Lifecycle Check (PENDING_LIMIT -> ACTIVE or CANCELLED_MISSED)
            if t_status == "PENDING_LIMIT" or fill_status == "PENDING_LIMIT":
                limit_tapped = (lo <= entry) if side == "LONG" else (hi >= entry)
                tp1_reached_before_fill = False
                if tp1_p is not None:
                    tp1_reached_before_fill = (hi >= tp1_p) if side == "LONG" else (lo <= tp1_p)

                if tp1_reached_before_fill and not limit_tapped:
                    reason = "TP1 reached before limit entry fill"
                    conn.execute(
                        """
                        UPDATE trades
                        SET fill_status = 'CANCELLED_MISSED',
                            trade_status = 'CANCELLED_MISSED',
                            status = 'CANCELLED_MISSED',
                            cancelled_at = ?,
                            cancel_reason = ?
                        WHERE id = ?
                        """,
                        (ts_now, reason, tid),
                    )
                    conn.execute(
                        """
                        UPDATE user_trades
                        SET fill_status = 'CANCELLED_MISSED',
                            trade_status = 'CANCELLED_MISSED',
                            status = 'CANCELLED_MISSED'
                        WHERE signal_id = ?
                        """,
                        (tid,),
                    )
                    events.append({
                        "event_type": "LIMIT_CANCELLED_MISSED",
                        "trade_id": tid,
                        "symbol": sym,
                        "setup": row["setup"],
                        "side": side,
                        "price": tp1_p,
                        "entry_price": entry,
                        "sl": sl_orig,
                        "tp1_rr": tp1_rr,
                        "win_rate_pct": _overall_win_rate_pct(conn),
                        "trade_status": "CANCELLED_MISSED",
                        "fill_status": "CANCELLED_MISSED",
                        "reason": reason,
                        "reply_to_message_id": reply_msg_id,
                    })
                    continue

                if limit_tapped:
                    conn.execute(
                        """
                        UPDATE trades
                        SET fill_status = 'FILLED',
                            trade_status = 'ACTIVE',
                            status = 'OPEN',
                            filled_at = ?
                        WHERE id = ?
                        """,
                        (ts_now, tid),
                    )
                    conn.execute(
                        """
                        UPDATE user_trades
                        SET fill_status = 'FILLED',
                            trade_status = 'ACTIVE',
                            status = 'OPEN'
                        WHERE signal_id = ?
                        """,
                        (tid,),
                    )
                    fill_status = "FILLED"
                    t_status = "ACTIVE"
                    events.append({
                        "event_type": "LIMIT_FILLED",
                        "trade_id": tid,
                        "symbol": sym,
                        "setup": row["setup"],
                        "side": side,
                        "price": entry,
                        "entry_price": entry,
                        "sl": sl_orig,
                        "tp1_rr": tp1_rr,
                        "win_rate_pct": _overall_win_rate_pct(conn),
                        "trade_status": "ACTIVE",
                        "fill_status": "FILLED",
                        "reply_to_message_id": reply_msg_id,
                    })
                    # Do not evaluate TP/SL on the exact same fill candle unless intrabar order is known
                    continue

                # Still waiting for price to tap limit_entry_price
                continue

            # 1) Stop-Loss Check First (Conservative Priority)
            sl_triggered = (lo <= active_sl) if side == "LONG" else (hi >= active_sl)
            if sl_triggered and t_status not in ("CLOSED_SL", "CLOSED_BE", "CLOSED_WIN"):
                if not tp1_hit and not sl_hit:
                    conn.execute(
                        """
                        UPDATE trades
                        SET sl_hit = 1, sl_hit_at = ?, trade_status = 'CLOSED_SL', status = 'LOSS'
                        WHERE id = ?
                        """,
                        (ts_now, tid),
                    )
                    conn.execute(
                        "UPDATE user_trades SET sl_hit = 1, trade_status = 'CLOSED_SL' WHERE signal_id = ?",
                        (tid,),
                    )
                    wr_pct = _overall_win_rate_pct(conn)
                    setup_wr = get_setup_win_rates(conn, row["setup"])
                    events.append({
                        "event_type": "SL_HIT",
                        "trade_id": tid,
                        "symbol": sym,
                        "setup": row["setup"],
                        "side": side,
                        "price": active_sl,
                        "entry_price": entry,
                        "sl": sl_orig,
                        "tp1_rr": tp1_rr,
                        "win_rate_pct": wr_pct,
                        "setup_win_rates": setup_wr,
                        "trade_status": "CLOSED_SL",
                        "reply_to_message_id": reply_msg_id,
                    })
                    continue

                if tp1_hit and t_status != "CLOSED_BE":
                    conn.execute(
                        """
                        UPDATE trades
                        SET trade_status = 'CLOSED_BE', status = 'WIN', sl_hit_at = ?
                        WHERE id = ?
                        """,
                        (ts_now, tid),
                    )
                    conn.execute(
                        "UPDATE user_trades SET trade_status = 'CLOSED_BE' WHERE signal_id = ?",
                        (tid,),
                    )
                    wr_pct = _overall_win_rate_pct(conn)
                    setup_wr = get_setup_win_rates(conn, row["setup"])
                    events.append({
                        "event_type": "BE_HIT",
                        "trade_id": tid,
                        "symbol": sym,
                        "setup": row["setup"],
                        "side": side,
                        "price": entry,
                        "entry_price": entry,
                        "sl": sl_orig,
                        "tp1_rr": tp1_rr,
                        "win_rate_pct": wr_pct,
                        "setup_win_rates": setup_wr,
                        "trade_status": "CLOSED_BE",
                        "reply_to_message_id": reply_msg_id,
                    })
                    continue

            # 2) Target Milestone Checks (TP1 -> TP2 -> Final TP)
            def _reached(target_price: Optional[float]) -> bool:
                if target_price is None:
                    return False
                return (hi >= target_price) if side == "LONG" else (lo <= target_price)

            if not tp1_hit and _reached(tp1_p):
                is_single_tp = (tp2_p is None and ftp_p is None)
                next_status = "CLOSED_WIN" if is_single_tp else "TP1_HIT"
                conn.execute(
                    """
                    UPDATE trades
                    SET tp1_hit = 1, tp1_hit_at = ?, active_sl = ?, status = 'WIN', trade_status = ?
                    WHERE id = ?
                    """,
                    (ts_now, entry, next_status, tid),
                )
                conn.execute(
                    "UPDATE user_trades SET tp1_hit = 1, trade_status = ? WHERE signal_id = ?",
                    (next_status, tid),
                )
                tp1_hit = True
                active_sl = entry
                t_status = next_status
                wr_pct = _overall_win_rate_pct(conn)
                setup_wr = get_setup_win_rates(conn, row["setup"])
                events.append({
                    "event_type": "TP1_HIT",
                    "trade_id": tid,
                    "symbol": sym,
                    "setup": row["setup"],
                    "side": side,
                    "price": tp1_p,
                    "entry_price": entry,
                    "sl": sl_orig,
                    "tp1_rr": tp1_rr,
                    "tp2_rr": tp2_rr,
                    "final_tp_rr": ftp_rr,
                    "final_tp_price": ftp_p,
                    "win_rate_pct": wr_pct,
                    "setup_win_rates": setup_wr,
                    "trade_status": next_status,
                    "reply_to_message_id": reply_msg_id,
                })

            if tp1_hit and tp2_p is not None and not tp2_hit and _reached(tp2_p):
                conn.execute(
                    """
                    UPDATE trades
                    SET tp2_hit = 1, tp2_hit_at = ?, trade_status = 'TP2_HIT'
                    WHERE id = ?
                    """,
                    (ts_now, tid),
                )
                conn.execute(
                    "UPDATE user_trades SET tp2_hit = 1, trade_status = 'TP2_HIT' WHERE signal_id = ?",
                    (tid,),
                )
                tp2_hit = True
                t_status = "TP2_HIT"
                events.append({
                    "event_type": "TP2_HIT",
                    "trade_id": tid,
                    "symbol": sym,
                    "setup": row["setup"],
                    "side": side,
                    "price": tp2_p,
                    "entry_price": entry,
                    "sl": sl_orig,
                    "tp1_rr": tp1_rr,
                    "tp2_rr": tp2_rr,
                    "final_tp_rr": ftp_rr,
                    "final_tp_price": ftp_p,
                    "win_rate_pct": _overall_win_rate_pct(conn),
                    "trade_status": "TP2_HIT",
                    "reply_to_message_id": reply_msg_id,
                })

            if tp1_hit and ftp_p is not None and not ftp_hit and _reached(ftp_p):
                conn.execute(
                    """
                    UPDATE trades
                    SET final_tp_hit = 1, final_tp_hit_at = ?, trade_status = 'CLOSED_WIN', status = 'WIN'
                    WHERE id = ?
                    """,
                    (ts_now, tid),
                )
                conn.execute(
                    "UPDATE user_trades SET final_tp_hit = 1, trade_status = 'CLOSED_WIN' WHERE signal_id = ?",
                    (tid,),
                )
                ftp_hit = True
                t_status = "CLOSED_WIN"
                events.append({
                    "event_type": "FINAL_TP_HIT",
                    "trade_id": tid,
                    "symbol": sym,
                    "setup": row["setup"],
                    "side": side,
                    "price": ftp_p,
                    "entry_price": entry,
                    "sl": sl_orig,
                    "tp1_rr": tp1_rr,
                    "tp2_rr": tp2_rr,
                    "final_tp_rr": ftp_rr,
                    "final_tp_price": ftp_p,
                    "win_rate_pct": _overall_win_rate_pct(conn),
                    "trade_status": "CLOSED_WIN",
                    "reply_to_message_id": reply_msg_id,
                })

    if notify:
        for ev in events:
            try:
                sender(
                    event_type=ev["event_type"],
                    symbol=ev["symbol"],
                    side=ev["side"],
                    price=ev["price"],
                    entry_price=ev["entry_price"],
                    tp1_rr=ev.get("tp1_rr"),
                    tp2_rr=ev.get("tp2_rr"),
                    final_tp_rr=ev.get("final_tp_rr"),
                    final_tp_price=ev.get("final_tp_price"),
                    win_rate_pct=ev.get("win_rate_pct"),
                    reply_to_message_id=ev.get("reply_to_message_id"),
                    trade_id=ev["trade_id"],
                )
            except Exception as exc:
                logger.warning("Lifecycle alert dispatch failed for trade #%s (%s): %s", ev["trade_id"], ev["event_type"], exc)

    return {
        "symbol": sym,
        "high": hi,
        "low": lo,
        "checked_open_trades": len(active_rows),
        "events_count": len(events),
        "events": events,
    }


@app.post("/tv-webhook")
def tv_webhook(payload: WebhookPayload) -> Dict[str, Any]:
    init_db()
    action = payload.action.strip().upper()
    symbol = (payload.symbol or "XAUUSD").strip().upper()

    if action == "NEW_TRADE":
        sl_input = payload.sl_price if payload.sl_price is not None else payload.sl
        entry_input = payload.limit_entry_price if payload.limit_entry_price is not None else payload.entry
        missing = [
            name
            for name, val in [
                ("setup", payload.setup),
                ("side", payload.side),
                ("entry/limit_entry_price", entry_input),
                ("sl/sl_price", sl_input),
                ("tp", payload.tp),
            ]
            if val is None or (isinstance(val, str) and not val.strip())
        ]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"NEW_TRADE missing required field(s): {', '.join(missing)}",
            )

        setup = str(payload.setup).strip()
        tier = str(payload.tier or "Standard").strip()
        side = str(payload.side).strip().upper()
        if side not in ("LONG", "SHORT"):
            raise HTTPException(status_code=400, detail=f"Invalid side '{side}'. Expected LONG or SHORT.")

        # Resolve structural Limit Order type, entry mode, and limit entry price
        raw_order_type = (payload.order_type or "").strip().upper()
        if not raw_order_type:
            order_type = "BUY LIMIT" if side == "LONG" else "SELL LIMIT"
        elif raw_order_type in VALID_ORDER_TYPES:
            order_type = raw_order_type
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid order_type '{raw_order_type}'. Expected BUY LIMIT, SELL LIMIT, or MARKET.",
            )

        raw_entry_mode = (payload.entry_mode or "").strip().upper()
        entry_mode = raw_entry_mode if raw_entry_mode in VALID_ENTRY_MODES else "OB_PROXIMAL"

        entry = float(entry_input)
        current_price = float(payload.current_price) if payload.current_price is not None else None
        # Optional server-side refinement if caller passes raw OB bounds without explicit limit_entry_price
        if payload.limit_entry_price is None and payload.ob_top is not None and payload.ob_bottom is not None:
            ob_t, ob_b = float(payload.ob_top), float(payload.ob_bottom)
            if entry_mode == "OB_50_CE":
                entry = round((ob_t + ob_b) * 0.5, 2)
            elif payload.nested_fvg_edge is not None and ob_b <= float(payload.nested_fvg_edge) <= ob_t:
                entry = round(float(payload.nested_fvg_edge), 2)
            else:
                entry = round(ob_t if side == "LONG" else ob_b, 2)

        sl = float(sl_input)
        tp = float(payload.tp)
        sl_tight = float(payload.sl_tight) if payload.sl_tight is not None else None
        sl_safe = float(payload.sl_safe) if payload.sl_safe is not None else None
        limit_expiry = (payload.limit_expiry or "").strip() or DEFAULT_LIMIT_EXPIRY
        entry_reason = (payload.entry_reason or "").strip() or (
            f"15m/10m OB {'50% CE' if entry_mode == 'OB_50_CE' else 'proximal edge'}"
        )

        # Recalculate sl_distance & risk_pips strictly from limit_entry_price (not close)
        sl_distance = round(abs(entry - sl), 2)
        risk_pips = round(sl_distance * XAUUSD_PIP_MULT, 1)

        state_info = validate_3state_trade_payload(payload, setup=setup, side=side, entry=entry, sl=sl, tp=tp)
        setup_state = state_info["setup_state"]
        setup_type = state_info["setup_type"]
        htf_achievement = state_info["htf_achievement"]
        ltf_achievement = state_info["ltf_achievement"]
        cycle_type = state_info["cycle_type"]
        sl_anchor = state_info["sl_anchor"]
        mss_1h_confirmed = state_info["mss_1h_confirmed"]
        computed_rr = state_info["computed_rr"]

        # Origin TF / Type / Achievement metadata
        origin_tf = (payload.origin_tf or ("1D" if setup.startswith("Daily_") else ("1W" if setup.startswith("Weekly_") else "1H"))).strip().upper()
        origin_type = (payload.origin_type or ("SWEEP" if cycle_type in ("DH_DL_SWEEP", "LIQ_TO_LIQ") else "OB")).strip().upper()
        origin_achieved = bool(payload.origin_achieved) if payload.origin_achieved is not None else bool(htf_achievement)

        # Deterministic Achievement-Weighted Target Selection (Hard >= 3.0R floor)
        target_plan = ai_engine.select_achievement_targets(
            side=side,
            entry=entry,
            sl=sl,
            origin_tf=origin_tf,
            origin_type=origin_type,
            origin_achieved=origin_achieved,
            opposing_liquidity=payload.opposing_liquidity,
            opposing_pois=payload.opposing_pois,
            daily_bias=payload.daily_bias,
            weekly_bias=payload.weekly_bias,
            fallback_tp=tp,
            min_rr=MIN_RR_FILTER,
        )

        # Suppress alert completely if no structural target achieves >= 3.0R
        if target_plan["suppressed"]:
            return {
                "action": "NEW_TRADE",
                "status": "SUPPRESSED",
                "suppressed": True,
                "reason": target_plan["reason"],
                "symbol": symbol,
                "setup": setup,
                "side": side,
                "entry": entry,
                "sl": sl,
                "origin_tf": origin_tf,
                "origin_type": origin_type,
                "origin_achieved": origin_achieved,
                "telegram_sent": False,
            }

        tp1_price = payload.tp1_price if payload.tp1_price is not None else target_plan["tp1_price"]
        tp2_price = payload.tp2_price if payload.tp2_price is not None else target_plan["tp2_price"]
        final_tp_price = payload.final_tp_price if payload.final_tp_price is not None else target_plan["final_tp_price"]
        tp1_rr = payload.tp1_rr if payload.tp1_rr is not None else target_plan["tp1_rr"]
        tp2_rr = payload.tp2_rr if payload.tp2_rr is not None else target_plan["tp2_rr"]
        final_tp_rr = payload.final_tp_rr if payload.final_tp_rr is not None else target_plan["final_tp_rr"]
        cycle_path = target_plan["cycle_path"]
        counter_trend_capped = bool(target_plan["counter_trend_capped"])

        # Terminal TP stored in legacy `tp` column for compatibility
        effective_tp = float(final_tp_price or tp2_price or tp1_price or tp)
        rr = float(tp1_rr or computed_rr)
        rr_ratio = round(rr, 2)
        is_limit_order = order_type in ("BUY LIMIT", "SELL LIMIT")
        init_status = "PENDING_LIMIT" if is_limit_order else "OPEN"
        init_trade_status = "PENDING_LIMIT" if is_limit_order else "ACTIVE"
        init_fill_status = "PENDING_LIMIT" if is_limit_order else "FILLED"
        ts = payload.timestamp.strip() if payload.timestamp else utc_iso_now()
        session_info = classify_ist_session(ts)

        with get_db() as conn:
            win_rates = get_setup_win_rates(conn, setup)
            cur = conn.execute(
                """
                INSERT INTO trades (
                    timestamp, symbol, setup, tier, side, entry, sl, tp, rr, status,
                    setup_state, htf_achievement, ltf_achievement, cycle_type, sl_anchor,
                    origin_tf, origin_type, origin_achieved,
                    tp1_price, tp2_price, final_tp_price, tp1_rr, tp2_rr, final_tp_rr,
                    cycle_path, counter_trend_capped,
                    tp1_hit, tp2_hit, final_tp_hit, sl_hit, active_sl, trade_status,
                    order_type, entry_mode, fill_status, limit_entry_price, limit_expiry,
                    current_price_at_signal, sl_distance, risk_pips, rr_ratio, sl_tight, sl_safe
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts, symbol, setup, tier, side, entry, sl, effective_tp, rr, init_status,
                    setup_state, int(htf_achievement), int(ltf_achievement), cycle_type, sl_anchor,
                    origin_tf, origin_type, int(origin_achieved),
                    tp1_price, tp2_price, final_tp_price, tp1_rr, tp2_rr, final_tp_rr,
                    cycle_path, int(counter_trend_capped), sl, init_trade_status,
                    order_type, entry_mode, init_fill_status, entry, limit_expiry,
                    current_price, sl_distance, risk_pips, rr_ratio, sl_tight, sl_safe,
                ),
            )
            trade_id = cur.lastrowid

            # Fan out pending UNLOGGED row to EVERY registered user in `user_trades`
            registered_users = conn.execute(
                "SELECT user_id, user_name FROM user_profiles ORDER BY rowid ASC"
            ).fetchall()
            for u in registered_users:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO user_trades (
                        signal_id, user_id, user_name, timestamp, symbol, setup, tier,
                        side, entry, sl, tp, rr, status, execution_status, discipline_tag, actual_r, source,
                        setup_state, htf_achievement, ltf_achievement, cycle_type, sl_anchor,
                        origin_tf, origin_achieved, tp1_price, tp2_price, final_tp_price,
                        tp1_rr, tp2_rr, final_tp_rr, tp1_hit, trade_status,
                        order_type, entry_mode, fill_status, limit_entry_price
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNLOGGED', 'UNAUDITED', NULL, 'LIVE', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade_id, u["user_id"], u["user_name"], ts, symbol,
                        setup, tier, side, entry, sl, effective_tp, rr, init_status,
                        setup_state, int(htf_achievement), int(ltf_achievement), cycle_type, sl_anchor,
                        origin_tf, int(origin_achieved), tp1_price, tp2_price, final_tp_price,
                        tp1_rr, tp2_rr, final_tp_rr, init_trade_status,
                        order_type, entry_mode, init_fill_status, entry,
                    ),
                )

        ai_note = ""
        telegram_sent = False
        telegram_detail = "Skipped (notify=false)"
        telegram_msg_id: Optional[int] = None
        news_warning: Dict[str, Any] = {
            "active": False,
            "window_minutes": 30,
            "events": [],
            "summary": "",
        }
        telegram_preview = alert_worker.format_webhook_alert_message(
            symbol=symbol,
            setup=setup,
            tier=tier,
            side=side,
            entry=entry,
            sl=sl,
            tp=effective_tp,
            rr=rr,
            win_rate_summary=win_rates["formatted"],
            ai_note="",
            session=session_info["label"],
            news_warning=news_warning,
            signal_id=int(trade_id),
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
            limit_entry_price=entry,
            current_price=current_price,
            sl_distance=sl_distance,
            risk_pips=risk_pips,
            limit_expiry=limit_expiry,
            entry_reason=entry_reason,
            sl_tight=sl_tight,
            sl_safe=sl_safe,
        )

        if payload.notify:
            try:
                news_items = data_fetcher.get_macro_news(limit_per_feed=8, max_total=12)
                news_warning = data_fetcher.check_news_warning(
                    news_items, reference_time=ts, window_minutes=30
                )
            except Exception as exc:
                logger.warning("News warning check failed (%s); continuing without warning.", exc)

            ai_note = ai_engine.review_webhook_setup(
                symbol=symbol,
                setup=setup,
                tier=tier,
                side=side,
                entry=entry,
                sl=sl,
                tp=effective_tp,
                rr=rr,
                win_rate_summary=win_rates["formatted"],
                news_warning=news_warning,
                setup_state=setup_state,
                setup_type=setup_type,
                htf_achievement=htf_achievement,
                ltf_achievement=ltf_achievement,
                cycle_type=cycle_type,
                sl_anchor=sl_anchor,
                order_type=order_type,
                entry_mode=entry_mode,
                limit_entry_price=entry,
                current_price=current_price,
                sl_distance=sl_distance,
                risk_pips=risk_pips,
                limit_expiry=limit_expiry,
                entry_reason=entry_reason,
            )
            telegram_sent, telegram_detail, telegram_msg_id = alert_worker.send_webhook_alert(
                symbol=symbol,
                setup=setup,
                tier=tier,
                side=side,
                entry=entry,
                sl=sl,
                tp=effective_tp,
                rr=rr,
                win_rate_summary=win_rates["formatted"],
                ai_note=ai_note,
                session=session_info["label"],
                all_time_wr=win_rates["all_time"]["win_rate_pct"],
                last_90d_wr=win_rates["last_90d"]["win_rate_pct"],
                has_history=(win_rates["all_time"]["total"] > 0 or win_rates["last_90d"]["total"] > 0),
                news_warning=news_warning,
                signal_id=int(trade_id),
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
                limit_entry_price=entry,
                current_price=current_price,
                sl_distance=sl_distance,
                risk_pips=risk_pips,
                limit_expiry=limit_expiry,
                entry_reason=entry_reason,
                sl_tight=sl_tight,
                sl_safe=sl_safe,
            )
            if telegram_msg_id is not None:
                with get_db() as conn:
                    conn.execute(
                        "UPDATE trades SET telegram_message_id = ? WHERE id = ?",
                        (int(telegram_msg_id), trade_id),
                    )

        return {
            "action": "NEW_TRADE",
            "trade_id": trade_id,
            "timestamp": ts,
            "session": session_info,
            "symbol": symbol,
            "setup": setup,
            "setup_type": setup_type,
            "setup_state": setup_state,
            "htf_achievement": htf_achievement,
            "ltf_achievement": ltf_achievement,
            "cycle_type": cycle_type,
            "cycle_path": cycle_path,
            "sl_anchor": sl_anchor,
            "mss_1h_confirmed": mss_1h_confirmed,
            "origin_tf": origin_tf,
            "origin_type": origin_type,
            "origin_achieved": origin_achieved,
            "counter_trend_capped": counter_trend_capped,
            "tier": tier,
            "side": side,
            "order_type": order_type,
            "entry_mode": entry_mode,
            "limit_entry_price": entry,
            "entry": entry,
            "current_price": current_price,
            "entry_reason": entry_reason,
            "limit_expiry": limit_expiry,
            "sl": sl,
            "sl_price": sl,
            "sl_tight": sl_tight,
            "sl_safe": sl_safe,
            "sl_distance": sl_distance,
            "risk_pips": risk_pips,
            "active_sl": sl,
            "tp": effective_tp,
            "tp1_price": tp1_price,
            "tp2_price": tp2_price,
            "final_tp_price": final_tp_price,
            "tp1_rr": tp1_rr,
            "tp2_rr": tp2_rr,
            "final_tp_rr": final_tp_rr,
            "rr": rr,
            "rr_ratio": rr_ratio,
            "status": init_status,
            "trade_status": init_trade_status,
            "fill_status": init_fill_status,
            "win_rates": win_rates,
            "news_warning": news_warning,
            "ai_note": ai_note,
            "telegram_sent": telegram_sent,
            "telegram_detail": telegram_detail,
            "telegram_message_id": telegram_msg_id,
            "telegram_preview": telegram_preview,
        }

    if action == "CLOSE_CHECK":
        if payload.high is None or payload.low is None:
            raise HTTPException(
                status_code=400,
                detail="CLOSE_CHECK requires numeric 'high' and 'low' fields.",
            )

        bar_high = float(payload.high)
        bar_low = float(payload.low)

        # Silent background evaluation of shadow 1H continuation OBs (no alerts/UI)
        try:
            shadow_logger.evaluate_shadow_obs(symbol, bar_high, bar_low, db_path=DB_PATH)
        except Exception as shadow_exc:
            logger.debug("Shadow OB eval skipped for %s: %s", symbol, shadow_exc)

        lifecycle_res = evaluate_active_trades_lifecycle(
            symbol=symbol,
            candle_high=bar_high,
            candle_low=bar_low,
            db_path=DB_PATH,
            notify=payload.notify,
        )

        return {
            "action": "CLOSE_CHECK",
            "symbol": symbol,
            "high": bar_high,
            "low": bar_low,
            "checked_open_trades": lifecycle_res["checked_open_trades"],
            "closed_count": lifecycle_res["events_count"],
            "events_count": lifecycle_res["events_count"],
            "closed_trades": lifecycle_res["events"],
            "events": lifecycle_res["events"],
        }

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported action '{payload.action}'. Expected NEW_TRADE or CLOSE_CHECK.",
    )


# ------------------------------------------------------------------------------
# Single-Service Reverse Proxy: /dashboard -> internal Streamlit (127.0.0.1:8501)
# ------------------------------------------------------------------------------

STREAMLIT_INTERNAL_HOST = os.getenv("STREAMLIT_INTERNAL_HOST", "127.0.0.1")
STREAMLIT_INTERNAL_PORT = int(os.getenv("STREAMLIT_INTERNAL_PORT", "8501"))
_STREAMLIT_HTTP_BASE = f"http://{STREAMLIT_INTERNAL_HOST}:{STREAMLIT_INTERNAL_PORT}"
_STREAMLIT_WS_BASE = f"ws://{STREAMLIT_INTERNAL_HOST}:{STREAMLIT_INTERNAL_PORT}"
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-encoding",
        "content-length",
    }
)


@app.get("/dashboard")
async def dashboard_redirect() -> RedirectResponse:
    """Redirect bare /dashboard to /dashboard/ so Streamlit baseUrlPath resolves cleanly."""
    return RedirectResponse(url="/dashboard/", status_code=307)


@app.api_route(
    "/dashboard/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
)
async def proxy_streamlit_http(request: Request, path: str) -> Response:
    """Reverse-proxy HTTP requests under /dashboard/* to internal Streamlit on port 8501."""
    try:
        import httpx
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Reverse proxy requires `httpx`. Install with `pip install httpx`.",
        ) from exc

    query = f"?{request.url.query}" if request.url.query else ""
    target_url = f"{_STREAMLIT_HTTP_BASE}/dashboard/{path}{query}"
    fwd_headers = {
        k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    body = await request.body()

    try:
        async with httpx.AsyncClient(follow_redirects=False, timeout=60.0) as client:
            upstream = await client.request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=body,
            )
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Streamlit dashboard is not running on {_STREAMLIT_HTTP_BASE}. "
                "Start the combined service via `bash start.sh`."
            ),
        ) from exc

    resp_headers = {
        k: v for k, v in upstream.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=resp_headers,
        media_type=upstream.headers.get("content-type"),
    )


@app.websocket("/dashboard/{path:path}")
async def proxy_streamlit_ws(websocket: WebSocket, path: str) -> None:
    """Reverse-proxy WebSocket traffic (e.g. _stcore/stream) to internal Streamlit on port 8501."""
    try:
        import websockets
    except ImportError:
        await websocket.close(code=1011, reason="websockets package missing")
        return

    query = f"?{websocket.url.query}" if websocket.url.query else ""
    upstream_url = f"{_STREAMLIT_WS_BASE}/dashboard/{path}{query}"

    subprotocols = websocket.headers.get("sec-websocket-protocol")
    proto_list = [p.strip() for p in subprotocols.split(",") if p.strip()] if subprotocols else None
    accepted_proto = proto_list[0] if proto_list else None
    await websocket.accept(subprotocol=accepted_proto)

    try:
        connect_kwargs: Dict[str, Any] = {"max_size": None}
        if proto_list:
            connect_kwargs["subprotocols"] = proto_list

        async with websockets.connect(upstream_url, **connect_kwargs) as upstream:
            async def client_to_upstream() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await upstream.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await upstream.send(msg["bytes"])
                except WebSocketDisconnect:
                    pass

            async def upstream_to_client() -> None:
                async for msg in upstream:
                    if isinstance(msg, bytes):
                        await websocket.send_bytes(msg)
                    else:
                        await websocket.send_text(msg)

            done, pending = await asyncio.wait(
                [
                    asyncio.create_task(client_to_upstream()),
                    asyncio.create_task(upstream_to_client()),
                ],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
    except Exception as exc:
        logger.debug("Dashboard WebSocket proxy closed for %s: %s", upstream_url, exc)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    init_db()
    uvicorn.run("webhook_tracker:app", host="0.0.0.0", port=8000, reload=True)
