"""
Silent background shadow-logger for 1H Continuation Order Blocks.

Strictly isolated from live trading logic, Streamlit UI, Gemini Copilot,
and Telegram alerts. Persists only to the separate `shadow_continuation_obs`
table inside the existing `xauusd_trades.db` SQLite database.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "xauusd_trades.db"

DEFAULT_RR_RATIO = 3.0
DEFAULT_EXPIRY_HOURS = 72
VALID_DIRECTIONS = ("BULLISH", "BEARISH")
VALID_STATUSES = ("PENDING", "ACTIVE", "WIN", "LOSS", "EXPIRED")


def _utc_iso_now() -> str:
    """Return strict ISO-8601 UTC timestamp: YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(raw_ts: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not raw_ts:
        return None
    if isinstance(raw_ts, datetime):
        return raw_ts.astimezone(timezone.utc) if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    try:
        s = str(raw_ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _normalize_iso(raw_ts: Any) -> str:
    dt = _parse_utc(raw_ts)
    if dt is None:
        return _utc_iso_now()
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def _get_conn(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_shadow_table(db_path: Optional[Path] = None) -> None:
    """Create the isolated `shadow_continuation_obs` table if it does not exist."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    with _get_conn(target_db) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shadow_continuation_obs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                direction TEXT NOT NULL,
                ob_top REAL NOT NULL,
                ob_bottom REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                formed_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                resolved_at TEXT,
                UNIQUE(symbol, timeframe, direction, formed_at)
            )
            """
        )


def log_shadow_continuation_ob(
    symbol: str,
    timeframe: str,
    direction: str,
    ob_top: float,
    ob_bottom: float,
    formed_at: Any,
    db_path: Optional[Path] = None,
    rr_ratio: float = DEFAULT_RR_RATIO,
) -> Optional[int]:
    """
    Silently log a rejected 1H Continuation Order Block as `PENDING` with a
    strict 3:1 R:R (`entry` = proximal edge, `sl` = distal edge, `tp` = 3R).

    Prevents duplicate entries for the same zone. Never raises to callers and
    never sends alerts or touches live tables.
    """
    try:
        sym = str(symbol or "").upper().strip()
        tf = str(timeframe or "").lower().strip()
        dir_u = str(direction or "").upper().strip()
        top = float(ob_top)
        bottom = float(ob_bottom)
        if not sym or not tf or dir_u not in VALID_DIRECTIONS or top <= bottom:
            return None

        risk = top - bottom
        if dir_u == "BULLISH":
            entry_price = top
            stop_loss = bottom
            take_profit = entry_price + (rr_ratio * risk)
        else:  # BEARISH
            entry_price = bottom
            stop_loss = top
            take_profit = entry_price - (rr_ratio * risk)

        formed_iso = _normalize_iso(formed_at)
        target_db = Path(db_path) if db_path is not None else DB_PATH
        init_shadow_table(target_db)

        with _get_conn(target_db) as conn:
            # Zone-level deduplication (same symbol/tf/dir with identical bounds or timestamp)
            dup = conn.execute(
                """
                SELECT id FROM shadow_continuation_obs
                WHERE symbol = ?
                  AND timeframe = ?
                  AND direction = ?
                  AND (
                      formed_at = ?
                      OR (ABS(ob_top - ?) < 1e-9 AND ABS(ob_bottom - ?) < 1e-9)
                  )
                LIMIT 1
                """,
                (sym, tf, dir_u, formed_iso, top, bottom),
            ).fetchone()
            if dup is not None:
                return None

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shadow_continuation_obs (
                    symbol, timeframe, direction,
                    ob_top, ob_bottom,
                    entry_price, stop_loss, take_profit,
                    formed_at, status, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL)
                """,
                (
                    sym,
                    tf,
                    dir_u,
                    top,
                    bottom,
                    entry_price,
                    stop_loss,
                    take_profit,
                    formed_iso,
                ),
            )
            return int(cur.lastrowid) if cur.rowcount else None
    except Exception as exc:
        logger.debug("Shadow continuation OB logging skipped: %s", exc)
        return None


def evaluate_shadow_obs(
    symbol: str,
    candle_high: float,
    candle_low: float,
    db_path: Optional[Path] = None,
    expiry_hours: int = DEFAULT_EXPIRY_HOURS,
    candle_time: Any = None,
) -> Dict[str, int]:
    """
    Passively evaluate `PENDING` and `ACTIVE` shadow OBs for `symbol` against a
    candle's high and low:
        PENDING -> ACTIVE -> WIN / LOSS / EXPIRED

    Checks Stop-Loss BEFORE Take-Profit on the same candle (conservative rule).
    """
    summary = {"checked": 0, "activated": 0, "wins": 0, "losses": 0, "expired": 0}
    try:
        sym = str(symbol or "").upper().strip()
        hi = float(candle_high)
        lo = float(candle_low)
        if not sym or hi < lo:
            return summary

        now_dt = _parse_utc(candle_time) or datetime.now(timezone.utc)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        target_db = Path(db_path) if db_path is not None else DB_PATH
        init_shadow_table(target_db)

        with _get_conn(target_db) as conn:
            rows = conn.execute(
                """
                SELECT * FROM shadow_continuation_obs
                WHERE symbol = ?
                  AND status IN ('PENDING', 'ACTIVE')
                ORDER BY id ASC
                """,
                (sym,),
            ).fetchall()

            summary["checked"] = len(rows)

            for row in rows:
                row_id = row["id"]
                direction = str(row["direction"]).upper()
                status = str(row["status"]).upper()
                entry = float(row["entry_price"])
                sl = float(row["stop_loss"])
                tp = float(row["take_profit"])
                formed_dt = _parse_utc(row["formed_at"])

                new_status: Optional[str] = None
                resolved_at: Optional[str] = None

                if status == "PENDING":
                    # Expire stale unfilled zones
                    if formed_dt is not None and expiry_hours > 0:
                        age_hours = (now_dt - formed_dt).total_seconds() / 3600.0
                        if age_hours >= expiry_hours:
                            new_status = "EXPIRED"
                            resolved_at = now_iso

                    if new_status is None:
                        if direction == "BULLISH":
                            # Gapped cleanly past distal edge without overlapping zone
                            if hi < sl:
                                new_status = "EXPIRED"
                                resolved_at = now_iso
                            elif lo <= entry:
                                # Proximal edge tapped -> ACTIVE, then check SL before TP
                                if lo <= sl:
                                    new_status = "LOSS"
                                    resolved_at = now_iso
                                elif hi >= tp:
                                    new_status = "WIN"
                                    resolved_at = now_iso
                                else:
                                    new_status = "ACTIVE"
                        elif direction == "BEARISH":
                            if lo > sl:
                                new_status = "EXPIRED"
                                resolved_at = now_iso
                            elif hi >= entry:
                                # Proximal edge tapped -> ACTIVE, then check SL before TP
                                if hi >= sl:
                                    new_status = "LOSS"
                                    resolved_at = now_iso
                                elif lo <= tp:
                                    new_status = "WIN"
                                    resolved_at = now_iso
                                else:
                                    new_status = "ACTIVE"

                elif status == "ACTIVE":
                    # Conservative tie-breaker: check SL before TP on the same candle
                    if direction == "BULLISH":
                        if lo <= sl:
                            new_status = "LOSS"
                            resolved_at = now_iso
                        elif hi >= tp:
                            new_status = "WIN"
                            resolved_at = now_iso
                    elif direction == "BEARISH":
                        if hi >= sl:
                            new_status = "LOSS"
                            resolved_at = now_iso
                        elif lo <= tp:
                            new_status = "WIN"
                            resolved_at = now_iso

                if new_status is not None:
                    conn.execute(
                        """
                        UPDATE shadow_continuation_obs
                        SET status = ?, resolved_at = ?
                        WHERE id = ?
                        """,
                        (new_status, resolved_at, row_id),
                    )
                    if new_status == "ACTIVE":
                        summary["activated"] += 1
                    elif new_status == "WIN":
                        summary["wins"] += 1
                    elif new_status == "LOSS":
                        summary["losses"] += 1
                    elif new_status == "EXPIRED":
                        summary["expired"] += 1
    except Exception as exc:
        logger.debug("Shadow OB evaluation skipped for %s: %s", symbol, exc)

    return summary
