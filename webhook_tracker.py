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

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import ai_engine
import alert_worker

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "xauusd_trades.db"
IST = ZoneInfo("Asia/Kolkata")
SESSION_ORDER = ("Asian", "London", "New York", "Off-Hours / Rollover")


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
def get_db(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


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


def _calc_win_rate_bucket(wins: int, losses: int) -> Dict[str, Any]:
    total = wins + losses
    pct = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "wins": wins,
        "losses": losses,
        "total": total,
        "win_rate_pct": pct,
    }


def get_setup_win_rates(conn: sqlite3.Connection, setup: str) -> Dict[str, Any]:
    """
    Compute BOTH:
    - All-Time Win Rate across all historical WIN/LOSS rows for `setup`
    - Last 90-Day Win Rate where timestamp >= datetime('now', '-90 days')
    Uses SQLite's `datetime(timestamp)` so ISO-8601 'T'/'Z' compares accurately
    against `datetime('now', '-90 days')`.
    """
    all_row = conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses
        FROM trades
        WHERE setup = ?
          AND status IN ('WIN', 'LOSS')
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
          AND datetime(timestamp) >= datetime('now', '-90 days')
        """,
        (setup,),
    ).fetchone()

    all_time = _calc_win_rate_bucket(int(all_row["wins"] or 0), int(all_row["losses"] or 0))
    last_90d = _calc_win_rate_bucket(int(d90_row["wins"] or 0), int(d90_row["losses"] or 0))

    pnl_row = conn.execute(
        """
        SELECT
            AVG(rr) AS avg_rr,
            SUM(CASE WHEN status = 'WIN' THEN rr WHEN status = 'LOSS' THEN -1.0 ELSE 0.0 END) AS net_r
        FROM trades
        WHERE setup = ?
          AND status IN ('WIN', 'LOSS')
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
        "formatted": f"{all_str} | {d90_str}",
    }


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


# ------------------------------------------------------------------------------
# Request Schema
# ------------------------------------------------------------------------------

class WebhookPayload(BaseModel):
    action: str = Field(..., description="NEW_TRADE or CLOSE_CHECK")
    symbol: Optional[str] = Field(default="XAUUSD")
    setup: Optional[str] = None
    tier: Optional[str] = Field(default="Standard")
    side: Optional[str] = None
    entry: Optional[float] = None
    sl: Optional[float] = None
    tp: Optional[float] = None
    rr: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    timestamp: Optional[str] = None
    notify: bool = Field(default=True, description="Set false for dry-run tests without Telegram/Gemini calls.")


# ------------------------------------------------------------------------------
# Lifecycle & Routes
# ------------------------------------------------------------------------------

@app.on_event("startup")
def on_startup() -> None:
    init_db()
    logger.info("Initialized SQLite database at %s", DB_PATH)


@app.get("/")
def root() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/health")
def health() -> Dict[str, Any]:
    init_db()
    return {
        "status": "ok",
        "db_path": str(DB_PATH),
        "utc_time": utc_iso_now(),
        "ist_time": alert_worker.format_ist(),
    }


@app.get("/stats")
def stats() -> Dict[str, Any]:
    init_db()
    with get_db() as conn:
        rows = conn.execute("SELECT DISTINCT setup FROM trades ORDER BY setup").fetchall()
        by_setup = [get_setup_win_rates(conn, r["setup"]) for r in rows]
        by_session = get_session_stats(conn)
        open_count = conn.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN'").fetchone()["cnt"]
        total_count = conn.execute("SELECT COUNT(*) AS cnt FROM trades").fetchone()["cnt"]
    return {
        "total_trades": int(total_count),
        "open_trades": int(open_count),
        "setups": by_setup,
        "sessions": by_session,
    }


@app.post("/tv-webhook")
def tv_webhook(payload: WebhookPayload) -> Dict[str, Any]:
    init_db()
    action = payload.action.strip().upper()
    symbol = (payload.symbol or "XAUUSD").strip().upper()

    if action == "NEW_TRADE":
        missing = [
            name
            for name, val in [
                ("setup", payload.setup),
                ("side", payload.side),
                ("entry", payload.entry),
                ("sl", payload.sl),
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

        entry = float(payload.entry)
        sl = float(payload.sl)
        tp = float(payload.tp)
        risk = abs(entry - sl)
        computed_rr = round(abs(tp - entry) / risk, 2) if risk > 0 else 0.0
        rr = round(float(payload.rr), 2) if payload.rr is not None else computed_rr
        ts = payload.timestamp.strip() if payload.timestamp else utc_iso_now()
        session_info = classify_ist_session(ts)

        with get_db() as conn:
            win_rates = get_setup_win_rates(conn, setup)
            cur = conn.execute(
                """
                INSERT INTO trades (timestamp, symbol, setup, tier, side, entry, sl, tp, rr, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                """,
                (ts, symbol, setup, tier, side, entry, sl, tp, rr),
            )
            trade_id = cur.lastrowid

        ai_note = ""
        telegram_sent = False
        telegram_detail = "Skipped (notify=false)"

        if payload.notify:
            ai_note = ai_engine.review_webhook_setup(
                symbol=symbol,
                setup=setup,
                tier=tier,
                side=side,
                entry=entry,
                sl=sl,
                tp=tp,
                rr=rr,
                win_rate_summary=win_rates["formatted"],
            )
            telegram_sent, telegram_detail = alert_worker.send_webhook_alert(
                symbol=symbol,
                setup=setup,
                tier=tier,
                side=side,
                entry=entry,
                sl=sl,
                tp=tp,
                rr=rr,
                win_rate_summary=win_rates["formatted"],
                ai_note=ai_note,
                session=session_info["label"],
                all_time_wr=win_rates["all_time"]["win_rate_pct"],
                last_90d_wr=win_rates["last_90d"]["win_rate_pct"],
                has_history=(win_rates["all_time"]["total"] > 0 or win_rates["last_90d"]["total"] > 0),
            )

        return {
            "action": "NEW_TRADE",
            "trade_id": trade_id,
            "timestamp": ts,
            "session": session_info,
            "symbol": symbol,
            "setup": setup,
            "tier": tier,
            "side": side,
            "entry": entry,
            "sl": sl,
            "tp": tp,
            "rr": rr,
            "status": "OPEN",
            "win_rates": win_rates,
            "ai_note": ai_note,
            "telegram_sent": telegram_sent,
            "telegram_detail": telegram_detail,
        }

    if action == "CLOSE_CHECK":
        if payload.high is None or payload.low is None:
            raise HTTPException(
                status_code=400,
                detail="CLOSE_CHECK requires numeric 'high' and 'low' fields.",
            )

        bar_high = float(payload.high)
        bar_low = float(payload.low)
        closed_trades: List[Dict[str, Any]] = []

        with get_db() as conn:
            open_rows = conn.execute(
                """
                SELECT * FROM trades
                WHERE status = 'OPEN'
                  AND symbol = ?
                ORDER BY id ASC
                """,
                (symbol,),
            ).fetchall()

            for row in open_rows:
                side = str(row["side"]).upper()
                sl = float(row["sl"])
                tp = float(row["tp"])
                new_status: Optional[str] = None

                if side == "LONG":
                    if bar_high >= tp:
                        new_status = "WIN"
                    elif bar_low <= sl:
                        new_status = "LOSS"
                elif side == "SHORT":
                    if bar_low <= tp:
                        new_status = "WIN"
                    elif bar_high >= sl:
                        new_status = "LOSS"

                if new_status is not None:
                    conn.execute(
                        "UPDATE trades SET status = ? WHERE id = ?",
                        (new_status, row["id"]),
                    )
                    updated_wr = get_setup_win_rates(conn, row["setup"])
                    closed_trades.append({
                        "id": row["id"],
                        "symbol": row["symbol"],
                        "setup": row["setup"],
                        "tier": row["tier"],
                        "side": side,
                        "entry": row["entry"],
                        "sl": sl,
                        "tp": tp,
                        "rr": row["rr"],
                        "status": new_status,
                        "win_rates": updated_wr,
                    })

        if payload.notify:
            for t in closed_trades:
                alert_worker.send_webhook_close_alert(
                    symbol=t["symbol"],
                    setup=t["setup"],
                    side=t["side"],
                    status=t["status"],
                    entry=t["entry"],
                    sl=t["sl"],
                    tp=t["tp"],
                    rr=t["rr"],
                    win_rate_summary=t["win_rates"]["formatted"],
                )

        return {
            "action": "CLOSE_CHECK",
            "symbol": symbol,
            "high": bar_high,
            "low": bar_low,
            "checked_open_trades": len(open_rows),
            "closed_count": len(closed_trades),
            "closed_trades": closed_trades,
        }

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported action '{payload.action}'. Expected NEW_TRADE or CLOSE_CHECK.",
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    init_db()
    uvicorn.run("webhook_tracker:app", host="0.0.0.0", port=8000, reload=True)
