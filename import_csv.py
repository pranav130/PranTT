"""
Historical TradingView Strategy Tester CSV Importer (`import_csv.py`).

Parses a TradingView "List of Trades" CSV export and backfills `xauusd_trades.db`
with strict ISO-8601 UTC timestamps (`YYYY-MM-DDTHH:MM:SSZ`), setup tags, tiers,
sides, entry/SL/TP/R:R, and WIN/LOSS status — safely deduplicating existing rows.

CLI Usage:
    python import_csv.py --csv path/to/trades.csv
    python import_csv.py --csv path/to/trades.csv --symbol XAUUSD --tz UTC
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

from webhook_tracker import (
    DB_PATH,
    classify_ist_session,
    get_db,
    get_session_stats,
    get_setup_win_rates,
    init_db,
)

TIER_MAP: Dict[str, str] = {
    "Daily_1H_OB_SameDay_Direct": "A+",
    "Daily_1H_OB_15m_Disp_MSS": "A+",
    "Daily_1H_OB_15m_Disp": "Standard",
    "Weekly_4H_OB_1H_Disp": "A+",
    "Weekly_4H_OB_15m_1H_Disp": "A+",
    "Weekly_4H_OB_15m_Disp": "Standard",
}


def _clean_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "n/a", "-"):
        return default
    # Strip currency symbols, commas, percent signs, spaces
    s = re.sub(r"[^0-9.\-+]", "", s)
    if not s or s in (".", "-", "+"):
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _to_iso_utc(raw_ts: Any, source_tz: str = "UTC") -> str:
    """Convert any TradingView timestamp string into strict ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ)."""
    ts = pd.Timestamp(str(raw_ts).strip())
    if ts.tzinfo is None:
        ts = ts.tz_localize(ZoneInfo(source_tz))
    return ts.tz_convert(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _find_col(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    norm = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    # Substring fallback for TradingView variants like "Net P&L USD" or "Profit USD"
    for cand in candidates:
        for low, orig in norm.items():
            if cand in low:
                return orig
    return None


def _infer_sl_tp_rr(
    side: str,
    entry: float,
    exit_price: Optional[float],
    status: str,
    sl_val: Optional[float],
    tp_val: Optional[float],
    rr_val: Optional[float],
    default_rr: float = 3.0,
) -> Tuple[float, float, float]:
    """
    Use explicit SL/TP/RR columns when present; otherwise reconstruct cleanly from
    entry/exit prices and `default_rr` (3.0) so DB columns remain numeric and meaningful.
    """
    rr = round(rr_val, 2) if (rr_val is not None and rr_val > 0) else default_rr

    if sl_val is not None and tp_val is not None:
        risk = abs(entry - sl_val)
        if rr_val is None and risk > 0:
            rr = round(abs(tp_val - entry) / risk, 2)
        return round(sl_val, 4), round(tp_val, 4), rr

    if exit_price is not None:
        move = abs(exit_price - entry)
        if move > 0:
            if status == "WIN":
                tp = exit_price
                risk = move / rr
                sl = entry - risk if side == "LONG" else entry + risk
            else:
                sl = exit_price
                tp = entry + (move * rr) if side == "LONG" else entry - (move * rr)
            return round(sl, 4), round(tp, 4), rr

    return round(entry, 4), round(entry, 4), rr


def parse_tradingview_csv(
    csv_path: Path,
    symbol: str = "XAUUSD",
    source_tz: str = "UTC",
    default_rr: float = 3.0,
) -> List[Dict[str, Any]]:
    """
    Parse either:
    1) Standard TradingView Strategy Tester "List of Trades" CSV (2 rows per trade:
       `Entry long`/`Entry short` and `Exit long`/`Exit short` grouped by `Trade #`).
    2) Single-row flat trade CSV containing setup/side/entry/profit/timestamp columns.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    if not rows:
        return []

    cols = list(rows[0].keys())
    col_trade_num = _find_col(cols, ("trade #", "trade number", "trade_id", "id"))
    col_type = _find_col(cols, ("type",))
    col_signal = _find_col(cols, ("signal", "setup"))
    col_ts = _find_col(cols, ("date/time", "date and time", "timestamp", "time", "date"))
    col_price = _find_col(cols, ("price usd", "price usdt", "price", "entry"))
    col_profit = _find_col(cols, ("net p&l usd", "net p&l", "profit usd", "profit", "p&l", "pnl"))
    col_side = _find_col(cols, ("side", "direction"))
    col_sl = _find_col(cols, ("sl", "stop loss", "stop"))
    col_tp = _find_col(cols, ("tp", "take profit", "limit"))
    col_rr = _find_col(cols, ("rr", "r:r", "risk_reward"))
    col_sym = _find_col(cols, ("symbol", "ticker"))

    parsed: List[Dict[str, Any]] = []

    # --- Format 1: Standard TradingView 2-row-per-trade export ---
    if col_trade_num and col_type:
        grouped: Dict[str, List[Dict[str, str]]] = {}
        for row in rows:
            tnum = str(row.get(col_trade_num, "")).strip()
            if not tnum:
                continue
            grouped.setdefault(tnum, []).append(row)

        for _, trows in grouped.items():
            entry_row = None
            exit_row = None
            for r in trows:
                t_low = str(r.get(col_type, "")).strip().lower()
                if "entry" in t_low:
                    entry_row = r
                elif "exit" in t_low:
                    exit_row = r

            # Only backfill closed trades (WIN / LOSS)
            if entry_row is None or exit_row is None:
                continue

            entry_type_low = str(entry_row.get(col_type, "")).strip().lower()
            side = "LONG" if "long" in entry_type_low else ("SHORT" if "short" in entry_type_low else "")
            if not side and col_side:
                s_val = str(entry_row.get(col_side, "")).strip().upper()
                side = "LONG" if "LONG" in s_val else ("SHORT" if "SHORT" in s_val else "")
            if not side:
                continue

            setup = str(entry_row.get(col_signal, "")).strip() if col_signal else "Unknown_Setup"
            if not setup:
                setup = str(exit_row.get(col_signal, "Unknown_Setup")).strip() or "Unknown_Setup"

            raw_ts = entry_row.get(col_ts) or exit_row.get(col_ts) if col_ts else None
            if not raw_ts:
                continue
            iso_ts = _to_iso_utc(raw_ts, source_tz=source_tz)

            entry_price = _clean_float(entry_row.get(col_price)) if col_price else None
            exit_price = _clean_float(exit_row.get(col_price)) if col_price else None
            profit = _clean_float(exit_row.get(col_profit)) if col_profit else None

            if entry_price is None or profit is None:
                continue

            status = "WIN" if profit > 0 else "LOSS"
            sl_raw = _clean_float(entry_row.get(col_sl)) if col_sl else None
            tp_raw = _clean_float(entry_row.get(col_tp)) if col_tp else None
            rr_raw = _clean_float(entry_row.get(col_rr)) if col_rr else None
            sl, tp, rr = _infer_sl_tp_rr(side, entry_price, exit_price, status, sl_raw, tp_raw, rr_raw, default_rr)

            row_sym = str(entry_row.get(col_sym, symbol)).strip().upper() if col_sym else symbol.upper()
            parsed.append({
                "timestamp": iso_ts,
                "symbol": row_sym or symbol.upper(),
                "setup": setup,
                "tier": TIER_MAP.get(setup, "Standard"),
                "side": side,
                "entry": round(entry_price, 4),
                "sl": sl,
                "tp": tp,
                "rr": rr,
                "status": status,
            })

    # --- Format 2: Single-row flat CSV fallback ---
    else:
        for row in rows:
            setup = str(row.get(col_signal, "")).strip() if col_signal else "Unknown_Setup"
            raw_ts = row.get(col_ts) if col_ts else None
            entry_price = _clean_float(row.get(col_price)) if col_price else None
            profit = _clean_float(row.get(col_profit)) if col_profit else None
            raw_side = str(row.get(col_side, "")).strip().upper() if col_side else ""
            side = "LONG" if "LONG" in raw_side else ("SHORT" if "SHORT" in raw_side else "")

            if not (raw_ts and entry_price is not None and profit is not None and side):
                continue

            status = "WIN" if profit > 0 else "LOSS"
            sl_raw = _clean_float(row.get(col_sl)) if col_sl else None
            tp_raw = _clean_float(row.get(col_tp)) if col_tp else None
            rr_raw = _clean_float(row.get(col_rr)) if col_rr else None
            sl, tp, rr = _infer_sl_tp_rr(side, entry_price, None, status, sl_raw, tp_raw, rr_raw, default_rr)

            row_sym = str(row.get(col_sym, symbol)).strip().upper() if col_sym else symbol.upper()
            parsed.append({
                "timestamp": _to_iso_utc(raw_ts, source_tz=source_tz),
                "symbol": row_sym or symbol.upper(),
                "setup": setup,
                "tier": TIER_MAP.get(setup, "Standard"),
                "side": side,
                "entry": round(entry_price, 4),
                "sl": sl,
                "tp": tp,
                "rr": rr,
                "status": status,
            })

    return parsed


def import_trades_to_db(
    trades: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Insert parsed historical trades into SQLite without duplicating existing rows."""
    init_db(db_path)
    inserted = 0
    duplicates = 0
    inserted_by_setup: Dict[str, int] = {}

    with get_db(db_path) as conn:
        for t in trades:
            exists = conn.execute(
                """
                SELECT 1 FROM trades
                WHERE timestamp = ?
                  AND symbol = ?
                  AND setup = ?
                  AND side = ?
                  AND ABS(entry - ?) < 1e-4
                LIMIT 1
                """,
                (t["timestamp"], t["symbol"], t["setup"], t["side"], t["entry"]),
            ).fetchone()

            if exists:
                duplicates += 1
                continue

            if not dry_run:
                conn.execute(
                    """
                    INSERT INTO trades (timestamp, symbol, setup, tier, side, entry, sl, tp, rr, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t["timestamp"],
                        t["symbol"],
                        t["setup"],
                        t["tier"],
                        t["side"],
                        t["entry"],
                        t["sl"],
                        t["tp"],
                        t["rr"],
                        t["status"],
                    ),
                )
            inserted += 1
            inserted_by_setup[t["setup"]] = inserted_by_setup.get(t["setup"], 0) + 1

        setup_rows = conn.execute("SELECT DISTINCT setup FROM trades ORDER BY setup").fetchall()
        win_rates = [get_setup_win_rates(conn, r["setup"]) for r in setup_rows]
        session_stats = get_session_stats(conn)

    return {
        "parsed_count": len(trades),
        "inserted_count": inserted,
        "duplicate_count": duplicates,
        "inserted_by_setup": inserted_by_setup,
        "win_rates": win_rates,
        "session_stats": session_stats,
        "dry_run": dry_run,
    }


def print_summary_table(summary: Dict[str, Any]) -> None:
    print(f"\nParsed Trades: {summary['parsed_count']} | Inserted: {summary['inserted_count']} | Skipped Duplicates: {summary['duplicate_count']}")
    if summary.get("dry_run"):
        print("(DRY RUN — no rows were written to SQLite)")

    wrs = summary.get("win_rates", [])
    if not wrs:
        print("No closed trades currently in database.")
        return

    # Table 1: Win Rate & R-Multiple by Model & Setup
    print("\n=== TABLE 1: Performance by Model & Setup ===")
    print(f"{'Model':<18} {'Setup Tag':<28} {'Imp':>4} {'All-Time WR':>14} {'Last 90d WR':>14} {'Avg R:R':>8} {'Net R':>8}")
    print("-" * 100)
    for wr in wrs:
        setup = wr["setup"]
        model = wr.get("model", "Other")
        imp = summary["inserted_by_setup"].get(setup, 0)
        at = wr["all_time"]
        d90 = wr["last_90d"]
        at_str = f"{at['win_rate_pct']:.1f}% ({at['total']})" if at["total"] > 0 else "N/A (0)"
        d90_str = f"{d90['win_rate_pct']:.1f}% ({d90['total']})" if d90["total"] > 0 else "N/A (0)"
        print(
            f"{model:<18} {setup:<28} {imp:>4} {at_str:>14} {d90_str:>14} "
            f"{wr.get('avg_rr', 0.0):>7.2f}x {wr.get('net_r', 0.0):>+7.2f}R"
        )

    # Table 2: Win Rate & Trade Count by ICT Session (IST)
    sessions = summary.get("session_stats", [])
    if sessions:
        print("\n=== TABLE 2: Session Productivity (IST / Asia/Kolkata) ===")
        print(f"{'Session':<24} {'Trades':>7} {'Wins':>6} {'Losses':>7} {'Win Rate':>10} {'Net R':>9} {'Prime 12-3 PM IST':>19}")
        print("-" * 90)
        for s in sessions:
            wr_str = f"{s['win_rate_pct']:.1f}%" if s["total"] > 0 else "N/A"
            prime_str = f"{s['prime_trades']} trades ★" if s["prime_trades"] > 0 else "0"
            print(
                f"{s['session']:<24} {s['total']:>7} {s['wins']:>6} {s['losses']:>7} "
                f"{wr_str:>10} {s['net_r']:>+8.2f}R {prime_str:>19}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Import TradingView Strategy Tester CSV into xauusd_trades.db")
    parser.add_argument("--csv", required=True, help="Path to TradingView List of Trades CSV file.")
    parser.add_argument("--symbol", default="XAUUSD", help="Default symbol if not present in CSV.")
    parser.add_argument("--tz", default="UTC", help="Timezone of naive CSV timestamps (default: UTC).")
    parser.add_argument("--default-rr", type=float, default=3.0, help="Fallback R:R if SL/TP columns are absent.")
    parser.add_argument("--dry-run", action="store_true", help="Parse and preview counts without writing to DB.")
    args = parser.parse_args()

    trades = parse_tradingview_csv(
        csv_path=Path(args.csv),
        symbol=args.symbol,
        source_tz=args.tz,
        default_rr=args.default_rr,
    )
    summary = import_trades_to_db(trades, db_path=DB_PATH, dry_run=args.dry_run)
    print_summary_table(summary)


if __name__ == "__main__":
    main()
