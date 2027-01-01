"""
Standalone read-only CLI summary for `shadow_continuation_obs` in `xauusd_trades.db`.

Usage:
    python check_shadow_stats.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import db_manager

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR / "xauusd_trades.db"

PROMOTE_MIN_RESOLVED = 30
PROMOTE_MIN_WIN_RATE = 60.0


def _verdict(resolved: int, win_rate: float) -> str:
    if resolved >= PROMOTE_MIN_RESOLVED and win_rate >= PROMOTE_MIN_WIN_RATE:
        return "PROMOTE"
    return "KEEP SHADOWING"


def _query_section(conn: Any, last_90_days: bool) -> List[Dict[str, object]]:
    where_clause = "WHERE datetime(formed_at) >= datetime('now', '-90 days')" if last_90_days else ""
    sql = f"""
        SELECT
            symbol,
            COUNT(*) AS total,
            SUM(CASE WHEN status IN ('PENDING', 'ACTIVE') THEN 1 ELSE 0 END) AS pend_act,
            SUM(CASE WHEN status IN ('WIN', 'LOSS') THEN 1 ELSE 0 END) AS resolved,
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses
        FROM shadow_continuation_obs
        {where_clause}
        GROUP BY symbol
        ORDER BY symbol ASC
    """
    rows: List[Dict[str, object]] = []
    for r in conn.execute(sql).fetchall():
        wins = int(r["wins"] or 0)
        losses = int(r["losses"] or 0)
        resolved = int(r["resolved"] or 0)
        win_rate = (wins / resolved * 100.0) if resolved > 0 else 0.0
        net_r = (wins * 3) - losses
        rows.append(
            {
                "symbol": str(r["symbol"]),
                "total": int(r["total"] or 0),
                "pend_act": int(r["pend_act"] or 0),
                "resolved": resolved,
                "wins": wins,
                "losses": losses,
                "win_rate": win_rate,
                "net_r": net_r,
                "verdict": _verdict(resolved, win_rate),
            }
        )
    return rows


def _format_table(title: str, rows: List[Dict[str, object]]) -> str:
    headers = (
        "Symbol",
        "Total",
        "Pend/Act",
        "Resolved",
        "Wins",
        "Losses",
        "Win Rate %",
        "Net R (3:1)",
        "Verdict",
    )
    widths = (10, 6, 8, 8, 5, 6, 10, 11, 14)

    def fmt_row(vals: Tuple[object, ...]) -> str:
        return (
            f"{str(vals[0]):<{widths[0]}} "
            f"{str(vals[1]):>{widths[1]}} "
            f"{str(vals[2]):>{widths[2]}} "
            f"{str(vals[3]):>{widths[3]}} "
            f"{str(vals[4]):>{widths[4]}} "
            f"{str(vals[5]):>{widths[5]}} "
            f"{str(vals[6]):>{widths[6]}} "
            f"{str(vals[7]):>{widths[7]}}  "
            f"{str(vals[8]):<{widths[8]}}"
        )

    sep = "-" * len(fmt_row(headers))
    lines = [f"\n=== {title} ===", fmt_row(headers), sep]

    if not rows:
        lines.append("(No shadow 1H continuation OB records found)")
        return "\n".join(lines)

    tot_all = tot_pa = tot_res = tot_w = tot_l = 0
    for r in rows:
        tot_all += int(r["total"])
        tot_pa += int(r["pend_act"])
        tot_res += int(r["resolved"])
        tot_w += int(r["wins"])
        tot_l += int(r["losses"])
        wr_str = f"{float(r['win_rate']):.1f}%" if int(r["resolved"]) > 0 else "N/A"
        net_r_val = int(r["net_r"])
        net_r_str = f"{net_r_val:+d}R"
        lines.append(
            fmt_row(
                (
                    r["symbol"],
                    r["total"],
                    r["pend_act"],
                    r["resolved"],
                    r["wins"],
                    r["losses"],
                    wr_str,
                    net_r_str,
                    r["verdict"],
                )
            )
        )

    if len(rows) > 1:
        tot_wr = (tot_w / tot_res * 100.0) if tot_res > 0 else 0.0
        tot_wr_str = f"{tot_wr:.1f}%" if tot_res > 0 else "N/A"
        tot_net_r = (tot_w * 3) - tot_l
        lines.append(sep)
        lines.append(
            fmt_row(
                (
                    "OVERALL",
                    tot_all,
                    tot_pa,
                    tot_res,
                    tot_w,
                    tot_l,
                    tot_wr_str,
                    f"{tot_net_r:+d}R",
                    _verdict(tot_res, tot_wr),
                )
            )
        )

    return "\n".join(lines)


def _query_trades_by_state(conn: Any, last_90_days: bool) -> List[Dict[str, object]]:
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
    has_state = "setup_state" in cols
    state_expr = "COALESCE(NULLIF(TRIM(setup_state), ''), 'LEGACY_UNCLASSIFIED')" if has_state else "'LEGACY_UNCLASSIFIED'"
    where_clause = (
        "WHERE status IN ('WIN', 'LOSS') AND datetime(timestamp) >= datetime('now', '-90 days')"
        if last_90_days
        else "WHERE status IN ('WIN', 'LOSS')"
    )
    sql = f"""
        SELECT
            {state_expr} AS state_key,
            COUNT(*) AS resolved,
            SUM(CASE WHEN status = 'WIN' THEN 1 ELSE 0 END) AS wins,
            SUM(CASE WHEN status = 'LOSS' THEN 1 ELSE 0 END) AS losses,
            AVG(rr) AS avg_rr,
            SUM(CASE WHEN status = 'WIN' THEN rr WHEN status = 'LOSS' THEN -1.0 ELSE 0.0 END) AS net_r
        FROM trades
        {where_clause}
        GROUP BY {state_expr}
        ORDER BY
            CASE {state_expr}
                WHEN 'STATE_A_HTF_ACH' THEN 1
                WHEN 'STATE_B_NO_ACH_MSS' THEN 2
                WHEN 'STATE_C_PYRAMID' THEN 3
                ELSE 4
            END
    """
    out: List[Dict[str, object]] = []
    for r in conn.execute(sql).fetchall():
        resolved = int(r["resolved"] or 0)
        wins = int(r["wins"] or 0)
        losses = int(r["losses"] or 0)
        wr = (wins / resolved * 100.0) if resolved > 0 else 0.0
        out.append({
            "state": str(r["state_key"]),
            "resolved": resolved,
            "wins": wins,
            "losses": losses,
            "win_rate": wr,
            "avg_rr": float(r["avg_rr"] or 0.0),
            "net_r": float(r["net_r"] or 0.0),
        })
    return out


def _format_state_table(title: str, rows: List[Dict[str, object]]) -> str:
    headers = ("Setup State", "Resolved", "Wins", "Losses", "Win Rate %", "Avg R:R", "Net R")
    widths = (22, 8, 5, 6, 10, 8, 9)

    def fmt_row(vals: Tuple[object, ...]) -> str:
        return (
            f"{str(vals[0]):<{widths[0]}} "
            f"{str(vals[1]):>{widths[1]}} "
            f"{str(vals[2]):>{widths[2]}} "
            f"{str(vals[3]):>{widths[3]}} "
            f"{str(vals[4]):>{widths[4]}} "
            f"{str(vals[5]):>{widths[5]}} "
            f"{str(vals[6]):>{widths[6]}}"
        )

    sep = "-" * len(fmt_row(headers))
    lines = [f"\n=== {title} ===", fmt_row(headers), sep]
    if not rows:
        lines.append("(No resolved trades)")
        return "\n".join(lines)
    for r in rows:
        wr_str = f"{float(r['win_rate']):.1f}%" if int(r["resolved"]) > 0 else "N/A"
        lines.append(
            fmt_row((
                r["state"],
                r["resolved"],
                r["wins"],
                r["losses"],
                wr_str,
                f"{float(r['avg_rr']):.2f}:1",
                f"{float(r['net_r']):+.2f}R",
            ))
        )
    return "\n".join(lines)


def main(db_path: Optional[Path] = None) -> int:
    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    use_pg = db_manager.is_postgres(target)
    if not use_pg and not target.exists():
        print(f"Database not found: {target}")
        return 1

    db_label = "PostgreSQL (DATABASE_URL)" if use_pg else str(target)

    # Open strictly read-only so this script can never alter the database
    with db_manager.get_db(target, readonly=True) as conn:
        tables = {
            r["name"]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        has_shadow = "shadow_continuation_obs" in tables
        has_trades = "trades" in tables

        if has_shadow:
            rows_90d = _query_section(conn, last_90_days=True)
            rows_all = _query_section(conn, last_90_days=False)
            print(f"Shadow 1H Continuation OB Stats | DB: {db_label}")
            print(_format_table("Last 90 Days", rows_90d))
            print(_format_table("All-Time", rows_all))
        else:
            print("Table 'shadow_continuation_obs' does not exist yet in:", db_label)

        if has_trades:
            state_90d = _query_trades_by_state(conn, last_90_days=True)
            state_all = _query_trades_by_state(conn, last_90_days=False)
            print(f"\nLive/Historical Trades by Setup State | DB: {db_label}")
            print(_format_state_table("Last 90 Days (by setup_state)", state_90d))
            print(_format_state_table("All-Time (by setup_state)", state_all))

    print()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Read-only stats summary for shadow_continuation_obs in xauusd_trades.db"
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Optional override path to SQLite database.",
    )
    args = parser.parse_args()
    raise SystemExit(main(args.db_path))
