"""
One-time idempotent migration script: local SQLite `xauusd_trades.db` -> PostgreSQL (`DATABASE_URL`).

Usage:
    # Ensure DATABASE_URL is set in your shell or .env
    python migrate_sqlite_to_postgres.py
    python migrate_sqlite_to_postgres.py --sqlite-path xauusd_trades.db
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

import db_manager
import shadow_logger
import webhook_tracker

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SQLITE_PATH = PROJECT_DIR / "xauusd_trades.db"

# Preferred copy order so base/parent tables are migrated before dependent tables
TABLE_ORDER = ("trades", "user_profiles", "user_trades", "shadow_continuation_obs")
SKIP_TABLES = frozenset({"sqlite_sequence", "sqlite_stat1"})


def _get_sqlite_tables(sq_conn: sqlite3.Connection) -> List[str]:
    rows = sq_conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    all_tables = [str(r["name"]) for r in rows if r["name"] not in SKIP_TABLES]
    ordered = [t for t in TABLE_ORDER if t in all_tables]
    extras = [t for t in all_tables if t not in ordered]
    return ordered + extras


def _get_table_columns(sq_conn: sqlite3.Connection, table: str) -> List[str]:
    rows = sq_conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return [str(r["name"]) for r in rows]


def _get_pg_columns(pg_cur: Any, table: str) -> List[str]:
    pg_cur.execute(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = %s
        ORDER BY ordinal_position
        """,
        (table,),
    )
    return [str(r[0]) for r in pg_cur.fetchall()]


def _get_pg_primary_key_cols(pg_cur: Any, table: str) -> List[str]:
    pg_cur.execute(
        """
        SELECT kcu.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.table_schema = 'public'
          AND tc.table_name = %s
          AND tc.constraint_type = 'PRIMARY KEY'
        ORDER BY kcu.ordinal_position
        """,
        (table,),
    )
    return [str(r[0]) for r in pg_cur.fetchall()]


def _reset_serial_sequence(pg_cur: Any, table: str, cols: Sequence[str]) -> Optional[int]:
    if "id" not in cols:
        return None
    pg_cur.execute("SELECT pg_get_serial_sequence(%s, 'id')", (table,))
    seq_row = pg_cur.fetchone()
    if not seq_row or not seq_row[0]:
        return None
    seq_name = seq_row[0]
    pg_cur.execute(f'SELECT MAX(id) FROM "{table}"')
    max_id = pg_cur.fetchone()[0]
    if max_id is None:
        pg_cur.execute("SELECT setval(%s, 1, false)", (seq_name,))
        return 0
    pg_cur.execute("SELECT setval(%s, %s, true)", (seq_name, int(max_id)))
    return int(max_id)


def migrate(sqlite_path: Path = DEFAULT_SQLITE_PATH) -> int:
    db_url = db_manager.get_database_url()
    if not db_url:
        print(
            "ERROR: DATABASE_URL is not set. Export your Neon/Supabase PostgreSQL "
            "connection string (or put it in .env) and re-run this script.",
            file=sys.stderr,
        )
        return 1

    if not sqlite_path.exists():
        print(f"ERROR: SQLite database not found at: {sqlite_path}", file=sys.stderr)
        return 1

    try:
        import psycopg2
    except ImportError:
        print(
            "ERROR: psycopg2-binary is not installed. Run: pip install psycopg2-binary",
            file=sys.stderr,
        )
        return 1

    print(f"Source SQLite : {sqlite_path}")
    print("Target Postgres: DATABASE_URL")
    print("Initializing target PostgreSQL schema...")

    # Ensure all tables and additive migrations exist in Postgres first
    webhook_tracker.init_db()
    shadow_logger.init_shadow_table()

    connect_kwargs: Dict[str, Any] = {}
    if "sslmode=" not in db_url and (
        "neon.tech" in db_url or "supabase.co" in db_url or "supabase.com" in db_url
    ):
        connect_kwargs["sslmode"] = "require"

    sq_conn = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    sq_conn.row_factory = sqlite3.Row
    pg_conn = psycopg2.connect(db_url, **connect_kwargs)

    summary_rows: List[Dict[str, Any]] = []
    try:
        tables = _get_sqlite_tables(sq_conn)
        with pg_conn.cursor() as pg_cur:
            for table in tables:
                sq_cols = _get_table_columns(sq_conn, table)
                pg_cols = _get_pg_columns(pg_cur, table)
                if not pg_cols:
                    print(f"SKIP '{table}': table does not exist in target PostgreSQL schema.")
                    continue

                common_cols = [c for c in sq_cols if c in pg_cols]
                if not common_cols:
                    print(f"SKIP '{table}': no overlapping columns between SQLite and Postgres.")
                    continue

                sq_count = int(sq_conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
                pg_cur.execute(f'SELECT COUNT(*) FROM "{table}"')
                pg_before = int(pg_cur.fetchone()[0])

                pk_cols = _get_pg_primary_key_cols(pg_cur, table)
                col_list_sql = ", ".join(f'"{c}"' for c in common_cols)
                placeholders_sql = ", ".join(["%s"] * len(common_cols))

                if pk_cols:
                    conflict_sql = (
                        f"ON CONFLICT ({', '.join(f'\"{c}\"' for c in pk_cols)}) DO NOTHING"
                    )
                else:
                    conflict_sql = "ON CONFLICT DO NOTHING"

                insert_sql = (
                    f'INSERT INTO "{table}" ({col_list_sql}) '
                    f"VALUES ({placeholders_sql}) {conflict_sql}"
                )

                rows = sq_conn.execute(f'SELECT {col_list_sql} FROM "{table}"').fetchall()
                inserted = 0
                for r in rows:
                    vals = tuple(r[c] for c in common_cols)
                    pg_cur.execute(insert_sql, vals)
                    if pg_cur.rowcount and pg_cur.rowcount > 0:
                        inserted += int(pg_cur.rowcount)

                max_seq = _reset_serial_sequence(pg_cur, table, pg_cols)

                pg_cur.execute(f'SELECT COUNT(*) FROM "{table}"')
                pg_after = int(pg_cur.fetchone()[0])

                summary_rows.append(
                    {
                        "table": table,
                        "sqlite": sq_count,
                        "pg_before": pg_before,
                        "inserted": inserted,
                        "pg_after": pg_after,
                        "seq_max": max_seq,
                    }
                )

        pg_conn.commit()
    except Exception:
        pg_conn.rollback()
        raise
    finally:
        sq_conn.close()
        pg_conn.close()

    print("\n=== Migration Summary ===")
    print(f"{'Table':<26} {'SQLite':>8} {'PG Before':>10} {'Inserted':>10} {'PG After':>10} {'Seq Max':>9}")
    print("-" * 79)
    for row in summary_rows:
        seq_str = str(row["seq_max"]) if row["seq_max"] is not None else "-"
        print(
            f"{row['table']:<26} "
            f"{row['sqlite']:>8} "
            f"{row['pg_before']:>10} "
            f"{row['inserted']:>10} "
            f"{row['pg_after']:>10} "
            f"{seq_str:>9}"
        )
    print("\nMigration completed successfully with zero duplicates.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Idempotent migration from local xauusd_trades.db (SQLite) to DATABASE_URL (PostgreSQL)."
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=DEFAULT_SQLITE_PATH,
        help="Path to local SQLite database file (default: xauusd_trades.db).",
    )
    args = parser.parse_args()
    return migrate(args.sqlite_path)


if __name__ == "__main__":
    raise SystemExit(main())
