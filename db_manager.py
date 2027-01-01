"""
Dual Database Layer for ICT/SMC Futures Trading Intelligence.

- When `DATABASE_URL` is set in the environment (e.g., Neon or Supabase PostgreSQL),
  connects via PostgreSQL (`psycopg2`) and transparently translates SQLite-style
  queries (`?` placeholders, `PRAGMA table_info`, `INSERT OR IGNORE`, `AUTOINCREMENT`,
  `INTEGER PRIMARY KEY`, `REAL`, `datetime(..., '-90 days')`, `ORDER BY rowid`,
  and `cur.lastrowid`) so all existing application code runs unchanged.
- When `DATABASE_URL` is not set (or when an explicit custom SQLite path is passed
  for isolated tests), seamlessly falls back to local `xauusd_trades.db` (SQLite).
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Tuple

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR / "xauusd_trades.db"

_AUTO_ID_TABLES = ("trades", "user_trades", "shadow_continuation_obs")


def get_database_url() -> Optional[str]:
    """Return normalized PostgreSQL URL from `DATABASE_URL`, or None if unset."""
    raw = (os.getenv("DATABASE_URL") or "").strip()
    if not raw:
        return None
    # Normalize legacy Heroku/Neon `postgres://` scheme for psycopg2 compatibility
    if raw.startswith("postgres://"):
        raw = "postgresql://" + raw[len("postgres://") :]
    return raw


def _is_default_db_target(db_path: Optional[Path | str]) -> bool:
    """Return True if caller wants the default app database (not a custom temp test DB)."""
    if db_path is None:
        return True
    try:
        return Path(db_path).resolve() == DEFAULT_DB_PATH.resolve()
    except Exception:
        return str(db_path) == str(DEFAULT_DB_PATH)


def is_postgres(db_path: Optional[Path | str] = None) -> bool:
    """Return True when this connection should use PostgreSQL."""
    return bool(get_database_url()) and _is_default_db_target(db_path)


def db_backend_name(db_path: Optional[Path | str] = None) -> str:
    """Return `'postgres'` or `'sqlite'` for the target database."""
    return "postgres" if is_postgres(db_path) else "sqlite"


def _replace_qmarks_and_percents(sql: str) -> str:
    """
    Convert SQLite `?` parameter placeholders to psycopg2 `%s`, while escaping
    literal `%` characters and leaving anything inside quoted strings/identifiers alone.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False

    while i < n:
        ch = sql[i]
        if in_single:
            if ch == "%":
                out.append("%%")
            else:
                out.append(ch)
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    out.append("'")
                    i += 1
                else:
                    in_single = False
        elif in_double:
            out.append("%%" if ch == "%" else ch)
            if ch == '"':
                if i + 1 < n and sql[i + 1] == '"':
                    out.append('"')
                    i += 1
                else:
                    in_double = False
        else:
            if ch == "'":
                in_single = True
                out.append(ch)
            elif ch == '"':
                in_double = True
                out.append(ch)
            elif ch == "?":
                out.append("%s")
            elif ch == "%":
                out.append("%%")
            else:
                out.append(ch)
        i += 1

    return "".join(out)


def translate_sql_for_postgres(sql: str, has_params: bool = False) -> Tuple[str, bool]:
    """
    Translate SQLite-flavored SQL into PostgreSQL-compatible SQL.

    Returns `(translated_sql, needs_returning_id)`.
    """
    raw = sql.strip()
    if not raw:
        return sql, False

    # 1. PRAGMA table_info(table_name)
    m_pragma = re.match(
        r"^PRAGMA\s+table_info\(\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*\)\s*;?$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_pragma:
        tbl = m_pragma.group(1).lower()
        return (
            "SELECT column_name AS name FROM information_schema.columns "
            f"WHERE table_schema = 'public' AND table_name = '{tbl}' "
            "ORDER BY ordinal_position",
            False,
        )

    # 2. SELECT name FROM sqlite_master WHERE type='table'
    if re.search(r"\bsqlite_master\b", raw, flags=re.IGNORECASE):
        translated = re.sub(
            r"SELECT\s+name\s+FROM\s+sqlite_master\s+WHERE\s+type\s*=\s*'table'",
            "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = 'public'",
            raw,
            flags=re.IGNORECASE,
        )
        return translated, False

    translated = raw
    is_ddl = bool(re.match(r"^(CREATE|ALTER)\s+TABLE\b", translated, flags=re.IGNORECASE))

    # 3. DDL type and identity translations
    if is_ddl:
        translated = re.sub(
            r"\bINTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT\b",
            "SERIAL PRIMARY KEY",
            translated,
            flags=re.IGNORECASE,
        )
        translated = re.sub(
            r"\bINTEGER\s+PRIMARY\s+KEY\b",
            "SERIAL PRIMARY KEY",
            translated,
            flags=re.IGNORECASE,
        )
        # SQLite REAL is IEEE-754 8-byte float; map to DOUBLE PRECISION in Postgres
        translated = re.sub(r"\bREAL\b", "DOUBLE PRECISION", translated, flags=re.IGNORECASE)
        # Make ALTER TABLE ADD COLUMN idempotent
        if re.match(r"^ALTER\s+TABLE\b", translated, flags=re.IGNORECASE):
            translated = re.sub(
                r"\bADD\s+COLUMN\s+(?!IF\s+NOT\s+EXISTS\b)",
                "ADD COLUMN IF NOT EXISTS ",
                translated,
                flags=re.IGNORECASE,
            )

    # 4. INSERT OR IGNORE -> INSERT INTO ... ON CONFLICT DO NOTHING
    had_or_ignore = False
    if re.match(r"^INSERT\s+OR\s+IGNORE\s+INTO\b", translated, flags=re.IGNORECASE):
        had_or_ignore = True
        translated = re.sub(
            r"^INSERT\s+OR\s+IGNORE\s+INTO\b",
            "INSERT INTO",
            translated,
            flags=re.IGNORECASE,
        )
        if not re.search(r"\bON\s+CONFLICT\b", translated, flags=re.IGNORECASE):
            translated = translated.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"

    # 5. datetime(col) >= datetime('now', '-N unit')
    translated = re.sub(
        r"datetime\(\s*([A-Za-z0-9_\.]+)\s*\)\s*(>=|<=|>|<|=)\s*datetime\(\s*'now'\s*,\s*'([+-]?\d+\s+[A-Za-z]+)'\s*\)",
        lambda m: (
            f"CAST(NULLIF(TRIM({m.group(1)}), '') AS TIMESTAMPTZ) "
            f"{m.group(2)} NOW() + INTERVAL '{m.group(3)}'"
        ),
        translated,
        flags=re.IGNORECASE,
    )

    # 6. ORDER BY rowid -> ORDER BY ctid (PostgreSQL physical insertion order)
    translated = re.sub(r"\bORDER\s+BY\s+rowid\b", "ORDER BY ctid", translated, flags=re.IGNORECASE)

    # 7. Placeholders `?` -> `%s` (only when parameters are supplied or `?` appears)
    if has_params or "?" in translated:
        translated = _replace_qmarks_and_percents(translated)

    # 8. Populate `cur.lastrowid` for single-row INSERT ... VALUES into auto-id tables
    needs_returning_id = False
    if (
        not had_or_ignore
        and not re.search(r"\bRETURNING\b", translated, flags=re.IGNORECASE)
        and re.match(r"^INSERT\s+INTO\s+([A-Za-z0-9_]+)\b", translated, flags=re.IGNORECASE)
    ):
        tbl_name = re.match(
            r"^INSERT\s+INTO\s+([A-Za-z0-9_]+)\b",
            translated,
            flags=re.IGNORECASE,
        ).group(1).lower()
        if tbl_name in _AUTO_ID_TABLES and re.search(r"\bVALUES\b", translated, flags=re.IGNORECASE):
            translated = translated.rstrip().rstrip(";") + " RETURNING id"
            needs_returning_id = True

    return translated, needs_returning_id


class _PgRow(Mapping[str, Any]):
    """Row wrapper matching `sqlite3.Row` (supports both key and integer index access)."""

    def __init__(self, columns: Sequence[str], values: Sequence[Any]) -> None:
        self._columns = list(columns)
        self._values = list(values)
        self._map = dict(zip(self._columns, self._values))

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, slice)):
            return self._values[key]
        return self._map[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)

    def keys(self):
        return self._map.keys()

    def values(self):
        return self._map.values()

    def items(self):
        return self._map.items()

    def get(self, key: str, default: Any = None) -> Any:
        return self._map.get(key, default)

    def __repr__(self) -> str:
        return f"_PgRow({self._map!r})"


class _PgCursor:
    """Thin cursor wrapper around `psycopg2` cursor providing `sqlite3`-like ergonomics."""

    def __init__(self, raw_cursor: Any) -> None:
        self._cur = raw_cursor
        self.lastrowid: Optional[int] = None

    def _wrap_row(self, row: Any) -> Optional[_PgRow]:
        if row is None:
            return None
        desc = self._cur.description or []
        cols = [d[0] for d in desc]
        return _PgRow(cols, row)

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount) if self._cur.rowcount is not None else 0

    @property
    def description(self) -> Any:
        return self._cur.description

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> "_PgCursor":
        pg_sql, needs_returning_id = translate_sql_for_postgres(
            sql, has_params=params is not None and len(params) > 0
        )
        if params is None:
            self._cur.execute(pg_sql)
        else:
            self._cur.execute(pg_sql, tuple(params))

        self.lastrowid = None
        if needs_returning_id:
            ret = self._cur.fetchone()
            if ret is not None:
                self.lastrowid = int(ret[0])
        return self

    def fetchone(self) -> Optional[_PgRow]:
        return self._wrap_row(self._cur.fetchone())

    def fetchall(self) -> list[_PgRow]:
        desc = self._cur.description or []
        cols = [d[0] for d in desc]
        return [_PgRow(cols, r) for r in self._cur.fetchall()]

    def fetchmany(self, size: Optional[int] = None) -> list[_PgRow]:
        desc = self._cur.description or []
        cols = [d[0] for d in desc]
        rows = self._cur.fetchmany(size) if size is not None else self._cur.fetchmany()
        return [_PgRow(cols, r) for r in rows]

    def __iter__(self) -> Iterator[_PgRow]:
        return iter(self.fetchall())

    def close(self) -> None:
        self._cur.close()


class _PgConnection:
    """Thin connection wrapper around `psycopg2` matching `sqlite3.Connection.execute()`."""

    backend = "postgres"

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def cursor(self) -> _PgCursor:
        return _PgCursor(self._conn.cursor())

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> _PgCursor:
        cur = self.cursor()
        return cur.execute(sql, params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _open_postgres_connection(database_url: str, readonly: bool = False) -> _PgConnection:
    try:
        import psycopg2
    except ImportError as exc:
        raise RuntimeError(
            "DATABASE_URL is set, but `psycopg2-binary` is not installed. "
            "Run: pip install psycopg2-binary"
        ) from exc

    # Ensure SSL is required on Neon / Supabase if not already specified in URL
    connect_kwargs: dict[str, Any] = {}
    if "sslmode=" not in database_url and (
        "neon.tech" in database_url or "supabase.co" in database_url or "supabase.com" in database_url
    ):
        connect_kwargs["sslmode"] = "require"

    raw_conn = psycopg2.connect(database_url, **connect_kwargs)
    if readonly:
        raw_conn.set_session(readonly=True)
    return _PgConnection(raw_conn)


@contextmanager
def get_db(
    db_path: Optional[Path | str] = None,
    readonly: bool = False,
) -> Iterator[Any]:
    """
    Open a dual-backend database connection:
    - PostgreSQL (`DATABASE_URL`) when set and targeting the default DB.
    - Local SQLite (`xauusd_trades.db` or explicit `db_path`) otherwise.
    """
    if is_postgres(db_path):
        db_url = get_database_url()
        assert db_url is not None
        conn = _open_postgres_connection(db_url, readonly=readonly)
        try:
            yield conn
            if not readonly:
                conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return

    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if readonly:
        conn_sq = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    else:
        conn_sq = sqlite3.connect(str(target))
    conn_sq.row_factory = sqlite3.Row
    try:
        yield conn_sq
        if not readonly:
            conn_sq.commit()
    except Exception:
        conn_sq.rollback()
        raise
    finally:
        conn_sq.close()
