"""Safely execute SQL against Spider SQLite databases and compare results."""
from __future__ import annotations

import sqlite3
import time
import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field

from src.data import db_path

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE}
BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "fts3_tokenizer", "edit"}
EVALUATOR_POLICY = "sqlite-dqs-dml-off-v1"


def require_strict_identifiers(connection: sqlite3.Connection) -> None:
    option = getattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML", None)
    if option is None or not hasattr(connection, "setconfig") or not hasattr(connection, "getconfig"):
        raise RuntimeError("SQLite must expose connection-level DQS_DML controls")
    try:
        connection.setconfig(option, False)
        disabled = connection.getconfig(option) is False
    except sqlite3.Error as exc:
        raise RuntimeError("Could not disable SQLite DQS_DML") from exc
    if not disabled:
        raise RuntimeError("SQLite DQS_DML is still enabled after configuration")


def authorize(action, arg1, arg2, database, source):
    if action in ALLOWED_ACTIONS or (
        action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in BLOCKED_FUNCTIONS
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@dataclass
class ExecResult:
    ok: bool
    rows: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    error: str | None = None


def execute_sql(db_id: str, sql: str, timeout_s: float = 2.0,
                max_rows: int = 10_000, *, database_path=None) -> ExecResult:
    """Run one read-only query with a timeout. Never raises."""
    sql = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(?:select|with)\b", sql):
        return ExecResult(ok=False, error="Only SELECT/WITH queries are allowed")

    path = db_path(db_id) if database_path is None else database_path
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
            require_strict_identifiers(conn)
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.set_authorizer(authorize)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 * 1024 * 1024)
            conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 64 * 1024)
            # Some Spider DBs contain invalid UTF-8; don't crash on it
            conn.text_factory = lambda b: b.decode(errors="replace")
            # Abort the query once the deadline passes
            deadline = time.monotonic() + timeout_s
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            cur = conn.execute(sql)
            rows = []
            result_bytes = 0
            for row in cur:
                result_bytes += 8 * len(row) + sum(len(v) for v in row if isinstance(v, (str, bytes)))
                if len(rows) >= max_rows or result_bytes > 32 * 1024 * 1024:
                    return ExecResult(ok=False, error=f"Result exceeded {max_rows} rows or 32 MiB")
                rows.append(row)
            columns = [d[0] for d in cur.description or []]
    except (sqlite3.Error, sqlite3.Warning, OverflowError, ValueError) as e:
        return ExecResult(ok=False, error=f"{type(e).__name__}: {e}")

    return ExecResult(ok=True, rows=rows, columns=columns)


def _normalize(value):
    return round(value, 6) if isinstance(value, float) else value


def results_match(pred_rows: list, gold_rows: list, order_matters: bool = False) -> bool:
    """Compare two result sets. Order only matters if the gold SQL uses ORDER BY."""
    pred = [tuple(_normalize(v) for v in row) for row in pred_rows]
    gold = [tuple(_normalize(v) for v in row) for row in gold_rows]
    if order_matters:
        return pred == gold
    return Counter(pred) == Counter(gold)  # same rows, any order, duplicates counted


if __name__ == "__main__":
    from src.data import load_split

    ex = load_split("dev")[0]
    db = ex["db_id"]
    gold = execute_sql(db, ex["gold_sql"])

    checks = {
        "gold query": ex["gold_sql"],
        "broken SQL": "SELEC count(*) FROM singer",
        "write attempt": "DROP TABLE singer",
        "sneaky 2nd statement": "SELECT 1; DROP TABLE singer",
        "infinite query": "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
                          "SELECT count(*) FROM c",
    }
    for name, sql in checks.items():
        start = time.monotonic()
        res = execute_sql(db, sql)
        ms = (time.monotonic() - start) * 1000
        status = f"rows={res.rows[:3]}" if res.ok else f"error={res.error}"
        print(f"{name:22s} ok={res.ok!s:5s} {ms:6.0f}ms  {status}")

    print("\ngold matches itself:", results_match(gold.rows, gold.rows))
