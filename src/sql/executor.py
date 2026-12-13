"""Read-only, SELECT-only SQLite execution with row and time limits."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
try:  # recursive CTEs
    _ALLOWED.add(sqlite3.SQLITE_RECURSIVE)
except AttributeError:  # pragma: no cover
    pass


@dataclass
class ExecResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    truncated: bool = False
    elapsed_ms: float = 0.0


class Executor:
    def __init__(self, db_path: str | Path, max_rows: int = 200, timeout_ms: int = 8000):
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self.timeout_ms = timeout_ms

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False)
        con.execute("PRAGMA query_only = ON")

        def auth(action, *_):
            return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY

        con.set_authorizer(auth)
        return con

    def run(self, sql: str, max_rows: int | None = None) -> ExecResult:
        limit = max_rows or self.max_rows
        t0 = time.perf_counter()
        deadline = t0 + self.timeout_ms / 1000
        con = self._connect()
        con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 20000)
        try:
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchmany(limit + 1)
            truncated = len(rows) > limit
            return ExecResult(True, cols, rows[:limit], None, truncated, (time.perf_counter() - t0) * 1000)
        except sqlite3.OperationalError as e:
            msg = str(e)
            if "interrupted" in msg:
                msg = f"query timed out after {self.timeout_ms} ms"
            return ExecResult(False, error=msg, elapsed_ms=(time.perf_counter() - t0) * 1000)
        except (sqlite3.Error, ValueError) as e:
            return ExecResult(False, error=str(e), elapsed_ms=(time.perf_counter() - t0) * 1000)
        finally:
            con.close()

    def run_all(self, sql: str) -> ExecResult:
        """Full result (for gold-vs-pred comparison)."""
        return self.run(sql, max_rows=1_000_000)
