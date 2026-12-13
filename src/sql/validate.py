"""Deterministic SQL validation used by the self-correction loop (module M5).

Checks, in order: extraction -> parse (SQLGlot) -> single statement -> SELECT-only ->
schema resolution (tables/columns exist; via SQLite EXPLAIN on a read-only connection).
Each failure yields a targeted, human-readable feedback message for the repair prompt.
"""
from __future__ import annotations

import difflib
import re
import sqlite3
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from src.schema.catalog import Catalog


@dataclass
class Validation:
    ok: bool
    stage: str            # ok | empty | parse | multi | not_select | schema
    message: str = ""


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    """Pull a single SQL statement out of free-form model output."""
    if not text:
        return ""
    m = _FENCE.search(text)
    s = m.group(1) if m else text
    s = s.strip()
    # drop a leading "SQL:" label and anything before the first SELECT/WITH
    m2 = re.search(r"\b(SELECT|WITH)\b", s, re.I)
    if m2:
        s = s[m2.start():]
    # cut at the first blank line followed by prose, or at a second statement
    s = s.split(";")[0]
    s = re.split(r"\n\s*\n(?=[A-Za-z])", s)[0]
    return s.strip()


def _suggest(name: str, options: list[str]) -> str:
    m = difflib.get_close_matches(name, options, n=2, cutoff=0.6)
    return f" Did you mean {' or '.join(m)}?" if m else ""


def validate(sql: str, cat: Catalog) -> Validation:
    if not sql.strip():
        return Validation(False, "empty", "No SQL query was produced. Return one SQLite SELECT statement.")
    try:
        stmts = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        return Validation(False, "parse", f"Syntax error: {str(e).splitlines()[0][:200]}")
    if len(stmts) != 1:
        return Validation(False, "multi", "Return exactly one SQL statement.")
    tree = stmts[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.With)) and tree.find(exp.Select) is None:
        return Validation(False, "not_select", "Only read-only SELECT queries are allowed.")
    for bad in (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter):
        if tree.find(bad) is not None:
            return Validation(False, "not_select", "Only read-only SELECT queries are allowed.")
    # schema resolution with SQLite itself (exact dialect semantics)
    con = sqlite3.connect(f"file:{cat.db_path.as_posix()}?mode=ro", uri=True)
    try:
        con.execute("EXPLAIN " + sql)
    except sqlite3.Error as e:
        msg = str(e)
        hint = ""
        m = re.search(r"no such table: (\w+)", msg)
        if m:
            hint = _suggest(m.group(1), list(cat.tables))
        m = re.search(r"no such column: ([\w.]+)", msg)
        if m:
            col = m.group(1).split(".")[-1]
            owners = [f"{t.name}.{c.name}" for t in cat.tables.values() for c in t.columns if c.name == col]
            if owners:
                hint = f" Column {col} exists in: {', '.join(owners[:4])} (check the table alias/join)."
            else:
                hint = _suggest(col, sorted({c.name for c in cat.all_columns()}))
        return Validation(False, "schema", f"SQLite error: {msg}.{hint}")
    finally:
        con.close()
    return Validation(True, "ok")
