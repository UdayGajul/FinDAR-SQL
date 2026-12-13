"""Schema catalog: tables, columns, descriptions, FKs and sample values from a live SQLite DB.

Descriptions come from ``src.data.schema_spec`` when the DB is FinBank, and from the
FINCH data dictionary (configs/finch_dictionary.yaml) for FINCH databases; any other
SQLite DB works from PRAGMA metadata only.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import re

try:  # FinBank (synthetic, archived in archive_finbank/): its hand-written table spec, only if restored
    from src.data.schema_spec import TABLE_BY_NAME
except ImportError:
    TABLE_BY_NAME = {}

_SIMPLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BARE_OK: dict[str, bool] = {}


def _bare_ok(name: str) -> bool:
    """Ask SQLite whether `name` works unquoted as a table and column name ("order" fails, "action" works)."""
    if name not in _BARE_OK:
        try:
            sqlite3.connect(":memory:").execute(f"CREATE TABLE {name} ({name} INT)")
            _BARE_OK[name] = True
        except sqlite3.Error:
            _BARE_OK[name] = False
    return _BARE_OK[name]


def qid(name: str) -> str:
    """SQL identifier, double-quoted only when needed (e.g. BIRD's "sales orders", "order")."""
    if _SIMPLE.fullmatch(name) and _bare_ok(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def is_text(ctype: str) -> bool:
    """SQLite text affinity: declared type contains CHAR, CLOB or TEXT (or is empty)."""
    u = (ctype or "").upper()
    return not u or any(k in u for k in ("CHAR", "CLOB", "TEXT"))


def _dictionary(db_path: Path) -> dict:
    """{'tables': {t: desc}, 'columns': {t.c: desc}} for a FINCH DB (empty for others)."""
    from src.utils import ROOT

    p = ROOT / "configs" / "finch_dictionary.yaml"
    if not p.exists() or "finch" not in db_path.as_posix():
        return {}
    import yaml

    d = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get(db_path.stem, {}) or {}
    return {"tables": d.get("tables", {}) or {}, "columns": d.get("columns", {}) or {}}


@dataclass
class ColumnInfo:
    table: str
    name: str
    type: str
    desc: str = ""
    pk: bool = False
    fk: tuple[str, str] | None = None
    samples: list[str] = field(default_factory=list)  # distinct categorical values (if few)
    categorical: bool = False

    @property
    def qname(self) -> str:
        return f"{self.table}.{self.name}"


@dataclass
class TableInfo:
    name: str
    desc: str
    domain: str
    columns: list[ColumnInfo]

    def col(self, name: str) -> ColumnInfo | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None


@dataclass
class Catalog:
    db_path: Path
    tables: dict[str, TableInfo]

    @property
    def fk_edges(self) -> list[tuple[str, str, str, str]]:
        out = []
        for t in self.tables.values():
            for c in t.columns:
                if c.fk and c.fk[0] in self.tables:
                    out.append((t.name, c.name, c.fk[0], c.fk[1]))
        return out

    def neighbors(self) -> dict[str, set[str]]:
        nb: dict[str, set[str]] = {t: set() for t in self.tables}
        for a, _, b, _ in self.fk_edges:
            nb[a].add(b)
            nb[b].add(a)
        return nb

    def all_columns(self) -> list[ColumnInfo]:
        return [c for t in self.tables.values() for c in t.columns]


def _ro(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)


@lru_cache(maxsize=48)
def load_catalog(db_path: str | Path, max_values: int = 6) -> Catalog:
    db_path = Path(db_path)
    con = _ro(db_path)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        finbank = db_path.name == "finbank.sqlite"
        dic = _dictionary(db_path)
        tables: dict[str, TableInfo] = {}
        for tn in names:
            spec = TABLE_BY_NAME.get(tn) if finbank else None
            spec_cols = {c.name: c for c in spec.cols} if spec else {}
            fks = {}
            for row in con.execute(f"PRAGMA foreign_key_list({qid(tn)})"):
                to = row[4]
                if not to:  # FK to the referenced table's primary key
                    pk = [r[1] for r in con.execute(f"PRAGMA table_info({qid(row[2])})") if r[5]]
                    to = pk[0] if pk else row[3]
                fks[row[3]] = (row[2], to)
            cols = []
            for cid, cname, ctype, _nn, _dflt, pk in con.execute(f"PRAGMA table_info({qid(tn)})"):
                sc = spec_cols.get(cname)
                desc = sc.desc if sc else str(dic.get("columns", {}).get(f"{tn}.{cname}", ""))
                ci = ColumnInfo(tn, cname, ctype or "", desc, bool(pk), fks.get(cname))
                # FinBank keeps its original rule (declared TEXT) so trained prompts stay byte-identical
                if ((ctype or "").upper() == "TEXT") if finbank else (is_text(ctype) and not pk):
                    vals = [r[0] for r in con.execute(f"SELECT DISTINCT {qid(cname)} FROM {qid(tn)} WHERE {qid(cname)} IS NOT NULL "
                                                      f"LIMIT {max_values * 4 + 1}")]
                    if 0 < len(vals) <= 30:
                        ci.categorical = True
                        ci.samples = [str(v) for v in vals]
                cols.append(ci)
            tdesc = spec.desc if spec else str(dic.get("tables", {}).get(tn, ""))
            tables[tn] = TableInfo(tn, tdesc, spec.domain if spec else "unknown", cols)
        return Catalog(db_path, tables)
    finally:
        con.close()


def _compact_samples(samples: list[str], k: int = 4, width: int = 30) -> list[str]:
    """FINCH prompts: short ASCII samples only (BULL stores long Chinese names that cost many tokens)."""
    out = []
    for v in samples:
        if not v.isascii() or not v.strip():
            continue
        out.append(v if len(v) <= width else v[:width] + "...")
        if len(out) == k:
            break
    return out


def render_schema(cat: Catalog, tables: list[str], columns: dict[str, list[str]] | None = None,
                  with_desc: bool = True, max_values: int = 6) -> str:
    """Compact CREATE-TABLE-like rendering used in prompts (same at train & inference time).

    FinBank keeps its original rendering byte-for-byte (the first model was trained on it). Other
    databases (FINCH) show a composite primary key once as a table constraint and shortened samples.
    """
    compact = cat.db_path.name != "finbank.sqlite"
    out = []
    for tn in tables:
        t = cat.tables[tn]
        keep = set(columns[tn]) if columns and columns.get(tn) else None
        n_pk = sum(c.pk for c in t.columns)
        lines = []
        for c in t.columns:
            if keep is not None and c.name not in keep and not c.pk and not c.fk:
                continue
            s = f"  {qid(c.name)} {c.type}".rstrip()
            if c.pk and not (compact and n_pk > 1):
                s += " PRIMARY KEY"
            if c.fk:
                s += f" REFERENCES {qid(c.fk[0])}({qid(c.fk[1])})"
            notes = []
            if with_desc and c.desc and c.desc.lower() not in (c.name.replace("_", " ").lower(),):
                notes.append(c.desc)
            if c.categorical and c.samples and not c.desc.count(","):
                smp = _compact_samples(c.samples) if compact else c.samples[:max_values]
                if smp:
                    notes.append("e.g. " + ", ".join(smp))
            if notes:
                s += "  -- " + "; ".join(notes)
            lines.append(s)
        if compact and n_pk > 1:
            lines.append("  PRIMARY KEY (" + ", ".join(qid(c.name) for c in t.columns if c.pk) + ")")
        head = f"CREATE TABLE {qid(tn)} (  -- {t.desc}" if with_desc and t.desc else f"CREATE TABLE {qid(tn)} ("
        out.append(head + "\n" + ",\n".join(lines) + "\n);")
    return "\n".join(out)
