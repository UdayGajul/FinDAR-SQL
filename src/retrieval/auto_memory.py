"""Module M1-auto: the knowledge memory built automatically from the database itself (gap G-e).

The hand-written memory (configs/finch_memory.yaml) maps a business word ("weekly statement") to a column and
its stored code ('POPLATEK TYDNE'). Writing it takes a person who reads the documentation. This module builds
the same kind of entries with no human writing and no LLM call, from two sources only:

  1. the database: column names, types, foreign keys and the distinct values of categorical columns;
  2. the documentation shipped with the database (configs/finch_dictionary.yaml, BIRD's description files),
     where it exists ("POPLATEK TYDNE = weekly issuance").

Entry kinds (same format as the hand-written YAML, so M0, M2 and the prompt use them unchanged):
  * code entries    - a categorical column: trigger words from the documented meanings of its codes, from its
                      values and from its name; rule = "table.col: 'CODE' = meaning, ..." (or its exact values);
  * meaning entries - a column whose documented meaning is not visible in its name (district.a11 = "average
                      salary"): trigger words from the meaning; rule = "table.col is <meaning>";
  * format entries  - a date or month column stored as text ('YYYYMM', 'YYYY-MM-DD'): rule says how to take the
                      year and month; it is *scoped*: added to the prompt only when its table was retrieved.
A trigger word is kept only if it is specific: it must point to at most ``MAX_COLS`` columns in at most
``MAX_TABLES`` tables of the database, and it must not be the name of a table or of another column (those are
already found by schema retrieval, M2). Free-text columns (addresses, phone numbers, e-mails, sentences) get no
entry.

The three database-independent SQL idioms of the hand-written file (percentage, year filter, average) are kept
as they are: they are SQL knowledge, not knowledge about a database.

Staleness (DKASQL's open problem): every built memory stores a fingerprint of the database (schema, file size
and modification time in ns) and of its documentation; when either changes, the memory is rebuilt on next use.

Automatic entries are marked ``source: auto``: schema retrieval (M2) uses them as soft evidence (RRF weight
``retrieval.auto_memory_weight``, like the value hints of M3) and, unlike hand-written entries, never forces
their tables into the prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import yaml

from src.schema.catalog import is_text, load_catalog, qid
from src.utils import ROOT, resolve

BUILDER_VERSION = "1.0"
CACHE_DIR = ROOT / "data" / "finch" / "auto_memory"
MAX_COLS = 3          # a trigger word may point to at most this many columns ...
MAX_TABLES = 2        # ... in at most this many tables
MAX_CODES = 15        # categorical columns with more distinct values get no value triggers
MIN_WORD = 3

_STOP = set("""a an the of in on for to by with and or is are was were be been being what which who whom whose how
many much list show give find all each every that this those these there their its it from at as than more less most
least number numbers total count name names id ids do does did have has had not any per only also into out over under
other others same such so if then else when where while after before between both either neither nor yes no
value values code codes type types kind kinds date dates time year years month months day days text description
details detail info information data record records entry entries field fields column columns table tables row rows
first last new old based used use using given given whose one two three get set include includes including within
amount percent percentage ratio rate average mean sum minimum maximum can far yyyy hh mm ss whether""".split())

_DATE = [  # (regex on stored text, rule template)
    (re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$"),
     "{c} is a date stored as text 'YYYY-MM-DD': year = STRFTIME('%Y', {c}), month = STRFTIME('%m', {c}); compare whole dates as text 'YYYY-MM-DD'"),
    (re.compile(r"^\d{6}$"), "{c} is a month stored as text 'YYYYMM': year = SUBSTR({c}, 1, 4), month = SUBSTR({c}, 5, 2)"),
    (re.compile(r"^\d{8}$"), "{c} is a date stored as text 'YYYYMMDD': year = SUBSTR({c}, 1, 4), month = SUBSTR({c}, 5, 2)"),
    (re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$"), "{c} is a time of day stored as text 'HH:MM:SS'"),
]


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[A-Za-z][A-Za-z]+(?:-[A-Za-z]+)*", text or ""):  # "old-age" stays one word
        lw = w.lower()
        if len(lw) >= MIN_WORD and lw not in _STOP:
            out.append(lw)
    return out


def _name_words(ident: str) -> list[str]:
    from src.retrieval.schema_retriever import _expand_ident

    return _words(_expand_ident(ident))


def _gloss_pairs(desc: str) -> list[tuple[str, str]]:
    """'freq: POPLATEK MESICNE = monthly issuance, POPLATEK TYDNE = weekly' -> [(code, meaning), ...]."""
    if "=" not in (desc or ""):
        return []
    body = desc
    head, sep, rest = desc.partition(":")
    if sep and "=" not in head:
        body = rest
    parts = body.split(";") if ";" in body else body.split(",")
    out = []
    for p in parts:
        if "=" in p:
            code, _, meaning = p.partition("=")
            code, meaning = code.strip().strip("'\""), meaning.strip()
            if code and meaning and len(code) <= 40:
                out.append((code, meaning))
    return out


def _word_pattern(w: str) -> str:
    return r"\b" + re.escape(w) + (r"(s|es|ed|ing)?\b" if len(w) >= 4 else r"\b")


def fingerprint(db_path: str | Path) -> str:
    db_path = Path(resolve(db_path))
    st = db_path.stat()
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        schema = "\n".join(r[0] or "" for r in con.execute("SELECT sql FROM sqlite_master ORDER BY name"))
    finally:
        con.close()
    dic = ROOT / "configs" / "finch_dictionary.yaml"
    dtext = ""
    if dic.exists():
        dtext = json.dumps((yaml.safe_load(dic.read_text(encoding="utf-8")) or {}).get(db_path.stem, {}), sort_keys=True)
    h = hashlib.sha256(f"{BUILDER_VERSION}|{st.st_size}|{st.st_mtime_ns}|{schema}|{dtext}".encode("utf-8"))
    return h.hexdigest()[:16]


def _date_rule(con, table: str, col: str) -> str | None:
    vals = [r[0] for r in con.execute(f"SELECT {qid(col)} FROM {qid(table)} WHERE {qid(col)} IS NOT NULL LIMIT 50")]
    vals = [str(v) for v in vals if isinstance(v, (str, int))]
    if len(vals) < 3:
        return None
    for rx, tpl in _DATE:
        if all(rx.match(v) for v in vals):
            return tpl.format(c=f"{table}.{col}")
    return None


def build(db_path: str | Path) -> dict:
    """Build the memory of one database. Returns {'version', 'db', 'fingerprint', 'built_s', 'entries'}."""
    t0 = time.perf_counter()
    db_path = Path(resolve(db_path))
    db = db_path.stem
    cat = load_catalog.__wrapped__(str(db_path), 6)   # always read the database as it is now (no cache)
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    cand: list[dict] = []          # candidate entries before the specificity filter
    try:
        for t in cat.tables.values():
            for c in t.columns:
                if c.pk or c.fk:
                    continue
                col = f"{t.name}.{c.name}"
                name_w = set(_name_words(c.name))
                gloss = _gloss_pairs(c.desc)
                n = max(1, len(c.samples))
                freetext = bool(c.samples) and (sum(bool(re.search(r"\d|@", v)) for v in c.samples) > n / 2
                                                or sum(len(v.split()) for v in c.samples) / n > 3)
                if c.categorical and c.samples and not freetext:
                    words: set[str] = set()
                    if gloss:
                        for code, meaning in gloss:
                            words |= set(_words(meaning))
                        rule = f"{col}: " + ", ".join(f"'{code}' = {meaning}" for code, meaning in gloss)
                    else:
                        rule = f"{col} holds values such as " + ", ".join(f"'{v}'" for v in c.samples[:8]) + \
                            "; compare with the exact stored strings"
                    if len(c.samples) <= MAX_CODES:
                        for v in c.samples:
                            if re.fullmatch(r"[A-Za-z][A-Za-z .&'-]{2,24}", v) and v.lower() not in _STOP:
                                words.add(v.lower())
                    words |= name_w
                    if c.desc and not gloss:
                        words |= set(_words(c.desc))
                    cand.append({"id": f"auto_{t.name}_{c.name}", "kind": "codes", "tables": [t.name], "columns": [col],
                                 "rule": rule, "words": words})
                elif c.desc:
                    new = set(_words(c.desc)) - name_w
                    if new:
                        cand.append({"id": f"auto_{t.name}_{c.name}", "kind": "meaning", "tables": [t.name], "columns": [col],
                                     "rule": f"{col} is {c.desc}", "words": new})
                if is_text(c.type) or "date" in c.name.lower() or "time" in c.name.lower():
                    r = _date_rule(con, t.name, c.name)
                    if r:
                        cand.append({"id": f"auto_fmt_{t.name}_{c.name}", "kind": "format", "tables": [t.name],
                                     "columns": [col], "rule": r, "words": set(), "scoped": True})
    finally:
        con.close()
    # specificity filter: a word that names a table or another column, or that points to many columns / tables,
    # is not a trigger
    def stem(w: str) -> str:
        return w[:-1] if w.endswith("s") and len(w) > 4 else w
    tnames = {stem(w) for tn in cat.tables for w in _name_words(tn)}
    cnames: dict[str, set[str]] = {}
    for t in cat.tables.values():
        for c in t.columns:
            for w in _name_words(c.name):
                cnames.setdefault(stem(w), set()).add(f"{t.name}.{c.name}")
    for e in cand:
        e["words"] = {w for w in e["words"] if stem(w) not in tnames and not (cnames.get(stem(w), set()) - set(e["columns"]))}
    where: dict[str, set[tuple[str, str]]] = {}
    for e in cand:
        for w in e["words"]:
            where.setdefault(w, set()).add((e["tables"][0], e["columns"][0]))
    ok = {w for w, cols in where.items() if len(cols) <= MAX_COLS and len({t for t, _ in cols}) <= MAX_TABLES}
    entries = []
    for e in cand:
        if e["kind"] == "format":
            pats = [r"\b(19|20)\d\d\b", r"\b(year|month|monthly|yearly|annual|date|day|when|since|before|after|between|during)\b",
                    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b"]
        else:
            ws = sorted(w for w in e["words"] if w in ok)
            if not ws:
                continue
            pats = [_word_pattern(w) for w in ws]
        out = {"id": e["id"], "db": db, "patterns": pats, "tables": e["tables"], "columns": e["columns"], "rule": e["rule"],
               "source": "auto"}
        if e.get("scoped"):
            out["scoped"] = True
        entries.append(out)
    return {"version": BUILDER_VERSION, "db": db, "fingerprint": fingerprint(db_path),
            "built_s": round(time.perf_counter() - t0, 3), "entries": entries}


def generic_entries() -> list[dict]:
    """Database-independent SQL idioms of the hand-written file (entries without `db`)."""
    data = yaml.safe_load((ROOT / "configs" / "finch_memory.yaml").read_text(encoding="utf-8"))
    return [e for e in data["entries"] if not e.get("db")]


def load_or_build(db_path: str | Path, cache_dir: Path | None = None) -> tuple[dict, bool]:
    """The cached memory if its fingerprint still matches the database, else a fresh build. Returns (memory, rebuilt)."""
    db_path = Path(resolve(db_path))
    cache_dir = cache_dir or CACHE_DIR
    p = cache_dir / f"{db_path.stem}.yaml"
    fp = fingerprint(db_path)
    if p.exists():
        m = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if m.get("fingerprint") == fp:
            return m, False
    m = build(db_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    p.write_text("# built automatically by src/retrieval/auto_memory.py -- do not edit; rebuilt when the database changes\n"
                 + yaml.safe_dump(m, sort_keys=False, allow_unicode=True, width=200), encoding="utf-8")
    return m, True


@lru_cache(maxsize=64)
def _cached(db_path: str, fp: str) -> list[dict]:
    m, _ = load_or_build(db_path)
    return m["entries"]


def auto_entries(db_path: str | Path) -> list[dict]:
    """Generic SQL idioms + this database's automatic entries (rebuilt if the database changed)."""
    db_path = str(resolve(db_path))
    return generic_entries() + _cached(db_path, fingerprint(db_path))
