"""Tests for FINCH benchmark support (no LLM server needed).

Database-dependent tests are skipped when the FINCH databases have not been downloaded
(python -m src.finch.download --eval-only).
"""
from __future__ import annotations

import sqlite3

import pytest

from src.finch import db_path
from src.finch.download import convert
from src.finch.make_splits import fix_sql
from src.llm.client import LLMResponse
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval.memory import KnowledgeMemory
from src.schema.catalog import load_catalog, qid, render_schema
from src.utils import load_config

HAVE_FIN = db_path("financial").exists()
needs_fin = pytest.mark.skipif(not HAVE_FIN, reason="FINCH databases not downloaded")


def test_fix_sql_restores_strftime_codes_only():
    s = "SELECT COUNT(*) FROM t WHERE STRFTIME('%y', d) = '1997' AND name LIKE '%y%' AND strftime('%h', x) = '10';"
    out = fix_sql(s)
    assert "STRFTIME('%Y', d)" in out and "strftime('%H', x)" in out
    assert "LIKE '%y%'" in out          # LIKE patterns are untouched
    assert not out.endswith(";")


def test_qid_quotes_only_when_needed():
    assert qid("loan") == "loan"
    assert qid("action") == "action"     # keyword, but valid bare in SQLite (FinBank uses it)
    assert qid("order") == '"order"'
    assert qid("sales orders") == '"sales orders"'


def test_memory_entries_are_scoped_by_db():
    fin = KnowledgeMemory("configs/finch_memory.yaml", db="financial")
    dc = KnowledgeMemory("configs/finch_memory.yaml", db="debit_card_specializing")
    other = KnowledgeMemory("configs/finch_memory.yaml", db="e_commerce")
    q = "How many weekly statement accounts are in east Bohemia?"
    assert {"fin_statement_frequency", "fin_region"} <= {h.id for h in fin.lookup(q)}
    assert not any(h.id.startswith("fin_") for h in dc.lookup(q))
    assert not any(h.id.startswith(("fin_", "dc_")) for h in other.lookup("What is the percentage of gold cards?"))
    assert any(h.id == "percentage" for h in other.lookup("What is the percentage of gold cards?"))


def test_convert_lowercases_and_adds_nocase(tmp_path):
    src = tmp_path / "src.sqlite"
    con = sqlite3.connect(src)
    con.executescript("""
        CREATE TABLE District (Id INTEGER PRIMARY KEY, Region TEXT);
        CREATE TABLE Client (Cid INTEGER PRIMARY KEY, DistId INTEGER REFERENCES District);
        INSERT INTO District VALUES (1, 'east Bohemia'); INSERT INTO Client VALUES (7, 1);""")
    con.commit()
    con.close()
    dst = tmp_path / "dst.sqlite"
    convert(src, dst)
    d = sqlite3.connect(dst)
    assert d.execute("SELECT COUNT(*) FROM district WHERE region = 'east bohemia'").fetchone()[0] == 1
    fk = d.execute("PRAGMA foreign_key_list(client)").fetchall()[0]
    assert (fk[2], fk[3], fk[4]) == ("district", "distid", "id")   # FK target = referenced table's PK


@needs_fin
def test_finch_catalog_uses_dictionary_and_compact_rendering():
    cat = load_catalog(str(db_path("financial")))
    assert "order" in cat.tables and cat.tables["district"].col("a11").desc == "average salary"
    txt = render_schema(cat, ["order", "district"])
    assert 'CREATE TABLE "order"' in txt and "average salary" in txt
    dc = load_catalog(str(db_path("debit_card_specializing")))
    assert "PRIMARY KEY (customerid, date)" in render_schema(dc, ["yearmonth"])


class StubLLM:
    def __init__(self, sql):
        self.sql = sql

    def chat(self, msgs, **kw):
        return LLMResponse(self.sql, 0.01, 10, 5)


@needs_fin
def test_pipeline_runs_on_finch_db_with_finch_prompt():
    cfg = apply_overrides(load_config(), {"database": str(db_path("financial"))})
    pipe = FinDARPipeline(cfg, llm=StubLLM("SELECT COUNT(*) FROM account WHERE frequency = 'poplatek tydne'"))
    tr = pipe.answer("How many accounts have weekly statements?")
    assert tr.ok and tr.rows[0][0] > 0                      # lower-case literal matches via NOCASE
    assert "account" in tr.tables
    msgs = pipe.prompt_messages("How many accounts have weekly statements?", pipe.build_context("How many accounts have weekly statements?"))
    assert "financial databases" in msgs[0]["content"]
    assert "POPLATEK TYDNE" in msgs[1]["content"]           # memory rule / dictionary reached the prompt
