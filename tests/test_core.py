"""Unit tests for FinDAR-SQL components (no LLM server needed: the pipeline uses a stub client).

  python -m pytest -q
"""
from __future__ import annotations

import pytest

from src.evaluation.metrics import bootstrap_ci, mcnemar, retrieval_prf, score_item
from src.llm.client import LLMResponse
from src.pipeline import FinDARPipeline, apply_overrides
from src.prompting import messages, repair_messages
from src.retrieval.memory import KnowledgeMemory
from src.schema.catalog import load_catalog, render_schema
from src.sql.analysis import difficulty, has_order_by, normalize, referenced, results_match
from src.sql.executor import Executor
from src.sql.validate import extract_sql, validate
from src.utils import load_config, resolve

# Tests run on the BIRD `financial` database of FINCH (8 tables, a real Czech bank): python -m src.finch.download
CFG = load_config()
DB = str(resolve(CFG["database"]))
assert DB.endswith("financial.sqlite"), "configs/config.yaml database should be data/finch/db/financial.sqlite"


@pytest.fixture(scope="module")
def cat():
    return load_catalog(DB)


@pytest.fixture(scope="module")
def ex():
    return Executor(DB)


# ------------------------------------------------------------------ database / executor
def test_database_has_8_tables(cat):
    assert len(cat.tables) == 8
    assert "client" in cat.tables and "trans" in cat.tables and "order" in cat.tables


def test_executor_select(ex):
    r = ex.run("SELECT COUNT(*) FROM client")
    assert r.ok and r.rows[0][0] > 0


@pytest.mark.parametrize("sql", ["DELETE FROM client", "DROP TABLE client",
                                 "UPDATE client SET gender='x'", "INSERT INTO district VALUES (1)",
                                 "ATTACH DATABASE 'x.db' AS x", "PRAGMA writable_schema=1"])
def test_executor_blocks_writes(ex, sql):
    assert not ex.run(sql).ok


def test_executor_reports_errors(ex):
    r = ex.run("SELECT no_such_col FROM client")
    assert not r.ok and "no_such_col" in r.error


def test_executor_row_cap(ex):
    r = ex.run("SELECT * FROM trans", max_rows=5)
    assert r.ok and len(r.rows) == 5 and r.truncated


# ------------------------------------------------------------------ SQL analysis / validation
def test_extract_sql_from_fenced_chatter():
    t = "Sure! Here it is:\n```sql\nSELECT a FROM b;\n```\nThis returns a."
    assert extract_sql(t) == "SELECT a FROM b"


def test_extract_sql_with_cte():
    assert extract_sql("WITH x AS (SELECT 1) SELECT * FROM x").startswith("WITH")


def test_validate_ok_and_errors(cat):
    assert validate("SELECT client_id FROM client", cat).ok
    v = validate("SELECT client_id FROM clients", cat)
    assert not v.ok and v.stage == "schema" and "client" in v.message
    assert validate("DELETE FROM client", cat).stage in {"not_select", "readonly", "parse"}
    assert not validate("SELECT 1; SELECT 2", cat).ok
    assert not validate("SELEC client_id FROM client", cat).ok


def test_referenced_resolves_aliases(cat):
    t, c = referenced("SELECT c.gender, COUNT(*) FROM client c JOIN disp d ON d.client_id=c.client_id GROUP BY c.gender", cat)
    assert t == {"client", "disp"}
    assert "client.gender" in c


def test_difficulty_levels():
    assert difficulty("SELECT name FROM t") == "easy"
    hard = "SELECT a FROM t WHERE x IN (SELECT x FROM u WHERE y > (SELECT AVG(y) FROM u)) GROUP BY a HAVING COUNT(*) > 2 ORDER BY a"
    assert difficulty(hard) in {"hard", "extra"}


def test_results_match_semantics():
    assert results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], order_matters=False)
    assert not results_match([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], order_matters=True)
    assert results_match([(1.0000001,)], [(1.0,)], order_matters=False)
    assert results_match([("a", 1)], [(1, "a")], order_matters=False)  # column order inside a row ignored
    assert not results_match([(1,), (1,)], [(1,)], order_matters=False)  # multiset, not set
    assert has_order_by("SELECT a FROM t ORDER BY a") and not has_order_by("SELECT a FROM t")


def test_normalize_whitespace_case():
    assert normalize("select  A from   T") == normalize("SELECT a FROM t")


# ------------------------------------------------------------------ metrics
def test_score_item(ex):
    gold = "SELECT COUNT(*) FROM client"
    s = score_item(ex, gold, "SELECT COUNT(client_id) FROM client", {})
    assert s == {"em": 0, "valid": 1, "ex": 1}
    assert score_item(ex, gold, "", {})["ex"] == 0
    assert score_item(ex, gold, "SELECT nope FROM client", {})["valid"] == 0


def test_retrieval_prf():
    m = retrieval_prf(["a", "b", "c", "d"], ["a", "b"])
    assert m["recall"] == 1 and m["precision"] == 0.5 and m["perfect_recall"] == 1


def test_bootstrap_and_mcnemar():
    mean, lo, hi = bootstrap_ci([1, 0] * 50)
    assert lo < mean < hi and mean == 0.5
    assert mcnemar([1, 1, 0], [1, 1, 0])["p"] == 1.0
    assert mcnemar([0] * 20, [1] * 20)["p"] < 1e-4


# ------------------------------------------------------------------ memory / values / retrieval
def test_memory_lookup_is_database_scoped():
    path = str(resolve(CFG["memory"]["finch_glossary"]))
    hits = KnowledgeMemory(path, db="financial").lookup("Which loans are still running without problems?")
    assert any(h.id == "fin_loan_status" for h in hits)
    other = KnowledgeMemory(path, db="e_commerce").lookup("Which loans are still running without problems?")
    assert not any(h.id.startswith("fin_") for h in other)


def test_value_index_exact_region():
    pipe = FinDARPipeline(CFG)
    hits = pipe.values.match("clients living in east bohemia", 88, 4)
    assert any(h.value == "east Bohemia" and h.column == "a3" for h in hits)


def test_hybrid_retrieval_finds_gold_tables():
    pipe = FinDARPipeline(CFG)
    ctx = pipe.build_context("What is the average loan amount of clients living in east Bohemia?")
    assert "loan" in ctx["tables"] and "district" in ctx["tables"]
    assert len(ctx["tables"]) <= CFG["retrieval"]["max_tables"] + 2 + 3


def test_full_method_returns_all_tables(cat):
    pipe = FinDARPipeline(apply_overrides(CFG, {"retrieval.method": "full"}))
    assert len(pipe.build_context("anything")["tables"]) == len(cat.tables)


def test_render_schema_contains_ddl(cat):
    s = render_schema(cat, ["client"])
    assert "CREATE TABLE client" in s and "client_id" in s


def test_prompt_sections():
    m = messages("Q?", "CREATE TABLE t(a)", ["rule 1"], ["t.a = 'x'"])
    u = m[-1]["content"]
    assert m[0]["role"] == "system" and "### Question" in u and "rule 1" in u and "t.a = 'x'" in u
    r = repair_messages(m, "SELECT b FROM t", "no such column: b")
    assert "no such column: b" in r[-1]["content"]


# ------------------------------------------------------------------ pipeline with a stub LLM
class StubLLM:
    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), 0

    def chat(self, messages, temperature=None, max_tokens=None, seed=None, n=1):
        self.calls += 1
        return LLMResponse(self.outputs.pop(0) if self.outputs else "SELECT 1", 0.01, 100, 10)


def test_pipeline_repairs_schema_error():
    llm = StubLLM(["SELECT COUNT(*) FROM clients", "SELECT COUNT(*) FROM client"])
    pipe = FinDARPipeline(CFG, llm=llm)
    tr = pipe.answer("How many clients does the bank have?")
    assert tr.ok and tr.sql == "SELECT COUNT(*) FROM client" and tr.n_llm_calls == 2
    assert tr.steps[0]["valid"] is False


def test_pipeline_no_correction_single_call():
    llm = StubLLM(["SELECT COUNT(*) FROM clients"])
    pipe = FinDARPipeline(apply_overrides(CFG, {"correction.enabled": False}), llm=llm)
    tr = pipe.answer("How many clients does the bank have?")
    assert not tr.ok and tr.n_llm_calls == 1


def test_pipeline_keeps_empty_answer_if_repair_not_better():
    empty = "SELECT district_id FROM district WHERE a2 = 'Atlantis'"
    llm = StubLLM([empty, "SELECT district_id FROM district WHERE a2 = 'Gotham'"])
    tr = FinDARPipeline(CFG, llm=llm).answer("districts called Atlantis")
    assert tr.sql == empty and tr.n_llm_calls == 2


def test_self_consistency_majority():
    a, b = "SELECT COUNT(*) FROM client", "SELECT COUNT(*) FROM account"
    llm = StubLLM([b, a, a, "garbage", a])
    pipe = FinDARPipeline(apply_overrides(CFG, {"selection.enabled": True, "selection.n": 5}), llm=llm)
    tr = pipe.answer("How many clients?")
    assert tr.sql == a and tr.n_llm_calls == 5


def test_hosted_backend_requires_key(monkeypatch):
    from src.llm.client import LLMClient

    monkeypatch.setenv(CFG["llm"]["hosted"]["api_key_env"], "")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    with pytest.raises(RuntimeError):
        LLMClient(CFG, backend="hosted")


# ------------------------------------------------------------------ M0 database routing
@pytest.fixture(scope="module")
def router():
    from src.finch import db_path
    from src.retrieval.db_router import DatabaseRouter
    from src.utils import load_tuned_config

    cfg = load_tuned_config()
    pipes = {d: FinDARPipeline(apply_overrides(cfg, {"database": str(db_path(d))})) for d in cfg["routing"]["databases"]}
    return DatabaseRouter(pipes, cfg), pipes


@pytest.mark.parametrize("q,db", [
    ("What is the average loan amount of clients living in east Bohemia?", "financial"),
    ("How many gas stations in the Czech Republic belong to the premium segment?", "debit_card_specializing"),
    ("Which restaurant branch has the highest total bill amount?", "restaurant_bills"),
    ("List the rooms and property photos of apartments rented by users", "real_estate_rentals"),
])
def test_router_picks_database(router, q, db):
    r, _ = router
    routes = r.route(q)
    assert routes[0].db == db and abs(sum(x.confidence for x in routes) - 1) < 1e-6


def test_answer_auto_falls_back_to_runner_up(router):
    from src.retrieval.db_router import answer_auto

    r, pipes = router
    q = "How many clients does the bank have?"
    top = r.route(q)[0].db
    bad, good = "SELECT nope FROM nowhere", "SELECT COUNT(*) FROM client"
    for p in pipes.values():  # every database fails except `financial`
        p.llm = StubLLM([good if p.db_id == "financial" else bad] * 3)
    tr, db, routes, tried = answer_auto(r, pipes, q, margin=0.0)
    assert db == "financial" and tr.ok and (top == "financial" or len(tried) == 2)


def test_extra_columns_is_display_only():
    from src.sql.analysis import extra_columns, results_match

    gold, pred = [("a",), ("b",)], [("a", 1), ("b", 2)]
    assert extra_columns(gold, pred, True) == [1] and not results_match(gold, pred, True)
    assert extra_columns(gold, pred[::-1], True) is None and extra_columns(gold, pred[::-1], False) == [1]
    assert extra_columns(gold, [("a", 1), ("c", 2)], False) is None
    assert extra_columns([("a", 1), ("b", 2)], [("a", 2, 0), ("b", 1, 0)], False) is None   # columns match, rows do not
    assert extra_columns([], [], False) is None and extra_columns(gold, gold, False) is None
