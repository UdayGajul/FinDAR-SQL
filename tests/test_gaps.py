"""Tests for the two research-gap features: automatic memory (G-e) and explanation + confidence (G-i)."""
from __future__ import annotations

import json
import shutil
import sqlite3

import pytest

from src.confidence import FEATURES, ConfidenceModel, route_features
from src.finch import db_path
from src.llm.client import LLMResponse
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval import auto_memory
from src.retrieval.auto_memory import _gloss_pairs
from src.retrieval.db_router import Route
from src.utils import load_config

needs_fin = pytest.mark.skipif(not db_path("financial").exists(), reason="FINCH databases not downloaded")


def test_gloss_pairs_parse_documented_codes():
    assert _gloss_pairs("frequency: POPLATEK MESICNE = monthly issuance, POPLATEK TYDNE = weekly issuance") == \
        [("POPLATEK MESICNE", "monthly issuance"), ("POPLATEK TYDNE", "weekly issuance")]
    # ';' separates codes when meanings contain commas
    assert _gloss_pairs("status: A = finished, no problems; B = finished, not paid")[1] == ("B", "finished, not paid")
    assert _gloss_pairs("average salary") == []


@needs_fin
def test_auto_memory_maps_business_words_to_codes():
    m = auto_memory.build(db_path("financial"))
    by_id = {e["id"]: e for e in m["entries"]}
    freq = by_id["auto_account_frequency"]
    assert "POPLATEK TYDNE" in freq["rule"] and any("weekly" in p for p in freq["patterns"])
    assert any("salary" in p for p in by_id["auto_district_a11"]["patterns"])
    fmt = [e for e in m["entries"] if e["id"].startswith("auto_fmt")]
    assert fmt and all(e.get("scoped") for e in fmt)
    # a trigger never names a table or another column (those are M2's job)
    for e in m["entries"]:
        for p in e["patterns"]:
            assert p not in (r"\baccount(s|es|ed|ing)?\b", r"\bclient(s|es|ed|ing)?\b")


@needs_fin
def test_auto_memory_is_soft_evidence_and_reaches_the_prompt():
    class Stub:
        def chat(self, msgs, **kw):
            return LLMResponse("SELECT COUNT(*) FROM account WHERE frequency = 'POPLATEK TYDNE'", 0.01, 10, 5)

    cfg = apply_overrides(load_config(), {"database": str(db_path("financial")), "memory.source": "auto"})
    pipe = FinDARPipeline(cfg, llm=Stub())
    hits = pipe.memory.lookup("How many accounts have weekly statements?")
    assert any(h.id == "auto_account_frequency" and h.soft for h in hits)
    ctx = pipe.build_context("How many accounts have weekly statements?")
    assert any("POPLATEK TYDNE" in r for r in ctx["rules"])
    assert pipe.answer("How many accounts have weekly statements?").ok


@needs_fin
def test_auto_memory_rebuilds_when_the_database_changes(tmp_path):
    dst = tmp_path / "restaurant_bills.sqlite"
    shutil.copy(db_path("restaurant_bills"), dst)
    m1, built1 = auto_memory.load_or_build(dst, tmp_path / "mem")
    _, built2 = auto_memory.load_or_build(dst, tmp_path / "mem")
    assert built1 and not built2                                  # unchanged database: cached memory reused
    con = sqlite3.connect(dst)
    cols = [r[1] for r in con.execute("PRAGMA table_info(customer)")]
    vals = {c: None for c in cols}
    vals.update({cols[0]: 999, "name": "Test Person", "nationality": "India"})
    con.execute(f"INSERT INTO customer ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", [vals[c] for c in cols])
    con.commit()
    con.close()
    m3, built3 = auto_memory.load_or_build(dst, tmp_path / "mem")
    assert built3 and m3["fingerprint"] != m1["fingerprint"]
    assert "India" in next(e["rule"] for e in m3["entries"] if e["id"] == "auto_customer_nationality")


def _spec(coef):
    n = len(FEATURES)
    return {"features": FEATURES, "mean": [0.0] * n, "std": [1.0] * n, "coef": coef, "intercept": 0.0, "threshold": 0.5,
            "impute": {}, "reason_cuts": {"rt_sim": 0.6, "lp_mean": -0.2, "router_ratio": 0.9}}


def test_confidence_model_scores_and_explains_in_plain_words():
    coef = [0.0] * len(FEATURES)
    coef[FEATURES.index("first_ok")] = 2.0
    coef[FEATURES.index("rt_sim")] = 1.0
    m = ConfidenceModel(_spec(coef))
    good = {"first_ok": 1.0, "repairs": 0.0, "exec_ok": 1.0, "empty": 0.0, "level": 0.0, "rt_sim": 0.9, "lp_mean": -0.05,
            "lp_min": -0.5, "router_ratio": 0.2, "fallback": 0.0}
    bad = {**good, "first_ok": 0.0, "rt_sim": 0.3, "router_ratio": 0.95, "level": 2.0}
    assert m.predict(good) > m.predict(bad)
    assert m.label(m.predict(good)) == "high"
    r = m.reasons(bad)
    assert "another database fits the question almost as well" in r
    assert any("description of the answer" in x for x in r) and "this is a complex question" in r
    assert m.predict({**good, "lp_mean": None}) == pytest.approx(m.predict({**good, "lp_mean": 0.0}))  # missing -> imputed


def test_route_features_are_pool_size_free():
    routes = [Route("a", 10.0, 0.5), Route("b", 9.5, 0.4), Route("c", 1.0, 0.1)]
    f = route_features(routes, "a", ["a"])
    assert f["router_ratio"] == pytest.approx(0.95) and f["fallback"] == 0.0
    assert route_features(routes, "b", ["a"], clarified=True) == {"router_conf": 1.0, "router_ratio": 0.0, "fallback": 0.0}


@needs_fin
def test_explanation_and_confidence_are_attached_to_the_answer(tmp_path, monkeypatch):
    import src.confidence as conf

    p = tmp_path / "conf.json"
    p.write_text(json.dumps(_spec([0.5] * len(FEATURES))))
    monkeypatch.setattr(conf, "MODEL_PATH", p)
    monkeypatch.setattr(conf, "get_model", lambda path=p: conf._load(str(p), p.stat().st_mtime))

    class Stub:
        def chat(self, msgs, **kw):
            if "explain database queries" in msgs[0]["content"]:
                assert "How many" not in msgs[1]["content"]   # the explainer never sees the question
                return LLMResponse("It shows the number of accounts with weekly statements.", 0.01, 10, 5)
            return LLMResponse("SELECT COUNT(*) FROM account WHERE frequency = 'POPLATEK TYDNE'", 0.01, 10, 5, -0.05, -0.4)

    cfg = apply_overrides(load_config(), {"database": str(db_path("financial")), "explain.enabled": True})
    tr = FinDARPipeline(cfg, llm=Stub()).answer("How many accounts have weekly statements?")
    assert tr.explanation.startswith("It shows")
    assert tr.first_logprob == (-0.05, -0.4)
    assert tr.conf_features["rt_sim"] > 0.5 and tr.conf_features["first_ok"] == 1.0
    assert tr.confidence is not None and tr.confidence_level in ("high", "check")


@needs_fin
def test_debit_card_date_rule_overrides_the_generic_year_rule():
    """The debit-card 'YYYYMM' rule replaces the generic STRFTIME year rule when both are triggered."""
    from src.finch import db_path as fdb
    q = "What was the total consumption of customer 6 in 2012?"
    on = FinDARPipeline(apply_overrides(load_config(), {"database": str(fdb("debit_card_specializing"))}))
    off = FinDARPipeline(apply_overrides(load_config(), {"database": str(fdb("debit_card_specializing")),
                                                         "memory.rule_overrides": False}))
    r_on, r_off = on.build_context(q)["rules"], off.build_context(q)["rules"]
    assert any("SUBSTR" in r for r in r_on) and not any("STRFTIME" in r for r in r_on)
    assert any("STRFTIME" in r for r in r_off) and any("SUBSTR" in r for r in r_off)   # original behaviour: both
    # the generic year rule is untouched on other databases
    fin = FinDARPipeline(apply_overrides(load_config(), {"database": str(fdb("financial"))}))
    assert any("STRFTIME" in r for r in fin.build_context("How many loans were granted in 1997?")["rules"])
