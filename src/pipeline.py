"""FinDAR-SQL pipeline: M1 memory -> M3 values -> M2 retrieval -> prompt -> M4 LLM -> M5 self-correction.

Every component can be switched off for ablations via ``overrides``
(e.g. {"memory.enabled": False, "retrieval.method": "full", "correction.enabled": False}).
"""
from __future__ import annotations

import copy
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from src.llm.client import LLMClient
from src.prompting import SYSTEM, SYSTEM_FINCH, messages, repair_messages
from src.retrieval.memory import get_auto_memory, get_memory
from src.retrieval.schema_retriever import SchemaRetriever
from src.retrieval.values import get_value_index
from src.schema.catalog import load_catalog, qid, render_schema
from src.sql.executor import Executor
from src.sql.validate import extract_sql, validate
from src.utils import load_config, resolve


def apply_overrides(cfg: dict, overrides: dict[str, Any] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return cfg


@dataclass
class Trace:
    question: str
    sql: str = ""
    ok: bool = False
    rows: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    error: str | None = None
    tables: list = field(default_factory=list)
    table_scores: dict = field(default_factory=dict)
    fk_added: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    values: list = field(default_factory=list)
    steps: list = field(default_factory=list)       # generation / validation / repair trace
    n_llm_calls: int = 0
    prompt_tokens: int = 0
    latency: dict = field(default_factory=dict)
    # gap G-i: plain-English explanation + confidence (only when cfg explain.enabled)
    explanation: str = ""
    first_logprob: tuple | None = None
    conf_features: dict = field(default_factory=dict)
    confidence: float | None = None
    confidence_level: str = ""
    confidence_reasons: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rows"] = [list(r) for r in self.rows[:50]]
        return d


class FinDARPipeline:
    _retrievers: dict[str, SchemaRetriever] = {}

    def __init__(self, cfg: dict | None = None, overrides: dict | None = None, llm: LLMClient | None = None):
        self.cfg = apply_overrides(cfg or load_config(), overrides)
        db = str(resolve(self.cfg["database"]))
        self.cat = load_catalog(db, self.cfg.get("schema_docs_max_values", 6))
        self.ex = Executor(db, self.cfg["execution"]["max_rows"], self.cfg["execution"]["timeout_ms"])
        if db not in FinDARPipeline._retrievers:
            FinDARPipeline._retrievers[db] = SchemaRetriever(self.cat, self.cfg)
        self.retriever = FinDARPipeline._retrievers[db]
        self.retriever.cfg = self.cfg
        self.db_id = resolve(self.cfg["database"]).stem
        self.finbank = self.db_id == "finbank"
        mc = self.cfg["memory"]
        if self.finbank:
            self.memory = get_memory(mc["glossary"], mc.get("include_insurance", False))
        elif mc.get("source", "manual") == "auto":  # gap G-e: memory built automatically from the database
            from src.retrieval.auto_memory import fingerprint

            self.memory = get_auto_memory(db, fingerprint(db))
        else:  # FINCH (or any other DB): hand-written, database-scoped memory
            self.memory = get_memory(mc.get("finch_glossary", "configs/finch_memory.yaml"), False, self.db_id)
        self.system = SYSTEM if self.finbank else SYSTEM_FINCH
        self.values = get_value_index(db)
        self.llm = llm

    # ---------------------------------------------------------- context
    def build_context(self, question: str, tables_override: list[str] | None = None) -> dict:
        t0 = time.perf_counter()
        mem = self.memory.lookup(question) if self.cfg["memory"]["enabled"] else []
        vals = self.values.match(question, self.cfg["values"]["min_score"], self.cfg["values"]["max_hints"]) \
            if self.cfg["values"]["enabled"] else []
        if tables_override is not None:
            tables, scores, added = list(tables_override), {}, []
        else:
            self.retriever.cfg = self.cfg  # the retriever is shared per database; use this pipeline's settings
            rr = self.retriever.retrieve(question, mem_hits=mem, val_hits=vals)
            tables, scores, added = rr.tables, rr.scores, rr.added_by_fk
        tset = set(tables)
        applies = [h for h in mem if h.rule and (not h.scope or set(h.scope) & tset)]  # scoped: only if table kept
        # rule precedence: a database-specific rule may override a generic one that contradicts it (e.g. the
        # debit-card 'YYYYMM' date rule replaces the generic STRFTIME year rule); off = the original behaviour
        overridden = {o for h in applies for o in h.overrides} if self.cfg["memory"].get("rule_overrides", True) else set()
        rules = list(dict.fromkeys(h.rule for h in applies if h.id not in overridden))
        vtext = [f"{qid(v.table)}.{qid(v.column)} = '{v.value}'" for v in vals if v.table in tset]
        schema = render_schema(self.cat, tables)
        return {"tables": tables, "scores": {t: round(float(scores.get(t, 0)), 5) for t in tables}, "fk_added": added,
                "memory": [{"id": h.id, "matched": h.matched, "rule": h.rule, "overridden": h.id in overridden} for h in mem],
                "values": vtext, "rules": rules, "schema": schema, "ctx_s": time.perf_counter() - t0,
                "ranking_scores": {t: round(float(s), 5) for t, s in sorted(scores.items(), key=lambda kv: -kv[1])[:12]}}

    def prompt_messages(self, question: str, ctx: dict) -> list[dict]:
        return messages(question, ctx["schema"], ctx["rules"], ctx["values"], system=self.system)

    # ----------------------------------------------------------- answer
    def answer(self, question: str, tables_override: list[str] | None = None) -> Trace:
        assert self.llm is not None, "pipeline needs an LLM client"
        tr = Trace(question)
        t0 = time.perf_counter()
        ctx = self.build_context(question, tables_override)
        tr.tables, tr.table_scores, tr.fk_added = ctx["tables"], ctx["ranking_scores"], ctx["fk_added"]
        tr.memory, tr.values = ctx["memory"], ctx["values"]
        msgs = self.prompt_messages(question, ctx)
        sc = self.cfg.get("selection", {})
        if sc.get("enabled"):
            sql, res = self._self_consistency(msgs, tr, sc)
        else:
            sql, res = self._generate_and_correct(msgs, tr)
        tr.sql = sql
        if res is not None and res.ok:
            tr.ok, tr.rows, tr.columns = True, res.rows, res.columns
        elif res is not None:
            tr.error = res.error
        tr.latency = {"context_s": round(ctx["ctx_s"], 3)}
        if self.cfg.get("explain", {}).get("enabled") and tr.sql:
            from src.confidence import base_features, score_trace
            from src.explain import explain_sql

            tr.explanation, es = explain_sql(self.llm, tr.sql, self.cat)
            tr.latency["explain_s"] = round(es, 3)
            tr.conf_features = base_features(tr, question)
            score_trace(tr)
        tr.latency["total_s"] = round(time.perf_counter() - t0, 3)
        return tr

    def _generate_and_correct(self, msgs, tr: Trace):
        cc = self.cfg["correction"]
        rounds = cc["max_rounds"] if cc["enabled"] else 0
        cur = msgs
        sql, res = "", None
        want_lp = bool(self.cfg.get("explain", {}).get("enabled"))
        for r in range(rounds + 1):
            # ask for token log-probabilities only when M6 needs them (other clients need not support the flag)
            out = self.llm.chat(cur, logprobs=True) if (want_lp and r == 0) else self.llm.chat(cur)
            if r == 0 and getattr(out, "mean_logprob", None) is not None:
                tr.first_logprob = (round(out.mean_logprob, 5), round(out.min_logprob, 5))
            tr.n_llm_calls += 1
            tr.prompt_tokens += out.prompt_tokens
            sql = extract_sql(out.text)
            v = validate(sql, self.cat)
            step = {"round": r, "sql": sql, "llm_s": round(out.latency_s, 3), "valid": v.ok, "stage": v.stage}
            if not v.ok:
                step["feedback"] = v.message
                tr.steps.append(step)
                res = None
                if r < rounds:
                    cur = repair_messages(msgs, sql, v.message)
                    continue
                return sql, None
            res = self.ex.run(sql)
            step["exec_ok"] = res.ok
            if not res.ok:
                step["feedback"] = f"execution error: {res.error}"
                tr.steps.append(step)
                if r < rounds:
                    cur = repair_messages(msgs, sql, step["feedback"])
                    continue
                return sql, res
            empty = (not res.rows) or (len(res.rows) == 1 and all(x is None for x in res.rows[0]))
            if empty and cc.get("check_empty_result") and r < rounds:
                step["feedback"] = ("the query returned no rows (or only NULL). Check filter values against the value hints "
                                    "and column descriptions, and the join conditions.")
                tr.steps.append(step)
                cur = repair_messages(msgs, sql, step["feedback"])
                prev = (sql, res)
                # keep the empty answer if repair cannot do better
                nsql, nres = self._one_more(cur, tr, r + 1)
                if nres is not None and nres.ok and nres.rows and not all(x is None for x in nres.rows[0]):
                    return nsql, nres
                return prev
            tr.steps.append(step)
            return sql, res
        return sql, res

    def _one_more(self, cur, tr: Trace, r: int):
        out = self.llm.chat(cur)
        tr.n_llm_calls += 1
        tr.prompt_tokens += out.prompt_tokens
        sql = extract_sql(out.text)
        v = validate(sql, self.cat)
        step = {"round": r, "sql": sql, "llm_s": round(out.latency_s, 3), "valid": v.ok, "stage": v.stage}
        if not v.ok:
            step["feedback"] = v.message
            tr.steps.append(step)
            return sql, None
        res = self.ex.run(sql)
        step["exec_ok"] = res.ok
        tr.steps.append(step)
        return sql, res

    def _self_consistency(self, msgs, tr: Trace, sc: dict):
        """Execution-consistency majority vote over N sampled candidates (baseline family of
        GradeSQL's ex-BoN / Maj, L14): candidates are grouped by execution result."""
        n = sc.get("n", 5)
        groups: dict[Any, list] = {}
        first_valid = None
        for i in range(n):
            out = self.llm.chat(msgs, temperature=0.0 if i == 0 else sc.get("temperature", 0.7), seed=1000 + i)
            tr.n_llm_calls += 1
            tr.prompt_tokens += out.prompt_tokens
            sql = extract_sql(out.text)
            v = validate(sql, self.cat)
            if not v.ok:
                tr.steps.append({"cand": i, "sql": sql, "valid": False, "stage": v.stage})
                continue
            res = self.ex.run(sql)
            tr.steps.append({"cand": i, "sql": sql, "valid": True, "exec_ok": res.ok})
            if not res.ok:
                continue
            key = tuple(sorted(Counter(map(tuple, res.rows)).items(), key=str))
            groups.setdefault(key, []).append((i, sql, res))
            first_valid = first_valid or (sql, res)
        if not groups:
            return (tr.steps[0]["sql"] if tr.steps else ""), None
        best = max(groups.values(), key=lambda g: (len(g), -g[0][0]))
        return best[0][1], best[0][2]
