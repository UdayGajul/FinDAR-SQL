"""Module M0 - Database routing: find which database a question is about, so the user never picks one.

Global schema retrieval over a pool of databases (default: the 7 FINCH evaluation databases):
  * every table and every column of every database is one document, prefixed by the database name;
  * documents are ranked with the same two retrievers as M2 (BM25 and bge-small dense), fused with RRF;
  * a table's score is its best document; a database's score is the sum of its top-``top_tables`` tables;
  * evidence from M3 (question phrases that match stored values of that database) and M1 (knowledge-memory
    entries scoped to that database) is added on top.
The result is a ranked list of databases with a confidence (top score / sum of scores).

``answer_auto`` runs the full FinDAR-SQL pipeline on the top database and, when the router is unsure and the
query fails or returns nothing, also on the runner-up, keeping the answer that executes with rows
(execution-guided fallback).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.embed import embed_query
from src.retrieval.schema_retriever import _expand_ident, tokenize


_STOP = set("a an the of in on for to by with and or is are was were be what which who whom whose how many much "
             "list show give find all each every that this those these there their its it from at as than more less most "
             "least number total count me name names id ids do does did have has had not any per".split())


@dataclass
class Route:
    db: str
    score: float
    confidence: float
    tables: list[str] = field(default_factory=list)       # best-matching tables of this database
    evidence: list[str] = field(default_factory=list)     # value / memory evidence


class DatabaseRouter:
    def __init__(self, pipes: dict, cfg: dict):
        """pipes: db_id -> FinDARPipeline (without an LLM is fine); reuses their retrievers, values and memory."""
        rc = cfg.get("routing", {})
        self.pipes = pipes
        self.K = cfg["retrieval"]["rrf_k"]
        self.top_tables = rc.get("top_tables", 3)
        self.w_value = rc.get("value_weight", 0.5)
        self.w_memory = rc.get("memory_weight", 1.0)
        self.min_score = cfg["values"]["min_score"]
        self.w_cov = rc.get("coverage_weight", 0.0)
        # schema vocabulary per database: table and column names (abbreviations expanded) and the database name
        self.vocab = {db: set(tokenize(" ".join([_expand_ident(db)] + [_expand_ident(t.name) + " " + " ".join(
            _expand_ident(c.name) for c in t.columns) for t in p.cat.tables.values()]))) - _STOP for db, p in pipes.items()}
        self.owner: list[tuple[str, str]] = []   # (db, table) per document
        docs, embs = [], []
        for db, p in pipes.items():
            r = p.retriever
            pre = f"database {_expand_ident(db)} "
            for tn, d in zip(r.tnames, r.tdocs):
                docs.append(pre + d)
                self.owner.append((db, tn))
            for tn, d in zip(r.cowner, r.cdocs):
                docs.append(pre + d)
                self.owner.append((db, tn))
            embs += [r.E_t, r.E_c]
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        self.E = np.vstack(embs)

    def route(self, question: str) -> list[Route]:
        bm = np.asarray(self.bm25.get_scores(tokenize(question)))
        de = self.E @ embed_query(question)
        fused = np.zeros(len(self.owner))
        for s in (bm, de):
            order = np.argsort(-s)
            fused[order] += 1.0 / (self.K + np.arange(1, len(order) + 1))
        table: dict[tuple[str, str], float] = {}
        for i, key in enumerate(self.owner):
            table[key] = max(table.get(key, 0.0), fused[i])
        out = []
        unit = 1.0 / (self.K + 1)
        qt = set(tokenize(question)) - _STOP
        for db, p in self.pipes.items():
            ts = sorted(((v, t) for (d, t), v in table.items() if d == db), reverse=True)
            score = sum(v for v, _ in ts[: self.top_tables])
            ev = []
            if self.w_cov and qt:
                cov = len(qt & self.vocab[db]) / len(qt)
                score += self.w_cov * 2 * unit * cov
            for h in p.values.match(question, self.min_score, 4):
                score += self.w_value * unit * h.score / 100
                ev.append(f"value {h.table}.{h.column} = '{h.value}'")
            for h in p.memory.lookup(question):
                if h.tables:  # database-specific entries name tables; generic ones (percentage, year) do not
                    score += self.w_memory * unit
                    ev.append(f"memory {h.id}")
            out.append(Route(db, score, 0.0, [t for _, t in ts[:3]], ev))
        out.sort(key=lambda r: -r.score)
        tot = sum(r.score for r in out) or 1.0
        for r in out:
            r.confidence = r.score / tot
        return out


def _good(tr) -> bool:
    return bool(tr.ok and tr.rows and not all(x is None for x in tr.rows[0]))


def with_route_confidence(tr, routes, db: str, tried: list[str], clarified: bool = False):
    """Add the M0 signals to the answer's confidence features and rescore (gap G-i)."""
    if tr is not None and tr.conf_features:
        from src.confidence import route_features, score_trace

        tr.conf_features.update(route_features(routes, db, tried, clarified))
        score_trace(tr)
    return tr


def answer_auto(router: DatabaseRouter, pipes: dict, question: str, margin: float = 0.9):
    """Route, answer on the top database; if that answer fails or is empty and the runner-up scores within
    ``margin`` of the top, answer on the runner-up too and keep the first good one. Returns (trace, db, routes, tried)."""
    tr, db, routes, tried = _answer_auto(router, pipes, question, margin)
    return with_route_confidence(tr, routes, db, tried), db, routes, tried


def _answer_auto(router: DatabaseRouter, pipes: dict, question: str, margin: float = 0.9):
    routes = router.route(question)
    first = routes[0]
    tr = pipes[first.db].answer(question)
    tried = [first.db]
    if not _good(tr) and len(routes) > 1 and routes[1].score >= margin * first.score:
        tr2 = pipes[routes[1].db].answer(question)
        tried.append(routes[1].db)
        if _good(tr2):
            return tr2, routes[1].db, routes, tried
    return tr, first.db, routes, tried
