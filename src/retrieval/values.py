"""Module M3 - Value Alignment Index: map literal mentions in the question to exact stored values.

An offline index of distinct values of categorical / name-like TEXT columns is
matched against question n-grams with rapidfuzz (no LLM calls; cf. TCSR-SQL's
LLM-written seed-SQL fuzzy search, which needs extra LLM rounds).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz import fuzz

from src.schema.catalog import Catalog, is_text, qid

_STOP = {"the", "and", "for", "with", "from", "that", "this", "have", "has", "are", "was", "were", "how", "many", "what",
         "which", "who", "all", "any", "each", "per", "our", "their", "into", "over", "under", "than", "more", "less",
         "most", "least", "total", "average", "number", "count", "list", "show", "name", "names", "customers", "customer",
         "card", "cards", "loan", "loans", "account", "accounts", "fund", "funds", "bank", "amount", "value", "year", "month"}
NAME_LIKE = {"city", "state", "branch_nm", "merchant_nm", "sec_nm", "scheme_nm", "amc_nm", "card_nm", "prod_nm", "ins_prod_nm",
             "insurer_nm", "bureau_nm", "sector", "bank_nm", "holiday_nm", "campaign_nm", "benchmark_idx", "country", "relation"}
# other databases (FINCH): name-like columns recognised by pattern instead of a fixed list
_NAME_RX = re.compile(r"(name|_nm$|city|country|state|region|district|province|segment|type|status|category|"
                      r"method|channel|gender|frequency|title|brand|currency|details$|^a[23]$|k_symbol|operation)", re.I)


@dataclass
class ValueHit:
    table: str
    column: str
    value: str
    mention: str
    score: float


class ValueIndex:
    def __init__(self, cat: Catalog, max_per_col: int = 500):
        self.entries: list[tuple[str, str, str, str]] = []  # table, col, value, normalised
        self._cache: dict = {}
        finbank = cat.db_path.name == "finbank.sqlite"
        con = sqlite3.connect(f"file:{cat.db_path.as_posix()}?mode=ro", uri=True)
        try:
            for t in cat.tables.values():
                for c in t.columns:
                    if finbank:
                        if c.type.upper() != "TEXT" or c.pk or not (c.categorical or c.name in NAME_LIKE):
                            continue
                    elif not is_text(c.type) or c.pk or c.fk or not (c.categorical or _NAME_RX.search(c.name)):
                        continue
                    vals = [r[0] for r in con.execute(f"SELECT DISTINCT {qid(c.name)} FROM {qid(t.name)} WHERE {qid(c.name)} IS NOT NULL "
                                                      f"LIMIT {max_per_col}")]
                    for v in vals:
                        v = str(v)
                        n = _norm(v)
                        if len(n) >= 3 and not n.isdigit():
                            self.entries.append((t.name, c.name, v, n))
        finally:
            con.close()

    def match(self, question: str, min_score: float = 88, max_hits: int = 4, allowed_tables: set[str] | None = None) -> list[ValueHit]:
        key = (question, min_score, max_hits, frozenset(allowed_tables) if allowed_tables is not None else None)
        if key not in self._cache:
            if len(self._cache) > 4096:
                self._cache.clear()
            self._cache[key] = self._match(question, min_score, max_hits, allowed_tables)
        return list(self._cache[key])

    def _match(self, question: str, min_score: float, max_hits: int, allowed_tables: set[str] | None) -> list[ValueHit]:
        toks = re.findall(r"[a-z0-9&]+", question.lower())
        grams = set()
        for n in (1, 2, 3, 4):
            for i in range(len(toks) - n + 1):
                g = " ".join(toks[i:i + n])
                if n == 1 and (g in _STOP or len(g) < 3):
                    continue
                grams.add(g)
        best: dict[tuple[str, str, str], ValueHit] = {}
        for t, c, v, nv in self.entries:
            if allowed_tables is not None and t not in allowed_tables:
                continue
            nwords = nv.count(" ") + 1
            for g in grams:
                if abs((g.count(" ") + 1) - nwords) > 1:
                    continue
                s = fuzz.ratio(g, nv)
                if s >= min_score:
                    k = (t, c, v)
                    if k not in best or s > best[k].score:
                        best[k] = ValueHit(t, c, v, g, s)
        hits = sorted(best.values(), key=lambda h: (-h.score, -len(h.value)))
        # per mention keep every column that ties on the best score (e.g. city exists in
        # customers and branches); the pipeline later keeps only those in retrieved tables
        out, top_by_mention = [], {}
        for h in hits:
            top = top_by_mention.setdefault(h.mention, h.score)
            if h.score < top:
                continue
            out.append(h)
        mentions = list(dict.fromkeys(h.mention for h in out))[:max_hits]
        return [h for h in out if h.mention in mentions]


def _norm(v: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-/]", " ", v.lower())).strip()


@lru_cache(maxsize=48)
def get_value_index(db_path: str) -> ValueIndex:
    from src.schema.catalog import load_catalog

    return ValueIndex(load_catalog(db_path))
