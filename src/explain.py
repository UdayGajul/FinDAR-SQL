"""Plain-English explanation of a generated query, for users who do not read SQL (gap G-i).

The model sees ONLY the final SQL and the documented meaning of the columns it uses, never the user's question.
So the explanation says what the query really computes, not what the user hoped for; comparing it with the
question (src/confidence.py, round-trip similarity) then shows whether the two agree.
"""
from __future__ import annotations

import time

from src.schema.catalog import Catalog

SYSTEM_EXPLAIN = ("You explain database queries to business users who do not know SQL. "
                  "Be exact and short. Never mention SQL, tables, columns or code.")


def explain_messages(sql: str, cat: Catalog) -> list[dict]:
    from src.sql.analysis import referenced

    notes = []
    try:
        tabs, cols = referenced(sql, cat)
    except Exception:  # noqa: BLE001 - an unparsable query is still explained from its text
        tabs, cols = set(), set()
    for t in sorted(tabs):
        if cat.tables[t].desc:
            notes.append(f"- {t}: {cat.tables[t].desc}")
    for qc in sorted(cols):
        t, c = qc.split(".", 1)
        ci = cat.tables[t].col(c) if t in cat.tables else None
        if ci and ci.desc:
            notes.append(f"- {qc}: {ci.desc}")
    user = (("Meaning of the data used:\n" + "\n".join(notes) + "\n\n") if notes else "") + \
        f"Query:\n{sql}\n\n" \
        "In one or two short sentences of plain English, say exactly what this query returns: what is counted, " \
        "listed or calculated, with every filter, grouping, ordering and limit. Start with \"It shows\"."
    return [{"role": "system", "content": SYSTEM_EXPLAIN}, {"role": "user", "content": user}]


def explain_sql(llm, sql: str, cat: Catalog, max_tokens: int = 90) -> tuple[str, float]:
    """(explanation, seconds). One LLM call."""
    t0 = time.perf_counter()
    out = llm.chat(explain_messages(sql, cat), max_tokens=max_tokens)
    text = " ".join((out.text or "").split())
    return text, time.perf_counter() - t0
