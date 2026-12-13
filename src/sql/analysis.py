"""SQL analysis with SQLGlot: referenced tables/columns (gold retrieval labels),
Spider-style difficulty, SQL skeletons (for leakage checks) and result comparison."""
from __future__ import annotations

import re
from collections import Counter
from itertools import islice, product

import sqlglot
from sqlglot import exp

from src.schema.catalog import Catalog


def parse(sql: str):
    return sqlglot.parse_one(sql, read="sqlite")


def referenced(sql: str, cat: Catalog) -> tuple[set[str], set[str]]:
    """Tables and qualified columns referenced by a query (resolving aliases)."""
    tree = parse(sql)
    alias_map: dict[str, str] = {}
    tables: set[str] = set()
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name in cat.tables:
            tables.add(name)
            alias_map[(t.alias or name).lower()] = name
            alias_map[name] = name
    cte_names = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    cols: set[str] = set()
    for c in tree.find_all(exp.Column):
        cname = c.name.lower()
        q = c.table.lower() if c.table else ""
        if q and q in alias_map:
            if cat.tables[alias_map[q]].col(cname):
                cols.add(f"{alias_map[q]}.{cname}")
            continue
        if q in cte_names:
            continue
        owners = [t for t in tables if cat.tables[t].col(cname)]
        if len(owners) >= 1:
            # unqualified: attribute to every referenced table that has it (ambiguity -> all)
            for o in owners:
                cols.add(f"{o}.{cname}")
    return tables, cols


def difficulty(sql: str) -> str:
    """Spider hardness rule (Yu et al., 2018: component1 / component2 / others counts)."""
    s = " " + re.sub(r"\s+", " ", sql.upper()) + " "
    try:
        tree = parse(sql)
    except Exception:
        return "extra"
    comp1 = sum(k in s for k in (" WHERE ", " GROUP BY ", " ORDER BY ", " LIMIT ", " JOIN ", " OR ", " LIKE "))
    comp2 = s.count(" UNION ") + s.count(" INTERSECT ") + s.count(" EXCEPT ") + max(0, s.count("SELECT ") - 1)
    others = 0
    if len(re.findall(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", s)) > 1:
        others += 1
    sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if sel is not None and len(sel.expressions) > 1:
        others += 1
    where = sel.args.get("where") if sel is not None else None
    if where is not None and len(list(where.find_all(exp.And, exp.Or))) >= 1:
        others += 1
    group = sel.args.get("group") if sel is not None else None
    if group is not None and len(group.expressions) > 1:
        others += 1
    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if (others > 2 and comp1 <= 2 and comp2 == 0) or (2 < comp1 <= 3 and others <= 2 and comp2 == 0) or \
            (comp1 <= 1 and others == 0 and comp2 <= 1):
        return "hard"
    return "extra"


def complexity(sql: str) -> tuple[str, list[str]]:
    """Easy / medium / hard decided from the SQL the system wrote, with plain-English reasons (for the demo).

    easy   = one table, simple filter or count;
    medium = two tables, or rows grouped and summarised;
    hard   = three or more tables, a query inside the query, set operations, ratios or if-then rules.
    FINCH's own labels come from its source benchmarks' annotators and are not a function of the SQL alone.
    """
    try:
        t = parse(sql)
    except Exception:
        return "hard", ["the query could not be analysed"]
    ctes = {c.alias_or_name.lower() for c in t.find_all(exp.CTE)}
    tables = sorted({x.name.lower() for x in t.find_all(exp.Table) if x.name and x.name.lower() not in ctes})
    nested = len(list(t.find_all(exp.Select))) > 1
    setop = any(True for _ in t.find_all(exp.Union, exp.Intersect, exp.Except))
    ratio = any(True for _ in t.find_all(exp.Div))
    rules = any(True for _ in t.find_all(exp.Case, exp.If))
    group = any(True for _ in t.find_all(exp.Group))
    aggs = {a.key for a in t.find_all(exp.AggFunc)}
    ranked = any(True for _ in t.find_all(exp.Order)) and any(True for _ in t.find_all(exp.Limit))
    why = [f"looks in one table ({tables[0]})" if len(tables) == 1 else
           f"combines {len(tables)} tables ({', '.join(tables)})"] if tables else []
    if group:
        why.append("groups the rows and summarises each group")
    elif aggs:
        words = {"count": "counts", "sum": "adds up", "avg": "averages", "max": "finds the largest", "min": "finds the smallest"}
        why.append(" and ".join(sorted({words.get(a, "summarises") for a in aggs})) + " values")
    if nested:
        why.append("answers a smaller question first, inside the main one")
    if setop:
        why.append("merges or compares two lists")
    if ratio:
        why.append("calculates a ratio or percentage")
    if rules:
        why.append("applies if-then rules")
    if ranked:
        why.append("ranks the results (top / bottom)")
    if nested or setop or ratio or rules or len(tables) >= 3:
        return "hard", why
    if len(tables) == 2 or group or len(aggs) > 1:
        return "medium", why
    return "easy", why


_LIT = re.compile(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b")


def skeleton(sql: str) -> str:
    """Literal-free, whitespace/case-normalised SQL (for leakage / overlap checks)."""
    s = _LIT.sub("_", sql)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def normalize(sql: str) -> str:
    try:
        return parse(sql).sql(dialect="sqlite", normalize=True, pretty=False).lower()
    except Exception:
        return re.sub(r"\s+", " ", sql).strip().lower()


def _norm_val(v):
    if isinstance(v, float):
        return round(v, 4)
    return v


def results_match(gold_rows: list[tuple], pred_rows: list[tuple], order_matters: bool) -> bool:
    """Execution-accuracy comparison (multiset unless ORDER BY in gold); column order ignored
    by comparing each row as a sorted tuple of normalised values (BIRD/Spider-style leniency)."""
    g = [tuple(sorted((_norm_val(x) for x in r), key=lambda z: (str(type(z)), str(z)))) for r in gold_rows]
    p = [tuple(sorted((_norm_val(x) for x in r), key=lambda z: (str(type(z)), str(z)))) for r in pred_rows]
    if order_matters:
        return g == p
    return Counter(g) == Counter(p)


def extra_columns(gold_rows: list[tuple], pred_rows: list[tuple], order_matters: bool) -> list[int] | None:
    """Positions of the surplus columns if the prediction is the gold result plus extra columns, else None.
    Display only (demo): such an answer still counts as wrong under ``results_match``, the rule behind every reported number."""
    if not gold_rows or len(gold_rows) != len(pred_rows) or len(pred_rows[0]) <= len(gold_rows[0]):
        return None
    g = [[_norm_val(x) for x in c] for c in zip(*gold_rows)]
    p = [[_norm_val(x) for x in c] for c in zip(*pred_rows)]
    cands = [[j for j, pc in enumerate(p) if (pc == gc if order_matters else Counter(pc) == Counter(gc))] for gc in g]
    target = Counter(zip(*g))
    for combo in islice(product(*cands), 5000):
        if len(set(combo)) == len(combo) and (order_matters or Counter(zip(*(p[j] for j in combo))) == target):
            return [j for j in range(len(p)) if j not in combo]
    return None


def has_order_by(sql: str) -> bool:
    try:
        return parse(sql).args.get("order") is not None
    except Exception:
        return " order by " in sql.lower()
