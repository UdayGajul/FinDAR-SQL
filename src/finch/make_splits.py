"""Build the FINCH splits used by FinDAR-SQL.

  python -m src.finch.make_splits

Outputs (data/finch/splits/):
  eval.jsonl   FINCH dev + test partitions (7 databases never used for training or tuning).
               This is the benchmark the paper reports, broken down by easy / medium / hard.
  train.jsonl  balanced, execution-verified sample of the train/val partitions (24 other DBs)
  tune.jsonl   held-out slice of the same train databases: retrieval tuning + SFT dev loss
  stats.json   counts per split / database / difficulty, and every dropped item with its reason

Gold SQL repair: FINCH lower-cases every query, which turns
STRFTIME('%Y', ...) into STRFTIME('%y', ...) (2-digit year) and '%H' into '%h'. Inside
STRFTIME format strings only, %y -> %Y and %h -> %H. Literal case is handled by the
NOCASE databases (src/finch/download.py).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from src.finch import FINCH_DIR, SPLIT_DIR, db_path
from src.finch.download import DBS
from src.utils import get_logger, write_json, write_jsonl

log = get_logger("finch.splits")
SEED = 42
# training sample per source (FINCH train is 90 % BookSQL; capping keeps the mix finance-diverse
# and the Colab T4 run under ~2 h)
CAPS = {"book_sql": 2400, "ccks_fund": 900, "ccks_stock": 900, "ccks_macro": 500}
TUNE_PER_DB = 12
EVAL_PARTS = {"dev", "test"}

_STRF = re.compile(r"(strftime\s*\(\s*')([^']*)(')", re.I)


def fix_sql(sql: str) -> str:
    def rep(m):
        f = m.group(2).replace("%y", "%Y").replace("%h", "%H")
        return m.group(1) + f + m.group(3)
    return _STRF.sub(rep, sql.strip().rstrip(";"))


def gold_tables(sql: str, db: str) -> list[str]:
    import sqlglot
    from sqlglot import exp

    from src.schema.catalog import load_catalog

    cat = load_catalog(str(db_path(db)))
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return []
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    out = []
    for t in tree.find_all(exp.Table):
        n = t.name.lower()
        if n in cat.tables and n not in ctes and n not in out:
            out.append(n)
    return out


def _check(args):
    """Run one gold query on its converted DB: (ok, n_rows, error, gold_tables)."""
    from src.sql.executor import Executor

    sql, db = args
    r = Executor(db_path(db), max_rows=100000, timeout_ms=30000).run(sql)
    gt = gold_tables(sql, db)
    if not r.ok:
        return False, 0, r.error, gt
    empty = not r.rows or all(all(v is None for v in row) for row in r.rows)
    return True, 0 if empty else len(r.rows), None, gt


def verify(items: list[dict]) -> None:
    with ProcessPoolExecutor(max_workers=6) as pool:
        for it, (ok, n, err, gt) in zip(items, pool.map(_check, [(it["sql"], it["db_id"]) for it in items], chunksize=16)):
            it["gold_ok"], it["n_rows"], it["gold_error"], it["gold_tables"] = ok, n, err, gt


def record(x: dict) -> dict:
    db = x["db_id"].lower()
    return {"id": f"F{x['question_id']}", "db_id": db, "source": x["db_name"], "partition": x["partition"],
            "domain": db, "difficulty": x["difficulty"], "question": x["question"].strip(), "sql": fix_sql(x["SQL"]),
            "sql_finch": x["SQL"], "tags": []}


def main() -> None:
    raw = json.loads((FINCH_DIR / "finch_dataset.json").read_text(encoding="utf-8"))
    known = {k.lower() for k in DBS}
    dropped = []
    eval_items, pool = [], defaultdict(list)
    for x in raw:
        r = record(x)
        if r["db_id"] not in known:
            dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": "database skipped (size)"})
            continue
        (eval_items.append(r) if r["partition"] in EVAL_PARTS else pool[r["db_id"]].append(r))
    train_dbs, eval_dbs = set(pool), {r["db_id"] for r in eval_items}
    assert not train_dbs & eval_dbs, f"database overlap between train and eval: {train_dbs & eval_dbs}"

    # ---------------------------------------------------------- evaluation set
    log.info("verifying %d evaluation gold queries", len(eval_items))
    verify(eval_items)
    ev = []
    for r in eval_items:
        if not r["gold_ok"]:
            dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": f"gold error: {r['gold_error']}"})
        else:
            ev.append(r)

    # ---------------------------------------------------------- training sample
    rng = random.Random(SEED)
    cand = []
    for db in sorted(pool):
        xs = pool[db]
        rng.shuffle(xs)
        cap = CAPS.get(db)
        # oversample by 30 % so the execution filter still leaves ~cap items
        cand += xs[: int(cap * 1.3)] if cap else xs
    log.info("verifying %d training candidates", len(cand))
    verify(cand)
    by_db = defaultdict(list)
    for r in cand:
        if not r["gold_ok"]:
            dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": f"gold error: {r['gold_error']}"})
        elif r["n_rows"] == 0:
            dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": "gold returns no rows (not used for training)"})
        elif not r["gold_tables"]:
            dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": "gold tables not resolvable"})
        else:
            by_db[r["db_id"]].append(r)
    train, tune = [], []
    for db in sorted(by_db):
        xs = by_db[db]
        if CAPS.get(db):
            xs = xs[: CAPS[db] + TUNE_PER_DB]
        k = min(TUNE_PER_DB, max(1, len(xs) // 10))
        tune += xs[:k]
        train += xs[k:]
    # no training question may repeat an evaluation question verbatim
    evq = {r["question"].lower() for r in ev}
    leak = [r for r in train if r["question"].lower() in evq]
    train = [r for r in train if r["question"].lower() not in evq]
    for r in leak:
        dropped.append({"id": r["id"], "db_id": r["db_id"], "reason": "question identical to an eval question"})

    for name, rows in (("eval", ev), ("train", train), ("tune", tune)):
        write_jsonl(SPLIT_DIR / f"{name}.jsonl", rows)

    def stats(rows):
        return {"n": len(rows), "by_difficulty": dict(Counter(r["difficulty"] for r in rows)),
                "by_source": dict(Counter(r["source"] for r in rows)),
                "by_db": dict(sorted(Counter(r["db_id"] for r in rows).items())),
                "empty_gold": sum(1 for r in rows if r["n_rows"] == 0)}
    st = {"eval": stats(ev), "train": stats(train), "tune": stats(tune),
          "dropped_by_reason": dict(Counter(d["reason"].split(":")[0] for d in dropped)), "dropped": dropped[:2000]}
    write_json(SPLIT_DIR / "stats.json", st)
    for k in ("eval", "train", "tune"):
        log.info("%s: %s", k, {kk: v for kk, v in st[k].items() if kk != "by_db"})
    log.info("dropped: %s", st["dropped_by_reason"])


if __name__ == "__main__":
    main()
