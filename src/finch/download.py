"""Download FINCH from Hugging Face and convert each database into its evaluation form.

  python -m src.finch.download              # all databases used by FinDAR-SQL
  python -m src.finch.download --eval-only  # only the dev/test databases (~110 MB)

Conversion (data/finch/db/<db_id>.sqlite), required because FINCH stores every SQL
query fully lower-cased, string literals included ('east bohemia' for 'east Bohemia'):
  * table and column names are lower-cased (FINCH SQL uses lower-case identifiers);
  * every column gets COLLATE NOCASE, so lower-cased literals compare equal to the
    stored values. Gold and predicted SQL run on the same converted DB, so the
    execution comparison stays symmetric;
  * primary keys, foreign keys and indexes are kept (the retriever's FK closure needs them).
Two large BIRD train databases (retails 1.0 GB, sales_in_weather 0.46 GB) are skipped
to keep the download laptop-sized; their 325 train questions are dropped (F3).
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import urllib.request
from pathlib import Path

from src.finch import DB_DIR, FINCH_DIR
from src.utils import get_logger

log = get_logger("finch.download")
HF = "https://huggingface.co/datasets/domyn/FINCH/resolve/main/"
RAW = "text2sql-db/text2sql/"

# db_id -> path inside the HF repo
DBS = {
    # evaluation databases (FINCH dev + test partitions)
    "financial": "bird/financial.sqlite",
    "debit_card_specializing": "bird/debit_card_specializing.sqlite",
    "real_estate_properties": "spider/real_estate_properties/real_estate_properties.sqlite",
    "customers_and_orders": "spider/customers_and_orders/customers_and_orders.sqlite",
    "e_commerce": "spider/e_commerce/e_commerce.sqlite",
    "real_estate_rentals": "spider/real_estate_rentals/real_estate_rentals.sqlite",
    "restaurant_bills": "spider/restaurant_bills/restaurant_bills.sqlite",
    # training databases (FINCH train + val partitions)
    "regional_sales": "bird/regional_sales.sqlite",
    "retail_world": "bird/retail_world.sqlite",
    "sales": "bird/sales.sqlite",
    "book_sql": "book_sql/accounting.sqlite",
    "ccks_fund": "bull/ccks_fund/ccks_fund.sqlite",
    "ccks_macro": "bull/ccks_macro/ccks_macro.sqlite",
    "ccks_stock": "bull/ccks_stock/ccks_stock.sqlite",
    **{d: f"spider/{d}/{d}.sqlite" for d in (
        "apartment_rentals", "coffee_shop", "customer_deliveries", "customers_and_invoices",
        "customers_campaigns_ecommerce", "customers_card_transactions", "department_store",
        "insurance_and_eClaims", "insurance_fnol", "insurance_policies", "loan_1", "restaurant_1",
        "school_finance", "shop_membership", "small_bank_1", "tracking_orders", "tracking_share_transactions")},
}
EVAL_DBS = ["financial", "debit_card_specializing", "real_estate_properties", "customers_and_orders",
            "e_commerce", "real_estate_rentals", "restaurant_bills"]
SKIPPED = {"retails": "1.0 GB", "sales_in_weather": "0.46 GB"}


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log.info("downloading %s", url)
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def convert(src: Path, dst: Path) -> dict:
    """Copy src into dst with lower-case identifiers and NOCASE collation on every column."""
    if dst.exists():
        dst.unlink()
    s = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    s.text_factory = lambda b: b.decode("utf-8", errors="replace")
    d = sqlite3.connect(dst)
    tables = [r[0] for r in s.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    n_rows = 0
    for t in tables:
        cols = list(s.execute(f"PRAGMA table_info({_q(t)})"))
        pks = [c[1] for c in sorted(cols, key=lambda c: c[5]) if c[5] > 0]
        fks = {}
        for row in s.execute(f"PRAGMA foreign_key_list({_q(t)})"):
            fid, _seq, rt, frm, to = row[0], row[1], row[2], row[3], row[4]
            fks.setdefault(fid, (rt, [], []))
            fks[fid][1].append(frm)
            fks[fid][2].append(to)
        defs = [f"{_q(c[1].lower())} {c[2] or ''} COLLATE NOCASE".replace("  ", " ") for c in cols]
        if pks:
            defs.append("PRIMARY KEY (" + ", ".join(_q(p.lower()) for p in pks) + ")")
        seen_fk = set()
        for rt, frm, to in fks.values():
            # an FK without target columns points at the referenced table's primary key
            ref_pk = [c[1] for c in sorted(s.execute(f"PRAGMA table_info({_q(rt)})"), key=lambda c: c[5]) if c[5] > 0]
            to = [x if x else (ref_pk[i] if i < len(ref_pk) else None) for i, x in enumerate(to)]
            key = (rt.lower(), tuple(x.lower() for x in frm), tuple((x or "").lower() for x in to))
            if key in seen_fk:
                continue
            seen_fk.add(key)
            if all(to):
                defs.append(f"FOREIGN KEY ({', '.join(_q(x.lower()) for x in frm)}) REFERENCES {_q(rt.lower())}"
                            f"({', '.join(_q(x.lower()) for x in to)})")
            else:
                defs.append(f"FOREIGN KEY ({', '.join(_q(x.lower()) for x in frm)}) REFERENCES {_q(rt.lower())}")
        d.execute(f"CREATE TABLE {_q(t.lower())} (\n  " + ",\n  ".join(defs) + "\n)")
        ph = ",".join("?" * len(cols))
        cur = s.execute(f"SELECT {', '.join(_q(c[1]) for c in cols)} FROM {_q(t)}")
        while True:
            chunk = cur.fetchmany(50000)
            if not chunk:
                break
            d.executemany(f"INSERT INTO {_q(t.lower())} VALUES ({ph})", chunk)
            n_rows += len(chunk)
    # secondary indexes (speed only), re-created on the lower-cased names
    for t in tables:
        for _seq, iname, uniq, origin, _partial in s.execute(f"PRAGMA index_list({_q(t)})"):
            if origin != "c":
                continue
            icols = [r[2] for r in s.execute(f"PRAGMA index_info({_q(iname)})") if r[2]]
            if icols:
                d.execute(f"CREATE {'UNIQUE ' if uniq else ''}INDEX IF NOT EXISTS {_q(iname.lower())} ON {_q(t.lower())} "
                          f"({', '.join(_q(c.lower()) for c in icols)})")
    d.commit()
    d.execute("VACUUM")
    d.close()
    s.close()
    return {"tables": len(tables), "rows": n_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--keep-raw", action="store_true", help="keep the original HF sqlite files")
    a = ap.parse_args()
    fetch(HF + "finch_dataset.json", FINCH_DIR / "finch_dataset.json")
    fetch(HF + "schemas/database_schemas.yaml", FINCH_DIR / "database_schemas.yaml")
    DB_DIR.mkdir(parents=True, exist_ok=True)
    todo = EVAL_DBS if a.eval_only else list(DBS)
    for db in todo:
        dst = DB_DIR / f"{db.lower()}.sqlite"
        if dst.exists():
            continue
        raw = FINCH_DIR / "raw" / Path(DBS[db]).name
        fetch(HF + RAW + DBS[db], raw)
        info = convert(raw, dst)
        log.info("%-30s %3d tables %9d rows -> %s", db, info["tables"], info["rows"], dst.name)
        if not a.keep_raw:
            raw.unlink()
    log.info("skipped (size): %s", SKIPPED)


if __name__ == "__main__":
    main()
