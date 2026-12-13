"""Headless end-to-end check of the Streamlit demo (not part of the pytest suite: it starts a real model server).

  python tests/demo_check.py
Loads src/demo/app.py with Streamlit's AppTest, asks one FINCH example question of each FINCH level and one typed
question (the database and the difficulty are NOT given: the system decides both), runs a hand-written SQL in the examiner
tab (database detected from the SQL), prints SQL, routing, the benchmark check, errors and peak RAM, then stops
the llama-server it started.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def llama_rss() -> float:
    return sum(p.info["memory_info"].rss for p in psutil.process_iter(["name", "memory_info"])
               if p.info["name"] and "llama-server" in p.info["name"]) / 1e6


def widget(at, kind: str, label_start: str, exact: bool = False):
    def hit(w):
        return w.label == label_start if exact else w.label.startswith(label_start)
    for w in getattr(at.sidebar, kind):
        if hit(w):
            return w
    for w in getattr(at, kind):
        if hit(w):
            return w
    raise KeyError(f"{kind} {label_start!r} not found")


def tab(at, label_start: str):
    return next(t for t in at.tabs if t.label.startswith(label_start))


def ask(at, label: str) -> None:
    t1 = time.perf_counter()
    widget(at, "button", "Generate SQL", exact=True).click().run()
    codes = [c.value for c in tab(at, '2. Ask').code]
    print(f"\n[{label}] wall {time.perf_counter() - t1:.1f} s | SQL: {codes[0] if codes else None}")
    print("  routing:", [m.value for m in tab(at, '2. Ask').markdown if m.value.startswith("**Generated SQL")],
          [c.value for c in tab(at, '2. Ask').caption if c.value.startswith("Answered on")])
    print("  difficulty:", [i.value for i in tab(at, '2. Ask').info])
    print("  plain English:", [m.value[:160] for m in tab(at, '2. Ask').markdown if m.value.startswith("**In plain English")])
    print("  confidence:", [w.value[:160] for w in list(tab(at, '2. Ask').success) + list(tab(at, '2. Ask').warning)
                            if "onfidence" in w.value or "double-check" in w.value])
    print("  confidence note:", [c.value[:200] for c in tab(at, '2. Ask').caption if c.value.startswith("Confidence score")])
    print("  success:", [s.value for s in tab(at, '2. Ask').success], "| errors:", [e.value for e in tab(at, '2. Ask').error],
          "| exceptions:", [e.value for e in at.exception])


def main() -> None:
    at = AppTest.from_file(str(ROOT / "src" / "demo" / "app.py"), default_timeout=300)
    t0 = time.perf_counter()
    at.run()
    print(f"page loaded in {time.perf_counter() - t0:.1f} s; exceptions: {[e.value for e in at.exception]}")
    assert not len(at.sidebar), "the demo has no sidebar: every module is always on and the model is fixed"
    print("model:", [Path(x).name for p in psutil.process_iter(["name", "cmdline"]) if "llama-server" in (p.info["name"] or "")
                     for x in p.info["cmdline"] or [] if x.endswith(".gguf")])
    print("explore tab subheader:", [h.value for h in tab(at, '1. Explore').subheader])
    assert not [r for r in at.radio if r.label == "Query difficulty"], "difficulty must not be asked"
    import json
    rows = [json.loads(x) for x in (ROOT / "data/finch/splits/eval.jsonl").read_text().splitlines()]
    for level in ("easy", "medium", "hard"):
        i = next(k for k, r in enumerate(rows) if r["difficulty"] == level)
        widget(at, "selectbox", "Example questions").set_value(i).run()
        ask(at, f"example (FINCH label {level}): {rows[i]['question'][:90]}")
    widget(at, "selectbox", "Example questions").set_value(None).run()
    tab(at, '2. Ask').text_input[0].set_value("How many clients are there in each region?").run()
    ask(at, "typed: How many clients are there in each region?")
    # M0 asks back on an under-specified question, then answers on the database the user picks
    tab(at, '2. Ask').text_input[0].set_value("How many customers are there?").run()
    widget(at, "button", "Generate SQL", exact=True).click().run()
    print("\nclarify:", [w.value[:80] for w in tab(at, '2. Ask').warning],
          [b.label for b in tab(at, '2. Ask').button if b.key in ("ask_a", "ask_b", "ask_c")])
    btn = next((b for b in tab(at, '2. Ask').button if b.key == "ask_a"), None)
    if btn:
        btn.click().run()
        print("  after choosing:", [c.value for c in tab(at, '2. Ask').code][:1],
              [c.value for c in tab(at, '2. Ask').caption if c.value.startswith("Answered on")],
              "| exceptions:", [e.value for e in at.exception])
    print("  schema path drawn:", len(tab(at, '2. Ask').get("graphviz_chart")) > 0)
    tab(at, '3. Examiner').text_area[0].set_value("SELECT a3, COUNT(*) FROM client JOIN district USING (district_id) GROUP BY a3").run()
    widget(at, "button", "Run SQL", exact=True).click().run()
    print("\nexaminer:", [c.value for c in tab(at, '3. Examiner').caption][:1], "| exceptions:", [e.value for e in at.exception])
    me = psutil.Process().memory_info().rss / 1e6
    print(f"\nRAM: llama-server {llama_rss():.0f} MB + demo process {me:.0f} MB; "
          f"system available {psutil.virtual_memory().available / 1e6:.0f} MB of {psutil.virtual_memory().total / 1e6:.0f} MB")
    for p in psutil.process_iter(["name"]):
        if p.info["name"] and "llama-server" in p.info["name"] and p.cmdline() and "8080" in " ".join(p.cmdline()):
            p.kill()


if __name__ == "__main__":
    main()
