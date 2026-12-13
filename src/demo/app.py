"""FinDAR-SQL live demo (Streamlit).

  streamlit run src/demo/app.py         (or: run.sh demo / run.bat demo)

The user never picks a database. Seven real finance databases from the FINCH benchmark (BIRD and Spider) are
loaded together; for every question module M0 (database routing) finds the database, then M1-M5 write and check
the SQL. Tabs:
  1. Explore the data      - every database, its tables, keys, a schema diagram and the data itself
  2. Ask a question        - plain-English question (or an example); the system decides the database and how
                             difficult the question is; full walk-through
  3. Examiner              - type SQL (its database is detected from the tables it names), then the same in English
  4. Evaluation            - read from results/ at runtime (nothing is hard-coded)
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _launched_by_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:   # a Python without the project's packages
        return False
    return get_script_run_ctx(suppress_warning=True) is not None


if __name__ == "__main__" and not _launched_by_streamlit():
    # started as a plain script (e.g. the VS Code Run button): start the app properly with the project's .venv
    import subprocess
    _root = Path(__file__).resolve().parents[2]
    _py = _root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not _py.exists():
        sys.exit("No .venv found: run the setup in README.md first.")
    try:
        sys.exit(subprocess.call([str(_py), "-m", "streamlit", "run", str(Path(__file__).resolve()),
                                  "--server.address", "localhost"], cwd=_root))
    except KeyboardInterrupt:
        sys.exit(0)

import pandas as pd
import psutil
import streamlit as st

from src.finch import SPLIT_DIR as FINCH_SPLITS, db_path
from src.llm.client import LLMClient
from src.llm.server import start_server
from src.pipeline import FinDARPipeline, apply_overrides
from src.retrieval.db_router import DatabaseRouter, answer_auto
from src.schema.catalog import load_catalog, qid
from src.confidence import get_model as get_conf_model
from src.sql.analysis import _norm_val, complexity, extra_columns, has_order_by, results_match
from src.sql.executor import Executor
from src.utils import ROOT, load_tuned_config, read_jsonl, resolve

st.set_page_config(page_title="FinDAR-SQL", layout="wide")
PORT = 8080
# the demo always uses the first model in this list that is installed; FINCH accuracy with the database given
MODELS = [
    "models/base/qwen2.5-coder-3b-instruct-q4_k_m.gguf",                 # untuned 3B, 60.3 %
    "models/finetuned/findar-qwen2.5-coder-1.5b-q4_k_m.gguf",            # synthetic-tuned 1.5B, 55.9 %
    "models/base/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",               # untuned 1.5B, 53.4 %
    "models/finetuned/findar-finch-qwen2.5-coder-1.5b-q4_k_m.gguf",      # FINCH-tuned 1.5B, 52.7 %
]
ABOUT = {
    "financial": ("BIRD", "Czech bank (PKDD'99): clients, accounts, loans, cards, 1 M transactions; Czech value codes"),
    "debit_card_specializing": ("BIRD", "Fuel-card company: gas stations, customers by segment and currency, card transactions"),
    "customers_and_orders": ("Spider", "Shop: customers, addresses, products, orders and order items"),
    "e_commerce": ("Spider", "Online store: customers, payment methods, orders, invoices, shipments"),
    "real_estate_rentals": ("Spider", "Rental platform: properties, rooms, photos, users and their searches"),
    "restaurant_bills": ("Spider", "Restaurant chain: branches, customers and their bills"),
    "real_estate_properties": ("Spider", "Property listings: property types, features, prices"),
}
CFG0 = load_tuned_config()
DBS = [d for d in CFG0["routing"]["databases"] if db_path(d).exists()]


# ------------------------------------------------------------------ cached resources
@st.cache_data(show_spinner=False)
def benchmark() -> list[dict]:
    p = FINCH_SPLITS / "eval.jsonl"
    return read_jsonl(p) if p.exists() else []


def server_for(gguf: str) -> None:
    """Make sure the llama-server on PORT is serving this model; replace it if it holds another one."""
    old = [p for p in psutil.process_iter(["name", "cmdline"])
           if "llama-server" in (p.info["name"] or "") and str(PORT) in (p.info["cmdline"] or [])]
    if LLMClient(CFG0, backend="local", base_url=f"http://127.0.0.1:{PORT}/v1").healthy():
        if not old or any(Path(gguf).name == Path(x).name for p in old for x in p.info["cmdline"]):
            return  # the right model, or a server that was not started on this machine's command line
    for p in old:
        p.terminate()
    psutil.wait_procs(old, timeout=15)
    start_server(gguf, port=PORT, ctx=8192, log_name="llama_demo.log")


@st.cache_resource(show_spinner="Loading the databases and building the search indexes (first time only)...")
def system(ov_json: str):
    """One pipeline per database (shared indexes) + the M0 router over all of them."""
    cfg = apply_overrides(CFG0, json.loads(ov_json))
    pipes = {d: FinDARPipeline(apply_overrides(cfg, {"database": str(db_path(d))})) for d in DBS}
    return pipes, DatabaseRouter(pipes, cfg)


@st.cache_resource(show_spinner=False)
def executor(db: str) -> Executor:
    return Executor(db_path(db), max_rows=1_000_000, timeout_ms=60000)


@st.cache_data(show_spinner=False)
def table_overview(db: str) -> pd.DataFrame:
    cat = load_catalog(str(db_path(db)))
    ex_ = executor(db)
    return pd.DataFrame([{"table": t.name, "rows": ex_.run(f"SELECT COUNT(*) FROM {qid(t.name)}").rows[0][0],
                          "columns": len(t.columns), "primary key": ", ".join(c.name for c in t.columns if c.pk),
                          "foreign keys": ", ".join(f"{c.name} -> {c.fk[0]}.{c.fk[1]}" for c in t.columns if c.fk),
                          "description": t.desc} for t in cat.tables.values()])


# table header colours for the highlighted diagram
C_USED, C_RETR, C_FK, C_OTHER, C_PLAIN = "#c0392b", "#2e7d32", "#b8860b", "#b0b0b0", "#1f4e79"


def schema_dot(db: str, retrieved: list[str] | None = None, fk_added: list[str] | None = None,
               used: set[str] | None = None, used_cols: set[str] | None = None) -> str:
    """Schema diagram. Without arguments: every table in one colour (Explore tab). With the outcome of a question:
    tables used by the SQL (red), retrieved but unused (green), bridge tables added by FK closure (amber), the rest
    grey; FK links between used tables and columns used by the SQL are highlighted."""
    cat = load_catalog(str(db_path(db)))
    hl = retrieved is not None
    retrieved, fk_added, used, used_cols = set(retrieved or []), set(fk_added or []), used or set(), used_cols or set()
    dark = st.context.theme.type != "light"   # white text on the dark theme, black on the light one
    text, dim, border = ("#ffffff", "#c8c8c8", "#8a8a8a") if dark else ("#000000", "#888888", "#000000")
    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; node [shape=plaintext, fontname="Helvetica", fontsize=10, '
             f'fontcolor="{text}", color="{border}"];']
    for t in cat.tables.values():
        if not hl:
            head = C_PLAIN
        else:
            head = C_USED if t.name in used else C_FK if t.name in fk_added else C_RETR if t.name in retrieved else C_OTHER
        cols = t.columns if not hl or t.name in used or t.name in retrieved else [c for c in t.columns if c.pk or c.fk]
        rows = ""
        for c in cols[:14]:
            hit = f"{t.name}.{c.name}" in used_cols
            name = f"<b>{c.name}</b>" if hit else c.name
            bg = f' bgcolor="{"#7b241c" if dark else "#fde2df"}"' if hit else ""
            rows += (f'<tr><td align="left" port="{c.name}"{bg}>{"&#128273; " if c.pk else ""}{name}'
                     f'<font color="{dim}"> {(c.type or "").lower()}</font></td></tr>')
        more = f'<tr><td align="left"><font color="{dim}">+{len(cols) - 14} more</font></td></tr>' if len(cols) > 14 else ""
        lines.append(f'"{t.name}" [label=<<table border="0" cellborder="1" cellspacing="0" cellpadding="3">'
                     f'<tr><td bgcolor="{head}"><font color="white"><b>{t.name}</b></font></td></tr>{rows}{more}</table>>];')
    shown = {t.name: {c.name for c in (t.columns if not hl or t.name in used or t.name in retrieved
                                        else [c for c in t.columns if c.pk or c.fk])[:14]} for t in cat.tables.values()}
    for t in cat.tables.values():
        for c in t.columns:
            if c.fk and c.fk[0] in cat.tables:
                a = f'"{t.name}":"{c.name}"' if c.name in shown[t.name] else f'"{t.name}"'
                b = f'"{c.fk[0]}":"{c.fk[1]}"' if c.fk[1] in shown[c.fk[0]] else f'"{c.fk[0]}"'
                join = hl and t.name in used and c.fk[0] in used
                style = f'color="{C_USED}", penwidth=2.6' if join else ('color="#d0d0d0"' if hl else 'color="#5b8fc7"')
                lines.append(f"{a} -> {b} [{style}, arrowsize=0.6];")
    return "\n".join(lines + ["}"])


# Diagram zoom, entirely in the browser: the buttons, a trackpad pinch (Chrome / Edge / Firefox send it as ctrl + wheel,
# Safari as gesture events) and ctrl + mouse wheel. The level is the CSS variable --zoom on each diagram's container.
ZOOM_HTML = """
<style>
[class*="st-key-zoom_"] {--zoom: 100;}
[class*="st-key-zoombox_"] {overflow: auto; max-height: 75vh; display: block; overscroll-behavior-x: contain;}
[class*="st-key-zoombox_"] [data-testid="stGraphVizChart"] {overflow: visible;}
[class*="st-key-zoombox_"] [data-testid="stGraphVizChart"] svg
  {width: calc(var(--zoom) * 1%) !important; height: auto !important; max-width: none !important;}
.zoombar button {background: transparent; color: inherit; border: 1px solid #8a8a8a; border-radius: 8px; padding: 4px 12px;
  margin-right: 8px; cursor: pointer; font: inherit;}
.zoombar button:hover {border-color: #ff4b4b; color: #ff4b4b;}
.zoombar .level::after {counter-reset: z var(--zoom); content: counter(z) " %";}
.zoombar .hint {opacity: 0.65; margin-left: 12px; font-size: 0.85em;}
</style>
<script>
if (!window.findarZoom) {
  window.findarZoom = true;
  const root = e => e.target.closest && e.target.closest('[class*="st-key-zoom_"]');
  const box = e => e.target.closest && e.target.closest('[class*="st-key-zoombox_"]');
  const level = r => r.findarLevel || 100;
  // set the level and keep the point (x, y) of the diagram where it is on the screen
  const zoom = (r, value, x, y) => {
    const b = r.querySelector('[class*="st-key-zoombox_"]'), svg = b && b.querySelector('[data-testid="stGraphVizChart"] svg');
    if (!svg) return;
    const f = b.getBoundingClientRect(), o = svg.getBoundingClientRect();
    if (x === undefined) { x = f.left + f.width / 2; y = f.top + f.height / 2; }
    const u = (x - o.left) / o.width, v = (y - o.top) / o.height;
    r.findarLevel = Math.min(400, Math.max(50, value));
    r.style.setProperty('--zoom', Math.round(r.findarLevel));
    const n = svg.getBoundingClientRect();
    b.scrollLeft += n.left + u * n.width - x;
    b.scrollTop += n.top + v * n.height - y;
  };
  document.addEventListener('click', e => {
    const k = e.target.closest && e.target.closest('.zoombar button'), r = k && root(e);
    if (!r) return;
    const d = k.classList.contains('in') ? 25 : k.classList.contains('out') ? -25 : 0;
    zoom(r, d ? level(r) + d : 100);
  });
  document.addEventListener('wheel', e => {
    if (!e.ctrlKey || !box(e)) return;
    e.preventDefault();   // zoom the diagram, not the page
    const d = Math.max(-25, Math.min(25, e.deltaY));
    zoom(root(e), level(root(e)) * Math.exp(-d * 0.01), e.clientX, e.clientY);
  }, {passive: false, capture: true});
  let start = 100;
  document.addEventListener('gesturestart', e => { if (box(e)) { e.preventDefault(); start = level(root(e)); } }, {passive: false});
  document.addEventListener('gesturechange', e => {
    if (box(e)) { e.preventDefault(); zoom(root(e), start * e.scale, e.clientX, e.clientY); }
  }, {passive: false});
}
</script>"""


def zoomable(dot: str, key: str) -> None:
    """Schema diagram with zoom buttons and pinch zoom; when it is larger than its frame, scroll to move around."""
    with st.container(key=f"zoom_{key}"):
        st.html('<div class="zoombar"><button type="button" class="out">&minus; Zoom out</button>'
                '<button type="button" class="in">+ Zoom in</button><button type="button" class="reset">Reset</button>'
                '<span class="level"></span><span class="hint">or pinch on the diagram</span></div>')
        with st.container(key=f"zoombox_{key}"):
            st.graphviz_chart(dot, width="stretch")


def sql_usage(sql: str, db: str) -> tuple[set[str], set[str]]:
    """Tables and table.column names the SQL refers to (aliases resolved)."""
    from src.sql.analysis import referenced

    try:
        return referenced(sql, load_catalog(str(db_path(db))))
    except Exception:  # noqa: BLE001 - unparsable SQL: nothing highlighted
        return set(), set()


def frame(cols: list[str], rows: list[tuple]) -> pd.DataFrame:
    """DataFrame with unique column labels (SELECT a.city, b.city would otherwise break the table widget)."""
    seen: dict[str, int] = {}
    names = []
    for c in cols:
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    return pd.DataFrame([list(r) for r in rows], columns=names)


def db_for_sql(sql: str) -> tuple[str | None, list[str]]:
    """Find the database a hand-written query belongs to: the one whose schema holds the most of the tables and
    columns it names, among those where it actually executes."""
    from src.sql.analysis import referenced

    cands = []
    for d in DBS:
        cat = load_catalog(str(db_path(d)))
        try:
            t, c = referenced(sql, cat)
        except Exception:  # noqa: BLE001 - unparsable: score 0
            t, c = set(), set()
        cands.append((len(t & set(cat.tables)) + 0.5 * len(c), d))
    cands.sort(reverse=True)
    for _, d in cands:
        if executor(d).run(sql.rstrip(";"), max_rows=1).ok:
            return d, [x for _, x in cands]
    return None, [x for _, x in cands]


# ------------------------------------------------------------------ fixed settings (no sidebar: nothing to choose)
# every module is always on; the memory is the one built automatically from the data
OV = {"memory.enabled": True, "memory.source": "auto", "values.enabled": True, "correction.enabled": True,
      "retrieval.method": "hybrid", "explain.enabled": True}
ASK_RATIO = CFG0["routing"].get("ask_ratio", 0.985)
backend = CFG0["llm"]["backend"]   # local, unless configs/config.yaml or FINDAR_BACKEND says hosted
gguf = next((str(resolve(m)) for m in MODELS if resolve(m).exists()), None)
st.markdown("### FinDAR-SQL")
st.caption("Finance Domain-Adaptive Text-to-SQL with Schema Retrieval"
           + (", running fully on this laptop" if backend == "local" else ""))
# loading messages get a fixed slot: if they came and went at page level, the tabs would jump back to the first one
NOTICE = st.container()
with NOTICE:
    st.html(ZOOM_HTML, unsafe_allow_javascript=True)
    PIPES, ROUTER = system(json.dumps(OV, sort_keys=True))

llm, problem = None, ""
if backend == "hosted":
    try:
        llm = LLMClient(apply_overrides(CFG0, OV), backend="hosted")
    except RuntimeError as e:
        problem = str(e)
elif gguf is None:
    problem = "No local model found in models/ (run the setup in README.md)."
else:
    with NOTICE, st.spinner("starting the local model server (first time ~10 s)..."):
        server_for(gguf)
    llm = LLMClient(apply_overrides(CFG0, OV), backend="local", base_url=f"http://127.0.0.1:{PORT}/v1")
    if not llm.healthy():
        problem = "The local model server is not reachable: stop the demo (Ctrl+C) and start it again."
for p in PIPES.values():
    p.llm = llm
if problem:
    NOTICE.error(problem)

tab_data, tab_ask, tab_check, tab_eval = st.tabs(
    ["1. Explore the data", "2. Ask a question", "3. Examiner: SQL vs text-to-SQL", "4. Evaluation"])

# ------------------------------------------------------------------ 1. explore
with tab_data:
    bench = benchmark()
    nq = Counter(r["db_id"] for r in bench)
    summary = []
    for d in DBS:
        ov_ = table_overview(d)
        summary.append({"database": d, "source": ABOUT.get(d, ("", ""))[0], "tables": len(ov_),
                        "rows": int(ov_["rows"].sum()), "foreign keys": sum(bool(x) for x in ov_["foreign keys"]),
                        "benchmark questions": nq.get(d, 0), "what it holds": ABOUT.get(d, ("", ""))[1]})
    sm = pd.DataFrame(summary)
    st.subheader(f"{len(DBS)} real finance databases, {int(sm['tables'].sum())} tables, {int(sm['rows'].sum()):,} rows")
    st.caption("From the FINCH finance text-to-SQL benchmark (finance subsets of BIRD and Spider). None of them, and "
               "none of their questions, was used to train the model. Text comparisons are case-insensitive "
               "(FINCH stores its SQL lower-cased).")
    st.dataframe(sm, width="stretch", hide_index=True)
    for d, tab in zip(DBS, st.tabs(DBS)):
        with tab:
            cat = load_catalog(str(db_path(d)))
            ov_ = table_overview(d)
            st.markdown(f"**{d}** ({ABOUT.get(d, ('', ''))[0]}): {ABOUT.get(d, ('', ''))[1]}")
            with st.expander("Schema diagram (tables, keys and foreign-key links)", expanded=False):
                zoomable(schema_dot(d), f"db_{d}")
            st.dataframe(ov_, width="stretch", hide_index=True)
            tname = st.selectbox("Table", list(cat.tables), key=f"tbl_{d}")
            t = cat.tables[tname]
            cA, cB = st.columns([2, 3])
            with cA:
                st.markdown(f"`{t.name}`: {t.desc}  \nPrimary key: `({', '.join(c.name for c in t.columns if c.pk)})`")
                st.dataframe(pd.DataFrame({"column": [c.name for c in t.columns], "type": [c.type for c in t.columns],
                                           "key": [" ".join(k for k in ("PK" if c.pk else "", f"FK -> {c.fk[0]}.{c.fk[1]}" if c.fk else "") if k)
                                                   for c in t.columns],
                                           "description": [c.desc for c in t.columns]}), width="stretch", hide_index=True)
                refs = [f"{o.name}.{c.name}" for o in cat.tables.values() for c in o.columns if c.fk and c.fk[0] == t.name]
                st.caption("Referenced by: " + (", ".join(refs) if refs else "no other table"))
            with cB:
                n_show = st.slider("Rows to show", 5, 100, 20, 5, key=f"n_{d}")
                r = executor(d).run(f"SELECT * FROM {qid(t.name)} LIMIT {n_show}")
                st.caption(f"First {len(r.rows)} of {int(ov_.set_index('table').loc[t.name, 'rows']):,} rows")
                st.dataframe(frame(r.columns, r.rows), width="stretch", hide_index=True)
                col = st.selectbox("Most frequent values of a column", [c.name for c in t.columns], key=f"col_{d}")
                dd = executor(d).run(f"SELECT {qid(col)}, COUNT(*) AS n FROM {qid(t.name)} GROUP BY {qid(col)} ORDER BY n DESC LIMIT 25")
                st.dataframe(frame(dd.columns, dd.rows), width="stretch", hide_index=True)


# ------------------------------------------------------------------ 2. ask
def show_routes(routes, chosen: str, tried: list[str], clarified: bool = False) -> None:
    st.markdown("**M0 database routing** (which database is this question about?)")
    df = pd.DataFrame({"database": [r.db for r in routes], "confidence %": [round(100 * r.confidence, 1) for r in routes],
                       "best-matching tables": [", ".join(r.tables) for r in routes],
                       "evidence": ["; ".join(r.evidence[:3]) for r in routes]})
    st.dataframe(df, width="stretch", hide_index=True)
    note = f"Answered on **{chosen}**"
    if clarified:
        note += " (you chose it when the system asked)"
    elif len(tried) > 1:
        note += f" (first tried {tried[0]}: no usable result, so the runner-up was tried; execution-guided fallback)"
    st.caption(note)


def unsure(routes) -> bool:
    return len(routes) > 1 and routes[1].score >= ASK_RATIO * routes[0].score


def render_answer(a: dict, chosen: dict | None) -> None:
    tr, db = a["tr"], a["db"]
    c1, c2 = st.columns([3, 2])
    with c1:
        if tr.explanation:
            st.markdown(f"**In plain English:** {tr.explanation}")
        if tr.confidence is not None:
            if tr.confidence_level == "high":
                st.success("**Confidence: HIGH.** The checks found no warning sign.")
            else:
                why_c = "; ".join(tr.confidence_reasons) or "several weak signals together"
                st.warning(f"**Please double-check this answer**: {why_c}.")
            cm = get_conf_model()
            if cm is not None:
                note = f"Confidence score {tr.confidence:.2f}; answers scoring {cm.threshold:.2f} or more count as high confidence."
                cj = ROOT / "results" / "confidence.json"
                if cj.exists():
                    sel = json.loads(cj.read_text())["selective"]
                    note += (f" On the {json.loads(cj.read_text())['n_test']} test questions, {100 * sel['accuracy_high']:.0f} % of high-confidence "
                             f"answers were right and {100 * sel['wrong_flagged']:.0f} % of wrong answers were flagged.")
                st.caption(note)
        if tr.sql:
            lvl, why = complexity(tr.sql)
            st.info(f"**Difficulty (decided by the system): {lvl.upper()}**: the query " + "; ".join(why) + ".")
        st.markdown(f"**Generated SQL** (database: `{db}`)")
        st.code(tr.sql or "(no SQL)", language="sql")
        if tr.ok:
            st.success(f"{len(tr.rows)} row(s)")
            st.dataframe(frame(tr.columns, tr.rows[:500]), width="stretch", hide_index=True)
        else:
            st.error(tr.error or "query did not produce a valid result")
        if chosen and a["q"] == chosen["question"]:
            gx = executor(chosen["db_id"])
            g = gx.run(chosen["sql"])
            p_ = gx.run(tr.sql) if tr.sql else None
            ok = bool(db == chosen["db_id"] and tr.ok and g.ok and p_ is not None and p_.ok
                      and results_match(g.rows, p_.rows, has_order_by(chosen["sql"])))
            route_msg = "right database" if db == chosen["db_id"] else f"wrong database (it belongs to {chosen['db_id']})"
            tail = (", same result as FINCH's gold SQL" if ok else
                    (", but the result differs from FINCH's gold SQL" if db == chosen["db_id"] else ""))
            extra = (extra_columns(g.rows, p_.rows, has_order_by(chosen["sql"]))
                     if not ok and db == chosen["db_id"] and tr.ok and g.ok and p_ is not None and p_.ok else None)
            if extra:
                st.warning("Benchmark check: **expected result found, plus extra column(s)** "
                           f"({', '.join(p_.columns[j] for j in extra)}). FINCH's gold SQL does not return "
                           "them, so the strict rule used in the paper counts this answer as not correct.")
            else:
                (st.success if ok else st.error)(f"Benchmark check: {'CORRECT' if ok else 'NOT CORRECT'}: {route_msg}{tail}")
            with st.expander("Gold SQL (FINCH)"):
                st.code(chosen["sql"], language="sql")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("total time", f"{a['wall']:.1f} s")
        m2.metric("context build", f"{tr.latency.get('context_s', 0):.2f} s")
        m3.metric("LLM calls", tr.n_llm_calls)
        m4.metric("prompt tokens", tr.prompt_tokens)
    with c2:
        show_routes(a["routes"], db, a["tried"], a.get("clarified", False))
        cat = PIPES[db].cat
        st.markdown(f"**M2 retrieved tables** ({len(tr.tables)} of {len(cat.tables)} in {db})")
        st.dataframe(pd.DataFrame({"table": tr.tables, "score": [tr.table_scores.get(t, None) for t in tr.tables],
                                   "added by FK-closure": [t in tr.fk_added for t in tr.tables]}),
                     width="stretch", hide_index=True)
        st.markdown("**M1 knowledge memory hits**")
        if tr.memory:
            for h in tr.memory:
                st.markdown(f"- `{h['id']}` (matched *{h['matched']}*): {h['rule'] or ''}")
        else:
            st.caption("none")
        st.markdown("**M3 value hints**")
        st.write(tr.values or "none")
        st.markdown("**M5 self-correction trace**")
        for s in tr.steps:
            icon = "OK" if s.get("exec_ok") and not s.get("feedback") else "repair"
            st.markdown(f"- round {s.get('round', s.get('cand'))} [{icon}] {s.get('feedback', '')}")
            if s.get("feedback"):
                st.code(s.get("sql", ""), language="sql")
    # where the answer came from, on the schema itself
    used, used_cols = sql_usage(tr.sql, db) if tr.sql else (set(), set())
    st.markdown(f"**Path through the `{db}` schema**")
    st.markdown(f'<span style="color:{C_USED}">&#9632;</span> used by the SQL &nbsp; '
                f'<span style="color:{C_RETR}">&#9632;</span> retrieved, not used &nbsp; '
                f'<span style="color:{C_FK}">&#9632;</span> bridge table added by FK closure &nbsp; '
                f'<span style="color:{C_OTHER}">&#9632;</span> not retrieved &nbsp; '
                f'<b style="color:{C_USED}">thick red link</b> = join used &nbsp; '
                f'<span style="background:{C_USED}; color:white">&nbsp;column&nbsp;</span> = column used', unsafe_allow_html=True)
    missed = sorted(used - set(tr.tables))
    if missed:
        st.caption("The SQL also uses " + ", ".join(missed) + ", which retrieval did not put in the prompt.")
    zoomable(schema_dot(db, tr.tables, tr.fk_added, used, used_cols), "answer")


with tab_ask:
    S = st.session_state
    st.subheader("Ask in plain English: the system finds the database, the tables and the values itself")
    st.caption("Type a question as you would ask a colleague. No SQL and no database name needed: the system picks "
               "the database, writes the SQL, runs it, shows the answer and tells you how difficult the question was.")
    box = st.container()  # the question box is drawn above the optional examples
    qs = benchmark()
    with st.expander("No idea what to ask? Pick an example question"):
        pick = st.selectbox(f"Example questions ({len(qs)}, from the FINCH benchmark)", [None] + list(range(len(qs))),
                            format_func=lambda i: "(none: I type my own)" if i is None else qs[i]["question"])
    chosen = qs[pick] if pick is not None else None
    with box:
        q = st.text_input("Your question", value=chosen["question"] if chosen else "",
                          placeholder="e.g. How many clients are there in each region?").strip()

    def run_on(db_or_none, routes, clarified=False):
        t0 = time.perf_counter()
        try:
            if db_or_none:
                tr, db, tried = PIPES[db_or_none].answer(q), db_or_none, [db_or_none]
            else:
                tr, db, routes, tried = answer_auto(ROUTER, PIPES, q, CFG0["routing"].get("fallback_margin", 0.9))
        except Exception as e:  # noqa: BLE001 - shown to the presenter
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        S["ans"] = {"q": q, "tr": tr, "db": db, "routes": routes, "tried": tried, "clarified": clarified,
                    "wall": time.perf_counter() - t0}
        S.pop("pending", None)

    if st.button("Generate SQL", type="primary", disabled=llm is None or not q):
        S.pop("ans", None)
        routes = ROUTER.route(q)
        if unsure(routes):
            S["pending"] = {"q": q, "routes": routes}
        else:
            run_on(None, routes)
    pend = S.get("pending")
    if pend and pend["q"] == q:
        r0, r1 = pend["routes"][0], pend["routes"][1]
        st.warning(f"**Which database do you mean?** The question fits two databases almost equally well "
                   f"({100 * r0.confidence:.0f}% vs {100 * r1.confidence:.0f}% confidence).")
        b1, b2, b3 = st.columns(3)
        if b1.button(f"{r0.db}: {ABOUT.get(r0.db, ('', ''))[1][:60]}", key="ask_a"):
            run_on(r0.db, pend["routes"], clarified=True)
        if b2.button(f"{r1.db}: {ABOUT.get(r1.db, ('', ''))[1][:60]}", key="ask_b"):
            run_on(r1.db, pend["routes"], clarified=True)
        if b3.button("Don't know: let the system decide", key="ask_c"):
            run_on(None, pend["routes"])
        if "ans" not in S:
            st.caption("This is module M0 asking back: on the benchmark, the router asks for about 1 question in 5 "
                       "and is then wrong about half the time if it guesses (results/clarify.md).")
    a = S.get("ans")
    if a and a["q"] == q:
        render_answer(a, chosen)


# ------------------------------------------------------------------ 3. examiner
def show_result(res, label: str) -> None:
    if res is None:
        return
    if not res.ok:
        st.error(f"{label}: {res.error}")
        return
    st.markdown(f"**{label}: {len(res.rows):,} row(s) x {len(res.columns)} column(s)**"
                + (" (first 500 shown)" if len(res.rows) > 500 else ""))
    st.dataframe(frame(res.columns, res.rows[:500]), width="stretch", hide_index=True)


with tab_check:
    S = st.session_state
    st.subheader("Examiner mode: write SQL, then ask the same thing in English")
    st.markdown("**Step 1. Write the SQL yourself** (SQLite, read-only: only SELECT / WITH run). "
                "You don't say which database: it is detected from the tables your query names.")
    ref_sql = st.text_area("Your SQL", height=150, key="ref_sql_box",
                           placeholder="SELECT a2, COUNT(*) FROM client JOIN district USING (district_id) GROUP BY a2 ORDER BY 2 DESC LIMIT 5;")
    if st.button("Run SQL", disabled=not ref_sql.strip()):
        d, _ = db_for_sql(ref_sql.strip())
        S["ref"] = (ref_sql.strip(), executor(d).run(ref_sql.strip().rstrip(";")) if d else
                    executor(DBS[0]).run(ref_sql.strip().rstrip(";")), d)
        S.pop("nl", None)
    if "ref" in S:
        st.caption(f"Detected database: **{S['ref'][2]}**" if S["ref"][2] else "No database runs this query.")
        show_result(S["ref"][1], "Your result")

    st.divider()
    st.markdown("**Step 2. Ask the same question in English** (the model never sees your SQL or the database name)")
    nl_q = st.text_input("Question in English", key="nl_box",
                         placeholder="Which 5 districts have the most clients, and how many clients does each have?")
    if st.button("Generate SQL from the question", type="primary", disabled=llm is None or not nl_q.strip()):
        with st.spinner("FinDAR-SQL is working (a few seconds on this laptop)..."):
            t0 = time.perf_counter()
            tr, db, routes, tried = answer_auto(ROUTER, PIPES, nl_q.strip(), CFG0["routing"].get("fallback_margin", 0.9))
            S["nl"] = {"q": nl_q.strip(), "sql": tr.sql or "", "secs": time.perf_counter() - t0, "tables": tr.tables, "db": db,
                       "rounds": len(tr.steps), "res": executor(db).run(tr.sql.rstrip(";")) if tr.sql else None}
    if "nl" in S:
        nl = S["nl"]
        st.caption(f"{nl['secs']:.1f} s; database chosen: {nl['db']}; tables used: {', '.join(nl['tables'])}; "
                   f"generation rounds: {nl['rounds']}")
        st.code(nl["sql"] or "(no SQL produced)", language="sql")
        show_result(nl["res"], "Model's result")

    st.divider()
    st.markdown("**Step 3. Verdict** (execution accuracy, the rule behind every accuracy number in the paper)")
    a = S.get("ref", (None, None, None))[1]
    b = S.get("nl", {}).get("res")
    if a is None or b is None:
        st.caption("Run step 1 and step 2 first.")
    elif S["ref"][2] and S["nl"]["db"] != S["ref"][2]:
        st.error(f"NOT CORRECT: the model answered on {S['nl']['db']}, your query runs on {S['ref'][2]}.")
    elif not a.ok or not b.ok:
        st.error("NOT CORRECT: " + ("your query failed" if not a.ok else "the model's SQL did not execute"))
    else:
        order = has_order_by(S["ref"][0])
        same = results_match(a.rows, b.rows, order)
        extra = None if same else extra_columns(a.rows, b.rows, order)
        if extra:
            st.info(f"The model's result holds your result plus extra column(s): {', '.join(b.columns[j] for j in extra)}. "
                    "The strict rule still counts it as not correct.")
        (st.success if same else st.warning if extra else st.error)(
            ("CORRECT (results match)" if same else "NOT CORRECT (results differ)")
            + f": yours {len(a.rows):,} rows x {len(a.columns)} cols, model's {len(b.rows):,} rows x {len(b.columns)} cols."
            + (" Row order was also compared because your SQL has ORDER BY." if order else ""))
        if not same:
            ka = Counter(tuple(sorted((_norm_val(x) for x in r), key=lambda z: (str(type(z)), str(z)))) for r in a.rows)
            kb = Counter(tuple(sorted((_norm_val(x) for x in r), key=lambda z: (str(type(z)), str(z)))) for r in b.rows)
            only_a, only_b = list((ka - kb).elements()), list((kb - ka).elements())
            if not only_a and not only_b:
                st.caption("Same rows, but in a different order (your SQL has ORDER BY).")
            else:
                st.caption(f"{len(only_a)} row(s) only in yours, {len(only_b)} only in the model's "
                           "(values shown sorted within each row, as compared):")
                d1, d2 = st.columns(2)
                d1.dataframe(pd.DataFrame([list(x) for x in only_a[:50]]), width="stretch", hide_index=True)
                d2.dataframe(pd.DataFrame([list(x) for x in only_b[:50]]), width="stretch", hide_index=True)
    with st.expander("How the verdict is decided (execution accuracy)"):
        st.markdown(
            "- Both queries are **executed** on the same database and their **results** are compared, not the SQL text. "
            "Two differently written queries are correct if they return the same answer.\n"
            "- Rows are compared as a **multiset**: same rows, same number of duplicates. Row order counts only if "
            "your (reference) SQL has ORDER BY.\n"
            "- **Column order is ignored** (values inside each row are compared as a sorted tuple), but the **set of "
            "columns must match**. Selecting an extra column (e.g. an ID) makes the results differ.\n"
            "- Real numbers are rounded to 4 decimals before comparing.\n"
            "- If the model picked a different database than the one your SQL runs on, the answer is not correct.")

# ------------------------------------------------------------------ 4. evaluation
with tab_eval:
    st.subheader("Evaluation results (read from results/ at runtime)")
    rep_p = ROOT / "results" / "finch_report.json"
    if rep_p.exists():
        rep = json.loads(rep_p.read_text())
        st.markdown("**FINCH benchmark**: 438 questions on the 7 databases above, none used for training; "
                    "execution accuracy (EX, %). `_auto` systems are not told the database.")
        rows = []
        for n, s_ in rep["systems"].items():
            rows.append({"system": n, "what it is": s_["label"], "EX %": round(100 * s_["ex"], 1),
                         "95% CI": f"{100 * s_['ci95'][0]:.1f}-{100 * s_['ci95'][1]:.1f}",
                         **{f"{k} %": round(100 * v["ex"], 1) for k, v in s_["by_difficulty"].items()},
                         **{f"{k.upper() if k == 'bird' else k.title()} %": round(100 * v["ex"], 1) for k, v in s_["by_source"].items()},
                         "routing %": round(100 * s_["routing_acc"], 1) if s_.get("routing_acc") is not None else None,
                         "s / question": round(s_["latency_s"], 2)})
        st.dataframe(pd.DataFrame(rows).sort_values("EX %", ascending=False), width="stretch", hide_index=True)
        st.markdown("**Paired significance tests** (exact McNemar; p < 0.05 means the difference is not chance)")
        st.dataframe(pd.DataFrame([{"A": p["a"], "B": p["b"], "EX A %": round(100 * p["ex_a"], 1), "EX B %": round(100 * p["ex_b"], 1),
                                    "p": f"{p['p']:.3g}"} for p in rep["pairs"]]), width="stretch", hide_index=True)
    else:
        st.info("No FINCH results yet: ./run.sh finch-baselines, then ./run.sh finch-report")
    rt_p = ROOT / "results" / "routing.json"
    if rt_p.exists():
        rt = json.loads(rt_p.read_text())
        t_ = rt["test"]
        st.markdown(f"**M0 database routing**: right database first for **{100 * t_['top1']:.1f}%** of the 438 questions, "
                    f"in the top two for {100 * t_['top2']:.1f}%, in {t_['latency_ms']:.0f} ms (weights tuned on training databases only)")
        st.dataframe(pd.DataFrame([{"setting": k, "top-1 %": round(100 * v["top1"], 1), "top-2 %": round(100 * v["top2"], 1)}
                                   for k, v in {"full router": t_, **rt["ablations"]}.items()]), width="stretch", hide_index=True)
    imgs = sorted((ROOT / "docs" / "figures").glob("*.png")) + sorted((ROOT / "results" / "training").glob("*/loss_curve.png"))
    for img in imgs:
        st.image(str(img), caption=str(img.relative_to(ROOT)))
