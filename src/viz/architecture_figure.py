"""Draw the FinDAR-SQL architecture figure with gap IDs (SVG + PNG for docs, PDF for the paper).

  python -m src.viz.architecture_figure
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.utils import ROOT

OFFLINE = "#e8eef7"
ONLINE = "#eaf5ea"
MODEL = "#fbeedd"
CHECK = "#f6e3e3"
EDGE = "#333333"


def box(ax, x, y, w, h, title, body="", color=ONLINE, gap=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc=color, ec=EDGE, lw=1.1))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=8.6, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.40, body, ha="center", va="top", fontsize=6.9, linespacing=1.25)
    if gap:
        ax.text(x + w - 0.04, y + 0.05, gap, ha="right", va="bottom", fontsize=6.8, weight="bold", color="#8a1c1c",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#8a1c1c", lw=0.7))


def arrow(ax, x0, y0, x1, y1, text="", style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, lw=1.0, color=EDGE, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.07, text, ha="center", va="bottom", fontsize=6.4, style="italic")


def draw():
    W = 12.6
    fig, ax = plt.subplots(figsize=(W, 5.6))
    ax.set_xlim(0, W)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    # lanes
    ax.add_patch(FancyBboxPatch((0.1, 3.95), W - 0.2, 1.55, boxstyle="round,pad=0.0,rounding_size=0.05", fc="#f7f9fc", ec="#9aa7b8", lw=0.8, ls="--"))
    ax.text(0.2, 5.42, "OFFLINE (built once per database; Colab T4 for fine-tuning)", fontsize=7.2, va="top", color="#4a5a70")
    ax.add_patch(FancyBboxPatch((0.1, 0.1), W - 0.2, 3.7, boxstyle="round,pad=0.0,rounding_size=0.05", fc="#fbfdfb", ec="#9ab89a", lw=0.8, ls="--"))
    ax.text(0.2, 0.2, "ONLINE\n(per question,\non a laptop)", fontsize=7.2, va="bottom", color="#4a704a")

    # offline row
    box(ax, 0.3, 4.05, 2.4, 1.2, "Finance databases", "7 FINCH DBs (BIRD + Spider)\n+ data dictionary\n(column meanings, value codes)", OFFLINE)
    box(ax, 2.9, 4.05, 2.3, 1.2, "Knowledge memory", "built automatically from each\nDB + its documentation (<1 s);\nrebuilt when the data change", OFFLINE, "G5")
    box(ax, 5.4, 4.05, 2.3, 1.2, "Schema documents", "table / column docs,\nexpanded identifiers,\nBM25 + bge-small index", OFFLINE)
    box(ax, 7.9, 4.05, 1.9, 1.2, "Value index", "distinct categorical\n& name-like values", OFFLINE)
    box(ax, 10.0, 4.05, 2.4, 1.2, "Retrieval-aware QLoRA", "optional fine-tuning on\nretriever-shaped prompts\n-> GGUF Q4_K_M", MODEL, "G3")

    # online row
    box(ax, 0.3, 2.3, 1.4, 1.1, "Question", "plain English;\nno database\nnamed", "#ffffff")
    box(ax, 1.95, 1.0, 1.95, 2.45, "M0 Database\nrouter", "\nglobal BM25 + dense\nover all DBs, RRF\n+ value evidence\n+ schema-word\ncoverage\n-> ranked DBs (0 LLM)", ONLINE, "G0")
    box(ax, 4.15, 2.25, 1.75, 1.25, "M1 Memory lookup", "pattern match ->\ntables, columns,\nSQL rules (0 LLM)", ONLINE, "G2")
    box(ax, 6.1, 2.25, 1.8, 1.25, "M3 Value\nalignment", "\nfuzzy n-gram ->\nexact values (0 LLM)", ONLINE, "G2")
    box(ax, 4.15, 0.5, 3.75, 1.4, "M2 Hybrid schema retriever",
        "BM25 + dense + memory + value lists, RRF fusion\ndynamic-k by score gap\nFK-closure adds bridge tables  (0 LLM)", ONLINE, "G1")
    box(ax, 8.2, 1.15, 1.85, 1.75, "M4 Local LLM\nQwen2.5-Coder\n1.5B / 3B", "\n\nGGUF Q4_K_M via\nllama.cpp\n(or hosted API)", MODEL, "G3")
    box(ax, 10.35, 2.1, 1.95, 1.4, "M5 Execution-guided\nself-correction", "\nparse -> schema check ->\nread-only exec -> empty\nresult; <=2 repairs", CHECK, "G4")
    box(ax, 10.35, 0.2, 1.95, 1.7, "M6 Explanation\n+ confidence", "\nplain English from the SQL\nalone (1 LLM call); score from\nrepairs, log-prob, router\nmargin, round-trip similarity\n-> answer for the user", CHECK, "G6")

    # arrows offline -> online
    arrow(ax, 1.5, 4.05, 2.6, 3.45, ls="--")
    arrow(ax, 4.05, 4.05, 4.7, 3.5, ls="--")
    arrow(ax, 6.55, 4.05, 6.0, 1.9, ls="--")
    arrow(ax, 8.85, 4.05, 7.0, 3.5, ls="--")
    arrow(ax, 10.4, 4.05, 9.3, 2.9, "weights", ls="--")
    # online flow
    arrow(ax, 1.7, 2.85, 1.95, 2.85)
    arrow(ax, 3.9, 2.85, 4.15, 2.85, "DB")
    arrow(ax, 3.9, 1.3, 4.15, 1.3)
    arrow(ax, 5.0, 2.25, 5.0, 1.9, "tables")
    arrow(ax, 7.0, 2.25, 7.0, 1.9, "tables")
    arrow(ax, 7.9, 1.15, 8.2, 1.6)
    ax.text(8.25, 0.62, "pruned schema\n+ rules + values", ha="left", fontsize=6.4, style="italic")
    arrow(ax, 7.9, 2.85, 8.2, 2.5)
    arrow(ax, 10.05, 2.75, 10.35, 2.75, "SQL")
    arrow(ax, 10.35, 2.2, 10.05, 2.2)
    ax.text(10.2, 2.3, "error\nfeedback", ha="center", fontsize=6.4, style="italic")
    arrow(ax, 11.33, 2.1, 11.33, 1.9)
    ax.plot([10.35, 10.2, 10.2, 3.2], [2.15, 2.15, 0.24, 0.24], ls=":", color="#8a1c1c", lw=1.0)
    ax.add_patch(FancyArrowPatch((3.2, 0.24), (3.2, 1.0), arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#8a1c1c", ls=":"))
    ax.text(6.0, 0.27, "fails & router unsure -> try runner-up database", ha="center", va="bottom", fontsize=6.4, style="italic", color="#8a1c1c")
    fig.text(0.5, 0.005, "Gaps: G0 several databases, user does not name one; G1 schema overload / imprecise table selection; "
             "G2 domain terminology & value grounding; G3 small local model; G4 silent execution failures;\n"
             "G5 knowledge written and kept up to date by hand; G6 a non-expert cannot judge the answer.",
             ha="center", fontsize=6.8)
    return fig


def main() -> None:
    fig = draw()
    outs = [ROOT / "docs" / "figures" / "architecture.svg", ROOT / "docs" / "figures" / "architecture.png"]
    for p in outs:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=220, bbox_inches="tight")
        print("wrote", p)


if __name__ == "__main__":
    main()
