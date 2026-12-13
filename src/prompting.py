"""Prompt construction shared by inference AND fine-tuning (identical format avoids
train/inference mismatch, which is the point of retrieval-aware fine-tuning)."""
from __future__ import annotations

SYSTEM = ("You are an expert SQLite analyst for a retail bank. Write one correct SQLite SELECT query that answers "
          "the question using only the given tables and columns. Output only the SQL, no explanation.")
# FINCH databases (banking, payments, accounting, funds, stocks, retail finance)
SYSTEM_FINCH = ("You are an expert SQLite analyst for financial databases. Write one correct SQLite SELECT query that "
                "answers the question using only the given tables and columns. Output only the SQL, no explanation.")


def user_prompt(question: str, schema_text: str, rules: list[str] | None = None, values: list[str] | None = None) -> str:
    parts = ["### Database schema (SQLite)", schema_text]
    if rules:
        parts += ["### Domain knowledge", "\n".join(f"- {r}" for r in rules)]
    if values:
        parts += ["### Matching values in the database", "\n".join(f"- {v}" for v in values)]
    parts += ["### Question", question.strip(), "### SQL"]
    return "\n".join(parts)


def messages(question: str, schema_text: str, rules=None, values=None, system: str | None = None) -> list[dict]:
    return [{"role": "system", "content": system or SYSTEM},
            {"role": "user", "content": user_prompt(question, schema_text, rules, values)}]


def repair_messages(base: list[dict], bad_sql: str, feedback: str) -> list[dict]:
    return base + [
        {"role": "assistant", "content": bad_sql or "(no SQL)"},
        {"role": "user", "content": f"The query above is wrong: {feedback}\nWrite a corrected SQLite SELECT query. Output only the SQL."},
    ]
