#!/usr/bin/env bash
# FinDAR-SQL task runner (macOS / Linux). Usage: ./run.sh <command>
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"
# Use the llama-server downloaded by setup_mac.sh when llama.cpp is not installed system-wide
LLAMA_BIN=$(find tools/llama-mac -name llama-server -type f 2>/dev/null | head -1 || true)
[ -n "$LLAMA_BIN" ] && export PATH="$(cd "$(dirname "$LLAMA_BIN")" && pwd):$PATH"
cmd="${1:-help}"; shift || true
case "$cmd" in
  setup)
    python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r requirements.txt
    "$PY" -m src.download_models --with-3b "$@"
    command -v llama-server >/dev/null || echo "NOTE: install llama.cpp for the local model:  brew install llama.cpp"
    ;;
  test)        "$PY" -m pytest "$@" ;;
  smoke-train) "$PY" src/train/train.py --smoke ;;
  routing)     "$PY" experiments/route_eval.py ;;      # M0 database-routing accuracy (no LLM)
  eval)        "$PY" experiments/run_eval.py "$@" ;;
  server)      "$PY" -m src.llm.server "$@" ;;
  demo)        "$PY" -m streamlit run src/demo/app.py "$@" ;;
  figure)      "$PY" -m src.viz.architecture_figure ;;
  # ---- FINCH benchmark (Phase D) ----
  finch-data)  # download + convert FINCH DBs, build splits, SFT set, Colab bundle and notebook
    "$PY" -m src.finch.download && "$PY" -m src.finch.make_splits && "$PY" -m src.finch.build_sft \
      && "$PY" -m src.finch.make_notebook ;;
  finch-baselines)  # models that exist before FINCH fine-tuning (base 1.5B, FinBank-tuned 1.5B)
    "$PY" experiments/run_eval.py --systems base_full,ours_base,ft_ours,ft_full --splits finch --out results/finch_runs "$@" ;;
  finch-eval)  # the FINCH-tuned model (models/finetuned/findar-finch-qwen2.5-coder-1.5b-q4_k_m.gguf) + ablations
    "$PY" experiments/run_eval.py --systems finch_ours,finch_full,finch_ours_full,finch_ours_nomem,finch_ours_novals,finch_ours_nocorr --splits finch --out results/finch_runs "$@" \
      && "$PY" experiments/finch_report.py ;;
  finch-auto)  # database NOT given: M0 routing picks it per question
    "$PY" experiments/run_eval.py --systems ft_ours_auto,ours_base_auto,finch_ours_auto --splits finch --out results/finch_runs "$@" \
      && "$PY" experiments/finch_report.py ;;
  finch-ask)   # one FINCH difficulty level, e.g. ./run.sh finch-ask hard
    "$PY" experiments/run_eval.py --systems ft_ours_auto --splits finch --difficulty "${1:-easy}" --out results/finch_runs ;;
  finch-report) "$PY" experiments/finch_report.py ;;
  *) echo "commands: setup [--with-3b] | test | smoke-train | routing | eval [--systems ...] | server [--gguf ...] | demo | figure"
     echo "  FINCH: finch-data | finch-baselines | finch-eval | finch-auto | finch-ask easy|medium|hard | finch-report" ;;
esac
