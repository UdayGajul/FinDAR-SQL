@echo off
REM FinDAR-SQL task runner (Windows). Usage: run.bat <command>
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
set CMD=%1
if "%CMD%"=="" set CMD=help
shift
set ARGS=
:collect
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto collect
:run
if /I "%CMD%"=="setup" (
  py -3.12 -m venv .venv || python -m venv .venv
  %PY% -m pip install --upgrade pip
  %PY% -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
  %PY% -m pip install -r requirements.txt
  %PY% -m src.download_models --with-3b %ARGS%
  if not exist tools\llama-win\llama-server.exe echo NOTE: download a llama.cpp Windows CPU build ^(llama-*-bin-win-cpu-x64.zip^) and unzip into tools\llama-win\
  goto :eof
)
if /I "%CMD%"=="test" ( %PY% -m pytest %ARGS% & goto :eof )
if /I "%CMD%"=="smoke-train" ( %PY% src\train\train.py --smoke & goto :eof )
if /I "%CMD%"=="routing" ( %PY% experiments\route_eval.py & goto :eof )
if /I "%CMD%"=="eval" ( %PY% experiments\run_eval.py %ARGS% & goto :eof )
if /I "%CMD%"=="server" ( %PY% -m src.llm.server %ARGS% & goto :eof )
if /I "%CMD%"=="demo" ( %PY% -m streamlit run src\demo\app.py %ARGS% & goto :eof )
if /I "%CMD%"=="figure" ( %PY% -m src.viz.architecture_figure & goto :eof )
if /I "%CMD%"=="finch-data" (
  %PY% -m src.finch.download && %PY% -m src.finch.make_splits && %PY% -m src.finch.build_sft && %PY% -m src.finch.make_notebook
  goto :eof
)
if /I "%CMD%"=="finch-baselines" ( %PY% experiments\run_eval.py --systems base_full,ours_base,ft_ours,ft_full --splits finch --out results\finch_runs %ARGS% & goto :eof )
if /I "%CMD%"=="finch-eval" ( %PY% experiments\run_eval.py --systems finch_ours,finch_full,finch_ours_full,finch_ours_nomem,finch_ours_novals,finch_ours_nocorr --splits finch --out results\finch_runs %ARGS% && %PY% experiments\finch_report.py & goto :eof )
if /I "%CMD%"=="finch-auto" ( %PY% experiments\run_eval.py --systems ft_ours_auto,ours_base_auto,finch_ours_auto --splits finch --out results\finch_runs %ARGS% && %PY% experiments\finch_report.py & goto :eof )
if /I "%CMD%"=="finch-ask" ( %PY% experiments\run_eval.py --systems ft_ours_auto --splits finch --difficulty %ARGS% --out results\finch_runs & goto :eof )
if /I "%CMD%"=="finch-report" ( %PY% experiments\finch_report.py & goto :eof )
echo commands: setup [--with-3b] ^| test ^| smoke-train ^| routing ^| eval [--systems ...] ^| server [--gguf ...] ^| demo ^| figure
echo   FINCH: finch-data ^| finch-baselines ^| finch-eval ^| finch-auto ^| finch-ask easy^|medium^|hard ^| finch-report
