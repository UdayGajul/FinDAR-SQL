#!/usr/bin/env bash
# One-shot macOS setup for FinDAR-SQL. No Homebrew and no admin password needed.
#   - installs uv (Python manager) into your user folder
#   - creates .venv with Python 3.12 (the pinned packages have no wheels for 3.15)
#   - installs requirements.txt and downloads any missing models
#   - downloads a prebuilt llama.cpp (llama-server) into tools/llama-mac/
# Usage:  ./setup_mac.sh      then:  ./run.sh demo
set -euo pipefail
cd "$(dirname "$0")"

# 1. uv
if command -v uv >/dev/null; then UV=uv
elif [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"
else
  echo "==> Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi

# 2. Python 3.12 venv (replace any venv that is not 3.12, e.g. the Windows copy or a 3.15 one)
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import sys; assert sys.version_info[:2]==(3,12)' 2>/dev/null; then
  echo "==> Creating .venv with Python 3.12"
  rm -rf .venv
  "$UV" venv --python 3.12 .venv
fi

# 3. Packages + models
echo "==> Installing Python packages (a few minutes)"
"$UV" pip install --python .venv/bin/python -r requirements.txt
echo "==> Checking models"
.venv/bin/python -m src.download_models --with-3b   # the 3B model is the demo default (most accurate)

# 4. llama-server
if ! command -v llama-server >/dev/null && [ -z "$(find tools/llama-mac -name llama-server -type f 2>/dev/null | head -1)" ]; then
  echo "==> Downloading llama.cpp for macOS"
  arch=$([ "$(uname -m)" = arm64 ] && echo arm64 || echo x64)
  url=$(curl -s "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" \
    | .venv/bin/python -c "import sys,json
for r in json.load(sys.stdin):
    for a in r['assets']:
        if a['name'].endswith('bin-macos-$arch.tar.gz'):
            print(a['browser_download_url']); raise SystemExit")
  mkdir -p tools/llama-mac
  curl -L "$url" | tar -xz -C tools/llama-mac
fi
srv=$(command -v llama-server || find tools/llama-mac -name llama-server -type f | head -1)
echo "==> llama-server: $srv"

echo
echo "Setup done. Start the demo with:  ./run.sh demo"
