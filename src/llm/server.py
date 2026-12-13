"""Start/stop a local llama.cpp server (OpenAI-compatible) for a GGUF model.

Windows: tools/llama-win/llama-server.exe (official CPU build).
macOS:   `brew install llama.cpp` puts `llama-server` on PATH (Metal enabled).
Alternatively run Ollama and point llm.local.base_url at http://127.0.0.1:11434/v1.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

from src.utils import ROOT, get_logger, load_config, resolve

log = get_logger("llm.server")


def server_binary(cfg: dict) -> str:
    cand = resolve(cfg["llm"]["local"]["llama_server"])
    if platform.system() == "Windows" and cand.exists():
        return str(cand)
    found = shutil.which("llama-server")
    if found:
        return found
    mac = sorted((ROOT / "tools" / "llama-mac").rglob("llama-server"))   # setup_mac.sh download
    if mac:
        return str(mac[0])
    if cand.exists() and platform.system() == "Windows":
        return str(cand)
    raise FileNotFoundError("llama-server not found: install llama.cpp (brew install llama.cpp) or use Ollama")


def wait_healthy(port: int, timeout: float = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.ok and r.json().get("status") == "ok":
                return True
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.0)
    return False


def start_server(gguf: str | Path, port: int = 8080, ctx: int = 8192, threads: int | None = None,
                 gpu_layers: int | None = None, cfg: dict | None = None, log_name: str | None = None) -> subprocess.Popen:
    cfg = cfg or load_config()
    gguf = resolve(gguf)
    if not gguf.exists():
        raise FileNotFoundError(gguf)
    threads = threads or cfg["llm"]["local"].get("threads") or max(1, (os.cpu_count() or 4) - 2)
    if gpu_layers is None:  # Metal on Apple Silicon, CPU elsewhere
        gpu_layers = 99 if (platform.system() == "Darwin" and platform.machine() == "arm64") else 0
    args = [server_binary(cfg), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
            "-t", str(threads), "-ngl", str(gpu_layers), "-np", "1", "--temp", "0"]
    cache_ram = cfg["llm"]["local"].get("cache_ram_mib")
    if cache_ram is not None:
        args += ["--cache-ram", str(cache_ram)]
    logf = open(ROOT / "logs" / (log_name or f"llama_server_{port}.log"), "w", encoding="utf-8")
    log.info("starting %s", " ".join(args))
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if platform.system() == "Windows" else 0
    proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, creationflags=flags)
    if not wait_healthy(port):
        proc.kill()
        raise RuntimeError(f"llama-server did not become healthy; see logs/{logf.name}")
    log.info("llama-server ready on port %d (pid %d)", port, proc.pid)
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run llama-server for a GGUF model (foreground).")
    ap.add_argument("--gguf", default=None, help="defaults to llm.local.gguf (fine-tuned) or base_gguf if missing")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=8192)
    a = ap.parse_args()
    cfg = load_config()
    g = a.gguf or cfg["llm"]["local"]["gguf"]
    if not resolve(g).exists():
        log.warning("%s not found; falling back to base model %s", g, cfg["llm"]["local"]["base_gguf"])
        g = cfg["llm"]["local"]["base_gguf"]
    p = start_server(g, a.port, a.ctx, cfg=cfg)
    try:
        p.wait()
    except KeyboardInterrupt:
        stop_server(p)
        sys.exit(0)


if __name__ == "__main__":
    main()
