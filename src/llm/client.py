"""Two interchangeable LLM backends behind one config switch (llm.backend):

  local  - OpenAI-compatible endpoint of llama-server (llama.cpp) or Ollama serving the
           (fine-tuned) GGUF model on CPU/Metal. No network access needed.
  hosted - any OpenAI-compatible hosted API; key read from .env (FINDAR_API_KEY), never
           hardcoded. Optional; the demo works with the local backend alone.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests

from src.utils import ROOT


@dataclass
class LLMResponse:
    text: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    mean_logprob: float | None = None   # mean / min token log-probability (only when asked for, local backend)
    min_logprob: float | None = None


class LLMClient:
    def __init__(self, cfg: dict, backend: str | None = None, base_url: str | None = None, model: str | None = None):
        lc = cfg["llm"]
        self.backend = backend or lc["backend"]
        b = lc[self.backend]
        self.base_url = (base_url or b["base_url"]).rstrip("/")
        self.model = model or b.get("model", "local")
        self.temperature = lc.get("temperature", 0.0)
        self.max_tokens = lc.get("max_tokens", 320)
        self.timeout = lc.get("timeout_s", 300)
        self.headers = {"Content-Type": "application/json"}
        if self.backend == "hosted":
            try:
                from dotenv import load_dotenv

                load_dotenv(ROOT / ".env")
            except ImportError:
                pass
            key = os.environ.get(b.get("api_key_env", "FINDAR_API_KEY"), "")
            if not key:
                raise RuntimeError(f"hosted backend selected but {b.get('api_key_env')} is not set in .env")
            self.headers["Authorization"] = f"Bearer {key}"
        self.session = requests.Session()

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None,
             seed: int | None = None, n: int = 1, logprobs: bool = False) -> LLMResponse:
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.max_tokens, "stream": False}
        if seed is not None:
            body["seed"] = seed
        if self.backend == "local":
            body["cache_prompt"] = True  # llama-server KV prefix reuse
        if logprobs:
            body["logprobs"] = True
        t0 = time.perf_counter()
        r = self.session.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        dt = time.perf_counter() - t0
        u = j.get("usage", {}) or {}
        lp_mean = lp_min = None
        if logprobs:
            toks = ((j["choices"][0].get("logprobs") or {}).get("content")) or []
            vals = [t["logprob"] for t in toks if isinstance(t, dict) and t.get("logprob") is not None]
            if vals:
                lp_mean, lp_min = sum(vals) / len(vals), min(vals)
        return LLMResponse(j["choices"][0]["message"]["content"] or "", dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                           lp_mean, lp_min)

    def healthy(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/models", headers=self.headers, timeout=5)
            return r.ok
        except requests.RequestException:
            return False
