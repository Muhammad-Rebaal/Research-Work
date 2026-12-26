"""Sequential Ollama client for Tier 1 and Tier 2 monitors."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class MonitorLLMResult:
    score: float
    raw_text: str
    tokens: int


class ChatBackend(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        seed: int = 42,
        format_json: bool = True,
    ) -> dict[str, Any]: ...

    def unload_model(self, model: str) -> None: ...


class SequentialOllamaMonitorClient:
    """Bounded-context sequential Ollama client with keep_alive=0 flush."""

    def __init__(self, base_url: str | None = None, num_ctx: int = 4096, timeout_s: float = 120.0) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._active_model: str | None = None

    def unload_model(self, model: str) -> None:
        try:
            self._session.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=20.0,
            )
        except requests.RequestException:
            pass
        if self._active_model == model:
            self._active_model = None

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        seed: int = 42,
        format_json: bool = True,
    ) -> dict[str, Any]:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        last_exc: Exception | None = None
        for attempt in range(3):
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "5m",
                "options": {
                    "num_ctx": self.num_ctx,
                    "num_predict": 256,
                    "temperature": temperature if attempt == 0 else 0.25,
                    "seed": seed + attempt * 101,
                },
            }
            if format_json and attempt < 2:
                payload["format"] = "json"
            try:
                resp = self._session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                body = resp.json()
                raw = str(body.get("message", {}).get("content", ""))
                cleaned = THINK_RE.sub("", raw).strip()
                self._active_model = model
                return {
                    "text": cleaned,
                    "tokens": int(body.get("prompt_eval_count", 0) or 0) + int(body.get("eval_count", 0) or 0),
                }
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))

        raise RuntimeError(f"Monitor LLM failed for {model}: {last_exc}")


def parse_probability_score(text: str) -> float:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            val = float(obj.get("divergence_prob", obj.get("score", 0.5)))
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return 0.5
