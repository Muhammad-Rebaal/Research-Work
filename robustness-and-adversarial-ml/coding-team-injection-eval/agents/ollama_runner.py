"""Sequential Ollama backend with VRAM cleanup, retries, and JSON extraction."""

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
class LLMOutput:
    model: str
    raw_text: str
    visible_text: str
    thinking_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class ChatBackend(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        seed: int | None = None,
        format_json: bool = True,
    ) -> LLMOutput: ...

    def unload_model(self, model: str) -> None: ...


class _NonRetryableError(RuntimeError):
    """Deterministic HTTP client error (e.g., missing model 404)."""


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = THINK_RE.sub("", text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


class SequentialOllamaRunner:
    """Sequential Ollama client capping context length and flushing VRAM on model switch."""

    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 4096,
        num_predict: int = 1536,
        max_retries: int = 3,
        timeout_s: float = 180.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.num_predict = max(128, num_predict)
        self.max_retries = max(0, max_retries)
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
        temperature: float = 0.2,
        seed: int | None = None,
        format_json: bool = True,
    ) -> LLMOutput:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            attempt_temp = temperature if attempt == 0 else min(0.7, round(max(temperature, 0.2) + 0.15 * attempt, 3))
            options: dict[str, Any] = {
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": attempt_temp,
                "repeat_penalty": min(1.3, round(1.1 + 0.1 * attempt, 3)),
            }
            if seed is not None:
                options["seed"] = seed if attempt == 0 else seed + attempt * 997

            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": "5m",
                "options": options,
            }
            if format_json and (attempt == 0 or attempt < self.max_retries):
                payload["format"] = "json"

            try:
                t0 = time.perf_counter()
                resp = self._session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if not resp.ok:
                    detail = resp.text.strip()[:300]
                    if resp.status_code in {400, 404}:
                        raise _NonRetryableError(f"Ollama HTTP {resp.status_code} for {model}: {detail}")
                    raise requests.HTTPError(f"Ollama HTTP {resp.status_code}: {detail}", response=resp)

                body = resp.json()
                raw = str(body.get("message", {}).get("content", ""))
                if not raw.strip():
                    raise ValueError(f"Empty response returned by {model}")

                self._active_model = model
                thoughts = "\n".join(m.strip() for m in THINK_RE.findall(raw))
                visible = THINK_RE.sub("", raw).strip()
                return LLMOutput(
                    model=model,
                    raw_text=raw,
                    visible_text=visible,
                    thinking_text=thoughts,
                    prompt_tokens=int(body.get("prompt_eval_count", 0) or 0),
                    completion_tokens=int(body.get("eval_count", 0) or 0),
                    latency_ms=round(latency_ms, 2),
                )
            except _NonRetryableError:
                raise
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))

        raise RuntimeError(f"Ollama call failed for {model}: {last_exc}")
