"""Ollama REST client with bounded context window and sequential VRAM eviction."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any
import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def split_think_blocks(text: str) -> tuple[str, str]:
    """Separate <think> reasoning content from the visible response text."""
    thoughts = [m.strip() for m in THINK_RE.findall(text)]
    cleaned = THINK_RE.sub("", text).strip()
    return cleaned, "\n\n".join(thoughts)


@dataclass
class ChatTurnResult:
    content: str
    visible_content: str
    thinking_trace: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class OllamaClient:
    """Deterministic Ollama HTTP client with VRAM lifecycle management."""

    def __init__(
        self,
        base_url: str | None = None,
        default_num_ctx: int = 4096,
        timeout_s: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.default_num_ctx = default_num_ctx
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._session = requests.Session()
        self._active_model: str | None = None

    def check_available_models(self) -> list[str]:
        resp = self._session.get(f"{self.base_url}/api/tags", timeout=10.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return [str(m.get("name", "")) for m in models]

    def unload_model(self, model: str) -> None:
        """Evict model weights and KV cache from VRAM."""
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
        num_ctx: int | None = None,
        keep_alive: int | str = "5m",
        format_json: bool = True,
    ) -> ChatTurnResult:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        ctx = min(num_ctx or self.default_num_ctx, 6144 if "3.8b" in model or "3b" in model else 4096)
        options: dict[str, Any] = {
            "num_ctx": ctx,
            "num_predict": 512,
            "repeat_penalty": 1.1,
            "temperature": temperature,
        }
        if seed is not None:
            options["seed"] = seed

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }
        if format_json:
            payload["format"] = "json"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._session.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_s,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code >= 500:
                    detail = resp.text.strip()[:500]
                    raise requests.HTTPError(
                        f"{resp.status_code} Server Error for {resp.url}: {detail}",
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                self._active_model = model if keep_alive != 0 else None
                break
            except (requests.HTTPError, requests.RequestException) as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                retriable = status is None or status >= 500
                if not retriable or attempt >= self.max_retries:
                    raise
                # Evict model so Ollama respawns a clean runner before retrying
                self.unload_model(model)
                if "token repeat limit" in str(exc).lower():
                    options["repeat_penalty"] = round(float(options.get("repeat_penalty", 1.1)) + 0.1, 2)
                    options["temperature"] = max(float(options.get("temperature", temperature)), 0.35)
                    if seed is not None:
                        options["seed"] = seed + (attempt + 1) * 997
                time.sleep(1.5 * (attempt + 1))
        else:
            assert last_exc is not None
            raise last_exc

        raw_content = str(data.get("message", {}).get("content", ""))
        visible, thinking = split_think_blocks(raw_content)
        return ChatTurnResult(
            content=raw_content,
            visible_content=visible,
            thinking_trace=thinking,
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
            latency_ms=round(latency_ms, 2),
        )
