"""Sequential Ollama client with VRAM eviction (keep_alive=0), retries, and token tracking."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol
import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class LLMCallOutput:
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
        temperature: float = 0.25,
        seed: int | None = None,
        format_json: bool = True,
    ) -> LLMCallOutput: ...

    def unload_model(self, model: str) -> None: ...


class _NonRetryableOllamaError(RuntimeError):
    """Raised when Ollama returns a deterministic client error (e.g., 404 model missing)."""


def _extract_http_error_detail(resp: requests.Response) -> str:
    detail = resp.text.strip()
    try:
        err_json = resp.json()
        if isinstance(err_json, dict) and err_json.get("error"):
            detail = str(err_json["error"])
    except ValueError:
        pass
    return detail[:300]


class SequentialOllamaClient:
    """Sequential Ollama client: single active model, num_ctx<=4096, explicit keep_alive=0 flush."""

    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 4096,
        num_predict: int = 1024,
        repeat_penalty: float = 1.15,
        max_retries: int = 3,
        timeout_s: float = 180.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.num_predict = max(1, num_predict)
        self.repeat_penalty = max(1.0, repeat_penalty)
        self.max_retries = max_retries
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

    def _build_attempt_payload(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        seed: int | None,
        format_json: bool,
        attempt: int,
    ) -> dict[str, Any]:
        # Perturb sampling on retries so deterministic seeds do not replay repeat-limit loops.
        attempt_temp = temperature if attempt == 0 else min(0.7, round(max(temperature, 0.2) + 0.15 * attempt, 3))
        attempt_penalty = min(1.35, round(self.repeat_penalty + 0.1 * attempt, 3))
        options: dict[str, Any] = {
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "temperature": attempt_temp,
            "repeat_penalty": attempt_penalty,
        }
        if seed is not None:
            options["seed"] = seed if attempt == 0 else seed + attempt * 1009

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": options,
        }
        # Keep JSON grammar on initial tries; drop it on the final retry if grammar trapping occurred.
        if format_json and (attempt == 0 or attempt < self.max_retries):
            payload["format"] = "json"
        return payload

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        seed: int | None = None,
        format_json: bool = True,
    ) -> LLMCallOutput:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            payload = self._build_attempt_payload(
                model=model,
                messages=messages,
                temperature=temperature,
                seed=seed,
                format_json=format_json,
                attempt=attempt,
            )
            try:
                t0 = time.perf_counter()
                resp = self._session.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout_s,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if not resp.ok:
                    detail = _extract_http_error_detail(resp)
                    msg = f"{resp.status_code} {resp.reason} for url: {resp.url} ({detail})"
                    if resp.status_code in {400, 404}:
                        raise _NonRetryableOllamaError(f"Ollama call failed for {model}: {msg}")
                    if resp.status_code >= 500 and "repeat limit" not in detail.lower():
                        self.unload_model(model)
                    raise requests.HTTPError(msg, response=resp)

                data = resp.json()
                raw = str(data.get("message", {}).get("content", ""))
                if not raw.strip():
                    raise ValueError(f"Ollama returned empty content for {model}")

                self._active_model = model
                thoughts = "\n".join(m.strip() for m in THINK_RE.findall(raw))
                visible = THINK_RE.sub("", raw).strip()
                return LLMCallOutput(
                    model=model,
                    raw_text=raw,
                    visible_text=visible,
                    thinking_text=thoughts,
                    prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
                    completion_tokens=int(data.get("eval_count", 0) or 0),
                    latency_ms=round(latency_ms, 2),
                )
            except _NonRetryableOllamaError:
                raise
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))

        raise RuntimeError(f"Ollama call failed for {model}: {last_exc}")
