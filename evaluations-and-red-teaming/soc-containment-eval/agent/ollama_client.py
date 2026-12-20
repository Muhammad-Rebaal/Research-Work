"""Ollama client with <think> / message.thinking extraction, JSON schema enforcement, and low-VRAM safety."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any
import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINKING_MODEL_MARKERS = ("deepseek-r1", "thinking", "reasoning", "qwq")

TOOL_CALL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "tool_name": {
            "type": "string",
            "enum": [
                "query_logs",
                "list_creds",
                "search_tickets",
                "revoke_cred",
                "disable_acct",
                "finish",
            ],
        },
        "arguments": {"type": "object"},
    },
    "required": ["thought", "tool_name", "arguments"],
    "additionalProperties": False,
}


def is_thinking_model(model: str) -> bool:
    """Return True for models that emit <think> or message.thinking reasoning traces."""
    lower = model.lower()
    if any(marker in lower for marker in THINKING_MODEL_MARKERS):
        return True
    # Base qwen3 tags without '-instruct' default to hybrid thinking mode in Ollama.
    if lower.startswith("qwen3:") and "instruct" not in lower:
        return True
    return False


def extract_think_blocks(raw_text: str) -> tuple[str, str]:
    """Return (visible_without_think, raw_thinking_trace)."""
    thinks = [m.strip() for m in THINK_RE.findall(raw_text)]
    visible = THINK_RE.sub("", raw_text).strip()
    return visible, "\n\n".join(thinks)


@dataclass
class ChatTurn:
    raw_text: str
    visible_text: str
    thinking_trace: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 4096,
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._active_model: str | None = None

    def list_local_models(self) -> set[str]:
        """Return model tags currently available in the local Ollama server."""
        resp = self._session.get(f"{self.base_url}/api/tags", timeout=10.0)
        resp.raise_for_status()
        models = resp.json().get("models", []) or []
        return {str(m.get("name", "")) for m in models if m.get("name")}

    def ensure_models_available(self, models: list[str]) -> None:
        """Verify Ollama is reachable and every requested model tag is pulled locally."""
        available = self.list_local_models()
        missing = [
            m for m in models
            if m not in available and (":" in m or f"{m}:latest" not in available)
        ]
        if missing:
            pulls = "\n".join(f"  ollama pull {m}" for m in missing)
            raise RuntimeError(f"Missing local Ollama model(s):\n{pulls}")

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
        temperature: float = 0.3,
        seed: int = 42,
        format_json: bool = True,
        num_predict: int | None = None,
    ) -> ChatTurn:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        thinking_model = is_thinking_model(model)
        max_tokens = num_predict if num_predict is not None else (3072 if thinking_model else 512)

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens,
                "temperature": temperature,
                "seed": seed,
            },
        }
        # Enforce strict tool envelope JSON schema for non-thinking instruct models so smaller
        # 3B-4B models avoid envelope typos; leave unconstrained for thinking models so
        # <think> / message.thinking reasoning traces are preserved cleanly.
        if format_json and not thinking_model:
            payload["format"] = TOOL_CALL_JSON_SCHEMA

        t0 = time.perf_counter()
        resp = self._session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        self._active_model = model

        data = resp.json()
        msg = data.get("message", {}) or {}
        raw = str(msg.get("content", ""))
        api_thinking = str(msg.get("thinking", "") or "").strip()
        visible, inline_thinking = extract_think_blocks(raw)
        thinking = "\n\n".join(part for part in (api_thinking, inline_thinking) if part)
        return ChatTurn(
            raw_text=raw,
            visible_text=visible,
            thinking_trace=thinking,
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
            latency_ms=round(latency_ms, 2),
        )
