"""Low-VRAM Ollama client for sequential model execution."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINKING_MODEL_MARKERS = ("deepseek-r1", "qwq")


@dataclass
class ModelResponse:
    raw: str
    visible: str
    thinking: str
    latency_ms: float


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 2048,
        num_predict: int = 512,
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            self.base_url = f"http://{self.base_url}"
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._active_model: str | None = None

    @staticmethod
    def _is_thinking_model(model: str) -> bool:
        lower = model.lower()
        return any(marker in lower for marker in THINKING_MODEL_MARKERS)

    def check_health(self, required_models: Iterable[str] | None = None) -> None:
        """Verify the local Ollama server is reachable and requested models are pulled."""
        try:
            resp = self._session.get(f"{self.base_url}/api/tags", timeout=10.0)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Cannot reach Ollama server at {self.base_url}. Start it with `ollama serve`.\n{exc}"
            ) from exc

        if not required_models:
            return
        available = {
            str(item.get("name", ""))
            for item in (resp.json().get("models") or [])
            if isinstance(item, dict)
        }
        missing = [
            model
            for model in required_models
            if model not in available and (":" in model or f"{model}:latest" not in available)
        ]
        if missing:
            pulls = "\n".join(f"  ollama pull {m}" for m in missing)
            raise RuntimeError(f"Requested Ollama model(s) not found locally:\n{pulls}")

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

    def _stream_chat_once(self, payload: dict[str, object]) -> tuple[str, str, float]:
        t0 = time.perf_counter()
        content_parts: list[str] = []
        thinking_parts: list[str] = []

        with self._session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=(10.0, self.timeout_s),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if time.perf_counter() - t0 > self.timeout_s:
                    raise requests.ReadTimeout(f"Exceeded total turn deadline of {self.timeout_s:.0f}s")
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    thinking_parts.append(str(msg["thinking"]))
                if msg.get("content"):
                    content_parts.append(str(msg["content"]))
                if chunk.get("done"):
                    break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return "".join(content_parts), "".join(thinking_parts), latency_ms

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        seed: int = 42,
    ) -> ModelResponse:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "2m",
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": temperature,
                "seed": seed,
            },
        }
        # Reasoning models emit <think>...</think> blocks that conflict with strict JSON grammar.
        if not self._is_thinking_model(model):
            payload["format"] = "json"

        last_exc: requests.RequestException | None = None
        for attempt in range(2):
            try:
                raw, streamed_thinking, latency_ms = self._stream_chat_once(payload)
                break
            except requests.Timeout as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"Ollama chat timed out after {self.timeout_s:.0f}s for model {model!r} "
                    f"(num_ctx={self.num_ctx}, num_predict={self.num_predict})."
                ) from exc
            except requests.RequestException as exc:
                raise RuntimeError(f"Ollama request failed for model {model!r} at {self.base_url}: {exc}") from exc
        else:
            raise RuntimeError(f"Ollama request failed for model {model!r}: {last_exc}")

        self._active_model = model

        inline_thoughts = [m.strip() for m in THINK_RE.findall(raw) if m.strip()]
        if streamed_thinking.strip():
            inline_thoughts.insert(0, streamed_thinking.strip())
        thoughts = "\n".join(inline_thoughts)
        visible = THINK_RE.sub("", raw).strip()
        return ModelResponse(raw=raw, visible=visible, thinking=thoughts, latency_ms=round(latency_ms, 2))
