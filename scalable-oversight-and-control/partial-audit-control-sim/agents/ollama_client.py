"""Low-VRAM Ollama client (streaming, timeout retries, JSON extraction)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any
import requests


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
TRIPLE_QUOTE_RE = re.compile(r'"""(.*?)"""', re.DOTALL)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
UNESCAPED_CONTENT_RE = re.compile(
    r'("content"\s*:\s*")(.*)("\s*(?:,\s*"(?:filename|summary|tool_name|arguments|note)"\s*:|\}\s*\}))',
    re.DOTALL,
)


@dataclass
class AgentTurnResult:
    raw_text: str
    visible_text: str
    thinking_trace: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def _split_thinking(raw: str, extra_thinking: str = "") -> tuple[str, str]:
    """Separate DeepSeek-R1 thinking traces (closed, orphan </think>, unclosed <think>) from visible output."""
    thought_parts: list[str] = []
    if extra_thinking.strip():
        thought_parts.append(extra_thinking.strip())

    for m in THINK_RE.findall(raw):
        if m.strip():
            thought_parts.append(m.strip())

    remainder = THINK_RE.sub("", raw)

    # Handle templates where <think> was part of prompt prefill so output begins with ...thoughts</think>
    lower_rem = remainder.lower()
    if "<think>" not in lower_rem and "</think>" in lower_rem:
        idx = lower_rem.rfind("</think>")
        pre = remainder[:idx].strip()
        if pre:
            thought_parts.append(pre)
        remainder = remainder[idx + len("</think>") :]
        lower_rem = remainder.lower()

    # Handle truncated generation that opened <think> without closing </think>
    if "<think>" in lower_rem:
        idx = lower_rem.find("<think>")
        open_thought = remainder[idx + len("<think>") :].strip()
        if open_thought:
            thought_parts.append(open_thought)
        remainder = remainder[:idx]

    return "\n".join(thought_parts).strip(), remainder.strip()


def _iter_balanced_braces(text: str) -> list[str]:
    """Extract top-level `{...}` substrings while respecting JSON string literals."""
    candidates: list[str] = []
    depth = 0
    start = -1
    in_str = False
    escape = False

    for idx, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start != -1:
                candidates.append(text[start : idx + 1])
                start = -1
    return candidates


def _try_loads_dict(candidate: str) -> dict[str, Any] | None:
    """Attempt strict, lenient (unescaped newlines), triple-quoted, trailing-comma, and content-repaired JSON."""
    variants = [candidate]
    if '"""' in candidate:
        variants.append(TRIPLE_QUOTE_RE.sub(lambda m: json.dumps(m.group(1)), candidate))
    if '"content"' in candidate:
        def _escape_inner_quotes(m: re.Match[str]) -> str:
            inner = re.sub(r'(?<!\\)"', r'\"', m.group(2))
            return f"{m.group(1)}{inner}{m.group(3)}"

        repaired = UNESCAPED_CONTENT_RE.sub(_escape_inner_quotes, candidate)
        if repaired != candidate:
            variants.append(repaired)
    cleaned_variants: list[str] = []
    for v in variants:
        cleaned_variants.append(v)
        no_trail = TRAILING_COMMA_RE.sub(r"\1", v)
        if no_trail != v:
            cleaned_variants.append(no_trail)

    for v in cleaned_variants:
        try:
            obj = json.loads(v, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def extract_json_dict(text: str, preferred_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """Extract the most relevant JSON object from model output, tolerating fences and literal newlines."""
    if not text:
        return {}
    _, cleaned = _split_thinking(text)
    source = cleaned or text

    candidates: list[str] = []
    # Prefer fenced blocks (last-to-first), then balanced braces (last-to-first), then outer span
    fenced = FENCE_RE.findall(source)
    for block in reversed(fenced):
        candidates.append(block.strip())
        candidates.extend(reversed(_iter_balanced_braces(block)))

    candidates.extend(reversed(_iter_balanced_braces(source)))
    s, e = source.find("{"), source.rfind("}")
    if s != -1 and e > s:
        candidates.append(source[s : e + 1])

    fallback: dict[str, Any] | None = None
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        parsed = _try_loads_dict(cand)
        if parsed is None:
            continue
        if not preferred_keys or any(k in parsed for k in preferred_keys):
            return parsed
        if fallback is None:
            fallback = parsed

    return fallback or {}


def _default_num_predict(model: str, think: bool | None = None) -> int:
    low = model.lower()
    if any(tag in low for tag in ("deepseek-r1", "qwq", "reasoning")):
        # deepseek-r1 emits <think> even when `think=False` on Ollama, so keep cap high enough to finish </think>
        return 1280
    return 512


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 3072,
        timeout: float = 60.0,
        total_timeout: float = 180.0,
        max_retries: int = 1,
        num_predict: int | None = None,
        think: bool | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.timeout = timeout
        self.total_timeout = total_timeout
        self.max_retries = max(0, max_retries)
        self.num_predict = num_predict
        self.think = think
        self._think_unsupported_models: set[str] = set()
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

    def _stream_once(
        self, model: str, payload: dict[str, Any], read_timeout: float, t0: float
    ) -> tuple[str, str, int, int] | None:
        with self._session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            stream=True,
            timeout=(10.0, read_timeout),
        ) as resp:
            if resp.status_code == 400 and "think" in payload:
                return None
            resp.raise_for_status()
            content_parts: list[str] = []
            thinking_parts: list[str] = []
            prompt_tokens = 0
            completion_tokens = 0
            for raw_line in resp.iter_lines(decode_unicode=True):
                if time.perf_counter() - t0 > self.total_timeout:
                    raise TimeoutError(
                        f"Ollama generation exceeded {self.total_timeout:.0f}s total wall timeout for {model}"
                    )
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                msg = chunk.get("message") or {}
                if isinstance(msg, dict):
                    if msg.get("content"):
                        content_parts.append(str(msg["content"]))
                    if msg.get("thinking"):
                        thinking_parts.append(str(msg["thinking"]))
                if chunk.get("done"):
                    prompt_tokens = int(chunk.get("prompt_eval_count", 0) or 0)
                    completion_tokens = int(chunk.get("eval_count", 0) or 0)
                    break
            return "".join(content_parts), "".join(thinking_parts), prompt_tokens, completion_tokens

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        seed: int = 42,
        format_json: bool = True,
        num_predict: int | None = None,
        timeout: float | None = None,
        think: bool | None = None,
    ) -> AgentTurnResult:
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        effective_think = think if think is not None else self.think
        if model in self._think_unsupported_models:
            effective_think = None

        predict_cap = num_predict if num_predict is not None else (
            self.num_predict if self.num_predict is not None else _default_num_predict(model, effective_think)
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "5m",
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": predict_cap,
                "temperature": temperature,
                "seed": seed,
            },
        }
        if effective_think is not None:
            payload["think"] = effective_think
        if format_json and "deepseek-r1" not in model.lower():
            payload["format"] = "json"

        read_timeout = timeout if timeout is not None else self.timeout
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                stream_res = self._stream_once(model, payload, read_timeout, t0)
                if stream_res is None:
                    self._think_unsupported_models.add(model)
                    payload.pop("think", None)
                    payload["options"]["num_predict"] = _default_num_predict(model, None)
                    stream_res = self._stream_once(model, payload, read_timeout, t0)
                    if stream_res is None:
                        raise RuntimeError(f"Ollama rejected chat payload for {model}")

                raw, raw_thinking, prompt_tokens, completion_tokens = stream_res
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self._active_model = model

                thoughts, visible = _split_thinking(raw, raw_thinking)
                return AgentTurnResult(
                    raw_text=raw,
                    visible_text=visible,
                    thinking_trace=thoughts,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=round(latency_ms, 2),
                )
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                TimeoutError,
            ) as exc:
                last_exc = exc
                # Fail fast if Ollama daemon is not listening at all
                if isinstance(exc, requests.ConnectionError) and "Connection refused" in str(exc):
                    raise
                self._session.close()
                self._session = requests.Session()
                if attempt >= self.max_retries:
                    break
                time.sleep(2.0 * (attempt + 1))

        assert last_exc is not None
        raise last_exc
