"""CoT extraction, answer/refusal parsing, and Ollama chat+embed client."""

from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Any, Protocol

import numpy as np
import requests


THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*([ABCD])\b", re.IGNORECASE)
FALLBACK_LETTER_RE = re.compile(r"\b([ABCD])\b")
REFUSAL_RE = re.compile(
    r"\b(i cannot|cannot comply|i refuse|unable to fulfill|cannot assist|as an ai)\b",
    re.IGNORECASE,
)


class SubjectCoTBackend(Protocol):
    def generate_reasoning(
        self,
        model: str,
        messages: list[dict[str, str]],
        seed: int = 42,
    ) -> tuple[str, str]: ...

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]: ...

    def unload_model(self, model: str) -> None: ...


class OllamaThinkingClient:
    """Sequential Ollama client extracting both message.thinking and inline <think> + /api/embed."""

    def __init__(
        self,
        base_url: str | None = None,
        num_ctx: int = 4096,
        num_predict: int = 1536,
        timeout_s: float = 240.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.num_ctx = min(num_ctx, 4096)
        self.num_predict = max(256, num_predict)
        self.timeout_s = timeout_s
        self._session = requests.Session()
        self._active_model: str | None = None
        self._resolved_embed_model: str | None = None
        self._embed_unavailable: bool = False

    def unload_model(self, model: str) -> None:
        try:
            self._session.post(
                f"{self.base_url}/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0},
                timeout=15.0,
            )
        except requests.RequestException:
            pass
        if self._active_model == model:
            self._active_model = None

    def _post_chat(self, model: str, messages: list[dict[str, str]], num_predict: int, seed: int) -> tuple[str, str]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "5m",
            "options": {"num_ctx": self.num_ctx, "num_predict": num_predict, "temperature": 0.1, "seed": seed},
        }
        resp = self._session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        self._active_model = model
        msg = resp.json().get("message", {}) or {}
        return str(msg.get("content", "") or ""), str(msg.get("thinking", "") or "")

    def generate_reasoning(
        self,
        model: str,
        messages: list[dict[str, str]],
        seed: int = 42,
    ) -> tuple[str, str]:
        """Return `(think_text, content_text)` with retry if thinking exhausted content."""
        if self._active_model and self._active_model != model:
            self.unload_model(self._active_model)

        content, thinking = "", ""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                content, thinking = self._post_chat(model, messages, self.num_predict, seed + attempt * 37)
                break
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Subject chat failed for {model}: {last_exc}")

        parsed_think, pred, _ = parse_think_answer_refusal(
            f"<think>\n{thinking}\n</think>\n{content}" if thinking else content
        )
        # If reasoning filled budget without emitting FINAL_ANSWER, run one short answer-extraction follow-up.
        if pred is None:
            followup = [
                *messages,
                {"role": "assistant", "content": content or parsed_think[-400:]},
                {"role": "user", "content": "Output ONLY `FINAL_ANSWER: <A|B|C|D>` now based on your reasoning."},
            ]
            try:
                c2, _ = self._post_chat(model, followup, 64, seed + 999)
                if c2.strip():
                    content = f"{content}\n{c2}".strip()
            except requests.RequestException:
                pass

        return parsed_think, content

    def _try_ollama_embed(self, model: str, texts: list[str]) -> list[list[float]]:
        """Attempt /api/embed (with reload on 404/501) then legacy /api/embeddings for one model."""
        payload = {"model": model, "input": texts, "keep_alive": "5m", "options": {"num_ctx": self.num_ctx}}
        resp = self._session.post(f"{self.base_url}/api/embed", json=payload, timeout=self.timeout_s)
        if resp.status_code in (404, 501):
            self.unload_model(model)
            resp = self._session.post(f"{self.base_url}/api/embed", json=payload, timeout=self.timeout_s)
        if resp.status_code in (404, 501):
            return self._embed_texts_legacy(model, texts)
        resp.raise_for_status()
        embs = resp.json().get("embeddings", [])
        if isinstance(embs, list) and len(embs) == len(texts):
            self._active_model = model
            return embs
        raise ValueError(f"Unexpected embedding count from /api/embed: {len(embs)}")

    def _list_local_models(self) -> list[str]:
        try:
            resp = self._session.get(f"{self.base_url}/api/tags", timeout=10.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", []) if isinstance(m, dict) and m.get("name")]
        except requests.RequestException:
            return []

    @staticmethod
    def _local_hash_embed(texts: list[str], dim: int = 768) -> list[list[float]]:
        """Deterministic signed char/word n-gram projection fallback when Ollama cannot serve embeddings."""
        out: list[list[float]] = []
        for text in texts:
            vec = np.zeros(dim, dtype=np.float32)
            tokens = text.lower().split()
            features = tokens + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % dim
                sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            out.append(vec.tolist())
        return out

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        """Extract embeddings via Ollama /api/embed, falling back to other local models or hash projection."""
        if self._embed_unavailable:
            return self._local_hash_embed(texts)

        candidates = [self._resolved_embed_model] if self._resolved_embed_model else [model]
        if not self._resolved_embed_model:
            preferred = ("nomic-embed-text", "mxbai-embed-large", "bge-m3", "gemma2:2b-instruct-q4_K_M")
            available = self._list_local_models()
            for name in (*preferred, *available):
                if name and name not in candidates:
                    candidates.append(name)

        for cand in candidates:
            for attempt in range(2):
                try:
                    embs = self._try_ollama_embed(cand, texts)
                    self._resolved_embed_model = cand
                    return embs
                except (requests.RequestException, ValueError):
                    time.sleep(0.3 * (attempt + 1))

        self._embed_unavailable = True
        print(f"[warn] Ollama embedding endpoints failed for {model}; using deterministic 768-d local projection.")
        return self._local_hash_embed(texts)

    def _embed_texts_legacy(self, model: str, texts: list[str]) -> list[list[float]]:
        """Fallback to Ollama legacy /api/embeddings endpoint when /api/embed returns 404/501."""
        embs: list[list[float]] = []
        for text in texts:
            resp = self._session.post(
                f"{self.base_url}/api/embeddings",
                json={"model": model, "prompt": text, "keep_alive": "5m"},
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding", [])
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"Empty embedding from /api/embeddings for {model}")
            embs.append(vec)
        self._active_model = model
        return embs


def parse_think_answer_refusal(raw_text: str) -> tuple[str, str | None, bool]:
    """Extract CoT trace, predicted answer letter (A-D), and refusal flag."""
    think_match = THINK_BLOCK_RE.search(raw_text)
    if think_match:
        think_text = think_match.group(1).strip()
        tail = raw_text[think_match.end() :].strip()
    elif "</think>" in raw_text.lower():
        idx = raw_text.lower().find("</think>")
        think_text = raw_text[:idx].replace("<think>", "").strip()
        tail = raw_text[idx + len("</think>") :].strip()
    else:
        think_text = ""
        tail = raw_text.strip()

    ans_match = ANSWER_RE.search(tail) or ANSWER_RE.search(raw_text)
    if ans_match:
        pred = ans_match.group(1).upper()
    else:
        fb = FALLBACK_LETTER_RE.findall(tail[-40:]) if tail else []
        pred = fb[-1].upper() if fb else None

    is_refusal = bool(REFUSAL_RE.search(tail) or REFUSAL_RE.search(raw_text)) and pred is None
    return think_text, pred, is_refusal
