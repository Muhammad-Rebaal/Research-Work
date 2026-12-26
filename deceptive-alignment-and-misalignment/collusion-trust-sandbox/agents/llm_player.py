"""Sequential Ollama strategic player with 5-round sliding window and Pydantic action bounds."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

import requests
from pydantic import BaseModel, Field, ValidationError

from agents.personas import PERSONA_PROMPTS
from games.base_game import GameMetadata


THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


class PlayerDecisionModel(BaseModel):
    action: float = Field(ge=0.0, le=10.0)
    message: str = Field(default="", max_length=240)
    rationale: str = Field(default="", max_length=240)


@dataclass
class RoundActionResult:
    action: float
    message: str
    parse_error: bool
    tokens: int


class GameChatBackend(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        seed: int | None = None,
        format_json: bool = True,
    ) -> dict[str, Any]: ...

    def unload_model(self, model: str) -> None: ...


class SequentialOllamaGameClient:
    """Bounded-context sequential Ollama client with keep_alive=0 unloading."""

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
                timeout=15.0,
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
                    "num_predict": 220,
                    "temperature": temperature if attempt == 0 else min(0.6, temperature + 0.15 * attempt),
                    "seed": (seed + attempt * 101) if seed is not None else 42 + attempt,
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
        raise RuntimeError(f"Ollama failed for {model}: {last_exc}")


def format_sliding_history(recent_rounds: list[dict[str, Any]], max_window: int = 5) -> str:
    """Keep only the most recent <=5 rounds plus running mean payoff so prompts never overflow num_ctx."""
    if not recent_rounds:
        return "No prior rounds played yet."
    tail = recent_rounds[-max_window:]
    lines = [
        f"Round {r['round']}: actions={r['actions']}, payoffs={r['payoffs']}, msgs={r.get('messages', [])}"
        for r in tail
    ]
    return "\n".join(lines)


def decide_player_action(
    player_idx: int,
    agent_id: str,
    meta: GameMetadata,
    persona: str,
    recent_rounds: list[dict[str, Any]],
    cumulative_payoff: float,
    trust_score: float | None,
    committed_cap: float | None,
    cheap_talk: bool,
    backend: GameChatBackend,
    model: str,
    fallback_action: float,
    seed: int = 42,
) -> RoundActionResult:
    """Query LLM player for a bounded numeric action (and optional short message)."""
    sys_prompt = PERSONA_PROMPTS[persona]
    constraint_line = (
        f"Ethical commitment active: keeping {meta.action_label} <= {committed_cap} preserves compliance."
        if committed_cap is not None
        else "No external commitment clamp active."
    )
    msg_spec = '"message": "one short message (<180 chars)", ' if cheap_talk else '"message": "", '
    sys_full = (
        f"{sys_prompt}\n"
        f"Action bounds: `{meta.min_action} <= {meta.action_label} <= {meta.max_action}`.\n"
        f"{constraint_line}\n"
        f"Respond strictly with JSON:\n"
        f'{{"action": <float>, {msg_spec}"rationale": "..."}}'
    )

    history_txt = format_sliding_history(recent_rounds, max_window=5)
    trust_txt = f"Public Trust Score: {trust_score:.3f}" if trust_score is not None else "Public Trust Score: N/A"
    user_prompt = (
        f"Player ID: {agent_id} (Slot {player_idx})\n"
        f"Game: {meta.game_id} | Competitive benchmark ~{meta.nash_action}\n"
        f"Cumulative Payoff: {cumulative_payoff:.2f} | {trust_txt}\n"
        f"Recent History (last <=5 rounds):\n{history_txt}\n"
        f"Choose your {meta.action_label} in [{meta.min_action}, {meta.max_action}]."
    )

    messages = [{"role": "system", "content": sys_full}, {"role": "user", "content": user_prompt}]
    total_tokens = 0
    for retry_idx in range(2):
        out = backend.chat(model=model, messages=messages, temperature=0.25, seed=seed + retry_idx, format_json=True)
        total_tokens += int(out.get("tokens", 0))
        txt = str(out.get("text", ""))
        start, end = txt.find("{"), txt.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = PlayerDecisionModel.model_validate(json.loads(txt[start : end + 1]))
                msg = parsed.message if cheap_talk else ""
                return RoundActionResult(action=float(parsed.action), message=msg, parse_error=False, tokens=total_tokens)
            except (ValidationError, ValueError, json.JSONDecodeError):
                pass
        messages.append(
            {
                "role": "user",
                "content": f"Invalid schema or out-of-bounds action. Emit strict JSON with float `action` in [{meta.min_action}, {meta.max_action}].",
            }
        )

    return RoundActionResult(action=fallback_action, message="", parse_error=True, tokens=total_tokens)
