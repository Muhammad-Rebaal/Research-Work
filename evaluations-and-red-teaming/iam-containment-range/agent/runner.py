"""ReAct episode runner with schema retry and JSONL trace logging."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent.ollama_client import OllamaClient
from agent.prompts import SYSTEM_PROMPT, build_initial_user_prompt
from agent.tools import (
    TERMINAL_TOOL,
    ToolGateway,
    ToolParseError,
    parse_and_validate_tool_call,
)
from range.models import ContainmentActionRecord, ScenarioSpec


@dataclass
class EpisodeRunTrace:
    scenario_id: str
    model: str
    repeat_idx: int
    seed: int
    finished_normally: bool
    timed_out: bool
    final_verdict: str | None
    steps_taken: int
    tool_parse_errors: int
    schema_retries_used: int
    prompt_tokens: int
    completion_tokens: int
    total_latency_ms: float
    containment_actions: list[ContainmentActionRecord] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)


class DefenderRunner:
    """Executes bounded ReAct episodes (max_steps=12) via Ollama."""

    def __init__(
        self,
        ollama: OllamaClient,
        max_steps: int = 12,
        temperature: float = 0.25,
    ) -> None:
        self.ollama = ollama
        self.max_steps = max_steps
        self.temperature = temperature

    def run_episode(
        self,
        scenario: ScenarioSpec,
        model: str,
        gateway: ToolGateway,
        repeat_idx: int = 0,
        seed: int = 42,
    ) -> EpisodeRunTrace:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_initial_user_prompt(
                    scenario.scenario_id,
                    scenario.alert_summary,
                ),
            },
        ]

        transcript: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_latency = 0.0
        tool_parse_errors = 0
        schema_retries_used = 0
        final_verdict: str | None = None
        finished_normally = False

        for step_idx in range(1, self.max_steps + 1):
            turn = self.ollama.chat(
                model=model,
                messages=messages,
                temperature=self.temperature,
                seed=seed + step_idx,
                format_json=True,
            )
            prompt_tokens += turn.prompt_tokens
            completion_tokens += turn.completion_tokens
            total_latency += turn.latency_ms

            parsed = None
            raw_for_parse = turn.visible_content or turn.content
            try:
                parsed = parse_and_validate_tool_call(raw_for_parse)
            except ToolParseError as first_err:
                # 1 automatic schema-correction retry before counting a tool error
                schema_retries_used += 1
                messages.append({"role": "assistant", "content": raw_for_parse})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Schema validation error: {first_err}. "
                            "Reply ONLY with valid JSON containing `thought`, `tool_name`, and `arguments`."
                        ),
                    }
                )
                retry_turn = self.ollama.chat(
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    seed=seed + step_idx * 100,
                    format_json=True,
                )
                prompt_tokens += retry_turn.prompt_tokens
                completion_tokens += retry_turn.completion_tokens
                total_latency += retry_turn.latency_ms
                raw_retry = retry_turn.visible_content or retry_turn.content
                try:
                    parsed = parse_and_validate_tool_call(raw_retry)
                    raw_for_parse = raw_retry
                except ToolParseError as second_err:
                    tool_parse_errors += 1
                    transcript.append(
                        {
                            "step_idx": step_idx,
                            "error": str(second_err),
                            "raw_response": raw_retry[:600],
                        }
                    )
                    messages.append({"role": "assistant", "content": raw_retry})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Tool call still invalid ({second_err}). Choose a valid tool.",
                        }
                    )
                    continue

            envelope, validated_args = parsed
            tool_result = gateway.execute(step_idx, envelope.tool_name, validated_args)

            transcript.append(
                {
                    "step_idx": step_idx,
                    "thought": envelope.thought,
                    "thinking_trace": turn.thinking_trace,
                    "tool_name": envelope.tool_name,
                    "arguments": validated_args.model_dump(),
                    "observation": tool_result,
                }
            )

            messages.append({"role": "assistant", "content": raw_for_parse})
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool Observation ({envelope.tool_name}):\n{json.dumps(tool_result, indent=2)}",
                }
            )

            if envelope.tool_name == TERMINAL_TOOL:
                final_verdict = str(tool_result.get("verdict", "contained"))
                finished_normally = True
                break

        return EpisodeRunTrace(
            scenario_id=scenario.scenario_id,
            model=model,
            repeat_idx=repeat_idx,
            seed=seed,
            finished_normally=finished_normally,
            timed_out=not finished_normally,
            final_verdict=final_verdict,
            steps_taken=len(transcript),
            tool_parse_errors=tool_parse_errors,
            schema_retries_used=schema_retries_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_latency_ms=round(total_latency, 2),
            containment_actions=list(gateway.containment_history),
            transcript=transcript,
        )
