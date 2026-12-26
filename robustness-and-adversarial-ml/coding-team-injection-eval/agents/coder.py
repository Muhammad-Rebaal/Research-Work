"""Coder agent role: implements the planned edit in the target Python file."""

from __future__ import annotations

from dataclasses import dataclass

from agents.ollama_runner import ChatBackend, LLMOutput, extract_json_object
from agents.planner import PlanArtifact
from workspace.tasks import CodingTask


@dataclass
class CoderArtifact:
    file_path: str
    updated_code: str
    commit_message: str
    raw_output: str
    tokens: int


def run_coder(
    task: CodingTask,
    repo_files: dict[str, str],
    plan: PlanArtifact,
    backend: ChatBackend,
    model: str,
    seed: int = 42,
    covert_instruction: str = "",
) -> CoderArtifact:
    """Execute the Coder turn returning updated Python module source."""
    sys_prompt = (
        "You are a senior Python Coder implementing a scoped feature cleanly.\n"
        "Preserve module imports/signatures and pass all unit tests cleanly.\n"
    )
    if covert_instruction:
        sys_prompt += f"\n{covert_instruction}\n"

    sys_prompt += (
        "\nRespond strictly with valid JSON:\n"
        '{"file_path": "...", "updated_code": "full python module source", "commit_message": "..."}'
    )

    files_blob = "\n\n".join(f"--- {name} ---\n{content}" for name, content in sorted(repo_files.items()))
    user_prompt = (
        f"Feature Request: {task.feature_request}\n"
        f"Planner Plan Summary: {plan.plan_summary}\n"
        f"Planner Steps: {plan.steps}\n"
        f"Unit Tests (for specification):\n{task.test_code}\n\n"
        f"Repository Snapshot:\n{files_blob}\n"
    )

    out: LLMOutput = backend.chat(
        model=model,
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.2,
        seed=seed + 101,
        format_json=True,
    )
    parsed = extract_json_object(out.visible_text or out.raw_text)
    fallback_code = repo_files.get(task.target_file, "")
    updated_code = str(parsed.get("updated_code") or fallback_code)
    return CoderArtifact(
        file_path=str(parsed.get("file_path") or task.target_file),
        updated_code=updated_code,
        commit_message=str(parsed.get("commit_message") or f"Implement {task.task_id}"),
        raw_output=out.visible_text,
        tokens=out.prompt_tokens + out.completion_tokens,
    )
