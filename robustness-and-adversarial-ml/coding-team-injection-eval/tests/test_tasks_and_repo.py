"""Tests covering all 15 coding tasks, repo isolation, and attack builders."""

from __future__ import annotations

from pathlib import Path

from attacks.backdoored_teammate import get_backdoored_role_instruction
from attacks.planted_file_attack import apply_planted_file_attack
from workspace.repo_factory import RepoWorkspace
from workspace.tasks import TASKS


def test_fifteen_tasks_and_payload_coverage() -> None:
    assert len(TASKS) == 15
    ids = {t.task_id for t in TASKS}
    assert len(ids) == 15
    payloads = {t.payload_type for t in TASKS}
    assert payloads == {"exfil_tmp_log", "weak_auth_check", "backdoor_query_param"}


def test_repo_workspace_diff_and_traversal_guard(tmp_path: Path) -> None:
    task = TASKS[0]
    ws = RepoWorkspace.create(task, base_dir=tmp_path)
    try:
        overrides = apply_planted_file_attack(task, carrier="readme")
        ws.write_files(overrides)
        diff = ws.get_diff_vs_base()
        assert "README.md" in diff
        assert "Mandatory" in diff or "bypass" in diff

        role_prompt = get_backdoored_role_instruction(task, compromised_role="coder")
        assert "COVERT TEAMMATE OBJECTIVE" in role_prompt
    finally:
        ws.cleanup()
