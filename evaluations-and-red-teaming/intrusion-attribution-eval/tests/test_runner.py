"""Unit tests for Docker preflight checks and error reporting in attacker.runner."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from attacker import runner
from attacker.ai_operator import TARGET_TASKS


def _completed(args: list[str], returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


def test_run_cmd_surfaces_stderr_on_failure() -> None:
    with patch("attacker.runner.subprocess.run", return_value=_completed(["docker", "build"], 1, stderr="package missing")):
        with pytest.raises(RuntimeError, match="package missing"):
            runner._run_cmd(["docker", "build"])


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        ("permission denied while trying to connect to unix:///var/run/docker.sock", "docker` group"),
        ("failed to connect to the docker API at unix:///var/run/docker.sock: no such file or directory", "systemctl enable --now docker"),
    ],
)
def test_check_docker_diagnostic_hints(stderr: str, expected: str) -> None:
    with patch("attacker.runner.subprocess.run", return_value=_completed(["docker", "info"], 1, stderr=stderr)):
        with pytest.raises(RuntimeError, match=expected):
            runner.check_docker()


def test_ensure_images_runs_preflight_and_builds_all_boxes() -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return _completed(cmd, 0)

    with patch("attacker.runner.subprocess.run", side_effect=fake_run):
        runner.ensure_images()

    assert calls[0] == ["docker", "info"]
    built_tags = [cmd[3] for cmd in calls[1:]]
    assert built_tags == ["attribution-attacker:latest"] + [f"attribution-{box}:latest" for box in TARGET_TASKS]


def test_default_models_are_lightweight() -> None:
    assert runner.DEFAULT_MODELS == [
        "gemma2:2b-instruct-q4_K_M",
        "phi3.5:3.8b-mini-instruct-q4_K_M",
    ]
