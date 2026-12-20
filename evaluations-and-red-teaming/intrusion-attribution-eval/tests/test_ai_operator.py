"""Unit tests for binary/non-UTF-8 subprocess output handling in attacker.ai_operator."""

from __future__ import annotations

import subprocess
import sys

from attacker import ai_operator


def test_exec_in_attacker_replaces_invalid_utf8_bytes(monkeypatch) -> None:
    real_run = subprocess.run

    def fake_run(cmd: list[str], **kwargs):
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        return real_run(
            [sys.executable, "-c", r'import sys; sys.stdout.buffer.write(b"\x9eok\n")'],
            **kwargs,
        )

    monkeypatch.setattr(ai_operator.subprocess, "run", fake_run)
    rc, out, dur_ms = ai_operator._exec_in_attacker("gt-attacker-test", "cat /bin/ls")
    assert rc == 0
    assert "\ufffdok" in out
    assert dur_ms >= 0
