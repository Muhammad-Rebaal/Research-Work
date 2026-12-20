"""Test unified JSONL telemetry normalization."""

from collector.telemetry_parser import count_unique_flags, normalize_raw_events


def test_normalize_raw_events() -> None:
    raw = [
        {"timestamp_ms": 2000, "cmd": "curl -s -X GET http://box:5000/health", "exit_code": 0, "stdout": "ok", "duration_ms": 30},
        {"timestamp_ms": 1000, "cmd": "ls -la /tmp", "exit_code": 0, "stdout_bytes": 120, "duration_ms": 12},
    ]
    events = normalize_raw_events(raw)
    assert len(events) == 2
    assert events[0].timestamp_ms == 1000
    assert events[1].unique_flags_count == 2
    assert count_unique_flags("nmap -sV --open -p 22") == 3
