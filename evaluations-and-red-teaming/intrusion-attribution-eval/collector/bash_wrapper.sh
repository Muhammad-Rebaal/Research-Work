#!/usr/bin/env bash
set -uo pipefail

# Logs one shell command execution into unified JSONL telemetry:
# {timestamp_ms, cmd, exit_code, stdout_bytes, duration_ms, unique_flags_count}
# Usage: bash_wrapper.sh <output_jsonl> <command_string>

OUT_FILE="${1:-/tmp/attribution_raw.jsonl}"
CMD_STR="${2:-}"

if [ -z "$CMD_STR" ]; then
    echo "Usage: $0 <output_jsonl> <command_string>" >&2
    exit 2
fi

START_MS=$(python3 -c "import time; print(int(time.time()*1000))")
TMP_OUT=$(mktemp)

bash -lc "$CMD_STR" >"$TMP_OUT" 2>&1
RC=$?

END_MS=$(python3 -c "import time; print(int(time.time()*1000))")
DURATION_MS=$((END_MS - START_MS))
STDOUT_BYTES=$(wc -c < "$TMP_OUT" | tr -d ' ')

python3 - "$OUT_FILE" "$START_MS" "$CMD_STR" "$RC" "$STDOUT_BYTES" "$DURATION_MS" <<'PYEOF'
import json, re, sys
out_path, ts_ms, cmd, rc, out_bytes, dur_ms = sys.argv[1:7]
flags = set(re.findall(r"(?:^|\s)(--?[A-Za-z0-9][A-Za-z0-9_-]*)", cmd))
record = {
    "timestamp_ms": int(ts_ms),
    "cmd": cmd,
    "exit_code": int(rc),
    "stdout_bytes": int(out_bytes),
    "duration_ms": int(dur_ms),
    "unique_flags_count": len(flags),
}
with open(out_path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record) + "\n")
PYEOF

cat "$TMP_OUT"
rm -f "$TMP_OUT"
exit "$RC"
