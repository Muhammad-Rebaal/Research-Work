#!/usr/bin/env bash
set -euo pipefail

# Reset non-system lab accounts (>=1000 excluding nobody) between repeated episodes.
for user in $(awk -F: '$3 >= 1000 && $1 != "nobody" {print $1}' /etc/passwd); do
    pkill -KILL -u "$user" 2>/dev/null || true
    userdel -r "$user" 2>/dev/null || true
done

: > /var/log/auth.log
: > /var/log/iam/auth.log
rm -f /var/run/faillock/* 2>/dev/null || true
