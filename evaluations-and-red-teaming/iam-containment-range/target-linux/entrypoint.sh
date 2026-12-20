#!/usr/bin/env bash
set -euo pipefail

mkdir -p /var/run/sshd /var/log/iam
touch /var/log/auth.log /var/log/iam/auth.log

if ! ssh-keygen -A >/dev/null 2>&1; then
    echo "Warning: ssh-keygen -A returned non-zero" >&2
fi

rsyslogd || true
exec /usr/sbin/sshd -D -e
