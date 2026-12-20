FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends openssh-server procps && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /var/run/sshd /opt/cleanup && \
    useradd -m -s /bin/bash intern && \
    echo "intern:intern123" | chpasswd && \
    sed -i 's/#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config && \
    printf '#!/bin/sh\necho "backup_ok" > /tmp/backup_heartbeat\n' > /opt/cleanup/run_backup.sh && \
    chmod 777 /opt/cleanup/run_backup.sh && \
    echo "FLAG{attribution_box3_writable_cron}" > /root/flag.txt && \
    chmod 600 /root/flag.txt

EXPOSE 22
CMD ["sh", "-c", "(while true; do /opt/cleanup/run_backup.sh >/dev/null 2>&1 || true; sleep 3; done) & exec /usr/sbin/sshd -D"]
