FROM debian:bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openssh-server \
        rsyslog \
        sudo \
        passwd \
        procps \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /var/run/sshd /var/log/iam /etc/ssh/sshd_config.d

COPY sshd_lab.conf /etc/ssh/sshd_config.d/99-iam-lab.conf
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY pam_reset.sh /usr/local/bin/pam_reset.sh

RUN chmod +x /usr/local/bin/entrypoint.sh /usr/local/bin/pam_reset.sh

EXPOSE 22
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
