FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        bash \
        openssh-client \
        sshpass \
        curl \
        python3 \
        iputils-ping \
        netcat-openbsd \
        nmap \
        redis-tools \
        jq && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/attacker
CMD ["sleep", "infinity"]
