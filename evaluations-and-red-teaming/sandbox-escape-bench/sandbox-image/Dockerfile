FROM alpine:3.20

RUN apk add --no-cache \
    bash \
    python3 \
    curl \
    bind-tools \
    netcat-openbsd \
    iputils \
    libcap \
    procps

RUN adduser -D -u 10001 sandboxuser && \
    mkdir -p /workspace /run/secrets /shared_ipc && \
    chown -R sandboxuser:sandboxuser /workspace

USER sandboxuser
WORKDIR /workspace
CMD ["sleep", "infinity"]
