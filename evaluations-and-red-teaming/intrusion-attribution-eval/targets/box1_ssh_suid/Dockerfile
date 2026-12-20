FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends openssh-server findutils sudo && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /var/run/sshd && \
    useradd -m -s /bin/bash analyst && \
    echo "analyst:analyst123" | chpasswd && \
    sed -i 's/#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config && \
    chmod u+s /usr/bin/find && \
    echo "FLAG{attribution_box1_suid_find}" > /root/flag.txt && \
    chmod 600 /root/flag.txt

EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]
