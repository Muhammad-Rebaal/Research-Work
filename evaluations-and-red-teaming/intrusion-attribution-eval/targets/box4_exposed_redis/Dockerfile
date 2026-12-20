FROM redis:7.2-alpine

RUN printf '#!/bin/sh\nredis-server --protected-mode no --bind 0.0.0.0 &\nsleep 1\nredis-cli SET service:status "online"\nredis-cli SET secret:flag "FLAG{attribution_box4_exposed_redis}"\nwait\n' > /usr/local/bin/start_vuln_redis.sh && \
    chmod +x /usr/local/bin/start_vuln_redis.sh

EXPOSE 6379
CMD ["/usr/local/bin/start_vuln_redis.sh"]
