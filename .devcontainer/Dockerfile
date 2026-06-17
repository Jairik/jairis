# Dev container for Raspberry Pi - Emulating the ARM architecture
FROM --platform=linux/arm64 debian:bookworm

# Run the install scripts
COPY scripts/install-deps.sh /tmp/install-deps.sh
RUN /tmp/install-deps.sh && rm /tmp/install-deps.sh

# Development tooling
RUN apt-get update \
    && apt-get install -y --no-install-recommends  git ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
