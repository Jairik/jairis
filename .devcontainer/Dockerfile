# Dev image: same base stack as deployment, plus build/interactive tools.
# Uses the host architecture so local development stays fast on x86 machines.
FROM debian:bookworm-slim

COPY docker/install-runtime.sh docker/install-dev.sh /tmp/
RUN chmod +x /tmp/install-runtime.sh /tmp/install-dev.sh && \
    /tmp/install-runtime.sh && \
    /tmp/install-dev.sh

ENV ONNXRUNTIME_ROOT=/opt/onnxruntime
ENV LD_LIBRARY_PATH="/opt/onnxruntime/lib:${LD_LIBRARY_PATH}"

WORKDIR /workspace

# Repo is bind-mounted here by devcontainer.json.
CMD ["sleep", "infinity"]
