# Production image for Raspberry Pi 4/5 (arm64). Build with:
#   docker buildx build --platform linux/arm64 -t jairis .
FROM --platform=linux/arm64 debian:bookworm-slim

COPY docker/install-runtime.sh /tmp/install-runtime.sh
RUN chmod +x /tmp/install-runtime.sh && /tmp/install-runtime.sh

ENV ONNXRUNTIME_ROOT=/opt/onnxruntime
ENV LD_LIBRARY_PATH="/opt/onnxruntime/lib:${LD_LIBRARY_PATH}"

WORKDIR /app

# Application code (random/ is excluded via .dockerignore).
COPY . .

EXPOSE 8000

CMD ["sleep", "infinity"]
