#!/usr/bin/env bash
# Shared base packages for deployment and dev images.
# Also installs TTS runtime libraries (yyjson, ONNX Runtime, libsndfile, ICU).
set -euo pipefail

# ONNX Runtime release pinned for reproducible image builds.
readonly ONNXRUNTIME_VERSION="1.20.1"
readonly YYJSON_VERSION="0.10.0"

# Download and unpack the official ONNX Runtime C/C++ bundle for this CPU arch.
install_onnxruntime() {
    local arch ort_arch tarball url extract_dir
    arch="$(dpkg --print-architecture)"
    case "${arch}" in
        amd64) ort_arch="x64" ;;
        arm64) ort_arch="aarch64" ;;
        *)
            echo "Unsupported architecture for ONNX Runtime: ${arch}" >&2
            return 1
            ;;
    esac

    tarball="onnxruntime-linux-${ort_arch}-${ONNXRUNTIME_VERSION}.tgz"
    url="https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/${tarball}"
    extract_dir="onnxruntime-linux-${ort_arch}-${ONNXRUNTIME_VERSION}"

    curl -fsSL "${url}" -o "/tmp/${tarball}"
    rm -rf /opt/onnxruntime
    tar -xzf "/tmp/${tarball}" -C /opt
    mv "/opt/${extract_dir}" /opt/onnxruntime
    rm -f "/tmp/${tarball}"
}

# Build yyjson from source; bookworm does not ship a libyyjson-dev package.
install_yyjson() {
    local src_dir="/tmp/yyjson-${YYJSON_VERSION}"
    local build_dir="/tmp/yyjson-build"

    curl -fsSL "https://github.com/ibireme/yyjson/archive/refs/tags/${YYJSON_VERSION}.tar.gz" \
        | tar -xz -C /tmp

    cmake -S "${src_dir}" -B "${build_dir}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DYYJSON_BUILD_TESTS=OFF
    cmake --build "${build_dir}" -j"$(nproc)"
    cmake --install "${build_dir}"

    ldconfig
    rm -rf "${src_dir}" "${build_dir}"
}

apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    curl \
    git \
    libicu72 \
    libsndfile1 \
    openssh-client \
    wget
rm -rf /var/lib/apt/lists/*

install_yyjson
install_onnxruntime

# Make ONNX Runtime visible to shells and the tts Makefile check.
cat >/etc/profile.d/jairis-tts.sh <<'EOF'
export ONNXRUNTIME_ROOT=/opt/onnxruntime
export LD_LIBRARY_PATH="/opt/onnxruntime/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
EOF
chmod 644 /etc/profile.d/jairis-tts.sh
