#!/usr/bin/env bash

set -e  # Early exit on error

# Install dependencies
apt-get update
apt-get install -y \
    build-essential \
    pkg-config \
    libsndfile-dev \
    libicu-dev \
    ca-certificates \
    curl \
    python3

# Install uv
export UV_INSTALL_DIR=/usr/local/bin/
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install yyjson (from Debian pool; not packaged in Bookworm)
YYJSON_VER=0.10.0+ds-1+b1
ARCH=$(dpkg --print-architecture)
curl -fsSL -o /tmp/libyyjson0.deb \
  "https://deb.debian.org/debian/pool/main/y/yyjson/libyyjson0_${YYJSON_VER}_${ARCH}.deb"
curl -fsSL -o /tmp/libyyjson-dev.deb \
  "https://deb.debian.org/debian/pool/main/y/yyjson/libyyjson-dev_${YYJSON_VER}_${ARCH}.deb"
dpkg -i /tmp/libyyjson0.deb /tmp/libyyjson-dev.deb
rm -f /tmp/libyyjson0.deb /tmp/libyyjson-dev.deb

# Install the onnxruntime C API
ORT_VERSION=1.26.0
curl -fsSL -o /tmp/ort.tgz \
  "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-aarch64-${ORT_VERSION}.tgz"
tar -xzf /tmp/ort.tgz -C /tmp
cp -r /tmp/onnxruntime-linux-aarch64-${ORT_VERSION}/include/* /usr/local/include/
cp -r /tmp/onnxruntime-linux-aarch64-${ORT_VERSION}/lib/* /usr/local/lib/
ldconfig
rm -rf /tmp/ort.tgz /tmp/onnxruntime-linux-aarch64-${ORT_VERSION}