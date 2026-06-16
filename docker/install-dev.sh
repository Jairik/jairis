#!/usr/bin/env bash
# Extra tooling for interactive development inside the dev container.
# Adds C build deps required by tts/Makefile (pkg-config, ICU/sndfile headers).
set -euo pipefail

apt-get update
apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libicu-dev \
    libsndfile1-dev \
    pkg-config \
    zsh
rm -rf /var/lib/apt/lists/*
