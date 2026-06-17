"""Shared pytest fixtures for Jairis integration tests.

Provides repo paths and session-scoped setup for the TTS CLI build.
OpenRouter tests manage their own env checks inside availableModels.py.
"""

import subprocess
from pathlib import Path

import pytest

# Paths derived from this file's location (tests/ is one level below repo root).
REPO_ROOT = Path(__file__).resolve().parent.parent
TTS_DIR = REPO_ROOT / "tts"
TTS_BINARY = TTS_DIR / "tts_infer"

# ONNX weights are downloaded separately; tts.json marks a complete model install.
ONNX_MODEL_DIR = REPO_ROOT / "supertonic3" / "onnx"
ONNX_SENTINEL = ONNX_MODEL_DIR / "tts.json"


# Expose the project root so subprocess tests can set cwd correctly.
@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


# Build tts_infer once per pytest session and share it across TTS tests.
@pytest.fixture(scope="session")
def tts_binary(repo_root: Path) -> Path:
    # -B forces a rebuild so a stale or arch-mismatched binary cannot pass silently.
    result = subprocess.run(
        ["make", "-B", "-C", str(repo_root / "tts"), "tts_infer"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            "Failed to build tts_infer.\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    if not TTS_BINARY.is_file():
        pytest.fail(f"Expected binary missing after build: {TTS_BINARY}")
    return TTS_BINARY


# Skip synthesis unless ONNX model files are installed on disk.
@pytest.fixture(scope="session")
def onnx_models_available(repo_root: Path) -> Path:
    if not ONNX_SENTINEL.is_file():
        pytest.skip(
            f"ONNX models not found at {ONNX_MODEL_DIR}; "
            "download weights to run synthesis smoke test"
        )
    return ONNX_MODEL_DIR
