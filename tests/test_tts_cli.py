"""Integration tests for the C TTS CLI built from tts/tts_cli.c.

These tests compile tts_infer via make and exercise the binary directly.
Synthesis is optional and skipped when ONNX weights are not installed locally.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest


# Confirm the make build produced the expected tts_infer executable.
def test_tts_cli_builds(tts_binary: Path) -> None:
    assert tts_binary.is_file()
    assert tts_binary.name == "tts_infer"


# Confirm the CLI parses --help without needing models or input text.
def test_tts_cli_help(tts_binary: Path, repo_root: Path) -> None:
    # Run from repo root so default relative paths in usage text stay accurate.
    result = subprocess.run(
        [str(tts_binary), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    assert "--text TEXT" in result.stdout


# Default style path should resolve when cwd is tts/, not only repo root.
def test_tts_cli_default_style_from_tts_dir(tts_binary: Path, repo_root: Path) -> None:
    style_path = repo_root / "tts" / "styles" / "voice-1" / "voice-1.json"
    if not style_path.is_file():
        pytest.skip(f"default style file missing: {style_path}")

    result = subprocess.run(
        [str(tts_binary), "--text", "hello"],
        cwd=repo_root / "tts",
        capture_output=True,
        text=True,
        check=False,
    )

    missing_style_error = "required file is missing or unreadable: tts/styles/voice-1/voice-1.json"
    assert missing_style_error not in result.stderr, (
        f"default style path failed from tts/ cwd\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    # Style should load; without ONNX weights the next failure is model discovery.
    assert "Using CPU for inference" in result.stdout or "Loaded 1 voice styles" in result.stdout, (
        f"expected style load before model init\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


# End-to-end smoke: synthesize a short clip when ONNX weights are present.
def test_tts_cli_synthesis(tts_binary: Path, repo_root: Path, onnx_models_available: Path) -> None:
    # NamedTemporaryFile gives us a unique path; delete=False so the CLI can write it.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        output_path = Path(tmp_file.name)

    try:
        result = subprocess.run(
            [
                str(tts_binary),
                "--text",
                "hello",
                "--model-dir",
                str(onnx_models_available),
                "--output",
                str(output_path),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"synthesis failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert output_path.is_file(), "expected WAV output file"
        assert output_path.stat().st_size > 0, "expected non-empty WAV output"
        assert "Synthesis completed successfully" in result.stdout
    finally:
        # Always remove the temp WAV so repeated runs do not leave artifacts behind.
        if output_path.is_file():
            output_path.unlink()
