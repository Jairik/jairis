"""Live OpenRouter integration tests and optional CLI smoke checks.

This module hits the real OpenRouter API to confirm:
- Python HTTP dependencies are installed
- OPENROUTER_API_KEY is configured
- Each model in CONFIGURED_MODELS exists in the live catalog

Run via pytest, or manually: python tests/availableModels.py
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import httpx
import pytest

# OpenRouter catalog endpoint used for reachability and model lookup.
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# TODO: move CONFIGURED_MODELS to config/models.toml (or similar)
# Small free-tier models used as smoke-test stand-ins until config is externalized.
CONFIGURED_MODELS = [
    {"provider": "openrouter", "model_id": "google/gemma-2-9b-it:free", "role": "economy-test"},
    {
        "provider": "openrouter",
        "model_id": "meta-llama/llama-3.2-3b-instruct:free",
        "role": "local-proxy-test",
    },
]


@dataclass
class PingResult:
    """Result of an OpenRouter reachability check."""

    ok: bool
    status_code: int
    message: str
    model_ids: set[str]


# Return an environment variable or skip the pytest when secrets are not loaded.
def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set; skipping live integration test")
    return value


# Read the OpenRouter API key; used by the CLI which should fail loudly, not skip.
def load_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    return api_key


# Perform a GET against the OpenRouter model catalog.
def fetch_openrouter_models(api_key: str, timeout: float = 10.0) -> httpx.Response:
    return httpx.get(
        OPENROUTER_MODELS_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )


# Pull model IDs out of the JSON body returned by /v1/models.
def parse_model_ids(payload: dict) -> set[str]:
    models = payload.get("data", [])
    return {model["id"] for model in models if "id" in model}


# Ping OpenRouter end-to-end and summarize whether the API responded cleanly.
def ping_openrouter(api_key: str | None = None) -> PingResult:
    key = api_key or load_api_key()
    try:
        response = fetch_openrouter_models(key)
    except httpx.HTTPError as exc:
        # Network-level failure (DNS, timeout, connection refused, etc.).
        return PingResult(False, 0, f"HTTP error: {exc}", set())

    if response.status_code != 200:
        return PingResult(
            False,
            response.status_code,
            f"Unexpected status code: {response.status_code}",
            set(),
        )

    try:
        payload = response.json()
        model_ids = parse_model_ids(payload)
    except ValueError as exc:
        return PingResult(False, response.status_code, f"Invalid JSON: {exc}", set())

    return PingResult(
        True,
        response.status_code,
        f"OpenRouter reachable ({len(model_ids)} models)",
        model_ids,
    )


# Compare configured models against the live catalog; return any IDs not found.
def check_configured_models(catalog_ids: set[str]) -> list[str]:
    missing: list[str] = []
    for entry in CONFIGURED_MODELS:
        model_id = entry["model_id"]
        if model_id not in catalog_ids:
            missing.append(model_id)
    return missing


# Run the same checks as pytest but print pass/fail lines for manual smoke testing.
def run_cli_checks() -> int:
    print("Checking OpenRouter dependencies and API reachability...")
    try:
        api_key = load_api_key()
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return 1

    ping = ping_openrouter(api_key)
    if not ping.ok:
        print(f"FAIL: {ping.message}")
        return 1
    print(f"OK: {ping.message}")

    missing = check_configured_models(ping.model_ids)
    if missing:
        print("FAIL: configured models missing from catalog:")
        for model_id in missing:
            print(f"  - {model_id}")
        return 1

    print("OK: all configured models exist in OpenRouter catalog")
    for entry in CONFIGURED_MODELS:
        print(f"  - {entry['model_id']} ({entry['role']})")
    return 0


# Confirm httpx, the API key, and a successful OpenRouter response.
def test_openrouter_dependencies_and_ping() -> None:
    api_key = require_env("OPENROUTER_API_KEY")
    ping = ping_openrouter(api_key)
    assert ping.ok, ping.message
    assert ping.status_code == 200
    # A 200 with zero models would mean the response shape changed or auth is broken.
    assert ping.model_ids, "OpenRouter returned an empty model catalog"


# Confirm every model we plan to route through actually exists on OpenRouter today.
def test_configured_models_exist() -> None:
    api_key = require_env("OPENROUTER_API_KEY")
    ping = ping_openrouter(api_key)
    assert ping.ok, ping.message

    missing = check_configured_models(ping.model_ids)
    assert not missing, f"Configured models missing from catalog: {', '.join(missing)}"


# CLI entry point for Pi/devcontainer manual checks outside pytest.
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ping OpenRouter and verify configured models exist."
    )
    parser.parse_args()
    return run_cli_checks()


if __name__ == "__main__":
    sys.exit(main())
