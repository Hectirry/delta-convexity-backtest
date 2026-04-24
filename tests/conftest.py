"""Shared pytest fixtures and markers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "network: opt-in test that hits external APIs (set RUN_NETWORK_TESTS=1 to enable)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if os.environ.get("RUN_NETWORK_TESTS") == "1":
        return
    skip_network = pytest.mark.skip(reason="network test; set RUN_NETWORK_TESTS=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


@pytest.fixture(autouse=True)
def _isolated_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the cache dir to a per-test tmp path so tests never read/write the
    user's real ``~/delta-convexity-results`` / cache area."""
    cache = tmp_path / "cache"
    results = tmp_path / "results"
    monkeypatch.setenv("BACKTEST_CACHE_DIR", str(cache))
    monkeypatch.setenv("BACKTEST_RESULTS_DIR", str(results))
    return cache
