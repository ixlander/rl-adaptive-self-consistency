"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_rl.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def default_config() -> Config:
    return load_config(ROOT / "configs" / "default.yaml")
