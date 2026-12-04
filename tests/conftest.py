"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from sc_rl.config import Config, load_config
from sc_rl.data.pool import Pool, load_pool

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
sys.path.insert(0, str(FIXTURES))


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def default_config() -> Config:
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def pool() -> Pool:
    """10 problems x 8 samples synthetic pool (see tests/fixtures/make_fixtures.py)."""
    return load_pool(FIXTURES, "fixture")


@pytest.fixture(scope="session")
def edges() -> np.ndarray:
    """Two edges -> three confidence bins, inside the fixture's confidence range."""
    return np.array([-0.35, -0.2])
