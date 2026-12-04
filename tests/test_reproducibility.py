"""Bit-exact reproducibility of training (CLAUDE.md §15.7, level 5)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sc_rl.agents.q_learning import train
from sc_rl.config import Config
from sc_rl.data.pool import Pool

GOLDEN = Path(__file__).parent / "golden" / "q_small.npz"


def _small_run(pool: Pool, cfg: Config, seed: int) -> np.ndarray:
    qcfg = replace(cfg.qlearning, log_every=1000, eval_every=10**9)
    edges = np.array([-0.35, -0.2])
    return train(pool, 0.01, qcfg, n_max=6, conf_edges=edges, seed=seed, episodes=5000).q


def test_same_seed_identical(pool: Pool, default_config: Config) -> None:
    a = _small_run(pool, default_config, 0)
    b = _small_run(pool, default_config, 0)
    assert np.array_equal(a, b)


def test_different_seeds_differ(pool: Pool, default_config: Config) -> None:
    assert not np.array_equal(
        _small_run(pool, default_config, 0), _small_run(pool, default_config, 1)
    )


def test_matches_golden(pool: Pool, default_config: Config) -> None:
    # Regenerate (only after an intended change) with `python tests/test_reproducibility.py`.
    if not GOLDEN.exists():  # pragma: no cover
        pytest.skip("golden file missing")
    with np.load(GOLDEN) as z:
        assert np.array_equal(_small_run(pool, default_config, 0), z["q"])


if __name__ == "__main__":  # regenerate the golden file (only after an intended change)
    import sys

    sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
    from sc_rl.config import load_config
    from sc_rl.data.pool import load_pool

    root = Path(__file__).resolve().parents[1]
    q = _small_run(
        load_pool(root / "tests" / "fixtures", "fixture"),
        load_config(root / "configs" / "default.yaml"),
        0,
    )
    GOLDEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN, q=q)
    print(f"wrote {GOLDEN}")
