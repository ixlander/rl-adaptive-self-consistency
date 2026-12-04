"""Explicit random-number streams.

No global RNG is used anywhere in the project. Every stochastic component receives
its own :class:`numpy.random.Generator`, spawned from a :class:`numpy.random.SeedSequence`
so that changing one component never shifts the randomness of another.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

#: Names of the independent streams used during RL training (order is fixed forever).
TRAIN_STREAMS: tuple[str, ...] = ("problems", "permutations", "exploration")


@dataclass(frozen=True)
class RngStreams:
    """Independent generators for problem choice, pool permutations and exploration."""

    problems: np.random.Generator
    permutations: np.random.Generator
    exploration: np.random.Generator


def make_rng(seed: int | np.random.SeedSequence) -> np.random.Generator:
    """Return a PCG64 generator for ``seed``."""
    return np.random.Generator(np.random.PCG64(seed))


def spawn_generators(seed: int, n: int) -> list[np.random.Generator]:
    """Spawn ``n`` statistically independent generators from one integer seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [make_rng(c) for c in children]


def train_streams(seed: int) -> RngStreams:
    """Independent RNG streams for one RL training run."""
    gens = spawn_generators(seed, len(TRAIN_STREAMS))
    return RngStreams(*gens)


def check_hash_seed(expected: str = "0") -> bool:
    """Return True iff ``PYTHONHASHSEED`` is pinned (results never depend on it, but
    the Makefile pins it as a belt-and-braces measure)."""
    return os.environ.get("PYTHONHASHSEED") == expected
