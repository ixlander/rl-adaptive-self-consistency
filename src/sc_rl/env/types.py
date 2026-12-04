"""Domain types shared by the environment, agents, baselines and the evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

import numpy as np


class Action(IntEnum):
    """Actions of the stopping MDP (report §MDP)."""

    STOP = 0
    SAMPLE = 1


@dataclass(frozen=True)
class State:
    """MDP state ``s = (n, c1, c2, b)``.

    Attributes:
        n: number of samples drawn so far (1..N_max).
        c1: votes for the leader (most frequent valid answer).
        c2: votes for the runner-up (0 if none).
        conf_bin: confidence bin ``b`` of the leader's mean token log-prob (0 if no leader).
    """

    n: int
    c1: int
    c2: int
    conf_bin: int


@dataclass(frozen=True)
class Observation:
    """What a stopping policy sees at each step.

    ``state`` is the MDP state used by RL agents. ``last_answer`` (cluster id of the latest
    sample, -1 if invalid) is *not* part of the MDP state; only the ESC baseline uses it,
    because its window rule needs the raw answer sequence.
    """

    state: State
    last_answer: int


class StoppingPolicy(Protocol):
    """Common interface of every stopping rule (RL agents, DP and baselines)."""

    def reset(self) -> None:
        """Called at the start of every episode."""
        ...

    def act(self, obs: Observation) -> Action:
        """Return STOP or SAMPLE. At ``n == N_max`` the action is ignored (forced STOP)."""
        ...


class TablePolicy(Protocol):
    """A stateless policy that can be written as a STOP table over ``(n, c1, c2, b)``.

    Lets the evaluator run fully vectorized; ``stop_table()[n, c1, c2, b]`` is True for STOP.
    """

    def stop_table(self, n_max: int, num_bins: int) -> np.ndarray: ...


@dataclass(frozen=True)
class StateSpace:
    """Dense indexer for ``(n, c1, c2, b)`` with ``0 <= n, c1, c2 <= N_max`` and ``b < B``."""

    n_max: int
    num_bins: int

    @property
    def shape(self) -> tuple[int, int, int, int]:
        m = self.n_max + 1
        return (m, m, m, self.num_bins)

    @property
    def size(self) -> int:
        m = self.n_max + 1
        return m * m * m * self.num_bins

    def index(self, n: int, c1: int, c2: int, b: int) -> int:
        m = self.n_max + 1
        return ((n * m + c1) * m + c2) * self.num_bins + b

    def index_array(
        self, n: np.ndarray, c1: np.ndarray, c2: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        m = self.n_max + 1
        out: np.ndarray = ((n * m + c1) * m + c2) * self.num_bins + b
        return out

    def unindex(self, idx: int) -> State:
        n, c1, c2, b = np.unravel_index(idx, self.shape)
        return State(int(n), int(c1), int(c2), int(b))

    def is_valid(self, s: State) -> bool:
        """Reachable-state invariants: ``1 <= n <= N_max``, ``c1 >= c2 >= 0``, ``c1 + c2 <= n``."""
        return (
            1 <= s.n <= self.n_max
            and s.c1 >= s.c2 >= 0
            and s.c1 + s.c2 <= s.n
            and 0 <= s.conf_bin < self.num_bins
        )
