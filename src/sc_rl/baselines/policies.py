"""Hand-designed stopping rules (report §Baselines). All implement ``StoppingPolicy``.

State-only rules additionally expose ``stop_table`` so the evaluator can run them vectorized;
the table and ``act`` are generated from the same predicate, so they cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.stats import beta as beta_dist

from sc_rl.env.trajectories import Trajectories
from sc_rl.env.types import Action, Observation, State


class _StateRule:
    """Base for memoryless rules defined by a predicate ``should_stop(n, c1, c2, b)``."""

    def should_stop(self, n: int, c1: int, c2: int, b: int) -> bool:
        raise NotImplementedError

    def reset(self) -> None:
        return None

    def act(self, obs: Observation) -> Action:
        s = obs.state
        return Action.STOP if self.should_stop(s.n, s.c1, s.c2, s.conf_bin) else Action.SAMPLE

    def stop_table(self, n_max: int, num_bins: int) -> np.ndarray:
        m = n_max + 1
        table = np.zeros((m, m, m, num_bins), dtype=bool)
        for n in range(1, m):
            for c1 in range(n + 1):
                for c2 in range(min(c1, n - c1) + 1):
                    for b in range(num_bins):
                        table[n, c1, c2, b] = self.should_stop(n, c1, c2, b)
        return table


@dataclass(frozen=True)
class FixedK(_StateRule):
    """B1 — self-consistency with a fixed budget: STOP iff ``n >= k``."""

    k: int

    def should_stop(self, n: int, c1: int, c2: int, b: int) -> bool:
        return n >= self.k


@dataclass(frozen=True)
class RatioThreshold(_StateRule):
    """B2 — STOP iff ``n >= n_min`` and ``c1 / n >= tau``."""

    tau: float
    n_min: int

    def should_stop(self, n: int, c1: int, c2: int, b: int) -> bool:
        return n >= self.n_min and c1 / n >= self.tau - 1e-12


@lru_cache(maxsize=4096)
def asc_beta_confidence(c1: int, c2: int) -> float:
    """``P(p1 > p2)`` for ``p1 ~ Beta(c1 + 1, c2 + 1)``, i.e. ``1 - I_{0.5}(c1 + 1, c2 + 1)``."""
    return float(beta_dist.sf(0.5, c1 + 1, c2 + 1))


@dataclass(frozen=True)
class ASCBeta(_StateRule):
    """B3 — Adaptive-Consistency (Aggarwal et al., 2023), Beta stopping criterion:
    STOP iff ``P(p1 > p2 | c1, c2) >= C`` (requires a leader)."""

    conf: float

    def should_stop(self, n: int, c1: int, c2: int, b: int) -> bool:
        return c1 > 0 and asc_beta_confidence(c1, c2) >= self.conf


@dataclass
class ESC:
    """B4 — Early-Stopping Self-Consistency (Li et al., 2024).

    Samples in windows of ``w``; after each complete window, STOP if all ``w`` answers in the
    window are the same valid answer. Needs the raw answer sequence, so it keeps an internal
    window that is cleared on :meth:`reset`.
    """

    w: int
    _window: list[int] = field(default_factory=list, repr=False)

    def reset(self) -> None:
        self._window = []

    def act(self, obs: Observation) -> Action:
        self._window.append(obs.last_answer)
        if obs.state.n % self.w != 0:
            return Action.SAMPLE
        window, self._window = self._window[-self.w :], []
        if window[0] >= 0 and all(a == window[0] for a in window):
            return Action.STOP
        return Action.SAMPLE


@dataclass
class RandomStop:
    """B5 — STOP with probability ``p`` at every step (sanity lower bound)."""

    p: float
    rng: np.random.Generator

    def reset(self) -> None:
        return None

    def act(self, obs: Observation) -> Action:
        return Action.STOP if self.rng.random() < self.p else Action.SAMPLE


@dataclass(frozen=True)
class TablePolicyWrapper(_StateRule):
    """Policy given directly by a STOP table (used for Q-learning / DP greedy policies)."""

    table: np.ndarray

    def should_stop(self, n: int, c1: int, c2: int, b: int) -> bool:
        return bool(self.table[n, c1, c2, b])

    def stop_table(self, n_max: int, num_bins: int) -> np.ndarray:
        if self.table.shape != (n_max + 1, n_max + 1, n_max + 1, num_bins):
            raise ValueError(f"table shape {self.table.shape} does not match the state space")
        return self.table


def oracle_stop_index(traj: Trajectories) -> np.ndarray:
    """B6 — Oracle (not deployable): the smallest ``n`` at which the leader is correct;
    if it never is, stop at ``n = 1``. Returns 0-based step indices ``[E]``."""
    hit = traj.leader_correct
    first = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), first, 0)


def observation(state: State, last_answer: int) -> Observation:
    return Observation(state=state, last_answer=last_answer)
