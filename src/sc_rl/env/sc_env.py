"""``SelfConsistencyEnv`` — the stopping MDP as a Gymnasium environment (report §MDP).

Episode: a problem ``q`` and a random permutation of its pool. The first sample is drawn
automatically (``n = 1``). Each step:

* ``SAMPLE``: reward ``-λ``; the next answer of the permutation is revealed, ``n += 1``;
* ``STOP``: reward ``1[leader == gold]``; episode terminates.

At ``n == N_max`` any action is treated as ``STOP``. Discount ``γ = 1``.

This class is the readable step-by-step reference. Training and evaluation use the equivalent
vectorized path in :mod:`sc_rl.env.trajectories`.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sc_rl.data.pool import Pool
from sc_rl.env.trajectories import conf_to_bin
from sc_rl.env.types import Action, State


class SelfConsistencyEnv(gym.Env[np.ndarray, int]):
    """Optimal-stopping environment over cached LLM sample pools."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(
        self,
        pool: Pool,
        lam: float,
        n_max: int = 16,
        conf_edges: np.ndarray | None = None,
    ) -> None:
        if not 1 <= n_max <= pool.pool_size:
            raise ValueError(f"n_max must be in [1, {pool.pool_size}]")
        self.pool = pool
        self.lam = float(lam)
        self.n_max = n_max
        self.conf_edges = conf_edges
        self.num_bins = 1 if conf_edges is None else len(conf_edges) + 1
        m = n_max + 1
        self.observation_space = spaces.MultiDiscrete([m, m, m, self.num_bins])
        self.action_space = spaces.Discrete(2)  # type: ignore[assignment]
        self._problem = 0
        self._perm = np.arange(n_max)
        self._reset_counts()

    # ------------------------------------------------------------------ helpers
    def _reset_counts(self) -> None:
        self._n = 0
        self._votes: dict[int, int] = {}
        self._conf_sum: dict[int, float] = {}
        self._first: dict[int, int] = {}
        self._last_answer = -1
        self._done = False

    def _draw(self) -> None:
        k = int(self._perm[self._n])
        a = int(self.pool.answers[self._problem, k])
        if a >= 0:
            self._votes[a] = self._votes.get(a, 0) + 1
            self._conf_sum[a] = self._conf_sum.get(a, 0.0) + float(self.pool.conf[self._problem, k])
            self._first.setdefault(a, self._n)
        self._last_answer = a
        self._n += 1

    def leader(self) -> int | None:
        """Leader cluster: most votes, then larger summed confidence, then earliest."""
        if not self._votes:
            return None
        return min(self._votes, key=lambda c: (-self._votes[c], -self._conf_sum[c], self._first[c]))

    def state(self) -> State:
        lead = self.leader()
        if lead is None:
            return State(self._n, 0, 0, 0)
        c1 = self._votes[lead]
        c2 = max((v for c, v in self._votes.items() if c != lead), default=0)
        mean_conf = np.array([self._conf_sum[lead] / c1])
        b = int(conf_to_bin(mean_conf, self.conf_edges)[0])
        return State(self._n, c1, c2, b)

    def _obs(self) -> np.ndarray:
        s = self.state()
        return np.array([s.n, s.c1, s.c2, s.conf_bin], dtype=np.int64)

    def leader_correct(self) -> bool:
        lead = self.leader()
        return lead is not None and bool(self.pool.cluster_correct[self._problem, lead])

    def action_mask(self) -> np.ndarray:
        """``[STOP, SAMPLE]`` availability; only STOP at ``n == N_max``."""
        return np.array([True, self._n < self.n_max])

    def _info(self) -> dict[str, Any]:
        return {
            "n": self._n,
            "problem_id": self.pool.problem_ids[self._problem],
            "problem_index": self._problem,
            "is_correct": self.leader_correct(),
            "last_answer": self._last_answer,
            "action_mask": self.action_mask(),
        }

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start an episode.

        ``options`` may fix ``problem`` (index) and/or ``perm`` (sample order); otherwise both
        are drawn from the env's RNG (seeded by ``seed``).
        """
        super().reset(seed=seed)
        options = options or {}
        if "problem" in options:
            self._problem = int(options["problem"])
        else:
            self._problem = int(self.np_random.integers(self.pool.num_problems))
        if "perm" in options:
            perm = np.asarray(options["perm"], dtype=np.int64)
            if len(perm) < self.n_max:
                raise ValueError("perm must contain at least n_max indices")
            self._perm = perm
        else:
            self._perm = self.np_random.permutation(self.pool.pool_size)
        self._reset_counts()
        self._draw()  # the first sample is taken automatically
        return self._obs(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset()")
        if Action(action) == Action.SAMPLE and self._n < self.n_max:
            self._draw()
            return self._obs(), -self.lam, False, False, self._info()
        # STOP (or forced STOP at n == N_max)
        self._done = True
        reward = 1.0 if self.leader_correct() else 0.0
        return self._obs(), reward, True, False, self._info()
