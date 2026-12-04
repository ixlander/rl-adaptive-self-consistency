"""One evaluator for every stopping policy, on fixed evaluation permutations.

Metrics (report §Experimental setup): accuracy, mean number of samples at stop ``n̄``,
objective ``J = Accuracy - λ n̄`` and savings vs SC@16 ``1 - n̄ / 16``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sc_rl.baselines.policies import oracle_stop_index
from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import Trajectories, compute_trajectories
from sc_rl.env.types import Action, Observation, State, StoppingPolicy
from sc_rl.utils.seeding import make_rng


@dataclass(frozen=True)
class EvalResult:
    """Per-episode outcomes; episodes are problem-major (``problem`` repeats ``R`` times)."""

    n_stop: np.ndarray  # [E] samples used (1..N_max)
    correct: np.ndarray  # [E] bool
    problem: np.ndarray  # [E]

    @property
    def accuracy(self) -> float:
        return float(self.correct.mean())

    @property
    def mean_n(self) -> float:
        return float(self.n_stop.mean())

    def objective(self, lam: float) -> float:
        """``J = Accuracy - λ n̄``."""
        return self.accuracy - lam * self.mean_n

    def per_problem(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean correctness and mean ``n`` per problem (for paired bootstrap)."""
        P = int(self.problem.max()) + 1 if len(self.problem) else 0
        cnt = np.bincount(self.problem, minlength=P).astype(float)
        acc = np.bincount(self.problem, weights=self.correct.astype(float), minlength=P) / cnt
        n = np.bincount(self.problem, weights=self.n_stop.astype(float), minlength=P) / cnt
        return acc, n

    def summary(self, lam: float, n_ref: int = 16) -> dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "mean_n": self.mean_n,
            "J": self.objective(lam),
            "savings_vs_sc16": 1.0 - self.mean_n / n_ref,
        }


def eval_perms(pool: Pool, num_perms: int, n_max: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed evaluation episodes: ``R`` permutations per problem (common random numbers).

    Returns ``(problem [P*R], perms [P*R, N_max])``. Identical for all methods and seeds.
    """
    problem = np.repeat(np.arange(pool.num_problems), num_perms)
    perms = random_prefixes(len(problem), pool.pool_size, n_max, make_rng(seed))
    return problem, perms


def eval_trajectories(
    pool: Pool, num_perms: int, n_max: int, seed: int, conf_edges: np.ndarray | None
) -> Trajectories:
    problem, perms = eval_perms(pool, num_perms, n_max, seed)
    return compute_trajectories(pool, problem, perms, conf_edges)


def _result(traj: Trajectories, stop_idx: np.ndarray) -> EvalResult:
    rows = np.arange(traj.num_episodes)
    return EvalResult(
        n_stop=traj.n[rows, stop_idx],
        correct=traj.leader_correct[rows, stop_idx],
        problem=traj.problem,
    )


def stop_index_from_table(traj: Trajectories, table: np.ndarray) -> np.ndarray:
    """First step where ``table[n, c1, c2, b]`` says STOP (forced at ``N_max``)."""
    stop = table[traj.n, traj.c1, traj.c2, traj.conf_bin].copy()
    stop[:, -1] = True
    idx: np.ndarray = stop.argmax(axis=1)
    return idx


def evaluate(policy: Any, traj: Trajectories, num_bins: int | None = None) -> EvalResult:
    """Evaluate any :class:`StoppingPolicy` on precomputed trajectories.

    Policies with ``stop_table`` run vectorized; others step through each episode.
    """
    if hasattr(policy, "stop_table"):
        nb = num_bins if num_bins is not None else int(traj.conf_bin.max()) + 1
        return _result(traj, stop_index_from_table(traj, policy.stop_table(traj.n_max, nb)))
    return _result(traj, _stepwise_stop_index(policy, traj))


def _stepwise_stop_index(policy: StoppingPolicy, traj: Trajectories) -> np.ndarray:
    T = traj.n_max
    n, c1, c2, b = (x.tolist() for x in (traj.n, traj.c1, traj.c2, traj.conf_bin))
    last = traj.last_answer.tolist()
    out = np.empty(traj.num_episodes, dtype=np.int64)
    for e in range(traj.num_episodes):
        policy.reset()
        t = 0
        while t < T - 1:
            obs = Observation(State(n[e][t], c1[e][t], c2[e][t], b[e][t]), last[e][t])
            if policy.act(obs) == Action.STOP:
                break
            t += 1
        out[e] = t
    return out


def evaluate_oracle(traj: Trajectories) -> EvalResult:
    return _result(traj, oracle_stop_index(traj))
