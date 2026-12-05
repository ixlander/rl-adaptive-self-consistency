"""Tabular Q-learning (and SARSA) for the stopping MDP (report §Algorithm).

Update (off-policy TD control, Sutton & Barto §6.5)::

    Q(s,a) <- Q(s,a) + α_t(s,a) [ r + γ max_a' Q(s',a') - Q(s,a) ],   Q(terminal, ·) = 0

with γ = 1, ``r = -λ`` for SAMPLE and ``r = 1[leader correct]`` for STOP (terminal).
At ``n = N_max`` only STOP is available, so the max over ``a'`` there is ``Q(s', STOP)``.

* step size ``α_t(s,a) = max(α_min, N(s,a)^-0.7)`` (visit counts) or a constant;
* ε-greedy behaviour policy, ε decays linearly from ``eps_start`` to ``eps_end`` over the first
  ``eps_decay_frac`` of episodes; ties in the greedy policy -> STOP.

SARSA (on-policy) uses ``Q(s', a')`` with ``a'`` drawn from the same ε-greedy policy.

Because the state sequence of an episode does not depend on the actions, episodes are
precomputed in chunks with :func:`~sc_rl.env.trajectories.compute_trajectories` and the TD loop
only walks along them — equivalent to stepping the environment, but much faster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from sc_rl.config import QLearningConfig
from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import Trajectories, compute_trajectories
from sc_rl.env.types import Action, StateSpace
from sc_rl.eval.evaluate import evaluate
from sc_rl.utils.seeding import train_streams

Method = Literal["q_learning", "sarsa"]
STOP, SAMPLE = int(Action.STOP), int(Action.SAMPLE)


@dataclass
class TrainResult:
    """Learned Q-table plus diagnostics."""

    q: np.ndarray  # [S, 2]
    visits: np.ndarray  # [S, 2]
    space: StateSpace
    curve_episodes: list[int] = field(default_factory=list)
    curve_return: list[float] = field(default_factory=list)
    val_episodes: list[int] = field(default_factory=list)
    val_objective: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    val_mean_n: list[float] = field(default_factory=list)

    def stop_table(self, n_max: int | None = None, num_bins: int | None = None) -> np.ndarray:
        """Greedy policy as a STOP table over ``(n, c1, c2, b)``; ties -> STOP."""
        return greedy_stop_table(self.q, self.space)


def greedy_stop_table(q: np.ndarray, space: StateSpace) -> np.ndarray:
    """``True`` where ``Q(s, STOP) >= Q(s, SAMPLE)`` (and always at ``n = N_max``)."""
    stop = (q[:, STOP] >= q[:, SAMPLE]).reshape(space.shape)
    stop[space.n_max] = True
    return stop


def epsilon_at(episode: int, total: int, cfg: QLearningConfig) -> float:
    """Linear decay ``eps_start -> eps_end`` over the first ``eps_decay_frac`` of training."""
    frac = min(1.0, episode / max(1.0, cfg.eps_decay_frac * total))
    return cfg.eps_start + (cfg.eps_end - cfg.eps_start) * frac


def step_size(visits: int, cfg: QLearningConfig) -> float:
    """``α = max(α_min, N^-p)`` (visit schedule) or ``α_const``."""
    if cfg.alpha_schedule == "constant":
        return cfg.alpha_const
    return max(cfg.alpha_min, math.pow(visits, -cfg.alpha_power))


def train(
    pool: Pool,
    lam: float,
    cfg: QLearningConfig,
    *,
    n_max: int,
    conf_edges: np.ndarray | None,
    seed: int,
    method: Method = "q_learning",
    val_traj: Trajectories | None = None,
    episodes: int | None = None,
    chunk: int = 20_000,
) -> TrainResult:
    """Train a tabular agent on ``pool`` (the train split).

    Randomness comes from three independent streams spawned from ``seed``: problem choice,
    permutations and exploration (:func:`sc_rl.utils.seeding.train_streams`).
    """
    num_bins = 1 if conf_edges is None else len(conf_edges) + 1
    space = StateSpace(n_max, num_bins)
    total = episodes if episodes is not None else cfg.episodes
    rngs = train_streams(seed)

    q = [0.0] * (2 * space.size)  # flat [s * 2 + a]; python lists are fast in the TD loop
    visits = [0] * (2 * space.size)
    res = TrainResult(q=np.zeros(0), visits=np.zeros(0), space=space)
    block_returns: list[float] = []
    T = n_max
    lam = float(lam)
    sarsa = method == "sarsa"
    visit_sched = cfg.alpha_schedule == "visit"

    for start in range(0, total, chunk):
        E = min(chunk, total - start)
        problem = rngs.problems.integers(pool.num_problems, size=E)
        perms = random_prefixes(E, pool.pool_size, n_max, rngs.permutations)
        tr = compute_trajectories(pool, problem, perms, conf_edges)
        S = space.index_array(tr.n, tr.c1, tr.c2, tr.conf_bin).tolist()
        R = tr.leader_correct.tolist()
        U = rngs.exploration.random((E, T)).tolist()  # explore?
        A = rngs.exploration.integers(0, 2, size=(E, T)).tolist()  # random action

        for e in range(E):
            ep = start + e
            eps = epsilon_at(ep, total, cfg)
            s_row, r_row, u_row, a_row = S[e], R[e], U[e], A[e]

            def choose(
                t: int,
                s: int,
                *,
                u_row: list[float] = u_row,
                a_row: list[int] = a_row,
                eps: float = eps,
            ) -> int:
                if t == T - 1:
                    return STOP
                if u_row[t] < eps:
                    return a_row[t]
                return SAMPLE if q[2 * s + 1] > q[2 * s] else STOP

            t = 0
            a = choose(0, s_row[0])
            while True:
                s = s_row[t]
                k = 2 * s + a
                if a == STOP:
                    target = 1.0 if r_row[t] else 0.0
                    a_next = STOP
                else:
                    s2 = s_row[t + 1]
                    if sarsa:
                        a_next = choose(t + 1, s2)
                        target = -lam + q[2 * s2 + a_next]
                    else:
                        # Only STOP is available at n = N_max.
                        v2 = q[2 * s2] if t + 1 == T - 1 else max(q[2 * s2], q[2 * s2 + 1])
                        target = -lam + v2
                        a_next = choose(t + 1, s2)
                visits[k] += 1
                if visit_sched:
                    alpha = max(cfg.alpha_min, visits[k] ** (-cfg.alpha_power))
                else:
                    alpha = cfg.alpha_const
                q[k] += alpha * (target - q[k])
                if a == STOP:
                    break
                t += 1
                a = a_next
            block_returns.append((1.0 if r_row[t] else 0.0) - lam * t)

            done = ep + 1
            if done % cfg.log_every == 0 or done == total:
                res.curve_episodes.append(done)
                res.curve_return.append(float(np.mean(block_returns)))
                block_returns = []
            if val_traj is not None and (done % cfg.eval_every == 0 or done == total):
                qa = np.asarray(q).reshape(-1, 2)
                r = evaluate(StopTable(greedy_stop_table(qa, space)), val_traj, num_bins)
                res.val_episodes.append(done)
                res.val_objective.append(r.objective(lam))
                res.val_accuracy.append(r.accuracy)
                res.val_mean_n.append(r.mean_n)

    res.q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
    res.visits = np.asarray(visits, dtype=np.int64).reshape(-1, 2)
    return res


@dataclass(frozen=True)
class StopTable:
    table: np.ndarray

    def stop_table(self, n_max: int, num_bins: int) -> np.ndarray:
        return self.table


def save_q(path: str, res: TrainResult, **meta: object) -> None:
    """Save Q-table, visit counts and metadata as ``.npz``."""
    arrays: dict[str, np.ndarray] = {
        "q": res.q,
        "visits": res.visits,
        "n_max": np.asarray(res.space.n_max),
        "num_bins": np.asarray(res.space.num_bins),
    }
    arrays.update({k: np.asarray(v) for k, v in meta.items()})
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]


def load_q(path: str) -> tuple[np.ndarray, StateSpace]:
    """Load ``(q, space)`` saved by :func:`save_q`."""
    with np.load(path) as z:
        return z["q"].copy(), StateSpace(int(z["n_max"]), int(z["num_bins"]))
