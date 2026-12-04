"""Vectorized state trajectories — the fast internal path of the environment.

In the stopping MDP the sequence of states does not depend on the actions: the agent only
chooses *when* to stop. So for an episode (problem ``p``, permutation prefix ``π``) we can
precompute the state and the leader's correctness for every ``n = 1..N_max`` at once, for
thousands of episodes in numpy. :class:`~sc_rl.env.sc_env.SelfConsistencyEnv` is the slow,
step-by-step reference implementation and the tests check that both agree exactly.

Leader rule (report §MDP): most votes; ties -> larger summed confidence; ties -> the answer that
appeared first in the episode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sc_rl.data.pool import Pool

_BIG = np.iinfo(np.int64).max


@dataclass(frozen=True)
class Trajectories:
    """Per-episode, per-step arrays of shape ``[E, N_max]``; column ``t`` is ``n = t + 1``."""

    n: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    conf_bin: np.ndarray
    leader_correct: np.ndarray  # bool: STOP here would be rewarded with 1
    leader_conf: np.ndarray  # leader's mean token log-prob (nan if no leader)
    last_answer: np.ndarray  # cluster id of the n-th sample (-1 invalid)
    problem: np.ndarray  # [E] problem index into the pool

    @property
    def num_episodes(self) -> int:
        return int(self.n.shape[0])

    @property
    def n_max(self) -> int:
        return int(self.n.shape[1])


def conf_to_bin(conf: np.ndarray, edges: np.ndarray | None) -> np.ndarray:
    """Bin index of each confidence value (``searchsorted`` right); nan -> 0."""
    if edges is None or len(edges) == 0:
        return np.zeros(conf.shape, dtype=np.int64)
    out = np.searchsorted(edges, np.nan_to_num(conf, nan=-np.inf), side="right")
    return np.where(np.isnan(conf), 0, out).astype(np.int64)


def compute_trajectories(
    pool: Pool,
    problem: np.ndarray,
    perms: np.ndarray,
    conf_edges: np.ndarray | None,
    chunk: int = 50_000,
) -> Trajectories:
    """States along each episode for every ``n`` up to ``perms.shape[1]`` (= ``N_max``).

    Args:
        pool: sample pool.
        problem: ``[E]`` problem indices.
        perms: ``[E, N_max]`` sample indices in draw order (prefix of a permutation).
        conf_edges: bin edges for ``b``; ``None`` -> ``b == 0`` (votes-only ablation).
        chunk: episodes processed at once (memory bound ``chunk * K``).
    """
    problem = np.asarray(problem, dtype=np.int64)
    perms = np.asarray(perms, dtype=np.int64)
    E, T = perms.shape
    if problem.shape != (E,):
        raise ValueError("problem must have shape [E]")
    parts = [
        _compute_chunk(pool, problem[s : s + chunk], perms[s : s + chunk], conf_edges)
        for s in range(0, E, chunk)
    ]
    if not parts:
        empty = np.zeros((0, T), dtype=np.int64)
        return Trajectories(
            empty, empty, empty, empty, empty.astype(bool), empty.astype(float), empty, problem
        )
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Trajectories(problem=problem, **cat)


def _compute_chunk(
    pool: Pool, problem: np.ndarray, perms: np.ndarray, conf_edges: np.ndarray | None
) -> dict[str, np.ndarray]:
    E, T = perms.shape
    C = pool.pool_size
    ans = pool.answers[problem[:, None], perms].astype(np.int64)  # [E, T]
    conf = pool.conf[problem[:, None], perms]  # [E, T]
    correct = pool.cluster_correct[problem]  # [E, C]
    rows = np.arange(E)

    votes = np.zeros((E, C), dtype=np.int64)
    conf_sum = np.zeros((E, C), dtype=np.float64)
    first = np.full((E, C), _BIG, dtype=np.int64)

    out = {
        "n": np.broadcast_to(np.arange(1, T + 1), (E, T)).copy(),
        "c1": np.zeros((E, T), dtype=np.int64),
        "c2": np.zeros((E, T), dtype=np.int64),
        "conf_bin": np.zeros((E, T), dtype=np.int64),
        "leader_correct": np.zeros((E, T), dtype=bool),
        "leader_conf": np.full((E, T), np.nan),
        "last_answer": ans.copy(),
    }
    for t in range(T):
        a = ans[:, t]
        valid = a >= 0
        r, c = rows[valid], a[valid]
        votes[r, c] += 1
        conf_sum[r, c] += conf[valid, t]
        first[r, c] = np.minimum(first[r, c], t)

        c1 = votes.max(axis=1)
        # Tie-break 1: summed confidence among clusters with max votes.
        cand = (votes == c1[:, None]) & (votes > 0)
        cs = np.where(cand, conf_sum, -np.inf)
        best_cs = cs.max(axis=1)
        cand &= cs == best_cs[:, None]
        # Tie-break 2: earliest first appearance.
        leader = np.where(cand, first, _BIG).argmin(axis=1)

        has = c1 > 0
        others = votes.copy()
        others[rows, leader] = -1
        c2 = np.where(has, np.maximum(others.max(axis=1), 0), 0)
        lconf = np.where(has, conf_sum[rows, leader] / np.maximum(c1, 1), np.nan)

        out["c1"][:, t] = c1
        out["c2"][:, t] = c2
        out["leader_conf"][:, t] = lconf
        out["conf_bin"][:, t] = conf_to_bin(lconf, conf_edges)
        out["leader_correct"][:, t] = has & correct[rows, leader]
    return out
