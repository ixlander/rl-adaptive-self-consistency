"""Tabular SARSA (on-policy TD control) — same loop as Q-learning with an on-policy target.

``Q(s,a) <- Q(s,a) + α [ r + γ Q(s',a') - Q(s,a) ]``, ``a' ~ ε-greedy(Q)(s')``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_rl.agents.q_learning import TrainResult, train
from sc_rl.config import QLearningConfig
from sc_rl.data.pool import Pool


def train_sarsa(
    pool: Pool,
    lam: float,
    cfg: QLearningConfig,
    *,
    n_max: int,
    conf_edges: np.ndarray | None,
    seed: int,
    **kwargs: Any,
) -> TrainResult:
    """Train SARSA; arguments as in :func:`sc_rl.agents.q_learning.train`."""
    return train(
        pool, lam, cfg, n_max=n_max, conf_edges=conf_edges, seed=seed, method="sarsa", **kwargs
    )
