"""Tabular Double Q-learning (van Hasselt, 2010; Sutton & Barto §6.7).

Motivation (report §Results, DP gap): plain Q-learning overestimates ``Q(s, SAMPLE)`` because its
target ``max_a' Q(s', a')`` takes a maximum over noisy estimates (maximization bias), so it samples
more than the DP optimum. Double Q-learning keeps two tables and decouples the choice of the
greedy action from its evaluation::

    with prob. 1/2:  a* = argmax_a Q_A(s', a);   Q_A(s,a) += α [ r + Q_B(s', a*) − Q_A(s,a) ]
    otherwise:       a* = argmax_a Q_B(s', a);   Q_B(s,a) += α [ r + Q_A(s', a*) − Q_B(s,a) ]

At STOP the target is the terminal reward; at ``n = N_max`` only STOP is available. Behaviour is
ε-greedy w.r.t. ``Q_A + Q_B``; the learned policy is greedy w.r.t. ``(Q_A + Q_B) / 2`` (ties ->
STOP). Step sizes use each table's own visit counts. Same RNG streams as Q-learning, plus one coin
per step drawn from the exploration stream.
"""

from __future__ import annotations

import numpy as np

from sc_rl.agents.q_learning import (
    SAMPLE,
    STOP,
    StopTable,
    TrainResult,
    epsilon_at,
    greedy_stop_table,
)
from sc_rl.config import QLearningConfig
from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import Trajectories, compute_trajectories
from sc_rl.env.types import StateSpace
from sc_rl.eval.evaluate import evaluate
from sc_rl.utils.seeding import train_streams


def train_double_q(
    pool: Pool,
    lam: float,
    cfg: QLearningConfig,
    *,
    n_max: int,
    conf_edges: np.ndarray | None,
    seed: int,
    val_traj: Trajectories | None = None,
    episodes: int | None = None,
    chunk: int = 20_000,
) -> TrainResult:
    """Train Double Q-learning; arguments as in :func:`sc_rl.agents.q_learning.train`.

    The returned ``q`` is ``(Q_A + Q_B) / 2``; ``visits`` counts updates of both tables.
    """
    num_bins = 1 if conf_edges is None else len(conf_edges) + 1
    space = StateSpace(n_max, num_bins)
    total = episodes if episodes is not None else cfg.episodes
    rngs = train_streams(seed)
    size = 2 * space.size
    qa, qb = [0.0] * size, [0.0] * size
    na, nb = [0] * size, [0] * size
    res = TrainResult(q=np.zeros(0), visits=np.zeros(0), space=space)
    block_returns: list[float] = []
    T, lam = n_max, float(lam)
    visit_sched = cfg.alpha_schedule == "visit"

    def alpha_for(n: int) -> float:
        return max(cfg.alpha_min, n ** (-cfg.alpha_power)) if visit_sched else cfg.alpha_const

    for start in range(0, total, chunk):
        E = min(chunk, total - start)
        problem = rngs.problems.integers(pool.num_problems, size=E)
        perms = random_prefixes(E, pool.pool_size, n_max, rngs.permutations)
        tr = compute_trajectories(pool, problem, perms, conf_edges)
        S = space.index_array(tr.n, tr.c1, tr.c2, tr.conf_bin).tolist()
        R = tr.leader_correct.tolist()
        U = rngs.exploration.random((E, T)).tolist()
        A = rngs.exploration.integers(0, 2, size=(E, T)).tolist()
        COIN = rngs.exploration.random((E, T)).tolist()  # which table to update

        for e in range(E):
            ep = start + e
            eps = epsilon_at(ep, total, cfg)
            s_row, r_row, u_row, a_row, c_row = S[e], R[e], U[e], A[e], COIN[e]
            t = 0
            while True:
                s = s_row[t]
                # ε-greedy behaviour w.r.t. Q_A + Q_B (forced STOP at N_max).
                if t == T - 1:
                    a = STOP
                elif u_row[t] < eps:
                    a = a_row[t]
                else:
                    a = SAMPLE if qa[2 * s + 1] + qb[2 * s + 1] > qa[2 * s] + qb[2 * s] else STOP
                upd, other, cnt = (qa, qb, na) if c_row[t] < 0.5 else (qb, qa, nb)
                k = 2 * s + a
                if a == STOP:
                    target = 1.0 if r_row[t] else 0.0
                else:
                    s2 = s_row[t + 1]
                    if t + 1 == T - 1:
                        best = STOP
                    else:
                        best = SAMPLE if upd[2 * s2 + 1] > upd[2 * s2] else STOP
                    target = -lam + other[2 * s2 + best]
                cnt[k] += 1
                upd[k] += alpha_for(cnt[k]) * (target - upd[k])
                if a == STOP:
                    break
                t += 1
            block_returns.append((1.0 if r_row[t] else 0.0) - lam * t)

            done = ep + 1
            if done % cfg.log_every == 0 or done == total:
                res.curve_episodes.append(done)
                res.curve_return.append(float(np.mean(block_returns)))
                block_returns = []
            if val_traj is not None and (done % cfg.eval_every == 0 or done == total):
                qm = (np.asarray(qa) + np.asarray(qb)).reshape(-1, 2) / 2
                r = evaluate(StopTable(greedy_stop_table(qm, space)), val_traj, num_bins)
                res.val_episodes.append(done)
                res.val_objective.append(r.objective(lam))
                res.val_accuracy.append(r.accuracy)
                res.val_mean_n.append(r.mean_n)

    res.q = ((np.asarray(qa) + np.asarray(qb)) / 2).reshape(-1, 2)
    res.visits = (np.asarray(na, dtype=np.int64) + np.asarray(nb, dtype=np.int64)).reshape(-1, 2)
    return res
