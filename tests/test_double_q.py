from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sc_rl.agents import dp
from sc_rl.agents.double_q import train_double_q
from sc_rl.agents.q_learning import SAMPLE, STOP
from sc_rl.config import Config, QLearningConfig
from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import compute_trajectories
from sc_rl.env.types import StateSpace
from sc_rl.eval.evaluate import eval_trajectories, evaluate
from sc_rl.utils.seeding import make_rng, train_streams
from test_env import tiny_pool


@pytest.fixture
def qcfg(default_config: Config) -> QLearningConfig:
    return replace(default_config.qlearning, log_every=100, eval_every=1000)


def test_single_episode_matches_double_q_formula(qcfg: QLearningConfig) -> None:
    """Replay the RNG streams and recompute one episode of Double Q-learning by hand."""
    pool = tiny_pool([[0, 1, 0, 0]], [[True, False]], [[-0.1, -0.2, -0.3, -0.1]])
    n_max, lam, seed = 4, 0.1, 3
    cfg = replace(qcfg, eps_start=1.0, eps_end=1.0, alpha_schedule="constant", alpha_const=0.5)
    res = train_double_q(pool, lam, cfg, n_max=n_max, conf_edges=None, seed=seed, episodes=1)

    rngs = train_streams(seed)
    prob = rngs.problems.integers(1, size=1)
    tr = compute_trajectories(pool, prob, random_prefixes(1, 4, n_max, rngs.permutations), None)
    rngs.exploration.random((1, n_max))  # explore flags (all < eps = 1)
    acts = rngs.exploration.integers(0, 2, size=(1, n_max))[0].tolist()
    coins = rngs.exploration.random((1, n_max))[0].tolist()
    space = StateSpace(n_max, 1)
    s = space.index_array(tr.n, tr.c1, tr.c2, tr.conf_bin)[0].tolist()
    qa, qb = np.zeros((space.size, 2)), np.zeros((space.size, 2))
    for t in range(n_max):
        a = STOP if t == n_max - 1 else acts[t]
        upd, other = (qa, qb) if coins[t] < 0.5 else (qb, qa)
        if a == STOP:
            target = float(tr.leader_correct[0, t])
        else:
            nxt = s[t + 1]
            best = STOP if t + 1 == n_max - 1 else int(upd[nxt, SAMPLE] > upd[nxt, STOP])
            target = -lam + other[nxt, best]
        upd[s[t], a] += 0.5 * (target - upd[s[t], a])
        if a == STOP:
            break
    assert np.allclose(res.q, (qa + qb) / 2)


def test_double_q_deterministic_and_seed_dependent(pool: Pool, qcfg: QLearningConfig) -> None:
    kw = {"n_max": 6, "conf_edges": None, "episodes": 3000}
    a = train_double_q(pool, 0.01, qcfg, seed=0, **kw).q
    b = train_double_q(pool, 0.01, qcfg, seed=0, **kw).q
    c = train_double_q(pool, 0.01, qcfg, seed=1, **kw).q
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_double_q_records_curves(pool: Pool, qcfg: QLearningConfig) -> None:
    ev = eval_trajectories(pool, 5, 6, 1, None)
    res = train_double_q(
        pool, 0.01, qcfg, n_max=6, conf_edges=None, seed=0, episodes=2000, val_traj=ev
    )
    assert res.curve_episodes[-1] == 2000 and res.val_episodes == [1000, 2000]
    assert res.visits.sum() > 2000


@pytest.mark.slow
def test_double_q_converges_to_dp(pool: Pool, edges: np.ndarray, qcfg: QLearningConfig) -> None:
    n_max, lam = 6, 0.02
    space = StateSpace(n_max, 3)
    rng = make_rng(123)
    E = 200_000
    prob = rng.integers(pool.num_problems, size=E)
    tr = compute_trajectories(pool, prob, random_prefixes(E, 8, n_max, rng), edges)
    sol = dp.solve(dp.estimate_model(tr, space), lam)
    res = train_double_q(pool, lam, qcfg, n_max=n_max, conf_edges=edges, seed=0, episodes=200_000)
    ev = eval_trajectories(pool, 300, n_max, 9, edges)
    assert evaluate(res, ev, 3).objective(lam) == pytest.approx(
        evaluate(sol, ev, 3).objective(lam), abs=0.02
    )
