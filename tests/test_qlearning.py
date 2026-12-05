from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sc_rl.agents import dp
from sc_rl.agents.q_learning import (
    STOP,
    epsilon_at,
    greedy_stop_table,
    load_q,
    save_q,
    step_size,
    train,
)
from sc_rl.agents.sarsa import train_sarsa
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


def test_epsilon_schedule(qcfg: QLearningConfig) -> None:
    assert epsilon_at(0, 1000, qcfg) == 1.0
    assert epsilon_at(300, 1000, qcfg) == pytest.approx(1.0 - 0.95 * 0.5)
    assert epsilon_at(600, 1000, qcfg) == pytest.approx(0.05)
    assert epsilon_at(999, 1000, qcfg) == pytest.approx(0.05)


def test_step_size(qcfg: QLearningConfig) -> None:
    assert step_size(1, qcfg) == 1.0
    assert step_size(10, qcfg) == pytest.approx(10**-0.7)
    assert step_size(10**6, replace(qcfg, alpha_min=0.01)) == 0.01
    assert step_size(10**6, replace(qcfg, alpha_min=0.0)) == pytest.approx(10**-4.2)
    assert step_size(5, replace(qcfg, alpha_schedule="constant")) == 0.1


def test_single_episode_updates_match_formula(qcfg: QLearningConfig) -> None:
    """Replay the RNG streams and recompute the TD updates of one episode by hand."""
    pool = tiny_pool([[0, 1, 0]], [[True, False]], [[-0.1, -0.2, -0.3]])
    n_max, lam, seed = 3, 0.1, 5
    cfg = replace(qcfg, eps_start=1.0, eps_end=1.0, alpha_schedule="constant", alpha_const=0.5)
    res = train(pool, lam, cfg, n_max=n_max, conf_edges=None, seed=seed, episodes=1)

    rngs = train_streams(seed)
    prob = rngs.problems.integers(1, size=1)
    tr = compute_trajectories(pool, prob, random_prefixes(1, 3, n_max, rngs.permutations), None)
    rngs.exploration.random((1, n_max))  # explore flags (all < eps = 1)
    acts = rngs.exploration.integers(0, 2, size=(1, n_max))[0].tolist()
    space = StateSpace(n_max, 1)
    s = space.index_array(tr.n, tr.c1, tr.c2, tr.conf_bin)[0].tolist()
    q = np.zeros((space.size, 2))
    steps = 0
    for t in range(n_max):
        steps += 1
        a = STOP if t == n_max - 1 else acts[t]
        if a == STOP:
            q[s[t], a] += 0.5 * (float(tr.leader_correct[0, t]) - q[s[t], a])
            break
        nxt = q[s[t + 1], 0] if t + 1 == n_max - 1 else q[s[t + 1]].max()
        q[s[t], a] += 0.5 * (-lam + nxt - q[s[t], a])
    assert np.allclose(res.q, q)
    assert res.visits.sum() == steps


def test_greedy_table_ties_stop_and_forced_at_nmax() -> None:
    space = StateSpace(3, 1)
    q = np.zeros((space.size, 2))
    q[space.index(1, 1, 0, 0), 1] = 0.5  # SAMPLE better here
    q[space.index(3, 2, 0, 0), 1] = 9.0  # ignored: n = N_max
    table = greedy_stop_table(q, space)
    assert not table[1, 1, 0, 0]
    assert table[2, 1, 1, 0]  # tie -> STOP
    assert table[3, 2, 0, 0]


def test_large_lambda_stops_immediately(pool: Pool, qcfg: QLearningConfig) -> None:
    res = train(pool, 1.0, qcfg, n_max=6, conf_edges=None, seed=0, episodes=5000)
    ev = eval_trajectories(pool, 10, 6, 1, None)
    assert evaluate(res, ev, 1).mean_n == 1.0


def test_policy_monotone_in_lambda(pool: Pool, edges: np.ndarray, qcfg: QLearningConfig) -> None:
    ev = eval_trajectories(pool, 20, 6, 1, edges)
    ns = []
    for lam in (0.0, 0.02, 0.2):
        res = train(pool, lam, qcfg, n_max=6, conf_edges=edges, seed=0, episodes=30_000)
        ns.append(evaluate(res, ev, 3).mean_n)
    assert ns[0] > ns[1] > ns[2] or (ns[0] >= ns[1] >= ns[2] and ns[0] > ns[2])


def test_curves_and_val_eval_recorded(pool: Pool, qcfg: QLearningConfig) -> None:
    ev = eval_trajectories(pool, 5, 6, 1, None)
    res = train(pool, 0.01, qcfg, n_max=6, conf_edges=None, seed=0, episodes=2500, val_traj=ev)
    assert res.curve_episodes[-1] == 2500 and len(res.curve_return) == 25
    assert res.val_episodes == [1000, 2000, 2500]
    assert all(0.0 <= a <= 1.0 for a in res.val_accuracy)


# ------------------------------------------------------------------------- DP
def test_dp_analytic_tiny_mdp() -> None:
    """Pool [invalid, A]; A correct. s1 is (1,0,0) w.p. 1/2 (then SAMPLE -> (2,1,0), p=1)
    or (1,1,0) w.p. 1/2 (p=1). Optimal: SAMPLE from (1,0,0) iff λ < 1; V = 1 - λ."""
    pool = tiny_pool([[-1, 0]], [[True]], [[-0.1, -0.1]])
    space = StateSpace(2, 1)
    rng = make_rng(0)
    prob = np.zeros(4000, dtype=int)
    tr = compute_trajectories(pool, prob, random_prefixes(4000, 2, 2, rng), None)
    model = dp.estimate_model(tr, space)
    sol = dp.solve(model, lam=0.1)
    assert model.p_correct[space.index(1, 0, 0, 0)] == 0.0
    assert sol.value[space.index(1, 0, 0, 0)] == pytest.approx(0.9)
    assert sol.value[space.index(1, 1, 0, 0)] == pytest.approx(1.0)
    assert not sol.stop[1, 0, 0, 0] and sol.stop[1, 1, 0, 0]
    assert dp.initial_value(model, sol) == pytest.approx(0.95, abs=0.03)
    sol_big = dp.solve(model, lam=2.0)
    assert sol_big.stop[1, 0, 0, 0]


def test_dp_large_lambda_stops_at_first(pool: Pool, edges: np.ndarray) -> None:
    space = StateSpace(6, 3)
    rng = make_rng(0)
    prob = rng.integers(pool.num_problems, size=5000)
    tr = compute_trajectories(pool, prob, random_prefixes(5000, 8, 6, rng), edges)
    sol = dp.solve(dp.estimate_model(tr, space), lam=5.0)
    assert sol.stop[1].all()


@pytest.mark.slow
@pytest.mark.parametrize("method", ["q_learning", "sarsa"])
def test_converges_to_dp(pool: Pool, edges: np.ndarray, qcfg: QLearningConfig, method: str) -> None:
    """Q-learning / SARSA reach DP's objective on the fixture (same state abstraction)."""
    n_max, lam = 6, 0.02
    space = StateSpace(n_max, 3)
    rng = make_rng(123)
    E = 200_000
    prob = rng.integers(pool.num_problems, size=E)
    tr = compute_trajectories(pool, prob, random_prefixes(E, 8, n_max, rng), edges)
    sol = dp.solve(dp.estimate_model(tr, space), lam)
    fn = train if method == "q_learning" else train_sarsa
    res = fn(pool, lam, qcfg, n_max=n_max, conf_edges=edges, seed=0, episodes=200_000)
    ev = eval_trajectories(pool, 300, n_max, 9, edges)
    j_dp = evaluate(sol, ev, 3).objective(lam)
    j_q = evaluate(res, ev, 3).objective(lam)
    assert j_q == pytest.approx(j_dp, abs=0.02)
    frequent = dp.estimate_model(tr, space).visits.reshape(space.shape) > 5000
    agree = (sol.stop[frequent] == res.stop_table()[frequent]).mean()
    assert agree >= 0.8


# ---------------------------------------------------------------- persistence
def test_save_and_load_q(tmp_path: Path, pool: Pool, qcfg: QLearningConfig) -> None:
    res = train(pool, 0.01, qcfg, n_max=6, conf_edges=None, seed=0, episodes=500)
    save_q(str(tmp_path / "q.npz"), res, lam=0.01, seed=0)
    q, space = load_q(str(tmp_path / "q.npz"))
    assert np.array_equal(q, res.q) and space == res.space
