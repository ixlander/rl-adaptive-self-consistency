from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import beta

from sc_rl.baselines.policies import (
    ESC,
    ASCBeta,
    FixedK,
    RandomStop,
    RatioThreshold,
    TablePolicyWrapper,
    asc_beta_confidence,
    oracle_stop_index,
)
from sc_rl.config import Config
from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import compute_trajectories
from sc_rl.env.types import Action, Observation, State
from sc_rl.eval.evaluate import (
    _stepwise_stop_index,
    eval_perms,
    eval_trajectories,
    evaluate,
    evaluate_oracle,
)
from sc_rl.eval.tuning import baseline_grid, evaluate_grid, tune
from sc_rl.utils.seeding import make_rng
from test_env_properties import pools

N_MAX = 6


def obs(n: int, c1: int, c2: int, b: int = 0, last: int = 0) -> Observation:
    return Observation(State(n, c1, c2, b), last)


# --------------------------------------------------------------- unit: hand states
def test_fixed_k() -> None:
    p = FixedK(3)
    assert p.act(obs(2, 2, 0)) == Action.SAMPLE
    assert p.act(obs(3, 1, 1)) == Action.STOP


def test_ratio_threshold() -> None:
    p = RatioThreshold(tau=0.7, n_min=2)
    assert p.act(obs(1, 1, 0)) == Action.SAMPLE  # n < n_min
    assert p.act(obs(3, 2, 1)) == Action.SAMPLE  # 0.667 < 0.7
    assert p.act(obs(10, 7, 3)) == Action.STOP  # 0.7 >= 0.7 (float-safe)
    assert RatioThreshold(1.0, 1).act(obs(1, 0, 0)) == Action.SAMPLE  # no leader


@pytest.mark.parametrize(("c1", "c2"), [(1, 0), (3, 0), (4, 2), (7, 3), (2, 2)])
def test_asc_beta_against_scipy(c1: int, c2: int) -> None:
    expected = 1.0 - beta.cdf(0.5, c1 + 1, c2 + 1)
    assert asc_beta_confidence(c1, c2) == pytest.approx(expected)


def test_asc_beta_rule() -> None:
    p = ASCBeta(0.95)
    # unanimous: P = 1 - 0.5^(c1+1) -> needs c1 >= 4 for 0.95
    assert p.act(obs(3, 3, 0)) == Action.SAMPLE
    assert p.act(obs(4, 4, 0)) == Action.STOP
    assert p.act(obs(4, 0, 0)) == Action.SAMPLE  # no leader


def test_esc_window_logic_and_reset() -> None:
    p = ESC(w=3)
    p.reset()
    seq = [obs(1, 1, 0, last=5), obs(2, 2, 0, last=5), obs(3, 3, 0, last=5)]
    assert [p.act(o) for o in seq] == [Action.SAMPLE, Action.SAMPLE, Action.STOP]
    p.reset()
    seq = [obs(1, 1, 0, last=5), obs(2, 1, 1, last=2), obs(3, 2, 1, last=5)]
    assert [p.act(o) for o in seq] == [Action.SAMPLE] * 3  # window not unanimous
    # next window unanimous -> stop at n=6
    seq = [obs(4, 2, 2, last=2), obs(5, 3, 2, last=2), obs(6, 4, 2, last=2)]
    assert [p.act(o) for o in seq] == [Action.SAMPLE, Action.SAMPLE, Action.STOP]
    # invalid answers never form a unanimous window
    p.reset()
    assert [p.act(obs(n, 0, 0, last=-1)) for n in (1, 2, 3)][-1] == Action.SAMPLE


def test_esc_reset_clears_window() -> None:
    p = ESC(w=2)
    p.act(obs(1, 1, 0, last=1))
    p.reset()
    assert p._window == []


def test_random_stop_deterministic() -> None:
    a = [RandomStop(0.5, make_rng(3)).act(obs(1, 1, 0)) for _ in range(1)]
    b = [RandomStop(0.5, make_rng(3)).act(obs(1, 1, 0)) for _ in range(1)]
    assert a == b
    assert RandomStop(1.0, make_rng(0)).act(obs(1, 1, 0)) == Action.STOP
    assert RandomStop(0.0, make_rng(0)).act(obs(1, 1, 0)) == Action.SAMPLE


def test_table_wrapper_shape_check() -> None:
    t = np.zeros((N_MAX + 1,) * 3 + (3,), dtype=bool)
    w = TablePolicyWrapper(t)
    assert w.stop_table(N_MAX, 3) is t
    with pytest.raises(ValueError):
        w.stop_table(N_MAX + 1, 3)


# ------------------------------------------------------------ evaluator consistency
@pytest.mark.parametrize(
    "policy", [FixedK(1), FixedK(4), RatioThreshold(0.6, 2), ASCBeta(0.9), ASCBeta(0.8)]
)
def test_table_path_equals_stepwise_path(pool: Pool, edges: np.ndarray, policy: object) -> None:
    traj = eval_trajectories(pool, 10, N_MAX, seed=1, conf_edges=edges)
    fast = evaluate(policy, traj, num_bins=3)
    slow = _stepwise_stop_index(policy, traj)  # type: ignore[arg-type]
    assert np.array_equal(fast.n_stop, traj.n[np.arange(traj.num_episodes), slow])


def test_fixed_k_mean_n_and_accuracy_trend(pool: Pool) -> None:
    traj = eval_trajectories(pool, 40, N_MAX, seed=0, conf_edges=None)
    accs = []
    for k in range(1, N_MAX + 1):
        r = evaluate(FixedK(k), traj, 1)
        assert r.mean_n == k
        accs.append(r.accuracy)
    assert accs[-1] > accs[0]  # more votes help on average


def test_oracle_dominates_and_random_is_worst(pool: Pool, default_config: Config) -> None:
    traj = eval_trajectories(pool, 20, N_MAX, seed=0, conf_edges=None)
    cfg = default_config.baselines
    grid = [c for c in baseline_grid(cfg) if c.family != "fixed_k" or c.params["k"] <= N_MAX]
    res = evaluate_grid(grid, traj, 1)
    oracle = evaluate_oracle(traj)
    assert all(oracle.accuracy >= r.accuracy for r in res.values())
    lam = 0.02
    best_random = max(r.objective(lam) for k, r in res.items() if k.startswith("random"))
    best_other = max(r.objective(lam) for k, r in res.items() if not k.startswith("random"))
    assert best_other >= best_random


def test_oracle_stop_index() -> None:
    class T:
        leader_correct = np.array([[False, True, True], [False, False, False], [True, True, True]])

    assert oracle_stop_index(T()).tolist() == [1, 0, 0]  # type: ignore[arg-type]


def test_eval_perms_shared_and_deterministic(pool: Pool) -> None:
    p1, perm1 = eval_perms(pool, 5, N_MAX, seed=10_000)
    p2, perm2 = eval_perms(pool, 5, N_MAX, seed=10_000)
    assert np.array_equal(perm1, perm2) and np.array_equal(p1, p2)
    assert p1.tolist()[:6] == [0, 0, 0, 0, 0, 1]


def test_tune_picks_best_per_family(pool: Pool, default_config: Config) -> None:
    traj = eval_trajectories(pool, 20, N_MAX, seed=0, conf_edges=None)
    grid = [c for c in baseline_grid(default_config.baselines) if c.family == "fixed_k"]
    grid = [c for c in grid if c.params["k"] <= N_MAX]
    res = evaluate_grid(grid, traj, 1)
    best_big = tune(grid, res, lam=10.0)["fixed_k"]
    assert best_big.params == {"k": 1}  # very expensive samples -> stop immediately
    best_free = tune(grid, res, lam=0.0)["fixed_k"]
    assert res[best_free.label].accuracy == max(r.accuracy for r in res.values())


def test_per_problem_metrics(pool: Pool) -> None:
    traj = eval_trajectories(pool, 4, N_MAX, seed=0, conf_edges=None)
    r = evaluate(FixedK(2), traj, 1)
    acc, n = r.per_problem()
    assert acc.shape == (pool.num_problems,) and np.allclose(n, 2.0)
    assert acc.mean() == pytest.approx(r.accuracy)
    assert r.summary(0.01)["savings_vs_sc16"] == pytest.approx(1 - 2 / 16)


# ------------------------------------------------------------------ properties
@settings(max_examples=40, deadline=None)
@given(pool=pools(), seed=st.integers(0, 10_000))
def test_oracle_accuracy_dominates_any_policy(pool: Pool, seed: int) -> None:
    n_max = pool.pool_size
    rng = make_rng(seed)
    problem = rng.integers(pool.num_problems, size=8)
    traj = compute_trajectories(pool, problem, random_prefixes(8, n_max, n_max, rng), None)
    oracle = evaluate_oracle(traj)
    for pol in (FixedK(1), FixedK(n_max), RatioThreshold(0.5, 1), ASCBeta(0.8), ESC(2)):
        r = evaluate(pol, traj, 1)
        assert (oracle.correct >= r.correct).all()
