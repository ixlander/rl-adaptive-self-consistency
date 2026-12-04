from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from make_fixtures import make_frame

from sc_rl.data.pool import Pool, fit_conf_edges, load_pool, pool_from_frame, random_prefixes
from sc_rl.env.sc_env import SelfConsistencyEnv
from sc_rl.env.trajectories import compute_trajectories, conf_to_bin
from sc_rl.env.types import Action, State, StateSpace
from sc_rl.utils.io import HashMismatchError
from sc_rl.utils.seeding import make_rng

N_MAX = 6


def tiny_pool(answers: list[list[int]], correct: list[list[bool]], conf: list[list[float]]) -> Pool:
    a = np.array(answers, dtype=np.int16)
    P, K = a.shape
    cc = np.zeros((P, K), dtype=bool)
    for p, row in enumerate(correct):
        cc[p, : len(row)] = row
    return Pool(
        problem_ids=tuple(f"t{p}" for p in range(P)),
        answers=a,
        conf=np.array(conf, dtype=float),
        cluster_correct=cc,
        levels=np.ones(P, dtype=np.int64),
        subjects=("x",) * P,
    )


# --------------------------------------------------------------------------- pool
def test_fixture_pool_shape(pool: Pool) -> None:
    assert pool.num_problems == 10 and pool.pool_size == 8
    assert (pool.answers >= -1).all()


def test_fixture_is_regenerable(pool: Pool) -> None:
    again = pool_from_frame(make_frame())
    assert np.array_equal(again.answers, pool.answers)
    assert np.array_equal(again.conf, pool.conf)


def test_pool_cluster_ids_by_first_appearance() -> None:
    df = pd.DataFrame(
        {
            "problem_id": ["a"] * 4,
            "sample_idx": [0, 1, 2, 3],
            "answer_key": ["z", None, "y", "z"],
            "is_correct": [False, False, True, False],
            "mean_token_logprob": [-0.1, np.nan, -0.3, -0.2],
            "level": [2] * 4,
            "subject": ["Algebra"] * 4,
        }
    )
    p = pool_from_frame(df)
    assert p.answers.tolist() == [[0, -1, 1, 0]]
    assert p.cluster_correct[0, :2].tolist() == [False, True]
    assert p.conf[0, 1] == pytest.approx(-0.3)  # NaN imputed with the frame minimum
    assert p.sample_correct().tolist() == [[False, False, True, False]]


def test_load_pool_checks_hash(tmp_path, pool: Pool) -> None:  # type: ignore[no-untyped-def]
    make_frame().to_parquet(tmp_path / "x.parquet", index=False)
    (tmp_path / "x_meta.json").write_text('{"parquet_sha256": "' + "0" * 64 + '"}')
    with pytest.raises(HashMismatchError):
        load_pool(tmp_path, "x")


def test_pool_validation() -> None:
    with pytest.raises(ValueError):
        tiny_pool([[0, 5]], [[True]], [[0.0, 0.0]])  # cluster id >= K


def test_random_prefixes_are_permutation_prefixes() -> None:
    perms = random_prefixes(50, 8, 6, make_rng(0))
    assert perms.shape == (50, 6)
    assert all(len(set(r)) == 6 for r in perms.tolist())
    assert perms.min() >= 0 and perms.max() < 8


def test_fit_conf_edges(pool: Pool) -> None:
    e1 = fit_conf_edges(pool, N_MAX, 3, make_rng(0))
    e2 = fit_conf_edges(pool, N_MAX, 3, make_rng(0))
    assert e1.shape == (2,) and np.array_equal(e1, e2) and e1[0] <= e1[1]
    assert fit_conf_edges(pool, N_MAX, 1, make_rng(0)).shape == (0,)


def test_conf_to_bin() -> None:
    edges = np.array([-0.3, -0.1])
    vals = np.array([-0.5, -0.3, -0.2, 0.0, np.nan])
    assert conf_to_bin(vals, edges).tolist() == [0, 1, 1, 2, 0]
    assert conf_to_bin(vals, None).tolist() == [0] * 5


# --------------------------------------------------------------------------- env
def test_env_basic_transitions_and_rewards() -> None:
    # answers: A(0) B(1) A(0) invalid B(1) A(0); A is correct.
    p = tiny_pool([[0, 1, 0, -1, 1, 0]], [[True, False]], [[-0.1] * 6])
    env = SelfConsistencyEnv(p, lam=0.05, n_max=6)
    obs, info = env.reset(options={"problem": 0, "perm": np.arange(6)})
    assert obs.tolist() == [1, 1, 0, 0] and info["is_correct"]
    expected = [[2, 1, 1, 0], [3, 2, 1, 0], [4, 2, 1, 0], [5, 2, 2, 0], [6, 3, 2, 0]]
    for exp in expected:
        obs, r, term, trunc, _ = env.step(Action.SAMPLE)
        assert obs.tolist() == exp and r == pytest.approx(-0.05) and not term and not trunc
    assert env.action_mask().tolist() == [True, False]
    obs, r, term, _, info = env.step(Action.SAMPLE)  # forced STOP at N_max
    assert term and r == 1.0 and info["n"] == 6
    with pytest.raises(RuntimeError):
        env.step(Action.STOP)


def test_env_tie_break_confidence_then_first() -> None:
    # B appears second but has higher confidence -> leader at n=2 is B (wrong).
    p = tiny_pool([[0, 1, 2, 2]], [[True, False, False]], [[-0.5, -0.1, -0.5, -0.5]])
    env = SelfConsistencyEnv(p, lam=0.0, n_max=4)
    env.reset(options={"problem": 0, "perm": np.arange(4)})
    env.step(Action.SAMPLE)
    assert env.leader() == 1 and not env.leader_correct()
    # Equal confidence -> earliest first appearance wins.
    p = tiny_pool([[1, 0, 2, 2]], [[True, False, False]], [[-0.2] * 4])
    env = SelfConsistencyEnv(p, lam=0.0, n_max=4)
    env.reset(options={"problem": 0, "perm": np.arange(4)})
    env.step(Action.SAMPLE)
    assert env.leader() == 1


def test_env_all_invalid_stop_gives_zero() -> None:
    p = tiny_pool([[-1, -1, -1]], [[]], [[-0.1] * 3])
    env = SelfConsistencyEnv(p, lam=0.01, n_max=3)
    obs, info = env.reset(options={"problem": 0, "perm": np.arange(3)})
    assert obs.tolist() == [1, 0, 0, 0] and not info["is_correct"]
    _, r, term, _, _ = env.step(Action.STOP)
    assert term and r == 0.0


def test_env_deterministic_given_seed(pool: Pool) -> None:
    def run(seed: int) -> list[list[int]]:
        env = SelfConsistencyEnv(pool, lam=0.01, n_max=N_MAX)
        obs, _ = env.reset(seed=seed)
        traj = [obs.tolist()]
        done = False
        while not done:
            obs, _, done, _, _ = env.step(Action.SAMPLE)
            traj.append(obs.tolist())
        return traj

    assert run(3) == run(3)


def test_env_rejects_bad_args(pool: Pool) -> None:
    with pytest.raises(ValueError):
        SelfConsistencyEnv(pool, lam=0.01, n_max=99)
    env = SelfConsistencyEnv(pool, lam=0.01, n_max=N_MAX)
    with pytest.raises(ValueError):
        env.reset(options={"perm": [0, 1]})


# ----------------------------------------------------------- vectorized == reference
def env_trajectory(pool: Pool, problem: int, perm: np.ndarray, edges: np.ndarray | None) -> list:
    env = SelfConsistencyEnv(pool, lam=0.0, n_max=len(perm), conf_edges=edges)
    obs, info = env.reset(options={"problem": problem, "perm": perm})
    out = [(*obs.tolist(), info["is_correct"], info["last_answer"])]
    for _ in range(len(perm) - 1):
        obs, _, _, _, info = env.step(Action.SAMPLE)
        out.append((*obs.tolist(), info["is_correct"], info["last_answer"]))
    return out


@pytest.mark.parametrize("use_edges", [True, False])
def test_vectorized_matches_reference_env(pool: Pool, edges: np.ndarray, use_edges: bool) -> None:
    e = edges if use_edges else None
    rng = make_rng(11)
    problem = rng.integers(pool.num_problems, size=60)
    perms = random_prefixes(60, pool.pool_size, N_MAX, rng)
    tr = compute_trajectories(pool, problem, perms, e, chunk=17)
    for i in range(60):
        ref = env_trajectory(pool, int(problem[i]), perms[i], e)
        vec = list(
            zip(
                tr.n[i].tolist(),
                tr.c1[i].tolist(),
                tr.c2[i].tolist(),
                tr.conf_bin[i].tolist(),
                tr.leader_correct[i].tolist(),
                tr.last_answer[i].tolist(),
                strict=True,
            )
        )
        assert vec == ref


def majority_at_k_direct(pool: Pool, problem: int, order: np.ndarray, k: int) -> bool:
    """Independent majority@k from the raw pool (Counter + explicit tie-breaks)."""
    picks = [int(s) for s in order[:k]]
    keys = [(int(pool.answers[problem, s]), pool.conf[problem, s]) for s in picks]
    votes = Counter(a for a, _ in keys if a >= 0)
    if not votes:
        return False
    conf: dict[int, float] = {}
    first: dict[int, int] = {}
    for i, (a, c) in enumerate(keys):
        if a >= 0:
            conf[a] = conf.get(a, 0.0) + c
            first.setdefault(a, i)
    best = sorted(votes, key=lambda a: (-votes[a], -conf[a], first[a]))[0]
    return bool(pool.cluster_correct[problem, best])


def test_fixed_k_via_env_equals_majority_at_k(pool: Pool) -> None:
    rng = make_rng(5)
    for k in (1, 2, 3, 5, N_MAX):
        for p in range(pool.num_problems):
            perm = rng.permutation(pool.pool_size)
            env = SelfConsistencyEnv(pool, lam=0.0, n_max=N_MAX)
            obs, _ = env.reset(options={"problem": p, "perm": perm})
            done, reward = False, 0.0
            while not done:
                a = Action.SAMPLE if obs[0] < k else Action.STOP
                obs, reward, done, _, _ = env.step(a)
            assert obs[0] == k
            assert bool(reward) == majority_at_k_direct(pool, p, perm, k)


def test_trajectory_invariants(pool: Pool, edges: np.ndarray) -> None:
    rng = make_rng(2)
    prob = rng.integers(pool.num_problems, size=200)
    tr = compute_trajectories(pool, prob, random_prefixes(200, 8, 8, rng), edges)
    assert (tr.c1 >= tr.c2).all() and (tr.c2 >= 0).all()
    assert (tr.c1 + tr.c2 <= tr.n).all()
    assert ((tr.conf_bin >= 0) & (tr.conf_bin < 3)).all()
    assert (np.diff(tr.c1, axis=1) >= 0).all()  # leader votes never decrease


def test_empty_trajectories(pool: Pool) -> None:
    tr = compute_trajectories(pool, np.zeros(0, dtype=int), np.zeros((0, 4), dtype=int), None)
    assert tr.num_episodes == 0 and tr.n_max == 4


def test_state_space_indexing() -> None:
    ss = StateSpace(n_max=4, num_bins=3)
    s = State(3, 2, 1, 2)
    assert ss.unindex(ss.index(3, 2, 1, 2)) == s
    assert ss.size == 5 * 5 * 5 * 3
    arr = ss.index_array(np.array([3]), np.array([2]), np.array([1]), np.array([2]))
    assert int(arr[0]) == ss.index(3, 2, 1, 2)
    assert (
        ss.is_valid(s) and not ss.is_valid(State(3, 1, 2, 0)) and not ss.is_valid(State(0, 0, 0, 0))
    )
