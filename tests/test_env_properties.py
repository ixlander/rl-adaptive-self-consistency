"""Property-based tests on random pools and permutations (hypothesis)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_rl.data.pool import Pool
from sc_rl.env.sc_env import SelfConsistencyEnv
from sc_rl.env.trajectories import compute_trajectories
from sc_rl.env.types import Action
from test_env import env_trajectory, majority_at_k_direct


@st.composite
def pools(draw: st.DrawFn) -> Pool:
    P = draw(st.integers(1, 4))
    K = draw(st.integers(3, 10))
    C = draw(st.integers(1, min(4, K)))
    answers = np.array(
        draw(
            st.lists(
                st.lists(st.integers(-1, C - 1), min_size=K, max_size=K), min_size=P, max_size=P
            )
        ),
        dtype=np.int16,
    )
    # Few distinct confidence values -> exact ties in summed confidence are exercised too.
    conf = np.array(
        draw(
            st.lists(
                st.lists(st.sampled_from([-0.1, -0.2, -0.5]), min_size=K, max_size=K),
                min_size=P,
                max_size=P,
            )
        )
    )
    correct = np.zeros((P, K), dtype=bool)
    for p in range(P):
        gold = draw(st.integers(-1, C - 1))  # -1: no correct answer in the pool
        if gold >= 0:
            correct[p, gold] = True
    return Pool(
        tuple(f"h{p}" for p in range(P)),
        answers,
        conf,
        correct,
        np.ones(P, np.int64),
        ("s",) * P,
    )


@settings(max_examples=60, deadline=None)
@given(pool=pools(), data=st.data())
def test_invariants_and_vectorized_equivalence(pool: Pool, data: st.DataObject) -> None:
    K = pool.pool_size
    n_max = data.draw(st.integers(1, K))
    p = data.draw(st.integers(0, pool.num_problems - 1))
    perm = np.array(data.draw(st.permutations(list(range(K)))))
    edges = np.array([-0.4, -0.15])
    ref = env_trajectory(pool, p, perm[:n_max], edges)
    tr = compute_trajectories(pool, np.array([p]), perm[None, :n_max], edges)
    for t, (n, c1, c2, b, ok, last) in enumerate(ref):
        assert n == t + 1 <= n_max
        assert c1 >= c2 >= 0 and c1 + c2 <= n
        assert (tr.c1[0, t], tr.c2[0, t], tr.conf_bin[0, t]) == (c1, c2, b)
        assert bool(tr.leader_correct[0, t]) == ok and int(tr.last_answer[0, t]) == last


@settings(max_examples=60, deadline=None)
@given(pool=pools(), data=st.data())
def test_episode_length_and_fixed_k(pool: Pool, data: st.DataObject) -> None:
    K = pool.pool_size
    n_max = data.draw(st.integers(1, K))
    k = data.draw(st.integers(1, n_max))
    p = data.draw(st.integers(0, pool.num_problems - 1))
    perm = np.array(data.draw(st.permutations(list(range(K)))))
    env = SelfConsistencyEnv(pool, lam=0.01, n_max=n_max)
    obs, _ = env.reset(options={"problem": p, "perm": perm})
    steps, done, reward = 0, False, 0.0
    while not done:
        obs, reward, done, _, _ = env.step(Action.SAMPLE if obs[0] < k else Action.STOP)
        steps += 1
        assert steps <= n_max
    assert bool(reward) == majority_at_k_direct(pool, p, perm, k)


@settings(max_examples=30, deadline=None)
@given(pool=pools(), data=st.data())
def test_always_sample_terminates_at_n_max(pool: Pool, data: st.DataObject) -> None:
    n_max = data.draw(st.integers(1, pool.pool_size))
    env = SelfConsistencyEnv(pool, lam=0.0, n_max=n_max)
    obs, _ = env.reset(seed=data.draw(st.integers(0, 1000)))
    done = False
    while not done:
        obs, _, done, _, _ = env.step(Action.SAMPLE)
    assert obs[0] == n_max
