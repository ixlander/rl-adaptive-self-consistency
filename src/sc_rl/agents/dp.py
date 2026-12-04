"""Model-based reference: dynamic programming on an estimated model (report §Algorithm).

1. Roll out "always SAMPLE up to N_max" on many random permutations of the **train** pool and
   estimate ``P̂(s' | s)`` and ``p̂(s) = P(leader correct | s)`` by counting.
2. Backward induction over ``n`` (γ = 1)::

       V(s) = p̂(s)                                           if n = N_max
       V(s) = max( p̂(s),  -λ + Σ_s' P̂(s' | s) V(s') )         otherwise

3. Greedy policy: STOP iff ``p̂(s) >= continuation`` (ties -> STOP; unseen states -> STOP).

It is the optimum *for this state abstraction and this empirical model*; tabular Q-learning,
which is model-free, should converge to (approximately) the same policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sc_rl.env.trajectories import Trajectories
from sc_rl.env.types import StateSpace


@dataclass(frozen=True)
class EmpiricalModel:
    """Counts-based model of the stopping MDP on a state space."""

    space: StateSpace
    visits: np.ndarray  # [S] number of times each state was visited
    p_correct: np.ndarray  # [S] p̂(s) (0 for unseen states)
    trans_src: np.ndarray  # [M] source state of each observed transition type
    trans_dst: np.ndarray  # [M] destination state
    trans_prob: np.ndarray  # [M] P̂(dst | src)


def estimate_model(traj: Trajectories, space: StateSpace) -> EmpiricalModel:
    """Estimate ``P̂`` and ``p̂`` from always-sample trajectories."""
    s = space.index_array(traj.n, traj.c1, traj.c2, traj.conf_bin)  # [E, T]
    flat = s.ravel()
    visits = np.bincount(flat, minlength=space.size)
    hits = np.bincount(
        flat, weights=traj.leader_correct.ravel().astype(float), minlength=space.size
    )
    p_correct = np.divide(hits, visits, out=np.zeros(space.size), where=visits > 0)

    src = s[:, :-1].ravel()
    dst = s[:, 1:].ravel()
    pair = src.astype(np.int64) * space.size + dst
    uniq, counts = np.unique(pair, return_counts=True)
    t_src, t_dst = uniq // space.size, uniq % space.size
    out_visits = np.bincount(src, minlength=space.size)
    prob = counts / out_visits[t_src]
    return EmpiricalModel(space, visits, p_correct, t_src, t_dst, prob)


@dataclass(frozen=True)
class DPSolution:
    value: np.ndarray  # [S] V(s)
    continuation: np.ndarray  # [S] -λ + E[V(s')] (-inf at n = N_max / unseen)
    stop: np.ndarray  # bool table over (n, c1, c2, b)

    def stop_table(self, n_max: int, num_bins: int) -> np.ndarray:
        return self.stop


def solve(model: EmpiricalModel, lam: float) -> DPSolution:
    """Backward induction over ``n`` on the empirical model."""
    space = model.space
    n_of_state = np.unravel_index(np.arange(space.size), space.shape)[0]
    value = model.p_correct.copy()
    cont = np.full(space.size, -np.inf)
    n_of_src = n_of_state[model.trans_src]
    for n in range(space.n_max - 1, 0, -1):
        sel = n_of_src == n
        src, dst, prob = model.trans_src[sel], model.trans_dst[sel], model.trans_prob[sel]
        expected = np.bincount(src, weights=prob * value[dst], minlength=space.size)
        has = np.zeros(space.size, dtype=bool)
        has[src] = True
        cont[has] = -lam + expected[has]
        value[has] = np.maximum(model.p_correct[has], cont[has])
    stop = (model.p_correct >= cont).reshape(space.shape)
    stop[space.n_max] = True
    return DPSolution(value=value, continuation=cont, stop=stop)


def initial_value(model: EmpiricalModel, sol: DPSolution) -> float:
    """Expected ``G`` of the DP policy from the empirical distribution of ``s_1`` (n = 1)."""
    n_of_state = np.unravel_index(np.arange(model.space.size), model.space.shape)[0]
    first = (n_of_state == 1) & (model.visits > 0)
    w = model.visits[first] / model.visits[first].sum()
    return float((w * sol.value[first]).sum())
