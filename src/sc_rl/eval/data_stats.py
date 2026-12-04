"""Descriptive statistics of a sample pool (figure F7) and data sanity checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_rl.data.pool import Pool, random_prefixes
from sc_rl.env.trajectories import compute_trajectories
from sc_rl.utils.seeding import make_rng


def majority_curve(pool: Pool, num_perms: int, seed: int) -> np.ndarray:
    """Mean majority@k accuracy for ``k = 1..K`` over random sample orders."""
    K = pool.pool_size
    problem = np.repeat(np.arange(pool.num_problems), num_perms)
    perms = random_prefixes(len(problem), K, K, make_rng(seed))
    traj = compute_trajectories(pool, problem, perms, None)
    curve: np.ndarray = traj.leader_correct.mean(axis=0)
    return curve


def pool_stats(pool: Pool, num_perms: int = 20, seed: int = 0) -> dict[str, Any]:
    """pass@1, majority@k curve, oracle coverage and distribution of per-problem accuracy."""
    correct = pool.sample_correct()
    frac = correct.mean(axis=1)
    curve = majority_curve(pool, num_perms, seed)
    levels = sorted(set(pool.levels.tolist()))
    by_level = {
        str(lv): {
            "num_problems": int((pool.levels == lv).sum()),
            "pass_at_1": float(correct[pool.levels == lv].mean()),
        }
        for lv in levels
    }
    hist, edges = np.histogram(frac, bins=np.linspace(0, 1, 11))
    return {
        "num_problems": pool.num_problems,
        "pool_size": pool.pool_size,
        "valid_rate": float((pool.answers >= 0).mean()),
        "pass_at_1": float(correct.mean()),
        "majority_at_k": {str(k + 1): float(v) for k, v in enumerate(curve)},
        "pass_at_k_pool": float(correct.any(axis=1).mean()),
        "frac_all_correct": float((frac == 1).mean()),
        "frac_none_correct": float((frac == 0).mean()),
        "per_problem_frac_correct_hist": {"counts": hist.tolist(), "edges": edges.tolist()},
        "mean_unique_answers": float(np.mean([len(set(r[r >= 0].tolist())) for r in pool.answers])),
        "by_level": by_level,
    }


def sanity_checks(stats: dict[str, Any]) -> dict[str, bool]:
    """Checks reported in ``results/data_checks.json``."""
    maj = stats["majority_at_k"]
    ks = sorted(int(k) for k in maj)
    curve = [maj[str(k)] for k in ks]
    return {
        "valid_rate>=0.95": stats["valid_rate"] >= 0.95,
        "majority@16>pass@1": maj.get("16", curve[-1]) > stats["pass_at_1"],
        # Majority accuracy should increase on average (allow small even/odd dips).
        "majority_curve_increasing_on_average": curve[-1] >= curve[0]
        and float(np.mean(np.diff(curve))) >= 0,
    }
