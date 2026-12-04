"""Aggregation over seeds and paired bootstrap over problems."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


@dataclass(frozen=True)
class MeanStd:
    mean: float
    std: float
    ci95: float  # half-width of the t-based 95% CI of the mean
    n: int


def mean_std(values: np.ndarray | list[float]) -> MeanStd:
    """Mean, sample std (ddof=1) and 95% CI half-width over seeds."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        raise ValueError("no values")
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    half = float(sps.t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
    return MeanStd(float(x.mean()), std, half, n)


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    lo: float
    hi: float
    p_le_zero: float  # fraction of bootstrap means <= 0 (one-sided)


def paired_bootstrap(
    diff_per_problem: np.ndarray, num_resamples: int, rng: np.random.Generator
) -> BootstrapCI:
    """95% percentile CI of the mean of per-problem differences (resampling problems).

    ``diff_per_problem[i]`` is e.g. ``J_RL(i) - J_baseline(i)`` on problem ``i``, both
    evaluated on the same permutations.
    """
    d = np.asarray(diff_per_problem, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("expected a non-empty 1-D array")
    idx = rng.integers(0, len(d), size=(num_resamples, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return BootstrapCI(float(d.mean()), float(lo), float(hi), float((means <= 0).mean()))
