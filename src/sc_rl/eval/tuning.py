"""Baseline hyperparameter grids and tuning on the train split (same objective ``J``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import product
from typing import Any

from sc_rl.baselines.policies import ESC, ASCBeta, FixedK, RandomStop, RatioThreshold
from sc_rl.config import BaselinesConfig
from sc_rl.env.trajectories import Trajectories
from sc_rl.eval.evaluate import EvalResult, evaluate
from sc_rl.utils.seeding import make_rng

#: Families that are tuned per λ and compared against RL.
TUNED_FAMILIES: tuple[str, ...] = ("fixed_k", "ratio", "asc", "esc")


@dataclass(frozen=True)
class Candidate:
    """One baseline configuration: family name, hyperparameters and a policy factory."""

    family: str
    params: dict[str, Any]
    make: Callable[[], Any]

    @property
    def label(self) -> str:
        inner = ",".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.family}({inner})"


def _random_stop(p: float, seed: int) -> RandomStop:
    # A fresh generator per make() call -> every evaluation of this candidate is identical.
    return RandomStop(p, make_rng(seed))


def baseline_grid(cfg: BaselinesConfig, random_seed: int = 0) -> list[Candidate]:
    """All baseline configurations of CLAUDE.md §6 (B1–B5)."""
    out: list[Candidate] = []
    for k in cfg.fixed_k:
        out.append(Candidate("fixed_k", {"k": k}, partial(FixedK, k)))
    for tau, n_min in product(cfg.ratio_tau, cfg.ratio_n_min):
        out.append(
            Candidate("ratio", {"tau": tau, "n_min": n_min}, partial(RatioThreshold, tau, n_min))
        )
    for c in cfg.asc_conf:
        out.append(Candidate("asc", {"conf": c}, partial(ASCBeta, c)))
    for w in cfg.esc_window:
        out.append(Candidate("esc", {"w": w}, partial(ESC, w)))
    for i, p in enumerate(cfg.random_p):
        seed = random_seed * 1000 + i
        out.append(Candidate("random", {"p": p}, partial(_random_stop, p, seed)))
    return out


def evaluate_grid(
    grid: list[Candidate], traj: Trajectories, num_bins: int
) -> dict[str, EvalResult]:
    """Evaluate every candidate on the same trajectories (common random numbers)."""
    return {c.label: evaluate(c.make(), traj, num_bins) for c in grid}


def tune(grid: list[Candidate], results: dict[str, EvalResult], lam: float) -> dict[str, Candidate]:
    """Best candidate per family by ``J`` on the given (train) results.

    Ties are broken by the order in the grid (smaller budgets come first) -> deterministic.
    """
    best: dict[str, tuple[float, Candidate]] = {}
    for c in grid:
        j = results[c.label].objective(lam)
        if c.family not in best or j > best[c.family][0] + 1e-12:
            best[c.family] = (j, c)
    return {fam: c for fam, (_, c) in best.items()}
