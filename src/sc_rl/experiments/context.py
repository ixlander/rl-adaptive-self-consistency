"""Shared state of an experiment run: pools, confidence bins and evaluation trajectories."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sc_rl.config import Config, config_to_dict
from sc_rl.data.pool import Pool, fit_conf_edges, load_pool
from sc_rl.env.trajectories import Trajectories
from sc_rl.eval.evaluate import EvalResult, eval_trajectories
from sc_rl.utils.io import provenance, write_json
from sc_rl.utils.seeding import make_rng

log = logging.getLogger(__name__)

#: State variants: votes + confidence bin (main) and votes-only (ablation E3).
VARIANTS: tuple[str, ...] = ("votes_conf", "votes_only")


@dataclass
class Context:
    """Pools, confidence edges and cached evaluation trajectories for one config."""

    cfg: Config
    results_dir: Path
    pools: dict[str, Pool]
    conf_edges: np.ndarray
    force: bool = False
    _traj: dict[tuple[str, str, int, int], Trajectories] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        cfg: Config,
        *,
        cache_dir: Path | None = None,
        results_dir: Path | None = None,
        splits: tuple[str, ...] = ("train", "val", "test", "transfer"),
        force: bool = False,
        check_hash: bool = True,
    ) -> Context:
        cache = Path(cache_dir or cfg.paths.cache_dir)
        pools = {
            s: load_pool(cache, s, check_hash=check_hash)
            for s in splits
            if (cache / f"{s}.parquet").exists()
        }
        if "train" not in pools:
            raise FileNotFoundError(f"train cache missing in {cache}")
        edges = fit_conf_edges(
            pools["train"],
            cfg.env.n_max,
            cfg.env.num_conf_bins,
            make_rng(cfg.env.conf_fit_seed),
            cfg.env.conf_fit_perms,
        )
        log.info("confidence tertile edges (train): %s", np.round(edges, 4).tolist())
        return cls(cfg, Path(results_dir or cfg.paths.results_dir), pools, edges, force)

    # ------------------------------------------------------------------ variants
    def edges_for(self, variant: str) -> np.ndarray | None:
        if variant == "votes_conf":
            return self.conf_edges
        if variant == "votes_only":
            return None
        raise ValueError(f"unknown variant {variant!r}")

    def num_bins(self, variant: str) -> int:
        e = self.edges_for(variant)
        return 1 if e is None else len(e) + 1

    def trajectories(
        self, split: str, variant: str, n_max: int | None = None, num_perms: int | None = None
    ) -> Trajectories:
        """Fixed evaluation episodes (same permutations for every method and seed).

        The train split uses ``baselines.tuning_permutations``; val uses
        ``qlearning.val_eval_permutations``; test/transfer use ``experiment.eval_permutations``.
        """
        n_max = n_max or self.cfg.env.n_max
        if num_perms is None:
            num_perms = {
                "train": self.cfg.baselines.tuning_permutations,
                "val": self.cfg.qlearning.val_eval_permutations,
            }.get(split, self.cfg.experiment.eval_permutations)
        key = (split, variant, n_max, num_perms)
        if key not in self._traj:
            # Different splits get different (but fixed) permutation streams.
            seed = self.cfg.experiment.eval_seed + {"train": 1, "val": 2}.get(split, 0)
            self._traj[key] = eval_trajectories(
                self.pools[split], num_perms, n_max, seed, self.edges_for(variant)
            )
        return self._traj[key]

    # ------------------------------------------------------------------ output
    def path(self, *parts: str) -> Path:
        return self.results_dir.joinpath(*parts)

    def exists(self, path: Path) -> bool:
        return path.exists() and not self.force

    def save(self, path: Path, payload: dict[str, Any]) -> None:
        payload = {**payload, "config": config_to_dict(self.cfg), "provenance": provenance()}
        write_json(path, payload, force=self.force)

    def eval_splits(self) -> list[str]:
        out = ["test"]
        if self.cfg.experiment.run_transfer and "transfer" in self.pools:
            out.append("transfer")
        return [s for s in out if s in self.pools]


def result_block(res: EvalResult, lam: float, n_ref: int = 16) -> dict[str, Any]:
    """Summary metrics plus per-problem arrays (needed for paired bootstrap and per-level)."""
    acc, n = res.per_problem()
    return {
        **res.summary(lam, n_ref),
        "per_problem_accuracy": np.round(acc, 6).tolist(),
        "per_problem_mean_n": np.round(n, 6).tolist(),
    }


def lam_dir(lam: float) -> str:
    return f"lambda={lam:g}"
