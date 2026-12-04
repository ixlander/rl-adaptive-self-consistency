"""Read ``results/`` into tidy structures for tables and figures (never touches training)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_LAM = re.compile(r"lambda=([0-9.eE+-]+)")
_SEED = re.compile(r"seed=(\d+)")


@dataclass(frozen=True)
class RLRun:
    exp: str
    tag: str
    lam: float
    seed: int
    payload: dict[str, Any]
    q_path: Path

    def metric(self, split: str, key: str) -> float:
        return float(self.payload["eval"][split][key])

    def per_problem(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        e = self.payload["eval"][split]
        return np.asarray(e["per_problem_accuracy"]), np.asarray(e["per_problem_mean_n"])


def load_rl_runs(results_dir: Path, exp: str) -> list[RLRun]:
    """All runs of ``results/{exp}/{tag}/lambda=*/seed=*.json`` sorted by (tag, λ, seed)."""
    runs = []
    for path in sorted((results_dir / exp).glob("*/lambda=*/seed=*.json")):
        lam_m, seed_m = _LAM.search(path.parent.name), _SEED.search(path.name)
        if lam_m is None or seed_m is None:  # pragma: no cover
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        runs.append(
            RLRun(
                exp,
                path.parent.parent.name,
                float(lam_m.group(1)),
                int(seed_m.group(1)),
                payload,
                path.with_suffix(".npz"),
            )
        )
    return sorted(runs, key=lambda r: (r.tag, r.lam, r.seed))


def group_runs(runs: list[RLRun]) -> dict[tuple[str, float], list[RLRun]]:
    """Group runs by (tag, λ); seeds sorted."""
    out: dict[tuple[str, float], list[RLRun]] = defaultdict(list)
    for r in runs:
        out[(r.tag, r.lam)].append(r)
    return {k: sorted(v, key=lambda r: r.seed) for k, v in sorted(out.items())}


def load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_dp(results_dir: Path) -> dict[tuple[str, float], dict[str, Any]]:
    out = {}
    for path in sorted((results_dir / "dp").glob("*/lambda=*/dp.json")):
        m = _LAM.search(path.parent.name)
        if m is None:  # pragma: no cover
            continue
        payload = load_json(path)
        payload["_npz"] = str(path.with_suffix(".npz"))
        out[(path.parent.parent.name, float(m.group(1)))] = payload
    return out


def load_baselines(results_dir: Path, n_max: int = 16) -> dict[str, Any]:
    return load_json(results_dir / "baselines" / f"n_max={n_max}.json")


def lam_key(lam: float) -> str:
    return f"lambda={lam:g}"
