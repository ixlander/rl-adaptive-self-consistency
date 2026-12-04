"""Load the parquet cache into dense numpy pools and fit confidence bins.

A *pool* holds, for every problem ``p`` and sample ``k``:

* ``answers[p, k]`` — cluster index of the extracted answer (``-1`` = invalid). Cluster indices
  are numbered by first appearance in ``sample_idx`` order, so they are deterministic;
* ``conf[p, k]`` — mean per-token log-probability of the sample;
* ``cluster_correct[p, c]`` — whether cluster ``c`` is the gold answer.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sc_rl.utils.io import verify_sha256

INVALID = -1


@dataclass(frozen=True)
class Pool:
    """Dense per-split sample pool (see module docstring)."""

    problem_ids: tuple[str, ...]
    answers: np.ndarray  # int16 [P, K]
    conf: np.ndarray  # float64 [P, K]
    cluster_correct: np.ndarray  # bool [P, K]
    levels: np.ndarray  # int64 [P]
    subjects: tuple[str, ...]

    def __post_init__(self) -> None:
        P, K = self.answers.shape
        if self.conf.shape != (P, K) or self.cluster_correct.shape != (P, K):
            raise ValueError("pool arrays have inconsistent shapes")
        if len(self.problem_ids) != P or self.levels.shape != (P,) or len(self.subjects) != P:
            raise ValueError("pool metadata has inconsistent length")
        if self.answers.min() < INVALID or self.answers.max() >= K:
            raise ValueError("answer cluster ids out of range")
        if not np.isfinite(self.conf).all():
            raise ValueError("conf must be finite (impute before building the pool)")

    @property
    def num_problems(self) -> int:
        return int(self.answers.shape[0])

    @property
    def pool_size(self) -> int:
        return int(self.answers.shape[1])

    def subset(self, idx: Sequence[int] | np.ndarray) -> Pool:
        """Pool restricted to problems ``idx`` (in that order)."""
        idx = np.asarray(idx, dtype=np.int64)
        return Pool(
            problem_ids=tuple(self.problem_ids[i] for i in idx),
            answers=self.answers[idx],
            conf=self.conf[idx],
            cluster_correct=self.cluster_correct[idx],
            levels=self.levels[idx],
            subjects=tuple(self.subjects[i] for i in idx),
        )

    def sample_correct(self) -> np.ndarray:
        """bool [P, K]: whether each individual sample is correct."""
        safe = np.where(self.answers >= 0, self.answers, 0)
        return np.take_along_axis(self.cluster_correct, safe, axis=1) & (self.answers >= 0)


def pool_from_frame(df: pd.DataFrame, problem_order: Sequence[str] | None = None) -> Pool:
    """Build a :class:`Pool` from cache rows (schema of ``build_cache.CACHE_COLUMNS``).

    Missing confidences (NaN) are imputed with the minimum confidence of the frame.
    """
    df = df.sort_values(["problem_id", "sample_idx"], kind="stable")
    order = list(problem_order) if problem_order is not None else sorted(df["problem_id"].unique())
    groups = {pid: g for pid, g in df.groupby("problem_id", sort=False)}
    missing = [pid for pid in order if pid not in groups]
    if missing:
        raise ValueError(f"{len(missing)} problems missing from cache, e.g. {missing[:3]}")
    sizes = {len(groups[pid]) for pid in order}
    if len(sizes) != 1:
        raise ValueError(f"problems have different pool sizes: {sorted(sizes)}")
    (K,) = sizes
    P = len(order)
    conf_fill = float(df["mean_token_logprob"].min())
    answers = np.full((P, K), INVALID, dtype=np.int16)
    conf = np.zeros((P, K), dtype=np.float64)
    correct = np.zeros((P, K), dtype=bool)
    levels = np.zeros(P, dtype=np.int64)
    subjects: list[str] = []
    for p, pid in enumerate(order):
        g = groups[pid]
        if g["sample_idx"].tolist() != list(range(K)):
            raise ValueError(f"{pid}: sample_idx is not 0..{K - 1}")
        cluster_of: dict[str, int] = {}
        for k, (key, ok) in enumerate(zip(g["answer_key"], g["is_correct"], strict=True)):
            if key is None or (isinstance(key, float) and np.isnan(key)):
                continue
            c = cluster_of.setdefault(str(key), len(cluster_of))
            answers[p, k] = c
            correct[p, c] = bool(ok)
        conf[p] = np.nan_to_num(g["mean_token_logprob"].to_numpy(dtype=np.float64), nan=conf_fill)
        levels[p] = int(g["level"].iloc[0])
        subjects.append(str(g["subject"].iloc[0]))
    return Pool(tuple(order), answers, conf, correct, levels, tuple(subjects))


def load_pool(cache_dir: str | Path, split: str, *, check_hash: bool = True) -> Pool:
    """Load ``{cache_dir}/{split}.parquet``; verifies sha256 against ``{split}_meta.json``.

    Problem order follows ``data/splits``-style ordering stored in the parquet (sorted ids).
    """
    cache_dir = Path(cache_dir)
    parquet = cache_dir / f"{split}.parquet"
    if check_hash:
        meta = json.loads((cache_dir / f"{split}_meta.json").read_text(encoding="utf-8"))
        verify_sha256(parquet, meta["parquet_sha256"])
    return pool_from_frame(pd.read_parquet(parquet))


def random_prefixes(
    num_episodes: int, pool_size: int, length: int, rng: np.random.Generator
) -> np.ndarray:
    """``[E, length]`` prefixes of independent uniform random permutations of ``range(K)``."""
    keys = rng.random((num_episodes, pool_size))
    return np.argsort(keys, axis=1, kind="stable")[:, :length].astype(np.int64)


def fit_conf_edges(
    pool: Pool, n_max: int, num_bins: int, rng: np.random.Generator, num_perms: int = 20
) -> np.ndarray:
    """Quantile edges (``num_bins - 1`` values) of the leader's mean confidence.

    The distribution is collected over all states visited when always sampling up to
    ``n_max`` on random permutations of ``pool`` (use the **train** pool only — no leakage).
    """
    from sc_rl.env.trajectories import compute_trajectories  # local import: avoid cycle

    if num_bins <= 1:
        return np.zeros(0)
    P = pool.num_problems
    prob = np.repeat(np.arange(P), num_perms)
    perms = random_prefixes(len(prob), pool.pool_size, n_max, rng)
    traj = compute_trajectories(pool, prob, perms, conf_edges=None)
    vals = traj.leader_conf[traj.c1 > 0]
    qs = np.linspace(0, 1, num_bins + 1)[1:-1]
    return np.asarray(np.quantile(vals, qs), dtype=np.float64)
