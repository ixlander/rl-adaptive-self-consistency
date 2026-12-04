"""Problem records and stratified split construction (pure functions, no network)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "test", "transfer")


@dataclass(frozen=True)
class Problem:
    """One benchmark problem.

    ``level`` is 1..5 for MATH and 0 for GSM8K; ``domain`` selects the answer checker.
    """

    problem_id: str
    problem: str
    gold: str
    level: int
    subject: str
    domain: str


def normalize_problem_text(text: str) -> str:
    """Normalization used to detect overlap between MATH train and MATH-500."""
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_level(level: str) -> int | None:
    """``"Level 3"`` -> 3; malformed levels (e.g. ``"Level ?"``) -> ``None``."""
    m = re.fullmatch(r"Level (\d)", level.strip())
    return int(m.group(1)) if m else None


def largest_remainder_allocation(sizes: dict[Hashable, int], total: int) -> dict[Hashable, int]:
    """Allocate ``total`` items to strata proportionally to ``sizes`` (Hamilton method).

    Ties in the remainders are broken by the sorted stratum key, so the result is
    deterministic. Never allocates more than a stratum holds.
    """
    pool = sum(sizes.values())
    if total > pool:
        raise ValueError(f"cannot draw {total} items from {pool}")
    keys = sorted(sizes, key=repr)
    exact = {k: total * sizes[k] / pool for k in keys}
    alloc = {k: int(np.floor(exact[k])) for k in keys}
    leftover = total - sum(alloc.values())
    order = sorted(keys, key=lambda k: (-(exact[k] - alloc[k]), repr(k)))
    for k in order:
        if leftover == 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            leftover -= 1
    return alloc


def stratified_sample(
    ids: Sequence[str],
    strata: Sequence[Hashable],
    total: int,
    rng: np.random.Generator,
) -> list[str]:
    """Stratified sample of ``total`` ids without replacement (result sorted)."""
    by_stratum: dict[Hashable, list[str]] = defaultdict(list)
    for pid, s in zip(ids, strata, strict=True):
        by_stratum[s].append(pid)
    alloc = largest_remainder_allocation({k: len(v) for k, v in by_stratum.items()}, total)
    chosen: list[str] = []
    for key in sorted(by_stratum, key=repr):
        members = sorted(by_stratum[key])
        k = alloc[key]
        if k:
            idx = rng.choice(len(members), size=k, replace=False)
            chosen.extend(members[i] for i in sorted(idx.tolist()))
    return sorted(chosen)


def write_problems(path: str | Path, problems: Iterable[Problem]) -> None:
    """Write problems as JSON lines (sorted keys, UTF-8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for p in problems:
            fh.write(json.dumps(asdict(p), ensure_ascii=False, sort_keys=True) + "\n")


def read_problems(path: str | Path) -> list[Problem]:
    """Read problems written by :func:`write_problems`."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return [Problem(**json.loads(line)) for line in fh if line.strip()]
