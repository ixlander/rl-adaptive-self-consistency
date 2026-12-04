from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from sc_rl.data.problems import (
    SPLITS,
    Problem,
    largest_remainder_allocation,
    normalize_problem_text,
    parse_level,
    read_problems,
    stratified_sample,
    write_problems,
)
from sc_rl.utils.seeding import make_rng


def test_parse_level() -> None:
    assert parse_level("Level 3") == 3
    assert parse_level("Level ?") is None


def test_normalize_problem_text() -> None:
    assert normalize_problem_text("  What is\n 2+2? ") == "what is 2+2?"


def test_allocation_sums_and_proportional() -> None:
    alloc = largest_remainder_allocation({"a": 50, "b": 30, "c": 20}, 10)
    assert alloc == {"a": 5, "b": 3, "c": 2}
    alloc = largest_remainder_allocation({"a": 1, "b": 1, "c": 1}, 2)
    assert sum(alloc.values()) == 2
    with pytest.raises(ValueError):
        largest_remainder_allocation({"a": 1}, 2)


def test_stratified_sample_deterministic_and_stratified() -> None:
    ids = [f"p{i:03d}" for i in range(300)]
    strata = ["x"] * 200 + ["y"] * 100
    a = stratified_sample(ids, strata, 30, make_rng(1))
    b = stratified_sample(ids, strata, 30, make_rng(1))
    c = stratified_sample(ids, strata, 30, make_rng(2))
    assert a == b and a != c
    assert len(set(a)) == 30
    counts = Counter(strata[ids.index(i)] for i in a)
    assert counts == {"x": 20, "y": 10}


def test_problems_roundtrip(tmp_path: Path) -> None:
    probs = [Problem("id/1", "What?", "4", 2, "Algebra", "math")]
    write_problems(tmp_path / "p.jsonl", probs)
    assert read_problems(tmp_path / "p.jsonl") == probs


def test_committed_splits_are_disjoint(root: Path) -> None:
    texts: dict[str, set[str]] = {}
    for split in SPLITS:
        path = root / "data" / "problems" / f"{split}.jsonl"
        if not path.exists():
            pytest.skip("splits not built")
        texts[split] = {normalize_problem_text(p.problem) for p in read_problems(path)}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            assert not texts[a] & texts[b], (a, b)
    assert {len(v) for k, v in texts.items() if k in ("test", "transfer")} == {500}
