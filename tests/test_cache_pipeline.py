"""Generation bookkeeping (resume / sharding) and cache building, with a fake generator."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from sc_rl.data.build_cache import CACHE_COLUMNS, build_rows, build_split_cache
from sc_rl.data.generate_cache import Sample, part_path, problem_seed, read_parts, run
from sc_rl.data.problems import Problem, write_problems

PROBLEMS = [
    Problem("p0", "1+1?", "2", 1, "Algebra", "math"),
    Problem("p1", "half?", r"\frac{1}{2}", 3, "Algebra", "math"),
    Problem("p2", "gsm", "18", 0, "gsm8k", "gsm8k"),
]
ANSWERS = {
    "p0": [r"\boxed{2}", r"\boxed{2.0}", "no box", r"\boxed{3}"],
    "p1": [r"\boxed{0.5}", r"\boxed{1/3}", r"\boxed{\frac12}", r"\boxed{1/3}"],
    "p2": [r"\boxed{\$18}", r"\boxed{18}", r"\boxed{20}", r"\boxed{18.00}"],
}


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate(self, problems: Sequence[Problem], n: int, seed: int) -> list[Sample]:
        self.calls.append([p.problem_id for p in problems])
        return [
            Sample(p.problem_id, i, ANSWERS[p.problem_id][i], 10 + i, -1.0 * (i + 1), "stop")
            for p in problems
            for i in range(n)
        ]


def test_problem_seed_stable() -> None:
    assert problem_seed(1234, "p0") == problem_seed(1234, "p0")
    assert problem_seed(1234, "p0") != problem_seed(1234, "p1")


def test_run_resumes_and_shards(tmp_path: Path) -> None:
    gen = FakeGenerator()
    kw = {"split": "s", "out_dir": tmp_path, "n": 4, "seed": 0, "batch_problems": 2}
    assert run(PROBLEMS, gen, shard=0, num_shards=2, **kw) == 1  # batch 0 only
    assert run(PROBLEMS, gen, shard=1, num_shards=2, **kw) == 1  # batch 1 only
    assert run(PROBLEMS, gen, **kw) == 0  # everything exists -> resume is a no-op
    assert gen.calls == [["p0", "p1"], ["p2"]]
    assert part_path(tmp_path, "s", 1).exists()
    assert len(read_parts(tmp_path, "s")) == 12


def test_build_rows_semantics(tmp_path: Path) -> None:
    gen = FakeGenerator()
    samples = gen.generate(PROBLEMS, 4, 0)
    df = build_rows(PROBLEMS, samples, "s", expected_n=4)
    assert tuple(df.columns) == CACHE_COLUMNS
    p0 = df[df.problem_id == "p0"].set_index("sample_idx")
    assert p0.is_valid.tolist() == [True, True, False, True]
    assert p0.answer_key[0] == p0.answer_key[1] == "2"
    assert p0.is_correct.tolist() == [True, True, False, False]
    p1 = df[df.problem_id == "p1"].set_index("sample_idx")
    assert p1.answer_key[0] == p1.answer_key[2]
    assert p1.is_correct.tolist() == [True, False, True, False]
    p2 = df[df.problem_id == "p2"]
    assert p2.is_correct.tolist() == [True, True, False, True]
    assert df.mean_token_logprob.iloc[1] == pytest.approx(-2.0 / 11)


def test_build_rows_rejects_incomplete_pool() -> None:
    samples = FakeGenerator().generate(PROBLEMS, 4, 0)
    with pytest.raises(ValueError, match="expected 5"):
        build_rows(PROBLEMS, samples, "s", expected_n=5)
    with pytest.raises(ValueError, match="no samples"):
        build_rows(PROBLEMS, samples[:4], "s", expected_n=4)


def test_build_split_cache_writes_files(tmp_path: Path) -> None:
    write_problems(tmp_path / "problems" / "test.jsonl", PROBLEMS)
    run(
        PROBLEMS,
        FakeGenerator(),
        split="test",
        out_dir=tmp_path / "raw",
        n=4,
        seed=0,
        batch_problems=2,
    )
    meta = build_split_cache(
        "test", tmp_path / "problems", tmp_path / "raw", tmp_path / "cache", 4, save_texts=True
    )
    df = pd.read_parquet(tmp_path / "cache" / "test.parquet")
    assert len(df) == 12 and meta["num_samples"] == 12
    assert (tmp_path / "cache" / "texts_test.jsonl.gz").exists()
    assert len(meta["parquet_sha256"]) == 64
