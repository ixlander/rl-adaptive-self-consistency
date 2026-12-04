from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_rl.utils.io import (
    HashMismatchError,
    provenance,
    read_json,
    sha256_file,
    verify_sha256,
    write_json,
)
from sc_rl.utils.seeding import spawn_generators, train_streams


def test_streams_deterministic() -> None:
    a, b = train_streams(3), train_streams(3)
    assert np.array_equal(a.problems.integers(0, 1000, 50), b.problems.integers(0, 1000, 50))
    assert np.array_equal(a.exploration.random(50), b.exploration.random(50))


def test_streams_independent() -> None:
    s = train_streams(0)
    x = s.problems.integers(0, 1 << 30, 20)
    y = s.permutations.integers(0, 1 << 30, 20)
    assert not np.array_equal(x, y)


def test_different_seeds_differ() -> None:
    (g0,), (g1,) = spawn_generators(0, 1), spawn_generators(1, 1)
    assert not np.array_equal(g0.random(10), g1.random(10))


def test_json_roundtrip_and_no_overwrite(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "r.json"
    write_json(p, {"b": 1, "a": [1, 2]})
    assert read_json(p) == {"a": [1, 2], "b": 1}
    with pytest.raises(FileExistsError):
        write_json(p, {})
    write_json(p, {"x": 1}, force=True)
    assert read_json(p) == {"x": 1}


def test_sha256(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_file(p) == digest
    verify_sha256(p, digest)
    with pytest.raises(HashMismatchError):
        verify_sha256(p, "0" * 64)


def test_provenance_fields() -> None:
    prov = provenance()
    assert {"git_commit", "python", "packages", "timestamp_utc"} <= set(prov)
