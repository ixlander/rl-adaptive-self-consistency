"""Deterministic synthetic cache used by the tests (10 problems x 8 samples).

Regenerate with ``python tests/fixtures/make_fixtures.py``; the output is committed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sc_rl.data.build_cache import CACHE_COLUMNS
from sc_rl.utils.io import sha256_file

HERE = Path(__file__).resolve().parent
NUM_PROBLEMS = 10
POOL_SIZE = 8


def make_frame(seed: int = 7) -> pd.DataFrame:
    """Problems with varied difficulty: easy (gold dominates), hard, hopeless, invalid-heavy."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(NUM_PROBLEMS):
        p_gold = [0.9, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.0, 0.7, 0.5][p]
        p_invalid = 0.4 if p == 9 else 0.05
        for k in range(POOL_SIZE):
            u = rng.random()
            if u < p_invalid:
                key, ok = None, False
            elif rng.random() < p_gold:
                key, ok = "gold", True
            else:
                key, ok = f"w{rng.integers(3)}", False
            rows.append(
                {
                    "problem_id": f"syn/{p:02d}",
                    "split": "fixture",
                    "sample_idx": k,
                    "answer_raw": key,
                    "answer_key": key,
                    "is_valid": key is not None,
                    "is_correct": ok,
                    "mean_token_logprob": float(-0.05 - 0.4 * rng.random() - (0 if ok else 0.1)),
                    "num_tokens": int(100 + rng.integers(400)),
                    "finish_reason": "stop",
                    "level": 1 + p % 5,
                    "subject": "Algebra" if p % 2 else "Geometry",
                }
            )
    return pd.DataFrame(rows, columns=list(CACHE_COLUMNS))


def main() -> None:
    path = HERE / "fixture.parquet"
    make_frame().to_parquet(path, index=False)
    meta = {"parquet_sha256": sha256_file(path)}
    (HERE / "fixture_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
