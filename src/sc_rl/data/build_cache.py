"""Turn raw generations into the committed parquet cache (CPU step).

For each split: extract the last ``\\boxed{}`` answer, cluster equivalent answers per problem,
mark correctness (cluster correctness = correctness of its canonical representative), and write

* ``data/cache/{split}.parquet`` — one row per sample (schema :data:`CACHE_COLUMNS`);
* ``data/cache/{split}_meta.json`` — model, sampling params, generation env, sha256 of parquet;
* ``data/cache/texts_test.jsonl.gz`` — full reasoning texts (test split only, for the demo).

Usage::

    python -m sc_rl.data.build_cache --split train --partial-dir data/cache/_partial
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from sc_rl.data.extract import Domain, cluster_answers, extract_answer, is_correct
from sc_rl.data.generate_cache import Sample, read_parts
from sc_rl.data.problems import Problem, read_problems
from sc_rl.utils.io import sha256_file

log = logging.getLogger(__name__)

CACHE_COLUMNS: tuple[str, ...] = (
    "problem_id",
    "split",
    "sample_idx",
    "answer_raw",
    "answer_key",
    "is_valid",
    "is_correct",
    "mean_token_logprob",
    "num_tokens",
    "finish_reason",
    "level",
    "subject",
)


def problem_rows(problem: Problem, samples: Sequence[Sample], split: str) -> list[dict[str, Any]]:
    """Cache rows for one problem (samples must be sorted by ``sample_idx``)."""
    domain: Domain = "gsm8k" if problem.domain == "gsm8k" else "math"
    raws = [extract_answer(s.text, domain) for s in samples]
    keys = cluster_answers(raws, domain)
    key_correct: dict[str, bool] = {}
    for raw, key in zip(raws, keys, strict=True):
        if key is not None and key not in key_correct:
            # First member in sample order is the canonical representative.
            key_correct[key] = is_correct(problem.gold, raw, domain)
    rows = []
    for s, raw, key in zip(samples, raws, keys, strict=True):
        mean_lp = s.cumulative_logprob / s.num_tokens if s.num_tokens > 0 else float("nan")
        rows.append(
            {
                "problem_id": problem.problem_id,
                "split": split,
                "sample_idx": s.sample_idx,
                "answer_raw": raw,
                "answer_key": key,
                "is_valid": key is not None,
                "is_correct": bool(key is not None and key_correct[key]),
                "mean_token_logprob": float(mean_lp),
                "num_tokens": int(s.num_tokens),
                "finish_reason": s.finish_reason,
                "level": int(problem.level),
                "subject": problem.subject,
            }
        )
    return rows


def build_rows(
    problems: Sequence[Problem], samples: Sequence[Sample], split: str, expected_n: int | None
) -> pd.DataFrame:
    """Rows for all problems; fails if a problem is missing or has the wrong pool size."""
    by_pid: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_pid[s.problem_id].append(s)
    rows: list[dict[str, Any]] = []
    for p in tqdm(problems, desc=f"extract {split}", leave=False):
        pool = sorted(by_pid.get(p.problem_id, []), key=lambda s: s.sample_idx)
        if not pool:
            raise ValueError(f"no samples for {p.problem_id}")
        if expected_n is not None and len(pool) != expected_n:
            raise ValueError(f"{p.problem_id}: {len(pool)} samples, expected {expected_n}")
        if [s.sample_idx for s in pool] != list(range(len(pool))):
            raise ValueError(f"{p.problem_id}: non-contiguous sample_idx")
        rows.extend(problem_rows(p, pool, split))
    df = pd.DataFrame(rows, columns=list(CACHE_COLUMNS))
    if df["mean_token_logprob"].map(math.isnan).any():
        log.warning("%s: some samples have NaN mean_token_logprob", split)
    return df


def write_texts(path: Path, samples: Sequence[Sample]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        for s in sorted(samples, key=lambda s: (s.problem_id, s.sample_idx)):
            rec = {"problem_id": s.problem_id, "sample_idx": s.sample_idx, "text": s.text}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_split_cache(
    split: str,
    problems_dir: Path,
    partial_dir: Path,
    cache_dir: Path,
    expected_n: int | None,
    *,
    save_texts: bool,
) -> dict[str, Any]:
    problems = read_problems(problems_dir / f"{split}.jsonl")
    samples = read_parts(partial_dir, split)
    df = build_rows(problems, samples, split, expected_n)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet = cache_dir / f"{split}.parquet"
    df.to_parquet(parquet, index=False, compression="zstd")
    gen_metas = sorted((partial_dir / split).glob("gen_meta-shard*.json"))
    meta: dict[str, Any] = {
        "split": split,
        "num_problems": len(problems),
        "num_samples": len(df),
        "pool_size": expected_n,
        "parquet_sha256": sha256_file(parquet),
        "generation": [json.loads(p.read_text(encoding="utf-8")) for p in gen_metas],
        "valid_rate": float(df["is_valid"].mean()),
        "pass_at_1": float(df["is_correct"].mean()),
        "truncated_rate": float((df["finish_reason"] == "length").mean()),
    }
    from sc_rl.data import extract

    if extract.SYMBOLIC_MAX_VARS is not None or extract.SYMBOLIC_TIMEOUT is not None:
        meta["extraction_guards"] = {
            "symbolic_max_vars": extract.SYMBOLIC_MAX_VARS,
            "symbolic_timeout_s": extract.SYMBOLIC_TIMEOUT,
            "timeouts": extract.TIMEOUT_COUNT,
        }
    if save_texts:
        texts = cache_dir / f"texts_{split}.jsonl.gz"
        write_texts(texts, samples)
        meta["texts_sha256"] = sha256_file(texts)
    (cache_dir / f"{split}_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--problems-dir", default="data/problems")
    parser.add_argument("--partial-dir", default="data/cache/_partial")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--n", type=int, default=32, help="expected pool size per problem")
    parser.add_argument(
        "--symbolic-max-vars",
        type=int,
        default=None,
        help="skip sympy for answers (>40 chars) with more variables than this (off by default)",
    )
    parser.add_argument(
        "--symbolic-timeout",
        type=float,
        default=None,
        help="seconds per symbolic comparison, run in a worker process (off by default)",
    )
    args = parser.parse_args()
    from sc_rl.data import extract

    extract.SYMBOLIC_MAX_VARS = args.symbolic_max_vars
    extract.SYMBOLIC_TIMEOUT = args.symbolic_timeout
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    meta = build_split_cache(
        args.split,
        Path(args.problems_dir),
        Path(args.partial_dir),
        Path(args.cache_dir),
        args.n,
        save_texts=args.split == "test",
    )
    log.info("built %s: %s", args.split, {k: v for k, v in meta.items() if k != "generation"})


if __name__ == "__main__":
    main()
