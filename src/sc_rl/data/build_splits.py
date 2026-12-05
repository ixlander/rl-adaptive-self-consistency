"""Build train/val/test/transfer splits from pinned Hugging Face dataset revisions.

Outputs (committed to the repo):

* ``data/splits/{split}.json`` — ``{"split", "source", "revision", "ids"}``;
* ``data/problems/{split}.jsonl`` — full problem records (text, gold answer, level, subject).

Usage::

    python -m sc_rl.data.build_splits --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from sc_rl.config import Config, load_config
from sc_rl.data.extract import gsm8k_gold, last_boxed
from sc_rl.data.problems import (
    Problem,
    normalize_problem_text,
    parse_level,
    stratified_sample,
    write_problems,
)
from sc_rl.utils.seeding import spawn_generators

log = logging.getLogger(__name__)

MATH_SUBJECTS: tuple[str, ...] = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def _download(repo: str, revision: str, filename: str, raw_dir: Path) -> bytes:
    target = raw_dir / repo.replace("/", "__") / revision / filename
    if not target.exists():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
        log.info("downloading %s", url)
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as resp:
            target.write_bytes(resp.read())
    return target.read_bytes()


def load_math500(cfg: Config, raw_dir: Path) -> list[Problem]:
    data = _download(cfg.splits.math500_dataset, cfg.splits.math500_revision, "test.jsonl", raw_dir)
    out = []
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out.append(
            Problem(
                problem_id=r["unique_id"],
                problem=r["problem"],
                gold=r["answer"],
                level=int(r["level"]),
                subject=r["subject"],
                domain="math",
            )
        )
    return sorted(out, key=lambda p: p.problem_id)


def load_math_train(cfg: Config, raw_dir: Path) -> tuple[list[Problem], dict[str, int]]:
    """All usable MATH train problems + counts of dropped items by reason."""
    problems: list[Problem] = []
    dropped = {"bad_level": 0, "no_boxed_gold": 0}
    for subject in MATH_SUBJECTS:
        fname = f"{subject}/train-00000-of-00001.parquet"
        df = pd.read_parquet(
            io.BytesIO(
                _download(
                    cfg.splits.math_train_dataset, cfg.splits.math_train_revision, fname, raw_dir
                )
            )
        )
        for i, row in enumerate(df.itertuples(index=False)):
            level = parse_level(str(row.level))
            gold = last_boxed(str(row.solution))
            if level is None:
                dropped["bad_level"] += 1
                continue
            if gold is None:
                dropped["no_boxed_gold"] += 1
                continue
            problems.append(
                Problem(
                    problem_id=f"math_train/{subject}/{i:04d}",
                    problem=str(row.problem),
                    gold=gold,
                    level=level,
                    subject=str(row.type),
                    domain="math",
                )
            )
    return problems, dropped


def load_gsm8k_test(cfg: Config, raw_dir: Path) -> list[Problem]:
    df = pd.read_parquet(
        io.BytesIO(
            _download(
                cfg.splits.gsm8k_dataset,
                cfg.splits.gsm8k_revision,
                "main/test-00000-of-00001.parquet",
                raw_dir,
            )
        )
    )
    return [
        Problem(
            problem_id=f"gsm8k_test/{i:04d}",
            problem=str(row.question),
            gold=gsm8k_gold(str(row.answer)),
            level=0,
            subject="gsm8k",
            domain="gsm8k",
        )
        for i, row in enumerate(df.itertuples(index=False))
    ]


def build(cfg: Config, out_root: Path, raw_dir: Path) -> dict[str, object]:
    """Build all splits; returns a summary dict."""
    gen_trainval, gen_val, gen_transfer = spawn_generators(cfg.splits.seed, 3)

    test = load_math500(cfg, raw_dir)
    assert len(test) == cfg.splits.test_size, len(test)
    test_texts = {normalize_problem_text(p.problem) for p in test}

    math_train, dropped = load_math_train(cfg, raw_dir)
    overlap = [p for p in math_train if normalize_problem_text(p.problem) in test_texts]
    # Exact duplicates inside MATH train would make train/val overlap: keep first occurrence.
    seen: set[str] = set()
    candidates: list[Problem] = []
    for p in sorted(math_train, key=lambda p: p.problem_id):
        key = normalize_problem_text(p.problem)
        if key in test_texts or key in seen:
            continue
        seen.add(key)
        candidates.append(p)

    by_id = {p.problem_id: p for p in candidates}
    n_tv = cfg.splits.train_size + cfg.splits.val_size
    tv_ids = stratified_sample(
        [p.problem_id for p in candidates],
        [(p.subject, p.level) for p in candidates],
        n_tv,
        gen_trainval,
    )
    val_ids = stratified_sample(
        tv_ids, [(by_id[i].subject, by_id[i].level) for i in tv_ids], cfg.splits.val_size, gen_val
    )
    val_set = set(val_ids)
    train_ids = [i for i in tv_ids if i not in val_set]

    gsm = load_gsm8k_test(cfg, raw_dir)
    idx = np.sort(gen_transfer.choice(len(gsm), size=cfg.splits.transfer_size, replace=False))
    transfer = [gsm[i] for i in idx.tolist()]

    splits: dict[str, tuple[list[Problem], str, str]] = {
        "train": (
            [by_id[i] for i in train_ids],
            cfg.splits.math_train_dataset,
            cfg.splits.math_train_revision,
        ),
        "val": (
            [by_id[i] for i in val_ids],
            cfg.splits.math_train_dataset,
            cfg.splits.math_train_revision,
        ),
        "test": (test, cfg.splits.math500_dataset, cfg.splits.math500_revision),
        "transfer": (transfer, cfg.splits.gsm8k_dataset, cfg.splits.gsm8k_revision),
    }
    _check_disjoint(splits)

    for name, (problems, source, revision) in splits.items():
        write_problems(out_root / "problems" / f"{name}.jsonl", problems)
        ids_path = out_root / "splits" / f"{name}.json"
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": name,
            "source": source,
            "revision": revision,
            "ids": [p.problem_id for p in problems],
        }
        ids_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")

    return {
        "math_train_usable": len(math_train),
        "math_train_dropped": dropped,
        "math_train_overlap_with_math500": len(overlap),
        "sizes": {k: len(v[0]) for k, v in splits.items()},
    }


def _check_disjoint(splits: dict[str, tuple[list[Problem], str, str]]) -> None:
    names = list(splits)
    texts = {n: {normalize_problem_text(p.problem) for p in splits[n][0]} for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = texts[a] & texts[b]
            if common:
                raise RuntimeError(f"splits {a} and {b} share {len(common)} problems")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="data")
    parser.add_argument("--raw-dir", default="data/raw")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = build(load_config(args.config), Path(args.out), Path(args.raw_dir))
    log.info("summary: %s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
