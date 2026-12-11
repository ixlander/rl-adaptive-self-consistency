"""Pilot study and gate check (CLAUDE.md §5.5).

Step 1 (CPU env)::  python scripts/run_pilot.py select
Step 2 (GPU env)::  python -m sc_rl.data.generate_cache --split pilot --problems-dir results/pilot \
                        --out-dir results/pilot/raw --backend hf --n 8 --batch-problems 2
Step 3 (CPU env)::  python scripts/run_pilot.py report

Gates: valid extraction rate >= 95%; pass@1 in [0.35, 0.75]; majority@8 - pass@1 >= 3 p.p.

Second-model pilot (bonus E10, on MATH-500)::

    python scripts/run_pilot.py select --source test --name test_pilot --seed-offset 2
        --pilot-dir results/pilot_model2
    python scripts/run_pilot.py report --name test_pilot --fail-on-gate
        --pilot-dir results/pilot_model2/<model>
        --problems results/pilot_model2/test_pilot.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_rl.config import load_config
from sc_rl.data.build_cache import build_rows
from sc_rl.data.generate_cache import read_parts
from sc_rl.data.problems import read_problems, stratified_sample, write_problems
from sc_rl.utils.io import provenance, write_json
from sc_rl.utils.seeding import spawn_generators

log = logging.getLogger("pilot")
PILOT_DIR = Path("results/pilot")
PILOT_SIZE = 50
PILOT_N = 8


def select(config: str, source: str, pilot_dir: Path, name: str, seed_offset: int) -> None:
    """Stratified (by level) sample of PILOT_SIZE problems from ``source``."""
    cfg = load_config(config)
    pool = read_problems(Path("data/problems") / f"{source}.jsonl")
    (rng,) = spawn_generators(cfg.splits.seed + seed_offset, 1)
    ids = stratified_sample([p.problem_id for p in pool], [p.level for p in pool], PILOT_SIZE, rng)
    chosen = set(ids)
    write_problems(pilot_dir / f"{name}.jsonl", [p for p in pool if p.problem_id in chosen])
    log.info("wrote %d pilot problems from %s", len(ids), source)


def majority_correct(group: pd.DataFrame) -> bool:
    """Majority vote over all samples of one problem (ties -> higher summed confidence,
    then earlier first appearance), matching the environment's leader rule."""
    valid = group[group["is_valid"]].sort_values("sample_idx")
    if valid.empty:
        return False
    stats = valid.groupby("answer_key", sort=False).agg(
        votes=("sample_idx", "size"),
        conf=("mean_token_logprob", "sum"),
        first=("sample_idx", "min"),
        correct=("is_correct", "first"),
    )
    stats = stats.sort_values(["votes", "conf", "first"], ascending=[False, False, True])
    return bool(stats["correct"].iloc[0])


def report(pilot_dir: Path, problems_path: Path, name: str) -> dict[str, Any]:
    """Gate report for raw generations in ``{pilot_dir}/raw/{name}``."""
    problems = read_problems(problems_path)
    samples = read_parts(pilot_dir / "raw", name)
    df = build_rows(problems, samples, name, PILOT_N)
    df.to_parquet(pilot_dir / f"{name}.parquet", index=False)
    per_problem = df.groupby("problem_id")
    valid_rate = float(df["is_valid"].mean())
    pass1 = float(df["is_correct"].mean())
    maj = float(np.mean([majority_correct(g) for _, g in per_problem]))
    frac_correct = per_problem["is_correct"].mean()
    by_level = df.groupby("level")["is_correct"].mean().round(3).to_dict()
    out: dict[str, Any] = {
        "num_problems": len(problems),
        "samples_per_problem": PILOT_N,
        "valid_rate": valid_rate,
        "pass_at_1": pass1,
        "majority_at_8": maj,
        "majority_minus_pass1_pp": 100 * (maj - pass1),
        "truncated_rate": float((df["finish_reason"] == "length").mean()),
        "mean_num_tokens": float(df["num_tokens"].mean()),
        "frac_problems_all_correct": float((frac_correct == 1).mean()),
        "frac_problems_none_correct": float((frac_correct == 0).mean()),
        "pass_at_1_by_level": {str(k): v for k, v in by_level.items()},
        "gates": {
            "valid_rate>=0.95": valid_rate >= 0.95,
            "0.35<=pass@1<=0.75": 0.35 <= pass1 <= 0.75,
            "maj@8-pass@1>=3pp": 100 * (maj - pass1) >= 3,
        },
        "provenance": provenance(),
    }
    write_json(pilot_dir / f"{name}_report.json", out, force=True)
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["select", "report"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--source", default="train", help="split to sample pilot problems from")
    parser.add_argument("--pilot-dir", default=str(PILOT_DIR))
    parser.add_argument("--problems", default=None, help="pilot problems file (report step)")
    parser.add_argument("--name", default="pilot")
    parser.add_argument("--seed-offset", type=int, default=1)
    parser.add_argument("--fail-on-gate", action="store_true", help="exit 1 if a gate fails")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pilot_dir = Path(args.pilot_dir)
    if args.step == "select":
        select(args.config, args.source, pilot_dir, args.name, args.seed_offset)
        return
    problems = Path(args.problems) if args.problems else pilot_dir / f"{args.name}.jsonl"
    out = report(pilot_dir, problems, args.name)
    if args.fail_on_gate and not all(out["gates"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
