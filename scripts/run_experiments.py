"""Run all experiments (E1–E8) from the committed cache; writes ``results/``.

Idempotent: finished runs are skipped unless ``--force``.

    python scripts/run_experiments.py --config configs/default.yaml [--only main,baselines]
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from pathlib import Path

from sc_rl.config import load_config
from sc_rl.eval.data_stats import pool_stats, sanity_checks
from sc_rl.experiments.context import Context
from sc_rl.experiments.reference import run_baselines, run_dp
from sc_rl.experiments.rl import run_double_q, run_main, run_sarsa, run_sensitivity
from sc_rl.utils.io import package_versions, write_json

STEPS = ("data", "baselines", "main", "dp", "sarsa", "double_q", "sensitivity")
log = logging.getLogger("experiments")


def run_data(ctx: Context) -> None:
    """Data statistics (F7) and sanity checks."""
    stats = {s: pool_stats(p, num_perms=20, seed=0) for s, p in ctx.pools.items()}
    checks = {s: sanity_checks(v) for s, v in stats.items()}
    write_json(ctx.path("data_stats.json"), stats, force=True)
    write_json(
        ctx.path("data_checks.json"),
        {"checks": checks, "conf_edges": ctx.conf_edges.tolist()},
        force=True,
    )
    meta = {
        s: {"problem_ids": list(p.problem_ids), "levels": p.levels.tolist()}
        for s, p in ctx.pools.items()
    }
    write_json(ctx.path("problems_meta.json"), meta, force=True)


def write_env_info(results_dir: Path) -> None:
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}"]
    lines += [f"cpu {platform.processor()}"]
    lines += [f"{k}=={v}" for k, v in sorted(package_versions().items())]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "env_info.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--only", default=",".join(STEPS), help=f"subset of {STEPS}")
    parser.add_argument("--force", action="store_true", help="overwrite existing results")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = load_config(args.config)
    ctx = Context.build(cfg, force=args.force)
    write_env_info(ctx.results_dir)
    steps = {
        "data": run_data,
        "baselines": run_baselines,
        "main": run_main,
        "dp": run_dp,
        "sarsa": run_sarsa if cfg.experiment.run_sarsa else None,
        "double_q": run_double_q if cfg.experiment.run_double_q else None,
        "sensitivity": run_sensitivity,
    }
    for name in args.only.split(","):
        fn = steps[name]
        if fn is None:
            continue
        t0 = time.time()
        fn(ctx)
        log.info("step %s done in %.0fs", name, time.time() - t0)
    # E7 N_max = 8 needs baselines evaluated at the same horizon.
    for n in cfg.sensitivity.n_max_values:
        if "sensitivity" in args.only and n != cfg.env.n_max:
            run_baselines(ctx, n_max=n)


if __name__ == "__main__":
    main()
