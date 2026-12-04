"""Baselines (tuned on train, full grids for Pareto fronts), oracle and DP reference (E4)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from sc_rl.agents import dp
from sc_rl.data.pool import random_prefixes
from sc_rl.env.trajectories import compute_trajectories
from sc_rl.env.types import StateSpace
from sc_rl.eval.evaluate import evaluate, evaluate_oracle
from sc_rl.eval.tuning import baseline_grid, evaluate_grid, tune
from sc_rl.experiments.context import Context, lam_dir, result_block
from sc_rl.utils.seeding import make_rng

log = logging.getLogger(__name__)


def run_baselines(ctx: Context, n_max: int | None = None) -> None:
    """Evaluate the whole baseline grid on train/test/transfer and tune per λ on train.

    Baselines ignore the confidence bin, so trajectories of the votes-only variant are used
    (identical permutations to every other method).
    """
    n_max = n_max or ctx.cfg.env.n_max
    out = ctx.path("baselines", f"n_max={n_max}.json")
    if ctx.exists(out):
        return
    grid = [c for c in baseline_grid(ctx.cfg.baselines) if c.params.get("k", 0) <= n_max]
    splits = ["train", *ctx.eval_splits()]
    results = {s: evaluate_grid(grid, ctx.trajectories(s, "votes_only", n_max), 1) for s in splits}
    lams = ctx.cfg.experiment.lambdas
    payload: dict[str, object] = {
        "n_max": n_max,
        "grid": {
            c.label: {
                "family": c.family,
                "params": c.params,
                **{s: results[s][c.label].summary(0.0) for s in splits},
            }
            for c in grid
        },
        "oracle": {
            s: result_block(evaluate_oracle(ctx.trajectories(s, "votes_only", n_max)), 0.0)
            for s in splits
            if s != "train"
        },
        "tuned": {
            lam_dir(lam): {
                fam: {
                    "label": c.label,
                    "params": c.params,
                    "train_J": results["train"][c.label].objective(lam),
                    **{s: result_block(results[s][c.label], lam) for s in splits if s != "train"},
                }
                for fam, c in tune(grid, results["train"], lam).items()
            }
            for lam in lams
        },
    }
    ctx.save(out, payload)
    log.info("baselines evaluated (%d configs) and tuned for %d λ", len(grid), len(lams))


def run_dp(ctx: Context) -> None:
    """E4: DP on the empirical train model, per variant and λ; saves STOP tables."""
    n_max = ctx.cfg.env.n_max
    train = ctx.pools["train"]
    R = ctx.cfg.experiment.dp_rollouts_per_problem
    for variant in ("votes_conf", "votes_only"):
        out_dir = ctx.path("dp", variant)
        todo = [
            lam
            for lam in ctx.cfg.experiment.lambdas
            if not ctx.exists(out_dir / lam_dir(lam) / "dp.json")
        ]
        if not todo:
            continue
        rng = make_rng(ctx.cfg.experiment.eval_seed + 3)
        problem = np.repeat(np.arange(train.num_problems), R)
        perms = random_prefixes(len(problem), train.pool_size, n_max, rng)
        traj = compute_trajectories(train, problem, perms, ctx.edges_for(variant))
        space = StateSpace(n_max, ctx.num_bins(variant))
        model = dp.estimate_model(traj, space)
        for lam in todo:
            sol = dp.solve(model, lam)
            path = out_dir / lam_dir(lam) / "dp.json"
            evals: dict[str, dict[str, Any]] = {
                s: result_block(evaluate(sol, ctx.trajectories(s, variant), space.num_bins), lam)
                for s in ctx.eval_splits()
            }
            payload: dict[str, Any] = {
                "variant": variant,
                "lam": lam,
                "model_value_G": dp.initial_value(model, sol),
                "model_J": dp.initial_value(model, sol) - lam,  # J counts the first sample
                "eval": evals,
            }
            ctx.save(path, payload)
            np.savez_compressed(
                path.with_suffix(".npz"),
                stop=sol.stop,
                visits=model.visits.reshape(space.shape),
                p_correct=model.p_correct.reshape(space.shape),
            )
            log.info("DP %s λ=%g: test J=%.4f", variant, lam, evals["test"]["J"])
