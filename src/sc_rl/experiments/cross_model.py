"""Bonus E10 — cross-model transfer: Qwen2.5-trained stopping policies on a second LLM.

Nothing is re-trained or re-tuned: Q-tables (main + Double Q), DP STOP tables, the baselines'
train-tuned hyperparameters and the confidence-bin edges all come from the Qwen2.5-1.5B train
split. Only the sample pool changes (MATH-500 answered by the second model). Evaluation uses the
same fixed permutations as the main experiments.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from sc_rl.agents.q_learning import StopTable, greedy_stop_table, load_q
from sc_rl.data.pool import Pool
from sc_rl.eval.evaluate import EvalResult, eval_trajectories, evaluate, evaluate_oracle
from sc_rl.eval.results_io import lam_key, load_baselines, load_dp, load_rl_runs
from sc_rl.eval.tuning import baseline_grid
from sc_rl.experiments.context import Context, result_block

log = logging.getLogger(__name__)


def _rl_blocks(
    ctx: Context, pool2: Pool, exp: str, variant: str, traj: Any, nb: int
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for run in load_rl_runs(ctx.results_dir, exp):
        if run.tag != variant:
            continue
        q, space = load_q(str(run.q_path))
        res = evaluate(StopTable(greedy_stop_table(q, space)), traj, nb)
        out.setdefault(lam_key(run.lam), []).append(
            {"seed": run.seed, **result_block(res, run.lam)}
        )
    return out


def run_cross_model(ctx: Context, pool2: Pool, tag: str, model: str) -> dict[str, Any]:
    """Evaluate every Qwen2.5-trained policy on ``pool2``; returns the result payload."""
    cfg = ctx.cfg
    n_max, R, seed = cfg.env.n_max, cfg.experiment.eval_permutations, cfg.experiment.eval_seed
    traj = {
        v: eval_trajectories(pool2, R, n_max, seed, ctx.edges_for(v))
        for v in ("votes_conf", "votes_only")
    }
    payload: dict[str, Any] = {"tag": tag, "model": model, "num_problems": pool2.num_problems}

    payload["q_learning"] = {
        v: _rl_blocks(ctx, pool2, "main", v, traj[v], ctx.num_bins(v))
        for v in ("votes_conf", "votes_only")
    }
    payload["double_q"] = _rl_blocks(ctx, pool2, "double_q", "votes_conf", traj["votes_conf"], 3)

    dp: dict[str, Any] = {}
    for (variant, lam), d in load_dp(ctx.results_dir).items():
        with np.load(d["_npz"]) as z:
            stop = z["stop"]
        res = evaluate(StopTable(stop), traj[variant], stop.shape[-1])
        dp.setdefault(variant, {})[lam_key(lam)] = result_block(res, lam)
    payload["dp"] = dp

    base = load_baselines(ctx.results_dir, n_max)
    grid = {c.label: c for c in baseline_grid(cfg.baselines) if c.params.get("k", 0) <= n_max}
    results: dict[str, EvalResult] = {
        label: evaluate(c.make(), traj["votes_only"], 1) for label, c in grid.items()
    }
    payload["grid"] = {
        label: {"family": c.family, "params": c.params, "test": results[label].summary(0.0)}
        for label, c in grid.items()
    }
    payload["tuned"] = {
        lk: {
            fam: {
                "label": t["label"],
                "params": t["params"],
                "train_J": t["train_J"],
                "test": result_block(results[t["label"]], float(lk.split("=")[1])),
            }
            for fam, t in tuned.items()
        }
        for lk, tuned in base["tuned"].items()
    }
    payload["oracle"] = {"test": result_block(evaluate_oracle(traj["votes_only"]), 0.0)}
    out = ctx.path("cross_model", tag, "results.json")
    ctx.save(out, payload)
    log.info("cross-model results for %s written to %s", tag, out)
    return payload


def cross_model_path(results_dir: Path, tag: str) -> Path:
    return results_dir / "cross_model" / tag / "results.json"
