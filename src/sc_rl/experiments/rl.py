"""RL experiments: E1 (main), E3 (state ablation), E7 (sensitivity), E8 (SARSA)."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any, Literal

from sc_rl.agents.double_q import train_double_q
from sc_rl.agents.q_learning import Method, save_q, train
from sc_rl.config import QLearningConfig
from sc_rl.eval.evaluate import evaluate
from sc_rl.experiments.context import Context, lam_dir, result_block

log = logging.getLogger(__name__)


def run_rl(
    ctx: Context,
    exp: str,
    variant: str,
    lam: float,
    seed: int,
    *,
    method: Method | Literal["double_q"] = "q_learning",
    qcfg: QLearningConfig | None = None,
    n_max: int | None = None,
    tag: str | None = None,
) -> bool:
    """Train one agent and evaluate it greedily on test (+ transfer). Returns True if run.

    Output: ``results/{exp}/{tag or variant}/lambda={λ}/seed={s}.json`` and ``.npz`` (Q-table).
    """
    qcfg = qcfg or ctx.cfg.qlearning
    n_max = n_max or ctx.cfg.env.n_max
    out = ctx.path(exp, tag or variant, lam_dir(lam), f"seed={seed}.json")
    if ctx.exists(out):
        return False
    edges = ctx.edges_for(variant)
    nb = ctx.num_bins(variant)
    val = ctx.trajectories("val", variant, n_max) if "val" in ctx.pools else None
    t0 = time.time()
    if method == "double_q":
        res = train_double_q(
            ctx.pools["train"], lam, qcfg, n_max=n_max, conf_edges=edges, seed=seed, val_traj=val
        )
    else:
        res = train(
            ctx.pools["train"],
            lam,
            qcfg,
            n_max=n_max,
            conf_edges=edges,
            seed=seed,
            method=method,
            val_traj=val,
        )
    runtime = time.time() - t0
    evals: dict[str, dict[str, Any]] = {
        split: result_block(evaluate(res, ctx.trajectories(split, variant, n_max), nb), lam)
        for split in ctx.eval_splits()
    }
    payload: dict[str, Any] = {
        "experiment": exp,
        "variant": variant,
        "tag": tag or variant,
        "method": method,
        "lam": lam,
        "seed": seed,
        "n_max": n_max,
        "conf_edges": None if edges is None else edges.tolist(),
        "qlearning": qcfg.__dict__,
        "runtime_s": runtime,
        "train": {
            "curve_episodes": res.curve_episodes,
            "curve_return": res.curve_return,
            "val_episodes": res.val_episodes,
            "val_objective": res.val_objective,
            "val_accuracy": res.val_accuracy,
            "val_mean_n": res.val_mean_n,
            "states_visited": int((res.visits.sum(axis=1) > 0).sum()),
        },
        "eval": evals,
    }
    ctx.save(out, payload)
    save_q(str(out.with_suffix(".npz")), res, lam=lam, seed=seed)
    log.info(
        "%s/%s λ=%g seed=%d: test J=%.4f acc=%.4f n=%.2f (%.1fs)",
        exp,
        tag or variant,
        lam,
        seed,
        evals["test"]["J"],
        evals["test"]["accuracy"],
        evals["test"]["mean_n"],
        runtime,
    )
    return True


def run_main(ctx: Context) -> None:
    """E1 + E3: both state variants x all λ x all seeds."""
    for variant in ("votes_conf", "votes_only"):
        for lam in ctx.cfg.experiment.lambdas:
            for seed in ctx.cfg.experiment.seeds:
                run_rl(ctx, "main", variant, lam, seed)


def run_sarsa(ctx: Context) -> None:
    """E8: SARSA with the main state, all λ and seeds."""
    for lam in ctx.cfg.experiment.lambdas:
        for seed in ctx.cfg.experiment.seeds:
            run_rl(ctx, "sarsa", "votes_conf", lam, seed, method="sarsa")


def run_double_q(ctx: Context) -> None:
    """Double Q-learning (added after the DP-gap diagnosis of maximization bias)."""
    qcfg = replace(ctx.cfg.qlearning, episodes=ctx.cfg.experiment.double_q_episodes)
    for lam in ctx.cfg.experiment.lambdas:
        for seed in ctx.cfg.experiment.seeds:
            run_rl(ctx, "double_q", "votes_conf", lam, seed, method="double_q", qcfg=qcfg)


def run_sensitivity(ctx: Context) -> None:
    """E7: change one factor at a time (α schedule, ε decay, episodes, N_max)."""
    s = ctx.cfg.sensitivity
    base = ctx.cfg.qlearning
    runs: list[tuple[str, QLearningConfig, int | None]] = []
    if s.constant_alpha:
        runs.append(("alpha_constant", replace(base, alpha_schedule="constant"), None))
    for f in s.eps_decay_fracs:
        runs.append((f"eps_decay={f:g}", replace(base, eps_decay_frac=f), None))
    for e in s.episodes:
        every = max(1, e // 30)
        runs.append((f"episodes={e}", replace(base, episodes=e, eval_every=every), None))
    for a in s.alpha_min_values:
        runs.append((f"alpha_min={a:g}", replace(base, alpha_min=a), None))
    for n in s.n_max_values:
        runs.append((f"n_max={n}", base, n))
    for tag, qcfg, n_max in runs:
        for seed in ctx.cfg.experiment.seeds:
            run_rl(ctx, "sensitivity", "votes_conf", s.lam, seed, qcfg=qcfg, n_max=n_max, tag=tag)
