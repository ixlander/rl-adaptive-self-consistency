"""Demo logic on the fixture + smoke-test results (no Streamlit needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sc_rl.data.pool import pool_from_frame
from sc_rl.data.problems import Problem
from sc_rl.experiments.context import Context
from sc_rl.experiments.reference import run_baselines
from sc_rl.experiments.rl import run_rl
from test_pipeline_smoke import ctx  # noqa: F401  (pytest fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from core import DemoData, build_episode, sample_view, state_at, vote_counts

FIXTURES = Path(__file__).parent / "fixtures"


def test_demo_episode(ctx: Context) -> None:  # noqa: F811
    run_baselines(ctx)
    run_rl(ctx, "main", "votes_conf", 0.01, 0)
    frame = pd.read_parquet(FIXTURES / "fixture.parquet")
    pool = pool_from_frame(frame)
    problems = {
        pid: Problem(pid, f"question {pid}", "gold", 1, "Algebra", "math")
        for pid in pool.problem_ids
    }
    data = DemoData(
        pool=pool,
        frame=frame.set_index(["problem_id", "sample_idx"]).sort_index(),
        problems=problems,
        texts={(pool.problem_ids[0], 0): "reasoning ... \\boxed{gold}"},
        conf_edges=ctx.conf_edges,
        n_max=ctx.cfg.env.n_max,
        eval_perms=ctx.cfg.experiment.eval_permutations,
        eval_seed=ctx.cfg.experiment.eval_seed,
        results_dir=ctx.results_dir,
    )
    assert data.lambdas() == [0.01] and data.seeds(0.01) == [0]
    ep = build_episode(data, 0, 1, 0.01, 0, fixed_k=4)
    assert set(ep.stop) == {"agent", "fixed_k=4", "asc"}
    assert ep.n_stop("fixed_k=4") == 4
    assert ep.q.shape == (ctx.cfg.env.n_max, 2)
    # The agent's stop step in the demo equals the evaluator's on the same permutation.
    from sc_rl.eval.evaluate import evaluate
    from sc_rl.eval.results_io import load_rl_runs

    run = load_rl_runs(ctx.results_dir, "main")[0]
    with np.load(run.q_path) as z:
        q = z["q"]
    assert np.array_equal(q, data.q_table(0.01, 0))
    traj = ctx.trajectories("test", "votes_conf")
    table = (q[:, 0] >= q[:, 1]).reshape(ep.space.shape)
    table[-1] = True

    class T:
        def stop_table(self, n_max: int, num_bins: int) -> np.ndarray:
            return table

    res = evaluate(T(), traj, ep.space.num_bins)
    assert res.n_stop[1] == ep.n_stop("agent")  # episode row 1 = problem 0, permutation 1
    t = max(ep.stop.values())
    samples = sample_view(data, ep, t)
    assert len(samples) == t + 1 and samples[0]["n"] == 1
    assert sum(vote_counts(samples).values()) == sum(s["key"] is not None for s in samples)
    assert state_at(ep, t)["n"] == t + 1
