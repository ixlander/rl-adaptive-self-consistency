"""Bonus E10: cross-model evaluation runs on the fixture and re-uses Qwen-trained artifacts."""

from __future__ import annotations

from sc_rl.data.pool import Pool
from sc_rl.experiments.context import Context
from sc_rl.experiments.cross_model import cross_model_path, run_cross_model
from sc_rl.experiments.reference import run_baselines, run_dp
from sc_rl.experiments.rl import run_double_q, run_main
from test_pipeline_smoke import ctx  # noqa: F401  (pytest fixture)


def test_cross_model_payload(ctx: Context, pool: Pool) -> None:  # noqa: F811
    run_baselines(ctx)
    run_main(ctx)
    run_dp(ctx)
    run_double_q(ctx)
    payload = run_cross_model(ctx, pool, "fixture_model", "fixture/model")
    assert cross_model_path(ctx.results_dir, "fixture_model").exists()
    assert set(payload["q_learning"]) == {"votes_conf", "votes_only"}
    assert len(payload["q_learning"]["votes_conf"]["lambda=0.01"]) == 2  # two seeds
    assert len(payload["double_q"]["lambda=0.1"]) == 2
    assert set(payload["dp"]) == {"votes_conf", "votes_only"}
    tuned = payload["tuned"]["lambda=0.01"]
    assert {"fixed_k", "ratio", "asc", "esc"} <= set(tuned)
    assert 0.0 <= payload["oracle"]["test"]["accuracy"] <= 1.0
    # Same pool as the main test -> identical numbers to the in-distribution evaluation.
    blk = payload["q_learning"]["votes_conf"]["lambda=0.01"][0]
    assert len(blk["per_problem_accuracy"]) == pool.num_problems
    # T3 table and F9 figure from the payload.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_cross_model import table
    from sc_rl.viz import figures, style

    df = table(payload, 200, 0)
    assert {"Q-learning (votes+conf)", "Double Q-learning"} <= set(df["method"])
    style.apply()
    figures.fig_pareto_payload(payload, ctx.results_dir / "figs", "F9", "test")
    assert (ctx.results_dir / "figs" / "F9.png").exists()
