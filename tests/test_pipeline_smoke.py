"""End-to-end mini pipeline on the synthetic fixture: experiments -> results files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from sc_rl.config import Config, config_from_dict, config_to_dict
from sc_rl.experiments.context import Context
from sc_rl.experiments.reference import run_baselines, run_dp
from sc_rl.experiments.rl import run_main, run_sarsa, run_sensitivity

FIXTURES = Path(__file__).parent / "fixtures"


def small_config(cfg: Config, tmp: Path) -> Config:
    raw: dict[str, Any] = config_to_dict(cfg)
    raw["paths"].update(cache_dir=str(tmp / "cache"), results_dir=str(tmp / "results"))
    raw["env"].update(n_max=6, conf_fit_perms=5)
    raw["generation"].update(pool_size=8)
    raw["qlearning"].update(episodes=3000, log_every=500, eval_every=1000)
    raw["experiment"].update(
        lambdas=[0.01, 0.1], seeds=[0, 1], eval_permutations=4, dp_rollouts_per_problem=50
    )
    raw["baselines"].update(fixed_k=[1, 2, 4, 6], tuning_permutations=4)
    raw["sensitivity"].update(eps_decay_fracs=[0.3], episodes=[1000], n_max_values=[4])
    return config_from_dict(raw)


@pytest.fixture
def ctx(tmp_path: Path, default_config: Config) -> Context:
    cache = tmp_path / "cache"
    cache.mkdir()
    for split in ("train", "val", "test", "transfer"):
        shutil.copy(FIXTURES / "fixture.parquet", cache / f"{split}.parquet")
        shutil.copy(FIXTURES / "fixture_meta.json", cache / f"{split}_meta.json")
    return Context.build(small_config(default_config, tmp_path))


def test_full_pipeline_writes_expected_files(ctx: Context) -> None:
    run_baselines(ctx)
    run_main(ctx)
    run_dp(ctx)
    run_sarsa(ctx)
    run_sensitivity(ctx)
    run_baselines(ctx, n_max=4)
    res = ctx.results_dir
    for variant in ("votes_conf", "votes_only"):
        for lam in ("0.01", "0.1"):
            for seed in (0, 1):
                j = res / "main" / variant / f"lambda={lam}" / f"seed={seed}.json"
                assert j.exists() and j.with_suffix(".npz").exists()
            assert (res / "dp" / variant / f"lambda={lam}" / "dp.json").exists()
    payload = json.loads((res / "main" / "votes_conf" / "lambda=0.01" / "seed=0.json").read_text())
    assert set(payload["eval"]) == {"test", "transfer"}
    assert len(payload["eval"]["test"]["per_problem_accuracy"]) == 10
    assert payload["train"]["val_episodes"] == [1000, 2000, 3000]
    assert "git_commit" in payload["provenance"] and payload["config"]["env"]["n_max"] == 6
    base = json.loads((res / "baselines" / "n_max=6.json").read_text())
    assert set(base["tuned"]["lambda=0.01"]) == {"fixed_k", "ratio", "asc", "esc", "random"}
    assert (res / "baselines" / "n_max=4.json").exists()
    sens = {p.name for p in (res / "sensitivity").iterdir()}
    assert sens == {"alpha_constant", "eps_decay=0.3", "episodes=1000", "n_max=4"}
    assert len(list((res / "sarsa").rglob("seed=*.json"))) == 4


def test_idempotent_and_force(ctx: Context) -> None:
    run_baselines(ctx)
    path = ctx.results_dir / "baselines" / "n_max=6.json"
    mtime = path.stat().st_mtime_ns
    run_baselines(ctx)  # skipped: exists
    assert path.stat().st_mtime_ns == mtime
    ctx.force = True
    run_baselines(ctx)
    assert path.stat().st_mtime_ns != mtime


def test_rl_results_deterministic(ctx: Context, tmp_path: Path) -> None:
    from sc_rl.experiments.rl import run_rl

    run_rl(ctx, "main", "votes_conf", 0.01, 0)
    a = json.loads((ctx.results_dir / "main/votes_conf/lambda=0.01/seed=0.json").read_text())
    ctx.force = True
    run_rl(ctx, "main", "votes_conf", 0.01, 0)
    b = json.loads((ctx.results_dir / "main/votes_conf/lambda=0.01/seed=0.json").read_text())
    assert a["eval"] == b["eval"] and a["train"] == b["train"]
