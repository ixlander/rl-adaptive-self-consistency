from __future__ import annotations

import numpy as np
import pytest

from sc_rl.eval.stats import mean_std, paired_bootstrap
from sc_rl.utils.seeding import make_rng


def test_mean_std() -> None:
    m = mean_std([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m.mean == 3.0
    assert m.std == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))
    assert m.ci95 == pytest.approx(2.776445 * m.std / np.sqrt(5), rel=1e-5)
    assert mean_std([2.0]).std == 0.0
    with pytest.raises(ValueError):
        mean_std([])


def test_paired_bootstrap_detects_known_difference() -> None:
    rng = make_rng(0)
    d = 0.05 + 0.1 * rng.standard_normal(2000)
    ci = paired_bootstrap(d, 2000, make_rng(1))
    assert ci.lo < 0.05 < ci.hi
    assert ci.lo > 0 and ci.p_le_zero == 0.0


def test_paired_bootstrap_null() -> None:
    d = make_rng(2).standard_normal(500)
    d -= d.mean()
    ci = paired_bootstrap(d, 2000, make_rng(3))
    assert ci.lo < 0 < ci.hi


def test_paired_bootstrap_deterministic_and_validates() -> None:
    d = np.arange(10.0)
    assert paired_bootstrap(d, 100, make_rng(4)) == paired_bootstrap(d, 100, make_rng(4))
    with pytest.raises(ValueError):
        paired_bootstrap(np.array([]), 10, make_rng(0))


def test_pool_stats_on_fixture(pool) -> None:  # type: ignore[no-untyped-def]
    from sc_rl.eval.data_stats import majority_curve, pool_stats, sanity_checks

    s = pool_stats(pool, num_perms=10, seed=0)
    assert s["num_problems"] == 10 and len(s["majority_at_k"]) == 8
    assert s["majority_at_k"]["1"] == pytest.approx(s["pass_at_1"], abs=0.1)
    assert 0 <= s["frac_none_correct"] <= 1 and s["pass_at_k_pool"] >= s["pass_at_1"]
    assert sum(s["per_problem_frac_correct_hist"]["counts"]) == 10
    assert set(sanity_checks(s)) == {
        "valid_rate>=0.95",
        "majority@16>pass@1",
        "majority_curve_increasing_on_average",
    }
    assert np.array_equal(majority_curve(pool, 3, 1), majority_curve(pool, 3, 1))
