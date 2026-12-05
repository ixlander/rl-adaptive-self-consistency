"""Tables T1 (main), T2 (paired bootstrap) and supporting tables, from ``results/`` only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_rl.eval.results_io import (
    RLRun,
    group_runs,
    lam_key,
    load_baselines,
    load_dp,
    load_rl_runs,
)
from sc_rl.eval.stats import mean_std, paired_bootstrap
from sc_rl.eval.tuning import TUNED_FAMILIES
from sc_rl.utils.seeding import make_rng

FAMILY_NAMES = {
    "fixed_k": "Fixed-k SC",
    "ratio": "Ratio threshold",
    "asc": "Adaptive-Consistency (Beta)",
    "esc": "ESC",
    "random": "Random stop",
}
VARIANT_NAMES = {
    "votes_conf": "Q-learning (votes+conf)",
    "votes_only": "Q-learning (votes only)",
    "double_q": "Double Q-learning (votes+conf)",
}
#: State variant behind each RL tag (Double Q uses the votes+conf state).
TAG_VARIANT = {"votes_conf": "votes_conf", "votes_only": "votes_only", "double_q": "votes_conf"}


def rl_groups(results_dir: Path) -> dict[tuple[str, float], list[RLRun]]:
    """Main Q-learning runs plus Double Q-learning runs (tagged ``double_q``)."""
    runs = load_rl_runs(results_dir, "main")
    runs += [replace(r, tag="double_q") for r in load_rl_runs(results_dir, "double_q")]
    return group_runs(runs)


def _fmt(ms: tuple[float, float] | float, digits: int = 3) -> str:
    if isinstance(ms, tuple):
        return f"{ms[0]:.{digits}f} ± {ms[1]:.{digits}f}"
    return f"{ms:.{digits}f}"


def rl_summary(runs: list[RLRun], split: str) -> dict[str, tuple[float, float]]:
    out = {}
    for key in ("accuracy", "mean_n", "J"):
        ms = mean_std([r.metric(split, key) for r in runs])
        out[key] = (ms.mean, ms.std)
    return out


def main_table(results_dir: Path, split: str = "test", n_max: int = 16) -> pd.DataFrame:
    """T1: method x λ -> accuracy, n̄, J (RL: mean ± std over seeds; others deterministic)."""
    base = load_baselines(results_dir, n_max)
    grouped = rl_groups(results_dir)
    dp = load_dp(results_dir)
    lams = sorted({lam for _, lam in grouped})
    rows: list[dict[str, Any]] = []
    for lam in lams:
        for variant, name in VARIANT_NAMES.items():
            if (variant, lam) in grouped:
                s = rl_summary(grouped[(variant, lam)], split)
                rows.append(
                    {"lambda": lam, "method": name, **s, "seeds": len(grouped[(variant, lam)])}
                )
        if ("votes_conf", lam) in dp:
            e = dp[("votes_conf", lam)]["eval"][split]
            rows.append(_row(lam, "DP-optimal (votes+conf, reference)", e))
        for fam in (*TUNED_FAMILIES, "random"):
            t = base["tuned"][lam_key(lam)].get(fam)
            if t is not None:
                rows.append(_row(lam, f"{FAMILY_NAMES[fam]} [{_params(t['params'])}]", t[split]))
        o = base["oracle"][split]
        rows.append(
            {
                "lambda": lam,
                "method": "Oracle (upper bound)",
                "accuracy": o["accuracy"],
                "mean_n": o["mean_n"],
                "J": o["accuracy"] - lam * o["mean_n"],
                "seeds": 0,
            }
        )
    return pd.DataFrame(rows)


def _row(lam: float, name: str, e: dict[str, Any]) -> dict[str, Any]:
    return {
        "lambda": lam,
        "method": name,
        "accuracy": e["accuracy"],
        "mean_n": e["mean_n"],
        "J": e["J"],
        "seeds": 0,
    }


def _params(p: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items())


def main_table_markdown(df: pd.DataFrame) -> str:
    """Markdown rendering with the best deployable J per λ in bold (oracle/DP excluded)."""
    lines = ["| λ | Method | Accuracy | n̄ | J |", "|---|---|---|---|---|"]
    for lam, g in df.groupby("lambda", sort=True):
        deploy = g[~g["method"].str.startswith(("Oracle", "DP"))]
        best = max(_mean(v) for v in deploy["J"])
        for _, r in g.iterrows():
            j = _fmt(r["J"])
            if not r["method"].startswith(("Oracle", "DP")) and abs(_mean(r["J"]) - best) < 1e-12:
                j = f"**{j}**"
            acc, n = _fmt(r["accuracy"]), _fmt(r["mean_n"], 2)
            lines.append(f"| {lam:g} | {r['method']} | {acc} | {n} | {j} |")
    return "\n".join(lines) + "\n"


def _mean(v: Any) -> float:
    return float(v[0]) if isinstance(v, tuple) else float(v)


def main_table_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("accuracy", "mean_n", "J"):
        out[f"{col}_mean"] = [_mean(v) for v in out[col]]
        out[f"{col}_std"] = [float(v[1]) if isinstance(v, tuple) else 0.0 for v in out[col]]
        out = out.drop(columns=col)
    return out.round(6)


def bootstrap_table(
    results_dir: Path,
    split: str,
    resamples: int,
    seed: int,
    variant: str = "votes_conf",
    n_max: int = 16,
) -> pd.DataFrame:
    """T2: ΔJ = J_RL − J_best-baseline per problem (RL averaged over seeds), 95% CI.

    The best baseline per λ is the tuned family with the highest **train** J (no test peeking).
    """
    base = load_baselines(results_dir, n_max)
    grouped = rl_groups(results_dir)
    rows = []
    for (tag, lam), runs in grouped.items():
        if tag != variant:
            continue
        tuned = base["tuned"][lam_key(lam)]
        fam = max(TUNED_FAMILIES, key=lambda f: tuned[f]["train_J"])
        b = tuned[fam][split]
        j_base = np.asarray(b["per_problem_accuracy"]) - lam * np.asarray(b["per_problem_mean_n"])
        j_rl = np.mean([acc - lam * n for acc, n in (r.per_problem(split) for r in runs)], axis=0)
        ci = paired_bootstrap(j_rl - j_base, resamples, make_rng(seed))
        rows.append(
            {
                "method": VARIANT_NAMES[variant],
                "lambda": lam,
                "baseline": f"{FAMILY_NAMES[fam]} [{_params(tuned[fam]['params'])}]",
                "J_rl": float(j_rl.mean()),
                "J_baseline": float(j_base.mean()),
                "delta_J": ci.mean,
                "ci_lo": ci.lo,
                "ci_hi": ci.hi,
                "p_le_0": ci.p_le_zero,
            }
        )
    return pd.DataFrame(rows)


def dp_gap_table(results_dir: Path, split: str = "test") -> pd.DataFrame:
    """E4: J of Q-learning vs DP and fraction of frequently visited states with equal action."""
    dp = load_dp(results_dir)
    grouped = rl_groups(results_dir)
    rows = []
    for (tag, lam), runs in grouped.items():
        variant = TAG_VARIANT[tag]
        if (variant, lam) not in dp:
            continue
        d = dp[(variant, lam)]
        with np.load(d["_npz"]) as z:
            stop_dp, visits = z["stop"], z["visits"]
        frequent = visits >= 100
        agree = []
        for r in runs:
            with np.load(r.q_path) as z:
                q = z["q"]
            stop_q = (q[:, 0] >= q[:, 1]).reshape(stop_dp.shape)
            stop_q[-1] = True
            # Weight agreement by how often the state is visited.
            agree.append(
                float((visits * (stop_q == stop_dp))[frequent].sum() / visits[frequent].sum())
            )
        jq = mean_std([r.metric(split, "J") for r in runs])
        rows.append(
            {
                "method": tag,
                "lambda": lam,
                "J_q_mean": jq.mean,
                "J_q_std": jq.std,
                "J_dp": d["eval"][split]["J"],
                "gap": d["eval"][split]["J"] - jq.mean,
                "policy_agreement_visit_weighted": float(np.mean(agree)),
            }
        )
    return pd.DataFrame(rows)


def compare_exps_table(
    results_dir: Path, exps: dict[str, str], split: str = "test"
) -> pd.DataFrame:
    """Mean ± std of J/accuracy/n̄ for several experiment groups (SARSA, sensitivity)."""
    rows = []
    for exp, label in exps.items():
        for (tag, lam), runs in group_runs(load_rl_runs(results_dir, exp)).items():
            if exp == "main" and tag != "votes_conf":
                continue
            s = rl_summary(runs, split)
            rows.append(
                {
                    "group": label if exp != "sensitivity" else tag,
                    "lambda": lam,
                    **{f"{k}_mean": v[0] for k, v in s.items()},
                    **{f"{k}_std": v[1] for k, v in s.items()},
                    "seeds": len(runs),
                }
            )
    return pd.DataFrame(rows)
