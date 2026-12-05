"""Build figures (``figures/``) and tables (``tables/``) from ``results/`` only.

python scripts/make_figures.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from sc_rl.config import load_config
from sc_rl.eval.results_io import (
    group_runs,
    lam_key,
    load_baselines,
    load_dp,
    load_json,
    load_rl_runs,
)
from sc_rl.eval.tables import (
    bootstrap_table,
    compare_exps_table,
    dp_gap_table,
    main_table,
    main_table_csv,
    main_table_markdown,
)
from sc_rl.viz import figures as viz
from sc_rl.viz import style

log = logging.getLogger("figures")


def build(results: Path, figs: Path, tables: Path, cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    style.apply()
    tables.mkdir(parents=True, exist_ok=True)
    main = load_rl_runs(results, "main")
    double = [replace(r, tag="double_q") for r in load_rl_runs(results, "double_q")]
    lams = sorted({r.lam for r in main})
    splits = ["test"] + (["transfer"] if main and "transfer" in main[0].payload["eval"] else [])

    # ---------------------------------------------------------------- tables
    for split in splits:
        df = main_table(results, split, cfg.env.n_max)
        suffix = "" if split == "test" else f"_{split}"
        main_table_csv(df).to_csv(
            tables / f"main_table{suffix}.csv", index=False, lineterminator="\n"
        )
        (tables / f"main_table{suffix}.md").write_text(
            main_table_markdown(df), encoding="utf-8", newline="\n"
        )
        bt = pd.concat(
            [
                bootstrap_table(
                    results,
                    split,
                    cfg.experiment.bootstrap_resamples,
                    cfg.experiment.bootstrap_seed,
                    variant=v,
                    n_max=cfg.env.n_max,
                )
                for v in ("votes_conf", "double_q")
            ],
            ignore_index=True,
        )
        bt.round(6).to_csv(tables / f"bootstrap{suffix}.csv", index=False, lineterminator="\n")
        (tables / f"bootstrap{suffix}.md").write_text(
            bt.round(4).to_markdown(index=False) + "\n", encoding="utf-8", newline="\n"
        )
    gap = dp_gap_table(results)
    gap.round(6).to_csv(tables / "dp_gap.csv", index=False, lineterminator="\n")
    (tables / "dp_gap.md").write_text(
        gap.round(4).to_markdown(index=False) + "\n", encoding="utf-8", newline="\n"
    )
    if (results / "sarsa").exists():
        sq = compare_exps_table(results, {"main": "Q-learning", "sarsa": "SARSA"})
        sq.round(6).to_csv(tables / "sarsa_vs_q.csv", index=False, lineterminator="\n")
        (tables / "sarsa_vs_q.md").write_text(
            sq.round(4).to_markdown(index=False) + "\n", encoding="utf-8", newline="\n"
        )

    # ---------------------------------------------------------------- figures
    viz.fig_pareto(
        results,
        main + double,
        "test",
        figs,
        "F1_pareto_test",
        "MATH-500: accuracy vs. compute",
        cfg.env.n_max,
    )
    if "transfer" in splits:
        viz.fig_pareto(
            results,
            main + double,
            "transfer",
            figs,
            "F6_pareto_transfer",
            "Transfer to GSM8K (policy trained on MATH, no re-training)",
            cfg.env.n_max,
        )
    pick = [lams[0], lams[len(lams) // 2], lams[-1]] if len(lams) >= 3 else lams
    viz.fig_learning_curves(main, pick, figs)
    viz.fig_ablation(main, "test", figs)

    grouped = group_runs(main)
    dp = load_dp(results)
    mid = lams[len(lams) // 2]
    q_stops = []
    for r in grouped.get(("votes_conf", mid), []):
        with np.load(r.q_path) as z:
            q, shape = z["q"], (int(z["n_max"]) + 1,) * 3 + (int(z["num_bins"]),)
        s = (q[:, 0] >= q[:, 1]).reshape(shape)
        s[-1] = True
        q_stops.append(s)
    dp_stop = None
    if ("votes_conf", mid) in dp:
        with np.load(dp[("votes_conf", mid)]["_npz"]) as z:
            dp_stop = z["stop"]
    if q_stops:
        n_max = q_stops[0].shape[0] - 1
        ns = tuple(n for n in (2, 4, 8, 12) if n < n_max) or (1,)
        for b in range(q_stops[0].shape[-1]):
            viz.fig_policy(q_stops, dp_stop, mid, b, ns, figs, f"F3_policy_b{b}")

    meta = load_json(results / "problems_meta.json")
    base = load_baselines(results, cfg.env.n_max)
    levels = np.asarray(meta["test"]["levels"])
    series = {}
    rs = grouped.get(("votes_conf", mid), [])
    if rs:
        acc = np.mean([r.per_problem("test")[0] for r in rs], axis=0)
        n = np.mean([r.per_problem("test")[1] for r in rs], axis=0)
        series["rl"] = (acc, n)
    dq = [r for r in double if r.lam == mid]
    if dq:
        acc = np.mean([r.per_problem("test")[0] for r in dq], axis=0)
        n = np.mean([r.per_problem("test")[1] for r in dq], axis=0)
        series["double_q"] = (acc, n)
    for fam in ("fixed_k", "asc", "esc"):
        t = base["tuned"][lam_key(mid)][fam]["test"]
        series[fam] = (np.asarray(t["per_problem_accuracy"]), np.asarray(t["per_problem_mean_n"]))
    viz.fig_per_level(levels, series, figs, mid)
    viz.fig_data_stats(load_json(results / "data_stats.json"), figs)

    sens = load_rl_runs(results, "sensitivity")
    if sens:
        s_lam = cfg.sensitivity.lam
        rows = []
        default = grouped.get(("votes_conf", s_lam), [])
        if default:
            j = [r.metric("test", "J") for r in default]
            rows.append(
                {
                    "group": "default",
                    "lambda": s_lam,
                    "J_mean": float(np.mean(j)),
                    "J_std": float(np.std(j, ddof=1)),
                }
            )
        for (tag, lam), runs in group_runs(sens).items():
            j = [r.metric("test", "J") for r in runs]
            rows.append(
                {
                    "group": tag,
                    "lambda": lam,
                    "J_mean": float(np.mean(j)),
                    "J_std": float(np.std(j, ddof=1)) if len(j) > 1 else 0.0,
                }
            )
        viz.fig_sensitivity(rows, figs)
        pd.DataFrame(rows).round(6).to_csv(
            tables / "sensitivity.csv", index=False, lineterminator="\n"
        )
        (tables / "sensitivity.md").write_text(
            pd.DataFrame(rows).round(4).to_markdown(index=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    log.info("figures -> %s, tables -> %s", figs, tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results", default=None)
    parser.add_argument("--figures", default=None)
    parser.add_argument("--tables", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    build(
        Path(args.results or cfg.paths.results_dir),
        Path(args.figures or cfg.paths.figures_dir),
        Path(args.tables or cfg.paths.tables_dir),
        args.config,
    )


if __name__ == "__main__":
    main()
