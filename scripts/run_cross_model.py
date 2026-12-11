"""Bonus E10: apply Qwen2.5-trained stopping policies to a second LLM's MATH-500 samples.

    python scripts/run_cross_model.py --tag phi4mini --model microsoft/Phi-4-mini-instruct \
        --cache-dir data/cache/model2

Writes results/cross_model/<tag>/results.json, tables/cross_model_<tag>.{csv,md} (T3) and
figures/F9_cross_model_<tag>.{png,pdf}. Nothing is re-trained or re-tuned.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_rl.config import load_config
from sc_rl.data.pool import load_pool
from sc_rl.eval.results_io import load_json
from sc_rl.eval.stats import mean_std, paired_bootstrap
from sc_rl.eval.tables import FAMILY_NAMES
from sc_rl.eval.tuning import TUNED_FAMILIES
from sc_rl.experiments.context import Context
from sc_rl.experiments.cross_model import cross_model_path, run_cross_model
from sc_rl.utils.seeding import make_rng
from sc_rl.viz import figures as viz
from sc_rl.viz import style

log = logging.getLogger("cross_model")


def _ms(blocks: list[dict[str, Any]], key: str) -> str:
    m = mean_std([b[key] for b in blocks])
    return f"{m.mean:.3f} ± {m.std:.3f}"


def table(payload: dict[str, Any], resamples: int, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for lk in sorted(payload["tuned"], key=lambda k: float(k.split("=")[1])):
        lam = float(lk.split("=")[1])
        tuned = payload["tuned"][lk]
        best = max(TUNED_FAMILIES, key=lambda f: tuned[f]["train_J"])
        b = tuned[best]["test"]
        j_base = np.asarray(b["per_problem_accuracy"]) - lam * np.asarray(b["per_problem_mean_n"])
        for name, blocks in (
            ("Q-learning (votes+conf)", payload["q_learning"]["votes_conf"].get(lk, [])),
            ("Q-learning (votes only)", payload["q_learning"]["votes_only"].get(lk, [])),
            ("Double Q-learning", payload["double_q"].get(lk, [])),
        ):
            if not blocks:
                continue
            j_rl = np.mean(
                [
                    np.asarray(x["per_problem_accuracy"])
                    - lam * np.asarray(x["per_problem_mean_n"])
                    for x in blocks
                ],
                axis=0,
            )
            ci = paired_bootstrap(j_rl - j_base, resamples, make_rng(seed))
            rows.append(
                {
                    "lambda": lam,
                    "method": name,
                    "accuracy": _ms(blocks, "accuracy"),
                    "mean_n": _ms(blocks, "mean_n"),
                    "J": _ms(blocks, "J"),
                    "delta_J_vs_best_baseline": f"{ci.mean:+.4f} [{ci.lo:+.4f}, {ci.hi:+.4f}]",
                }
            )
        d = payload["dp"]["votes_conf"][lk]
        rows.append(
            {
                "lambda": lam,
                "method": "DP-optimal (from Qwen train)",
                "accuracy": f"{d['accuracy']:.3f}",
                "mean_n": f"{d['mean_n']:.2f}",
                "J": f"{d['J']:.3f}",
                "delta_J_vs_best_baseline": "",
            }
        )
        for fam in TUNED_FAMILIES:
            t = tuned[fam]["test"]
            mark = " (best on Qwen train)" if fam == best else ""
            rows.append(
                {
                    "lambda": lam,
                    "method": f"{FAMILY_NAMES[fam]} [{tuned[fam]['label']}]{mark}",
                    "accuracy": f"{t['accuracy']:.3f}",
                    "mean_n": f"{t['mean_n']:.2f}",
                    "J": f"{t['J']:.3f}",
                    "delta_J_vs_best_baseline": "",
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", default="data/cache/model2")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_config(args.config)
    ctx = Context.build(cfg, splits=("train",), force=args.force)
    path = cross_model_path(ctx.results_dir, args.tag)
    if path.exists() and not args.force:
        payload = load_json(path)
    else:
        payload = run_cross_model(ctx, load_pool(args.cache_dir, "test"), args.tag, args.model)
    df = table(payload, cfg.experiment.bootstrap_resamples, cfg.experiment.bootstrap_seed)
    tables = Path(cfg.paths.tables_dir)
    df.to_csv(tables / f"cross_model_{args.tag}.csv", index=False, lineterminator="\n")
    (tables / f"cross_model_{args.tag}.md").write_text(
        df.to_markdown(index=False) + "\n", encoding="utf-8", newline="\n"
    )
    style.apply()
    viz.fig_pareto_payload(
        payload,
        Path(cfg.paths.figures_dir),
        f"F9_cross_model_{args.tag}",
        f"Cross-model transfer: Qwen2.5-trained policies on {args.model}",
    )
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
