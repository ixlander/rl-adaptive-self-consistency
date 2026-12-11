"""Figures F1–F7 (CLAUDE.md §7.3). Inputs: parsed ``results/`` only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from sc_rl.eval.results_io import RLRun, group_runs, lam_key, load_baselines, load_dp
from sc_rl.viz.style import NEUTRAL, PALETTE, TEXT_2, save, style


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Upper-left frontier of (mean_n, accuracy): no other point has fewer samples and
    higher accuracy."""
    front: list[tuple[float, float]] = []
    for n, a in sorted(points, key=lambda p: (p[0], -p[1])):
        if not front or a > front[-1][1] + 1e-12:
            front.append((n, a))
    return front


def fig_pareto(
    results_dir: Path,
    runs: list[RLRun],
    split: str,
    out: Path,
    name: str,
    title: str,
    n_max: int = 16,
) -> None:
    """F1 / F6: accuracy vs mean samples — RL per λ (error bars = std over seeds), baseline
    fronts over their full grids, DP per λ and the oracle."""
    base = load_baselines(results_dir, n_max)
    dp = load_dp(results_dir)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for fam in ("fixed_k", "ratio", "asc", "esc"):
        pts = [
            (v[split]["mean_n"], v[split]["accuracy"])
            for v in base["grid"].values()
            if v["family"] == fam
        ]
        front = pareto_front(pts)
        ax.plot(*zip(*front, strict=True), markersize=4, linewidth=1.5, alpha=0.9, **style(fam))
    grouped = group_runs(runs)
    for tag, key in (("votes_conf", "rl"), ("votes_only", "rl_votes"), ("double_q", "double_q")):
        lams = sorted(lam for t, lam in grouped if t == tag)
        if not lams:
            continue
        acc = np.array([[r.metric(split, "accuracy") for r in grouped[(tag, lam)]] for lam in lams])
        n = np.array([[r.metric(split, "mean_n") for r in grouped[(tag, lam)]] for lam in lams])
        st = style(key)
        ax.errorbar(
            n.mean(1),
            acc.mean(1),
            xerr=n.std(1, ddof=1),
            yerr=acc.std(1, ddof=1),
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=2 if key in ("rl", "double_q") else 1.2,
            capsize=2,
            label=st["label"],
            zorder=5,
        )
        if key == "rl":
            for lam, x, y in zip(lams, n.mean(1), acc.mean(1), strict=True):
                ax.annotate(
                    f"λ={lam:g}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, -11),
                    fontsize=8,
                    color=TEXT_2,
                )
    dpts = sorted(
        (d["eval"][split]["mean_n"], d["eval"][split]["accuracy"])
        for (v, _), d in dp.items()
        if v == "votes_conf" and split in d["eval"]
    )
    if dpts:
        ax.plot(*zip(*dpts, strict=True), markersize=7, zorder=6, **style("dp"))
    o = base["oracle"][split]
    ax.plot([o["mean_n"]], [o["accuracy"]], markersize=11, **style("oracle"))
    ax.set_xlabel("Mean samples per question at stop, n̄")
    ax.set_ylabel("Accuracy (majority answer at stop)")
    ax.set_title(title)
    ax.set_xlim(left=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out, name)


def fig_learning_curves(runs: list[RLRun], lams: list[float], out: Path) -> None:
    """F2: training return (moving block mean) and greedy val objective, mean ± std band."""
    grouped = group_runs(runs)
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for lam, color in zip(lams, colors, strict=False):
        rs = grouped.get(("votes_conf", lam), [])
        if not rs:
            continue
        for ax, xk, yk in (
            (axes[0], "curve_episodes", "curve_return"),
            (axes[1], "val_episodes", "val_objective"),
        ):
            x = np.asarray(rs[0].payload["train"][xk])
            y = np.asarray([r.payload["train"][yk] for r in rs])
            m, s = y.mean(0), y.std(0, ddof=1) if len(rs) > 1 else np.zeros(y.shape[1])
            ax.plot(x, m, color=color, linewidth=1.5, label=f"λ = {lam:g}")
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, linewidth=0)
    axes[0].set_title("Training return (ε-greedy behaviour)")
    axes[0].set_ylabel("Mean return per episode, G")
    axes[1].set_title("Greedy policy on val split")
    axes[1].set_ylabel("Objective J = Acc − λ·n̄")
    for ax in axes:
        ax.set_xlabel("Training episodes")
    axes[1].legend(title=f"band: ± std over {len(rs)} seeds", loc="lower right")
    save(fig, out, "F2_learning_curves")


def _policy_grid(stop: np.ndarray, n: int, b: int) -> np.ndarray:
    """(c2, c1) grid at fixed (n, b): 1 = STOP, 0 = SAMPLE, nan = unreachable."""
    m = stop.shape[1]
    g = np.full((m, m), np.nan)
    for c1 in range(n + 1):
        for c2 in range(min(c1, n - c1) + 1):
            g[c2, c1] = float(stop[n, c1, c2, b])
    return g


def fig_policy(
    q_stops: list[np.ndarray],
    dp_stop: np.ndarray | None,
    lam: float,
    b: int,
    ns: tuple[int, ...],
    out: Path,
    name: str,
) -> None:
    """F3: learned policy (majority over seeds) vs DP at fixed confidence bin ``b``."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    rows = [("Q-learning (majority over seeds)", np.mean(q_stops, axis=0) >= 0.5)]
    if dp_stop is not None:
        rows.append(("DP-optimal", dp_stop))
    cmap = ListedColormap([PALETTE["orange"], PALETTE["blue"]])
    fig, axes = plt.subplots(
        len(rows),
        len(ns),
        figsize=(2.7 * len(ns), 2.9 * len(rows)),
        squeeze=False,
        layout="constrained",
    )
    for i, (title, stop) in enumerate(rows):
        for j, n in enumerate(ns):
            ax = axes[i, j]
            g = _policy_grid(stop, n, b)[: n // 2 + 1, : n + 1]
            ax.imshow(
                np.ma.masked_invalid(g), cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto"
            )
            ax.set_facecolor("#f2f2f2")
            ax.grid(False)
            ax.set_xticks(range(0, n + 1, max(1, (n + 1) // 5)))
            ax.set_yticks(range(0, n // 2 + 1, max(1, (n // 2 + 1) // 4)))
            ax.set_title(f"{title.split(' (')[0]}, n = {n}", fontsize=9)
            ax.set_xlabel("c1 (leader votes)")
            if j == 0:
                ax.set_ylabel("c2 (runner-up votes)")
    handles = [
        Rectangle((0, 0), 1, 1, color=PALETTE["blue"]),
        Rectangle((0, 0), 1, 1, color=PALETTE["orange"]),
        Rectangle((0, 0), 1, 1, color="#f2f2f2"),
    ]
    fig.legend(handles, ["STOP", "SAMPLE", "unreachable"], loc="outside lower center", ncol=3)
    fig.suptitle(f"Stopping policy at λ = {lam:g}, confidence bin b = {b}")
    save(fig, out, name)


def fig_ablation(main_runs: list[RLRun], split: str, out: Path) -> None:
    """F4: J of votes-only vs votes+conf per λ (error bars = std over seeds)."""
    grouped = group_runs(main_runs)
    lams = sorted({lam for _, lam in grouped})
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.38
    x = np.arange(len(lams))
    for k, (tag, key) in enumerate((("votes_only", "rl_votes"), ("votes_conf", "rl"))):
        vals = [[r.metric(split, "J") for r in grouped.get((tag, lam), [])] for lam in lams]
        m = [np.mean(v) if v else np.nan for v in vals]
        s = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals]
        st = style(key)
        ax.bar(
            x + (k - 0.5) * w,
            m,
            w * 0.94,
            yerr=s,
            color=st["color"],
            label=st["label"],
            capsize=3,
            edgecolor="white",
            linewidth=1,
        )
    ax.set_xticks(x, [f"{lam:g}" for lam in lams])
    ax.set_xlabel("Cost per sample λ")
    ax.set_ylabel("Objective J = Acc − λ·n̄ (test)")
    ax.set_title("State ablation: does model confidence help?")
    ax.legend(loc="upper right")
    lo = min(np.nanmin(c.datavalues) for c in ax.containers if hasattr(c, "datavalues"))
    ax.set_ylim(bottom=max(0, lo - 0.05))
    save(fig, out, "F4_ablation")


def fig_per_level(
    levels: np.ndarray, series: dict[str, tuple[np.ndarray, np.ndarray]], out: Path, lam: float
) -> None:
    """F5: accuracy and n̄ by MATH level for RL and tuned baselines (per-problem means)."""
    lv = sorted(set(levels.tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for key, (acc, n) in series.items():
        st = style(key)
        a = [acc[levels == v].mean() for v in lv]
        m = [n[levels == v].mean() for v in lv]
        axes[0].plot(lv, a, **st)
        axes[1].plot(lv, m, **st)
    axes[0].set_ylabel("Accuracy (test)")
    axes[1].set_ylabel("Mean samples at stop, n̄")
    for ax in axes:
        ax.set_xlabel("MATH difficulty level")
        ax.set_xticks(lv)
    axes[0].set_title("Accuracy by difficulty")
    axes[1].set_title(f"Compute spent by difficulty (λ = {lam:g})")
    axes[1].legend(loc="upper left")
    save(fig, out, "F5_per_level")


def fig_data_stats(stats: dict[str, Any], out: Path) -> None:
    """F7: per-problem fraction of correct samples and the majority@k curve per split."""
    colors = {
        "train": PALETTE["blue"],
        "val": PALETTE["aqua"],
        "test": PALETTE["orange"],
        "transfer": PALETTE["violet"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    splits = [s for s in ("train", "test", "transfer") if s in stats]
    w = 0.9 / len(splits)
    for i, s in enumerate(splits):
        h = stats[s]["per_problem_frac_correct_hist"]
        counts = np.asarray(h["counts"]) / max(1, sum(h["counts"]))
        x = np.arange(len(counts)) + (i - (len(splits) - 1) / 2) * w
        axes[0].bar(x, counts, w * 0.92, color=colors[s], label=s, edgecolor="white")
        maj = stats[s]["majority_at_k"]
        ks = sorted(int(k) for k in maj)
        axes[1].plot(ks, [maj[str(k)] for k in ks], color=colors[s], label=s, linewidth=1.8)
        axes[1].axhline(stats[s]["pass_at_1"], color=colors[s], linewidth=0.8, linestyle=":")
    edges = stats[splits[0]]["per_problem_frac_correct_hist"]["edges"]
    axes[0].set_xticks(range(len(edges) - 1), [f"{e:.1f}" for e in edges[:-1]])
    axes[0].set_xlabel("Fraction of the 32 samples that are correct (bin start)")
    axes[0].set_ylabel("Share of problems")
    axes[0].set_title("How hard are the problems for the model?")
    axes[1].set_xlabel("Number of samples k")
    axes[1].set_ylabel("majority@k accuracy")
    axes[1].set_title("Self-consistency gain (dotted: pass@1)")
    axes[1].set_xscale("log", base=2)
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    save(fig, out, "F7_data_stats")


def fig_sensitivity(rows: list[dict[str, Any]], out: Path) -> None:
    """E7: J per sensitivity setting (mean ± std over seeds), default highlighted."""
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))
    m = [r["J_mean"] for r in rows]
    s = [r["J_std"] for r in rows]
    colors = [PALETTE["blue"] if r["group"] == "default" else NEUTRAL for r in rows]
    ax.barh(y, m, xerr=s, color=colors, capsize=3, height=0.6, edgecolor="white")
    ax.set_yticks(y, [r["group"] for r in rows])
    ax.set_xlabel("Objective J on test (mean ± std over seeds)")
    ax.set_title(f"Sensitivity at λ = {rows[0]['lambda']:g}")
    lo = min(mm - ss for mm, ss in zip(m, s, strict=True))
    ax.set_xlim(left=max(0, lo - 0.03))
    ax.invert_yaxis()
    save(fig, out, "F8_sensitivity")


__all__ = ["fig_pareto", "lam_key", "pareto_front"]


def fig_pareto_payload(payload: dict[str, Any], out: Path, name: str, title: str) -> None:
    """F9 (bonus E10): Pareto plot on the second model from a cross-model payload."""
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for fam in ("fixed_k", "ratio", "asc", "esc"):
        pts = [
            (v["test"]["mean_n"], v["test"]["accuracy"])
            for v in payload["grid"].values()
            if v["family"] == fam
        ]
        front = pareto_front(pts)
        ax.plot(*zip(*front, strict=True), markersize=4, linewidth=1.5, alpha=0.9, **style(fam))
    series = (
        (payload["q_learning"]["votes_conf"], "rl"),
        (payload["q_learning"]["votes_only"], "rl_votes"),
        (payload["double_q"], "double_q"),
    )
    for blocks, key in series:
        lams = sorted(blocks, key=lambda k: float(k.split("=")[1]))
        if not lams:
            continue
        acc = np.array([[b["accuracy"] for b in blocks[lk]] for lk in lams])
        n = np.array([[b["mean_n"] for b in blocks[lk]] for lk in lams])
        st = style(key)
        ax.errorbar(
            n.mean(1),
            acc.mean(1),
            xerr=n.std(1, ddof=1),
            yerr=acc.std(1, ddof=1),
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=2 if key in ("rl", "double_q") else 1.2,
            capsize=2,
            label=st["label"],
            zorder=5,
        )
    dpts = sorted(
        (b["mean_n"], b["accuracy"]) for b in payload["dp"].get("votes_conf", {}).values()
    )
    if dpts:
        ax.plot(*zip(*dpts, strict=True), markersize=7, zorder=6, **style("dp"))
    o = payload["oracle"]["test"]
    ax.plot([o["mean_n"]], [o["accuracy"]], markersize=11, **style("oracle"))
    ax.set_xlabel("Mean samples per question at stop, n̄")
    ax.set_ylabel("Accuracy (majority answer at stop)")
    ax.set_title(title)
    ax.set_xlim(left=0.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out, name)
