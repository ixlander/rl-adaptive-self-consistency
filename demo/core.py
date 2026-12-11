"""Demo logic (no UI): replay one cached problem step by step for the agent and baselines.

Everything is offline: the test cache, the reasoning texts, the learned Q-tables and the tuned
baseline hyperparameters are read from the repository.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sc_rl.baselines.policies import ASCBeta, FixedK
from sc_rl.data.pool import Pool, pool_from_frame
from sc_rl.data.problems import Problem, read_problems
from sc_rl.env.trajectories import Trajectories, compute_trajectories
from sc_rl.env.types import StateSpace
from sc_rl.eval.evaluate import eval_perms, stop_index_from_table

ROOT = Path(__file__).resolve().parents[1]

_DISPLAY_MATH = re.compile(r"\\\[(.+?)\\\]", re.S)
_INLINE_MATH = re.compile(r"\\\((.+?)\\\)", re.S)
_ENV = re.compile(
    r"\\begin\{(align|eqnarray|gather|equation|multline|aligned|gathered|array|cases"
    r"|matrix|pmatrix|bmatrix|vmatrix|Vmatrix)(\*?)\}(.+?)\\end\{\1\*?\}",
    re.S,
)
_KATEX_ENV = {"align": "aligned", "eqnarray": "aligned", "gather": "gathered"}
_PLAIN_ENV = {"equation", "multline"}


def _katex_env(m: re.Match[str]) -> str:
    """Rewrite an AMS environment into one KaTeX renders inside ``$$...$$``."""
    name, body = m.group(1), m.group(3).strip()
    if name in _PLAIN_ENV:  # the body is a plain display formula
        return body
    target = _KATEX_ENV.get(name, name)  # matrices, cases, array, aligned: unchanged
    return f"\\begin{{{target}}}{body}\\end{{{target}}}"


def latex_markdown(text: str) -> str:
    """Make model output renderable by Streamlit's Markdown (KaTeX).

    ``\\[...\\]`` -> ``$$...$$``, ``\\(...\\)`` -> ``$...$``, and bare ``align*``/``equation``/...
    environments (which the model often writes without delimiters) -> ``$$\\begin{aligned}...$$``.
    """
    text = _DISPLAY_MATH.sub(lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n", text)
    text = _INLINE_MATH.sub(lambda m: "$" + m.group(1).strip() + "$", text)
    parts = text.split("$$")
    for i, part in enumerate(parts):
        if i % 2 == 1:  # already display math: only rename the environments
            parts[i] = _ENV.sub(_katex_env, part)
        else:  # plain text: wrap bare environments into display math
            parts[i] = _ENV.sub(lambda m: "\n$$\n" + _katex_env(m) + "\n$$\n", part)
    return "$$".join(parts)


def tail_text(text: str, max_chars: int) -> str:
    """The end of ``text`` (where the final answer is), cut at a paragraph boundary so that no
    formula is split in half."""
    if len(text) <= max_chars:
        return text
    cut = text[-max_chars:]
    para = cut.find("\n\n")
    if 0 <= para < 0.6 * len(cut):
        cut = cut[para + 2 :]
    return "…\n\n" + cut


@dataclass
class DemoData:
    pool: Pool
    frame: pd.DataFrame  # cache rows (answer_raw, is_correct, ...)
    problems: dict[str, Problem]
    texts: dict[tuple[str, int], str]
    conf_edges: np.ndarray
    n_max: int
    eval_perms: int
    eval_seed: int
    results_dir: Path

    @classmethod
    def load(cls, root: Path = ROOT, split: str = "test") -> DemoData:
        from sc_rl.config import load_config

        cfg = load_config(root / "configs" / "default.yaml")
        cache = root / cfg.paths.cache_dir
        frame = pd.read_parquet(cache / f"{split}.parquet")
        results = root / cfg.paths.results_dir
        checks = json.loads((results / "data_checks.json").read_text(encoding="utf-8"))
        return cls(
            pool=pool_from_frame(frame),
            frame=frame.set_index(["problem_id", "sample_idx"]).sort_index(),
            problems={
                p.problem_id: p for p in read_problems(root / "data/problems" / f"{split}.jsonl")
            },
            texts=load_texts(cache / f"texts_{split}.jsonl.gz"),
            conf_edges=np.asarray(checks["conf_edges"]),
            n_max=cfg.env.n_max,
            eval_perms=cfg.experiment.eval_permutations,
            eval_seed=cfg.experiment.eval_seed,
            results_dir=results,
        )

    def lambdas(self) -> list[float]:
        d = self.results_dir / "main" / "votes_conf"
        return sorted(float(p.name.split("=")[1]) for p in d.glob("lambda=*"))

    def seeds(self, lam: float) -> list[int]:
        d = self.results_dir / "main" / "votes_conf" / f"lambda={lam:g}"
        return sorted(int(p.stem.split("=")[1]) for p in d.glob("seed=*.npz"))

    def q_table(self, lam: float, seed: int) -> np.ndarray:
        path = self.results_dir / "main" / "votes_conf" / f"lambda={lam:g}" / f"seed={seed}.npz"
        with np.load(path) as z:
            return z["q"].copy()

    def asc_conf(self, lam: float) -> float:
        base = json.loads(
            (self.results_dir / "baselines" / f"n_max={self.n_max}.json").read_text(
                encoding="utf-8"
            )
        )
        return float(base["tuned"][f"lambda={lam:g}"]["asc"]["params"]["conf"])


def load_texts(path: Path) -> dict[tuple[str, int], str]:
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return {(r["problem_id"], r["sample_idx"]): r["text"] for r in map(json.loads, fh)}


@dataclass(frozen=True)
class Episode:
    """One replayed episode: the shared sample order and every method's stop step."""

    problem: Problem
    order: np.ndarray  # sample indices in draw order (length N_max)
    traj: Trajectories  # single-episode trajectory
    q: np.ndarray  # [N_max, 2] Q(s_t, STOP/SAMPLE) along the trajectory
    stop: dict[str, int]  # method -> 0-based stop step
    space: StateSpace

    def n_stop(self, method: str) -> int:
        return self.stop[method] + 1

    def correct(self, method: str) -> bool:
        return bool(self.traj.leader_correct[0, self.stop[method]])


def build_episode(
    data: DemoData, problem_index: int, perm_index: int, lam: float, seed: int, fixed_k: int = 10
) -> Episode:
    """Replay problem ``problem_index`` on its ``perm_index``-th fixed evaluation permutation
    (the same permutations used for the reported test numbers)."""
    problem_ids, perms = eval_perms(data.pool, data.eval_perms, data.n_max, data.eval_seed)
    row = problem_index * data.eval_perms + perm_index
    order = perms[row]
    traj = compute_trajectories(data.pool, problem_ids[row : row + 1], order[None], data.conf_edges)
    space = StateSpace(data.n_max, len(data.conf_edges) + 1)
    q_all = data.q_table(lam, seed)
    s_idx = space.index_array(traj.n, traj.c1, traj.c2, traj.conf_bin)[0]
    q_greedy = (q_all[:, 0] >= q_all[:, 1]).reshape(space.shape)
    q_greedy[data.n_max] = True
    stop = {
        "agent": int(stop_index_from_table(traj, q_greedy)[0]),
        f"fixed_k={fixed_k}": int(
            stop_index_from_table(traj, FixedK(fixed_k).stop_table(data.n_max, space.num_bins))[0]
        ),
        "asc": int(
            stop_index_from_table(
                traj, ASCBeta(data.asc_conf(lam)).stop_table(data.n_max, space.num_bins)
            )[0]
        ),
    }
    pid = data.pool.problem_ids[problem_index]
    return Episode(data.problems[pid], order, traj, q_all[s_idx], stop, space)


def sample_view(data: DemoData, ep: Episode, t: int, max_chars: int = 600) -> list[dict[str, Any]]:
    """Revealed samples up to step ``t``: truncated reasoning, extracted answer, correctness."""
    out = []
    pid = ep.problem.problem_id
    for i, k in enumerate(ep.order[: t + 1].tolist()):
        row = data.frame.loc[(pid, k)]
        text = data.texts.get((pid, k), "")
        out.append(
            {
                "n": i + 1,
                "sample_idx": k,
                "answer": row["answer_raw"] if row["is_valid"] else None,
                "key": row["answer_key"] if row["is_valid"] else None,
                "correct": bool(row["is_correct"]),
                "text": tail_text(text, max_chars),
                "full_text": text,
            }
        )
    return out


def vote_counts(samples: list[dict[str, Any]]) -> Counter[str]:
    return Counter(s["key"] for s in samples if s["key"] is not None)


def state_at(ep: Episode, t: int) -> dict[str, int]:
    tr = ep.traj
    return {
        "n": int(tr.n[0, t]),
        "c1": int(tr.c1[0, t]),
        "c2": int(tr.c2[0, t]),
        "b": int(tr.conf_bin[0, t]),
    }
