"""Text fallback for the demo (no browser needed).

python demo/cli.py --problem 0 --lam 0.01 --seed 0 [--perm 0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import DemoData, build_episode, sample_view, state_at, vote_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=int, default=0, help="index into MATH-500")
    parser.add_argument("--perm", type=int, default=0, help="fixed evaluation permutation")
    parser.add_argument("--lam", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = DemoData.load()
    ep = build_episode(data, args.problem, args.perm, args.lam, args.seed)
    p = ep.problem
    print(f"\n{p.problem_id}  [{p.subject}, level {p.level}]   gold: {p.gold}\n")
    print(p.problem[:800], "\n")
    for t in range(max(ep.stop.values()) + 1):
        s = sample_view(data, ep, t, max_chars=160)[-1]
        st = state_at(ep, t)
        mark = "ok " if s["correct"] else ("BAD" if s["answer"] is not None else "inv")
        q_stop, q_sample = ep.q[t]
        stop_t = ep.stop["agent"]
        decision = "SAMPLE" if t < stop_t else ("STOP" if t == stop_t else "(stopped)")
        print(
            f"n={st['n']:2d} answer={str(s['answer'])[:24]:24s} [{mark}] "
            f"s=({st['n']},{st['c1']},{st['c2']},{st['b']}) "
            f"Q(stop)={q_stop:+.3f} Q(sample)={q_sample:+.3f} -> agent: {decision}"
        )
        if t == ep.stop["agent"]:
            print(f"   votes: {dict(vote_counts(sample_view(data, ep, t)))}")
    print()
    for m in ep.stop:
        verdict = "correct" if ep.correct(m) else "wrong"
        print(f"{m:12s} stopped at n={ep.n_stop(m):2d} -> {verdict}")


if __name__ == "__main__":
    main()
