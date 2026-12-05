"""Streamlit demo: watch the learned stopping policy decide, one sample at a time.

    streamlit run demo/app.py        (or: make demo)

Works fully offline from the committed cache and results.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import DemoData, build_episode, sample_view, state_at, vote_counts

st.set_page_config(page_title="Learning when to stop sampling", layout="wide")


@st.cache_resource
def data() -> DemoData:
    return DemoData.load()


D = data()
st.title("Learning when to stop sampling")
st.caption(
    "Adaptive self-consistency with tabular Q-learning. Qwen2.5-1.5B-Instruct samples on "
    "MATH-500 are replayed from the cache; the agent decides SAMPLE or STOP after each one."
)

# ------------------------------------------------------------------- controls
with st.sidebar:
    st.header("Setup")
    lam = st.select_slider("Cost per sample λ", options=D.lambdas(), value=D.lambdas()[2])
    seed = st.selectbox("Policy seed", D.seeds(lam))
    mode = st.radio("Problem", ["random", "by level", "by id"], horizontal=True)
    ids = list(D.pool.problem_ids)
    if mode == "by id":
        pid = st.selectbox("Problem id", ids)
    elif mode == "by level":
        level = st.select_slider("MATH level", options=[1, 2, 3, 4, 5], value=3)
        cands = [i for i, lv in zip(ids, D.pool.levels.tolist(), strict=True) if lv == level]
        pid = cands[st.session_state.get("pick", 0) % len(cands)]
    else:
        pid = ids[st.session_state.get("pick", 0) % len(ids)]
    perm = st.number_input("Sample order (fixed eval permutation)", 0, D.eval_perms - 1, 0)
    if st.button("New problem"):
        import random

        st.session_state["pick"] = random.randrange(10**6)
        st.session_state["t"] = 0
        st.rerun()

ep = build_episode(D, ids.index(pid), int(perm), lam, seed)
key = (pid, int(perm), lam, seed)
if st.session_state.get("key") != key:
    st.session_state["key"], st.session_state["t"] = key, 0
t_end = max(ep.stop.values())
t = st.session_state["t"]

c1, c2, c3 = st.columns([1, 1, 4])
if c1.button("Step ▶", disabled=t >= t_end):
    st.session_state["t"] = t = min(t + 1, t_end)
auto = c2.button("Auto-play ⏩", disabled=t >= t_end)
if c3.button("Restart ↺"):
    st.session_state["t"] = t = 0

# ------------------------------------------------------------------- problem
p = ep.problem
st.subheader(f"{p.problem_id} · {p.subject} · level {p.level}")
st.markdown(p.problem)
with st.expander("Gold answer"):
    st.markdown(f"`{p.gold}`")

samples = sample_view(D, ep, t)
left, right = st.columns([3, 2])
with left:
    st.markdown(f"#### Samples drawn: {t + 1}")
    for s in reversed(samples):
        mark = "✅" if s["correct"] else ("❌" if s["answer"] is not None else "⚠️ invalid")
        with st.expander(f"#{s['n']}: answer `{s['answer']}` {mark}", expanded=s["n"] == t + 1):
            st.text(s["text"] or "(text not available)")

with right:
    votes = vote_counts(samples)
    st.markdown("#### Votes")
    if votes:
        st.bar_chart(pd.Series(votes, name="votes").sort_values(ascending=False))
    s = state_at(ep, t)
    q_stop, q_sample = ep.q[t]
    st.markdown(
        f"**State** s = (n={s['n']}, c₁={s['c1']}, c₂={s['c2']}, b={s['b']})  \n"
        f"Q(s, STOP) = `{q_stop:.4f}` · Q(s, SAMPLE) = `{q_sample:.4f}`"
    )
    if t < ep.stop["agent"]:
        st.markdown("**Agent decision:** ➕ SAMPLE")
    elif t == ep.stop["agent"]:
        st.markdown("**Agent decision:** 🛑 STOP")
    else:
        st.markdown(
            f"**Agent:** already stopped at n={ep.n_stop('agent')} "
            "(the baselines keep sampling on the same order)"
        )

    st.markdown("#### Same sample order, three stopping rules")
    rows = []
    for method, label in (
        ("agent", "Q-learning agent"),
        ("fixed_k=10", "Fixed-k = 10"),
        ("asc", f"Adaptive-Consistency (C={D.asc_conf(lam):g})"),
    ):
        done = t >= ep.stop[method]
        rows.append(
            {
                "method": label,
                "status": f"stopped at n={ep.n_stop(method)}" if done else "sampling…",
                "result": ("✅ correct" if ep.correct(method) else "❌ wrong") if done else "",
                "calls saved vs SC@16": str(16 - ep.n_stop(method)) if done else "",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

if auto and t < t_end:
    time.sleep(0.8)
    st.session_state["t"] = t + 1
    st.rerun()
