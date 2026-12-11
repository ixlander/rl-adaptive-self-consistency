"""Streamlit demo: watch the learned stopping policy decide, one sample at a time.

    streamlit run demo/app.py        (or: make demo)

Works fully offline from the committed cache and results. Math is rendered with KaTeX.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (
    DemoData,
    build_episode,
    latex_markdown,
    sample_view,
    state_at,
    vote_counts,
)

st.set_page_config(page_title="Learning when to stop sampling", page_icon="🛑", layout="wide")

# Colors match the report figures (agent = blue, fixed-k = orange, ASC = yellow).
BLUE, ORANGE, YELLOW, GREEN, RED, GRAY = (
    "#257de0",
    "#f47230",
    "#f2a600",
    "#008a17",
    "#ec4647",
    "#9c9c9c",
)
N_REF = 16

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.badge {display:inline-block; padding:2px 10px; margin-right:6px; border-radius:999px;
        font-size:0.8rem; font-weight:600; background:rgba(37,125,224,0.12); color:#257de0;}
.badge.level {background:rgba(242,166,0,0.15); color:#b07800;}
.card {border:1px solid rgba(128,128,128,0.25); border-radius:14px; padding:14px 16px;
       margin-bottom:10px; background:rgba(128,128,128,0.04);}
.card h4 {margin:0 0 6px 0; font-size:1rem;}
.card .big {font-size:1.5rem; font-weight:700; margin:2px 0;}
.card .muted {color:#888; font-size:0.85rem;}
.chips {line-height:2.1;}
.chip {display:inline-block; min-width:26px; text-align:center; padding:1px 8px; margin:2px;
       border-radius:8px; font-size:0.85rem; font-weight:600; color:white;}
.decision {font-size:1.25rem; font-weight:700; padding:10px 14px; border-radius:12px;
           text-align:center; margin-top:4px;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def data() -> DemoData:
    return DemoData.load()


D = data()
st.title("Learning when to stop sampling")
st.caption(
    "Adaptive self-consistency with tabular Q-learning · samples of Qwen2.5-1.5B-Instruct on "
    "MATH-500 are replayed from the cache; after each one the agent chooses **SAMPLE** or **STOP**."
)

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Setup")
    lams = D.lambdas()
    lam = st.select_slider("Cost per sample λ", options=lams, value=lams[2])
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
    if st.button("New problem", width="stretch"):
        st.session_state["pick"] = random.randrange(10**6)
        st.session_state["t"] = 0
        st.rerun()
    raw = st.toggle("Show raw LaTeX source", value=False)
    st.divider()
    st.markdown(
        "**State** $s=(n, c_1, c_2, b)$  \n"
        "$n$ samples drawn · $c_1$ votes for the leader · $c_2$ for the runner-up · "
        "$b$ confidence bin of the leader (0 low … 2 high)  \n\n"
        "**Reward:** $-\\lambda$ per extra sample, $+1$ if the answer at STOP is correct."
    )

ep = build_episode(D, ids.index(pid), int(perm), lam, seed)
key = (pid, int(perm), lam, seed)
if st.session_state.get("key") != key:
    st.session_state["key"], st.session_state["t"] = key, 0
    st.session_state["auto"] = False
t_end = max(ep.stop.values())
t = st.session_state["t"]


def chip_color(x: dict[str, object]) -> str:
    if x["correct"]:
        return GREEN
    return RED if x["answer"] is not None else GRAY


def chip_mark(x: dict[str, object]) -> str:
    if x["correct"]:
        return "✓"
    return "✗" if x["answer"] is not None else "?"


def md(text: str) -> None:
    if raw:
        st.code(text, language="latex")
    else:
        st.markdown(latex_markdown(text))


# ------------------------------------------------------------------- problem
p = ep.problem
st.markdown(
    f"<span class='badge'>{p.subject}</span><span class='badge level'>Level {p.level}</span>"
    f"<span class='muted' style='color:#888'>{p.problem_id}</span>",
    unsafe_allow_html=True,
)
with st.container(border=True):
    md(p.problem)
    with st.expander("Gold answer"):
        st.markdown(f"$\\displaystyle {p.gold}$")

c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
if c1.button("Step ▶", disabled=t >= t_end, width="stretch"):
    st.session_state["t"] = t = min(t + 1, t_end)
    st.session_state["auto"] = False
if c2.button("Auto-play ⏩", disabled=t >= t_end, width="stretch"):
    st.session_state["auto"] = True
if c3.button("Restart ↺", width="stretch"):
    st.session_state["t"] = t = 0
    st.session_state["auto"] = False
c4.progress((t + 1) / N_REF, text=f"Samples drawn: {t + 1} of up to {N_REF}")

# ------------------------------------------------------------------- state + decision
s = state_at(ep, t)
q_stop, q_sample = ep.q[t]
m = st.columns(7)
m[0].metric("n", s["n"])
m[1].metric("c₁ (leader)", s["c1"])
m[2].metric("c₂ (runner-up)", s["c2"])
m[3].metric("b (confidence)", s["b"])
m[4].metric("Q(s, STOP)", f"{q_stop:.3f}")
m[5].metric("Q(s, SAMPLE)", f"{q_sample:.3f}", delta=f"{q_sample - q_stop:+.3f} vs STOP")
if t < ep.stop["agent"]:
    m[6].markdown(
        f"<div class='decision' style='background:rgba(37,125,224,0.12);color:{BLUE}'>"
        "➕ SAMPLE</div>",
        unsafe_allow_html=True,
    )
elif t == ep.stop["agent"]:
    m[6].markdown(
        f"<div class='decision' style='background:rgba(236,70,71,0.12);color:{RED}'>🛑 STOP</div>",
        unsafe_allow_html=True,
    )
else:
    m[6].markdown(
        f"<div class='decision' style='background:rgba(128,128,128,0.12);color:{GRAY}'>"
        f"Agent stopped at n={ep.n_stop('agent')}</div>",
        unsafe_allow_html=True,
    )

samples = sample_view(D, ep, t, max_chars=900)
left, right = st.columns([3, 2])

# ------------------------------------------------------------------- samples
with left:
    st.subheader("Sampled solutions")
    chips = "".join(
        f"<span class='chip' style='background:{chip_color(x)}'>{chip_mark(x)} {x['n']}</span>"
        for x in samples
    )
    st.markdown(f"<div class='chips'>{chips}</div>", unsafe_allow_html=True)
    for x in reversed(samples):
        verdict = "✅" if x["correct"] else ("❌" if x["answer"] is not None else "⚠️ no answer")
        label = (
            f"#{x['n']} · answer ${x['answer']}$ {verdict}"
            if x["answer"]
            else f"#{x['n']} {verdict}"
        )
        with st.expander(label, expanded=x["n"] == t + 1):
            md(x["text"] or "(text not available)")

# ------------------------------------------------------------------- votes
with right:
    st.subheader("Votes")
    votes = vote_counts(samples)
    if votes:
        correct_keys = {x["key"] for x in samples if x["correct"]}
        df = pd.DataFrame({"answer": list(votes), "votes": list(votes.values())}).assign(
            status=lambda d: d["answer"].map(lambda k: "correct" if k in correct_keys else "wrong")
        )
        chart = (
            alt.Chart(df)
            .mark_bar(cornerRadiusEnd=4, height=22)
            .encode(
                x=alt.X("votes:Q", axis=alt.Axis(tickMinStep=1, title="votes")),
                y=alt.Y("answer:N", sort="-x", title=None),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(domain=["correct", "wrong"], range=[GREEN, RED]),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["answer", "votes", "status"],
            )
            .properties(height=max(90, 34 * len(df)))
        )
        st.altair_chart(chart, width="stretch")
    else:
        st.info("No valid answer yet.")

# ------------------------------------------------------------------- comparison
st.subheader("Same sample order, three stopping rules")
cols = st.columns(3)
methods = (
    ("agent", "Q-learning agent", BLUE),
    ("fixed_k=10", "Fixed-k = 10", ORANGE),
    ("asc", f"Adaptive-Consistency (C = {D.asc_conf(lam):g})", YELLOW),
)
for col, (mkey, label, color) in zip(cols, methods, strict=True):
    done = t >= ep.stop[mkey]
    if done:
        ok = ep.correct(mkey)
        body = (
            f"<div class='big'>{'✅ correct' if ok else '❌ wrong'}</div>"
            f"<div>stopped at <b>n = {ep.n_stop(mkey)}</b></div>"
            f"<div class='muted'>calls saved vs SC@16: {N_REF - ep.n_stop(mkey)}</div>"
        )
    else:
        body = "<div class='big'>sampling…</div><div class='muted'>has not stopped yet</div>"
    col.markdown(
        f"<div class='card' style='border-left:6px solid {color}'><h4>{label}</h4>{body}</div>",
        unsafe_allow_html=True,
    )

# Auto-play: advance one step per rerun until every method has stopped.
if st.session_state.get("auto") and t < t_end:
    time.sleep(0.9)
    st.session_state["t"] = t + 1
    st.rerun()
elif t >= t_end:
    st.session_state["auto"] = False
