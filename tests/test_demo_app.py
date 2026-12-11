"""The Streamlit demo runs offline on the committed cache and results (headless AppTest)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = (
    ROOT / "data" / "cache" / "test.parquet",
    ROOT / "results" / "data_checks.json",
    ROOT / "results" / "baselines" / "n_max=16.json",
    ROOT / "results" / "main" / "votes_conf",
)
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="results not generated")


def _metric(at, label: str) -> str:  # type: ignore[no-untyped-def]
    return next(m.value for m in at.metric if m.label == label)


def test_demo_app_runs_and_steps() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Learning when to stop sampling"
    assert _metric(at, "n") == "1"
    for _ in range(3):
        at.button[0].click().run()  # Step
    assert not at.exception
    assert _metric(at, "n") == "4"
    assert any("Q-learning agent" in m.value for m in at.markdown)
    at.button[2].click().run()  # Restart
    assert not at.exception and _metric(at, "n") == "1"


def test_demo_auto_play_runs_to_the_end() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=300)
    at.run()
    at.button[1].click().run()  # Auto-play: reruns itself until every method has stopped
    assert not at.exception
    assert int(_metric(at, "n")) >= 2


def test_latex_helpers() -> None:
    sys.path.insert(0, str(ROOT / "demo"))
    from core import latex_markdown, tail_text

    out = latex_markdown(r"so \( x^2 \) and \[ \boxed{4} \] done")
    assert "$x^2$" in out and "$$\n\\boxed{4}\n$$" in out
    text = "a" * 50 + "\n\n" + "b" * 30
    assert tail_text(text, 40) == "…\n\n" + "b" * 30
    assert tail_text("short", 40) == "short"


def test_latex_bare_environments_are_wrapped() -> None:
    sys.path.insert(0, str(ROOT / "demo"))
    from core import latex_markdown

    text = r"we get: \begin{align*} 2^8 &= 4^x \\ &= 2^{2x}. \end{align*} so"
    out = latex_markdown(text)
    assert "$$\n\\begin{aligned}2^8 &= 4^x \\\\ &= 2^{2x}.\\end{aligned}\n$$" in out
    # an environment already inside display math is renamed, not wrapped twice
    out2 = latex_markdown(r"\[ \begin{align} a &= b \end{align} \]")
    assert out2.count("$$") == 2 and "\\begin{aligned}" in out2
    assert latex_markdown(r"\begin{equation} x = 1 \end{equation}").strip() == "$$\nx = 1\n$$"
