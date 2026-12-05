"""The Streamlit demo runs offline on the committed cache and results (headless AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = (
    ROOT / "data" / "cache" / "test.parquet",
    ROOT / "results" / "data_checks.json",
    ROOT / "results" / "baselines" / "n_max=16.json",
    ROOT / "results" / "main" / "votes_conf",
)


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="results not generated")
def test_demo_app_runs_and_steps() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Learning when to stop sampling"
    for _ in range(3):
        at.button[0].click().run()  # Step
    assert not at.exception
    assert any("Samples drawn: 4" in m.value for m in at.markdown)
    table = at.dataframe[0].value
    assert table["method"].iloc[0] == "Q-learning agent"
    at.button[2].click().run()  # Restart
    assert not at.exception
