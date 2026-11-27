"""Streamlit tests using streamlit.testing.v1.AppTest, one per tab."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import mitigate_your_bias

APP = str(Path(mitigate_your_bias.__file__).parent / "webapp" / "app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_loads_with_four_tabs():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Demo", "Your data", "Mitigate", "Evidence and explain"]


def test_demo_tab_runs_scenario():
    at = _app()
    at.button[0].click().run()
    assert not at.exception
    assert any("Criterion" == m.label for m in at.metric)


def test_your_data_and_mitigate_tabs():
    at = _app()
    assert not at.exception
    # sample CSV is the default source, so the data tab already holds a table
    assert at.session_state["cfg"]["label"] == "y_true"
    next(b for b in at.button if b.label == "Detect and mitigate").click().run()
    assert not at.exception
    assert at.session_state["run"].title == "Your data"


def test_evidence_tab_shows_report_after_demo():
    at = _app()
    at.button[0].click().run()
    assert not at.exception
    assert any("Bias & Fairness Compliance Evidence" in m.value for m in at.markdown)
