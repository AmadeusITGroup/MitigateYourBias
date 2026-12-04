"""Scenario and runner tests."""

import pandas as pd
import pytest

from mitigate_your_bias.scenarios import SCENARIOS, analyze_frame, run_scenario


@pytest.mark.parametrize("key", sorted(SCENARIOS))
def test_scenarios_narrow_the_primary_gap(key):
    run = run_scenario(SCENARIOS[key]())
    primary = run.criterion["primary_metric"]
    ba = run.before_after[primary]
    assert ba["after"] < ba["before"]
    assert run.evidence["schema"].startswith("mitigate-your-bias/")


def test_travel_uses_group_thresholds_and_hiring_uses_reweighing():
    assert run_scenario(SCENARIOS["travel_assistant"]()).mitigation["method"] == "group_thresholds"
    assert run_scenario(SCENARIOS["hiring_screening"]()).mitigation["method"] == "reweighing"


def test_runs_are_reproducible():
    a = run_scenario(SCENARIOS["hiring_screening"](), timestamp="2026-01-01T00:00:00+00:00")
    b = run_scenario(SCENARIOS["hiring_screening"](), timestamp="2026-01-01T00:00:00+00:00")
    assert a.evidence == b.evidence


def test_analyze_frame_on_csv_table():
    df = SCENARIOS["hiring_screening"]().to_frame().head(800)
    run = analyze_frame(df, "y_true", ["sex"])
    assert run.evidence["protected_attributes"] == ["sex"]


def test_analyze_frame_rejects_bad_input():
    df = pd.DataFrame({"y": [0, 1] * 20, "g": ["a", "b"] * 20})
    with pytest.raises(ValueError, match="not found"):
        analyze_frame(df, "missing", ["g"])
    with pytest.raises(ValueError, match="numeric feature"):
        analyze_frame(df, "y", ["g"])
