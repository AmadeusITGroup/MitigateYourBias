"""CLI tests."""

import json

import pytest

from mitigate_your_bias import __version__, llm_client
from mitigate_your_bias.cli import main
from mitigate_your_bias.scenarios import SCENARIOS


def test_help_lists_four_commands(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("demo", "run", "app", "explain"):
        assert cmd in out


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("key", sorted(SCENARIOS))
def test_demo_writes_report(key, tmp_path, capsys):
    assert main(["demo", key, "--out", str(tmp_path)]) == 0
    assert (tmp_path / f"{key}_report.md").read_text().startswith("# Fairness evidence report")
    assert json.loads((tmp_path / f"{key}_evidence.json").read_text())["schema"]
    assert "Before -> after" in capsys.readouterr().out


def test_run_on_csv(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    SCENARIOS["hiring_screening"]().to_frame().head(600).to_csv(csv, index=False)
    code = main(
        [
            "run",
            "--input",
            str(csv),
            "--label",
            "y_true",
            "--sensitive",
            "sex,age_group",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 0
    assert (tmp_path / "out" / "d_report.md").exists()


def test_run_reports_bad_column(tmp_path, capsys):
    csv = tmp_path / "d.csv"
    SCENARIOS["hiring_screening"]().to_frame().head(100).to_csv(csv, index=False)
    code = main(["run", "--input", str(csv), "--label", "nope", "--sensitive", "sex"])
    assert code == 1
    assert "not found" in capsys.readouterr().err


def test_explain_without_credentials_is_graceful(monkeypatch, capsys):
    monkeypatch.setattr("mitigate_your_bias.cli.load_env", lambda: None)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.setattr(llm_client, "load_env", lambda: None)
    assert main(["explain"]) == 0
    assert "No Azure OpenAI credentials" in capsys.readouterr().out


def test_explain_with_mocked_llm(monkeypatch, capsys):
    monkeypatch.setattr("mitigate_your_bias.cli.load_env", lambda: None)
    monkeypatch.setattr("mitigate_your_bias.cli.credentials_available", lambda: True)
    monkeypatch.setattr("mitigate_your_bias.cli.explain_evidence", lambda ev: "All clear.")
    assert main(["explain"]) == 0
    assert "All clear." in capsys.readouterr().out


def test_app_command_launches_packaged_streamlit(monkeypatch):
    calls = []
    monkeypatch.setattr("subprocess.call", lambda cmd: calls.append(cmd) or 0)
    assert main(["app", "--port", "8999", "--headless"]) == 0
    cmd = calls[0]
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4].endswith("webapp/app.py") and "8999" in cmd
