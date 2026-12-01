"""LLM client tests (no network)."""

from types import SimpleNamespace

from mitigate_your_bias import llm_client
from mitigate_your_bias.scenarios import SCENARIOS, run_scenario


def _evidence():
    return run_scenario(SCENARIOS["hiring_screening"]()).evidence


def test_no_credentials_returns_none(monkeypatch):
    monkeypatch.setattr(llm_client, "load_env", lambda: None)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    assert llm_client.create_llm_client() is None
    assert llm_client.explain_evidence(_evidence()) is None


def test_summary_has_no_row_level_data():
    summary = llm_client.summarize_evidence(_evidence())
    assert "by_group" not in summary and summary["metrics"]


def _client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_explain_returns_text():
    def create(**kw):
        assert kw["model"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" Hi "))])

    assert llm_client.explain_evidence(_evidence(), client=_client(create)) == "Hi"


def test_explain_never_raises(monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    def create(**kw):
        raise RuntimeError("boom")

    assert llm_client.explain_evidence(_evidence(), client=_client(create), retries=2) is None


def test_default_model_is_the_documented_deployment(monkeypatch):
    monkeypatch.delenv("MODEL_DEPLOYMENT_NAME", raising=False)
    assert llm_client.model_name() == "6-luna"
