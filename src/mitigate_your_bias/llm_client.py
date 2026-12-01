"""Optional LLM client: a plain-language explanation of an evidence record.

Uses Azure OpenAI configured from environment variables (or a ``.env`` file). It never
raises: without credentials, or after repeated failures, it returns ``None`` so the rest
of the tool keeps working. Only aggregate metrics are sent, never the rows of your data.
"""

from __future__ import annotations

import json
import os
import time

from dotenv import find_dotenv, load_dotenv

# Name of the Azure OpenAI deployment used when MODEL_DEPLOYMENT_NAME is not set.
DEFAULT_MODEL = "6-luna"

SYSTEM_PROMPT = (
    "You explain AI fairness test results to a non-technical reader. Use short, plain "
    "sentences. Say what was measured, which group is served worst, whether the main "
    "criterion passed, and what changed after mitigation. Mention EU AI Act Art. 10 "
    "(data and bias) and Art. 15 (accuracy and robustness) at most once, and say that the "
    "result supports documentation and does not show compliance. Do not invent numbers. "
    "Maximum 150 words."
)


def load_env() -> None:
    """Load ``.env`` from the working directory (or a parent) without overriding the shell."""
    load_dotenv(find_dotenv(usecwd=True), override=False)


def model_name() -> str:
    return os.getenv("MODEL_DEPLOYMENT_NAME") or DEFAULT_MODEL


def credentials_available() -> bool:
    load_env()
    return bool(os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"))


def create_llm_client():
    """Return an AzureOpenAI client, or ``None`` if credentials are missing."""
    if not credentials_available():
        return None
    from openai import AzureOpenAI

    return AzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview"),
    )


def summarize_evidence(evidence: dict) -> dict:
    """Keep only what the explanation needs: aggregates, no per-row data."""
    return {
        "protected_attributes": evidence.get("protected_attributes"),
        "criterion": (evidence.get("fairness_criterion") or {}).get("criterion"),
        "assessment": evidence.get("assessment"),
        "metrics": [
            {k: m.get(k) for k in ("metric", "value", "baseline_value", "threshold", "passed")}
            for m in evidence.get("metrics", [])
        ],
    }


def explain_evidence(
    evidence: dict, client=None, model: str | None = None, retries: int = 3
) -> str | None:
    """Return a plain-language summary, or ``None`` when it cannot be produced."""
    client = client or create_llm_client()
    if client is None:
        return None
    payload = json.dumps(summarize_evidence(evidence), ensure_ascii=False)
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model or model_name(),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": payload},
                ],
            )
            return (resp.choices[0].message.content or "").strip() or None
        except Exception as exc:  # never fatal
            print(f"  Attempt {attempt + 1} of {retries} failed ({type(exc).__name__}).")
            if attempt < retries - 1:
                time.sleep(1)
            else:
                print("  Please check the endpoint, the deployment name and the network.")
    return None
