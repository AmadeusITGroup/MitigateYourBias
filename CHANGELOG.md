# Changelog

## 0.2.1

- README rewritten in a shorter, plainer style.
- Packaging fixes: single publish workflow, tracked `__pycache__` files removed.
- Detection fix for the evidence report.

## 0.1.0

First release.

- Group-fairness metrics, including intersections of protected attributes.
- Fairness criterion chosen from a few plain facts about the decision.
- Two mitigations: reweighing and per-group thresholds.
- EU AI Act Art. 10 and Art. 15 evidence report (JSON and Markdown).
- CLI with `demo`, `run`, `app` and `explain`.
- Streamlit app inside the package.
- Optional plain-language explanation through Azure OpenAI (gpt-4.1-mini).
