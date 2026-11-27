# Repository summary

MitigateYourBias is a small Python package. It checks tabular decisions for group bias, applies one mitigation, and writes an evidence report for EU AI Act Art. 10 and Art. 15.

```
src/mitigate_your_bias/
  metrics.py      group-fairness metrics, intersections, confidence intervals
  criteria.py     picks the fairness criterion, pass thresholds
  mitigation.py   reweighing and per-group thresholds
  detect.py       detect, mitigate, re-assess in one call
  evidence.py     article-tagged evidence record and Markdown report
  scenarios.py    hiring and travel examples, CSV runner
  llm_client.py   optional gpt-4.1-mini explanation (Azure OpenAI)
  cli.py          demo, run, app, explain
  webapp/         Streamlit app (ships in the package)
examples/         two runnable scenarios and a sample CSV
tests/            pytest, including CLI and Streamlit AppTest
.github/          CI and PyPI publishing workflows
```

Left out of the original project: the MCP server, the Fairlearn methods, the slide generator and the long state-of-the-art note. The first release keeps one story and a small surface.
