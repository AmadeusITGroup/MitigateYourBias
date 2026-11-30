# MitigateYourBias

Find bias in model decisions, reduce it, and get the evidence report the EU AI Act asks for.

[![PyPI](https://img.shields.io/pypi/v/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/) [![CI](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml/badge.svg)](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![Python](https://img.shields.io/pypi/pyversions/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/)

Give it a table of decisions and the columns you want to protect, such as sex or age group. It measures the gaps between groups, applies a simple fix, and writes down what changed. You can use it as a web app or from the command line.

## Why this exists

Fairness libraries give you numbers. Auditors ask for a document. MitigateYourBias closes that gap: every result in the report says which metric it is, what the threshold was, and which AI Act article it speaks to. It also tells you when a fix helped but did not get you under the limit.

## How it works

| Step | What happens | You get |
|---|---|---|
| 1. Measure | Fairness metrics are computed per group, including combinations such as sex and age together. | Where the gaps are, and which group is served worst. |
| 2. Choose | A fairness criterion is picked from a few plain facts about your decision, for example whether a positive outcome helps or burdens people. | The main metric to judge the result by, and why. |
| 3. Mitigate | One method is applied: reweighing for demographic parity, per-group thresholds for equal opportunity. | Before and after values, and the accuracy cost. |
| 4. Report | Everything is written down. | An evidence file (JSON) and a readable report (Markdown). |

## Quick start

```bash
pip install MitigateYourBias
```

Python 3.10 or newer. Then pick how you want to use it.

**In the app**

```bash
mitigate-your-bias app
```

It opens at http://localhost:8501. Run a built-in example, load your own CSV, apply the fix, and download the report.

**From the terminal**

```bash
mitigate-your-bias demo
```

This runs a hiring example and writes the report to `./mitigate_report/`. The output looks like this:

```
Fairness criterion : demographic_parity
Mitigation         : reweighing (preprocessing)
Accuracy           : 0.76 -> 0.7545 (change -0.0055)
  * demographic_parity_difference     0.1615 -> 0.1036  (change -0.0579)
```

The gap shrinks a lot and is still just above the 0.1 limit. We left that in on purpose: a mitigation helps, it does not promise a pass.

**With your own data**

```bash
mitigate-your-bias run --input decisions.csv --label y_true --sensitive sex,age_group
```

Add `--pred y_pred` if the file already has your model's predictions. Without it, a small logistic regression is trained on the numeric columns.

## Commands

| Command | What it does |
|---|---|
| `demo` | Runs a built-in example (`hiring_screening` or `travel_assistant`) and writes the report. |
| `run` | Does the same on your own CSV. |
| `app` | Starts the Streamlit app. |
| `explain` | Writes a plain-language summary of an evidence file. |

The app has four tabs that follow the same order: Demo, Your data, Mitigate, and Evidence and explain.

## What it does not do

It does not train your production model, handle images or text, or tell you whether your system is legal. It checks group fairness on tabular decisions and picks one mitigation per run.

## Plain-language explanations (optional)

`explain` and `--explain` use an Azure OpenAI deployment of gpt-4.1-mini. Copy `.env.example` to `.env` and fill in the four values. Only the metrics are sent, never the rows of your data. Without these settings the tool prints a short note and carries on.

## EU AI Act

Article 10 asks providers of high-risk systems to examine their data for bias and deal with it. Article 15 asks for accurate, dependable systems, including consistent performance across groups. The evidence report lists each metric with its definition, threshold, result and supporting article, plus the criterion chosen, the before and after values, a data hash and a timestamp. It supports your compliance work and is not legal advice.

## Contributing

```bash
git clone git@github.com:AmadeusITGroup/MitigateYourBias.git
cd MitigateYourBias
pip install -e ".[dev]"
pytest -q
```

Issues and pull requests are welcome. Run `./validate.sh` before you open one. Release notes are in [CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0, see [LICENSE](LICENSE). Written by Ilias Driouich and Hongliu Cao at Amadeus.
