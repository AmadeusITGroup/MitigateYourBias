# MitigateYourBias

Find bias in model decisions, reduce it, and get the evidence report the EU AI Act asks for.

[![PyPI](https://img.shields.io/pypi/v/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/) [![CI](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml/badge.svg)](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![Python](https://img.shields.io/pypi/pyversions/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/)

## Overview

MitigateYourBias takes a table of decisions, for example the outcomes of a hiring screen, together with the columns you want to protect, such as sex or age group. It measures how the outcomes differ between groups, applies a simple correction, and records what changed. The result is a short report that an auditor can read without having to rebuild the analysis.

Most fairness libraries stop at a set of numbers. This package goes one step further and ties each number to a threshold and to the article of the EU AI Act it supports, so the results can be reused as evidence in a compliance file. You can use it through a small web app or from the command line, and both produce the same report.

## Method

The analysis runs in four steps. You provide the data, and the package takes care of the rest.

| Step | What happens | What you receive |
|---|---|---|
| Measure | Fairness metrics are computed for each group, including combinations of attributes such as sex and age together. | A clear picture of where the gaps are and which group is served least well. |
| Choose | A fairness criterion is selected from a few facts about your decision, for example whether a positive outcome helps people or places a burden on them. | The main metric used to judge the result, with the reason it was chosen. |
| Mitigate | One method is applied: reweighing when demographic parity is the goal, or per-group thresholds when equal opportunity is the goal. | The values before and after the correction, and the effect on accuracy. |
| Report | Everything is written to disk. | An evidence file in JSON and a readable report in Markdown. |

## Getting started

Install the package with pip. It needs Python 3.10 or newer.

```bash
pip install MitigateYourBias
```

The easiest way to look around is the web app. It opens at http://localhost:8501, and from there you can run a built-in example, load your own CSV file, apply the correction and download the report.

```bash
mitigate-your-bias app
```

If you prefer the terminal, the demo runs a hiring example from start to finish and writes the report to `./mitigate_report/`.

```bash
mitigate-your-bias demo
```

The output looks like this:

```
Fairness criterion : demographic_parity
Mitigation         : reweighing (preprocessing)
Accuracy           : 0.76 -> 0.7545 (change -0.0055)
  * demographic_parity_difference     0.1615 -> 0.1036  (change -0.0579)
```

In this example the gap narrows considerably but remains slightly above the 0.1 limit. We kept it that way on purpose, because a correction can reduce a gap without guaranteeing that the system passes.

To analyse your own decisions, point the `run` command at a CSV file and name the outcome column and the protected columns.

```bash
mitigate-your-bias run --input decisions.csv --label y_true --sensitive sex,age_group
```

If the file already contains your model's predictions, add `--pred y_pred`. Otherwise a small logistic regression is trained on the numeric columns to serve as a baseline.

## Commands

| Command | Purpose |
|---|---|
| `demo` | Runs one of the built-in examples (`hiring_screening` or `travel_assistant`) and writes the report. |
| `run` | Performs the same analysis on your own CSV file. |
| `app` | Starts the Streamlit web app. |
| `explain` | Writes a plain-language summary of an evidence file. |

The web app has four tabs that follow the same order as the method: Demo, Your data, Mitigate, and Evidence and explain.

## Scope and limits

The package is meant for group fairness on tabular decisions, and it applies one correction per run. It is not designed to train a production model, to work with images or text, or to decide whether a system is legal. Those questions are better handled by your own validation process and by your legal team.

## Plain-language explanations

The `explain` command and the `--explain` option use an Azure OpenAI deployment named 6-luna to turn the report into a few readable sentences. To enable them, copy `.env.example` to `.env` and fill in the four values. Only the aggregate metrics are sent to the service, never the rows of your data. When no credentials are configured, the tool prints a short note and carries on with the rest of the analysis.

## EU AI Act background

Article 10 asks providers of high-risk systems to examine their data for possible bias and to take suitable measures. Article 15 asks for systems that are accurate and dependable, including consistent performance across groups. The evidence report lists each metric with its definition, threshold, result and the article it supports. It also records the criterion that was chosen, the values before and after the correction, a hash of the data and a timestamp. The report supports your compliance work and does not replace legal advice.

## Contributing

Contributions are welcome, whether they are bug reports, ideas or pull requests. To set up a development environment, run the following.

```bash
git clone git@github.com:AmadeusITGroup/MitigateYourBias.git
cd MitigateYourBias
pip install -e ".[dev]"
pytest -q
```

Running `./validate.sh` before you open a pull request is a good way to catch problems early. Release notes are kept in [CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0, see [LICENSE](LICENSE). Written by Ilias Driouich and Hongliu Cao at Amadeus.
