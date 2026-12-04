# MitigateYourBias

Measure group gaps in a table of decisions, apply one mitigation, and write supporting evidence for EU AI Act Articles 10 and 15.

[![PyPI](https://img.shields.io/pypi/v/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/) [![CI](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml/badge.svg)](https://github.com/AmadeusITGroup/MitigateYourBias/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/LICENSE) [![Python](https://img.shields.io/pypi/pyversions/MitigateYourBias)](https://pypi.org/project/MitigateYourBias/)

[Contributing](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/CONTRIBUTING.md) | [Security](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/SECURITY.md) | [Code of Conduct](https://github.com/AmadeusITGroup/.github/blob/main/CODE_OF_CONDUCT.md) | [Changelog](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/CHANGELOG.md)

## Overview

MitigateYourBias takes a table of decisions, for example the outcomes of a hiring screen, together with the columns you want to protect, such as sex or age group. It measures how the outcomes differ between groups, applies one mitigation, and records what changed. The result is a short report that a reviewer can read without having to rebuild the analysis. Each metric in the report comes with its definition, its default threshold, a citation and the article of the EU AI Act it can inform.

The report is meant to support your own documentation. It does not show or grant compliance with the EU AI Act, and it does not replace legal advice.

The tool works with CSV files and with pandas data frames, and it can start from your model's predictions or from a small logistic regression. You can use it through a web app or from the command line, and both produce the same report. The built-in scenarios and `examples/sample_decisions.csv` are synthetic: they are generated with a fixed random seed, the bias in them is injected on purpose, and they contain no real personal data.

**Status.** The package is in alpha. The CI workflow runs the tests on Linux with Python 3.10, 3.11 and 3.12, using the latest releases of the dependencies. The metric definitions are in [docs/metrics.md](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/docs/metrics.md).

## Method

The analysis runs in four steps. You provide the data, and the package takes care of the rest.

| Step | What happens | Module | What you receive |
|---|---|---|---|
| Measure | Fairness metrics are computed for each group, including combinations of attributes such as sex and age together. | `metrics.py` | A picture of where the gaps are and which group is served least well. |
| Choose | A fairness criterion is selected from a few facts about your decision, for example whether a positive outcome helps people or places a burden on them. | `criteria.py` | The main metric used to judge the result, with the reason it was chosen. |
| Mitigate | One method is applied. Reweighing is used when demographic parity is the goal. Per-group thresholds are used when equal opportunity or equalized odds is the goal, and they match true-positive rates between groups. | `mitigation.py` | The values before and after the mitigation, and the effect on accuracy. |
| Report | Everything is written to disk. | `evidence.py` | An evidence file in JSON and a readable report in Markdown. |

Choosing a criterion is a policy decision, and the report records the reasoning so that it can be reviewed. The command line, the app and the Python functions all call the same code, which lives in `detect.py` and `scenarios.py`.

## Getting started

Install the package with pip. It needs Python 3.10 or newer.

```bash
pip install MitigateYourBias
```

### In the web app

The app opens at http://localhost:8501. From there you can run a built-in example, load your own CSV file, apply the mitigation and download the report.

```bash
mitigate-your-bias app
```

### In the terminal

The demo runs a hiring example from start to finish and writes the report to `./mitigate_report/`.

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

In this example the gap narrows considerably but stays slightly above the default threshold of 0.1. We left it that way on purpose, because a mitigation can reduce a gap without guaranteeing that the system passes.

### On your own data

Point the `run` command at a CSV file, and name the outcome column and the protected attribute columns. The outcome column must contain only 0 and 1.

```bash
mitigate-your-bias run --input decisions.csv --label y_true --sensitive sex,age_group
```

If the file already contains your model's predictions, add `--pred y_pred` so that the "before" values describe your model. Otherwise a small logistic regression is trained on the numeric columns and used for both the "before" and the "after" values. A sample file is available in [examples/](https://github.com/AmadeusITGroup/MitigateYourBias/tree/main/examples).

## Commands

| Command | Purpose |
|---|---|
| `demo` | Runs one of the built-in examples (`hiring_screening` or `travel_assistant`) and writes the report. |
| `run` | Performs the same analysis on your own CSV file. |
| `app` | Starts the Streamlit web app. |
| `explain` | Writes a plain-language summary of an evidence file. |

The web app has four tabs that follow the order of the method: Demo, Your data, Mitigate, and Evidence and explain.

## Scope and limits

The package is meant for group fairness on tabular decisions, and it applies one mitigation per run. It is not designed to train a production model, to work with images or text, or to decide whether a system is legal. Those questions are better handled by your own validation process and by your legal team. Please keep the following in mind when you read the numbers.

- Metrics are computed on the rows you provide, without a held-out split.
- The mitigation is applied to a small logistic regression trained on the numeric columns, not to your own model. When you supply predictions, the accuracy change combines the effect of the mitigation with the change of model.
- For equalized odds, the thresholds match true-positive rates only. False-positive rates are reported but not targeted.
- Default thresholds are values chosen by this tool, not legal limits. The 0.8 for the disparate impact ratio comes from the US four-fifths rule.
- The fingerprint in the report covers predictions, outcomes and group labels, not the feature columns.

## Plain-language explanations

The `explain` command and the `--explain` option use an Azure OpenAI deployment to turn the report into a few readable sentences. The default deployment name is `6-luna`. To enable the feature, copy `.env.example` to `.env`, which git ignores, and fill in the values below. The file is read from the working directory or one of its parent folders.

| Variable | Meaning |
|---|---|
| `AZURE_OPENAI_API_KEY` | Your API key. |
| `AZURE_OPENAI_ENDPOINT` | The endpoint URL of your Azure OpenAI resource. |
| `AZURE_OPENAI_API_VERSION` | Optional. The default is `2024-05-01-preview`. |
| `MODEL_DEPLOYMENT_NAME` | Optional. The name of your deployment. The default is `6-luna`. |

Only aggregate values are sent to the service: attribute names, group names, metric values and thresholds. No rows are sent. When no credentials are configured, the tool prints a short note and carries on with the rest of the analysis.

## EU AI Act background

Article 10 sets quality requirements for the training, validation and testing data of high-risk systems. Among the data governance practices in Article 10(2), point (f) calls for an examination of the data in view of possible biases, and point (g) calls for appropriate measures to detect, prevent and mitigate those biases. Article 15 asks for an appropriate level of accuracy, robustness and cybersecurity, for performance that stays consistent throughout the lifecycle, and for the accuracy metrics to be declared in the instructions for use.

The Act does not define fairness metrics or thresholds. This tool measures group gaps in a table of decisions and writes them down in a form that you can attach to your own documentation. The link from each metric to an article is the authors' reading and not an official mapping, and [docs/metrics.md](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/docs/metrics.md) explains it. The text of the regulation is available on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj). The Act has been amended since it was published, so please check the current text.

## Documentation

- [Metrics, thresholds and article links](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/docs/metrics.md)
- [Examples and sample data](https://github.com/AmadeusITGroup/MitigateYourBias/tree/main/examples)
- [Changelog](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/CHANGELOG.md)
- [Release steps for maintainers](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/docs/RELEASING.md)

## Contributing

Contributions are welcome, whether they are bug reports, ideas or pull requests. Please read [CONTRIBUTING.md](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/CONTRIBUTING.md) first. To set up a development environment, run the following.

```bash
git clone https://github.com/AmadeusITGroup/MitigateYourBias.git
cd MitigateYourBias
pip install -e ".[dev]"
scripts/check.sh
```

Vulnerabilities should be reported privately, as described in [SECURITY.md](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/SECURITY.md).

## License

Apache-2.0, see [LICENSE](https://github.com/AmadeusITGroup/MitigateYourBias/blob/main/LICENSE). Written by Ilias Driouich and Hongliu Cao at Amadeus.
