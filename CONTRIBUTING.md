# Contributing

Thank you for taking the time to look at MitigateYourBias. Bug reports, questions, documentation fixes and pull requests are all welcome. This project follows the [Amadeus IT Group Code of Conduct](https://github.com/AmadeusITGroup/.github/blob/main/CODE_OF_CONDUCT.md).

## Before you start

The package is small on purpose. If you would like to add a metric, a mitigation method or a new command, please open an issue first so that we can talk about the fit before you spend time on it. For a bug or a documentation fix, a pull request is fine straight away. Vulnerabilities should be reported as described in [SECURITY.md](SECURITY.md) and not in a public issue.

## Development setup

```bash
git clone https://github.com/AmadeusITGroup/MitigateYourBias.git
cd MitigateYourBias
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
scripts/check.sh
```

`scripts/check.sh` runs ruff, black, pytest and a package build, which is what the CI workflow does. The code supports Python 3.10 to 3.12, uses a line length of 100, and keeps the core metrics dependent on numpy only.

## Project layout

| Path | Contents |
|---|---|
| `src/mitigate_your_bias/metrics.py` | Group metrics, confidence intervals, metric definitions and citations. |
| `src/mitigate_your_bias/criteria.py` | Choice of the primary criterion and the default thresholds. |
| `src/mitigate_your_bias/mitigation.py` | Reweighing and per-group thresholds. |
| `src/mitigate_your_bias/detect.py` | Orchestration: detect, mitigate, compare. |
| `src/mitigate_your_bias/evidence.py` | The evidence record and the Markdown report. |
| `src/mitigate_your_bias/scenarios.py` | The two synthetic scenarios and the runner for CSV files. |
| `src/mitigate_your_bias/cli.py`, `webapp/app.py` | The command line and the Streamlit app. |
| `src/mitigate_your_bias/llm_client.py` | The optional plain-language explanation. |
| `docs/` | Metric reference and release notes for maintainers. |

## Writing guidelines

- Statements about the EU AI Act should follow the text of the regulation. Please cite the article and paragraph, and avoid saying that the tool makes a system compliant.
- Fairness thresholds in this package are defaults chosen by the tool. Please do not describe them as legal limits.
- Example data stays synthetic. Please do not add real personal data to the repository, including in tests and issues.
- Documentation uses plain, full sentences without emoji.

## Commits and pull requests

Commit messages follow Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`) with a short summary in the imperative. One logical change per commit makes review easier. Please add a line to the "Unreleased" part of [CHANGELOG.md](CHANGELOG.md) for any change that users can see. Pull requests are checked by the CI workflow, and a green run is needed before merging.

## Releasing

Maintainers can find the release steps in [docs/RELEASING.md](docs/RELEASING.md).
