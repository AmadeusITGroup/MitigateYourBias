# Changelog

## Unreleased

- README rewritten, with a status note, a documentation list, links to the contributing and security files, and a note that all example data is synthetic.
- Added `CONTRIBUTING.md`, `SECURITY.md`, issue and pull request templates, `docs/metrics.md`, `docs/RELEASING.md`, `examples/README.md` and `scripts/check.sh`.
- Removed maintainer notes, `setup.py` and `requirements.txt` from the repository root. `validate.sh` is replaced by `scripts/check.sh`.
- Wording about the EU AI Act now follows the text of Articles 10 and 15. The report describes itself as supporting documentation, and default thresholds are described as defaults chosen by the tool.
- The evidence record has a section named `aiact_links` in place of `aiact_coverage`, with a note that the article links are the authors' reading. Metric to article links were adjusted to match.
- The Markdown report is titled "Fairness evidence report", writes pass and fail as words, and ends with a notes section that includes excluded groups and the limits of the comparison.
- The default explanation deployment is `6-luna`. The four environment variables are documented in the README.
- The app and the demo state that the example data is synthetic. The Streamlit theme is passed as command line flags, because the packaged config file was never read.
- Error messages for unreadable files, missing columns and unsuitable outcome columns were reworded.
- The CI workflow no longer runs for a `develop` branch and also checks `examples/`.

## 0.2.1

- Version number and changelog updated. There is no functional change since 0.1.0.

## 0.1.0

First release.

- Group-fairness metrics, including intersections of protected attributes.
- Fairness criterion chosen from a few plain facts about the decision.
- Two mitigations: reweighing and per-group thresholds.
- EU AI Act Art. 10 and Art. 15 evidence report (JSON and Markdown).
- CLI with `demo`, `run`, `app` and `explain`.
- Streamlit app inside the package.
- Optional plain-language explanation through Azure OpenAI (gpt-4.1-mini).
