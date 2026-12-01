# Releasing

The package is published on PyPI as `MitigateYourBias`. Publishing uses PyPI Trusted Publishing, so no API tokens are stored anywhere. The workflow is `.github/workflows/publish.yml`.

## One-time setup

1. In the GitHub repository, open Settings, then Environments, and create two environments named `pypi` and `testpypi`. Required reviewers on `pypi` add a manual approval step.
2. On https://pypi.org/manage/account/publishing/ add a trusted publisher for project `MitigateYourBias`, owner `AmadeusITGroup`, repository `MitigateYourBias`, workflow `publish.yml`, environment `pypi`.
3. Do the same on https://test.pypi.org/manage/account/publishing/ with environment `testpypi`.

## Each release

1. Change the version in one place: `__version__` in `src/mitigate_your_bias/__init__.py`.
2. Move the entries under "Unreleased" in `CHANGELOG.md` to a heading with the new version.
3. Run `scripts/check.sh`, then open a pull request or push to `main`.
4. Optional dry run: in GitHub, open Actions, then Publish, then Run workflow. This uploads to TestPyPI.
5. Create a tag named `v` plus the version, and create a GitHub release from it. Publishing the release uploads to PyPI.
6. Check the result in a clean environment: `pip install MitigateYourBias && mitigate-your-bias demo`.

PyPI never accepts the same version twice, so each upload needs a new version number. The text of a published version cannot change, so fixes to the README or the metadata reach the PyPI page with the next release.

## Repository settings

The About box, topics and the private vulnerability reporting option are repository settings and cannot come from a file. The `gh repo edit` command can set the description, website and topics.
