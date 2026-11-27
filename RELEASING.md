# Releasing to PyPI

The package is published as `MitigateYourBias`. Publishing uses PyPI Trusted Publishing, so there are no API tokens anywhere. All of this is done by hand on pypi.org and github.com.

## One-time setup

1. In the GitHub repo, go to Settings > Environments and create two environments: `pypi` and `testpypi`. Add required reviewers to `pypi` if you want a manual gate.
2. On https://pypi.org/manage/account/publishing/ add a pending publisher: project `MitigateYourBias`, owner `AmadeusITGroup`, repository `MitigateYourBias`, workflow `publish.yml`, environment `pypi`.
3. Do the same on https://test.pypi.org/manage/account/publishing/ with environment `testpypi`.

The first upload needs these pending publishers, because the project does not exist on PyPI yet.

## Each release

1. Change the version in one place: `__version__` in `src/mitigate_your_bias/__init__.py`.
2. Add an entry to `CHANGELOG.md`.
3. Run `./validate.sh`, then commit and push to `main`.
4. Optional dry run: Actions > Publish > Run workflow. This uploads to TestPyPI.
5. Tag and release: `git tag v0.1.0 && git push origin v0.1.0`, then create a GitHub release from that tag. Publishing the release uploads to PyPI.
6. Check it from a clean environment: `pip install MitigateYourBias && mitigate-your-bias demo`.

PyPI never accepts the same version twice, so bump the version for every upload.
