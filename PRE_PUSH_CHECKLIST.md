# Pre-push checklist

Your list, in order. Tick each box before you push.

- [ ] `./validate.sh` ends with "All validation checks passed".
- [ ] `git status` shows no `.env`, no `dist/`, no `build/`, no `mitigate_report/`, no `examples/out/`.
- [ ] `git check-ignore .env` prints `.env`.
- [ ] `.env.example` holds only placeholders (no real key, no real endpoint).
- [ ] `grep -rn "AZURE_OPENAI_API_KEY=" --include="*.md" --include="*.py" --include="*.yml" .` finds nothing with a real value.
- [ ] LICENSE is Apache-2.0. The old project was MIT, so confirm you want the change.
- [ ] `pyproject.toml` has the right authors and the URLs point to `https://github.com/AmadeusITGroup/MitigateYourBias`.
- [ ] Version is `0.1.0` in `src/mitigate_your_bias/__init__.py` (the only place) and CHANGELOG.md matches.
- [ ] `pytest -q` passes, and `ruff check src tests` and `black --check src tests` are clean.
- [ ] The workflows in `.github/workflows/` contain no tokens. `publish.yml` uses Trusted Publishing only.
- [ ] GitHub environments `pypi` and `testpypi` exist (Settings > Environments).
- [ ] PyPI and TestPyPI pending publishers are set up (see RELEASING.md).
- [ ] About box set (see GITHUB_SETUP.md).

Then: `git add .`, `git commit`, `git push -u origin main`.
