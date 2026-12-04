#!/usr/bin/env bash
# Runs the same checks as the CI workflow: lint, format check, tests and a package build.
# Run it from the repository root inside a virtual environment where
# `pip install -e ".[dev]"` has been done.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Running ruff..."
ruff check src tests examples

echo "Running black..."
black --check -q src tests examples

echo "Running tests..."
pytest -q

echo "Building the package..."
rm -rf dist build
python -m build --quiet
twine check dist/*
rm -rf dist build

echo "All checks passed."
