#!/bin/bash
# Pre-push validation script for MitigateYourBias
set -e

echo "Validating MitigateYourBias repository..."
echo ""

echo "- Checking Python version..."
python3 --version

echo ""
echo "- Checking package installation..."
pip install -e ".[dev]" -q
echo "   Package installed successfully"

echo ""
echo "- Checking CLI command..."
mitigate-your-bias --version
python3 -m mitigate_your_bias --help > /dev/null
echo "   CLI works"

echo ""
echo "- Checking Python imports..."
python3 -c "from mitigate_your_bias import detect_bias, mitigate_and_assess, to_markdown; print('   All imports successful')"

echo ""
echo "- Checking the packaged Streamlit app..."
python3 - <<'PY'
import pathlib
import mitigate_your_bias
root = pathlib.Path(mitigate_your_bias.__file__).parent / "webapp"
assert (root / "app.py").is_file(), "webapp/app.py missing"
assert (root / ".streamlit" / "config.toml").is_file(), "streamlit config missing"
print("   webapp/app.py and .streamlit/config.toml found")
PY

echo ""
echo "- Checking for sensitive files..."
if [ -f ".env" ]; then
    echo "   WARNING: .env file exists (it must be ignored by git)"
    if git check-ignore .env > /dev/null 2>&1; then
        echo "   .env is properly ignored by git"
    else
        echo "   ERROR: .env file is NOT ignored by git!"
        exit 1
    fi
fi

echo ""
echo "- Checking for placeholder values..."
if grep -rn "yourusername" . --include="*.py" --include="*.md" --include="*.toml" --include="*.yml" 2>/dev/null; then
    echo "   ERROR: Found 'yourusername' placeholders!"
    exit 1
fi
if grep -rn "your-api-key" . --include="*.py" --include="*.md" 2>/dev/null; then
    echo "   ERROR: Found 'your-api-key' placeholders in code or docs!"
    exit 1
fi
echo "   No placeholders found"

echo ""
echo "- Checking required files..."
required_files=(
    "README.md"
    "QUICK_START.md"
    "CHANGELOG.md"
    "RELEASING.md"
    "LICENSE"
    "setup.py"
    "pyproject.toml"
    "MANIFEST.in"
    "requirements.txt"
    ".env.example"
    ".gitignore"
    ".github/workflows/ci.yml"
    ".github/workflows/publish.yml"
)
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "   ok $file"
    else
        echo "   Missing: $file"
        exit 1
    fi
done

echo ""
echo "- Checking repository URLs..."
if grep -q "AmadeusITGroup/MitigateYourBias" pyproject.toml; then
    echo "   pyproject.toml has the correct repository URL"
else
    echo "   pyproject.toml has an incorrect repository URL"
    exit 1
fi

echo ""
echo "- Running lint and tests..."
ruff check src tests examples
black --check -q src tests examples
pytest -q

echo ""
echo "=================================="
echo "All validation checks passed!"
echo "=================================="
echo ""
echo "Ready for you to push (see GITHUB_SETUP.md):"
echo "  git add ."
echo "  git commit -m 'feat: initial release'"
echo "  git push -u origin main"
echo ""
