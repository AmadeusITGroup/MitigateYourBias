#!/usr/bin/env python3
"""Example 1: CV-screening shortlist (EU AI Act Annex III(4), high-risk).

Run from the repository root after ``pip install -e .``:

    python examples/hiring_screening.py

Writes ``examples/out/hiring_screening_*`` (ignored by git).
"""

from pathlib import Path

from mitigate_your_bias.cli import main

if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    raise SystemExit(main(["demo", "hiring_screening", "--out", str(out)]))
