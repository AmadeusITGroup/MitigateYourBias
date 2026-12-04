#!/usr/bin/env python3
"""Example 2: travel assistant that decides who gets proactive help (not high-risk, Art. 95).

Run from the repository root after ``pip install -e .``:

    python examples/travel_assistant.py

Writes ``examples/out/travel_assistant_*`` (ignored by git).
"""

from pathlib import Path

from mitigate_your_bias.cli import main

if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    raise SystemExit(main(["demo", "travel_assistant", "--out", str(out)]))
