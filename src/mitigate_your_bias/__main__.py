"""Entry point for ``python -m mitigate_your_bias`` and the console scripts."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
