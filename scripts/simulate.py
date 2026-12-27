#!/usr/bin/env python3
"""ShopAssist: simulate.  See the README."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopassist.cli import simulate_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(simulate_main())
