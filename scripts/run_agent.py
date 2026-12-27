#!/usr/bin/env python3
"""ShopAssist: run_agent.  See the README."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopassist.cli import agent_main  # noqa: E402

if __name__ == "__main__":
    sys.exit(agent_main())
