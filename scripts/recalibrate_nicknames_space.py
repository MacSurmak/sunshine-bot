"""Thin CLI wrapper to recalibrate `data/nicknames_space.npz` in place.

Usage:
    python3 scripts/recalibrate_nicknames_space.py --dry-run
    python3 scripts/recalibrate_nicknames_space.py
"""

from __future__ import annotations

import sys

from bot_core.infrastructure.nicknames.recalibrate import main

if __name__ == "__main__":
    sys.exit(main())
