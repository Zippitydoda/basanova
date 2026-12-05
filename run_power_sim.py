#!/usr/bin/env python3
"""Command-line entry point for the Basilisk Spacecraft Power Model."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without editable pip install
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from spacecraft_power.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
