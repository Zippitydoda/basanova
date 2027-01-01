"""Shared low-level DataFrame cell parsing helpers for dashboard table modules."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def clean_optional_str(val: Any) -> str:
    """Return a stripped string, converting None/NaN values to an empty string."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return ""
    return str(val).strip()


def parse_bool_flag(val: Any) -> bool:
    """Parse a DataFrame checkbox cell into a strict Python bool."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return bool(val)
