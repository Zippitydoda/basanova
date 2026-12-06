#!/usr/bin/env python3
"""Streamlit entry point for the interactive dashboard (`streamlit run app.py`)."""

from __future__ import annotations

from spacecraft_power.dashboard import run_dashboard

if __name__ == "__main__":
    run_dashboard()
