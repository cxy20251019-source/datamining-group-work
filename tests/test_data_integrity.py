"""Unit tests verifying multi-source FX data integrity, units, and cross-source consistency."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "02_代码"))

from common.config import CURRENCY_SCENARIOS, INTERIM_DIR, PROCESSED_DIR
from common.io_utils import load_csv


def test_processed_panel_exists_and_row_range():
    path = PROCESSED_DIR / "fx_features_clean.csv"
    assert path.is_file(), "Clean feature panel missing; run step02 first."
    df = load_csv(path, parse_dates=["date"])
    assert set(df["currency"].unique()) == set(CURRENCY_SCENARIOS.keys())
    # Each currency has ~1,400 trading days (2022-2026); 4 currencies total ~5,600 rows
    assert 2000 <= len(df) <= 6000, f"Unexpected panel size: {len(df)}"


def test_unit_normalization_and_bid_ask_order():
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    # USD ~ 6-8 CNY/USD, JPY ~ 0.04-0.06 CNY/JPY, EUR ~ 7-9, GBP ~ 8-10
    bounds = {
        "USD": (5.5, 8.5),
        "JPY": (0.035, 0.070),
        "EUR": (6.5, 9.5),
        "GBP": (7.5, 11.0),
    }
    for code, (lo, hi) in bounds.items():
        sub = df[df["currency"] == code].dropna(subset=["sell_rate", "buy_rate"])
        assert (sub["sell_rate"] >= lo).all() and (sub["sell_rate"] <= hi).all(), f"{code} unit scaling out of bounds"
        assert (sub["sell_rate"] >= sub["buy_rate"]).all(), f"{code} has sell_rate < buy_rate"


def test_cross_source_validation_consistency():
    cv = load_csv(INTERIM_DIR / "cross_source_validation.csv")
    assert len(cv) == 4
    # Median relative discrepancy between PBOC mid and ECB official cross rate must stay < 1.0%
    assert (cv["mid_vs_ecb_median_pct"] < 1.0).all(), "Cross-source median discrepancy unexpectedly high!"
    # Bank of China selling rate should carry a positive retail markup on average
    assert (cv["retail_markup_median_bp"] > 0).all(), "Expected positive BOC retail markup over ECB reference"
