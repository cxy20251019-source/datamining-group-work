"""Strict anti-leakage tests (GPT-6.3 Astra & DeepSeek 1214 invariants)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "02_代码"))

from common.config import CV_FOLDS, F1_COLS, FINAL_TRAIN_END, HORIZON_DAYS, INTERIM_DIR, PROCESSED_DIR, PURGE_GAP_DAYS, TEST_END, TEST_START
from common.io_utils import load_csv
from step05_risk_classification import build_fold_matrices, fit_predict_model, make_purged_split


def test_external_sources_strictly_prior_to_trading_day():
    """Assert every matched US Treasury & ECB source date is strictly < China trading day t."""
    aligned = load_csv(
        INTERIM_DIR / "aligned_fx_panel.csv",
        parse_dates=["date", "bond_source_date", "ecb_source_date"],
    )
    bond_valid = aligned.dropna(subset=["bond_source_date"])
    ecb_valid = aligned.dropna(subset=["ecb_source_date"])
    assert (bond_valid["bond_source_date"] < bond_valid["date"]).all(), "US/CN bond source date leaked into day t!"
    assert (ecb_valid["ecb_source_date"] < ecb_valid["date"]).all(), "ECB source date leaked into day t!"
    # Also verify no stale fill > 6 calendar days (1d lag + 5d tolerance)
    assert ((bond_valid["date"] - bond_valid["bond_source_date"]).dt.days <= 6).all()
    assert ((ecb_valid["date"] - ecb_valid["ecb_source_date"]).dt.days <= 6).all()


def test_purge_gap_invariant_all_folds():
    """Assert train_last_idx + PURGE_GAP_DAYS < eval_first_idx on every CV fold and final test split."""
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    all_splits = CV_FOLDS + [{"fold": 0, "train_end": FINAL_TRAIN_END, "val_start": TEST_START, "val_end": TEST_END}]
    for code in ["USD", "JPY", "EUR", "GBP"]:
        sub = df[df["currency"] == code].sort_values("date").reset_index(drop=True)
        for sp in all_splits:
            tr_df, ev_df, _ = make_purged_split(sub, sp["train_end"], sp["val_start"], sp["val_end"])
            last_tr_pos = int(sub.index[sub["date"] == tr_df["date"].max()][0])
            first_ev_pos = int(sub.index[sub["date"] == ev_df["date"].min()][0])
            assert last_tr_pos + PURGE_GAP_DAYS < first_ev_pos, f"Purge gap failed for {code} fold {sp['fold']}"


def test_future_perturbation_invariance():
    """Perturbing future 2026 prices MUST NOT change any 2022-2025 training features or predictions on earlier days."""
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    sub = df[df["currency"] == "USD"].sort_values("date").reset_index(drop=True)
    tr1, ev1, _ = make_purged_split(sub, "2024-12-31", "2025-01-01", "2025-12-31")
    X_tr1, X_ev1, _ = build_fold_matrices(tr1, ev1, "F3")
    _, p1 = fit_predict_model("LogReg", 1.0, X_tr1, tr1["y"].to_numpy(), X_ev1)

    # Corrupt all 2026 data massively
    sub_mod = sub.copy()
    mask_2026 = sub_mod["date"] >= "2026-01-01"
    sub_mod.loc[mask_2026, F1_COLS] = 999.0
    sub_mod.loc[mask_2026, "fwd_log_ret_5d"] = 5.0
    tr2, ev2, _ = make_purged_split(sub_mod, "2024-12-31", "2025-01-01", "2025-12-31")
    X_tr2, X_ev2, _ = build_fold_matrices(tr2, ev2, "F3")
    _, p2 = fit_predict_model("LogReg", 1.0, X_tr2, tr2["y"].to_numpy(), X_ev2)

    assert np.allclose(p1, p2, atol=1e-12), "Future 2026 perturbation altered 2025 predictions!"
