"""Regression tests for fold isolation, probability scoring and next-day execution."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_代码"))
from common.config import F1_COLS, F3_MACRO_COLS, PROCESSED_DIR, TABLES_DIR, VALIDATION_DIR
from common.io_utils import load_csv
from step04_regime_clustering import fit_gmm_soft_features
from common.calibration import prior_calibration
from step05_risk_classification import build_fold_matrices, compute_calibration_diagnostics, fit_platt, make_purged_split
from step06_purchase_optimization import evaluate_rolling_windows, simulate_single_window


def test_gmm_train_only():
    panel = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    train, hold, _ = make_purged_split(panel[panel.currency == "USD"], "2024-12-31", "2025-01-01", "2025-12-31")
    x, z, names = build_fold_matrices(train, hold, "F3g")
    modified = hold.copy()
    modified.loc[modified.index[20:], F1_COLS + F3_MACRO_COLS] = 100
    x2, z2, _ = build_fold_matrices(train, modified, "F3g")
    np.testing.assert_allclose(x, x2, atol=1e-12)
    np.testing.assert_allclose(z[:20], z2[:20], atol=1e-12)
    scaler = StandardScaler().fit(train[F1_COLS])
    model, p, pe, order = fit_gmm_soft_features(scaler.transform(train[F1_COLS]),
                                                scaler.transform(hold[F1_COLS]), scaler)
    assert model.covariance_type == "diag"
    assert (np.diff(model.means_[order, F1_COLS.index("vol_20d")]) >= 0).all()
    np.testing.assert_allclose(x[:, 7:10], p, atol=1e-10)
    np.testing.assert_allclose(z[:, 7:10], pe, atol=1e-10)
    np.testing.assert_allclose(pe.sum(axis=1), 1)
    odds = np.log((pe[:, 2] + 1e-4) / (pe[:, 0] + 1e-4))
    np.testing.assert_allclose(z[1:, names.index("d1_gmm_log_odds_hl")], np.diff(odds), atol=1e-10)


def test_calibration_metrics_and_bounds():
    y = np.array([0, 0, 1, 1])
    perfect = compute_calibration_diagnostics(y, y, 0.5)
    assert perfect["brier"] == perfect["ece"] == perfect["reliability"] == 0
    assert perfect["resolution"] == perfect["uncertainty"] == perfect["brier_ref"] == 0.25
    assert perfect["bss"] == 1
    shifted = compute_calibration_diagnostics(y, np.full(4, 0.4), 0.2)
    assert shifted["brier_ref_train"] == pytest.approx(0.34)
    assert shifted["bss_train"] == pytest.approx(1 - 0.26 / 0.34)
    assert shifted["bss_test"] == pytest.approx(1 - 0.26 / 0.25)
    assert np.isnan(shifted["cal_slope"])
    assert np.isnan(compute_calibration_diagnostics([0, 0], [0.1, 0.2], 0.2)["bss_test"])
    m = compute_calibration_diagnostics(y, [0.25, 0.25, 0.75, 0.75], np.full(4, 0.5))
    assert m["brier"] == m["reliability"] - m["resolution"] + m["uncertainty"] == 0.0625
    assert m["ece"] == 0.25 and m["bss"] == 0.75
    assert np.isnan(compute_calibration_diagnostics(y, y, y)["bss"])
    for period in ("val2023_2025", "test2026"):
        daily = load_csv(TABLES_DIR / f"{period}_daily_signals.csv")
        for key in ("p_logreg_f3", "p_logreg_f3g"):
            raw = daily[key]
            for suffix in ("_cal", "_platt_unconstrained", "_platt_pos"):
                assert daily[key + suffix].between(0, 1).all()
            np.testing.assert_allclose(daily[key + "_cal"], expit(logit(raw) + logit(daily.train_base_rate)),
                                       atol=1e-14, rtol=1e-12)
        boot = load_csv(VALIDATION_DIR / f"sens_block_bootstrap_{period.removeprefix('test')}.csv")
        for _, group in boot.groupby("currency"):
            assert len(group) == 8
            for col in ("mean_p", "cvar95_p"):
                assert group[col].between(1 / 1001, 1).all()
                np.testing.assert_allclose(group[col + "_holm"], multipletests(group[col], method="holm")[1])


def test_prior_calibration_strictly_monotonic():
    raw = np.array([0.35, 0.1, 0.8, 0.2, 0.99, 0.6, 0.5, 0.01])
    y = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    for q in (0.02, 0.2, 0.5, 0.85):
        cal = prior_calibration(raw, q)
        assert (np.diff(cal[raw.argsort()]) > 0).all()
        assert spearmanr(raw, cal).statistic == pytest.approx(1.0)
        assert roc_auc_score(y, raw) == roc_auc_score(y, cal)
        assert average_precision_score(y, raw) == average_precision_score(y, cal)
        assert cal[raw == 0.5].item() == q
    a, b = fit_platt(logit(raw), y)
    assert a < 0 < fit_platt(logit(raw), y, positive=True)[0]
    signals = pd.DataFrame(dict(date=pd.date_range("2024-01-01", periods=len(raw)),
                                sell_rate=7., next_day_sell_rate=7., ma_20=7.,
                                p_logreg_f3=raw, p_logreg_f3_cal=expit(a * logit(raw) + b),
                                train_base_rate=0.2))
    with pytest.raises(ValueError, match="M3 requires training-prior"):
        evaluate_rolling_windows(signals, "USD", len(raw), 40000, 2900)


def test_m3_neutral_equals_b2_exact():
    for T in (1, 30, 45, 60, 90, 120):
        prices = np.linspace(7., 7.2, T)
        q = np.linspace(0.18, 0.21, T)
        b2 = simulate_single_window(prices, prices, prices, None, 1., "B2_EqualDCA")
        m3 = simulate_single_window(prices, prices, prices, q, 1., "M3_DynamicRiskBudget", train_base_rate=q)
        np.testing.assert_array_equal(m3["buys_fx"], b2["buys_fx"])
        np.testing.assert_array_equal(m3["buys_fx"], np.full(T, 1 / T))
        assert b2["cost_cny"] == m3["cost_cny"]


def test_m3_dynamic_invariants():
    rate = np.full(60, 7.15)
    q = np.full(60, 0.2)
    amount = 40000
    def simulate(p, execution=rate, base=q):
        return simulate_single_window(rate, execution, rate, p, amount, "M3_DynamicRiskBudget",
                                      train_base_rate=base)

    equal = simulate_single_window(rate, rate, rate, None, amount, "B2_EqualDCA")
    np.testing.assert_array_equal(simulate(q)["buys_fx"], equal["buys_fx"])
    p = np.linspace(0, 1, 60)
    result = simulate(p)
    buys = result["buys_fx"]
    assert (buys >= 0).all() and np.isclose(buys.sum(), amount, atol=1e-8, rtol=0)
    assert np.isclose(result["cost_cny"], amount * rate[0], atol=1e-7, rtol=0)
    assert buys[0] == 0
    today = 18
    choices = []
    for value in (0., 0.2, 0.5, 1.):
        changed = p.copy()
        changed[today] = value
        choices.append(simulate(changed)["buys_fx"][today])
    assert (np.diff(choices) > 0).all()
    remaining = 1 - buys[:today].sum() / amount
    expected = remaining / 42 * (1 + 41 / 59 * (p[today] - 0.2) / (p[today] + 0.2))
    np.testing.assert_allclose(buys[today], amount * expected)
    other_p, other_q, other_exec = p.copy(), q.copy(), rate.copy()
    other_p[19:], other_q[19:], other_exec[18:] = 1, 0.8, 123
    np.testing.assert_array_equal(simulate(other_p, other_exec, other_q)["buys_fx"][:19], buys[:19])


def test_case_replay_alignment():
    replay = load_csv(TABLES_DIR / "case_replay_daily.csv", parse_dates=["signal_date", "exec_date"])
    assert len(replay) == 2 * 4 * 60
    for period in ("val2023_2025", "test2026"):
        windows = load_csv(TABLES_DIR / f"strategy_{period}_rolling_windows.csv", parse_dates=["deadline_date"])
        usd = windows[windows.currency == "USD"]
        b1 = usd[usd.strategy == "B1_LumpSum"]
        i = b1.rel_vs_start_bp.idxmax() if period.startswith("val") else b1.rel_vs_start_bp.idxmin()
        start = b1.loc[i, "start_date"]
        daily = replay[replay.period == period]
        assert set(daily.start_date) == {start}
        assert set(daily.strategy) == {"B1_LumpSum", "B2_EqualDCA", "M1_LogRegF3_Alert", "M3_DynamicRiskBudget"}
        for strategy, g in daily.groupby("strategy"):
            row = usd[(usd.start_date == start) & (usd.strategy == strategy)].iloc[0]
            np.testing.assert_array_equal(g.day_idx, np.arange(60))
            np.testing.assert_array_equal(g.exec_date.values[:-1], g.signal_date.values[1:])
            assert g.exec_date.iloc[-1] == row.deadline_date
            assert g.cum_cost_cny.iloc[-1] == row.cost_cny
            np.testing.assert_allclose(g.cum_cost_cny, (g.buy_fx * g.sell_rate_exec).cumsum())
            assert np.isclose(g.cum_frac.iloc[-1], 1) and np.isclose(g.buy_fx.sum(), 40000)
            assert np.isclose(g.avg_rate.iloc[-1], row.cost_cny / 40000)


def test_val_window_no_2026_crossing():
    windows = load_csv(TABLES_DIR / "strategy_val2023_2025_rolling_windows.csv", parse_dates=["deadline_date"])
    assert windows.deadline_date.le("2025-12-31").all()
    signals = load_csv(TABLES_DIR / "val2023_2025_daily_signals.csv", parse_dates=["date", "next_day_date"])
    usd = signals[signals.currency == "USD"].tail(62)
    assert usd.next_day_date.max().year == 2026
    subset, _ = evaluate_rolling_windows(usd, "USD", 60, 40000, 2900, max_deadline_date="2025-12-31")
    assert subset.deadline_date.max() == usd.next_day_date[usd.next_day_date.dt.year == 2025].max()
    assert subset.start_date.nunique() == (usd.next_day_date.dt.year == 2025).sum() - 59
