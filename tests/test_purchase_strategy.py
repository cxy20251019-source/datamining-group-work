"""Mathematical correctness tests for staged FX purchase simulator and CVaR95."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "02_代码"))

from common.io_utils import block_bootstrap_paired_diff, compute_cvar_upper
from step06_purchase_optimization import simulate_single_window


def test_purchase_constraints_and_constant_price():
    """Verify non-negative buys, exact completion == M, and exact cost == M*S under constant price."""
    T = 60
    M = 40000.0
    const_s = 7.15
    s_sig = np.full(T, const_s)
    s_exe = np.full(T, const_s)
    ma20 = np.full(T, const_s)
    rng = np.random.default_rng(42)
    proba = rng.uniform(0.0, 1.0, size=T)

    for strat in ["B1_LumpSum", "B2_EqualDCA", "B3_MA20Rule", "M1_LogRegF3_Alert", "M2_LogRegF3_Hybrid"]:
        res = simulate_single_window(s_sig, s_exe, ma20, proba, M, strat, tau=0.5)
        assert (res["buys_fx"] >= -1e-12).all(), f"Negative purchase in {strat}"
        assert np.isclose(res["total_fx"], M, rtol=0, atol=1e-8), f"Total FX != M in {strat}"
        assert np.isclose(res["cost_cny"], M * const_s, rtol=0, atol=1e-6), f"Constant-price cost mismatch in {strat}"


def test_lumpsum_executes_only_on_deadline():
    T = 30
    M = 400000.0
    s_sig = np.linspace(0.045, 0.050, T)
    s_exe = np.linspace(0.046, 0.051, T)
    res = simulate_single_window(s_sig, s_exe, s_sig, None, M, "B1_LumpSum")
    assert np.allclose(res["buys_fx"][:-1], 0.0)
    assert np.isclose(res["buys_fx"][-1], M)
    assert np.isclose(res["cost_cny"], M * s_exe[-1])


def test_cvar_upper_boundary_weighting():
    """Verify exact boundary-weighted upper-tail CVaR95."""
    # 10 items: 1..10; alpha=0.95 -> p=0.05 -> m = 0.5 -> strictly max item = 10.0
    vals = np.arange(1.0, 11.0)
    assert np.isclose(compute_cvar_upper(vals, alpha=0.95), 10.0)
    # 30 items: 1..30; p=0.05 -> m = 1.5 -> (1*30 + 0.5*29) / 1.5 = 44.5 / 1.5 = 29.6666667
    vals30 = np.arange(1.0, 31.0)
    assert np.isclose(compute_cvar_upper(vals30, alpha=0.95), (30.0 + 0.5 * 29.0) / 1.5)


def test_block_bootstrap_paired_diff_zero_and_shift():
    a = np.linspace(100.0, 120.0, 60)
    b = a - 5.0
    res = block_bootstrap_paired_diff(a, b, block_len=10, n_boot=200, seed=42)
    assert np.isclose(res["mean_diff"], 5.0)
    assert np.isclose(res["mean_ci_lo"], 5.0) and np.isclose(res["mean_ci_hi"], 5.0)
    assert np.isclose(res["cvar95_diff"], 5.0)
