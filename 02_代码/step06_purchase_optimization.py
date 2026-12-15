"""Step 06: Constrained Staged FX Purchase Optimization & Out-of-Sample Simulation.

Evaluates practical RMB purchasing cost, budget overrun probability, and upper-tail
CVaR95 across all feasible rolling start dates in BOTH the 2023-2025 validation period
and the strictly isolated 2026 test period!

Execution rule (zero look-ahead bias, GPT-6.3 Astra spec):
- Given target FX amount M and deadline horizon T trading days:
- On window day i in {0, 1, ..., T-2}: signal observed at close of day t_0 + i,
  executed at next trading day's Bank of China selling rate S_{t_0 + i + 1}.
  Daily buy fraction = min(remaining_fraction, a_i / T).
- On deadline day i = T-1: buy all remaining_fraction at S_{t_0 + T}.
- Budget baseline B = S_{t_0} * M (window-start selling price * target FX amount).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import CURRENCY_SCENARIOS, RANDOM_SEED, TABLES_DIR
from common.io_utils import bootstrap_ci_mean, compute_cvar_upper, ensure_dirs, load_csv, save_csv


def simulate_single_window(
    sell_signal_day: np.ndarray,
    sell_exec_day: np.ndarray,
    ma20_signal_day: np.ndarray,
    proba_signal_day: np.ndarray | None,
    amount_fx: float,
    strategy: str,
    tau: float = 0.50,
) -> dict:
    """Simulate one T-day FX purchase window with strict next-day execution and full completion."""
    T = len(sell_signal_day)
    assert len(sell_exec_day) == T, "Execution price array must match window length T"
    remaining = 1.0
    buys_fx = np.zeros(T, dtype=float)

    for i in range(T):
        if i == T - 1:
            frac = remaining
        else:
            if strategy == "B1_LumpSum":
                a = 0.0
            elif strategy == "B2_EqualDCA":
                a = 1.0
            elif strategy == "B3_MA20Rule":
                a = 2.0 if sell_signal_day[i] <= ma20_signal_day[i] else 0.0
            elif strategy == "M1_LogRegF3_Alert":
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            elif strategy == "M2_LogRegF3_Hybrid":
                a = 0.5 + (1.5 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0)
            elif strategy == "M3_LogRegF1_Alert":
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            elif strategy == "M4_DecTreeF3_Alert":
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            frac = min(remaining, max(0.0, a / T))
        buys_fx[i] = frac * amount_fx
        remaining = max(0.0, remaining - frac)

    # Floating-point safeguard: guarantee exact sum == amount_fx
    total_fx = float(np.sum(buys_fx))
    cost_cny = float(np.sum(buys_fx * sell_exec_day))
    avg_rate = cost_cny / amount_fx
    budget_start = float(sell_signal_day[0] * amount_fx)
    oracle_min_cny = float(np.min(sell_exec_day) * amount_fx)
    return {
        "total_fx": total_fx,
        "cost_cny": cost_cny,
        "avg_rate": avg_rate,
        "budget_start_cny": budget_start,
        "rel_vs_start_bp": (cost_cny - budget_start) / budget_start * 10000.0,
        "oracle_min_cny": oracle_min_cny,
        "buys_fx": buys_fx,
    }


def evaluate_rolling_windows(
    df_cur: pd.DataFrame,
    code: str,
    window_days: int,
    amount_fx: float,
    feel_cny: float,
    tau_map: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all strategies across every feasible rolling start date in df_cur."""
    sub = df_cur.sort_values("date").dropna(subset=["sell_rate", "next_day_sell_rate", "ma_20"]).reset_index(drop=True)
    n = len(sub)
    strategies = [
        ("B1_LumpSum", None, "到期一次性购汇"),
        ("B2_EqualDCA", None, "等额分批购汇(DCA)"),
        ("B3_MA20Rule", None, "20日均线逢低规则"),
        ("M1_LogRegF3_Alert", "p_logreg_f3", "逻辑回归风险预警(F3)"),
        ("M2_LogRegF3_Hybrid", "p_logreg_f3", "风险预警+等额保底混合(F3)"),
        ("M3_LogRegF1_Alert", "p_logreg_f1", "逻辑回归风险预警(仅F1)"),
        ("M4_DecTreeF3_Alert", "p_dt_f3", "决策树风险预警(F3)"),
    ]
    tau_map = tau_map or {}

    window_rows = []
    for start_i in range(0, n - window_days + 1):
        sl = sub.iloc[start_i : start_i + window_days]
        s_sig = sl["sell_rate"].to_numpy(dtype=float)
        s_exe = sl["next_day_sell_rate"].to_numpy(dtype=float)
        ma20 = sl["ma_20"].to_numpy(dtype=float)
        start_dt = sl["date"].iloc[0]
        end_dt = sl["next_day_date"].iloc[-1] if "next_day_date" in sl.columns else sl["date"].iloc[-1]

        for strat_id, p_col, cn_label in strategies:
            proba = sl[p_col].to_numpy(dtype=float) if p_col is not None else None
            tau = tau_map.get(strat_id, 0.50)
            res = simulate_single_window(s_sig, s_exe, ma20, proba, amount_fx, strat_id, tau=tau)
            window_rows.append({
                "currency": code,
                "window_days": window_days,
                "start_date": start_dt,
                "deadline_date": end_dt,
                "strategy": strat_id,
                "strategy_cn": cn_label,
                "tau": tau,
                "cost_cny": res["cost_cny"],
                "budget_start_cny": res["budget_start_cny"],
                "rel_vs_start_bp": res["rel_vs_start_bp"],
                "overrun": int(res["cost_cny"] > res["budget_start_cny"]),
                "overrun_feel": int(res["cost_cny"] > res["budget_start_cny"] + feel_cny),
                "oracle_min_cny": res["oracle_min_cny"],
            })

    win_df = pd.DataFrame(window_rows)
    if win_df.empty:
        return win_df, pd.DataFrame()

    # Compute paired savings relative to B1_LumpSum and B2_EqualDCA for every start_date
    pivot_cost = win_df.pivot(index="start_date", columns="strategy", values="cost_cny")
    summary_rows = []
    for strat_id, _, cn_label in strategies:
        g = win_df[win_df["strategy"] == strat_id]
        costs = g["cost_cny"].to_numpy()
        save_lump = (pivot_cost["B1_LumpSum"] - pivot_cost[strat_id]).to_numpy()
        save_dca = (pivot_cost["B2_EqualDCA"] - pivot_cost[strat_id]).to_numpy()
        ci_lo, ci_hi = bootstrap_ci_mean(save_lump, n_boot=1000, seed=RANDOM_SEED)
        cvar95 = compute_cvar_upper(costs, alpha=0.95)
        lump_cvar95 = compute_cvar_upper(pivot_cost["B1_LumpSum"].to_numpy(), alpha=0.95)
        dca_cvar95 = compute_cvar_upper(pivot_cost["B2_EqualDCA"].to_numpy(), alpha=0.95)
        summary_rows.append({
            "currency": code,
            "scenario_name": CURRENCY_SCENARIOS[code]["scenario_name"],
            "amount_fx": amount_fx,
            "window_days": window_days,
            "n_windows": len(g),
            "strategy": strat_id,
            "strategy_cn": cn_label,
            "tau": float(g["tau"].iloc[0]),
            "mean_cost_cny": round(float(np.mean(costs)), 2),
            "median_cost_cny": round(float(np.median(costs)), 2),
            "std_cost_cny": round(float(np.std(costs, ddof=1)), 2) if len(costs) > 1 else 0.0,
            "mean_rel_vs_start_bp": round(float(g["rel_vs_start_bp"].mean()), 2),
            "overrun_prob_pct": round(float(g["overrun"].mean() * 100.0), 2),
            "overrun_feel_prob_pct": round(float(g["overrun_feel"].mean() * 100.0), 2),
            "cvar95_cost_cny": round(float(cvar95), 2),
            "cvar95_save_vs_lump_cny": round(float(lump_cvar95 - cvar95), 2),
            "cvar95_save_vs_dca_cny": round(float(dca_cvar95 - cvar95), 2),
            "mean_save_vs_lump_cny": round(float(np.mean(save_lump)), 2),
            "mean_save_vs_dca_cny": round(float(np.mean(save_dca)), 2),
            "save_vs_lump_ci95_lo": round(ci_lo, 2),
            "save_vs_lump_ci95_hi": round(ci_hi, 2),
            "mean_oracle_gap_cny": round(float(np.mean(costs - g["oracle_min_cny"].to_numpy())), 2),
        })

    return win_df, pd.DataFrame(summary_rows)


def main() -> None:
    ensure_dirs([TABLES_DIR])
    val_df = load_csv(TABLES_DIR / "val2023_2025_daily_signals.csv", parse_dates=["date"])
    test_df = load_csv(TABLES_DIR / "test2026_daily_signals.csv", parse_dates=["date"])

    val_summaries = []
    val_windows_all = []
    test_summaries = []
    test_windows_all = []

    for code, meta in CURRENCY_SCENARIOS.items():
        T = meta["window_days"]
        M = meta["amount_fx"]
        feel = meta["alert_cny_feel"]

        # Evaluate on 2023-2025 validation folds (diagnostic) with fixed default tau=0.50 (no test peeking!)
        v_win, v_sum = evaluate_rolling_windows(val_df[val_df["currency"] == code], code, T, M, feel)
        val_windows_all.append(v_win)
        val_summaries.append(v_sum)

        # Evaluate on strictly isolated 2026 test set with fixed tau=0.50
        t_win, t_sum = evaluate_rolling_windows(test_df[test_df["currency"] == code], code, T, M, feel)
        test_windows_all.append(t_win)
        test_summaries.append(t_sum)

    val_sum_df = pd.concat(val_summaries, ignore_index=True)
    val_win_df = pd.concat(val_windows_all, ignore_index=True)
    test_sum_df = pd.concat(test_summaries, ignore_index=True)
    test_win_df = pd.concat(test_windows_all, ignore_index=True)

    save_csv(val_sum_df, TABLES_DIR / "strategy_val2023_2025_summary.csv")
    save_csv(val_win_df, TABLES_DIR / "strategy_val2023_2025_rolling_windows.csv")
    save_csv(test_sum_df, TABLES_DIR / "strategy_test2026_summary.csv")
    save_csv(test_win_df, TABLES_DIR / "strategy_test2026_rolling_windows.csv")

    print("[Step06] Constrained FX purchase optimization completed!")
    cols = [
        "currency", "strategy", "n_windows", "mean_cost_cny", "overrun_prob_pct",
        "cvar95_cost_cny", "mean_save_vs_lump_cny", "cvar95_save_vs_lump_cny"
    ]
    print("\n=== 2026 Strictly Isolated Test Set Strategy Comparison ===")
    print(test_sum_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
