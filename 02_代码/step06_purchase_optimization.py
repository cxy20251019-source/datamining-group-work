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
from common.calibration import prior_calibration
from common.config import CURRENCY_SCENARIOS, RANDOM_SEED, TABLES_DIR
from common.io_utils import bootstrap_ci_mean, compute_cvar_upper, ensure_dirs, load_csv, save_csv


def validate_m3_signals(signals: pd.DataFrame) -> None:
    """Reject stale or substituted Platt probabilities, including inverted ranks."""
    expected = prior_calibration(signals["p_logreg_f3"], signals["train_base_rate"])
    if not np.allclose(signals["p_logreg_f3_cal"], expected, rtol=1e-12, atol=1e-14):
        raise ValueError("M3 requires training-prior correction of raw F3 probabilities. Rerun step05.")


def simulate_single_window(
    sell_signal_day: np.ndarray,
    sell_exec_day: np.ndarray,
    ma20_signal_day: np.ndarray,
    proba_signal_day: np.ndarray | None,
    amount_fx: float,
    strategy: str,
    tau: float = 0.50,
    train_base_rate: float | np.ndarray | None = None,
) -> dict:
    """Simulate one T-day FX purchase window with strict next-day execution and full completion."""
    T = len(sell_signal_day)
    assert len(sell_exec_day) == T, "Execution price array must match window length T"
    remaining = 1.0
    buys_fx = np.zeros(T, dtype=float)

    dynamic = strategy == "M3_DynamicRiskBudget"
    if dynamic:
        if proba_signal_day is None or train_base_rate is None:
            raise ValueError("M3 requires calibrated probabilities and training event rates")
        rates = np.broadcast_to(train_base_rate, (T,))
        neutral_path = True

    for i in range(T):
        # Keep the exact 1/T representation even on the last equal installment.
        if strategy == "B2_EqualDCA" or (dynamic and neutral_path and i == T - 1):
            frac = 1.0 / T
        elif i == T - 1:
            frac = remaining
        elif dynamic:
            n = T - i
            p, q = proba_signal_day[i], rates[i]
            if not (0 <= p <= 1 and 0 <= q <= 1):
                raise ValueError("Invalid probability or training base rate")
            # At p=q=0 take the neutral limit. Match B2 bit for bit while
            # the entire observed prefix is neutral, without reading ahead.
            neutral_path = neutral_path and p == q
            tilt = (p - q) / (p + q) if p + q else 0.0
            a = 1.0 if neutral_path else T * remaining / n * (1 + (n - 1) / (T - 1) * tilt)
            frac = min(remaining, max(0.0, a / T))
        else:
            if strategy == "B1_LumpSum":
                a = 0.0
            elif strategy == "B3_MA20Rule":
                a = 2.0 if sell_signal_day[i] <= ma20_signal_day[i] else 0.0
            elif strategy == "M1_LogRegF3_Alert":
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            elif strategy == "M2_LogRegF3_Hybrid":
                a = 0.5 + (1.5 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0)
            elif strategy in ("M3_LogRegF1_Alert", "M5_LogRegF1_Alert"):
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            elif strategy == "M4_DecTreeF3_Alert":
                a = 2.0 if (proba_signal_day is not None and proba_signal_day[i] >= tau) else 0.0
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            frac = min(remaining, max(0.0, a / T))
        buys_fx[i] = frac * amount_fx
        remaining = max(0.0, remaining - frac)

    # Use the same reduction for the rolling table and the replay endpoint.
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
    max_deadline_date: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all strategies across every feasible rolling start date in df_cur."""
    sub = df_cur.sort_values("date").dropna(subset=["sell_rate", "next_day_sell_rate", "ma_20"]).reset_index(drop=True)
    if max_deadline_date is not None:
        # Never substitute the last signal date for the actual execution date.
        if "next_day_date" not in sub:
            raise ValueError("A deadline cut requires next_day_date")
        sub = sub[pd.to_datetime(sub["next_day_date"]) <= pd.Timestamp(max_deadline_date)]
    n = len(sub)
    strategies = [
        ("B1_LumpSum", None, "到期一次性购汇"),
        ("B2_EqualDCA", None, "等额分批购汇(DCA)"),
        ("B3_MA20Rule", None, "20日均线逢低规则"),
        ("M1_LogRegF3_Alert", "p_logreg_f3", "逻辑回归风险预警(F3)"),
        ("M2_LogRegF3_Hybrid", "p_logreg_f3", "风险预警+等额保底混合(F3)"),
        ("M4_DecTreeF3_Alert", "p_dt_f3", "决策树风险预警(F3)"),
        ("M5_LogRegF1_Alert", "p_logreg_f1", "逻辑回归风险预警(仅F1)"),
    ]
    # Older daily files can still be evaluated without synthesizing M3 inputs.
    has_cal = {"p_logreg_f3_cal", "train_base_rate"}.issubset(sub.columns)
    if has_cal:
        validate_m3_signals(sub)
        strategies.insert(5, ("M3_DynamicRiskBudget", "p_logreg_f3_cal", "动态风险预算"))
    tau_map = dict(tau_map or {})
    if "M3_LogRegF1_Alert" in tau_map:
        tau_map.setdefault("M5_LogRegF1_Alert", tau_map["M3_LogRegF1_Alert"])

    window_rows = []
    for start_i in range(0, n - window_days + 1):
        sl = sub.iloc[start_i : start_i + window_days]
        s_sig = sl["sell_rate"].to_numpy(dtype=float)
        s_exe = sl["next_day_sell_rate"].to_numpy(dtype=float)
        ma20 = sl["ma_20"].to_numpy(dtype=float)
        start_dt = sl["date"].iloc[0]
        end_dt = sl["next_day_date"].iloc[-1] if "next_day_date" in sl.columns else sl["date"].iloc[-1]

        base = sl["train_base_rate"].to_numpy(float) if has_cal else None
        for strat_id, p_col, cn_label in strategies:
            proba = sl[p_col].to_numpy(dtype=float) if p_col is not None else None
            tau = tau_map.get(strat_id, 0.50)
            res = simulate_single_window(s_sig, s_exe, ma20, proba, amount_fx, strat_id, tau=tau, train_base_rate=base)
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


def replay_extreme_window(signals: pd.DataFrame, windows: pd.DataFrame, period: str) -> pd.DataFrame:
    """Select one USD case by B1 alone, then replay all four rules day by day."""
    usd = CURRENCY_SCENARIOS["USD"]
    amount, horizon = usd["amount_fx"], usd["window_days"]
    b1 = windows[(windows.currency == "USD") & (windows.strategy == "B1_LumpSum")
                 & (windows.window_days == horizon)]
    if period == "val2023_2025":
        b1 = b1[pd.to_datetime(b1.deadline_date) <= pd.Timestamp("2025-12-31")]
        case = b1.loc[b1.rel_vs_start_bp.idxmax()]
    elif period == "test2026":
        case = b1.loc[b1.rel_vs_start_bp.idxmin()]
    else:
        raise ValueError(f"Unknown period: {period}")
    sl = signals[(signals.currency == "USD") & (signals.date >= case.start_date)]
    sl = sl.sort_values("date").dropna(subset=["sell_rate", "next_day_sell_rate", "ma_20"]).head(horizon)
    if len(sl) != horizon or pd.Timestamp(sl.next_day_date.iloc[-1]) != pd.Timestamp(case.deadline_date):
        raise ValueError("Replay and rolling window dates disagree")
    validate_m3_signals(sl)
    execution = sl.next_day_sell_rate.to_numpy(float)
    raw, cal = sl.p_logreg_f3.to_numpy(float), sl.p_logreg_f3_cal.to_numpy(float)
    base = sl.train_base_rate.to_numpy(float)
    frames = []
    for strategy in ("B1_LumpSum", "B2_EqualDCA", "M1_LogRegF3_Alert", "M3_DynamicRiskBudget"):
        res = simulate_single_window(
            sl.sell_rate.to_numpy(float), execution, sl.ma_20.to_numpy(float),
            cal if strategy == "M3_DynamicRiskBudget" else raw, amount, strategy, train_base_rate=base,
        )
        buys = res["buys_fx"]
        total, cost = np.cumsum(buys), np.cumsum(buys * execution)
        total[-1], cost[-1] = res["total_fx"], res["cost_cny"]
        frames.append(pd.DataFrame({
            "currency": "USD", "period": period, "strategy": strategy, "start_date": case.start_date,
            "day_idx": np.arange(horizon), "signal_date": sl.date.to_numpy(), "exec_date": sl.next_day_date.to_numpy(),
            "sell_rate_exec": execution, "p_raw": raw, "p_cal": cal, "train_base_rate": base,
            "buy_frac": buys / amount, "buy_fx": buys, "cum_frac": total / amount, "cum_cost_cny": cost,
            "avg_rate": np.divide(cost, total, out=np.full(horizon, np.nan), where=total > 0),
        }))
    return pd.concat(frames, ignore_index=True)


def evaluate_erm_policy_selection(val_sum_df: pd.DataFrame, test_sum_df: pd.DataFrame) -> pd.DataFrame:
    """Select by validation J only. Positive test savings mean baseline J minus policy J."""
    policies = [
        "B1_LumpSum", "B2_EqualDCA", "B3_MA20Rule",
        "M1_LogRegF3_Alert", "M2_LogRegF3_Hybrid", "M3_DynamicRiskBudget",
    ]
    keys = ["currency", "strategy"]
    metrics = ["mean_cost_cny", "cvar95_cost_cny"]
    index = pd.MultiIndex.from_product([val_sum_df["currency"].unique(), policies], names=keys)

    def candidates(summary: pd.DataFrame) -> pd.DataFrame:
        costs = summary.set_index(keys).reindex(index)[metrics]
        if not np.isfinite(costs.to_numpy()).all():
            raise ValueError("ERM requires finite costs for all six policies in both periods")
        return costs

    val, test = candidates(val_sum_df), candidates(test_sum_df)
    frames = []
    for risk in (0.0, 0.5, 1.0, 2.0):
        scores = pd.DataFrame({"lambda": risk}, index=index)
        for period, costs in (("val", val), ("test", test)):
            # Step 06 costs are in cents. Half-cent precision covers the entire lambda grid.
            objective = (costs["mean_cost_cny"] + risk * costs["cvar95_cost_cny"]).round(3)
            scores[f"{period}_j_lambda"] = objective
            scores[f"{period}_rank"] = objective.groupby(level="currency").rank(method="min").astype(int)
        # Break validation ties in the fixed candidate order, independent of test ranks.
        winners = scores["val_j_lambda"].groupby(level="currency").idxmin()
        scores["is_val_optimal"] = index.isin(winners)
        for baseline in policies[:2]:
            ref = scores["test_j_lambda"].xs(baseline, level="strategy")
            savings = scores["test_j_lambda"].rsub(ref, level="currency")
            scores[f"test_j_save_vs_{baseline[:2].lower()}_cny"] = savings.round(3)
        frames.append(scores.reset_index())
    return pd.concat(frames, ignore_index=True)


def yearly_walkforward(windows: pd.DataFrame) -> pd.DataFrame:
    """Group existing windows by start year, retaining cross-year executions."""
    strategies = ["B1_LumpSum", "B2_EqualDCA", "M1_LogRegF3_Alert", "M3_DynamicRiskBudget"]
    costs = windows.pivot(index=["currency", "start_date"], columns="strategy", values="cost_cny")[strategies]
    if costs.isna().any().any():
        raise ValueError("Missing paired strategy cost for a rolling window")
    rows = []
    for (currency, year), group in costs.groupby(["currency", costs.index.get_level_values("start_date").year]):
        dca = group["B2_EqualDCA"]
        dca_cvar = compute_cvar_upper(dca, alpha=0.95)
        for strategy, values in group.items():
            cvar = compute_cvar_upper(values, alpha=0.95)
            rows.append(dict(
                currency=currency, year=year, strategy=strategy, n_windows=len(values),
                mean_cost_cny=round(float(values.mean()), 2),
                cvar95_cost_cny=round(float(cvar), 2),
                mean_save_vs_dca_cny=round(float((dca - values).mean()), 2),
                cvar95_save_vs_dca_cny=round(float(dca_cvar - cvar), 2),
            ))
    return pd.DataFrame(rows)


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
        v_win, v_sum = evaluate_rolling_windows(
            val_df[val_df["currency"] == code], code, T, M, feel, max_deadline_date="2025-12-31"
        )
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
    save_csv(evaluate_erm_policy_selection(val_sum_df, test_sum_df), TABLES_DIR / "strategy_erm_j_lambda.csv")

    replay = pd.concat([
        replay_extreme_window(val_df, val_win_df, "val2023_2025"),
        replay_extreme_window(test_df, test_win_df, "test2026"),
    ], ignore_index=True)
    save_csv(replay, TABLES_DIR / "case_replay_daily.csv")
    yearly = yearly_walkforward(pd.concat([val_win_df, test_win_df], ignore_index=True))
    save_csv(yearly, TABLES_DIR / "strategy_yearly_walkforward.csv")

    print("[Step06] Constrained FX purchase optimization completed!")
    cols = [
        "currency", "strategy", "n_windows", "mean_cost_cny", "overrun_prob_pct",
        "cvar95_cost_cny", "mean_save_vs_lump_cny", "cvar95_save_vs_lump_cny"
    ]
    print("\n=== 2026 Strictly Isolated Test Set Strategy Comparison ===")
    print(test_sum_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
