"""Step 07: Comprehensive Sensitivity & Robustness Verification.

Implements the complete sensitivity & robustness grid (DeepSeek 1214 & GLM-5.4 specs):
1. Purchase horizon sensitivity: T in {30, 45, 60, 90, 120} trading days
2. Alert threshold sensitivity: tau in {0.10, 0.20, ..., 0.90} (classification + cost curves)
3. Target definition sensitivity: horizon h in {5, 10} x quantile q in {0.70, 0.80, 0.90}
4. Rolling start-date distribution & 1,000x Bootstrap 95% CI on 2026 test period
5. ECB vs BOC +/-1 day timezone shift stability test (for Defense Q&A #1)
6. Paired block bootstrap at L=T and fixed lengths 10 and 30
7. Weekday-only signal and execution calendar, with annual quote counts
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import (
    CURRENCY_SCENARIOS,
    FINAL_TRAIN_END,
    INTERIM_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    TABLES_DIR,
    TEST_END,
    TEST_START,
    VALIDATION_DIR,
)
from common.io_utils import block_bootstrap_paired_diff, bootstrap_ci_mean, compute_cvar_upper, ensure_dirs, load_csv, save_csv
from step05_risk_classification import build_fold_matrices, evaluate_predictions, fit_predict_model, make_purged_split
from step06_purchase_optimization import evaluate_rolling_windows


def run_window_sensitivity(test_sig: pd.DataFrame) -> pd.DataFrame:
    """Test purchase horizon T in {30, 45, 60, 90, 120} trading days across all 4 currencies."""
    rows = []
    for code, meta in CURRENCY_SCENARIOS.items():
        sub = test_sig[test_sig["currency"] == code]
        for T in [30, 45, 60, 90, 120]:
            _, s_df = evaluate_rolling_windows(sub, code, T, meta["amount_fx"], meta["alert_cny_feel"])
            if not s_df.empty:
                keep = s_df[s_df["strategy"].isin(["B1_LumpSum", "B2_EqualDCA", "M1_LogRegF3_Alert", "M2_LogRegF3_Hybrid", "M3_DynamicRiskBudget"])]
                rows.append(keep)
    return pd.concat(rows, ignore_index=True)


def run_threshold_sensitivity(test_sig: pd.DataFrame) -> pd.DataFrame:
    """Scan probability threshold tau in {0.10, 0.20, ..., 0.90} for LogReg F3."""
    rows = []
    taus = [round(x, 2) for x in np.arange(0.10, 0.95, 0.10)]
    for code, meta in CURRENCY_SCENARIOS.items():
        sub = test_sig[test_sig["currency"] == code].copy()
        eval_labeled = sub.dropna(subset=["y_true_5d"])
        y_true = eval_labeled["y_true_5d"].astype(int).to_numpy()
        p_pred = eval_labeled["p_logreg_f3"].to_numpy()

        for tau in taus:
            cls_m = evaluate_predictions(y_true, p_pred, threshold=tau)
            _, cost_df = evaluate_rolling_windows(
                sub,
                code,
                meta["window_days"],
                meta["amount_fx"],
                meta["alert_cny_feel"],
                tau_map={"M1_LogRegF3_Alert": tau, "M2_LogRegF3_Hybrid": tau},
            )
            m1 = cost_df[cost_df["strategy"] == "M1_LogRegF3_Alert"].iloc[0]
            m2 = cost_df[cost_df["strategy"] == "M2_LogRegF3_Hybrid"].iloc[0]
            rows.append({
                "currency": code,
                "tau": tau,
                "alert_rate": round(cls_m["alert_rate"], 4),
                "precision": round(cls_m["precision"], 4),
                "recall": round(cls_m["recall"], 4),
                "f1": round(cls_m["f1"], 4),
                "m1_mean_cost_cny": m1["mean_cost_cny"],
                "m1_cvar95_cny": m1["cvar95_cost_cny"],
                "m1_overrun_pct": m1["overrun_prob_pct"],
                "m1_save_vs_lump_cny": m1["mean_save_vs_lump_cny"],
                "m2_mean_cost_cny": m2["mean_cost_cny"],
                "m2_cvar95_cny": m2["cvar95_cost_cny"],
                "m2_overrun_pct": m2["overrun_prob_pct"],
                "m2_save_vs_lump_cny": m2["mean_save_vs_lump_cny"],
            })
    return pd.DataFrame(rows)


def run_label_hq_sensitivity(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Test target definition sensitivity across h in {5, 10} and q in {0.70, 0.80, 0.90}."""
    rows = []
    for code in CURRENCY_SCENARIOS:
        sub = clean_df[clean_df["currency"] == code].sort_values("date").reset_index(drop=True)
        for h in [5, 10]:
            for q in [0.70, 0.80, 0.90]:
                tr_df, te_df, q_val = make_purged_split(
                    sub, FINAL_TRAIN_END, TEST_START, TEST_END, horizon=h, quantile=q, purge_gap=h
                )
                X_tr, X_te, _ = build_fold_matrices(tr_df, te_df, "F3")
                _, p_te = fit_predict_model("LogReg", 1.0, X_tr, tr_df["y"].to_numpy(), X_te)
                m = evaluate_predictions(te_df["y"].to_numpy(), p_te, threshold=0.5)
                rows.append({
                    "currency": code,
                    "horizon_h": h,
                    "train_quantile_q": q,
                    "q_thresh_pct": round(q_val * 100.0, 3),
                    "n_test": m["n"],
                    "pos_rate": round(m["pos_rate"], 4),
                    "pr_auc": round(m["pr_auc"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "brier": round(m["brier"], 4),
                    "recall": round(m["recall"], 4),
                    "f1": round(m["f1"], 4),
                })
    return pd.DataFrame(rows)


def run_rolling_start_bootstrap(win_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize cost distribution (Mean, Median, P10, P90, Worst, CVaR95, Bootstrap 95% CI)."""
    rows = []
    for (code, strat), grp in win_df.groupby(["currency", "strategy"]):
        costs = grp["cost_cny"].to_numpy()
        lo, hi = bootstrap_ci_mean(costs, n_boot=1000, seed=RANDOM_SEED)
        rows.append({
            "currency": code,
            "strategy": strat,
            "n_starts": len(costs),
            "mean_cny": round(float(np.mean(costs)), 2),
            "median_cny": round(float(np.median(costs)), 2),
            "p10_cny": round(float(np.quantile(costs, 0.10)), 2),
            "p90_cny": round(float(np.quantile(costs, 0.90)), 2),
            "worst_cny": round(float(np.max(costs)), 2),
            "cvar95_cny": round(float(compute_cvar_upper(costs, 0.95)), 2),
            "boot_mean_ci95_lo": round(lo, 2),
            "boot_mean_ci95_hi": round(hi, 2),
        })
    return pd.DataFrame(rows)


def run_ecb_shift_stability() -> pd.DataFrame:
    """Verify retail markup stability under -1, 0, +1 day alignment shifts (Defense Q&A #1)."""
    aligned = load_csv(INTERIM_DIR / "aligned_fx_panel.csv", parse_dates=["date"])
    aligned = aligned[(aligned["date"] >= "2022-01-01") & (aligned["date"] <= "2026-12-14")]
    rows = []
    for code in CURRENCY_SCENARIOS:
        sub = aligned[aligned["currency"] == code].sort_values("date").reset_index(drop=True)
        for shift in [-1, 0, 1]:
            ecb_shifted = sub["ecb_cross_sameday_audit"].shift(shift)
            markup = (sub["sell_rate"] / ecb_shifted - 1.0).dropna()
            mid_err = ((sub["pboc_mid"] - ecb_shifted).abs() / ecb_shifted).dropna()
            rows.append({
                "currency": code,
                "day_shift": shift,
                "n_pairs": len(markup),
                "retail_markup_median_bp": round(float(markup.median() * 10000.0), 2),
                "retail_markup_iqr_bp": round(float((markup.quantile(0.75) - markup.quantile(0.25)) * 10000.0), 2),
                "mid_vs_ecb_median_pct": round(float(mid_err.median() * 100.0), 3),
            })
    return pd.DataFrame(rows)


def run_block_bootstrap_paired(
    win_df: pd.DataFrame, block_len: int = 10, block_len_mode: str = "fixed",
) -> pd.DataFrame:
    """Paired circular bootstrap with a fixed length or each currency's purchase horizon."""
    if block_len_mode not in ("fixed", "match_T"):
        raise ValueError(f"Unknown block length mode: {block_len_mode}")
    rows = []
    for code, meta in CURRENCY_SCENARIOS.items():
        length = meta["window_days"] if block_len_mode == "match_T" else block_len
        sub = win_df[win_df["currency"] == code].sort_values("start_date")
        piv = sub.pivot(index="start_date", columns="strategy", values="cost_cny").sort_index()
        for ref_s, tgt_s in [
            ("B1_LumpSum", "M1_LogRegF3_Alert"),
            ("B2_EqualDCA", "M1_LogRegF3_Alert"),
            ("B1_LumpSum", "B2_EqualDCA"),
            ("B1_LumpSum", "M2_LogRegF3_Hybrid"),
            ("B1_LumpSum", "M4_DecTreeF3_Alert"),
            ("B1_LumpSum", "M3_DynamicRiskBudget"),
            ("B2_EqualDCA", "M3_DynamicRiskBudget"),
            ("M1_LogRegF3_Alert", "M3_DynamicRiskBudget"),
        ]:
            if ref_s in piv.columns and tgt_s in piv.columns:
                res = block_bootstrap_paired_diff(
                    piv[ref_s].to_numpy(), piv[tgt_s].to_numpy(), block_len=length, n_boot=1000, seed=RANDOM_SEED
                )
                rows.append({
                    "currency": code,
                    "comparison": f"{ref_s} - {tgt_s}",
                    "n_windows": len(piv),
                    "block_len": length,
                    "mean_save_cny": round(res["mean_diff"], 2),
                    "mean_ci95_lo": round(res["mean_ci_lo"], 2),
                    "mean_ci95_hi": round(res["mean_ci_hi"], 2),
                    "cvar95_save_cny": round(res["cvar95_diff"], 2),
                    "cvar95_ci95_lo": round(res["cvar95_ci_lo"], 2),
                    "cvar95_ci95_hi": round(res["cvar95_ci_hi"], 2),
                    "mean_p": res["mean_p"],
                    "cvar95_p": res["cvar95_p"],
                })
    result = pd.DataFrame(rows)
    if not result.empty:
        # Separate Holm families for each period, currency and estimand.
        for col in ("mean_p", "cvar95_p"):
            valid = result[col].notna()
            result[col + "_holm"] = result[valid].groupby("currency")[col].transform(
                lambda p: multipletests(p, method="holm")[1]
            )
    return result


def run_block_length_sensitivity(val_win: pd.DataFrame, test_win: pd.DataFrame) -> pd.DataFrame:
    """Keep fixed L=30 distinct from L=T even for JPY. Correct each run separately."""
    frames = []
    for period, windows in (("val2023_2025", val_win), ("test2026", test_win)):
        for length in (10, 30, "match_T"):
            if length == "match_T":
                mode = "match_T"
                result = run_block_bootstrap_paired(windows, block_len_mode=mode)
            else:
                mode = "fixed"
                result = run_block_bootstrap_paired(windows, block_len=length)
            result.insert(0, "block_len_mode", mode)
            result.insert(0, "period", period)
            frames.append(result)
    return pd.concat(frames, ignore_index=True)


def weekday_signals(signals: pd.DataFrame) -> pd.DataFrame:
    """Keep fitted signals fixed and execute at the next available weekday quote."""
    daily = signals.loc[signals["date"].dt.day_of_week < 5].sort_values(["currency", "date"]).copy()
    # Friday may still point to a Saturday. Preserve valid terminal quotes beyond
    # the last signal (e.g. 2026-12-15) and let Step 06 enforce the validation cut.
    weekend = daily["next_day_date"].dt.day_of_week >= 5
    by_currency = daily.groupby("currency")
    for source, target in (("date", "next_day_date"), ("sell_rate", "next_day_sell_rate")):
        daily.loc[weekend, target] = by_currency[source].shift(-1).loc[weekend]
    return daily.loc[daily["next_day_date"].dt.day_of_week < 5]


def run_weekday_only_robustness() -> pd.DataFrame:
    strategies = ["B1_LumpSum", "B2_EqualDCA", "M1_LogRegF3_Alert", "M3_DynamicRiskBudget"]
    frames = []
    for period, deadline in (("val2023_2025", FINAL_TRAIN_END), ("test2026", None)):
        signals = load_csv(TABLES_DIR / f"{period}_daily_signals.csv", parse_dates=["date", "next_day_date"])
        daily = weekday_signals(signals)
        for code, meta in CURRENCY_SCENARIOS.items():
            _, summary = evaluate_rolling_windows(
                daily[daily["currency"] == code], code, meta["window_days"],
                meta["amount_fx"], meta["alert_cny_feel"], max_deadline_date=deadline,
            )
            frames.append(summary[summary["strategy"].isin(strategies)].assign(period=period))
    return pd.concat(frames, ignore_index=True)[[
        "period", "currency", "strategy", "window_days", "n_windows", "mean_cost_cny",
        "cvar95_cost_cny", "mean_save_vs_lump_cny", "mean_save_vs_dca_cny", "cvar95_save_vs_lump_cny",
    ]]


def calendar_quote_days_audit(clean_df: pd.DataFrame) -> pd.DataFrame:
    quotes = clean_df.loc[clean_df["sell_rate"].notna(), ["currency", "date"]].drop_duplicates()
    quotes["year"] = quotes["date"].dt.year
    quotes["weekend"] = quotes["date"].dt.day_of_week >= 5
    return quotes.groupby(["currency", "year"], as_index=False).agg(
        quote_days=("date", "size"), weekend_days=("weekend", "sum"),
    )


def main() -> None:
    ensure_dirs([VALIDATION_DIR])
    clean_df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    test_sig = load_csv(TABLES_DIR / "test2026_daily_signals.csv", parse_dates=["date"])
    val_win = load_csv(TABLES_DIR / "strategy_val2023_2025_rolling_windows.csv", parse_dates=["start_date"])
    test_win = load_csv(TABLES_DIR / "strategy_test2026_rolling_windows.csv", parse_dates=["start_date"])

    save_csv(run_window_sensitivity(test_sig), VALIDATION_DIR / "sens_window_T.csv")
    save_csv(run_threshold_sensitivity(test_sig), VALIDATION_DIR / "sens_threshold_tau.csv")
    save_csv(run_label_hq_sensitivity(clean_df), VALIDATION_DIR / "sens_label_hq.csv")
    save_csv(run_rolling_start_bootstrap(test_win), VALIDATION_DIR / "sens_rolling_start_bootstrap.csv")
    blocks = run_block_length_sensitivity(val_win, test_win)
    save_csv(blocks, VALIDATION_DIR / "sens_block_length_L.csv")
    primary = blocks[blocks["block_len_mode"] == "match_T"]
    for period, group in primary.groupby("period"):
        filename = f"sens_block_bootstrap_{period.removeprefix('test')}.csv"
        save_csv(group.drop(columns=["period", "block_len_mode"]), VALIDATION_DIR / filename)
    save_csv(run_weekday_only_robustness(), VALIDATION_DIR / "sens_weekday_only.csv")
    save_csv(calendar_quote_days_audit(clean_df), VALIDATION_DIR / "calendar_quote_days_audit.csv")
    save_csv(run_ecb_shift_stability(), VALIDATION_DIR / "sens_ecb_shift_stability.csv")

    print("[Step07] All 10 sensitivity and audit tables saved to outputs/validation/!")


if __name__ == "__main__":
    main()
