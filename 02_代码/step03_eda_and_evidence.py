"""Step 03: Exploratory Data Analysis (EDA) & Multi-Source Financial Evidence.

Produces quantitative tables answering Question 1 (FX cost volatility, retail markup,
interest rate parity correlation, and yearly dynamics across 2022-2026):
- outputs/tables/eda_currency_summary.csv
- outputs/tables/eda_yearly_cost_range.csv
- outputs/tables/eda_cross_source_validation.csv
- outputs/tables/eda_feature_correlations.csv
- outputs/tables/eda_macro_spread_evidence.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import CURRENCY_SCENARIOS, F1_COLS, F3_MACRO_COLS, INTERIM_DIR, PROCESSED_DIR, TABLES_DIR
from common.io_utils import ensure_dirs, load_csv, save_csv


def main() -> None:
    ensure_dirs([TABLES_DIR])
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    df["year"] = df["date"].dt.year

    # 1. Per-currency summary with realistic college student RMB budget swing
    summary_rows = []
    for code, meta in CURRENCY_SCENARIOS.items():
        sub = df[df["currency"] == code].dropna(subset=["sell_rate"])
        amt = meta["amount_fx"]
        s_min, s_max, s_mean, s_std = (
            sub["sell_rate"].min(),
            sub["sell_rate"].max(),
            sub["sell_rate"].mean(),
            sub["sell_rate"].std(ddof=1),
        )
        ann_vol = sub["d1_log_sell"].std(ddof=1) * np.sqrt(242)
        summary_rows.append({
            "currency": code,
            "cn_name": meta["cn_name"],
            "scenario_name": meta["scenario_name"],
            "amount_fx": amt,
            "window_days": meta["window_days"],
            "n_days": len(sub),
            "sell_min": round(float(s_min), 6),
            "sell_mean": round(float(s_mean), 6),
            "sell_max": round(float(s_max), 6),
            "sell_std": round(float(s_std), 6),
            "annualized_vol_pct": round(float(ann_vol * 100.0), 2),
            "min_cny_cost": round(float(s_min * amt), 2),
            "max_cny_cost": round(float(s_max * amt), 2),
            "max_min_cny_gap": round(float((s_max - s_min) * amt), 2),
            "max_min_rel_pct": round(float((s_max - s_min) / s_mean * 100.0), 2),
            "median_boc_spread_bp": round(float(sub["rel_spread"].median() * 10000.0), 2),
            "median_ecb_markup_bp": round(float(sub["audit_retail_markup_sameday"].median() * 10000.0), 2),
        })
    summary_df = pd.DataFrame(summary_rows)
    save_csv(summary_df, TABLES_DIR / "eda_currency_summary.csv")

    # 2. Yearly FX range & student RMB budget swing (highlights 2022-2026 JPY & Fed cycles)
    yearly_rows = []
    for (code, yr), grp in df.groupby(["currency", "year"]):
        amt = CURRENCY_SCENARIOS[code]["amount_fx"]
        yearly_rows.append({
            "currency": code,
            "year": int(yr),
            "n_days": len(grp),
            "sell_mean": round(float(grp["sell_rate"].mean()), 6),
            "sell_min": round(float(grp["sell_rate"].min()), 6),
            "sell_max": round(float(grp["sell_rate"].max()), 6),
            "yearly_cny_swing": round(float((grp["sell_rate"].max() - grp["sell_rate"].min()) * amt), 2),
            "ann_vol_pct": round(float(grp["d1_log_sell"].std(ddof=1) * np.sqrt(242) * 100.0), 2),
            "mean_cn_us_10y_spread": round(float(grp["cn_us_spread_10y_lag1"].mean()), 3),
        })
    save_csv(pd.DataFrame(yearly_rows), TABLES_DIR / "eda_yearly_cost_range.csv")

    # 3. Copy cross-source validation table into outputs/tables/
    cross_val = load_csv(INTERIM_DIR / "cross_source_validation.csv")
    save_csv(cross_val, TABLES_DIR / "eda_cross_source_validation.csv")

    # 4. Feature correlations with forward 5d log return (computed strictly on 2022-2025 training period!)
    train_df = df[df["date"] <= "2025-12-31"].copy()
    corr_rows = []
    for code in CURRENCY_SCENARIOS:
        sub = train_df[train_df["currency"] == code]
        for feat in F1_COLS + F3_MACRO_COLS:
            pair = sub[[feat, "fwd_log_ret_5d"]].dropna()
            r_pearson = pair[feat].corr(pair["fwd_log_ret_5d"], method="pearson")
            r_spearman = pair[feat].corr(pair["fwd_log_ret_5d"], method="spearman")
            corr_rows.append({
                "currency": code,
                "feature": feat,
                "n_train": len(pair),
                "pearson_r_fwd5d": round(float(r_pearson), 4),
                "spearman_r_fwd5d": round(float(r_spearman), 4),
            })
    save_csv(pd.DataFrame(corr_rows), TABLES_DIR / "eda_feature_correlations.csv")

    # 5. Interest Rate Parity macro evidence (CN-US 10Y/2Y spread vs FX levels & volatility in 2022-2025)
    macro_rows = []
    for code in CURRENCY_SCENARIOS:
        sub = train_df[train_df["currency"] == code].dropna(subset=["sell_rate", "cn_us_spread_10y_lag1", "vol_20d"])
        macro_rows.append({
            "currency": code,
            "n_obs": len(sub),
            "corr_sell_vs_spread10y": round(float(sub["sell_rate"].corr(sub["cn_us_spread_10y_lag1"])), 4),
            "corr_sell_vs_spread2y": round(float(sub["sell_rate"].corr(sub["cn_us_spread_2y_lag1"])), 4),
            "corr_vol20_vs_abs_spread10y": round(float(sub["vol_20d"].corr(sub["cn_us_spread_10y_lag1"].abs())), 4),
            "corr_d1sell_vs_d1usd_ecb": round(float(sub["d1_log_sell"].corr(sub["d1_usd_strength_ecb_lag1"])), 4),
        })
    save_csv(pd.DataFrame(macro_rows), TABLES_DIR / "eda_macro_spread_evidence.csv")

    print("[Step03] EDA & multi-source evidence tables saved!")
    print(summary_df[["currency", "scenario_name", "n_days", "annualized_vol_pct", "max_min_cny_gap", "median_ecb_markup_bp"]].to_string(index=False))


if __name__ == "__main__":
    main()
