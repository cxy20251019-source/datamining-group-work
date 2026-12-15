"""Step 02: Clean, validate, align (strict t-1 external lag), and engineer features.

Implements all anti-leakage and data-hygiene rules from GPT-6.3 Astra & DeepSeek 1214:
1. Normalize BOC quotes (/100 -> CNY per 1 unit of foreign currency).
2. Deduplicate by (date, currency) / date keeping highest completeness & latest record; audit conflicts.
3. Rolling trailing 60-day IQR anomaly check (|delta - med| > 5 * IQR) and sell < buy check:
   execution prices are NEVER forward-filled; feature inputs allow max 5 calendar-day ffill, strictly NO bfill.
4. Strict timezone lag for US Treasury yields & ECB FX (16:00 CET / US close > China daytime):
   for China trading day t, external features use ONLY source dates <= t - 1 calendar day
   (and within MAX_MACRO_FFILL_DAYS = 5 calendar days).
5. Compute ECB cross rates & cross-source discrepancy e = |BOC_mid - ECB_cross| / ECB_cross.
6. Construct F1 (7 single-currency price features) and F3 (4 lagged macro/ECB features).
   Note: F2 (K-means centroid distances) is computed INSIDE each training fold in Step 05 to prevent leakage!
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import (
    ANALYSIS_END_DATE,
    ANALYSIS_START_DATE,
    ANOMALY_IQR_MULT,
    ANOMALY_WINDOW,
    CURRENCY_SCENARIOS,
    F1_COLS,
    F3_MACRO_COLS,
    HORIZON_DAYS,
    INTERIM_DIR,
    MAX_MACRO_FFILL_DAYS,
    PROCESSED_DIR,
    RAW_DIR,
)
from common.io_utils import ensure_dirs, load_csv, save_csv


def _dedup_keep_best(df: pd.DataFrame, key_cols: list[str], source_name: str, audit: list[dict]) -> pd.DataFrame:
    """Deduplicate keeping row with most non-null fields (ties -> last row)."""
    before = len(df)
    if before == 0:
        return df
    df = df.copy()
    df["_non_null"] = df.notna().sum(axis=1)
    df["_orig_idx"] = np.arange(len(df))
    df = df.sort_values(key_cols + ["_non_null", "_orig_idx"])
    dup_mask = df.duplicated(subset=key_cols, keep="last")
    n_dup = int(dup_mask.sum())
    df = df.loc[~dup_mask].drop(columns=["_non_null", "_orig_idx"]).reset_index(drop=True)
    audit.append({
        "source": source_name,
        "stage": "deduplicate",
        "rows_before": before,
        "rows_after": len(df),
        "flagged_count": n_dup,
        "note": f"按 {key_cols} 去重，保留非空列最多且最新记录",
    })
    return df


def clean_boc_currency(code: str, audit: list[dict]) -> pd.DataFrame:
    """Clean one currency's BOC FX quotes and compute F1 features + forward return."""
    meta = CURRENCY_SCENARIOS[code]
    raw_path = RAW_DIR / f"boc_fx_{code}.csv"
    df = load_csv(raw_path)

    # Standardize column names
    rename_map = {
        "日期": "date",
        "中行汇买价": "boc_buy_wire_100",
        "中行钞买价": "boc_buy_cash_100",
        "中行钞卖价/汇卖价": "boc_sell_100",
        "央行中间价": "pboc_mid_100",
        "中行折算价": "boc_conv_100",
    }
    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    for col in ["boc_buy_wire_100", "boc_buy_cash_100", "boc_sell_100", "pboc_mid_100", "boc_conv_100"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["currency"] = code
    df = _dedup_keep_best(df, ["date", "currency"], f"BOC_{code}", audit)
    df = df.sort_values("date").reset_index(drop=True)

    # Convert per-100-FX quotes to CNY per 1 unit of FX
    scale = meta["quote_scale"]
    df["sell_rate"] = df["boc_sell_100"] / scale
    df["buy_rate"] = df["boc_buy_wire_100"] / scale
    df["pboc_mid"] = df["pboc_mid_100"] / scale

    # Validity & anomaly flags (trailing 60d IQR strictly excluding day t)
    invalid_price = (df["sell_rate"] <= 0) | (df["buy_rate"] <= 0) | (df["sell_rate"] < df["buy_rate"])
    log_s = np.log(df["sell_rate"].where(df["sell_rate"] > 0))
    d1 = log_s.diff()
    roll_med = d1.shift(1).rolling(ANOMALY_WINDOW, min_periods=20).median()
    roll_q75 = d1.shift(1).rolling(ANOMALY_WINDOW, min_periods=20).quantile(0.75)
    roll_q25 = d1.shift(1).rolling(ANOMALY_WINDOW, min_periods=20).quantile(0.25)
    roll_iqr = (roll_q75 - roll_q25).replace(0, np.nan)
    iqr_outlier = (d1 - roll_med).abs() > (ANOMALY_IQR_MULT * roll_iqr)

    # Log extreme moves for audit; ONLY nullify impossible prices (sell < buy or <=0).
    # Real macro shocks (e.g. BoJ FX intervention) are valid market quotes and must NOT be deleted blindly!
    n_invalid = int(invalid_price.sum())
    n_iqr = int(iqr_outlier.fillna(False).sum())
    df["flag_invalid_quote"] = invalid_price
    df["flag_extreme_move"] = iqr_outlier.fillna(False)
    if n_invalid > 0:
        df.loc[invalid_price, ["sell_rate", "buy_rate"]] = np.nan

    audit.append({
        "source": f"BOC_{code}",
        "stage": "price_quality_check",
        "rows_before": len(df),
        "rows_after": int(df["sell_rate"].notna().sum()),
        "flagged_count": n_invalid,
        "note": f"卖价<买价或非正数置NA({n_invalid}条)；保留真实极端波动供风控建模(5*IQR极值标记{n_iqr}条，不误删真实央行干预行情)",
    })

    # Construct F1 single-currency features strictly using info up to day t
    log_s_clean = np.log(df["sell_rate"])
    r1 = log_s_clean.diff(1)
    df["d1_log_sell"] = r1
    df["d5_log_sell"] = log_s_clean.diff(5)
    df["d20_log_sell"] = log_s_clean.diff(20)
    df["vol_5d"] = r1.rolling(5, min_periods=5).std(ddof=1)
    df["vol_20d"] = r1.rolling(20, min_periods=20).std(ddof=1)
    df["ma_20"] = df["sell_rate"].rolling(20, min_periods=20).mean()
    df["ma20_dev"] = df["sell_rate"] / df["ma_20"] - 1.0
    df["rel_spread"] = (df["sell_rate"] - df["buy_rate"]) / df["sell_rate"]
    df["pct_rank_60d"] = df["sell_rate"].rolling(60, min_periods=20).rank(pct=True)

    # Forward returns for label construction (computed cleanly per currency; purged in Step 05!)
    df["fwd_log_ret_5d"] = np.log(df["sell_rate"].shift(-HORIZON_DAYS) / df["sell_rate"])
    df["fwd_log_ret_10d"] = np.log(df["sell_rate"].shift(-10) / df["sell_rate"])
    df["next_day_sell_rate"] = df["sell_rate"].shift(-1)
    df["next_day_date"] = df["date"].shift(-1)
    return df


def prepare_bond_yields(audit: list[dict]) -> pd.DataFrame:
    """Clean China-US Treasury yield table and compute daily spread changes BEFORE lagging."""
    df = load_csv(RAW_DIR / "bond_zh_us_yield.csv")
    df = df.rename(columns={
        "日期": "source_date",
        "中国国债收益率2年": "cn_2y",
        "中国国债收益率10年": "cn_10y",
        "美国国债收益率2年": "us_2y",
        "美国国债收益率10年": "us_10y",
    })
    df["source_date"] = pd.to_datetime(df["source_date"], errors="coerce")
    df = df.dropna(subset=["source_date"]).copy()
    for c in ["cn_2y", "cn_10y", "us_2y", "us_10y"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = _dedup_keep_best(df, ["source_date"], "BOND_ZH_US", audit)
    df = df.sort_values("source_date").reset_index(drop=True)

    # Forward-fill within bond series only up to 5 calendar days for minor holiday mismatch (never bfill)
    cal = pd.DataFrame({"source_date": pd.date_range(df["source_date"].min(), df["source_date"].max(), freq="D")})
    merged = cal.merge(df[["source_date", "cn_2y", "cn_10y", "us_2y", "us_10y"]], on="source_date", how="left")
    for c in ["cn_2y", "cn_10y", "us_2y", "us_10y"]:
        merged[c] = merged[c].ffill(limit=MAX_MACRO_FFILL_DAYS)

    # Keep original trading observations where at least one spread is available, then compute 1-obs diff
    valid = merged.dropna(subset=["cn_2y", "us_2y", "cn_10y", "us_10y"]).copy()
    # Restrict back to dates that actually existed in raw table so diff is true trading-day diff
    valid = valid[valid["source_date"].isin(df["source_date"])].sort_values("source_date").reset_index(drop=True)
    valid["cn_us_spread_2y"] = valid["cn_2y"] - valid["us_2y"]
    valid["cn_us_spread_10y"] = valid["cn_10y"] - valid["us_10y"]
    valid["d1_cn_us_spread_2y"] = valid["cn_us_spread_2y"].diff(1)
    valid["d1_cn_us_spread_10y"] = valid["cn_us_spread_10y"].diff(1)
    return valid[[
        "source_date", "cn_2y", "cn_10y", "us_2y", "us_10y",
        "cn_us_spread_2y", "cn_us_spread_10y",
        "d1_cn_us_spread_2y", "d1_cn_us_spread_10y",
    ]]


def prepare_ecb_rates(audit: list[dict]) -> pd.DataFrame:
    """Clean ECB historical FX reference rates and compute CNY cross rates + USD strength."""
    df = load_csv(RAW_DIR / "ecb_eurofxref_hist.csv")
    df = df.rename(columns={"Date": "ecb_date"})
    df["ecb_date"] = pd.to_datetime(df["ecb_date"], errors="coerce")
    df = df.dropna(subset=["ecb_date"]).copy()
    for c in ["CNY", "USD", "JPY", "GBP", "HKD"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = _dedup_keep_best(df, ["ecb_date"], "ECB_FX", audit)
    df = df.sort_values("ecb_date").reset_index(drop=True)
    # Restrict to analysis buffer period (>= 2021-09-01)
    df = df[df["ecb_date"] >= "2021-09-01"].reset_index(drop=True)

    # Cross rate: CNY per 1 unit of foreign currency
    # ECB quotes X per 1 EUR -> CNY per 1 EUR = CNY; CNY per 1 X = CNY / X
    df["ecb_cny_per_USD"] = df["CNY"] / df["USD"]
    df["ecb_cny_per_JPY"] = df["CNY"] / df["JPY"]
    df["ecb_cny_per_EUR"] = df["CNY"]
    df["ecb_cny_per_GBP"] = df["CNY"] / df["GBP"]

    # USD global strength proxy: -delta_1 ln(E_USD) (>0 when USD appreciates vs EUR)
    df["d1_usd_strength_ecb"] = -np.log(df["USD"]).diff(1)
    return df[[
        "ecb_date", "CNY", "USD", "JPY", "GBP",
        "ecb_cny_per_USD", "ecb_cny_per_JPY", "ecb_cny_per_EUR", "ecb_cny_per_GBP",
        "d1_usd_strength_ecb",
    ]]


def align_strict_lag(boc_df: pd.DataFrame, bond_df: pd.DataFrame, ecb_df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Strictly align external bond & ECB data to BOC day t using source_date <= t - 1 calendar day."""
    df = boc_df.sort_values("date").copy()
    # Target cutoff date for external sources = t - 1 calendar day (guarantees no US/EU timezone leakage!)
    df["ext_cutoff_date"] = df["date"] - pd.Timedelta(days=1)

    # 1. Align China-US Treasury yields via merge_asof (backward, max tolerance = 5 calendar days)
    bond_sorted = bond_df.sort_values("source_date").rename(columns={"source_date": "bond_source_date"})
    df = pd.merge_asof(
        df,
        bond_sorted,
        left_on="ext_cutoff_date",
        right_on="bond_source_date",
        direction="backward",
        tolerance=pd.Timedelta(days=MAX_MACRO_FFILL_DAYS),
    )
    df = df.rename(columns={
        "d1_cn_us_spread_2y": "d1_cn_us_spread_2y_lag1",
        "d1_cn_us_spread_10y": "d1_cn_us_spread_10y_lag1",
        "cn_us_spread_2y": "cn_us_spread_2y_lag1",
        "cn_us_spread_10y": "cn_us_spread_10y_lag1",
    })

    # 2. Align ECB FX strictly lagged to <= t - 1 calendar day
    ecb_sorted = ecb_df.sort_values("ecb_date").rename(columns={"ecb_date": "ecb_source_date"})
    ecb_col = f"ecb_cny_per_{code}"
    ecb_sub = ecb_sorted[["ecb_source_date", ecb_col, "d1_usd_strength_ecb"]].rename(
        columns={
            ecb_col: "ecb_cross_lag1",
            "d1_usd_strength_ecb": "d1_usd_strength_ecb_lag1",
        }
    )
    df = pd.merge_asof(
        df,
        ecb_sub,
        left_on="ext_cutoff_date",
        right_on="ecb_source_date",
        direction="backward",
        tolerance=pd.Timedelta(days=MAX_MACRO_FFILL_DAYS),
    )

    # 3. Lagged retail markup on most recent common quote date s <= t - 1:
    #    BOC sell_rate on ecb_source_date vs ECB cross rate on ecb_source_date!
    boc_lookup = df[["date", "sell_rate"]].rename(columns={"date": "ecb_source_date", "sell_rate": "boc_sell_on_ecb_date"})
    df = df.merge(boc_lookup, on="ecb_source_date", how="left")
    # If China was closed on ecb_source_date, fall back to previous BOC sell_rate <= ecb_source_date (strictly <= t-1)
    df["boc_sell_on_ecb_date"] = df["boc_sell_on_ecb_date"].fillna(df["sell_rate"].shift(1))
    df["retail_markup_ecb_lag1"] = df["boc_sell_on_ecb_date"] / df["ecb_cross_lag1"] - 1.0

    # 4. Same-day exact match with ECB purely for offline cross-source audit (NEVER enters predictive features!)
    ecb_same = ecb_sorted[["ecb_source_date", ecb_col]].rename(
        columns={"ecb_source_date": "date", ecb_col: "ecb_cross_sameday_audit"}
    )
    df = df.merge(ecb_same, on="date", how="left")
    df["audit_rel_diff_mid_vs_ecb"] = (df["pboc_mid"] - df["ecb_cross_sameday_audit"]).abs() / df["ecb_cross_sameday_audit"]
    df["audit_retail_markup_sameday"] = df["sell_rate"] / df["ecb_cross_sameday_audit"] - 1.0

    # Flag any stale external match (>5 days -> already NaN due to tolerance)
    df["flag_bond_missing"] = df["bond_source_date"].isna()
    df["flag_ecb_missing"] = df["ecb_source_date"].isna()
    return df


def main() -> None:
    ensure_dirs([INTERIM_DIR, PROCESSED_DIR])
    audit: list[dict] = []

    bond_df = prepare_bond_yields(audit)
    ecb_df = prepare_ecb_rates(audit)

    aligned_parts = []
    cross_val_rows = []
    for code in CURRENCY_SCENARIOS:
        boc_clean = clean_boc_currency(code, audit)
        aligned = align_strict_lag(boc_clean, bond_df, ecb_df, code)
        aligned_parts.append(aligned)

        # Cross-source validation stats on analysis window
        sub = aligned[(aligned["date"] >= ANALYSIS_START_DATE) & (aligned["date"] <= ANALYSIS_END_DATE)]
        e_mid = sub["audit_rel_diff_mid_vs_ecb"].dropna()
        markup = sub["audit_retail_markup_sameday"].dropna()
        cross_val_rows.append({
            "currency": code,
            "cn_name": CURRENCY_SCENARIOS[code]["cn_name"],
            "n_analysis_days": len(sub),
            "n_common_ecb_days": len(e_mid),
            "mid_vs_ecb_median_pct": float(e_mid.median() * 100.0),
            "mid_vs_ecb_p95_pct": float(e_mid.quantile(0.95) * 100.0),
            "mid_vs_ecb_max_pct": float(e_mid.max() * 100.0),
            "mid_vs_ecb_gt1pct_share": float((e_mid > 0.01).mean() * 100.0),
            "retail_markup_median_bp": float(markup.median() * 10000.0),
            "retail_markup_mean_bp": float(markup.mean() * 10000.0),
            "boc_rel_spread_median_bp": float(sub["rel_spread"].median() * 10000.0),
        })

    aligned_all = pd.concat(aligned_parts, ignore_index=True)
    save_csv(aligned_all, INTERIM_DIR / "aligned_fx_panel.csv")
    save_csv(pd.DataFrame(cross_val_rows), INTERIM_DIR / "cross_source_validation.csv")
    save_csv(pd.DataFrame(audit), INTERIM_DIR / "cleaning_audit_log.csv")

    # Trim to official analysis period [2022-01-01, 2026-12-14] and verify clean features
    clean = aligned_all[
        (aligned_all["date"] >= ANALYSIS_START_DATE) & (aligned_all["date"] <= ANALYSIS_END_DATE)
    ].copy().sort_values(["currency", "date"]).reset_index(drop=True)

    # Check feature completeness; fill isolated macro gaps <= 5 trading days ONLY forward within currency (never bfill)
    for col in F3_MACRO_COLS:
        before_na = int(clean[col].isna().sum())
        if before_na > 0:
            clean[col] = clean.groupby("currency")[col].transform(lambda s: s.ffill(limit=MAX_MACRO_FFILL_DAYS))
            after_na = int(clean[col].isna().sum())
            audit.append({
                "source": "PROCESSED_PANEL",
                "stage": f"ffill_{col}",
                "rows_before": before_na,
                "rows_after": after_na,
                "flagged_count": before_na - after_na,
                "note": f"长假跨地休市导致外生特征短缺，严格仅向前填充(limit={MAX_MACRO_FFILL_DAYS})，严禁后向填充",
            })

    save_csv(pd.DataFrame(audit), INTERIM_DIR / "cleaning_audit_log.csv")
    save_csv(clean, PROCESSED_DIR / "fx_features_clean.csv")

    print("[Step02] Completed!")
    print(f"Processed panel shape: {clean.shape} (currencies: {clean['currency'].value_counts().to_dict()})")
    print("Missing in F1+F3:", clean[F1_COLS + F3_MACRO_COLS].isna().sum().to_dict())
    print("\nCross-source validation (BOC vs ECB):")
    print(pd.DataFrame(cross_val_rows).to_string(index=False))


if __name__ == "__main__":
    main()
