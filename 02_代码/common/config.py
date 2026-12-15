"""Global configuration for Topic E: Student Outbound FX Purchase Cost Optimization."""
from pathlib import Path

RANDOM_SEED = 42

# Repository paths (always relative to this file -> 02_代码/common/config.py)
CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATA_DIR = REPO_ROOT / "01_数据"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = REPO_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
VALIDATION_DIR = OUTPUTS_DIR / "validation"
REPORT_DIR = REPO_ROOT / "03_报告"
SLIDES_DIR = REPO_ROOT / "04_汇报"
OTHER_DIR = REPO_ROOT / "05_其他"
DOCS_DIR = REPO_ROOT / "docs"

# Data collection window (buffer from 2021-10-01 so 2022-01-01 rolling 20d/60d features are full)
FETCH_START_DATE = "20211001"
FETCH_END_DATE = "20261215"
ANALYSIS_START_DATE = "2022-01-01"
ANALYSIS_END_DATE = "2026-12-14"

# Expanding window walk-forward CV + isolated 2026 test set (GPT-6.3 Astra spec)
CV_FOLDS = [
    {"fold": 1, "train_end": "2022-12-31", "val_start": "2023-01-01", "val_end": "2023-12-31"},
    {"fold": 2, "train_end": "2023-12-31", "val_start": "2024-01-01", "val_end": "2024-12-31"},
    {"fold": 3, "train_end": "2024-12-31", "val_start": "2025-01-01", "val_end": "2025-12-31"},
]
FINAL_TRAIN_END = "2025-12-31"
TEST_START = "2026-01-01"
TEST_END = "2026-12-14"

# Forecasting & anti-leakage parameters
HORIZON_DAYS = 5          # Forward return horizon h = 5 trading days
PURGE_GAP_DAYS = 5        # Purge last 5 trading days of every train fold
TARGET_QUANTILE = 0.80    # Per-currency, per-fold train-only 80th percentile threshold
MAX_MACRO_FFILL_DAYS = 5  # Max calendar-day forward-fill for macro/ECB series (strictly no bfill)
ANOMALY_WINDOW = 60       # Rolling trailing trading days for IQR anomaly check
ANOMALY_IQR_MULT = 5.0    # |delta - med| > 5 * IQR flagged
DEFAULT_K_CLUSTERS = 3    # Default K-means market regimes

# Four Chinese college student outbound FX scenarios (GLM-5.4 domain design)
# Note: amount_fx is realistic student outbound need; window_days is trading days before deadline.
CURRENCY_SCENARIOS = {
    "USD": {
        "cn_name": "美元",
        "boc_symbol": "美元",
        "ecb_col": "USD",
        "scenario_name": "海外留学/交换学费",
        "amount_fx": 40000.0,
        "window_days": 60,        # ~90 calendar days ≈ 60 China trading days
        "alert_cny_feel": 2900.0, # ~1% budget sensitivity
        "unit_label": "元/美元",
        "quote_scale": 100.0,
    },
    "JPY": {
        "cn_name": "日元",
        "boc_symbol": "日元",
        "ecb_col": "JPY",
        "scenario_name": "日本毕业旅行/短期游学",
        "amount_fx": 400000.0,
        "window_days": 30,        # ~45 calendar days ≈ 30 China trading days
        "alert_cny_feel": 500.0,
        "unit_label": "元/100日元",
        "quote_scale": 100.0,
    },
    "EUR": {
        "cn_name": "欧元",
        "boc_symbol": "欧元",
        "ecb_col": "EUR",
        "scenario_name": "欧洲一学期交换生活费",
        "amount_fx": 6000.0,
        "window_days": 60,
        "alert_cny_feel": 500.0,
        "unit_label": "元/欧元",
        "quote_scale": 100.0,
    },
    "GBP": {
        "cn_name": "英镑",
        "boc_symbol": "英镑",
        "ecb_col": "GBP",
        "scenario_name": "英国暑校/硕士留位费",
        "amount_fx": 4000.0,
        "window_days": 45,
        "alert_cny_feel": 500.0,
        "unit_label": "元/英镑",
        "quote_scale": 100.0,
    },
}

# Feature groups for strict ablation (GPT-6.3 Astra spec)
F1_COLS = [
    "d1_log_sell",
    "d5_log_sell",
    "d20_log_sell",
    "vol_5d",
    "vol_20d",
    "ma20_dev",
    "rel_spread",
]
F2_CLUSTER_DIST_COLS = ["dist_c0", "dist_c1", "dist_c2"]
F3_MACRO_COLS = [
    "d1_cn_us_spread_2y_lag1",
    "d1_cn_us_spread_10y_lag1",
    "d1_usd_strength_ecb_lag1",
    "retail_markup_ecb_lag1",
]
