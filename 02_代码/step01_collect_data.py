"""Step 01: Collect three authoritative open-source datasets (no login, no approval).

Sources:
1. Bank of China Historical FX Rates via AKShare `fx_boc_rate_sina` (USD, JPY, EUR, GBP)
2. China-US Treasury Yield Curves via AKShare `bond_zh_us_yield_em` (2Y/5Y/10Y/30Y)
3. European Central Bank (ECB) Historical Reference Rates direct official ZIP
   https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip

All raw files are saved untouched into `01_数据/raw/` and registered in `01_数据/sources_registry.csv`.
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import (
    CURRENCY_SCENARIOS,
    DATA_DIR,
    FETCH_END_DATE,
    FETCH_START_DATE,
    RAW_DIR,
)
from common.io_utils import ensure_dirs, file_sha256, save_csv

ECB_ZIP_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"


def collect_boc_fx(start_date: str = FETCH_START_DATE, end_date: str = FETCH_END_DATE) -> list[dict]:
    """Fetch Bank of China historical FX rates for 4 student outbound currencies."""
    records = []
    download_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for code, meta in CURRENCY_SCENARIOS.items():
        symbol = meta["boc_symbol"]
        print(f"[Step01] Fetching BOC FX ({code} / {symbol}) {start_date}..{end_date} ...")
        df = ak.fx_boc_rate_sina(symbol=symbol, start_date=start_date, end_date=end_date)
        out_path = RAW_DIR / f"boc_fx_{code}.csv"
        save_csv(df, out_path)
        records.append({
            "source_id": f"BOC_FX_{code}",
            "variable_group": f"中行{symbol}外汇牌价",
            "meaning": "中行汇买价、钞买价、钞卖价/汇卖价、央行中间价、中行折算价",
            "unit": f"人民币元/100{symbol}",
            "region": "中国银行/新浪财经收录",
            "date_range": f"{df.iloc[0, 0]}..{df.iloc[-1, 0]}",
            "row_count": len(df),
            "original_filename": f"raw/boc_fx_{code}.csv",
            "source_organization": "中国银行（经 AKShare fx_boc_rate_sina 公开接口）",
            "source_url": "https://akshare.akfamily.xyz/data/fx/fx.html",
            "download_date": download_date,
            "sha256_prefix": file_sha256(out_path)[:16],
            "processing_notes": f"AKShare v{ak.__version__} 免登录采集；保留原始每100外币报价",
            "status": "verified_raw",
        })
        time.sleep(1.0)  # Polite rate limiting (<= 1 req/s per syllabus)
    return records


def collect_cn_us_bond_yield(start_date: str = FETCH_START_DATE) -> dict:
    """Fetch China-US Treasury yield curve via AKShare `bond_zh_us_yield_em`."""
    print(f"[Step01] Fetching China-US Treasury yields from {start_date} ...")
    download_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df = ak.bond_zh_us_yield_em(start_date=start_date)
    out_path = RAW_DIR / "bond_zh_us_yield.csv"
    save_csv(df, out_path)
    return {
        "source_id": "BOND_ZH_US_YIELD",
        "variable_group": "中美国债收益率曲线",
        "meaning": "中国与美国 2Y/5Y/10Y/30Y 国债收益率及期限利差",
        "unit": "%（年化百分点）",
        "region": "中国/美国",
        "date_range": f"{df.iloc[0, 0]}..{df.iloc[-1, 0]}",
        "row_count": len(df),
        "original_filename": "raw/bond_zh_us_yield.csv",
        "source_organization": "东方财富（经 AKShare bond_zh_us_yield_em 公开接口）",
        "source_url": "https://akshare.akfamily.xyz/data/bond/bond.html",
        "download_date": download_date,
        "sha256_prefix": file_sha256(out_path)[:16],
        "processing_notes": f"AKShare v{ak.__version__}；美债收盘晚于中国交易日，入模须滞后至<=t-1自然日",
        "status": "verified_raw",
    }


def collect_ecb_fx() -> dict:
    """Download European Central Bank (ECB) official historical reference FX rates ZIP."""
    print(f"[Step01] Downloading ECB official historical FX ZIP ...")
    download_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    resp = requests.get(ECB_ZIP_URL, timeout=30)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        df = pd.read_csv(zf.open(csv_name))
    # Keep full raw CSV columns for complete reproducibility (only drop empty trailing unnamed cols)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    out_path = RAW_DIR / "ecb_eurofxref_hist.csv"
    save_csv(df, out_path)
    return {
        "source_id": "ECB_FX_REF",
        "variable_group": "欧洲央行官方参考汇率",
        "meaning": "欧元基准下 CNY/USD/JPY/GBP 等官方日参考汇率（EUR=1）",
        "unit": "每1欧元兑各币种单位",
        "region": "欧元区/全球",
        "date_range": f"{df['Date'].min()}..{df['Date'].max()}",
        "row_count": len(df),
        "original_filename": "raw/ecb_eurofxref_hist.csv",
        "source_organization": "European Central Bank (ECB) Official Open Data",
        "source_url": ECB_ZIP_URL,
        "download_date": download_date,
        "sha256_prefix": file_sha256(out_path)[:16],
        "processing_notes": "ECB 16:00 CET 发布（晚于中国日间牌价），用作零售加点校验与滞后美元强弱因子",
        "status": "verified_raw",
    }


def main() -> None:
    ensure_dirs([RAW_DIR])
    registry: list[dict] = []
    registry.extend(collect_boc_fx())
    registry.append(collect_cn_us_bond_yield())
    registry.append(collect_ecb_fx())
    reg_df = pd.DataFrame(registry)
    reg_path = DATA_DIR / "sources_registry.csv"
    save_csv(reg_df, reg_path)
    print(f"\n[Step01] Completed! Saved {len(registry)} raw sources and registry -> {reg_path}")
    print(reg_df[["source_id", "date_range", "row_count", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
