"""Master pipeline runner: executes Steps 01 through 08 sequentially.

Usage:
    python 02_代码/run_all.py             # Full end-to-end run including data collection
    python 02_代码/run_all.py --skip-collect  # Offline reproduction using saved 01_数据/raw/
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import step01_collect_data
import step02_clean_and_features
import step03_eda_and_evidence
import step04_regime_clustering
import step05_risk_classification
import step06_purchase_optimization
import step07_sensitivity_and_robustness
import step08_visualization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Topic E FX Purchase Optimization Pipeline")
    parser.add_argument("--skip-collect", action="store_true", help="Skip step01 network collection and use existing raw CSVs")
    args = parser.parse_args()

    steps = [
        ("Step 01 · 三源数据采集", step01_collect_data.main),
        ("Step 02 · 数据清洗、时区滞后对齐与特征工程", step02_clean_and_features.main),
        ("Step 03 · 探索性数据分析与多源证据检验", step03_eda_and_evidence.main),
        ("Step 04 · K-means 市场状态聚类与稳定性检验", step04_regime_clustering.main),
        ("Step 05 · 扩窗滚动验证与三层消融风险分类", step05_risk_classification.main),
        ("Step 06 · 约束分批购汇优化与样本外仿真", step06_purchase_optimization.main),
        ("Step 07 · 参数敏感性与稳健性检验", step07_sensitivity_and_robustness.main),
        ("Step 08 · 学术规范图表生成", step08_visualization.main),
    ]

    t0 = time.time()
    for name, fn in steps:
        if args.skip_collect and name.startswith("Step 01"):
            print(f"\n>>> Skipping {name} (--skip-collect)")
            continue
        print(f"\n{'=' * 65}\n>>> Running {name}\n{'=' * 65}")
        ts = time.time()
        fn()
        print(f"<<< Finished {name} in {time.time() - ts:.2f}s")
    print(f"\nAll pipeline steps completed in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()
