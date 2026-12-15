# 02_代码 运行与架构说明

本目录融合《数据挖掘与分析》任务书表 6 规范与数学建模工程化标准，按“公共工具 + 8 步顺序流水线 + 单元测试”组织，全相对路径，固定随机种子 `RANDOM_SEED = 42`，支持从头到尾一键复现或跳过网络采集的离线复跑。

## 运行环境

- Python 3.11+（本项目实测环境：Python 3.13，Windows）
- 安装依赖：
  ```bash
  pip install -r 02_代码/requirements.txt
  ```

## 执行顺序（从仓库根目录运行）

| 步骤 | 脚本文件 | 核心职责 | 主要输出 |
|---|---|---|---|
| 01 | `02_代码/step01_collect_data.py` | 免登录采集三源真实数据并写入 SHA-256 来源台账 | `01_数据/raw/*.csv`, `01_数据/sources_registry.csv` |
| 02 | `02_代码/step02_clean_and_features.py` | 单位统一、严格 `t-1` 时区滞后对齐、质检审计与 F1/F3 特征构造 | `01_数据/interim/*.csv`, `01_数据/processed/fx_features_clean.csv` |
| 03 | `02_代码/step03_eda_and_evidence.py` | 描述统计、三源交叉校验、银行零售加点与利率平价相关性 | `outputs/tables/eda_*.csv` |
| 04 | `02_代码/step04_regime_clustering.py` | 仅用训练集拟合 K-means 市场状态聚类、肘部/轮廓/ARI 稳定性检验 | `outputs/tables/regime_cluster_profiles.csv`, `outputs/validation/clustering_k_stability.csv` |
| 05 | `02_代码/step05_risk_classification.py` | 2022–2025 扩窗滚动 CV（5 日 purge gap）+ F1/F2/F3 消融 + 2026 独立测试 | `outputs/tables/classification_*.csv`, `outputs/tables/test2026_daily_signals.csv` |
| 06 | `02_代码/step06_purchase_optimization.py` | 四大出境情景约束分批购汇仿真（对比一次性、等额、均线与模型策略） | `outputs/tables/strategy_*.csv` |
| 07 | `02_代码/step07_sensitivity_and_robustness.py` | 窗口 $T$、阈值 $\tau$、标签 $(h,q)$、滚动起点 Bootstrap、ECB 时移检验 | `outputs/validation/sens_*.csv` |
| 08 | `02_代码/step08_visualization.py` | 生成 7 张 300 DPI 中文学术规范图表 | `outputs/figures/fig01..fig07.png` |

## 一键运行与自动化测试

```bash
# 完整执行（含在线采集三源公开数据）
python 02_代码/run_all.py

# 使用已保存的 01_数据/raw/ 离线全流程复现
python 02_代码/run_all.py --skip-collect

# 运行防泄漏、数据完整性与策略数学不变量单元测试
pytest
```
