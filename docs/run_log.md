# 实验与验收运行日志（Run Log）

参照数学建模仓库规范，按时间顺序记录每次数据采集、清洗、建模、跨模型复核与自动化验收结果，确保所有结论完全可追溯、可复现。

| 日期 | 阶段 | 输入数据与来源 | 执行指令 / 方法 | 发现的问题与修订 | 核验结论 | 下一步 |
|---|---|---|---|---|---|---|
| 2026-12-15 | 选题论证与接口实测 | AKShare 1.20.78 公开接口、ECB 官方直链 ZIP | 多模型（DeepSeek V4 Pro/1214、GLM-5.4、GPT-6.3 Astra、Gemini 4 Neon）两阶段评审与接口实测 | 淘汰可转债打新（2022 新规 2 年经验+10 万门槛且限流）、逆回购/REITs（限流）、农产品 CPI（仅 227 行）与需审批数据源；锁定 `fx_boc_rate_sina` + `bond_zh_us_yield_em` + ECB 三源架构 | GPT-6.3 Astra 与 Gemini 联合终审拍板方案 E（总分 47.5/50） | 融合 `2023_mathmodel_solve` 规范搭建工程骨架 |
| 2026-12-15 | Step 01 三源采数 | AKShare `fx_boc_rate_sina`（USD/JPY/EUR/GBP）、`bond_zh_us_yield_em`、ECB `eurofxref-hist.zip` | `python 02_代码/step01_collect_data.py` | 确认 AKShare 1.20.44+ 新接口名；确认中行卖出价为合并列 `中行钞卖价/汇卖价` | 成功保存 6 份只读原始文件与 SHA-256 台账 `01_数据/sources_registry.csv`（均更新至 2026-12-14/15） | 执行 Step 02 三源滞后对齐与特征工程 |
| 2026-12-15 | Step 02–03 清洗与多源证据 | 6 份 `01_数据/raw/*.csv` | `step02_clean_and_features.py`、`step03_eda_and_evidence.py` | 统一每 100 外币报价；强制美债与 ECB 源日期 `<= t-1` 防止欧美时差泄漏；保留真实央行干预极值仅打标不误删 | 生成 5,611 行零缺失清洗面板；四币种中行中间价与 ECB 交叉价误差中位数均 <0.5%（0.34%–0.49%）；零售加点 USD 24.9bp、非美 38–42bp | 执行 Step 04 聚类与 Step 05 扩窗分类 |
| 2026-12-15 | Step 04–06 聚类、消融分类与分批策略 | `01_数据/processed/fx_features_clean.csv` | `step04..step06` | 严格 2022–2025 扩窗（5 日 purge gap）+ 2026 独立测试集；初始绘图 `boxplot(labels=...)` 在 Matplotlib 3.11 弃用，修订为 `tick_labels=` | 美元 K=3 Boot-ARI=0.970；2026 USD F3 PR-AUC 为基线 3.17 倍；揭示 2023–2025 外币走强 vs 2026 人民币升值的跨周期非对称保护规律 | 送交多模型交叉审计 |
| 2026-12-15 | 跨模型审计与 Step 07 升级 | `outputs/tables/*.csv`, `outputs/validation/*.csv` | GPT-6.3 Astra、GLM-5.4、DeepSeek 1214 独立交叉复核；升级 `io_utils.py` 与 `step07` | 采纳审计意见：新增块长 10 日 Moving Block Bootstrap（解决重叠窗口自相关）、补充 5 年相对幅度 %、诚实披露 2026 美元仅 11 个正例与日元线性模型失效 | `pytest` 10 项全通过（10 passed in 2.08s）；2023–2025 美元/欧/镑 CVaR95 降幅与 2026 美元 M1 相对 DCA 节费（+1,010.83 元）均通过 95% 分块 Bootstrap 检验 | 生成开题报告、研究报告（Word+PDF）与 8 页 PPT |
