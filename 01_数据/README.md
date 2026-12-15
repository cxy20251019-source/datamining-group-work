# 01_数据 目录说明

本目录参考科研级数模仓库规范，严格实行**原始数据只读留存、中间校验可追溯、清洗特征分离**的三层数据架构，并配套来源登记表 `sources_registry.csv`。

## 目录结构

```text
01_数据/
├── raw/                      # 原始采集数据（严禁修改，保留原始每100外币报价与原始列名）
│   ├── boc_fx_USD.csv        # 中国银行美元牌价（AKShare fx_boc_rate_sina）
│   ├── boc_fx_JPY.csv        # 中国银行日元牌价（AKShare fx_boc_rate_sina）
│   ├── boc_fx_EUR.csv        # 中国银行欧元牌价（AKShare fx_boc_rate_sina）
│   ├── boc_fx_GBP.csv        # 中国银行英镑牌价（AKShare fx_boc_rate_sina）
│   ├── bond_zh_us_yield.csv  # 中美 2Y/5Y/10Y/30Y 国债收益率（AKShare bond_zh_us_yield_em）
│   └── ecb_eurofxref_hist.csv# 欧洲央行官方历史参考汇率（eurofxref-hist.zip）
├── interim/                  # 三源时区滞后对齐、交叉误差核验与清洗审计表
│   ├── aligned_fx_panel.csv
│   ├── cross_source_validation.csv
│   └── cleaning_audit_log.csv
├── processed/                # 2022–2026 清洗后合规特征面板（含严格滞后外生特征）
│   ├── fx_features_clean.csv
│   └── fx_with_regimes_for_viz.csv
└── sources_registry.csv      # 全来源台账（机构、接口、日期范围、行数、SHA-256 哈希前缀）
```

## 合规与真实性声明

1. 全部三组数据均为**官方或权威财经公开免登录接口/直链**，不涉及个人隐私、不绕过登录或反爬机制，采集请求速率控制在每秒不超过 1 次。
2. 严禁使用任何随机模拟数据替代真实市场行情；`raw/` 文件经 SHA-256 摘要登记于 `sources_registry.csv`。
3. 严防跨时区前视泄漏：美债收盘与欧洲央行 16:00 CET 发布均晚于中国日间牌价，进入中国交易日 $t$ 的宏观特征严格限制为源日期 $\le t-1$ 自然日。
