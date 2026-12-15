# 运行说明

在仓库的 `02_代码` 目录打开终端。用 Python 3.13 和独立虚拟环境安装依赖，版本见 requirements.txt。随机种子为 42。

```powershell
python -m pip install -r requirements.txt
python test_offline.py
```

自检只在临时目录构造测试输入并模拟下载，不访问网络，不生成可用于报告的结果。

## 获教师确认后

```powershell
python 01_collect.py --teacher-approved
python 02_prepare.py
python 03_eda.py
python 04_model.py
```

1. 采集仅运行一次。核对 `../01_数据/raw/source.json` 中的时间、记录数、列名及 SHA-256。已附原始数据和来源记录时从第二步复跑。若版本或样本量不符，先核查。
2. 清洗结果在 `../01_数据/processed/`。quality.csv 区分空值与未知类别，audit.json 给出行数、重复、负余额和历史记录矛盾数。意外空值、整行重复等会触发停止。根据来源核实后修订规则并记录影响。train.csv 和 test.csv 合起来是清洗数据，按标签分层 8∶2 划分。
3. `../03_报告/results/` 中的 summary、correlations、prior_outcomes 三张表分别给出训练集描述统计、Spearman 相关和分组认购情况。核查 exploration.png 的极值和各组样本数，逐图补充发现。
4. 默认只读训练集。五折内拟合预处理，比较 C 取 0.1、1、10 及类别权重默认或 balanced 的六种组合。按平均 AP 选参，查看 cv.csv 中的均值与波动。
5. 锁定变量、参数范围和名额后，执行 `python 04_model.py --final`。同一流程重训后读取测试集。metrics.csv 中 tn、fp、fn、tp 以认购为正类。ranking.csv 列出各策略人数、命中数、认购率、随机期望与提升倍数，ranking.png 展示比较。禁止按测试结果反复挑参数。

每次修改清洗或模型方案，请另存当次结果，记录日期、原因、改动、影响及对应提交号。
