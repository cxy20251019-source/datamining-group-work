"""检查 UCI 旧版字段。异常记录先核实，避免按极值或相似画像误删。"""
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import RAW, DATA, SEED, read_raw


def prepare(df):
    DATA.mkdir(exist_ok=True, parents=True)
    audit = pd.DataFrame({"missing": df.isna().sum(), "unknown": df.eq("unknown").sum()})
    audit.to_csv(DATA / "quality.csv")
    if df.isna().any().any():
        raise ValueError("发现意外空值，请查看 quality.csv，核对原文件再决定插补规则")
    for c in "age balance day duration campaign pdays previous".split():
        v = pd.to_numeric(df[c], errors="raise")
        if not np.isfinite(v).all() or (v % 1 != 0).any():
            raise ValueError(c)
        df[c] = v.astype(int)
    if ((df.age <= 0) | (df.previous < 0) | (df.pdays < -1) | (df.duration < 0)
            | (df.campaign < 1) | ~df.day.between(1, 31)).any():
        raise ValueError("取值超出业务范围，请复核原文件")
    for c in ["housing", "loan", "default"]:
        if not df[c].isin(["yes", "no"]).all():
            raise ValueError(c)
    # 贷款类型数表示有几种贷款，无法推断余额或负债率。
    df["loan_types"] = df[["housing", "loan"]].eq("yes").sum(axis=1)
    info = dict(rows_in=len(df), rows_out=len(df), exact_repeats=int(df.duplicated().sum()),
                negative_balances=int((df.balance < 0).sum()),
                check_prior=int(((df.previous == 0) != (df.pdays == -1)).sum()))
    (DATA / "audit.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    if info["exact_repeats"]:
        raise ValueError("存在整行重复，先核对来源并记录处理依据，再进行划分")
    train, test = train_test_split(df, test_size=.2, stratify=df.y, random_state=SEED)
    for name, part in [("train", train), ("test", test)]:
        part.to_csv(DATA / f"{name}.csv", index=False)
    print(info)


if __name__ == "__main__":
    path = RAW / "bank.csv"
    source = json.loads((RAW / "source.json").read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("源文件校验失败")
    prepare(read_raw(path))
