"""固定阈值用于分类，固定人数用于名单排序。两者回答不同问题。"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from common import NUM, CAT, DATA, OUT, SEED


def load(split):
    df = pd.read_csv(DATA / f"{split}.csv")
    # 白名单只接收本轮活动前假定可见的字段，不使用通话时长等信息。
    return df[NUM + CAT], df.y.eq("yes").astype(int).to_numpy()


def ranking(y, scores):
    k = len(y) // 5
    # 预设随机种子处理分数相同的记录，避免用标签打破平局。
    order = np.lexsort((np.random.default_rng(SEED).random(len(y)), -scores))
    hits = int(y[order[:k]].sum())
    return dict(n=len(y), total_yes=int(y.sum()), selected=k, hits=hits,
                expected_random_hits=k*y.mean(), selected_rate=hits/k,
                random_rate=y.mean(), lift=(hits/k)/y.mean())


def evaluate(model, x, y):
    scores = model.predict_proba(x)[:, 1]
    pred = scores >= .5
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=p, recall=r, f1=f,
                roc_auc=roc_auc_score(y, scores), ap=average_precision_score(y, scores)), scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="锁定方案后才读取测试集")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    x, y = load("train")
    prep = ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    pipe = Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=1500, random_state=SEED))])
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    grid = GridSearchCV(pipe, {"lr__C": [.1, 1, 10], "lr__class_weight": [None, "balanced"]},
                        scoring="average_precision", cv=folds, error_score="raise").fit(x, y)
    cv = pd.DataFrame(grid.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    cv.to_csv(OUT / "cv.csv", index=False)
    print(grid.best_params_, "CV AP", grid.best_score_)
    if not args.final:
        return
    baseline = DummyClassifier(strategy="most_frequent").fit(x, y)
    xt, yt = load("test")
    base, _ = evaluate(baseline, xt, yt)
    metrics, scores = evaluate(grid, xt, yt)
    pd.DataFrame([base, metrics], index=["majority", "logistic"]).to_csv(OUT / "metrics.csv")
    rank = ranking(yt, scores)
    # 对照同等名额的简单业务规则。两组分数相同时均按相同的随机顺序取人。
    rule = ranking(yt, xt.poutcome.eq("success").to_numpy(dtype=float))
    pd.DataFrame([rule, rank], index=["prior_success", "logistic"]).to_csv(OUT / "ranking.csv")
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    values = [rank["random_rate"]*100, rule["selected_rate"]*100, rank["selected_rate"]*100]
    bars = ax.barh(["Random (expected)", "Past success first", "Logistic"], values,
                   color=["#8293A3", "#D3964E", "#146C72"])
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.margins(x=.3)
    ax.set(xlabel="Subscription rate (%)", title=f"Test n={len(yt)}, selected k={rank['selected']}")
    fig.savefig(OUT / "ranking.png", dpi=180)


if __name__ == "__main__":
    main()
