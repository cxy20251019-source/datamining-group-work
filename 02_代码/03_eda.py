"""仅在训练集探索。图形对应的计数表用来核实分母。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import DATA, OUT

OUT.mkdir(exist_ok=True, parents=True)
train = pd.read_csv(DATA / "train.csv")
train["subscribed"] = train.y.eq("yes").astype(int)
cols = ["age", "balance", "previous", "loan_types", "subscribed"]
train[cols].describe().to_csv(OUT / "summary.csv")
train[cols].corr(method="spearman").to_csv(OUT / "correlations.csv")
groups = train.groupby("poutcome").subscribed.agg(["size", "sum", "mean"]).sort_values("mean")
groups.to_csv(OUT / "prior_outcomes.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
ax[0].boxplot(train.balance, orientation="horizontal")
ax[0].set(xlabel="Annual average balance (EUR)", yticks=[], title=f"Training records (n={len(train)})")
labels = [f"{g} (n={n})" for g, n in groups["size"].items()]
bars = ax[1].barh(labels, groups["mean"] * 100, color="#146C72")
ax[1].bar_label(bars, fmt="%.1f%%", padding=3)
ax[1].margins(x=.25)
ax[1].set(xlabel="Subscription rate (%)", title="Previous campaign outcome")
fig.savefig(OUT / "exploration.png", dpi=180)
