"""Generate eight publication-width Chinese FX figures at 300 DPI."""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from threadpoolctl import threadpool_limits

from common.config import (
    CURRENCY_SCENARIOS, F1_COLS, F2_CLUSTER_DIST_COLS, F3_MACRO_COLS,
    FIGURES_DIR, FINAL_TRAIN_END, PROCESSED_DIR,
    RANDOM_SEED, TABLES_DIR, TEST_END, TEST_START, VALIDATION_DIR,
)
from common.io_utils import compute_cvar_upper, ensure_dirs, load_csv
from step05_risk_classification import (
    build_fold_matrices, compute_calibration_diagnostics, fit_predict_model, make_purged_split,
)

DPI = 300
WIDTH = 6.5  # 165.1 mm on paper
CURRENCIES = ("USD", "EUR", "GBP", "JPY")
PERIODS = (("val2023_2025", "2023–2025 外币走强期"), ("test2026", "2026 人民币升值期"))
STRATEGIES = {
    "B1": ("B1_LumpSum", "#5A6068", "--", "o"),
    "B2": ("B2_EqualDCA", "#99621F", ":", "s"),
    "B3": ("B3_MA20Rule", "#8B527F", "-.", "^"),
    "M1": ("M1_LogRegF3_Alert", "#173E67", "-", "D"),
    "M2": ("M2_LogRegF3_Hybrid", "#537CAA", "--", "v"),
    "M3": ("M3_DynamicRiskBudget", "#007F77", "-.", "P"),
}
INK, GRAY, RED, SHADE = "#202C3A", "#677482", "#9B3E39", "#F1EBDD"
NAVY, TEAL = STRATEGIES["M1"][1], STRATEGIES["M3"][1]
CURRENCY_STYLES = dict(zip(CURRENCIES, (
    (NAVY, "o", "-"), (TEAL, "s", "--"), ("#99621F", "^", "-."), ("#8B527F", "D", ":"),
)))


def configure_style() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "PingFang SC")
    font = next((name for name in candidates if name in installed), None)
    if font is None:
        raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render Chinese labels.")
    plt.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 8,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlepad": 6,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "grid.color": "#DEE3E8", "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.fontsize": 7, "figure.facecolor": "white",
        "savefig.dpi": DPI,
    })


def export(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURES_DIR / filename, dpi=DPI)
    plt.close(fig)


def panel(ax: plt.Axes, title: str, grid_axis: str = "y") -> None:
    ax.set_title(title, loc="left", color=NAVY)
    ax.grid(axis=grid_axis)


def right_axis(ax: plt.Axes, label: str, color: str) -> plt.Axes:
    twin = ax.twinx()
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(color)
    twin.spines[["left", "bottom"]].set_visible(False)
    twin.set_ylabel(label, color=color)
    twin.tick_params(axis="y", colors=color)
    return twin


def zero_line(ax: plt.Axes, *, vertical: bool = False) -> None:
    draw = ax.axvline if vertical else ax.axhline
    draw(0, lw=0.8, ls="--", color=GRAY, zorder=1)


def currency_legend() -> list[Line2D]:
    return [
        Line2D([], [], color=color, marker=marker, ls=ls, ms=3, label=code)
        for code, (color, marker, ls) in CURRENCY_STYLES.items()
    ]


def fig01_four_currency_trends() -> None:
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.55), sharex=True, layout="constrained")
    split = pd.Timestamp(TEST_START)
    for letter, code, ax in zip("abcd", CURRENCIES, axes.flat):
        sub = df.loc[df["currency"].eq(code)].sort_values("date")
        meta = CURRENCY_SCENARIOS[code]
        rate = sub["sell_rate"] * (100 if code == "JPY" else 1)
        panel(ax, f"({letter}) {meta['cn_name']}（{code}，n={len(sub)}）")
        ax.axvspan(split, sub["date"].max(), color=SHADE, lw=0)
        ax.axvline(split, lw=0.65, color=GRAY, ls=":")
        ax.plot(sub["date"], rate, color=NAVY, lw=1.0, zorder=3)
        ax.margins(y=0.22)
        for label, idx, offset, marker in (
            ("高", rate.idxmax(), 4, "^"), ("低", rate.idxmin(), -4, "v"),
        ):
            date, value = sub.loc[idx, "date"], rate.loc[idx]
            early = date < sub["date"].quantile(0.2)
            late = date > sub["date"].quantile(0.8)
            ax.scatter(date, value, marker=marker, s=13, color=NAVY, zorder=4)
            dx = 2 if early else -2 if late else 0
            align = "left" if early else "right" if late else "center"
            if code == "JPY":
                dx, offset, align = (12, 8, "left") if label == "高" else (-9, -10, "right")
            ax.annotate(f"{label} {value:.3f}", (date, value),
                        xytext=(dx, offset), textcoords="offset points", ha=align,
                        va="bottom" if offset > 0 else "top", fontsize=7, color=NAVY)
        twin = right_axis(ax, "中美 10 年利差（%）", TEAL)
        twin.plot(sub["date"], sub["cn_us_spread_10y_lag1"], color=TEAL, lw=0.7, ls="-.", alpha=0.75)
        twin.axhline(0, color=TEAL, lw=0.5, ls=":", alpha=0.5)
        twin.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_ylabel(f"卖出价（{meta['unit_label']}）")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.legend(handles=[
        Line2D([], [], color=NAVY, label="中行现汇卖出价"),
        Line2D([], [], color=TEAL, ls="-.", label="滞后一期中美利差"),
        Line2D([], [], marker="s", color=SHADE, ls="none", label="2026 留出期"),
    ], loc="outside lower center", ncol=3)
    export(fig, "fig01_four_currency_trends_and_spread.png")


def fig02_cross_source_and_markup() -> None:
    cv = load_csv(TABLES_DIR / "eda_cross_source_validation.csv").set_index("currency").loc[list(CURRENCIES)]
    shifts = load_csv(VALIDATION_DIR / "sens_ecb_shift_stability.csv")
    daily = load_csv(PROCESSED_DIR / "fx_features_clean.csv")
    markup = [
        daily.loc[daily["currency"].eq(code), "audit_retail_markup_sameday"].dropna().to_numpy() * 1e4
        for code in CURRENCIES
    ]
    fig, (ax, audit_ax) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.42), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.14, 1]},
    )
    x = np.arange(len(CURRENCIES))
    rng = np.random.default_rng(RANDOM_SEED)
    panel(ax, "(a) 日度零售加点与买卖点差")
    for i, values in enumerate(markup):
        jitter = np.clip(rng.normal(0, 0.058, values.size), -0.16, 0.16)
        ax.scatter(i - 0.08 + jitter, values, s=2, lw=0, color="#527694", alpha=0.20, zorder=2)
    ax.boxplot(
        markup, positions=x - 0.08, widths=0.28, manage_ticks=False,
        patch_artist=True, showfliers=False, zorder=3,
        boxprops={"facecolor": "#DEEAF3", "edgecolor": NAVY, "linewidth": 0.8},
        medianprops={"color": NAVY, "linewidth": 1.35},
        whiskerprops={"color": NAVY, "linewidth": 0.75},
        capprops={"color": NAVY, "linewidth": 0.75},
    )
    for i, (code, values) in enumerate(zip(CURRENCIES, markup)):
        q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.text(i, 0.97, f"{med:.1f}\n[{q1:.1f}, {q3:.1f}]", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=NAVY, linespacing=1.22)
        shifted = shifts.loc[shifts["currency"].eq(code) & shifts["day_shift"].abs().eq(1),
                             "retail_markup_median_bp"]
        x_shift = i + 0.20
        ax.vlines(x_shift, shifted.min(), shifted.max(), color=RED, lw=1.05, zorder=5)
        ax.hlines([shifted.min(), shifted.max()], x_shift - 0.055, x_shift + 0.055,
                  color=RED, lw=0.9, zorder=5)
        ax.scatter(i + 0.36, cv.loc[code, "boc_rel_spread_median_bp"], marker="D",
                   s=19, color=INK, edgecolor="white", lw=0.45, zorder=6)
    zero_line(ax)
    low, high = min(v.min() for v in markup), max(v.max() for v in markup)
    ax.set(ylim=(low - 0.035 * (high - low), high + 0.23 * (high - low)),
           xlim=(-0.55, 3.55), ylabel="卖出价对 ECB 加点（bp）")
    ax.set_xticks(x, CURRENCIES)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.legend(handles=[
        Line2D([], [], marker="_", color=NAVY, ls="none", label="中位数及 [Q1, Q3]"),
        Line2D([], [], marker="D", color=INK, ls="none", ms=4, label="中行买卖点差中位数"),
        Line2D([], [], marker="|", color=RED, ls="none", ms=8, label="加点中位数（±1 日时移范围）"),
    ], loc="upper left", bbox_to_anchor=(0, -0.12), borderaxespad=0)

    panel(audit_ax, "(b) 中行中间价与 ECB 交叉价误差", "x")
    med = cv["mid_vs_ecb_median_pct"].to_numpy()
    p95 = cv["mid_vs_ecb_p95_pct"].to_numpy()
    audit_ax.axvline(1.0, color=RED, ls="--", lw=1.0, label="1.0% 参考线", zorder=1)
    audit_ax.hlines(x, med, p95, color="#93A1AE", lw=1.15, zorder=2)
    audit_ax.scatter(med, x, s=21, marker="o", facecolor="white", edgecolor=NAVY, zorder=3, label="中位数")
    audit_ax.scatter(p95, x, s=23, marker="s", color=NAVY, zorder=3, label="P95")
    for i, left, right in zip(x, med, p95):
        audit_ax.annotate(f"{left:.2f}", (left, i), (-4, 5), textcoords="offset points",
                          ha="right", va="bottom", fontsize=7, color=NAVY)
        audit_ax.annotate(f"{right:.2f}", (right, i), (4, 5), textcoords="offset points",
                          ha="left", va="bottom", fontsize=7, color=NAVY)
    audit_ax.set(ylim=(3.55, -0.58), xlim=(0, max(1.0, p95.max()) + 0.32), xlabel="绝对相对误差（%）")
    audit_ax.set_yticks(x, [f"{code}\nn={cv.loc[code, 'n_common_ecb_days']}" for code in CURRENCIES])
    audit_ax.xaxis.set_major_locator(MaxNLocator(5))
    handles, labels = audit_ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    order = ("中位数", "P95", "1.0% 参考线")
    audit_ax.legend([unique[label] for label in order], order, ncol=3,
                    loc="upper center", bbox_to_anchor=(0.5, -0.22),
                    borderaxespad=0, columnspacing=0.8, handlelength=1.35)
    export(fig, "fig02_retail_markup_and_cross_source.png")





def fig03_regime_clustering() -> None:
    stability = load_csv(VALIDATION_DIR / "clustering_k_stability.csv")
    daily = load_csv(PROCESSED_DIR / "fx_with_regimes_for_viz.csv", parse_dates=["date"])
    profiles = load_csv(TABLES_DIR / "regime_cluster_profiles.csv")
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.25), layout="constrained")
    for ax, col, title, ylabel in (
        (axes[0, 0], "silhouette", "(a) 训练集聚类质量", "轮廓系数"),
        (axes[0, 1], "bootstrap_ari_mean", "(b) 重抽样聚类稳定性", "平均调整兰德指数（ARI）"),
    ):
        panel(ax, title)
        ax.axvspan(2.88, 3.12, color=SHADE, lw=0)
        for code, (color, marker, ls) in CURRENCY_STYLES.items():
            sub = stability.loc[stability["currency"].eq(code)].sort_values("k")
            ax.plot(sub["k"], sub[col], color=color, marker=marker, ls=ls, lw=1.0, ms=3.7)
        ax.set(xlabel="聚类簇数 K", ylabel=ylabel)
        ax.set_xticks([2, 3, 4, 5])
        ax.yaxis.set_major_locator(MaxNLocator(5))
    fig.legend(handles=currency_legend(), loc="outside upper center", ncol=4,
               columnspacing=1.4, handlelength=1.6)

    split = pd.Timestamp(TEST_START)
    for letter, code, ax in zip("cd", ("USD", "JPY"), axes[1]):
        sub = daily.loc[daily["currency"].eq(code)].sort_values("date")
        scale = 100 if code == "JPY" else 1
        panel(ax, f"({letter}) {code} 市场状态与留出期外推")
        ax.axvspan(split, sub["date"].max(), color=SHADE, lw=0)
        ax.axvline(split, lw=0.65, color=GRAY, ls=":")
        ax.plot(sub["date"], sub["sell_rate"] * scale, color="#B7BFC7", lw=0.55)
        prof = profiles.loc[profiles["currency"].eq(code)].set_index("regime_id")
        for cid, (color, marker) in enumerate(((TEAL, "o"), ("#99621F", "^"), ("#8B527F", "s"))):
            days = sub.loc[sub["regime_id"].eq(cid)]
            rate = prof.loc[cid, "train_5d_surge_rate_pct"]
            ax.scatter(days["date"], days["sell_rate"] * scale, s=5.5, lw=0,
                       color=color, marker=marker, alpha=0.78, label=f"C{cid} {rate:.1f}%")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylabel(f"卖出价（{CURRENCY_SCENARIOS[code]['unit_label']}）")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, title="训练集各簇急涨率",
                  title_fontsize=7, columnspacing=0.9, handletextpad=0.2, borderaxespad=0)
    export(fig, "fig03_regime_clustering_and_stability.png")


def fig04_ablation_and_coefs() -> None:
    test = load_csv(TABLES_DIR / "classification_test2026_ablation.csv")
    coefficients = load_csv(TABLES_DIR / "logreg_f3_coefficients.csv")
    fig, (ax, heat) = plt.subplots(
        1, 2, figsize=(WIDTH, 4.35), layout="constrained",
        gridspec_kw={"width_ratios": [0.97, 1.13]},
    )
    panel(ax, "(a) 2026 留出集消融对比")
    specs = [
        ("Baseline", "Baseline_MA20Rule", "20 日均线", "#A1A9B2", ""),
        ("F1", "LogReg", "F1 逻辑回归", "#6F96B9", "//"),
        ("F2", "LogReg", "F2 逻辑回归", TEAL, ".."),
        ("F3", "LogReg", "F3 逻辑回归", NAVY, ""),
        ("F3", "DecisionTree", "F3 决策树", "#99621F", "xx"),
    ]
    order = list(CURRENCIES)
    base = test.loc[test["model_family"].eq("Baseline_Prevalence")].set_index("currency").loc[order, "pr_auc"]
    x = np.arange(len(order))
    width = 0.16
    for i, (features, family, label, color, hatch) in enumerate(specs):
        rows = test.loc[test["feature_set"].eq(features) & test["model_family"].eq(family)]
        lift = rows.set_index("currency").loc[order, "pr_auc"] / base
        ax.bar(x + (i - 2) * width, lift, width=width, color=color, edgecolor="white",
               linewidth=0.3, hatch=hatch, label=label, zorder=2)
    ax.axhline(1, color=RED, lw=0.85, ls="--", label="随机基准")
    ax.set_xticks(x, [f"{code}\n{base[code]:.1%}" for code in order])
    ax.set(xlabel="币种及留出期正例率", ylabel="PR-AUC / 正例率（倍）")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
              columnspacing=1.0, handlelength=1.2, borderaxespad=0)

    labels = [
        "1 日对数涨幅", "5 日对数涨幅", "20 日对数涨幅", "5 日波动率", "20 日波动率",
        "20 日均线偏离", "中行相对点差", "距低波簇 C0", "距中波簇 C1", "距高波簇 C2",
        "中美 2 年利差变动", "中美 10 年利差变动", "ECB 美元强弱变动", "中行对 ECB 加点",
    ]
    matrix = coefficients.pivot(index="feature", columns="currency", values="std_coef")
    matrix = matrix.loc[F1_COLS + F2_CLUSTER_DIST_COLS + F3_MACRO_COLS, order]
    vmax = np.abs(matrix.to_numpy()).max()
    heat.set_title("(b) F3 标准化系数（2022–2025）", loc="left", color=NAVY)
    im = heat.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    heat.set_xticks(x, order)
    heat.set_yticks(np.arange(len(matrix)), labels)
    heat.tick_params(axis="y", length=0, pad=3)
    for row, values in enumerate(matrix.to_numpy()):
        for col, value in enumerate(values):
            heat.text(col, row, f"{value:+.2f}", ha="center", va="center", fontsize=6.8,
                      color="white" if abs(value) > 0.62 * vmax else INK)
    for boundary in (6.5, 9.5):
        heat.axhline(boundary, color=INK, lw=0.8)
    bar = fig.colorbar(im, ax=heat, fraction=0.046, pad=0.05)
    bar.locator = MaxNLocator(5)
    bar.update_ticks()
    heat.set_xlabel("分组依次为单币、聚类和宏观特征")
    export(fig, "fig04_ablation_pr_roc_and_coefs.png")


def fig05_cross_cycle_block_bootstrap() -> None:
    comparisons = [("M1", "B1"), ("M3", "B1"), ("M1", "B2"), ("M3", "B2")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.25), sharey=True, layout="constrained")
    handles = []
    for model, baseline in comparisons:
        color = STRATEGIES[model][1]
        handles.append(Line2D([], [], marker="o" if baseline == "B1" else "s", color=color,
                              markerfacecolor=color if baseline == "B1" else "white",
                              ms=4, lw=1, label=f"{model} 相对 {baseline}"))

    for col, ((period, period_label), file_tag) in enumerate(zip(PERIODS, ("val2023_2025", "2026"))):
        bb = load_csv(VALIDATION_DIR / f"sens_block_bootstrap_{file_tag}.csv").set_index(["comparison", "currency"])
        expected = bb.index.get_level_values("currency").map(lambda code: CURRENCY_SCENARIOS[code]["window_days"])
        if not bb["block_len"].eq(expected).all():
            raise ValueError("Fig05 requires window-matched blocks (L=T). Rerun Step 07.")
        summary = load_csv(TABLES_DIR / f"strategy_{period}_summary.csv")
        budget = summary.loc[summary["strategy"].eq(STRATEGIES["B1"][0])].set_index("currency")["mean_cost_cny"]
        scale = 1e4 / budget.loc[list(CURRENCIES)].to_numpy()
        for row, (metric, metric_label) in enumerate((("mean", "均值"), ("cvar95", "CVaR95"))):
            ax = axes[row, col]
            panel(ax, f"({'abcd'[2 * row + col]}) {period_label} · {metric_label}", "x")
            zero_line(ax, vertical=True)
            for j, (model, baseline) in enumerate(comparisons):
                comparison = f"{STRATEGIES[baseline][0]} - {STRATEGIES[model][0]}"
                stats = bb.loc[comparison].loc[list(CURRENCIES)]
                center = stats[f"{metric}_save_cny"].to_numpy() * scale
                lo = stats[f"{metric}_ci95_lo"].to_numpy() * scale
                hi = stats[f"{metric}_ci95_hi"].to_numpy() * scale
                y = np.arange(len(CURRENCIES)) + (j - 1.5) * 0.18
                color = STRATEGIES[model][1]
                ax.hlines(y, lo, hi, color=color, lw=0.95, zorder=2)
                ax.vlines(lo, y - 0.044, y + 0.044, color=color, lw=0.75, zorder=2)
                ax.vlines(hi, y - 0.044, y + 0.044, color=color, lw=0.75, zorder=2)
                ax.scatter(center, y, s=12, c=color if baseline == "B1" else "white",
                           edgecolor=color, lw=0.85, marker="o" if baseline == "B1" else "s", zorder=3)
                significant = stats[f"{metric}_p_holm"].to_numpy() < 0.05
                for endpoint, yy in zip(np.maximum(hi, center)[significant], y[significant]):
                    ax.annotate("*", (endpoint, yy), (3, 0), textcoords="offset points",
                                color=color, weight="bold", fontsize=9, ha="left", va="center")
            ax.set_yticks(np.arange(len(CURRENCIES)), CURRENCIES)
            for boundary in (0.5, 1.5, 2.5):
                ax.axhline(boundary, color="#E9EDF0", lw=0.5, zorder=0)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_ylim(3.46, -0.46)
            ax.tick_params(axis="y", length=0, labelleft=True)

    for row in axes:
        left = min(ax.get_xlim()[0] for ax in row)
        right = max(ax.get_xlim()[1] for ax in row)
        for ax in row:
            ax.set_xlim(left, right + (right - left) * 0.075)
    for ax in axes[-1]:
        ax.set_xlabel("基准策略 − 模型策略（bp）")
    fig.legend(handles=handles, loc="outside lower center", ncol=4, columnspacing=1.1,
               title="以 B1 平均成本归一化，正值为节约，窗口匹配块长 L=T\n95% 分块 Bootstrap 区间，* 为 Holm 校正后 p < 0.05",
               title_fontsize=7)
    export(fig, "fig05_strategy_cost_and_cvar_comparison.png")





def fig06_case_trajectories_and_cost_distribution() -> None:
    replay = load_csv(TABLES_DIR / "case_replay_daily.csv", parse_dates=["start_date", "exec_date"])
    replay = replay.loc[replay["currency"].eq("USD")]
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH, 5.55), layout="constrained",
        gridspec_kw={"width_ratios": [1.13, 1]},
    )
    horizontal = {"orientation": "horizontal"} if matplotlib.__version_info__ >= (3, 10) else {"vert": False}
    for row, ((period, period_label), price_color) in enumerate(zip(PERIODS, (GRAY, RED))):
        trace, dist = axes[row]
        case = replay.loc[replay["period"].eq(period)].sort_values("day_idx")
        b1 = case.loc[case["strategy"].eq(STRATEGIES["B1"][0])]
        start, end = b1["start_date"].iloc[0], b1["exec_date"].iloc[-1]
        panel(trace, f"({'ac'[row]}) {period_label}")
        price = right_axis(trace, "中行卖出价（元/美元）", price_color)
        trace.set_zorder(price.get_zorder() + 1)
        trace.patch.set_visible(False)
        price.plot(b1["exec_date"], b1["sell_rate_exec"], color=price_color,
                   alpha=0.8, ls=(0, (3, 2.5)), lw=1.0)
        lo, hi = b1["sell_rate_exec"].agg(["min", "max"])
        spread = hi - lo
        price.set_ylim(lo - 0.15 * spread, hi + 0.56 * spread)
        price.yaxis.set_major_locator(MaxNLocator(5, prune="upper"))
        for code in ("B1", "B2", "M1", "M3"):
            strategy, color, ls, _ = STRATEGIES[code]
            days = case.loc[case["strategy"].eq(strategy)]
            dates = [start, *days["exec_date"]]
            completed = np.r_[0, days["cum_frac"].to_numpy()]
            cost = days["cum_cost_cny"].iloc[-1]
            trace.step(dates, completed, where="post", color=color, ls=ls, lw=1.4,
                       label=f"{code}  {cost:,.0f}")
        trace.set(ylim=(-0.035, 1.045), ylabel="累计购汇进度", xlabel=f"执行日期（{start.year} 年）")
        trace.set_yticks(np.linspace(0, 1, 5))
        trace.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        trace.set_xticks([start, start + (end - start) * 0.34, start + (end - start) * 0.68, end])
        trace.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        trace.margins(x=0.035)
        trace.legend(title="窗口终值成本（元）", title_fontsize=7, ncol=2, loc="upper left",
                     frameon=True, facecolor="white", edgecolor="#D6DDE4", framealpha=0.97,
                     borderpad=0.40, handlelength=1.7, columnspacing=0.65, handletextpad=0.45)

        roll = load_csv(TABLES_DIR / f"strategy_{period}_rolling_windows.csv").query("currency == 'USD'")
        samples = [
            roll.loc[roll["strategy"].eq(strategy), "rel_vs_start_bp"].to_numpy()
            for strategy, *_ in STRATEGIES.values()
        ]
        panel(dist, f"({'bd'[row]}) 滚动成本分布（n={len(samples[0])}）", "x")
        positions = np.arange(len(STRATEGIES))
        violins = dist.violinplot(samples, positions=positions, widths=0.77, showextrema=False, **horizontal)
        boxes = dist.boxplot(samples, positions=positions, widths=0.2,
                             patch_artist=True, manage_ticks=False, showfliers=False,
                             medianprops={"color": INK, "linewidth": 1.05},
                             whiskerprops={"color": GRAY, "linewidth": 0.65},
                             capprops={"color": GRAY, "linewidth": 0.65}, zorder=3, **horizontal)
        for body, box, (_, color, _, _) in zip(violins["bodies"], boxes["boxes"], STRATEGIES.values()):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.23)
            body.set_linewidth(0.8)
            box.set(facecolor="white", edgecolor=color, linewidth=0.8)
        cvars = [compute_cvar_upper(sample) for sample in samples]
        dist.vlines(cvars, positions - 0.30, positions + 0.30, color=RED, lw=1.8, zorder=5)
        zero_line(dist, vertical=True)
        dist.set_yticks(positions, list(STRATEGIES))
        dist.set(ylim=(5.60, -0.60), xlabel="相对首日预算的成本偏移（bp）")
        dist.tick_params(axis="y", length=0)
        dist.xaxis.set_major_locator(MaxNLocator(5))

    dist_axes = axes[:, 1]
    xlim = (min(ax.get_xlim()[0] for ax in dist_axes), max(ax.get_xlim()[1] for ax in dist_axes))
    for ax in dist_axes:
        ax.set_xlim(xlim)
    fig.legend(handles=[
        Line2D([], [], color=GRAY, ls="--", lw=1, label="执行日中行现汇卖出价"),
        Line2D([], [], color=RED, marker="|", ms=9, mew=1.6, ls="none", label="最差 5% 平均成本偏移（CVaR95）"),
    ], loc="outside lower center", ncol=2)
    export(fig, "fig06_usd_2026_trajectory_and_cost_dist.png")


def fig07_sensitivity_curves() -> None:
    windows = load_csv(VALIDATION_DIR / "sens_window_T.csv").query("currency == 'USD'")
    thresholds = load_csv(VALIDATION_DIR / "sens_threshold_tau.csv").query("currency == 'USD'").sort_values("tau")
    fig, (ax, risk_ax) = plt.subplots(1, 2, figsize=(WIDTH, 3.45), layout="constrained")
    panel(ax, "(a) 美元购汇窗口长度")
    ax.axvspan(27, 63, color=SHADE, lw=0)
    for code in ("B1", "B2", "M1", "M2", "M3"):
        strategy, color, ls, marker = STRATEGIES[code]
        sub = windows.loc[windows["strategy"].eq(strategy)].sort_values("window_days")
        ax.plot(sub["window_days"], sub["cvar95_cost_cny"] / 1e4, color=color,
                ls=ls, marker=marker, lw=1, ms=3.5, label=code)
    ax.set(xlabel="窗口长度（交易日）", ylabel="CVaR95（万元）")
    ax.set_xticks(sorted(windows["window_days"].unique()))
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              columnspacing=0.9, borderaxespad=0, handlelength=1.4)

    panel(risk_ax, "(b) 美元预警阈值")
    risk_ax.axvspan(0.30, 0.50, color=SHADE, lw=0)
    risk_ax.axvline(0.5, color=GRAY, lw=0.8, ls=":")
    tau = thresholds["tau"]
    lines = []
    for code in ("M1", "M2"):
        _, color, ls, marker = STRATEGIES[code]
        line, = risk_ax.plot(tau, thresholds[f"{code.lower()}_cvar95_cny"] / 1e4, color=color,
                             ls=ls, marker=marker, lw=1.2, ms=3.5, label=f"{code} 尾部成本")
        lines.append(line)
    risk_ax.set(xlabel=r"预警阈值 $\tau$", ylabel="CVaR95（万元）")
    risk_ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    twin = right_axis(risk_ax, "预警率 / 召回率（%）", RED)
    twin.plot(tau, thresholds["alert_rate"] * 100, ls="--", color=RED, lw=0.9,
              marker="x", ms=3.3, label="预警触发率")
    twin.plot(tau, thresholds["recall"] * 100, ls=":", color="#8B527F", lw=1.1,
              marker="+", ms=3.6, label="正类召回率")
    twin.set(ylim=(-6, 106), yticks=[0, 25, 50, 75, 100])
    lines.extend(twin.lines)
    risk_ax.legend(lines, [line.get_label() for line in lines], ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, -0.2), columnspacing=0.75, borderaxespad=0, handlelength=1.45)
    export(fig, "fig07_sensitivity_window_and_threshold.png")


def hgb_holdout_probabilities(signals: pd.DataFrame) -> np.ndarray:
    # Step 05 currently stores HGB scores in the diagnostics table only.
    if "p_shallow_hgb" in signals:
        return signals["p_shallow_hgb"].to_numpy()
    features = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    usd = features.loc[features["currency"].eq("USD")]
    train, _, _ = make_purged_split(usd, FINAL_TRAIN_END, TEST_START, TEST_END)
    with threadpool_limits(limits=1):
        x_train, x_test, _ = build_fold_matrices(train, signals, "F3")
        _, probabilities = fit_predict_model("Shallow-HGB", "fixed", x_train, train["y"].to_numpy(), x_test)
    return probabilities


def pareto_front(points: pd.DataFrame) -> pd.DataFrame:
    """Minimize both costs and retain one copy of each efficient coordinate."""
    ordered = points.sort_values(["mean", "cvar"])
    lower_than_previous = ordered["cvar"].lt(ordered["cvar"].cummin().shift(fill_value=np.inf))
    return ordered.loc[lower_than_previous]





def fig08_algorithm_upgrade() -> None:
    scores = load_csv(TABLES_DIR / "test2026_daily_signals.csv", parse_dates=["date"])
    usd = scores.loc[scores["currency"].eq("USD")].dropna(subset=["y_true_5d"]).sort_values("date")
    y = usd["y_true_5d"].to_numpy()
    prior = usd["train_base_rate"].to_numpy()
    q = float(prior[0])
    if not np.allclose(prior, q):
        raise ValueError("Expected one frozen training event rate for the USD holdout.")
    diagnostics = load_csv(TABLES_DIR / "classification_calibration_and_upgrade.csv")
    metrics = diagnostics.loc[diagnostics["currency"].eq("USD")].set_index("model")
    bic = load_csv(VALIDATION_DIR / "gmm_bic_comparison.csv")
    bic = bic.loc[bic["covariance_type"].eq("diag") & bic["k"].between(2, 5)]
    fig, (cal, tradeoff) = plt.subplots(1, 2, figsize=(WIDTH, 4.35), layout="constrained")
    panel(cal, "(a) 2026 美元留出期概率校准")
    ideal, = cal.plot([0, 1], [0, 1], color="#959DA6", ls="--", lw=0.8, zorder=1, label="理想校准")
    models = (
        ("LogReg_F3", "平衡 LogReg F3", usd["p_logreg_f3"].to_numpy(), NAVY, "o", "-"),
        ("Prior_LogReg_F3", "F3 贝叶斯先验还原", usd["p_logreg_f3_cal"].to_numpy(), TEAL, "s", "--"),
        ("Platt_LogReg_F3", "无约束 Platt（斜率<0）", usd["p_logreg_f3_platt_unconstrained"].to_numpy(), RED, "X", ":"),
        ("Shallow-HGB", "Shallow-HGB", hgb_holdout_probabilities(usd), "#99621F", "^", "-."),
    )
    n_bins = 5
    x_max, y_max = 0.0, 0.0
    for model, label, probabilities, color, marker, ls in models:
        score = metrics.loc[model]
        check = compute_calibration_diagnostics(y, probabilities, prior, n_bins=n_bins)
        if int(score["n"]) != len(y) or not np.allclose(
            [check["brier"], check["ece"]], score[["brier", "ece"]].to_numpy(dtype=float), atol=2e-6, rtol=0
        ):
            raise ValueError(f"USD {model} probabilities do not match the saved holdout diagnostics.")
        bins = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
        curve = pd.DataFrame({"forecast": probabilities, "actual": y}).groupby(bins).mean()
        cal.plot(curve["forecast"], curve["actual"], color=color, marker=marker,
                 ls=ls, lw=1.2, ms=4.2, zorder=3,
                 label=f"{label}  {score['brier']:.3f} / {score['ece']:.3f}")
        x_max = max(x_max, curve["forecast"].max())
        y_max = max(y_max, curve["actual"].max())
    limit = min(1.0, max(0.64, x_max + 0.045, y_max + 0.045))
    cal.set(xlim=(-0.02, limit), ylim=(-0.025, limit),
            xlabel="组内平均预测概率", ylabel="实际急涨频率")
    for axis in (cal.xaxis, cal.yaxis):
        axis.set_major_locator(MaxNLocator(5))
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    cal.legend(handles=[*cal.lines[1:], ideal], loc="upper center", bbox_to_anchor=(0.5, -0.17),
               title=f"5 个等宽箱 · Brier / ECE（n={len(y)}）",
               title_fontsize=7, handlelength=1.8, borderaxespad=0)

    bic_ax = cal.inset_axes([0.14, 0.53, 0.38, 0.40])
    bic_ax.set_title("对角 GMM 的 BIC", fontsize=7.2, loc="left", pad=3)
    for code, (color, marker, ls) in CURRENCY_STYLES.items():
        sub = bic.loc[bic["currency"].eq(code)].sort_values("k")
        bic_ax.plot(sub["k"], sub["bic"] / 1000, color=color, ls=ls, lw=0.85, marker=marker, ms=2.8)
    bic_ax.set_xticks([2, 3, 4, 5])
    bic_ax.set(xlabel="K", ylabel="BIC（千）", yticks=[13, 16, 19])
    bic_ax.xaxis.label.set_size(6.5)
    bic_ax.yaxis.label.set_size(6.5)
    bic_ax.tick_params(labelsize=6.5, pad=1.5, length=2)
    bic_ax.legend(handles=currency_legend(), loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  fontsize=6.3, handlelength=1.25, labelspacing=0.3, borderaxespad=0)

    panel(tradeoff, "(b) 美元购汇成本的帕累托权衡")
    offsets = (
        {"B1": (-5, 5), "B2": (-14, -2), "B3": (12, -7), "M1": (16, 5), "M2": (-10, 7), "M3": (10, -5)},
        {"B1": (-5, 5), "B2": (5, 0), "B3": (-5, 4), "M1": (5, -4), "M2": (6, -1), "M3": (6, -1)},
    )
    period_handles = []
    zero_line(tradeoff)
    zero_line(tradeoff, vertical=True)
    for (period, _), label, marker, linestyle, line_color, offsets_per_period in zip(
        PERIODS, ("2023–2025", "2026"), ("o", "^"), ("-", "--"), (NAVY, RED), offsets,
    ):
        summary = load_csv(TABLES_DIR / f"strategy_{period}_summary.csv")
        selected = summary.loc[summary["currency"].eq("USD")].set_index("strategy")
        costs = selected.loc[[row[0] for row in STRATEGIES.values()], ["mean_cost_cny", "cvar95_cost_cny"]]
        costs.columns = ["mean", "cvar"]
        costs.index = list(STRATEGIES)
        points = (costs - costs.loc["B1"]) * (1e4 / costs.loc["B1", "mean"])
        front = pareto_front(points)
        tradeoff.plot(front["mean"], front["cvar"], color=line_color, ls=linestyle, lw=1.15, zorder=2)
        period_handles.append(Line2D([], [], ls=linestyle, color=line_color, marker=marker,
                                     markerfacecolor="white", ms=4.2, label=label))
        for code, point in points.iterrows():
            color = STRATEGIES[code][1]
            tradeoff.scatter(point["mean"], point["cvar"], marker=marker,
                             s=38 if period == "val2023_2025" else 16,
                             facecolor="white" if period == "val2023_2025" else color,
                             edgecolor=color, lw=0.9, zorder=4)
            if code == "B1" and period == "test2026":
                continue
            dx, dy = offsets_per_period[code]
            leader = {"arrowstyle": "-", "color": color, "lw": 0.5, "shrinkA": 1, "shrinkB": 3}
            tradeoff.annotate(code, (point["mean"], point["cvar"]), (dx, dy),
                              textcoords="offset points", ha="left" if dx > 0 else "right",
                              va="center", fontsize=6.8, color=color,
                              arrowprops=leader if period == "val2023_2025" and code != "B1" else None)
    tradeoff.margins(x=0.19, y=0.11)
    tradeoff.set(xlabel="相对 B1 的平均成本差（bp）", ylabel="相对 B1 的 CVaR95 差（bp）")
    tradeoff.xaxis.set_major_locator(MaxNLocator(5))
    tradeoff.yaxis.set_major_locator(MaxNLocator(6))
    tradeoff.legend(handles=period_handles, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                    ncol=2, title="左下更优 · 连线为各期非支配前沿", title_fontsize=7,
                    borderaxespad=0, columnspacing=1.3)

    # On day one i=0, remaining=1 and n=T in Step 06. Under balanced odds,
    # the M1 trigger p_raw=0.5 maps to p=q on the restored probability scale.
    inset = tradeoff.inset_axes([0.12, 0.51, 0.54, 0.41])
    p = np.unique(np.r_[np.linspace(0, 1, 301), q])
    inset.set_title("首日执行响应", fontsize=7.2, loc="left", pad=3)
    inset.step([0, q, 1], [0, 2, 2], where="post", color=NAVY, lw=1.1, label="M1")
    inset.plot(p, 1 + (p - q) / (p + q), color=TEAL, ls="-.", lw=1.25, label="M3")
    inset.axvline(q, color=GRAY, lw=0.75, ls=":")
    inset.set(xlim=(0, 1), ylim=(-0.12, 2.22), xlabel=r"还原后概率 $p_i$", ylabel=r"$a_i(p_i)$")
    inset.set_xticks([0, q, 1], ["0", r"$p=q$", "1"])
    inset.get_xticklabels()[1].set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.25})
    inset.set_yticks([0, 1, 2])
    inset.tick_params(labelsize=6.5, pad=1.5, length=2)
    inset.xaxis.label.set_size(6.5)
    inset.yaxis.label.set_size(6.5)
    inset.legend(loc="center right", fontsize=6.3, handlelength=1.2, labelspacing=0.25)
    export(fig, "fig08_algorithm_upgrade_gmm_calibration_m3.png")


def main(*, fig05_only: bool = False) -> None:
    configure_style()
    ensure_dirs([FIGURES_DIR])
    if fig05_only:
        fig05_cross_cycle_block_bootstrap()
        print(f"[Step08] Generated fig05 at {DPI} DPI in {FIGURES_DIR}")
        return
    fig01_four_currency_trends()
    fig02_cross_source_and_markup()
    fig03_regime_clustering()
    fig04_ablation_and_coefs()
    fig05_cross_cycle_block_bootstrap()
    fig06_case_trajectories_and_cost_distribution()
    fig07_sensitivity_curves()
    fig08_algorithm_upgrade()
    print(f"[Step08] Generated 8 figures at {DPI} DPI in {FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig05-only", action="store_true", help="Refresh only the paired bootstrap forest plot")
    main(fig05_only=parser.parse_args().fig05_only)
