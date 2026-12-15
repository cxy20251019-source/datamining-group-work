"""Step 08: Generate 7 Journal-Grade Academic Figures (300 DPI).

Designed to top Chinese economics/finance journal standards (e.g. Economic Research / Journal of Financial Research):
- No redundant outer suptitle inside the image (captions & detailed notes live in the Word paper).
- Crisp (a), (b), (c) panel tags, clean muted academic palette, Times New Roman numerals + SimSun/Microsoft YaHei labels.
- Rich visual annotations: macro policy regimes, 95% Moving Block Bootstrap error bars, CVaR95 diamond markers,
  feature-group brackets, and parameter robustness bands.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import CURRENCY_SCENARIOS, FIGURES_DIR, PROCESSED_DIR, TABLES_DIR, VALIDATION_DIR
from common.io_utils import compute_cvar_upper, ensure_dirs, load_csv

# Journal-grade typography & aesthetics
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["xtick.color"] = "#1E293B"
plt.rcParams["ytick.color"] = "#1E293B"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.22
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.color"] = "#94A3B8"
plt.rcParams["legend.frameon"] = True
plt.rcParams["legend.facecolor"] = "white"
plt.rcParams["legend.edgecolor"] = "#CBD5E1"
plt.rcParams["legend.framealpha"] = 0.92

# Muted publication-grade colorblind-safe academic palette
PAL = {
    "navy": "#1A365D",
    "steel": "#2B6CB0",
    "teal": "#0F766E",
    "amber": "#B45309",
    "crimson": "#B91C1C",
    "slate": "#64748B",
    "light_gray": "#CBD5E1",
    "test_shade": "#FEF3C7",
    "robust_shade": "#CCFBF1",
}


def fig01_four_currency_trends() -> None:
    """Fig 1: 4-currency BOC selling rate trajectories + China-US 10Y spread + regime shading."""
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 6.2), sharex=True)
    axes = axes.ravel()
    tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, (code, meta) in enumerate(CURRENCY_SCENARIOS.items()):
        ax = axes[idx]
        sub = df[df["currency"] == code].sort_values("date")
        scale_disp = 100.0 if code == "JPY" else 1.0
        y_vals = sub["sell_rate"] * scale_disp

        ax.plot(sub["date"], y_vals, color=PAL["navy"], lw=1.35, label="中行现汇卖出价（左轴）", zorder=3)
        ax.axvspan(pd.Timestamp("2026-01-01"), sub["date"].max(), color=PAL["test_shade"], alpha=0.65, zorder=1, label="2026 独立测试期")
        ax.axvline(pd.Timestamp("2026-01-01"), color=PAL["amber"], lw=0.95, ls="--", zorder=2)

        # Annotate max & min points cleanly
        i_max = y_vals.idxmax()
        i_min = y_vals.idxmin()
        ax.scatter([sub.loc[i_max, "date"], sub.loc[i_min, "date"]],
                   [y_vals.loc[i_max], y_vals.loc[i_min]],
                   color=[PAL["crimson"], PAL["teal"]], s=24, zorder=4)
        ax.annotate(f"高点 {y_vals.loc[i_max]:.3f}",
                    xy=(sub.loc[i_max, "date"], y_vals.loc[i_max]),
                    xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.8, color=PAL["crimson"], fontweight="bold")
        ax.annotate(f"低点 {y_vals.loc[i_min]:.3f}",
                    xy=(sub.loc[i_min, "date"], y_vals.loc[i_min]),
                    xytext=(-16 if code == "JPY" else 0, -11), textcoords="offset points", ha="center",
                    fontsize=7.8, color=PAL["teal"], fontweight="bold")

        # Secondary axis: lagged China-US 10Y spread
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(PAL["teal"])
        ax2.plot(sub["date"], sub["cn_us_spread_10y_lag1"], color=PAL["teal"], lw=1.0, alpha=0.68, ls="-.", label="中美10Y利差滞后值（右轴，%）", zorder=2)
        ax2.axhline(0, color=PAL["teal"], lw=0.6, ls=":", alpha=0.4)
        ax2.set_ylabel("中美 10Y 利差 (%)", color=PAL["teal"], fontsize=8.8)
        ax2.tick_params(axis="y", labelcolor=PAL["teal"], labelsize=8)
        ax2.grid(False)

        ymin, ymax = y_vals.min(), y_vals.max()
        pad = (ymax - ymin) * 0.14
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(f"{tags[idx]} {meta['cn_name']}（{code}）· {meta['scenario_name']}（n={len(sub)}）",
                     fontsize=10.5, fontweight="bold", color=PAL["navy"], loc="left", pad=6)
        ax.set_ylabel(f"卖出价（{meta['unit_label']}）", fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        if idx == 0:
            ax.text(pd.Timestamp("2023-03-01"), ymin - pad * 0.65, "美联储加息与利差倒挂期", fontsize=7.8, color=PAL["slate"])
            ax.text(pd.Timestamp("2026-06-15"), ymax + pad * 0.25, "测试期", fontsize=7.8, color=PAL["amber"], ha="center", fontweight="bold")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=9.0, bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / "fig01_four_currency_trends_and_spread.png", bbox_inches="tight")
    plt.close(fig)


def fig02_cross_source_and_markup() -> None:
    """Fig 2: Cross-source discrepancy (BOC vs ECB) & retail friction cost with +/-1d shift error bars."""
    cv = load_csv(TABLES_DIR / "eda_cross_source_validation.csv")
    sh = load_csv(VALIDATION_DIR / "sens_ecb_shift_stability.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    x = np.arange(len(cv))
    w = 0.34

    # (a) Cross-source discrepancy
    b1 = ax1.bar(x - w / 2, cv["mid_vs_ecb_median_pct"], width=w, color=PAL["navy"], alpha=0.9, label="相对误差中位数 (%)")
    b2 = ax1.bar(x + w / 2, cv["mid_vs_ecb_p95_pct"], width=w, color=PAL["steel"], alpha=0.65, label="相对误差 P95 (%)")
    ax1.axhline(1.0, color=PAL["crimson"], ls="--", lw=1.1, label="1.0% 一致性参考线")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['cn_name']}({r['currency']})\nn={int(r['n_common_ecb_days'])}" for _, r in cv.iterrows()], fontsize=9)
    ax1.set_ylabel("相对误差 |中行中间价 − ECB交叉价| / ECB (%)")
    ax1.set_ylim(0, 2.35)
    ax1.set_title("(a) 三源价格一致性交叉校验（中行中间价 vs ECB）", fontsize=10.5, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax1.legend(fontsize=8.5, loc="upper right")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.035, f"{h:.2f}%", ha="center", va="bottom", fontsize=8, color=PAL["navy"])

    # (b) Retail friction cost + +/-1 day shift min-max error bars on retail markup
    shift_lo, shift_hi = [], []
    for _, r in cv.iterrows():
        s = sh[sh["currency"] == r["currency"]]["retail_markup_median_bp"]
        med = r["retail_markup_median_bp"]
        shift_lo.append(max(0.0, med - s.min()))
        shift_hi.append(max(0.0, s.max() - med))

    b3 = ax2.bar(x - w / 2, cv["boc_rel_spread_median_bp"], width=w, color=PAL["navy"], alpha=0.9, label="中行买卖相对价差中位数 (bp)")
    b4 = ax2.bar(x + w / 2, cv["retail_markup_median_bp"], width=w, color=PAL["teal"], alpha=0.85,
                 yerr=[shift_lo, shift_hi], capsize=3.5, error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
                 label="中行卖出价对 ECB 零售加点 (bp，误差线=±1日时移)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{r['cn_name']}({r['currency']})" for _, r in cv.iterrows()], fontsize=9)
    ax2.set_ylabel("银行零售摩擦成本（基点 bp，100 bp = 1%）")
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) 四币种银行买卖点差与对 ECB 零售加点（含 ±1 日时移检验）", fontsize=10.5, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax2.legend(fontsize=8.2, loc="upper left")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8, color=PAL["navy"])
    for idx, bar in enumerate(b4):
        h = bar.get_height() + shift_hi[idx]
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8, color=PAL["teal"], fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_cross_source_validation_and_markup.png", bbox_inches="tight")
    plt.close(fig)


def fig03_regime_clustering() -> None:
    """Fig 3: Silhouette & Bootstrap ARI across K + USD/JPY colored market regimes."""
    k_df = load_csv(VALIDATION_DIR / "clustering_k_stability.csv")
    viz_df = load_csv(PROCESSED_DIR / "fx_with_regimes_for_viz.csv", parse_dates=["date"])
    prof = load_csv(TABLES_DIR / "regime_cluster_profiles.csv")

    fig = plt.figure(figsize=(13.4, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.90, 1.25], hspace=0.34, wspace=0.20)
    styles = {
        "USD": (PAL["navy"], "o", "-"),
        "JPY": (PAL["crimson"], "s", "--"),
        "EUR": (PAL["teal"], "^", "-."),
        "GBP": (PAL["amber"], "D", ":"),
    }

    ax_sil = fig.add_subplot(gs[0, 0])
    ax_ari = fig.add_subplot(gs[0, 1])
    for code, (col, mk, ls) in styles.items():
        s = k_df[k_df["currency"] == code]
        lbl = f"{CURRENCY_SCENARIOS[code]['cn_name']}({code})"
        ax_sil.plot(s["k"], s["silhouette"], marker=mk, ls=ls, lw=1.7, ms=5.5, color=col, label=lbl)
        ax_ari.plot(s["k"], s["bootstrap_ari_mean"], marker=mk, ls=ls, lw=1.7, ms=5.5, color=col, label=lbl)

    for ax, ttl, ylab in [
        (ax_sil, "(a) 训练集聚类质量评估（轮廓系数 Silhouette）", "轮廓系数（越高簇分离度越好）"),
        (ax_ari, "(b) 聚类稳定性检验（20 次 80% Bootstrap ARI）", "平均调整兰德指数 ARI"),
    ]:
        ax.axvspan(2.82, 3.18, color=PAL["robust_shade"], alpha=0.6, zorder=0)
        ax.axvline(3, color=PAL["teal"], ls="--", lw=1.0)
        ax.set_xticks([2, 3, 4, 5])
        ax.set_xlabel("聚类簇数 K", fontsize=9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(ttl, fontsize=10.5, fontweight="bold", color=PAL["navy"], loc="left", pad=6)
        ax.legend(fontsize=8.2, ncol=2, loc="best")
    ax_sil.annotate("USD 峰值 0.361", xy=(3, 0.3609), xytext=(3.35, 0.352),
                    arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.9), fontsize=8, color=PAL["navy"], fontweight="bold")
    ax_ari.annotate("USD ARI=0.970\nGBP K=4 更稳(0.872)", xy=(3, 0.7436), xytext=(2.15, 0.76),
                    arrowprops=dict(arrowstyle="->", color=PAL["amber"], lw=0.9), fontsize=7.8, color=PAL["amber"])

    regime_colors = {0: PAL["teal"], 1: PAL["amber"], 2: PAL["crimson"]}
    for j, code in enumerate(["USD", "JPY"]):
        ax = fig.add_subplot(gs[1, j])
        sub = viz_df[viz_df["currency"] == code].sort_values("date")
        scale_disp = 100.0 if code == "JPY" else 1.0
        ax.plot(sub["date"], sub["sell_rate"] * scale_disp, color="#CBD5E1", lw=0.85, zorder=1)
        p_sub = prof[prof["currency"] == code].set_index("regime_id")
        for cid in [0, 1, 2]:
            cs = sub[sub["regime_id"] == cid]
            rate = p_sub.loc[cid, "train_5d_surge_rate_pct"]
            nm = p_sub.loc[cid, "regime_name"]
            ax.scatter(cs["date"], cs["sell_rate"] * scale_disp, s=11, color=regime_colors[cid],
                       label=f"C{cid} {nm}（急涨率 {rate:.1f}%）", alpha=0.85, zorder=2)
        ax.axvspan(pd.Timestamp("2026-01-01"), sub["date"].max(), color=PAL["test_shade"], alpha=0.45, zorder=0)
        ax.axvline(pd.Timestamp("2026-01-01"), color=PAL["navy"], ls="--", lw=1.0)
        ax.set_title(f"{'(c)' if j == 0 else '(d)'} {CURRENCY_SCENARIOS[code]['cn_name']}（{code}）市场状态映射（训练集拟合→2026 冻结外推）",
                     fontsize=10.2, fontweight="bold", color=PAL["navy"], loc="left", pad=6)
        ax.set_ylabel(f"中行卖出价（{CURRENCY_SCENARIOS[code]['unit_label']}）", fontsize=9)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(fontsize=7.9, loc="best")

    fig.savefig(FIGURES_DIR / "fig03_regime_clustering_and_stability.png", bbox_inches="tight")
    plt.close(fig)


def fig04_ablation_and_coefs() -> None:
    """Fig 4: 2026 isolated test ablation (per-currency PR-AUC lift) + F3 coefficient heatmap with group dividers."""
    test_ab = load_csv(TABLES_DIR / "classification_test2026_ablation.csv")
    coef_df = load_csv(TABLES_DIR / "logreg_f3_coefficients.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) Per-currency PR-AUC ratio vs random prevalence baseline (shows currency heterogeneity transparently!)
    specs = [
        ("Baseline", "Baseline_MA20Rule", "基线: 20日均线", PAL["slate"]),
        ("F1", "LogReg", "F1(单币价格) 逻辑回归", PAL["steel"]),
        ("F2", "LogReg", "F2(+聚类距离) 逻辑回归", PAL["teal"]),
        ("F3", "LogReg", "F3(+多源宏观) 逻辑回归", PAL["navy"]),
        ("F3", "DecisionTree", "F3(+多源宏观) 决策树", PAL["amber"]),
    ]
    currencies = ["USD", "EUR", "GBP", "JPY"]
    x = np.arange(len(currencies))
    w = 0.155
    base_pr = {
        c: float(test_ab[(test_ab["currency"] == c) & (test_ab["model_family"] == "Baseline_Prevalence")]["pr_auc"].iloc[0])
        for c in currencies
    }

    for idx, (fset, mfam, lbl, col) in enumerate(specs):
        lifts = []
        for c in currencies:
            v = float(test_ab[(test_ab["currency"] == c) & (test_ab["feature_set"] == fset) & (test_ab["model_family"] == mfam)]["pr_auc"].iloc[0])
            lifts.append(v / base_pr[c])
        bars = ax1.bar(x + (idx - 2) * w, lifts, width=w, color=col, alpha=0.9, label=lbl)
        if fset == "F3" and mfam == "LogReg":
            for b, val in zip(bars, lifts):
                ax1.text(b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f}×", ha="center", va="bottom",
                         fontsize=8, fontweight="bold", color=PAL["navy"])
        if fset == "F3" and mfam == "DecisionTree":
            # Annotate JPY DT advantage
            ax1.text(bars[3].get_x() + bars[3].get_width() / 2, lifts[3] + 0.05, f"{lifts[3]:.2f}×", ha="center",
                     va="bottom", fontsize=7.8, fontweight="bold", color=PAL["amber"])

    ax1.axhline(1.0, color=PAL["crimson"], ls="--", lw=1.1, label="随机先验基线（Lift = 1.00×）")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{CURRENCY_SCENARIOS[c]['cn_name']}({c})\n正例率 {base_pr[c]*100:.1f}%" for c in currencies], fontsize=8.8)
    ax1.set_ylabel("PR-AUC 相对随机先验提升倍数（PR-AUC / 正例率）", fontsize=9)
    ax1.set_ylim(0, 3.65)
    ax1.set_title("(a) 2026 独立测试集三层消融提升倍数（揭示币种异质性）", fontsize=10.3, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax1.legend(fontsize=7.8, loc="upper right", ncol=1)

    # (b) Standardized LogReg F3 coefficient heatmap with clear F1 / F2 / F3 dividers
    feat_cn = {
        "d1_log_sell": "1日对数涨幅",
        "d5_log_sell": "5日对数涨幅",
        "d20_log_sell": "20日对数涨幅",
        "vol_5d": "5日波动率",
        "vol_20d": "20日波动率",
        "ma20_dev": "20日均线偏离",
        "rel_spread": "中行相对买卖价差",
        "dist_c0": "距低波簇C0距离",
        "dist_c1": "距温波簇C1距离",
        "dist_c2": "距高波簇C2距离",
        "d1_cn_us_spread_2y_lag1": "中美2Y利差日变(t-1)",
        "d1_cn_us_spread_10y_lag1": "中美10Y利差日变(t-1)",
        "d1_usd_strength_ecb_lag1": "ECB美元强弱(t-1)",
        "retail_markup_ecb_lag1": "中行对ECB加点(t-1)",
    }
    piv = coef_df.pivot(index="feature", columns="currency", values="std_coef").reindex(list(feat_cn.keys()))[["USD", "EUR", "GBP", "JPY"]]
    vmax = float(np.nanmax(np.abs(piv.to_numpy())))
    im = ax2.imshow(piv.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax2.set_yticks(np.arange(len(piv)))
    ax2.set_yticklabels([feat_cn[k] for k in piv.index], fontsize=8.5)
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(["美元\nUSD", "欧元\nEUR", "英镑\nGBP", "日元\nJPY"], fontsize=9)
    # Horizontal separators between F1 (0..6), F2 (7..9), F3 (10..13)
    ax2.axhline(6.5, color="#0F172A", lw=1.4)
    ax2.axhline(9.5, color="#0F172A", lw=1.4)
    ax2.text(3.58, 3.0, "F1\n单币", fontsize=8, fontweight="bold", color=PAL["slate"], va="center")
    ax2.text(3.58, 8.0, "F2\n聚类", fontsize=8, fontweight="bold", color=PAL["teal"], va="center")
    ax2.text(3.58, 11.5, "F3\n宏观", fontsize=8, fontweight="bold", color=PAL["navy"], va="center")
    ax2.set_title("(b) F3 逻辑回归标准化系数热力图（2022–2025 训练集）", fontsize=10.3, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax2.grid(False)
    for r_i in range(piv.shape[0]):
        for c_i in range(piv.shape[1]):
            val = piv.iloc[r_i, c_i]
            txt_col = "white" if abs(val) > vmax * 0.52 else "#0F172A"
            ax2.text(c_i, r_i, f"{val:+.2f}", ha="center", va="center", fontsize=7.8, color=txt_col, fontweight="bold" if abs(val) >= 0.35 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.10)
    cbar.set_label("标准化回归系数（正=推升急涨概率）", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig04_ablation_pr_roc_and_coefs.png", bbox_inches="tight")
    plt.close(fig)


def fig05_cross_cycle_block_bootstrap() -> None:
    """Fig 5: Dual-cycle paired cost & CVaR95 savings with 95% Moving Block Bootstrap error bars!"""
    bb_val = load_csv(VALIDATION_DIR / "sens_block_bootstrap_val2023_2025.csv")
    bb_26 = load_csv(VALIDATION_DIR / "sens_block_bootstrap_2026.csv")
    val_sum = load_csv(TABLES_DIR / "strategy_val2023_2025_summary.csv")
    t26_sum = load_csv(TABLES_DIR / "strategy_test2026_summary.csv")

    currencies = ["USD", "EUR", "GBP", "JPY"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7))
    x = np.arange(len(currencies))
    w = 0.28

    # Normalize RMB differences to basis points (bp) relative to LumpSum mean cost for fair cross-currency comparison!
    def get_bp_bars(bb_df, sum_df, comp_str, metric_prefix):
        vals, lo_err, hi_err = [], [], []
        for c in currencies:
            base_cost = float(sum_df[(sum_df["currency"] == c) & (sum_df["strategy"] == "B1_LumpSum")]["mean_cost_cny"].iloc[0])
            r = bb_df[(bb_df["currency"] == c) & (bb_df["comparison"] == comp_str)].iloc[0]
            v = r[f"{metric_prefix}_save_cny"] / base_cost * 10000.0
            lo = r[f"{metric_prefix}_ci95_lo"] / base_cost * 10000.0
            hi = r[f"{metric_prefix}_ci95_hi"] / base_cost * 10000.0
            vals.append(v)
            lo_err.append(max(0.0, v - lo))
            hi_err.append(max(0.0, hi - v))
        return np.array(vals), np.array([lo_err, hi_err])

    # Panel (a): 2023-2025 Foreign-Currency Strengthening Cycle — M1 vs LumpSum (Mean & CVaR95 in bp)
    v_mean_23, err_mean_23 = get_bp_bars(bb_val, val_sum, "B1_LumpSum - M1_LogRegF3_Alert", "mean")
    v_cvar_23, err_cvar_23 = get_bp_bars(bb_val, val_sum, "B1_LumpSum - M1_LogRegF3_Alert", "cvar95")
    b1 = ax1.bar(x - w / 2, v_mean_23, width=w, yerr=err_mean_23, capsize=3.5, color=PAL["steel"], alpha=0.88,
                 error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"}, label="M1 相对一次性购汇：均费节约 (bp)")
    b2 = ax1.bar(x + w / 2, v_cvar_23, width=w, yerr=err_cvar_23, capsize=3.5, color=PAL["teal"], alpha=0.92,
                 error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"}, label="M1 相对一次性购汇：CVaR95 降幅 (bp)")
    ax1.axhline(0, color="#0F172A", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{CURRENCY_SCENARIOS[c]['cn_name']}({c})" for c in currencies], fontsize=9.2)
    ax1.set_ylabel("相对本金节约 / 尾部风险降幅（基点 bp，正值=更优）", fontsize=9)
    ax1.set_ylim(-120, 148)
    ax1.set_title("(a) 2023–2025 外币偏强期：M1 相对到期一次性（含 95% 分块 CI）", fontsize=10.2, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax1.legend(fontsize=8.2, loc="lower left")
    for idx in range(len(currencies)):
        if v_cvar_23[idx] - err_cvar_23[0, idx] > 0:
            ax1.text(x[idx] + w / 2, v_cvar_23[idx] + err_cvar_23[1, idx] + 3.5, "*", ha="center", va="bottom",
                     fontsize=12, fontweight="bold", color=PAL["teal"])

    # Panel (b): 2026 Isolated RMB Appreciation Cycle — M1 vs Mechanical Equal DCA (B2) & M1 vs LumpSum (Mean in bp)
    v_dca_26, err_dca_26 = get_bp_bars(bb_26, t26_sum, "B2_EqualDCA - M1_LogRegF3_Alert", "mean")
    v_dca_cvar_26, err_dca_cvar_26 = get_bp_bars(bb_26, t26_sum, "B2_EqualDCA - M1_LogRegF3_Alert", "cvar95")
    v_lump_26, err_lump_26 = get_bp_bars(bb_26, t26_sum, "B1_LumpSum - M1_LogRegF3_Alert", "mean")

    w3 = 0.24
    ax2.bar(x - w3, v_dca_26, width=w3, yerr=err_dca_26, capsize=3.0, color=PAL["navy"], alpha=0.9,
            error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"}, label="M1 相对等额分批(B2)：均费节约 (bp)")
    ax2.bar(x, v_dca_cvar_26, width=w3, yerr=err_dca_cvar_26, capsize=3.0, color=PAL["teal"], alpha=0.9,
            error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"}, label="M1 相对等额分批(B2)：CVaR95 降幅 (bp)")
    ax2.bar(x + w3, v_lump_26, width=w3, yerr=err_lump_26, capsize=3.0, color=PAL["amber"], alpha=0.85,
            error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"}, label="M1 相对一次性购汇：保费机会成本 (bp)")
    ax2.axhline(0, color="#0F172A", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{CURRENCY_SCENARIOS[c]['cn_name']}({c})" for c in currencies], fontsize=9.2)
    ax2.set_ylabel("相对本金成本差异（基点 bp，正值=M1更优）", fontsize=9)
    ax2.set_ylim(-175, 118)
    ax2.set_title("(b) 2026 人民币升值测试期：M1 相对等额 B2 与一次性（95% 分块 CI）", fontsize=10.2, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax2.legend(fontsize=7.8, loc="lower left")
    for idx in range(len(currencies)):
        if v_dca_26[idx] - err_dca_26[0, idx] > 0:
            ax2.text(x[idx] - w3, v_dca_26[idx] + err_dca_26[1, idx] + 3.0, "*", ha="center", va="bottom",
                     fontsize=12, fontweight="bold", color=PAL["navy"])

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig05_strategy_cost_and_cvar_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig06_rolling_cost_boxplots() -> None:
    """Fig 6: Violin + Boxplot + CVaR95 red-diamond & Mean markers across 2026 rolling start dates."""
    win_df = load_csv(TABLES_DIR / "strategy_test2026_rolling_windows.csv", parse_dates=["start_date"])
    strat_order = ["B1_LumpSum", "B2_EqualDCA", "B3_MA20Rule", "M1_LogRegF3_Alert", "M2_LogRegF3_Hybrid"]
    strat_names = ["B1\n到期一次性", "B2\n等额分批", "B3\n20日均线", "M1\n逻辑回归预警", "M2\n预警+等额混合"]
    colors = [PAL["crimson"], PAL["slate"], PAL["amber"], PAL["navy"], PAL["teal"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    for idx, code in enumerate(["USD", "JPY"]):
        ax = axes[idx]
        sub = win_df[win_df["currency"] == code]
        data_series = []
        cvars, means = [], []
        for s in strat_order:
            g = sub[sub["strategy"] == s]
            diff = (g["cost_cny"] - g["budget_start_cny"]).to_numpy()
            data_series.append(diff)
            cvars.append(compute_cvar_upper(diff, 0.95))
            means.append(float(np.mean(diff)))

        pos = np.arange(1, len(strat_order) + 1)
        vp = ax.violinplot(data_series, positions=pos, widths=0.65, showmeans=False, showmedians=False, showextrema=False)
        for body, col in zip(vp["bodies"], colors):
            body.set_facecolor(col); body.set_alpha(0.24); body.set_edgecolor(col); body.set_linewidth(0.8)

        bp = ax.boxplot(data_series, positions=pos, widths=0.28, patch_artist=True, tick_labels=strat_names, showfliers=False)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col); patch.set_alpha(0.72); patch.set_edgecolor("#0F172A"); patch.set_linewidth(0.8)
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(1.6)

        ax.scatter(pos, means, marker="o", s=34, facecolor="white", edgecolor="#0F172A", lw=1.2, zorder=5, label="均值偏差")
        ax.scatter(pos, cvars, marker="D", s=42, color=PAL["crimson"], edgecolor="white", lw=0.7, zorder=6, label="最差 5% 上尾 CVaR95")

        feel = CURRENCY_SCENARIOS[code]["alert_cny_feel"]
        ax.axhline(0, color=PAL["navy"], ls="--", lw=1.0, label="起购日预算基准线 (0元)")
        ax.axhline(feel, color=PAL["crimson"], ls=":", lw=1.05, label="体感超支警戒线（USD:+2900元 / JPY:+500元）")
        ax.axhspan(feel, ax.get_ylim()[1] * 1.05, color="#FEE2E2", alpha=0.35, zorder=0)

        meta = CURRENCY_SCENARIOS[code]
        ax.set_title(f"{'(a)' if idx == 0 else '(b)'} {meta['cn_name']}({code}) {meta['scenario_name']}（M={int(meta['amount_fx']):,}，n={len(data_series[0])} 滚动窗）",
                     fontsize=10.2, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
        ax.set_ylabel("相对起购日预算的人民币超支 / 节约额（元，负值=省钱）", fontsize=9)
        ax.tick_params(axis="x", labelsize=8.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, fontsize=8.4, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "fig06_rolling_cost_distribution_box.png", bbox_inches="tight")
    plt.close(fig)


def fig07_sensitivity_curves() -> None:
    """Fig 7: Sensitivity across purchase horizon T and alert threshold tau with highlighted robust plateau."""
    win_sens = load_csv(VALIDATION_DIR / "sens_window_T.csv")
    tau_sens = load_csv(VALIDATION_DIR / "sens_threshold_tau.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # (a) Window T sensitivity on USD ($40,000)
    usd_w = win_sens[win_sens["currency"] == "USD"]
    for sid, lbl, col, mk, ls in [
        ("B1_LumpSum", "B1 到期一次性", PAL["crimson"], "^", "--"),
        ("B2_EqualDCA", "B2 等额分批", PAL["slate"], "s", ":"),
        ("M1_LogRegF3_Alert", "M1 逻辑回归预警(F3)", PAL["navy"], "o", "-"),
        ("M2_LogRegF3_Hybrid", "M2 预警+等额混合(F3)", PAL["teal"], "D", "-."),
    ]:
        s = usd_w[usd_w["strategy"] == sid].sort_values("window_days")
        ax1.plot(s["window_days"], s["cvar95_cost_cny"] / 10000.0, marker=mk, ls=ls, lw=1.9, ms=5.5, color=col, label=lbl)
    ax1.axvspan(28, 63, color=PAL["robust_shade"], alpha=0.45, zorder=0, label="中短窗 M1 优尾区 (T≤60d)")
    ax1.set_xticks([30, 45, 60, 90, 120])
    ax1.set_xlabel("提前购汇窗口长度 T（交易日）", fontsize=9)
    ax1.set_ylabel("最差 5% 尾部总成本 CVaR95（万元人民币）", fontsize=9)
    ax1.set_title("(a) 购汇提前窗口 T 敏感性（2026 美元学费 $40,000）", fontsize=10.3, fontweight="bold", color=PAL["navy"], loc="left", pad=8)
    ax1.legend(fontsize=8.0, loc="lower left")

    # (b) Threshold tau sensitivity on USD
    usd_t = tau_sens[tau_sens["currency"] == "USD"].sort_values("tau")
    ax2.axvspan(0.30, 0.50, color=PAL["robust_shade"], alpha=0.5, zorder=0, label="CVaR95 稳健平坦带 τ∈[0.30, 0.50]")
    l1 = ax2.plot(usd_t["tau"], usd_t["m1_cvar95_cny"] / 10000.0, marker="o", lw=2.0, color=PAL["navy"], label="M1 预警分批 CVaR95（左轴，万元）")
    l2 = ax2.plot(usd_t["tau"], usd_t["m2_cvar95_cny"] / 10000.0, marker="D", lw=1.7, ls="-.", color=PAL["teal"], label="M2 混合分批 CVaR95（左轴，万元）")
    ax2.axvline(0.50, color=PAL["slate"], ls="--", lw=1.0)
    ax2.set_ylim(27.64, 27.905)
    ax2.annotate("τ=0.40 谷值 (27.66万元)", xy=(0.40, 27.6603), xytext=(0.52, 27.652),
                 arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.95), fontsize=8.2, color=PAL["navy"], fontweight="bold")
    ax2.set_xlabel("逻辑回归风险预警概率阈值 τ", fontsize=9)
    ax2.set_ylabel("最差 5% 尾部总成本 CVaR95（万元人民币）", fontsize=9, color=PAL["navy"])

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(PAL["amber"])
    l3 = ax2_r.plot(usd_t["tau"], usd_t["alert_rate"] * 100.0, ls="--", marker="x", lw=1.35, color=PAL["amber"], label="预警触发率（右轴，%）")
    l4 = ax2_r.plot(usd_t["tau"], usd_t["recall"] * 100.0, ls=":", marker="+", lw=1.45, color=PAL["crimson"], label="正类召回率（右轴，%）")
    ax2_r.set_ylabel("预警触发率 / 召回率（%）", fontsize=9, color=PAL["amber"])
    ax2_r.grid(False)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=7.6)
    ax2.set_title("(b) 预警概率阈值 τ 敏感性（尾部成本 vs 预警频率权衡）", fontsize=10.3, fontweight="bold", color=PAL["navy"], loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_sensitivity_window_and_threshold.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs([FIGURES_DIR])
    fig01_four_currency_trends()
    fig02_cross_source_and_markup()
    fig03_regime_clustering()
    fig04_ablation_and_coefs()
    fig05_cross_cycle_block_bootstrap()
    fig06_rolling_cost_boxplots()
    fig07_sensitivity_curves()
    print(f"[Step08] Generated 7 journal-grade 300-DPI academic figures in {FIGURES_DIR}!")


if __name__ == "__main__":
    main()
