"""Step 05: Expanding-Window Walk-Forward Risk Classification & Feature Ablation.

Strictly follows GPT-6.3 Astra's zero-leakage specification:
- Per-currency, per-fold forward 5-day log return g_t = ln(S_{t+5} / S_t)
- Positive class y_t = 1[g_t > q_80], where q_80 is computed ONLY on the current fold's
  purged training set and frozen for validation/test!
- Expanding-window CV:
    Fold 1: Train 2022 (purge last 5d) -> Val 2023
    Fold 2: Train 2022-2023 (purge last 5d) -> Val 2024
    Fold 3: Train 2022-2024 (purge last 5d) -> Val 2025
  Final isolated test:
    Refit on 2022-2025 (purge last 5d) -> Test 2026 (strictly untouched during tuning)
- 3 Feature ablation levels:
    F1: 7 single-currency price features
    F2: F1 + 3 Euclidean distances to K=3 centroids fit strictly inside each train fold
    F3: F2 + 4 lagged multi-source macro/ECB features (bond spreads + USD strength + retail markup)
- Models (strictly within course classification chapter):
    Logistic Regression (C in {0.1, 1.0, 10.0}) vs Decision Tree (max_depth in {2, 4, 6}),
    compared against simple baselines (Constant Prevalence & MA20 rule).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import (
    CURRENCY_SCENARIOS,
    CV_FOLDS,
    DEFAULT_K_CLUSTERS,
    F1_COLS,
    F2_CLUSTER_DIST_COLS,
    F3_MACRO_COLS,
    FINAL_TRAIN_END,
    HORIZON_DAYS,
    PROCESSED_DIR,
    PURGE_GAP_DAYS,
    RANDOM_SEED,
    TABLES_DIR,
    TARGET_QUANTILE,
    TEST_END,
    TEST_START,
)
from common.io_utils import ensure_dirs, load_csv, save_csv


def build_fold_matrices(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_set: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit scalers, imputers, and KMeans strictly on train_df, then transform train_df & eval_df."""
    imp_f1 = SimpleImputer(strategy="median")
    scaler_f1 = StandardScaler()
    X_tr_f1 = scaler_f1.fit_transform(imp_f1.fit_transform(train_df[F1_COLS]))
    X_ev_f1 = scaler_f1.transform(imp_f1.transform(eval_df[F1_COLS]))
    cols = list(F1_COLS)

    if feature_set == "F1":
        return X_tr_f1, X_ev_f1, cols

    # F2 adds Euclidean distances to K=3 centroids ordered by vol_20d strictly on train_df
    km = KMeans(n_clusters=DEFAULT_K_CLUSTERS, n_init=20, random_state=RANDOM_SEED)
    km.fit(X_tr_f1)
    centers_orig = scaler_f1.inverse_transform(km.cluster_centers_)
    vol_idx = F1_COLS.index("vol_20d")
    order = np.argsort(centers_orig[:, vol_idx])

    d_tr = km.transform(X_tr_f1)[:, order]
    d_ev = km.transform(X_ev_f1)[:, order]
    scaler_d = StandardScaler()
    d_tr_s = scaler_d.fit_transform(d_tr)
    d_ev_s = scaler_d.transform(d_ev)

    X_tr_f2 = np.hstack([X_tr_f1, d_tr_s])
    X_ev_f2 = np.hstack([X_ev_f1, d_ev_s])
    cols = cols + list(F2_CLUSTER_DIST_COLS)

    if feature_set == "F2":
        return X_tr_f2, X_ev_f2, cols

    # F3 adds lagged multi-source macro & ECB features (median imputed & scaled on train_df only)
    imp_m = SimpleImputer(strategy="median")
    scaler_m = StandardScaler()
    X_tr_m = scaler_m.fit_transform(imp_m.fit_transform(train_df[F3_MACRO_COLS]))
    X_ev_m = scaler_m.transform(imp_m.transform(eval_df[F3_MACRO_COLS]))

    X_tr_f3 = np.hstack([X_tr_f2, X_tr_m])
    X_ev_f3 = np.hstack([X_ev_f2, X_ev_m])
    cols = cols + list(F3_MACRO_COLS)
    return X_tr_f3, X_ev_f3, cols


def make_purged_split(
    sub: pd.DataFrame,
    train_end: str,
    eval_start: str,
    eval_end: str,
    horizon: int = HORIZON_DAYS,
    quantile: float = TARGET_QUANTILE,
    purge_gap: int = PURGE_GAP_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Create temporally purged train/eval split with train-only frozen quantile label."""
    sub = sub.sort_values("date").reset_index(drop=True)
    ret_col = f"fwd_log_ret_{horizon}d"
    tr_idx = sub.index[sub["date"] <= train_end].to_numpy()
    ev_idx = sub.index[(sub["date"] >= eval_start) & (sub["date"] <= eval_end)].to_numpy()

    # Purge last `purge_gap` trading days from training set
    if len(tr_idx) <= purge_gap:
        raise ValueError("Training fold too short for purge gap.")
    tr_purged_idx = tr_idx[:-purge_gap]
    assert tr_purged_idx[-1] + purge_gap < ev_idx[0], "Purge gap violated!"

    tr_df = sub.loc[tr_purged_idx].dropna(subset=F1_COLS + [ret_col]).copy()
    ev_df = sub.loc[ev_idx].dropna(subset=F1_COLS + [ret_col]).copy()

    # Freeze quantile strictly on purged training fold
    q_thresh = float(tr_df[ret_col].quantile(quantile))
    tr_df["y"] = (tr_df[ret_col] > q_thresh).astype(int)
    ev_df["y"] = (ev_df[ret_col] > q_thresh).astype(int)
    return tr_df, ev_df, q_thresh


def evaluate_predictions(y_true: np.ndarray, p_pred: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute full classification metric suite."""
    y_hat = (p_pred >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "pos_rate": float(np.mean(y_true)),
        "alert_rate": float(np.mean(y_hat)),
        "pr_auc": float(average_precision_score(y_true, p_pred)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, p_pred)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y_true, np.clip(p_pred, 0.0, 1.0))),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def fit_predict_model(model_family: str, param: float | int, X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray):
    """Fit Logistic Regression or Decision Tree with balanced class weights."""
    if model_family == "LogReg":
        clf = LogisticRegression(
            C=float(param),
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED,
        )
    elif model_family == "DecisionTree":
        clf = DecisionTreeClassifier(
            max_depth=int(param),
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )
    else:
        raise ValueError(f"Unknown model family: {model_family}")
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_ev)[:, 1]
    return clf, proba


def main() -> None:
    ensure_dirs([TABLES_DIR])
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])

    cv_records = []
    test_records = []
    coef_records = []
    val_signal_frames = []
    test_signal_frames = []

    model_grids = {
        "LogReg": [0.1, 1.0, 10.0],
        "DecisionTree": [2, 4, 6],
    }

    for code in CURRENCY_SCENARIOS:
        sub = df[df["currency"] == code].sort_values("date").reset_index(drop=True)

        # Evaluate baselines on CV folds and 2026 test set
        for split_label, folds in [
            ("CV_2023_2025", CV_FOLDS),
            ("TEST_2026", [{"fold": 0, "train_end": FINAL_TRAIN_END, "val_start": TEST_START, "val_end": TEST_END}]),
        ]:
            for fspec in folds:
                tr_df, ev_df, q_th = make_purged_split(
                    sub, fspec["train_end"], fspec["val_start"], fspec["val_end"]
                )
                y_ev = ev_df["y"].to_numpy()
                # Baseline 1: Constant prevalence from train
                p_const = np.full(len(ev_df), tr_df["y"].mean())
                m_const = evaluate_predictions(y_ev, p_const, threshold=0.5)
                # Baseline 2: Simple MA20 rule (higher ma20_dev -> higher surge risk score via sigmoid)
                z_ma = (ev_df["ma20_dev"].to_numpy() - tr_df["ma20_dev"].mean()) / (tr_df["ma20_dev"].std(ddof=1) + 1e-9)
                p_ma = 1.0 / (1.0 + np.exp(-z_ma))
                m_ma = evaluate_predictions(y_ev, p_ma, threshold=0.5)

                target_list = cv_records if split_label == "CV_2023_2025" else test_records
                for bname, bm in [("Baseline_Prevalence", m_const), ("Baseline_MA20Rule", m_ma)]:
                    target_list.append({
                        "currency": code,
                        "fold": fspec["fold"],
                        "feature_set": "Baseline",
                        "model_family": bname,
                        "param": "none",
                        "q80_thresh_pct": round(q_th * 100.0, 3),
                        **bm,
                    })

        # Full ablation: F1, F2, F3 x (LogReg, DecisionTree)
        best_params: dict[tuple[str, str], float | int] = {}
        oof_preds_store: dict[str, pd.DataFrame] = {}

        for fset in ["F1", "F2", "F3"]:
            for mfam, grid in model_grids.items():
                grid_summary = []
                for param in grid:
                    fold_metrics = []
                    for fspec in CV_FOLDS:
                        tr_df, ev_df, q_th = make_purged_split(
                            sub, fspec["train_end"], fspec["val_start"], fspec["val_end"]
                        )
                        X_tr, X_ev, _ = build_fold_matrices(tr_df, ev_df, fset)
                        _, p_ev = fit_predict_model(mfam, param, X_tr, tr_df["y"].to_numpy(), X_ev)
                        m = evaluate_predictions(ev_df["y"].to_numpy(), p_ev, threshold=0.5)
                        fold_metrics.append(m)
                        cv_records.append({
                            "currency": code,
                            "fold": fspec["fold"],
                            "feature_set": fset,
                            "model_family": mfam,
                            "param": param,
                            "q80_thresh_pct": round(q_th * 100.0, 3),
                            **m,
                        })
                    mean_pr = float(np.mean([x["pr_auc"] for x in fold_metrics]))
                    mean_roc = float(np.mean([x["roc_auc"] for x in fold_metrics]))
                    mean_brier = float(np.mean([x["brier"] for x in fold_metrics]))
                    grid_summary.append((param, mean_pr, mean_roc, -mean_brier))

                # Select best hyperparam strictly on CV: max PR-AUC, tie-break ROC-AUC high, Brier low
                grid_summary.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
                best_p = grid_summary[0][0]
                best_params[(fset, mfam)] = best_p

                # Refit best param on 2022-2025 (purged 5d) and evaluate on strictly isolated 2026 test set!
                tr_full, te_df, q_th_full = make_purged_split(sub, FINAL_TRAIN_END, TEST_START, TEST_END)
                X_tr_full, X_te_full, feat_names = build_fold_matrices(tr_full, te_df, fset)
                clf_full, p_te = fit_predict_model(mfam, best_p, X_tr_full, tr_full["y"].to_numpy(), X_te_full)
                m_te = evaluate_predictions(te_df["y"].to_numpy(), p_te, threshold=0.5)
                test_records.append({
                    "currency": code,
                    "fold": 0,
                    "feature_set": fset,
                    "model_family": mfam,
                    "param": best_p,
                    "q80_thresh_pct": round(q_th_full * 100.0, 3),
                    **m_te,
                })

                # Record standardized LogReg coefficients for F3 interpretation
                if fset == "F3" and mfam == "LogReg":
                    for fname, coef in zip(feat_names, clf_full.coef_[0]):
                        coef_records.append({
                            "currency": code,
                            "feature": fname,
                            "best_C": best_p,
                            "std_coef": round(float(coef), 4),
                            "odds_ratio_per_sd": round(float(np.exp(coef)), 4),
                        })

        # Generate daily out-of-sample probabilities for ALL 2026 trading days (including final 5 days
        # where y_t is unknown at end of year, for realistic end-to-end FX purchase simulation!)
        tr_idx_all = sub.index[sub["date"] <= FINAL_TRAIN_END].to_numpy()[:-PURGE_GAP_DAYS]
        tr_all = sub.loc[tr_idx_all].dropna(subset=F1_COLS + ["fwd_log_ret_5d"]).copy()
        q_full = float(tr_all["fwd_log_ret_5d"].quantile(TARGET_QUANTILE))
        tr_all["y"] = (tr_all["fwd_log_ret_5d"] > q_full).astype(int)

        te_all = sub[(sub["date"] >= TEST_START) & (sub["date"] <= TEST_END)].dropna(subset=F1_COLS).copy()
        te_all["y_true_5d"] = np.where(
            te_all["fwd_log_ret_5d"].notna(),
            (te_all["fwd_log_ret_5d"] > q_full).astype(float),
            np.nan,
        )
        for mfam, col_out in [("LogReg", "p_logreg_f3"), ("DecisionTree", "p_dt_f3")]:
            X_tr_f3, X_te_f3, _ = build_fold_matrices(tr_all, te_all, "F3")
            _, p_out = fit_predict_model(mfam, best_params[("F3", mfam)], X_tr_f3, tr_all["y"].to_numpy(), X_te_f3)
            te_all[col_out] = p_out
        # Also store F1 LogReg probability for strategy ablation
        X_tr_f1, X_te_f1, _ = build_fold_matrices(tr_all, te_all, "F1")
        _, p_f1_out = fit_predict_model("LogReg", best_params[("F1", "LogReg")], X_tr_f1, tr_all["y"].to_numpy(), X_te_f1)
        te_all["p_logreg_f1"] = p_f1_out
        test_signal_frames.append(te_all)

        # Also save 2023-2025 out-of-fold validation daily signals (for val-only threshold tuning!)
        for fspec in CV_FOLDS:
            tr_f, ev_f, q_f = make_purged_split(sub, fspec["train_end"], fspec["val_start"], fspec["val_end"])
            X_tr_f3, X_ev_f3, _ = build_fold_matrices(tr_f, ev_f, "F3")
            _, p_lr_v = fit_predict_model("LogReg", best_params[("F3", "LogReg")], X_tr_f3, tr_f["y"].to_numpy(), X_ev_f3)
            _, p_dt_v = fit_predict_model("DecisionTree", best_params[("F3", "DecisionTree")], X_tr_f3, tr_f["y"].to_numpy(), X_ev_f3)
            X_tr_f1, X_ev_f1, _ = build_fold_matrices(tr_f, ev_f, "F1")
            _, p_f1_v = fit_predict_model("LogReg", best_params[("F1", "LogReg")], X_tr_f1, tr_f["y"].to_numpy(), X_ev_f1)
            ev_f = ev_f.copy()
            ev_f["fold"] = fspec["fold"]
            ev_f["p_logreg_f3"] = p_lr_v
            ev_f["p_dt_f3"] = p_dt_v
            ev_f["p_logreg_f1"] = p_f1_v
            val_signal_frames.append(ev_f)

    cv_df = pd.DataFrame(cv_records)
    test_df = pd.DataFrame(test_records)
    coef_df = pd.DataFrame(coef_records)

    # Summarize CV across folds per (currency, feature_set, model_family, param)
    cv_summary = (
        cv_df.groupby(["currency", "feature_set", "model_family", "param"], as_index=False)
        .agg(
            n_val_total=("n", "sum"),
            mean_pos_rate=("pos_rate", "mean"),
            mean_pr_auc=("pr_auc", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_brier=("brier", "mean"),
            mean_f1=("f1", "mean"),
            mean_recall=("recall", "mean"),
        )
    )

    save_csv(cv_df, TABLES_DIR / "classification_cv_folds.csv")
    save_csv(cv_summary, TABLES_DIR / "classification_cv_summary.csv")
    save_csv(test_df, TABLES_DIR / "classification_test2026_ablation.csv")
    save_csv(coef_df, TABLES_DIR / "logreg_f3_coefficients.csv")
    save_csv(pd.concat(val_signal_frames, ignore_index=True), TABLES_DIR / "val2023_2025_daily_signals.csv")
    save_csv(pd.concat(test_signal_frames, ignore_index=True), TABLES_DIR / "test2026_daily_signals.csv")

    print("[Step05] Walk-forward CV & 2026 isolated test ablation completed!")
    print("\n2026 Isolated Test Set Summary (LogReg vs DecisionTree vs Baselines):")
    cols_show = ["currency", "feature_set", "model_family", "param", "pr_auc", "roc_auc", "brier", "recall", "f1"]
    print(test_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
