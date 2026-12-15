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
- F1/F2/F3 and their soft-state F2g/F3g variants. Validation trading
  signals use only inner walk-forward scores for parameter selection.
- Final model selection uses the three outer folds, never 2026.
"""
from __future__ import annotations

import sys
from inspect import signature
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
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
from common.calibration import prior_calibration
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
    VALIDATION_DIR,
)
from step04_regime_clustering import fit_gmm_soft_features
from common.io_utils import ensure_dirs, load_csv, save_csv


def build_fold_matrices(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_set: str,
    previous_day: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit scalers, imputers, and regime models strictly on train_df, then transform train_df & eval_df."""
    imp_f1 = SimpleImputer(strategy="median")
    scaler_f1 = StandardScaler()
    X_tr_f1 = scaler_f1.fit_transform(imp_f1.fit_transform(train_df[F1_COLS]))
    X_ev_f1 = scaler_f1.transform(imp_f1.transform(eval_df[F1_COLS]))
    cols = list(F1_COLS)

    if feature_set == "F1":
        return X_tr_f1, X_ev_f1, cols

    if feature_set in ("F2g", "F3g"):
        # The last purged day's *features* can seed the first daily change.
        # It never enters a fit. Without a predecessor restart the difference at zero.
        gmm, p_tr, p_ev, order = fit_gmm_soft_features(X_tr_f1, X_ev_f1, scaler_f1, k=3, cov_type="diag")
        def odds(prob):
            return np.log((prob[:, 2] + 1e-4) / (prob[:, 0] + 1e-4))

        tr_odds, ev_odds = odds(p_tr), odds(p_ev)
        prior = ev_odds[0]
        if previous_day is not None:
            x_prev = scaler_f1.transform(imp_f1.transform(previous_day[F1_COLS]))
            prior = odds(gmm.predict_proba(x_prev)[:, order])[-1]
        X_tr_f2 = np.column_stack((X_tr_f1, p_tr, np.diff(tr_odds, prepend=tr_odds[0])))
        X_ev_f2 = np.column_stack((X_ev_f1, p_ev, np.diff(ev_odds, prepend=prior)))
        cols += ["p_gmm_c0", "p_gmm_c1", "p_gmm_c2", "d1_gmm_log_odds_hl"]
    elif feature_set in ("F2", "F3"):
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

    else:
        raise ValueError(f"Unknown feature set: {feature_set}")

    if feature_set in ("F2", "F2g"):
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


def fit_predict_model(model_family: str, param, X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray):
    """Fit one member of a fixed, training-only search grid."""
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
    elif model_family == "ElasticNet":
        ratio, c = param
        # sklearn >=1.8 uses l1_ratio directly, earlier versions need penalty.
        penalty = signature(LogisticRegression).parameters.get("penalty")
        options = {"penalty": "elasticnet"} if penalty and penalty.default != "deprecated" else {}
        clf = LogisticRegression(
            solver="saga", l1_ratio=ratio, C=c, class_weight="balanced",
            max_iter=5000, random_state=RANDOM_SEED, **options,
        )
    elif model_family == "Shallow-HGB":
        clf = HistGradientBoostingClassifier(
            max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=20,
            l2_regularization=1.0, random_state=RANDOM_SEED, early_stopping=False,
        )
    else:
        raise ValueError(f"Unknown model family: {model_family}")
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_ev)[:, 1]
    return clf, proba


def fit_platt(logits, outcomes, *, positive=False):
    """Fit a logistic map (slope, intercept) on purged training OOF logits."""
    x, y = np.asarray(logits, float).ravel(), np.asarray(outcomes, float)
    if not 0 < y.mean() < 1:
        raise ValueError("Platt fitting requires both classes in training OOF predictions")

    def loss_gradient(params):
        z = params[0] * x + params[1]
        residual = expit(z) - y
        return np.mean(np.logaddexp(0, z) - y * z), np.array([np.mean(residual * x), residual.mean()])

    # A small strictly positive boundary avoids breaking ranks via zero slope.
    result = minimize(loss_gradient, [1., logit(y.mean())], method="L-BFGS-B", jac=True,
                      bounds=[(1e-6 if positive else None, None), (None, None)],
                      options={"gtol": 1e-10, "ftol": 1e-14})
    if not result.success:
        raise RuntimeError(f"Platt fit failed: {result.message}")
    return tuple(result.x)


def calibration_slope(y, p):
    """Descriptive evaluation-only logit slope. No finite MLE for separation."""
    if np.unique(y).size < 2 or np.ptp(p) == 0 or np.any((p == 0) | (p == 1)):
        return np.nan
    pos, neg = p[y == 1], p[y == 0]
    if pos.min() >= neg.max() or neg.min() >= pos.max():
        return np.nan
    x = logit(p)
    # Standardize for stability when a constrained map is almost constant.
    scale = x.std()
    fit = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000)
    fit.fit(((x - x.mean()) / scale)[:, None], y)
    return float(fit.coef_[0, 0] / scale)


def compute_calibration_diagnostics(y_true, p_pred, p_ref, n_bins=5):
    """Raw Brier skill and equal-width, binned Murphy decomposition and ECE.

    REL - RES + UNC is the Brier score of bin-mean forecasts. Raw forecasts
    can vary within bins, so their unrounded Brier need not equal this sum.
    """
    y, p = np.asarray(y_true, float), np.asarray(p_pred, float)
    ref = np.broadcast_to(np.asarray(p_ref, float), y.shape)
    if y.ndim != 1 or not y.size or y.shape != p.shape or n_bins < 1:
        raise ValueError("Expected aligned nonempty vectors and positive bin count")
    if not np.isin(y, [0, 1]).all() or any(not ((v >= 0) & (v <= 1)).all() for v in (p, ref)):
        raise ValueError("Expected binary outcomes and probabilities in [0, 1]")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    count = np.bincount(bins)
    used = count > 0
    weights = count[used] / len(y)
    rate = np.bincount(bins, weights=y)[used] / count[used]
    forecast = np.bincount(bins, weights=p)[used] / count[used]
    brier = float(np.mean((y - p) ** 2))
    baseline = float(np.mean((y - ref) ** 2))
    uncertainty = float(y.mean() * (1 - y.mean()))
    bss_train = 1 - brier / baseline if baseline else np.nan
    return {
        "brier": brier, "brier_ref_train": baseline, "bss_train": bss_train,
        "bss_test": 1 - brier / uncertainty if uncertainty else np.nan,
        "brier_ref": baseline, "bss": bss_train,  # legacy training-reference aliases
        "p_std": float(p.std()), "cal_slope": calibration_slope(y, p),
        "reliability": float(weights @ (forecast - rate) ** 2),
        "resolution": float(weights @ (rate - y.mean()) ** 2),
        "uncertainty": uncertainty,
        "ece": float(weights @ np.abs(rate - forecast)),
    }


GRIDS = {"LogReg": [0.1, 1.0, 10.0], "DecisionTree": [2, 4, 6]}
SIGNALS = {
    ("F3", "LogReg"): "p_logreg_f3",
    ("F3", "DecisionTree"): "p_dt_f3",
    ("F1", "LogReg"): "p_logreg_f1",
    ("F3g", "LogReg"): "p_logreg_f3g",
}
RET = f"fwd_log_ret_{HORIZON_DAYS}d"


def select_param(scores):
    """Same mean PR-AUC, ROC-AUC, negative Brier tie-break on every grid."""
    def rank(param):
        metrics = scores[param]
        return tuple(np.mean([m[key] for m in metrics]) * sign
                     for key, sign in (("pr_auc", 1), ("roc_auc", 1), ("brier", -1)))
    return max(scores, key=rank)


def nested_training(train, final_params=None):
    """Fit validation signal parameters and Platt maps using only outer training data.

    Inner thresholds are re-estimated after each purge. For the final refit
    the three outer CV folds have already selected the base model parameters.
    """
    params = {} if final_params is None else final_params.copy()
    calibrators = {}
    splits = list(TimeSeriesSplit(n_splits=3, gap=PURGE_GAP_DAYS).split(train))
    for fs in ("F1", "F3", "F3g"):
        families = [mf for f, mf in SIGNALS if f == fs]
        if final_params is not None:
            families = ["LogReg"] if fs != "F1" else []
        if not families:
            continue
        scores = {mf: {v: [] for v in ([params[fs, mf]] if final_params is not None else GRIDS[mf])}
                  for mf in families}
        logits = {v: [] for v in scores["LogReg"]}
        outcomes = []
        for i, j in splits:
            tr, hold = train.iloc[i], train.iloc[j]
            q80 = tr[RET].quantile(TARGET_QUANTILE)
            y_train = (tr[RET] > q80).to_numpy(int)
            y_hold = (hold[RET] > q80).to_numpy(int)
            outcomes.append(y_hold)
            x, z, _ = build_fold_matrices(tr, hold, fs, train.iloc[[j[0] - 1]])
            for mf, grid in scores.items():
                for v, metrics in grid.items():
                    clf, prob = fit_predict_model(mf, v, x, y_train, z)
                    if np.unique(y_hold).size == 2:
                        metrics.append(evaluate_predictions(y_hold, prob))
                    if mf == "LogReg":
                        logits[v].append(clf.decision_function(z))
        for mf, grid in scores.items():
            params[fs, mf] = select_param(grid) if any(grid.values()) else next(iter(grid))
        if fs in ("F3", "F3g"):
            oof = np.concatenate(logits[params[fs, "LogReg"]])
            labels = np.concatenate(outcomes)
            calibrators[fs] = {
                "unconstrained": fit_platt(oof, labels),
                "pos": fit_platt(oof, labels, positive=True),
            }
    return params, calibrators


def main() -> None:
    ensure_dirs([TABLES_DIR, VALIDATION_DIR])
    offset_checks = []
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])
    cv_records, test_records, coef_records, diagnostics = [], [], [], []
    val_signal_frames, test_signal_frames = [], []
    grids = {(fs, mf): grid for fs in ("F1", "F2", "F3", "F2g", "F3g") for mf, grid in GRIDS.items()}
    grids["F3", "ElasticNet"] = list(product([0.1, 0.5, 0.9], [0.05, 0.1, 0.5]))
    grids["F3", "Shallow-HGB"] = ["fixed"]
    test_spec = dict(fold=0, train_end=FINAL_TRAIN_END, val_start=TEST_START, val_end=TEST_END)

    for code in CURRENCY_SCENARIOS:
        sub = df[df["currency"] == code].sort_values("date").reset_index(drop=True)
        scores = {key: {v: [] for v in grid} for key, grid in grids.items()}
        for spec in [*CV_FOLDS, test_spec]:
            test = spec["fold"] == 0
            # Never tune on labels whose realization spills into 2026.
            panel = sub if test else sub.loc[sub.date <= FINAL_TRAIN_END].copy()
            if not test:
                panel.loc[panel.index[-HORIZON_DAYS:], RET] = np.nan
            train, _, cutoff = make_purged_split(panel, spec["train_end"], spec["val_start"], spec["val_end"])
            best = {key: select_param(grid) for key, grid in scores.items()} if test else None
            params, calibrators = nested_training(train, best)
            daily = panel[panel.date.between(spec["val_start"], spec["val_end"])].dropna(subset=F1_COLS).copy()
            valid = daily[RET].notna().to_numpy()
            y = (daily.loc[valid, RET] > cutoff).to_numpy(int)
            if test:
                daily["y_true_5d"] = np.where(valid, (daily[RET] > cutoff).astype(float), np.nan)
            else:
                daily["y"] = (daily[RET] > cutoff).astype(float).where(valid)
                daily["fold"] = spec["fold"]
            base = train["y"].mean()
            p_ref = np.full(len(daily), base)
            z_ma = (daily.ma20_dev.to_numpy() - train.ma20_dev.mean()) / (train.ma20_dev.std(ddof=1) + 1e-9)
            rows = test_records if test else cv_records
            info = dict(currency=code, fold=spec["fold"], q80_thresh_pct=round(cutoff * 100, 3))
            for family, prob in [("Baseline_Prevalence", p_ref), ("Baseline_MA20Rule", 1 / (1 + np.exp(-z_ma)))]:
                rows.append({**info, "feature_set": "Baseline", "model_family": family,
                             "param": "none", **evaluate_predictions(y, prob[valid])})

            predictions = {"Baseline_Prevalence": p_ref}
            matrices = {}
            previous = panel.iloc[[daily.index[0] - 1]]
            for (fs, mf), grid in grids.items():
                if fs not in matrices:
                    matrices[fs] = build_fold_matrices(train, daily, fs, previous)
                x, z, names = matrices[fs]
                for v in ([params[fs, mf]] if test else grid):
                    clf, prob = fit_predict_model(mf, v, x, train["y"].to_numpy(), z)
                    metrics = evaluate_predictions(y, prob[valid])
                    rows.append({**info, "feature_set": fs, "model_family": mf,
                                 "param": f"l1_ratio={v[0]},C={v[1]}" if mf == "ElasticNet" else v, **metrics})
                    if not test:
                        scores[fs, mf][v].append(metrics)
                    if (fs, mf) in SIGNALS and v == params[fs, mf]:
                        key = SIGNALS[fs, mf]
                        predictions[key] = prob
                        if mf == "LogReg" and fs in calibrators:
                            predictions[key + "_cal"] = prior_calibration(prob, base)
                            raw = clf.decision_function(z)
                            for method, (a, b) in calibrators[fs].items():
                                predictions[f"{key}_platt_{method}"] = expit(a * raw + b)
                    if test and mf in ("ElasticNet", "Shallow-HGB"):
                        predictions[mf] = prob
                    if test and (fs, mf) == ("F3", "LogReg"):
                        # Reuse the selected C and design, changing only the class weights.
                        plain = clone(clf).set_params(class_weight=None).fit(x, train["y"].to_numpy())
                        unweighted = plain.predict_proba(z)[:, 1]
                        predictions["Unweighted_LogReg_F3"] = unweighted
                        prior = predictions[SIGNALS[fs, mf] + "_cal"][valid]
                        offset_checks.append(dict(
                            currency=code, best_C=v,
                            coef_pearson_corr=np.corrcoef(clf.coef_[0], plain.coef_[0])[0, 1],
                            max_abs_prob_diff=np.max(np.abs(prior - unweighted[valid])),
                            prior_brier=brier_score_loss(y, prior),
                            unweighted_brier=brier_score_loss(y, unweighted[valid]),
                            prior_roc=roc_auc_score(y, prior),
                            unweighted_roc=roc_auc_score(y, unweighted[valid]),
                        ))
                        for name, coef in zip(names, clf.coef_[0]):
                            coef_records.append(dict(currency=code, feature=name, best_C=v,
                                                     std_coef=round(float(coef), 4),
                                                     odds_ratio_per_sd=round(float(np.exp(coef)), 4)))
            for col, values in predictions.items():
                if col.startswith("p_"):
                    daily[col] = values
            daily["train_base_rate"] = base
            (test_signal_frames if test else val_signal_frames).append(daily)
            if test:
                comparisons = [("Prevalence", "Baseline_Prevalence", "constant", np.nan)]
                for fs, maps in calibrators.items():
                    key = SIGNALS[fs, "LogReg"]
                    comparisons.extend([
                        (f"LogReg_{fs}", key, "raw", 1.),
                        (f"Prior_LogReg_{fs}", key + "_cal", "prior", 1.),
                        (f"Platt_LogReg_{fs}", key + "_platt_unconstrained", "unconstrained", maps["unconstrained"][0]),
                        (f"PlattPos_LogReg_{fs}", key + "_platt_pos", "pos", maps["pos"][0]),
                    ])
                comparisons.extend((name, name, "raw", 1.) for name in ("ElasticNet", "Shallow-HGB"))
                comparisons.append(("Unweighted_LogReg_F3", "Unweighted_LogReg_F3", "raw", 1.))
                for model, key, method, slope in comparisons:
                    p = predictions[key][valid]
                    m = evaluate_predictions(y, p)
                    diagnostics.append(dict(currency=code, model=model, calibration=method, n=len(y),
                                            train_base_rate=base, pos_rate=m["pos_rate"], map_slope=slope,
                                            platt_slope=slope if method in ("unconstrained", "pos") else np.nan,
                                            pr_auc=m["pr_auc"],
                                            roc_auc=m["roc_auc"], **compute_calibration_diagnostics(y, p, base)))

    save_csv(pd.DataFrame(diagnostics), TABLES_DIR / "classification_calibration_and_upgrade.csv")
    save_csv(pd.DataFrame(offset_checks), VALIDATION_DIR / "prior_offset_vs_unweighted_l2.csv")
    cv_df = pd.DataFrame(cv_records)
    test_df = pd.DataFrame(test_records)
    coef_df = pd.DataFrame(coef_records)
    for frame in (cv_df, test_df):
        frame.insert(5, "q80_thresh_pct", frame.pop("q80_thresh_pct"))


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
