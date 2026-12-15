"""Step 04: K-means Hard Clustering vs. GMM Soft-Regime Identification & Stability Diagnostics.

Strictly fits StandardScaler, KMeans, and GaussianMixture ONLY on the 2022-2025 training period
(purging the last 5 days of 2025) and projects 2026 test observations onto the frozen parameters
so there is zero data leakage!
Also evaluates K in {2, 3, 4, 5} via Elbow (inertia), Silhouette score, 20-seed / bootstrap ARI,
and diagonal/full-covariance GMM BIC, AIC, and normalized posterior entropy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import (
    CURRENCY_SCENARIOS,
    DEFAULT_K_CLUSTERS,
    F1_COLS,
    FINAL_TRAIN_END,
    PROCESSED_DIR,
    PURGE_GAP_DAYS,
    RANDOM_SEED,
    TABLES_DIR,
    VALIDATION_DIR,
)
from common.io_utils import ensure_dirs, load_csv, save_csv


def order_clusters_by_volatility(centers: np.ndarray, scaler: StandardScaler, feature_cols: list[str]) -> np.ndarray:
    """Order cluster/component IDs deterministically from lowest to highest 20d volatility (vol_20d)."""
    centers_orig = scaler.inverse_transform(centers)
    vol_idx = feature_cols.index("vol_20d")
    return np.argsort(centers_orig[:, vol_idx])


def label_regime_names(k: int) -> dict[int, str]:
    if k == 3:
        return {0: "低波平稳期", 1: "温和波动期", 2: "高波剧震期"}
    return {i: f"市场状态C{i}" for i in range(k)}


def fit_gmm_soft_features(
    X_tr_f1: np.ndarray,
    X_ev_f1: np.ndarray,
    scaler_f1: StandardScaler,
    k: int = DEFAULT_K_CLUSTERS,
    cov_type: str = "diag",
    random_state: int = RANDOM_SEED,
) -> tuple[GaussianMixture, np.ndarray, np.ndarray, np.ndarray]:
    """Fit GMM strictly on X_tr_f1, order components by vol_20d, and return soft posteriors + log-odds drift."""
    gmm = GaussianMixture(
        n_components=k,
        covariance_type=cov_type,
        reg_covar=1e-4,
        n_init=10,
        random_state=random_state,
    )
    gmm.fit(X_tr_f1)
    order = order_clusters_by_volatility(gmm.means_, scaler_f1, F1_COLS)
    p_tr = gmm.predict_proba(X_tr_f1)[:, order]
    p_ev = gmm.predict_proba(X_ev_f1)[:, order]
    return gmm, p_tr, p_ev, order


def normalized_entropy(probs: np.ndarray) -> float:
    """Mean normalized Shannon entropy in [0, 1] across rows."""
    k = probs.shape[1]
    p = np.clip(probs, 1e-12, 1.0)
    ent = -np.sum(p * np.log(p), axis=1) / np.log(k)
    return float(np.mean(ent))


def main() -> None:
    ensure_dirs([TABLES_DIR, VALIDATION_DIR])
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])

    k_eval_rows = []
    gmm_eval_rows = []
    profile_rows = []
    regime_panels = []

    for code in CURRENCY_SCENARIOS:
        sub = df[df["currency"] == code].sort_values("date").reset_index(drop=True)
        train_mask_raw = sub["date"] <= FINAL_TRAIN_END
        train_indices = sub.index[train_mask_raw].to_numpy()
        # Purge last 5 trading days of training period
        train_indices = train_indices[:-PURGE_GAP_DAYS]
        train_sub = sub.loc[train_indices].dropna(subset=F1_COLS).copy()
        all_valid = sub.dropna(subset=F1_COLS).copy()

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_sub[F1_COLS])
        X_all = scaler.transform(all_valid[F1_COLS])

        # Reference K=3 fit for ARI comparison
        km_ref = KMeans(n_clusters=DEFAULT_K_CLUSTERS, n_init=20, random_state=RANDOM_SEED)
        labels_ref = km_ref.fit_predict(X_train)

        # Precompute train q80 for surge-rate stratification audit
        q80_tr_only = float(train_sub["fwd_log_ret_5d"].dropna().quantile(0.80))
        y_tr_surge = (train_sub["fwd_log_ret_5d"] > q80_tr_only).to_numpy()

        # Evaluate K-means K in {2, 3, 4, 5}
        for k in [2, 3, 4, 5]:
            km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
            labels = km.fit_predict(X_train)
            sil = float(silhouette_score(X_train, labels))
            ari_vs_k3 = float(adjusted_rand_score(labels_ref, labels))

            seed_aris = []
            for s in range(20):
                km_s = KMeans(n_clusters=k, n_init=1, random_state=RANDOM_SEED + s + 100)
                seed_aris.append(adjusted_rand_score(labels, km_s.fit_predict(X_train)))

            rng = np.random.default_rng(RANDOM_SEED + k)
            boot_aris = []
            n_tr = len(X_train)
            for b in range(20):
                b_idx = rng.choice(n_tr, size=int(0.8 * n_tr), replace=False)
                km_b = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED + b)
                km_b.fit(X_train[b_idx])
                pred_full = km_b.predict(X_train)
                boot_aris.append(adjusted_rand_score(labels, pred_full))

            k_eval_rows.append({
                "currency": code,
                "k": k,
                "n_train": n_tr,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
                "ari_vs_k3": round(ari_vs_k3, 4),
                "init_ari_mean": round(float(np.mean(seed_aris)), 4),
                "bootstrap_ari_mean": round(float(np.mean(boot_aris)), 4),
            })

            # Evaluate GMM (diag and full covariance) strictly on train_sub
            for cov_type in ["diag", "full"]:
                gmm, p_tr_g, _, _ = fit_gmm_soft_features(X_train, X_train, scaler, k=k, cov_type=cov_type)
                g_labels = np.argmax(p_tr_g, axis=1)
                n_uniq = len(np.unique(g_labels))
                g_sil = float(silhouette_score(X_train, g_labels)) if n_uniq > 1 else float("nan")
                g_ent = normalized_entropy(p_tr_g)
                # Weighted posterior surge rate per component
                rates = []
                for ci in range(k):
                    w = p_tr_g[:, ci]
                    rates.append(float(np.sum(w * y_tr_surge) / max(np.sum(w), 1e-9)))
                ratio = max(rates) / max(min(rates), 1e-6)
                gmm_eval_rows.append({
                    "currency": code,
                    "covariance_type": cov_type,
                    "k": k,
                    "n_train": n_tr,
                    "bic": round(float(gmm.bic(X_train)), 2),
                    "aic": round(float(gmm.aic(X_train)), 2),
                    "silhouette_argmax": round(g_sil, 4) if not np.isnan(g_sil) else np.nan,
                    "mean_norm_entropy": round(g_ent, 4),
                    "min_comp_surge_pct": round(min(rates) * 100.0, 2),
                    "max_comp_surge_pct": round(max(rates) * 100.0, 2),
                    "surge_strat_ratio": round(ratio, 2),
                })

        # Fit final K=3 K-means strictly on train and order clusters by volatility
        km3 = KMeans(n_clusters=DEFAULT_K_CLUSTERS, n_init=20, random_state=RANDOM_SEED)
        km3.fit(X_train)
        order = order_clusters_by_volatility(km3.cluster_centers_, scaler, F1_COLS)
        inv_map = {int(old): int(new) for new, old in enumerate(order)}
        names = label_regime_names(DEFAULT_K_CLUSTERS)

        raw_all_labels = km3.predict(X_all)
        ordered_labels = np.array([inv_map[int(lbl)] for lbl in raw_all_labels])
        dists = km3.transform(X_all)[:, order]

        # Fit final K=3 diagonal GMM strictly on train and project soft posteriors
        _, _, p_all_gmm, _ = fit_gmm_soft_features(X_train, X_all, scaler, k=DEFAULT_K_CLUSTERS, cov_type="diag")

        all_valid["regime_id"] = ordered_labels
        all_valid["regime_name"] = [names[i] for i in ordered_labels]
        for ci in range(DEFAULT_K_CLUSTERS):
            all_valid[f"dist_c{ci}"] = dists[:, ci]
            all_valid[f"p_gmm_c{ci}"] = p_all_gmm[:, ci]
        eps = 1e-4
        log_odds_hl = np.log((p_all_gmm[:, 2] + eps) / (p_all_gmm[:, 0] + eps))
        all_valid["gmm_log_odds_hl"] = log_odds_hl
        all_valid["d1_gmm_log_odds_hl"] = pd.Series(log_odds_hl, index=all_valid.index).diff().fillna(0.0)
        regime_panels.append(all_valid)

        # Profile each K-means cluster on the 2022-2025 training period
        train_labeled = all_valid[all_valid["date"].isin(train_sub["date"])]
        q80_train = float(train_labeled["fwd_log_ret_5d"].dropna().quantile(0.80))
        for cid in range(DEFAULT_K_CLUSTERS):
            c_sub = train_labeled[train_labeled["regime_id"] == cid]
            surge_rate = float((c_sub["fwd_log_ret_5d"] > q80_train).mean()) if len(c_sub) else np.nan
            profile_rows.append({
                "currency": code,
                "regime_id": cid,
                "regime_name": names[cid],
                "n_train_days": len(c_sub),
                "share_pct": round(len(c_sub) / len(train_labeled) * 100.0, 2),
                "mean_d5_log_pct": round(float(c_sub["d5_log_sell"].mean() * 100.0), 3),
                "mean_vol20_ann_pct": round(float(c_sub["vol_20d"].mean() * np.sqrt(242) * 100.0), 2),
                "mean_ma20_dev_pct": round(float(c_sub["ma20_dev"].mean() * 100.0), 3),
                "mean_rel_spread_bp": round(float(c_sub["rel_spread"].mean() * 10000.0), 2),
                "mean_cn_us_10y_spread": round(float(c_sub["cn_us_spread_10y_lag1"].mean()), 3),
                "train_5d_surge_rate_pct": round(surge_rate * 100.0, 2),
            })

    k_eval_df = pd.DataFrame(k_eval_rows)
    gmm_eval_df = pd.DataFrame(gmm_eval_rows)
    profile_df = pd.DataFrame(profile_rows)
    panel_df = pd.concat(regime_panels, ignore_index=True)

    save_csv(k_eval_df, VALIDATION_DIR / "clustering_k_stability.csv")
    save_csv(gmm_eval_df, VALIDATION_DIR / "gmm_bic_comparison.csv")
    save_csv(profile_df, TABLES_DIR / "regime_cluster_profiles.csv")
    save_csv(panel_df, PROCESSED_DIR / "fx_with_regimes_for_viz.csv")

    print("[Step04] K-means + GMM soft-regime diagnostics completed!")
    print(gmm_eval_df[gmm_eval_df["covariance_type"] == "diag"][["currency", "k", "bic", "aic", "mean_norm_entropy", "surge_strat_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
