"""Step 04: K-means Market Regime Clustering & Stability Diagnostics.

Strictly fits StandardScaler + KMeans ONLY on the 2022-2025 training period
(purging the last 5 days of 2025) and projects 2026 test observations onto the
frozen centroids so there is zero data leakage!
Also evaluates K in {2, 3, 4, 5} via Elbow (inertia), Silhouette score,
and 20-seed / bootstrap Adjusted Rand Index (ARI) stability.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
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


def order_clusters_by_volatility(km: KMeans, scaler: StandardScaler, feature_cols: list[str]) -> np.ndarray:
    """Order cluster IDs deterministically from lowest to highest 20d volatility (vol_20d)."""
    centers_orig = scaler.inverse_transform(km.cluster_centers_)
    vol_idx = feature_cols.index("vol_20d")
    order = np.argsort(centers_orig[:, vol_idx])
    return order


def label_regime_names(k: int) -> dict[int, str]:
    if k == 3:
        return {0: "低波平稳期", 1: "温和波动期", 2: "高波剧震期"}
    return {i: f"市场状态C{i}" for i in range(k)}


def main() -> None:
    ensure_dirs([TABLES_DIR, VALIDATION_DIR])
    df = load_csv(PROCESSED_DIR / "fx_features_clean.csv", parse_dates=["date"])

    k_eval_rows = []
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

        # Evaluate K in {2, 3, 4, 5}
        for k in [2, 3, 4, 5]:
            km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
            labels = km.fit_predict(X_train)
            sil = float(silhouette_score(X_train, labels))
            ari_vs_k3 = float(adjusted_rand_score(labels_ref, labels))

            # 20-seed initialization consistency
            seed_aris = []
            for s in range(20):
                km_s = KMeans(n_clusters=k, n_init=1, random_state=RANDOM_SEED + s + 100)
                seed_aris.append(adjusted_rand_score(labels, km_s.fit_predict(X_train)))

            # Bootstrap stability (20 resamples, 80% subsample)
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

        # Fit final K=3 strictly on train and order clusters by volatility
        km3 = KMeans(n_clusters=DEFAULT_K_CLUSTERS, n_init=20, random_state=RANDOM_SEED)
        km3.fit(X_train)
        order = order_clusters_by_volatility(km3, scaler, F1_COLS)
        inv_map = {int(old): int(new) for new, old in enumerate(order)}
        names = label_regime_names(DEFAULT_K_CLUSTERS)

        raw_all_labels = km3.predict(X_all)
        ordered_labels = np.array([inv_map[int(lbl)] for lbl in raw_all_labels])
        dists = km3.transform(X_all)[:, order]

        all_valid["regime_id"] = ordered_labels
        all_valid["regime_name"] = [names[i] for i in ordered_labels]
        for ci in range(DEFAULT_K_CLUSTERS):
            all_valid[f"dist_c{ci}"] = dists[:, ci]
        regime_panels.append(all_valid)

        # Profile each cluster on the 2022-2025 training period + 2026 out-of-sample check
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
    profile_df = pd.DataFrame(profile_rows)
    panel_df = pd.concat(regime_panels, ignore_index=True)

    save_csv(k_eval_df, VALIDATION_DIR / "clustering_k_stability.csv")
    save_csv(profile_df, TABLES_DIR / "regime_cluster_profiles.csv")
    save_csv(panel_df, PROCESSED_DIR / "fx_with_regimes_for_viz.csv")

    print("[Step04] K-means regime clustering & stability diagnostics completed!")
    print(profile_df[["currency", "regime_name", "share_pct", "mean_vol20_ann_pct", "mean_ma20_dev_pct", "train_5d_surge_rate_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
