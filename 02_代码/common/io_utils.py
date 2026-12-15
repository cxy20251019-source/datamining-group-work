"""Shared I/O, hashing, and financial risk metrics utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def ensure_dirs(paths: Iterable[Path]) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for data lineage tracking."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """Save DataFrame as UTF-8 with BOM (Excel-friendly on Windows) or clean UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def load_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Read UTF-8 / UTF-8-SIG CSV cleanly."""
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=parse_dates)


def compute_cvar_upper(values: np.ndarray | pd.Series, alpha: float = 0.95) -> float:
    """Compute upper-tail CVaR (mean of worst (1-alpha) fraction of costs) with exact boundary weighting.

    Higher values represent worse (higher RMB) FX purchasing cost.
    With n samples and tail fraction p = 1 - alpha:
      - Sort costs descending: v_0 >= v_1 >= ... >= v_{n-1}
      - Let m = p * n (exact count in upper tail)
      - Take first k = floor(m) full items plus fractional weight (m - k) on item v_k, divided by m.
    This guarantees continuity and monotonicity even for modest sample sizes.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return float("nan")
    p = 1.0 - alpha
    if p <= 0.0:
        return float(np.max(arr))
    if p >= 1.0:
        return float(np.mean(arr))

    desc = np.sort(arr)[::-1]
    m = p * n
    k = int(np.floor(m))
    rem = m - k
    total = float(np.sum(desc[:k]))
    if k < n and rem > 0:
        total += rem * float(desc[k])
    return total / m


def bootstrap_ci_mean(
    values: np.ndarray | pd.Series,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else float("nan")
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def block_bootstrap_paired_diff(
    series_a: np.ndarray | pd.Series,
    series_b: np.ndarray | pd.Series,
    block_len: int = 10,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Circular Moving Block Bootstrap for overlapping rolling-window paired mean & CVaR95 differences.

    Computes diff = A - B (positive => B saves cost / reduces CVaR95 vs A) while preserving
    serial dependence across overlapping rolling purchase windows (GPT-6.3 Astra audit requirement).
    """
    a = np.asarray(series_a, dtype=float)
    b = np.asarray(series_b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return {
            "mean_p": float("nan"), "cvar95_p": float("nan"),
            "mean_diff": float("nan"), "mean_ci_lo": float("nan"), "mean_ci_hi": float("nan"),
            "cvar95_diff": float("nan"), "cvar95_ci_lo": float("nan"), "cvar95_ci_hi": float("nan"),
        }
    blk = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / blk))
    rng = np.random.default_rng(seed)

    obs_mean_diff = float(np.mean(a - b))
    obs_cvar_diff = float(compute_cvar_upper(a, 0.95) - compute_cvar_upper(b, 0.95))

    boot_mean_diffs = np.empty(n_boot, dtype=float)
    boot_cvar_diffs = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + np.arange(blk)) % n).ravel()[:n]
        a_b = a[idx]
        b_b = b[idx]
        boot_mean_diffs[k] = float(np.mean(a_b - b_b))
        boot_cvar_diffs[k] = float(compute_cvar_upper(a_b, 0.95) - compute_cvar_upper(b_b, 0.95))

    def two_sided_p(samples, observed):
        # Recenter paired replicates under H0: difference = 0. Include
        # the observed draw to avoid reporting zero Monte Carlo p-values.
        extreme = np.count_nonzero(np.abs(samples - observed) >= abs(observed))
        return (1 + extreme) / (1 + len(samples))

    return {
        "mean_p": two_sided_p(boot_mean_diffs, obs_mean_diff),
        "cvar95_p": two_sided_p(boot_cvar_diffs, obs_cvar_diff),
        "mean_diff": obs_mean_diff,
        "mean_ci_lo": float(np.quantile(boot_mean_diffs, alpha / 2.0)),
        "mean_ci_hi": float(np.quantile(boot_mean_diffs, 1.0 - alpha / 2.0)),
        "cvar95_diff": obs_cvar_diff,
        "cvar95_ci_lo": float(np.quantile(boot_cvar_diffs, alpha / 2.0)),
        "cvar95_ci_hi": float(np.quantile(boot_cvar_diffs, 1.0 - alpha / 2.0)),
    }
