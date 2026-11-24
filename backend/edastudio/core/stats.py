"""Small statistics helpers (descriptives, KDE, box stats)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as sps

MAX_KDE_POINTS = 20000


def describe(v: np.ndarray) -> dict[str, Any]:
    n_total = v.size
    x = v[np.isfinite(v)]
    n = x.size
    out: dict[str, Any] = {"n": int(n), "missing": int(n_total - n), "missing_frac": (n_total - n) / n_total if n_total else 0}
    if n == 0:
        return out
    q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
    iqr = q[4] - q[2]
    lo, hi = q[2] - 1.5 * iqr, q[4] + 1.5 * iqr
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    out.update(
        mean=mean, std=sd, min=float(x.min()), max=float(x.max()),
        p1=float(q[0]), p5=float(q[1]), q1=float(q[2]), median=float(q[3]), q3=float(q[4]), p95=float(q[5]), p99=float(q[6]),
        iqr=float(iqr), range=float(x.max() - x.min()),
        cv=(sd / abs(mean)) if mean != 0 else None,
        sem=sd / np.sqrt(n) if n > 1 else None,
        unique=int(np.unique(x[:200000]).size),
        zeros=int(np.sum(x == 0)),
        outliers=int(np.sum((x < lo) | (x > hi))),
    )
    if n > 2 and sd > 0:
        out["skew"] = float(sps.skew(x))
        out["kurtosis"] = float(sps.kurtosis(x))
    if n >= 8 and sd > 0:
        sample = x if n <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
        try:
            if sample.size <= 5000:
                p = float(sps.shapiro(sample).pvalue)
                out["normality"] = {"test": "Shapiro-Wilk", "p": p}
        except Exception:  # noqa: BLE001
            pass
    return out


def kde_curve(x: np.ndarray, grid: np.ndarray, bw: str | float = "scott") -> np.ndarray:
    x = x[np.isfinite(x)]
    if x.size < 2 or np.ptp(x) == 0:
        return np.zeros_like(grid)
    if x.size > MAX_KDE_POINTS:
        x = np.random.default_rng(0).choice(x, MAX_KDE_POINTS, replace=False)
    try:
        return sps.gaussian_kde(x, bw_method=bw)(grid)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros_like(grid)


def box_stats(x: np.ndarray, max_outliers: int = 1500) -> dict[str, Any]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = x[(x >= lo_f) & (x <= hi_f)]
    lw = float(inside.min()) if inside.size else float(q1)
    uw = float(inside.max()) if inside.size else float(q3)
    outl = x[(x < lo_f) | (x > hi_f)]
    if outl.size > max_outliers:
        outl = np.random.default_rng(0).choice(outl, max_outliers, replace=False)
    return {
        "n": int(x.size), "q1": float(q1), "median": float(med), "q3": float(q3), "lower": lw, "upper": uw,
        "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if x.size > 1 else 0.0, "outliers": outl.tolist(),
    }


def safe_range(x: np.ndarray, pad: float = 0.0) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    lo, hi = float(x.min()), float(x.max())
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    span = hi - lo
    return lo - pad * span, hi + pad * span
