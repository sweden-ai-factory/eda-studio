"""Downsampling helpers so plots stay fast for millions of rows."""

from __future__ import annotations

import numpy as np


def minmax_decimate(x: np.ndarray, y: np.ndarray, n_out: int = 4000, return_index: bool = False):
    """Keep the min and max of y in each of n_out/2 buckets along x (preserves spikes).

    x must be sorted. NaNs in y are dropped first. return_index: also return the kept positions.
    """
    ok = np.flatnonzero(np.isfinite(y))
    x, y = x[ok], y[ok]
    n = x.size
    if n <= n_out:
        return (x, y, ok) if return_index else (x, y)
    n_b = max(n_out // 2, 1)
    edges = np.linspace(0, n, n_b + 1).astype(int)
    starts = edges[:-1]
    idx_min = np.empty(n_b, dtype=int)
    idx_max = np.empty(n_b, dtype=int)
    for i, (a, b) in enumerate(zip(starts, edges[1:])):
        if b <= a:
            idx_min[i] = idx_max[i] = a
            continue
        seg = y[a:b]
        idx_min[i] = a + int(np.argmin(seg))
        idx_max[i] = a + int(np.argmax(seg))
    idx = np.unique(np.concatenate([idx_min, idx_max]))
    return (x[idx], y[idx], ok[idx]) if return_index else (x[idx], y[idx])


def random_subset(n: int, k: int, seed: int = 0) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=k, replace=False))


def points_in_polygon(x: np.ndarray, y: np.ndarray, poly_x: list[float], poly_y: list[float]) -> np.ndarray:
    """Vectorised even-odd ray casting. Returns a boolean mask."""
    px = np.asarray(poly_x, dtype=float)
    py = np.asarray(poly_y, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    j = len(px) - 1
    for i in range(len(px)):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cond = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= cond & (x < xint)
        j = i
    return inside
