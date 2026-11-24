"""Univariate outlier rules: robust z (MAD), IQR fences, percentiles, valid range.

A rule flags values outside [lo, hi]; the action either removes them (-> missing,
handled later by the missing-value strategy) or clips them to the limit.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

MAD_TO_SD = 1.4826  # makes the MAD comparable to a standard deviation for normal data


class OutlierRule(BaseModel):
    method: Literal["mad", "iqr", "percentile", "range"] = "mad"
    action: Literal["remove", "clip"] = "remove"
    k: float = 3.5  # robust SDs (mad) or IQR multiples (iqr)
    lo: float | None = None  # percentile (0-100) or lower bound (range)
    hi: float | None = None  # percentile (0-100) or upper bound (range)


def describe_rule(r: OutlierRule) -> str:
    verb = "removed" if r.action == "remove" else "clipped"
    if r.method == "mad":
        return f"values more than {r.k:g} robust SD from the median {verb}"
    if r.method == "iqr":
        return f"values beyond {r.k:g}×IQR outside the quartiles {verb}"
    if r.method == "percentile":
        return f"values below P{r.lo if r.lo is not None else 1:g} / above P{r.hi if r.hi is not None else 99:g} {verb}"
    lo = "−∞" if r.lo is None else f"{r.lo:g}"
    hi = "∞" if r.hi is None else f"{r.hi:g}"
    return f"values outside [{lo}, {hi}] {verb}"


def limits(v: np.ndarray, r: OutlierRule) -> tuple[float, float]:
    x = v[np.isfinite(v)]
    if r.method == "range":
        return (-np.inf if r.lo is None else float(r.lo), np.inf if r.hi is None else float(r.hi))
    if x.size < 3:
        return -np.inf, np.inf
    if r.method == "mad":
        med = float(np.median(x))
        s = float(np.median(np.abs(x - med))) * MAD_TO_SD
        if s <= 0:  # more than half the values identical -> fall back to IQR, then SD
            q1, q3 = np.percentile(x, [25, 75])
            s = float(q3 - q1) / 1.349 or float(x.std())
        if s <= 0:
            return -np.inf, np.inf
        return med - r.k * s, med + r.k * s
    if r.method == "iqr":
        q1, q3 = np.percentile(x, [25, 75])
        iqr = float(q3 - q1)
        return float(q1 - r.k * iqr), float(q3 + r.k * iqr)
    lo_p = 1.0 if r.lo is None else float(np.clip(r.lo, 0, 50))
    hi_p = 99.0 if r.hi is None else float(np.clip(r.hi, 50, 100))
    lo, hi = np.percentile(x, [lo_p, hi_p])
    return float(lo), float(hi)


def apply(v: np.ndarray, r: OutlierRule, ref: np.ndarray | None = None) -> tuple[np.ndarray, int, float, float]:
    """Returns (treated copy, number of flagged values, lo, hi).

    ref: the values the limits are estimated from (the active rows); defaults to v.
    """
    lo, hi = limits(v if ref is None else ref, r)
    out = np.array(v, dtype=float, copy=True)
    with np.errstate(invalid="ignore"):
        low = out < lo
        high = out > hi
    n = int(low.sum() + high.sum())
    if r.action == "clip":
        out[low] = lo
        out[high] = hi
    else:
        out[low | high] = np.nan
    return out, n, lo, hi


def count_flagged(v: np.ndarray, r: OutlierRule) -> tuple[int, float, float]:
    lo, hi = limits(v, r)
    with np.errstate(invalid="ignore"):
        n = int(np.sum((v < lo) | (v > hi)))
    return n, lo, hi
