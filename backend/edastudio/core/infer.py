"""Column type inference and smart role suggestions."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("numeric", "categorical", "datetime", "text")
ROLES = ("feature", "target", "id", "group", "time", "excluded")

_ID_NAME = re.compile(r"(^|[\s_\-.])(id|idx|index|key|uuid|guid|nr|no|number|sample|sampleid|obs)$", re.I)
_TARGET_NAME = re.compile(r"(^|[\s_\-.])(target|label|response|outcome|y)$", re.I)


def infer_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    n = int(s.notna().sum())
    if n == 0:
        return "text"
    nun = int(s.nunique(dropna=True))
    if nun <= 50 or nun <= 0.05 * n:
        return "categorical"
    return "text"


def column_profile(s: pd.Series) -> dict[str, Any]:
    n = len(s)
    n_missing = int(s.isna().sum())
    nun = int(s.nunique(dropna=True))
    kind = infer_kind(s)
    prof: dict[str, Any] = {
        "name": s.name,
        "detected": kind,
        "n": n,
        "missing": n_missing,
        "missing_frac": (n_missing / n) if n else 0.0,
        "unique": nun,
        "constant": nun <= 1,
    }
    if kind == "numeric":
        v = pd.to_numeric(s, errors="coerce").astype(float).to_numpy()
        v = v[np.isfinite(v)]
        if v.size:
            prof.update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()))
            prof["integer"] = bool(np.all(np.mod(v[:10000], 1) == 0))
            prof["spark"] = sparkline(v)
            prof["positive"] = bool(v.min() > 0)
    elif kind in ("categorical", "text"):
        top = s.astype("string").value_counts(dropna=True).head(6)
        prof["top"] = [[str(k), int(c)] for k, c in top.items()]
    elif kind == "datetime":
        d = s.dropna()
        if len(d):
            prof.update(min=d.min().isoformat(), max=d.max().isoformat())
            prof["monotonic"] = bool(d.is_monotonic_increasing)
    return prof


def sparkline(v: np.ndarray, bins: int = 18) -> list[int]:
    if v.size == 0:
        return []
    lo, hi = np.nanpercentile(v, [0.5, 99.5]) if v.size > 50 else (v.min(), v.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [int(v.size)]
    counts, _ = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    return counts.astype(int).tolist()


def suggest_role(prof: dict[str, Any]) -> str:
    kind, name = prof["detected"], str(prof["name"])
    n_valid = prof["n"] - prof["missing"]
    if n_valid == 0 or prof["constant"]:
        return "excluded"
    if kind == "datetime":
        return "time"
    if kind == "text":
        return "id" if prof["unique"] >= 0.9 * n_valid else "excluded"
    if kind == "categorical":
        if prof["unique"] == n_valid and n_valid > 20:
            return "id"
        if _ID_NAME.search(name):
            return "id"
        return "group"
    # numeric
    if _ID_NAME.search(name) and prof.get("integer") and prof["unique"] >= 0.9 * n_valid:
        return "id"
    if name.lower() in ("unnamed: 0", "index", "rownames"):
        return "id"
    if _TARGET_NAME.search(name):
        return "target"
    return "feature"


def default_kind_for_role(detected: str, role: str) -> str:
    return detected
