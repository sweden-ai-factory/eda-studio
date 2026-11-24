"""The time axis of a dataset (for time-series methods and time-aware cross-validation).

A time axis is either a date/time column (clock time) or a numeric column with the role 'Time', e.g. elapsed
seconds or a sample number. For numeric columns the unit is read from the name (`time_elapsed_s`, `t_min`, ...);
without a recognisable unit the values are used as they are ("steps").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .session import Session

_UNITS = [  # (pattern on the lower-case name, seconds per unit, label)
    (r"(ms|msec|millis|milliseconds?)", 0.001, "ms"),
    (r"(s|sec|secs|seconds?)", 1.0, "s"),
    (r"(m|min|mins|minutes?)", 60.0, "min"),
    (r"(h|hr|hrs|hours?)", 3600.0, "h"),
    (r"(d|days?)", 86400.0, "d"),
]


def numeric_time_unit(name: str) -> tuple[float, str] | None:
    """Seconds per unit of a numeric time column, from its name (None when unknown)."""
    low = name.lower()
    for pat, sec, label in _UNITS:
        if re.search(rf"(^|[_\s\-(\[]){pat}($|[_\s\-)\]])", low):
            return sec, label
    return None


def time_column(s: Session, allow_numeric: bool = False) -> str | None:
    """The column that orders observations in time, or None.

    Prefers the 'time' role, and local clock time over UTC (daily/weekly cycles follow local working hours).
    With `allow_numeric`, a numeric column with the role 'time' also counts (elapsed time, sample number).
    """
    cfg = s.config.columns
    cols = [c for c in s.df.columns if cfg[c].kind == "datetime" and cfg[c].role != "excluded"]
    if allow_numeric:
        cols += [c for c in s.df.columns if cfg[c].role == "time" and cfg[c].kind == "numeric"]
    cols.sort(key=lambda c: (0 if cfg[c].role == "time" else 1, 0 if "local" in c.lower() else 1 if "utc" not in c.lower() else 2))
    return cols[0] if cols else None


@dataclass
class TimeAxis:
    col: str
    kind: str  # 'datetime' | 'numeric'
    unit_seconds: float | None  # numeric axis: seconds per unit (None = unknown units)
    unit_label: str | None
    values: np.ndarray  # per row: epoch seconds (datetime), seconds (numeric with unit) or raw values; NaN if missing

    @property
    def clock(self) -> bool:
        return self.kind == "datetime"

    @property
    def in_seconds(self) -> bool:
        return self.kind == "datetime" or self.unit_seconds is not None

    def describe(self) -> str:
        if self.clock:
            return f"'{self.col}' (date/time)"
        return f"'{self.col}' (numeric, {self.unit_label or 'unit unknown - used as steps'})"


def time_axis(s: Session) -> TimeAxis | None:
    col = time_column(s, allow_numeric=True)
    if col is None:
        return None
    if s.config.columns[col].kind == "datetime":
        return TimeAxis(col, "datetime", None, None, time_seconds(s, col))
    unit = numeric_time_unit(col)
    v = s.numeric(col, transformed=False, cleaned=False).astype(float)
    return TimeAxis(col, "numeric", unit[0] if unit else None, unit[1] if unit else None, v * unit[0] if unit else v)


def time_role_problem(s: Session) -> str | None:
    """Explains why a column with the Time role cannot be used (e.g. text that was not recognised as a date)."""
    cfg = s.config.columns
    bad = [c for c in s.df.columns if cfg[c].role == "time" and cfg[c].kind not in ("datetime", "numeric")]
    if bad:
        return (f"'{bad[0]}' has the role Time but is stored as {cfg[bad[0]].kind}, not as a date or a number. "
                "In Dataset setup change its type to date/time (or pick a numeric time column).")
    return None


def time_seconds(s: Session, col: str) -> np.ndarray:
    """Seconds since the epoch (NaN where missing), over all rows."""
    t = pd.to_datetime(s.df[col], errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    v = t.to_numpy(dtype="datetime64[ns]").astype("int64").astype(float) / 1e9
    v[t.isna().to_numpy()] = np.nan
    return v


def typical_step(sec: np.ndarray) -> float | None:
    """Median positive spacing of sorted time stamps."""
    x = np.sort(sec[np.isfinite(sec)])
    d = np.diff(x)
    d = d[d > 0]
    return float(np.median(d)) if d.size else None


def step_text(sec: float, in_seconds: bool = True) -> str:
    if not in_seconds:
        return f"{sec:g} (time units)"
    if sec < 90:
        return f"{sec:g} s"
    if sec < 5400:
        return f"{sec / 60:g} min"
    if sec < 172800:
        return f"{sec / 3600:g} h"
    return f"{sec / 86400:g} d"
