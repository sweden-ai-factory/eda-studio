"""Cross-validation fold plans shared by all predictive models.

Rows that belong together (the 5 samples of one batch, the minutes of one run) must never be split between the
training and the test part of a fold - otherwise the model is judged on near-copies of rows it has seen and the
scores are too optimistic (data leakage). Schemes:

* random - shuffled K-fold (stratified for classes); only valid when rows are independent;
* time   - contiguous blocks along the time axis (autocorrelated process data);
* group  - all rows with the same value of a column (batch, ID, lot, ...) stay in the same fold;
* auto   - time blocks if there is a time axis, else grouping by an ID column with repeated values, else random.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from .errors import UserError, require
from .session import SELECTION_COLUMN, Session
from .timeaxis import time_axis

Scheme = Literal["auto", "random", "time", "group"]


@dataclass
class CVPlan:
    folds: list[tuple[np.ndarray, np.ndarray]]  # (train, test) positions into the analysed rows
    scheme: str  # resolved scheme
    desc: str
    groups: np.ndarray | None  # group label per analysed row (group scheme)
    time_ordered: bool
    group_col: str | None = None
    t: np.ndarray | None = None  # time per analysed row (time scheme)

    def to_json(self) -> dict[str, Any]:
        return {"scheme": self.scheme, "desc": self.desc, "folds": len(self.folds), "group_col": self.group_col}


TIME_PERIODS = {"hour": 3600.0, "day": 86400.0, "week": 604800.0}
TIME_PREFIX = "@time:"


def _period_values(s: Session, period: str) -> np.ndarray:
    tax = time_axis(s)
    require(tax is not None and tax.in_seconds, "Grouping by time period needs a time axis in real time units.")
    t = tax.values
    size = TIME_PERIODS[period]
    offset = 3 * 86400.0 if (period == "week" and tax.clock) else 0.0  # clock weeks start on Monday (1970-01-01 was a Thursday)
    g = np.floor((t + offset) / size)
    out = np.full(t.shape, "(missing)", dtype=object)
    ok = np.isfinite(g)
    out[ok] = g[ok].astype("int64").astype(str)
    return out


def _group_values(s: Session, col: str) -> np.ndarray:
    if col.startswith(TIME_PREFIX):
        return _period_values(s, col[len(TIME_PREFIX):])
    v = s.df[col]
    return np.where(v.isna().to_numpy(), "(missing)", v.astype(str).to_numpy())


def group_label(col: str | None, s: Session | None = None) -> str:
    if col and col.startswith(TIME_PREFIX):
        tax = time_axis(s) if s is not None else None
        return f"{col[len(TIME_PREFIX):]} (from {tax.col})" if tax else col[len(TIME_PREFIX):]
    return col or ""


def group_candidates(s: Session) -> list[dict[str, Any]]:
    """Every column that can define CV groups, with its number of groups; the likely grouping columns first.

    `suggested`: IDs / groups / categories / integer codes whose values repeat; `unique`: (almost) every row has its
    own value, so grouping by it is the same as random rows.
    """
    key = ("cv_groups", s.data_version)
    if key in s.cache:
        return s.cache[key]
    rows = s.active_rows()
    n = len(rows)
    out: list[dict[str, Any]] = []
    tax = time_axis(s)
    if tax is not None and tax.in_seconds and n > 1:
        t = np.sort(tax.values[rows][np.isfinite(tax.values[rows])])
        span = float(t[-1] - t[0]) if t.size else 0.0
        step = float(np.median(np.diff(t))) if t.size > 1 else 0.0
        for period, size in TIME_PERIODS.items():
            if step and step < size and span > 2 * size:
                ng = int(np.unique(np.floor(t / size)).size)
                if 2 <= ng < n:
                    out.append({"name": f"{TIME_PREFIX}{period}", "label": f"Each {period} (from {tax.col})", "kind": "time", "role": "time",
                                "n_groups": ng, "rows_per_group": round(n / ng, 1), "suggested": True, "unique": False})
    frame = s.df.iloc[rows]
    for c in s.df.columns:
        cc = s.config.columns[c]
        if c == SELECTION_COLUMN or cc.kind == "datetime":
            continue
        ng = int(frame[c].nunique(dropna=False))
        if ng < 2:
            continue
        rpg = n / ng
        v = frame[c]
        integer_like = cc.kind == "numeric" and bool(np.all(np.mod(v.dropna().to_numpy(dtype=float), 1) == 0))
        suggested = rpg >= 1.5 and (cc.role in ("id", "group") or cc.kind in ("categorical", "text") or c in s.derived or integer_like)
        out.append({"name": c, "label": c, "kind": cc.kind, "role": cc.role, "n_groups": ng, "rows_per_group": round(rpg, 1),
                    "suggested": bool(suggested), "unique": ng >= 0.9 * n})
    role_rank = {"id": 0, "group": 1}
    out.sort(key=lambda g: (0 if g["kind"] == "time" else 1 if g["suggested"] else 2 if not g["unique"] else 3,
                            role_rank.get(g["role"], 2), -g["rows_per_group"]))
    s.cache[key] = out
    return out


def auto_group_column(s: Session) -> str | None:
    """An ID column with repeated values (several rows per ID) - the classic leakage case."""
    for g in group_candidates(s):
        if g["role"] == "id" and g["kind"] != "time" and g["rows_per_group"] >= 1.5 and g["n_groups"] >= 3:
            return g["name"]
    return None


def resolve(s: Session, scheme: Scheme, group_col: str | None) -> tuple[str, str | None]:
    if scheme == "auto":
        if time_axis(s) is not None:
            return "time", None
        g = auto_group_column(s)
        return ("group", g) if g else ("random", None)
    if scheme == "group":
        require(bool(group_col), "Choose the column that defines the groups for cross-validation.")
        if group_col.startswith(TIME_PREFIX):
            require(group_col[len(TIME_PREFIX):] in TIME_PERIODS, f"Unknown time period '{group_col}'.")
        else:
            require(group_col in s.df.columns, f"The grouping column '{group_col}' is not in the dataset.")
    if scheme == "time":
        require(time_axis(s) is not None, "Time-block cross-validation needs a time column.", "Give a date/time or numeric time column the role Time.")
    return scheme, group_col if scheme == "group" else None


def auto_text(s: Session) -> str:
    scheme, col = resolve(s, "auto", None)
    if scheme == "time":
        return f"time blocks along {time_axis(s).col}"
    if scheme == "group":
        g = next(x for x in group_candidates(s) if x["name"] == col)
        return f"grouped by {group_label(col, s)} ({g['rows_per_group']:g} rows per group)"
    return "random folds"


def make_plan(s: Session, rows: np.ndarray, k: int, scheme: Scheme = "auto", group_col: str | None = None,
              y: np.ndarray | None = None, classification: bool = False, seed: int = 0) -> CVPlan:
    """Folds over positions 0..len(rows)-1 of the analysed rows (`rows` = row indices into the session data)."""
    n = len(rows)
    scheme_r, col = resolve(s, scheme, group_col)
    prefix = "Auto: " if scheme == "auto" else ""
    if scheme_r == "time":
        tax = time_axis(s)
        t = tax.values[rows]
        order = np.argsort(np.where(np.isfinite(t), t, np.nanmax(t) if np.isfinite(t).any() else 0), kind="stable")
        k = int(min(k, max(2, n // 10)))
        blocks = np.array_split(order, k)
        folds = [(np.sort(np.concatenate([b for j, b in enumerate(blocks) if j != i])), np.sort(blocks[i])) for i in range(k)]
        return CVPlan(folds, "time", f"{prefix}{k} contiguous time blocks along {tax.col} (each block predicted by a model trained on the other periods)",
                      None, True, t=t)
    if scheme_r == "group":
        groups = _group_values(s, col)[rows]
        n_groups = int(np.unique(groups).size)
        if n_groups < 2:
            raise UserError(f"'{group_label(col, s)}' has only one value among the analysed rows - it cannot define cross-validation groups.")
        if n_groups >= 0.9 * n:
            raise UserError(f"Almost every row has its own value of '{group_label(col, s)}' ({n_groups:,} groups for {n:,} rows).",
                            "Grouping by it is the same as random rows - pick the column that marks rows belonging together (batch, run, ID).")
        k = int(min(k, n_groups))
        if classification and y is not None:
            try:
                splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                folds = [(tr, te) for tr, te in splitter.split(np.zeros(n), y, groups)]
            except ValueError:
                folds = [(tr, te) for tr, te in GroupKFold(n_splits=k).split(np.zeros(n), y, groups)]
        else:
            folds = [(tr, te) for tr, te in GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n), groups=groups)]
        return CVPlan(folds, "group", f"{prefix}{k}-fold cross-validation grouped by {group_label(col, s)} ({n_groups:,} groups; all rows of a group stay together)",
                      groups, False, col)
    k = int(min(k, n))
    if classification and y is not None:
        _, counts = np.unique(y, return_counts=True)
        k = int(max(2, min(k, counts.min())))
        folds = [(tr, te) for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n), y)]
        return CVPlan(folds, "random", f"{prefix}{k}-fold stratified cross-validation (random rows)", None, False)
    folds = [(tr, te) for tr, te in KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n))]
    return CVPlan(folds, "random", f"{prefix}{k}-fold cross-validation (random rows)", None, False)


def inner_split(tr: np.ndarray, plan: CVPlan, max_rows: int, rng: np.random.Generator, frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Training rows (capped) and an early-stopping validation part that respects the same scheme."""
    if plan.groups is not None:
        g = plan.groups[tr]
        uniq = np.unique(g)
        if uniq.size >= 4:
            val_groups = rng.choice(uniq, size=max(1, int(round(frac * uniq.size))), replace=False)
            is_val = np.isin(g, val_groups)
            fit, val = tr[~is_val], tr[is_val]
            if fit.size > max_rows:  # cap by whole groups
                keep = rng.permutation(np.unique(plan.groups[fit]))
                sizes = {u: c for u, c in zip(*np.unique(plan.groups[fit], return_counts=True))}
                chosen, total = [], 0
                for u in keep:
                    if total >= max_rows:
                        break
                    chosen.append(u)
                    total += sizes[u]
                fit = fit[np.isin(plan.groups[fit], chosen)]
            return np.sort(fit), np.sort(val)
    if tr.size > max_rows:
        tr = np.sort(rng.choice(tr, size=max_rows, replace=False))
    n_val = max(1, int(round(frac * tr.size)))
    if plan.time_ordered and plan.t is not None:
        by_time = tr[np.argsort(np.nan_to_num(plan.t[tr], nan=-np.inf), kind="stable")]
        return np.sort(by_time[:-n_val]), np.sort(by_time[-n_val:])
    perm = rng.permutation(tr)
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
