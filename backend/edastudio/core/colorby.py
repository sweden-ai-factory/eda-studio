"""'Color by' encodings shared by all scatter-type plots.

``encode(session, spec, rows)`` turns any column (ID, group, categorical,
numeric variable, target, time, derived cluster / lasso column) or a special
token into per-point values the frontend can color with.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .errors import UserError
from .jsonresp import finite_list
from .session import SELECTION_COLUMN, Session

MAX_CATEGORIES = 8  # validated categorical palette size; the rest fold into "Other"
ROW_ORDER = "__row__"


def options(session: Session) -> list[dict[str, Any]]:
    """All columns usable for coloring, grouped for the UI."""
    out: list[dict[str, Any]] = [{"value": ROW_ORDER, "label": "Row order", "group": "General", "type": "numeric"}]
    order = {"derived": 0, "group": 1, "id": 2, "target": 3, "time": 4, "feature": 5, "excluded": 6}
    items = []
    for c in session.df.columns:
        cc = session.config.columns[c]
        grp = "App-created" if c in session.derived else {
            "group": "Groups", "id": "Identifiers", "target": "Targets", "time": "Time", "feature": "Variables", "excluded": "Excluded columns",
        }[cc.role]
        typ = "numeric" if cc.kind in ("numeric", "datetime") and c not in session.derived else "categorical"
        rank = order["derived"] if c in session.derived else order[cc.role]
        items.append((rank, {"value": c, "label": c, "group": grp, "type": typ, "kind": cc.kind}))
    items.sort(key=lambda t: t[0])
    return out + [i for _, i in items]


def encode(session: Session, column: str | None, rows: np.ndarray, as_category: bool = False) -> dict[str, Any] | None:
    if not column:
        return None
    if column == ROW_ORDER:
        return {"type": "numeric", "name": "Row order", "values": (rows + 1).tolist(), "min": 1, "max": int(session.n_rows)}
    if column not in session.df.columns:
        raise UserError(f"Unknown color column '{column}'.")
    cc = session.config.columns[column]
    numeric = cc.kind in ("numeric", "datetime") and column not in session.derived and not as_category
    if numeric:
        v = session.numeric(column, transformed=False)[rows]
        fin = v[np.isfinite(v)]
        if fin.size and np.unique(fin[:5000]).size <= 12 and cc.role in ("group", "id"):
            numeric = False
        else:
            out = {
                "type": "numeric", "name": column, "values": finite_list(v, 6),
                "min": float(fin.min()) if fin.size else 0.0, "max": float(fin.max()) if fin.size else 1.0,
                "datetime": cc.kind == "datetime",
            }
            return out
    lab = session.labels(column, max_levels=MAX_CATEGORIES)
    vals = lab.to_numpy()[rows]
    levels = session.level_order(lab.iloc[rows] if rows.size < len(lab) else lab)
    counts = {lv: int(np.sum(vals == lv)) for lv in levels}
    levels = [lv for lv in levels if counts.get(lv, 0) > 0]
    res: dict[str, Any] = {"type": "categorical", "name": column, "values": vals.tolist(), "levels": levels, "counts": counts}
    if column == SELECTION_COLUMN:
        res["colors"] = {**session.selection_colors(), "Unassigned": "#6b7078"}
    folded = session.df[column].nunique(dropna=False) > MAX_CATEGORIES
    if folded:
        res["note"] = f"'{column}' has many levels - the {MAX_CATEGORIES - 1} most frequent are shown, the rest as 'Other'."
    return res
