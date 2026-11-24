"""The in-memory dataset + configuration shared by every module.

Design
------
``Session`` owns the raw data frame, the per-column configuration (kind, role,
one-hot, transform), row filters, derived columns (clusters, lasso selections)
and a small cache.  Every change of the configuration bumps ``version`` which
invalidates cached, derived matrices.  Modules never touch ``df`` directly for
modelling - they call :mod:`edastudio.core.prep` which builds analysis-ready
matrices from the session.
"""

from __future__ import annotations

import contextvars
import copy
import itertools
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .errors import UserError
from .infer import column_profile, suggest_role
from .io import ImportOptions
from .outliers import OutlierRule
from .outliers import apply as apply_outlier_rule

Kind = Literal["numeric", "categorical", "datetime", "text"]
Role = Literal["feature", "target", "id", "group", "time", "excluded"]
Transform = Literal["none", "log10", "ln", "log1p", "sqrt", "inverse"]

# Versions are unique across all datasets of the app run, so caches keyed by a version can never mix datasets.
_VERSIONS = itertools.count(1)


def next_version() -> int:
    return next(_VERSIONS)


class ColumnConfig(BaseModel):
    kind: Kind
    role: Role
    onehot: bool = False
    transform: Transform = "none"
    outliers: OutlierRule | None = None  # univariate outlier treatment (numeric columns)


class FilterRule(BaseModel):
    """Keep (or remove) the rows where `column op value` holds.

    A missing value never satisfies a numeric comparison, so 'keep' drops rows where the column
    is missing and 'remove' keeps them (the 'missing' operator targets them explicitly).
    """
    column: str
    op: Literal["==", "!=", ">", ">=", "<", "<=", "in", "not in", "missing", "not missing"]
    value: Any = None
    enabled: bool = True
    mode: Literal["keep", "remove"] = "keep"


class DatasetConfig(BaseModel):
    columns: dict[str, ColumnConfig] = Field(default_factory=dict)
    missing: Literal["median", "mean", "drop_rows"] = "median"
    max_missing_col: float = 0.5
    scaling: Literal["uv", "pareto", "center", "none"] = "uv"
    include_targets: bool = False
    onehot_drop_first: bool = False
    filters: list[FilterRule] = Field(default_factory=list)
    excluded_rows: list[int] = Field(default_factory=list)  # observations removed by hand (e.g. PCA outliers)


@dataclass
class Selection:
    id: str
    name: str
    color: str
    rows: np.ndarray  # positional row indices into session.df
    source: str = "lasso"

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "color": self.color, "n": int(self.rows.size), "source": self.source}


SELECTION_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
SELECTION_COLUMN = "Lasso groups"


@dataclass
class Session:
    df: pd.DataFrame
    name: str
    source: dict[str, Any]
    import_options: ImportOptions
    notes: list[str] = field(default_factory=list)
    profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    config: DatasetConfig = field(default_factory=DatasetConfig)
    derived: list[str] = field(default_factory=list)  # names of app-created columns
    selections: list[Selection] = field(default_factory=list)
    version: int = 0        # bumps when anything affecting models changes
    data_version: int = 0   # bumps on any change visible in the UI (incl. derived columns)
    cache: dict[Any, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)  # last model results per module
    ui: dict[str, Any] = field(default_factory=dict)  # UI state (chosen methods, project name, ...)
    lock: threading.RLock = field(default_factory=threading.RLock)
    _sel_counter: int = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    title: str = ""  # user-facing dataset name inside a project (defaults to the file name)

    def __post_init__(self) -> None:
        if not self.title:
            self.title = default_title(self.name)

    # ------------------------------------------------------------------ setup
    @classmethod
    def create(cls, df: pd.DataFrame, name: str, source: dict[str, Any], options: ImportOptions, notes: list[str]) -> "Session":
        s = cls(df=df, name=name, source=source, import_options=options, notes=list(notes))
        s.profiles = {c: column_profile(df[c]) for c in df.columns}
        cols = {}
        for c in df.columns:
            p = s.profiles[c]
            cols[c] = ColumnConfig(kind=p["detected"], role=suggest_role(p))
        s.config = DatasetConfig(columns=cols)
        # a missing-heavy dataset is better served by imputation than by dropping rows
        return s

    def bump(self) -> None:
        with self.lock:
            self.version = next_version()
            self.data_version = next_version()
            self.cache.clear()

    def _touch_column(self, name: str) -> None:
        """Invalidate cached values of one column without invalidating fitted models."""
        with self.lock:
            self.data_version = next_version()
            for k in [k for k in self.cache if isinstance(k, tuple) and len(k) > 1 and k[1] == name]:
                self.cache.pop(k, None)

    def _affects_models(self, name: str) -> bool:
        cc = self.config.columns.get(name)
        if cc is None:
            return False
        if cc.role in ("feature", "target") or cc.onehot:
            return True
        return any(f.column == name for f in self.config.filters)

    @property
    def n_rows(self) -> int:
        return len(self.df)

    def column_names(self) -> list[str]:
        return list(self.df.columns)

    def col(self, name: str) -> ColumnConfig:
        try:
            return self.config.columns[name]
        except KeyError as exc:
            raise UserError(f"Unknown column '{name}'.") from exc

    def columns_with_role(self, *roles: str) -> list[str]:
        return [c for c in self.df.columns if self.config.columns[c].role in roles]

    # ------------------------------------------------------------------ config
    def update_config(self, new: DatasetConfig) -> list[str]:
        """Validate and apply a new config; returns warnings."""
        warnings: list[str] = []
        cols: dict[str, ColumnConfig] = {}
        for c in self.df.columns:
            cc = new.columns.get(c) or self.config.columns[c]
            if cc.onehot and cc.kind not in ("categorical", "text"):
                cc = cc.model_copy(update={"onehot": False})
            if cc.outliers is not None and cc.kind != "numeric":
                cc = cc.model_copy(update={"outliers": None})
            if cc.onehot:
                nun = int(self.df[c].nunique(dropna=True))
                if nun > 60:
                    warnings.append(f"'{c}' has {nun} levels; one-hot encoding uses the 60 most frequent (others -> 'Other').")
            if cc.kind == "numeric" and cc.transform in ("log10", "ln", "sqrt", "inverse"):
                v = self.numeric(c)
                bad = int(np.sum(v <= 0)) if cc.transform != "sqrt" else int(np.sum(v < 0))
                if bad:
                    warnings.append(f"'{c}': {bad} value(s) invalid for {cc.transform} transform become missing.")
            cols[c] = cc
        for f in new.filters:
            if f.column not in self.df.columns:
                raise UserError(f"Filter refers to unknown column '{f.column}'.")
        with self.lock:
            self.config = new.model_copy(update={"columns": cols})
            self.bump()
        return warnings

    # ------------------------------------------------------------------ typed access
    def numeric(self, name: str, transformed: bool = False, cleaned: bool = True) -> np.ndarray:
        """Column as float array (NaN for missing / non numeric).

        cleaned: apply the column's outlier rule (on the original scale, before any transform).
        """
        key = ("num", name, transformed, cleaned, self.version)
        if key in self.cache:
            return self.cache[key]
        s = self.df[name]
        if pd.api.types.is_datetime64_any_dtype(s):
            vals = s.to_numpy(dtype="datetime64[ns]")
            v = vals.astype("int64").astype(float) / 1e9
            v[np.isnat(vals)] = np.nan
        elif pd.api.types.is_bool_dtype(s):
            v = s.astype(float).to_numpy(copy=True)
        else:
            v = pd.to_numeric(s, errors="coerce").astype(float).to_numpy(copy=True)
        rule = self.config.columns[name].outliers if name in self.config.columns else None
        if cleaned and rule is not None and self.config.columns[name].kind == "numeric":
            # limits are estimated on the rows in the analysis (after row filters and exclusions)
            v = apply_outlier_rule(v, rule, ref=v[self.row_mask()])[0]
        if transformed:
            t = self.config.columns[name].transform
            with np.errstate(all="ignore"):
                if t == "log10":
                    v = np.where(v > 0, np.log10(v), np.nan)
                elif t == "ln":
                    v = np.where(v > 0, np.log(v), np.nan)
                elif t == "log1p":
                    v = np.where(v > -1, np.log1p(v), np.nan)
                elif t == "sqrt":
                    v = np.where(v >= 0, np.sqrt(v), np.nan)
                elif t == "inverse":
                    v = np.where(v != 0, 1.0 / v, np.nan)
        v = np.array(v, dtype=float, copy=True)
        v.flags.writeable = False  # cached & shared: callers must copy before modifying
        self.cache[key] = v
        return v

    def labels(self, name: str, max_levels: int | None = None, other: str = "Other") -> pd.Series:
        """Column as string categories ('(missing)' for NA), optionally folding rare levels."""
        key = ("lab", name, max_levels, self.version)
        if key in self.cache:
            return self.cache[key]
        s = self.df[name]
        if pd.api.types.is_datetime64_any_dtype(s):
            out = s.dt.strftime("%Y-%m-%d %H:%M:%S").str.replace(" 00:00:00", "", regex=False)
        elif pd.api.types.is_float_dtype(s):
            v = s.to_numpy()
            fin = v[np.isfinite(v)]
            if fin.size and np.all(np.mod(fin, 1) == 0):
                out = s.astype("Int64").astype("string")
            else:
                out = s.map(lambda x: f"{x:.6g}" if pd.notna(x) else None).astype("string")
        else:
            out = s.astype("string")
        out = out.fillna("(missing)").astype(str)
        if max_levels is not None:
            vc = out.value_counts()
            if len(vc) > max_levels:
                keep = set(vc.index[: max_levels - 1])
                out = out.where(out.isin(keep), other)
        self.cache[key] = out
        return out

    def level_order(self, labels: pd.Series) -> list[str]:
        """Natural ordering of category levels (numeric-aware, 'Other'/'(missing)' last)."""
        levels = list(pd.unique(labels))
        tail = [x for x in ("Other", "(missing)", "Unassigned") if x in levels]
        body = [x for x in levels if x not in tail]
        try:
            body.sort(key=lambda x: (0, float(x)))
        except ValueError:
            body.sort(key=lambda x: str(x).lower())
        return body + tail

    # ------------------------------------------------------------------ rows
    def row_mask(self) -> np.ndarray:
        key = ("mask", self.version)
        if key in self.cache:
            return self.cache[key]
        mask = np.ones(len(self.df), dtype=bool)
        ex = np.asarray(self.config.excluded_rows, dtype=int)
        ex = ex[(ex >= 0) & (ex < len(mask))]
        mask[ex] = False
        for f in self.config.filters:
            if not f.enabled or f.column not in self.df.columns:
                continue
            mask &= self._apply_filter(f)
        self.cache[key] = mask
        return mask

    def _apply_filter(self, f: FilterRule) -> np.ndarray:
        """Rows kept by one filter."""
        hit = self._filter_condition(f)
        return hit if f.mode == "keep" else ~hit

    @staticmethod
    def describe_filter(f: FilterRule) -> str:
        """'Keep rows where x < 0.06' - the rule in words."""
        if f.op in ("missing", "not missing"):
            cond = f"`{f.column}` is {'missing' if f.op == 'missing' else 'not missing'}"
        elif f.op in ("in", "not in"):
            vals = f.value if isinstance(f.value, list) else [f.value]
            cond = f"`{f.column}` {'is one of' if f.op == 'in' else 'is none of'} {', '.join(str(v) for v in vals)}"
        else:
            cond = f"`{f.column}` {f.op} {f.value}"
        return f"{'Keep' if f.mode == 'keep' else 'Remove'} rows where {cond}"

    def filter_effects(self) -> list[dict[str, Any]]:
        """Per filter: rows it removes on its own, and how many of those only because the value is missing."""
        key = ("filter_effects", self.version)
        if key in self.cache:
            return self.cache[key]
        out: list[dict[str, Any]] = []
        for f in self.config.filters:
            if f.column not in self.df.columns:
                out.append({"n_removed": 0, "n_missing": 0, "error": "unknown column"})
                continue
            try:
                removed = ~self._apply_filter(f)
            except UserError as exc:
                out.append({"n_removed": 0, "n_missing": 0, "error": exc.message})
                continue
            missing = self.df[f.column].isna().to_numpy()
            out.append({"n_removed": int(removed.sum()), "n_missing": int((removed & missing).sum()) if f.op not in ("missing", "not missing") else 0})
        self.cache[key] = out
        return out

    def _filter_condition(self, f: FilterRule) -> np.ndarray:
        """Rows where `column op value` holds (numeric comparisons never hold for a missing value)."""
        s = self.df[f.column]
        if f.op == "missing":
            return s.isna().to_numpy()
        if f.op == "not missing":
            return s.notna().to_numpy()
        cc = self.config.columns[f.column]
        if f.op in ("in", "not in"):
            vals = f.value if isinstance(f.value, list) else [f.value]
            lab = self.labels(f.column)
            m = lab.isin([str(v) for v in vals]).to_numpy()
            return m if f.op == "in" else ~m
        if cc.kind in ("numeric",) or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            v = self.numeric(f.column, cleaned=False)  # filters act on the recorded values
            try:
                if pd.api.types.is_datetime64_any_dtype(s):
                    ref = pd.Timestamp(f.value).value / 1e9
                else:
                    ref = float(f.value)
            except (TypeError, ValueError) as exc:
                raise UserError(f"Filter on '{f.column}' needs a numeric value.") from exc
            with np.errstate(invalid="ignore"):
                hit = {"==": v == ref, "!=": v != ref, ">": v > ref, ">=": v >= ref, "<": v < ref, "<=": v <= ref}[f.op]
            return hit & ~np.isnan(v)
        lab = self.labels(f.column).to_numpy()
        if f.op == "==":
            return lab == str(f.value)
        if f.op == "!=":
            return lab != str(f.value)
        raise UserError(f"Operator '{f.op}' is not valid for the text column '{f.column}'.")

    def active_rows(self) -> np.ndarray:
        return np.flatnonzero(self.row_mask())

    def obs_labels(self, rows: np.ndarray) -> list[str]:
        """Readable observation names (ID columns joined) for hover texts."""
        ids = self.columns_with_role("id")
        if not ids:
            return [f"Row {i + 1}" for i in rows]
        parts = [self.labels(c).to_numpy()[rows] for c in ids[:3]]
        out = parts[0].tolist() if len(parts) == 1 else [" · ".join(t) for t in zip(*parts)]
        key = ("ids_unique", tuple(ids[:3]), self.version)
        if key not in self.cache:
            combo = self.labels(ids[0]) if len(ids) == 1 else pd.Series([" · ".join(t) for t in zip(*[self.labels(c) for c in ids[:3]])])
            self.cache[key] = bool(combo.is_unique)
        if not self.cache[key]:  # repeated IDs (e.g. batch) -> add the row number
            out = [f"{lab} · row {i + 1}" for lab, i in zip(out, rows)]
        return out

    # ------------------------------------------------------------------ derived columns
    def add_derived(self, name: str, values: pd.Series | np.ndarray, role: Role = "group") -> str:
        with self.lock:
            base, k = name, 2
            while name in self.df.columns and name not in self.derived:
                name = f"{base} ({k})"
                k += 1
            existed = name in self.derived
            affects = existed and self._affects_models(name)
            self.df[name] = pd.Series(values, index=self.df.index).astype(object)
            if not existed:
                self.derived.append(name)
                self.config.columns[name] = ColumnConfig(kind="categorical", role=role)
            self.profiles[name] = column_profile(self.df[name])
            if affects:
                self.bump()
            else:
                self._touch_column(name)
        return name

    def remove_derived(self, name: str) -> None:
        with self.lock:
            if name not in self.derived:
                raise UserError(f"'{name}' is not an app-created column.")
            affects = self._affects_models(name)
            self.df = self.df.drop(columns=[name])
            self.derived.remove(name)
            self.profiles.pop(name, None)
            self.config.columns.pop(name, None)
            self.config.filters = [f for f in self.config.filters if f.column != name]
            if affects:
                self.bump()
            else:
                self._touch_column(name)

    # ------------------------------------------------------------------ selections
    def add_selection(self, rows: np.ndarray, name: str | None = None, source: str = "lasso") -> Selection:
        with self.lock:
            self._sel_counter += 1
            used = {s.color for s in self.selections}
            color = next((c for c in SELECTION_COLORS if c not in used), SELECTION_COLORS[self._sel_counter % len(SELECTION_COLORS)])
            sel = Selection(
                id=f"g{self._sel_counter}", name=name or f"Group {self._sel_counter}", color=color,
                rows=np.unique(np.asarray(rows, dtype=int)), source=source,
            )
            self.selections.append(sel)
            self._sync_selection_column()
        return sel

    def get_selection(self, sid: str) -> Selection:
        for s in self.selections:
            if s.id == sid:
                return s
        raise UserError("That group no longer exists.")

    def rename_selection(self, sid: str, name: str) -> None:
        with self.lock:
            self.get_selection(sid).name = name.strip() or self.get_selection(sid).name
            self._sync_selection_column()

    def delete_selection(self, sid: str) -> None:
        with self.lock:
            self.selections = [s for s in self.selections if s.id != sid]
            self._sync_selection_column()

    def _sync_selection_column(self) -> None:
        if not self.selections:
            if SELECTION_COLUMN in self.derived:
                self.remove_derived(SELECTION_COLUMN)
            return
        vals = np.full(len(self.df), "Unassigned", dtype=object)
        for s in self.selections:
            vals[s.rows] = s.name
        self.add_derived(SELECTION_COLUMN, vals)

    def selection_colors(self) -> dict[str, str]:
        return {s.name: s.color for s in self.selections}


def default_title(name: str) -> str:
    base = name.rsplit(".", 1)[0] if "." in name[-6:] else name
    return base.replace("_", " ").strip() or name


def duplicate(s: Session, title: str | None = None) -> Session:
    """Independent copy of a dataset (same data, own settings, groups and results)."""
    with s.lock:
        d = Session(
            df=s.df.copy(deep=False),  # copy-on-write: columns added to the copy never touch the original
            name=s.name, source={k: v for k, v in s.source.items() if k != "project"}, import_options=s.import_options.model_copy(deep=True),
            notes=list(s.notes), profiles=dict(s.profiles), config=s.config.model_copy(deep=True), derived=list(s.derived),
            selections=[Selection(id=x.id, name=x.name, color=x.color, rows=x.rows.copy(), source=x.source) for x in s.selections],
            ui=copy.deepcopy({k: v for k, v in s.ui.items() if k in ("enabled", "pageState")}),
            title=title or f"{s.title} (copy)",
        )
        d._sel_counter = s._sel_counter
    d.bump()
    return d


# the dataset a request works on (set from the X-EDA-Dataset header by the server middleware)
REQUEST_DATASET: contextvars.ContextVar[str | None] = contextvars.ContextVar("eda_dataset", default=None)


class SessionStore:
    """The open project: one or more datasets ("sub-projects"), each with its own settings and results.

    ``current()`` is the dataset of the request (header) or else the active one, so a request that was sent
    for dataset A always runs on A even when the user switched to B meanwhile.
    """

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.active: str | None = None
        self.name: str = ""
        self.path: str | None = None
        self.lock = threading.RLock()

    # ---------------------------------------------------------------- whole project
    def set(self, s: Session | None) -> None:
        """Start a new project with a single dataset (or close the project with None)."""
        with self.lock:
            self.sessions = {}
            self.active = None
            self.path = None
            self.name = ""
            if s is not None:
                self.add(s)
                self.name = s.title

    def has(self) -> bool:
        return bool(self.sessions)

    # ---------------------------------------------------------------- datasets
    def add(self, s: Session, activate: bool = True) -> Session:
        with self.lock:
            titles = {x.title for x in self.sessions.values()}
            base, n = s.title, 2
            while s.title in titles:
                s.title = f"{base} ({n})"
                n += 1
            self.sessions[s.id] = s
            if activate or self.active is None:
                self.active = s.id
        return s

    def by_id(self, did: str) -> Session:
        s = self.sessions.get(did)
        if s is None:
            raise UserError("This dataset is no longer part of the project.", "Pick another dataset in the sidebar.", status=409)
        return s

    def activate(self, did: str) -> Session:
        with self.lock:
            s = self.by_id(did)
            self.active = did
            return s

    def remove(self, did: str) -> None:
        with self.lock:
            self.by_id(did)
            ids = list(self.sessions)
            idx = ids.index(did)
            del self.sessions[did]
            if self.active == did:
                rest = list(self.sessions)
                self.active = rest[min(idx, len(rest) - 1)] if rest else None

    def move(self, did: str, index: int) -> None:
        with self.lock:
            s = self.by_id(did)
            items = [x for x in self.sessions.values() if x.id != did]
            items.insert(max(0, min(index, len(items))), s)
            self.sessions = {x.id: x for x in items}

    def get(self) -> Session:
        did = REQUEST_DATASET.get()
        if did:
            return self.by_id(did)
        if self.active is None or self.active not in self.sessions:
            raise UserError("No dataset loaded yet.", "Open a CSV/Excel file or try the demo dataset.", status=409)
        return self.sessions[self.active]

    def listing(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "active": self.active,
            "datasets": [
                {
                    "id": s.id, "title": s.title, "name": s.name, "kind": s.source.get("kind"),
                    "n_rows": int(s.n_rows), "n_active_rows": int(s.row_mask().sum()), "n_cols": int(s.df.shape[1]),
                    "n_features": sum(c.role == "feature" for c in s.config.columns.values()),
                    "n_targets": sum(c.role == "target" for c in s.config.columns.values()),
                    "n_groups": len(s.selections),
                    "n_excluded": len(set(s.config.excluded_rows)),
                    "n_outlier_rules": sum(1 for c in s.config.columns.values() if c.outliers is not None),
                }
                for s in self.sessions.values()
            ],
        }


STORE = SessionStore()


def current() -> Session:
    return STORE.get()
