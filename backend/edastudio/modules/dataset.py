"""Dataset module: import, column roles/encodings, preprocessing, data grid, groups, projects."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel

from ..core import appdata, colorby, io, project
from ..core.infer import sparkline
from ..core.outliers import OutlierRule, count_flagged, describe_rule
from ..core.demo import fermentation_demo
from ..core.errors import UserError
from ..core.jsonresp import to_jsonable
from ..core.prep import model_matrix
from ..core.registry import ModuleSpec
from ..core.session import STORE, DatasetConfig, Session, current, duplicate

router = APIRouter()


# ----------------------------------------------------------------------------- summary
def summary(s: Session, warnings: list[str] | None = None) -> dict[str, Any]:
    cols = []
    for c in s.df.columns:
        prof = s.profiles.get(c, {})
        cols.append({**prof, "name": c, "derived": c in s.derived, "config": s.config.columns[c].model_dump()})
    matrix: dict[str, Any] = {"ok": False}
    try:
        mv = model_matrix(s, min_vars=1)
        matrix = {
            "ok": True,
            "n_rows": int(mv.rows.size),
            "n_features": sum(r == "feature" for r in mv.roles),
            "n_onehot": sum(r == "onehot" for r in mv.roles),
            "n_targets": sum(r == "target" for r in mv.roles) + len(mv.y_vars),
            "warnings": mv.warnings,
        }
    except UserError as exc:
        matrix = {"ok": False, "error": exc.message, "hint": exc.hint}
    return {
        "id": s.id,
        "title": s.title,
        "name": s.name,
        "source": {**s.source, "project": STORE.path} if STORE.path else {k: v for k, v in s.source.items() if k != "project"},
        "import_options": s.import_options.model_dump(),
        "n_rows": int(s.n_rows),
        "n_cols": int(s.df.shape[1]),
        "n_active_rows": int(s.row_mask().sum()),
        "filter_effects": s.filter_effects(),
        "n_excluded": len(set(s.config.excluded_rows)),
        "n_outlier_rules": sum(1 for c in s.config.columns.values() if c.outliers is not None),
        "memory_mb": float(s.df.memory_usage(deep=False).sum() / 1e6),
        "version": s.version,
        "data_version": s.data_version,
        "notes": s.notes,
        "warnings": warnings or [],
        "columns": cols,
        "config": s.config.model_dump(exclude={"columns"}),
        "matrix": matrix,
        "selections": [x.to_json() for x in s.selections],
        "color_options": colorby.options(s),
    }


def _load_session(s: Session, path: str | None, kind: str, add: bool = False, title: str | None = None) -> dict[str, Any]:
    """New data starts a new project - or, with `add`, becomes another dataset of the open project."""
    if title and title.strip():
        s.title = title.strip()[:120]
    if add and STORE.has():
        STORE.add(s)
    else:
        STORE.set(s)
    if path:
        appdata.add_recent(path, kind, s.n_rows, s.df.shape[1])
    return {**summary(s), "workspace": STORE.listing()}


# ----------------------------------------------------------------------------- import
class PathReq(BaseModel):
    path: str


class LoadReq(BaseModel):
    path: str
    options: io.ImportOptions | None = None
    add: bool = False  # add to the open project instead of starting a new one
    title: str | None = None


@router.get("/state")
def state():
    if not STORE.has():
        return {"loaded": False, "recent": appdata.recent()}
    return {"loaded": True, "summary": summary(current()), "recent": appdata.recent(), "ui": current().ui, "workspace": STORE.listing()}


class UIReq(BaseModel):
    ui: dict[str, Any]


@router.put("/ui")
def put_ui(req: UIReq):
    """Remember the UI state of a dataset (chosen methods, page, page settings) for switching, reloads and project files."""
    s = current()
    s.ui = {**s.ui, **req.ui}
    return {"ok": True}


@router.get("/recent")
def recent():
    return appdata.recent()


@router.delete("/recent")
def forget_recent(path: str):
    appdata.remove_recent(path)
    return appdata.recent()


@router.post("/sniff")
def sniff(req: PathReq):
    info = io.sniff(req.path)
    opts = io.ImportOptions(**info["options"])
    info["preview"] = io.preview(req.path, opts)
    info["name"] = Path(req.path).name
    info["path"] = req.path
    return info


@router.post("/preview")
def preview(req: LoadReq):
    return io.preview(req.path, req.options or io.ImportOptions())


@router.post("/profile")
def profile(req: LoadReq):
    """Whole-file column facts for the import dialog (missing share, empty, constant)."""
    return io.profile(req.path, req.options or io.ImportOptions())


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "data.csv").name
    dest = appdata.upload_dir() / f"{uuid.uuid4().hex[:8]}_{name}"
    with open(dest, "wb") as fh:
        shutil.copyfileobj(file.file, fh, length=4 * 1024 * 1024)
    return {"path": str(dest), "name": name}


@router.post("/load")
def load(req: LoadReq):
    if req.path.lower().endswith(".edaproj"):
        return open_project(PathReq(path=req.path))
    opts = req.options or io.ImportOptions(**io.sniff(req.path)["options"])
    df, notes = io.read_table(req.path, opts)
    io.clear_cache()
    name = Path(req.path).name
    if "_" in name and appdata.is_upload(req.path):
        name = name.split("_", 1)[1]
    s = Session.create(df, name, {"path": req.path, "kind": io.file_kind(req.path)}, opts, notes)
    return _load_session(s, req.path, "file", add=req.add, title=req.title)


class DemoReq(BaseModel):
    add: bool = False


@router.post("/demo")
def demo(req: DemoReq | None = None):
    df = fermentation_demo()
    s = Session.create(df, "Fermentation demo", {"path": None, "kind": "demo"}, io.ImportOptions(), [
        "Synthetic data: 48 fermentation batches in 3 reactors. Titer and Purity are the quality targets.",
    ])
    for col, role in (("Batch", "id"), ("Titer", "target"), ("Purity", "target")):
        s.config.columns[col].role = role
    s.bump()
    return _load_session(s, None, "demo", add=bool(req and req.add))


@router.post("/close")
def close():
    STORE.set(None)
    return {"loaded": False, "recent": appdata.recent()}


# ----------------------------------------------------------------------------- config
@router.get("/summary")
def get_summary():
    return summary(current())


class ConfigReq(BaseModel):
    config: DatasetConfig


@router.put("/config")
def put_config(req: ConfigReq):
    s = current()
    warnings = s.update_config(req.config)
    return summary(s, warnings)


@router.get("/values")
def column_values(column: str, limit: int = 300):
    s = current()
    lab = s.labels(column)
    vc = lab.value_counts()
    return {"column": column, "levels": [[str(k), int(v)] for k, v in vc.head(limit).items()], "n_levels": int(len(vc))}


# ----------------------------------------------------------------------------- data grid
@router.get("/rows")
def rows(offset: int = 0, limit: int = 200, sort: str | None = None, desc: bool = False, search: str | None = None, active_only: bool = False):
    s = current()
    idx = s.active_rows() if active_only else np.arange(s.n_rows)
    df = s.df
    if search:
        needle = search.strip().lower()
        hit = np.zeros(len(df), dtype=bool)
        for c in df.columns:
            hit |= s.labels(c).str.lower().str.contains(needle, regex=False).to_numpy()
        idx = idx[hit[idx]]
    if sort and sort in df.columns:
        cc = s.config.columns[sort]
        if cc.kind in ("numeric", "datetime"):
            key = s.numeric(sort, cleaned=False)[idx]
            order = np.argsort(np.where(np.isnan(key), np.inf if not desc else -np.inf, key), kind="stable")
        else:
            key = s.labels(sort).to_numpy()[idx]
            order = np.argsort(key, kind="stable")
        if desc:
            order = order[::-1]
        idx = idx[order]
    total = int(idx.size)
    page = idx[offset: offset + limit]
    sub = df.iloc[page]
    mask = s.row_mask()
    out_rows = []
    for pos, r in zip(page, sub.itertuples(index=False, name=None)):
        out_rows.append({"i": int(pos), "active": bool(mask[pos]), "v": [io._cell(v) for v in r]})
    return {"total": total, "offset": offset, "columns": list(df.columns), "rows": out_rows}


# ----------------------------------------------------------------------------- health
@router.get("/health")
def health():
    """Automatic data-quality findings shown on the setup page."""
    s = current()
    findings: list[dict[str, Any]] = []
    rows = s.active_rows()  # the rows the analyses use (after row filters and exclusions)
    if rows.size == 0:
        return {"findings": [{"level": "warn", "title": "All rows are filtered out", "detail": "Relax the row filters below - no analysis can run."}]}
    df = s.df.iloc[rows] if rows.size < s.n_rows else s.df
    n = len(df)
    dup = int(df.duplicated().sum()) if n <= 2_000_000 else 0
    if dup:
        findings.append({"level": "warn", "title": f"{dup} duplicate row(s)", "detail": "Identical rows can bias statistics. Consider removing them before analysis."})
    miss_frac = df.isna().mean()
    miss_cols = [(c, float(miss_frac[c])) for c in df.columns if miss_frac[c] > 0]
    if miss_cols:
        miss_cols.sort(key=lambda t: -t[1])
        top = ", ".join(f"{c} ({f:.0%})" for c, f in miss_cols[:4])
        findings.append({"level": "info" if miss_cols[0][1] < 0.2 else "warn", "title": f"{len(miss_cols)} column(s) with missing values", "detail": f"Most affected: {top}."})
    const = [c for c in df.columns if s.profiles[c]["constant"]]
    if const:
        findings.append({"level": "info", "title": f"{len(const)} constant column(s)", "detail": f"{', '.join(const[:5])} - excluded automatically."})
    feats = [c for c in s.columns_with_role("feature", "target") if s.config.columns[c].kind == "numeric"]
    skewed = []
    for c in feats:
        v = s.numeric(c)[rows]
        v = v[np.isfinite(v)]
        if v.size > 10 and v.std() > 0:
            sk = float(pd.Series(v[:100000]).skew())
            if abs(sk) > 2:
                skewed.append((c, sk, bool(v.min() > 0)))
    if skewed:
        pos = [c for c, _, p in skewed if p]
        findings.append({
            "level": "info", "title": f"{len(skewed)} strongly skewed variable(s)",
            "detail": f"{', '.join(c for c, _, _ in skewed[:5])}." + (" A log transform may help (Transform column)." if pos else ""),
            "action": {"type": "log", "columns": pos} if pos else None,
        })
    extreme, structured = [], []
    rule5 = OutlierRule(method="mad", k=5)
    for c in feats:
        if s.config.columns[c].outliers is not None:
            continue
        v_raw = s.numeric(c, cleaned=False)[rows]
        n_fin = int(np.isfinite(v_raw).sum())
        n_out = count_flagged(v_raw, rule5)[0]
        if n_out and n_fin and n_out / n_fin > 0.05:
            structured.append(c)  # a whole second mode, not a few outliers
        elif n_out:
            extreme.append((c, n_out))
    if structured:
        findings.append({
            "level": "info",
            "title": f"{len(structured)} variable(s) look multi-modal",
            "detail": f"{', '.join(structured[:4])}{'…' if len(structured) > 4 else ''} have a large share of values far from the median - "
                      "typical for on/off or idle/running states. These are not outliers: consider a row filter for the operating state, "
                      "a Group column, or a log transform instead of removing values.",
        })
    if extreme:
        extreme.sort(key=lambda t: -t[1])
        findings.append({
            "level": "warn" if any(k > 0.001 * n for _, k in extreme) else "info",
            "title": f"{len(extreme)} variable(s) with extreme values",
            "detail": "More than 5 robust SD from the median: " + ", ".join(f"{c} ({n})" for c, n in extreme[:4]) + ".",
            "action": {"type": "outliers", "columns": [c for c, _ in extreme]},
        })
    if len(feats) >= 2:
        sub = np.column_stack([s.numeric(c)[rows] for c in feats[:150]])
        if sub.shape[0] > 50000:
            sub = sub[np.random.default_rng(0).choice(sub.shape[0], 50000, replace=False)]
        corr = pd.DataFrame(sub, columns=feats[:150]).corr().to_numpy()
        iu = np.triu_indices_from(corr, 1)
        vals = np.abs(corr[iu])
        hi = np.flatnonzero(vals > 0.95)
        if hi.size:
            pairs = [f"{feats[iu[0][k]]} ~ {feats[iu[1][k]]}" for k in hi[:4]]
            findings.append({"level": "info", "title": f"{hi.size} near-duplicate variable pair(s) (|r| > 0.95)", "detail": "; ".join(pairs) + "."})
    hi_card = [c for c in df.columns if s.config.columns[c].kind == "categorical" and s.profiles[c]["unique"] > 30 and s.config.columns[c].role == "group"]
    if hi_card:
        findings.append({"level": "info", "title": "High-cardinality groups", "detail": f"{', '.join(hi_card[:4])} have many levels - plots show the most frequent ones."})
    if not findings:
        findings.append({"level": "good", "title": "No data quality issues found", "detail": "No duplicates, gaps, constant or near-duplicate columns detected."})
    return {"findings": findings}


# ----------------------------------------------------------------------------- derived & groups
@router.delete("/derived")
def delete_derived(name: str):
    s = current()
    s.remove_derived(name)
    return summary(s)


class RenameReq(BaseModel):
    name: str


@router.get("/selections")
def list_selections():
    return [x.to_json() for x in current().selections]


@router.put("/selections/{sid}")
def rename_selection(sid: str, req: RenameReq):
    s = current()
    s.rename_selection(sid, req.name)
    return summary(s)


@router.delete("/selections/{sid}")
def delete_selection(sid: str):
    s = current()
    s.delete_selection(sid)
    return summary(s)


class RowsReq(BaseModel):
    rows: list[int]
    name: str | None = None


@router.post("/selections")
def create_selection(req: RowsReq):
    s = current()
    rows = np.asarray(req.rows, dtype=int)
    rows = rows[(rows >= 0) & (rows < s.n_rows)]
    if rows.size == 0:
        raise UserError("The selection is empty.")
    sel = s.add_selection(rows, req.name)
    return {"selection": sel.to_json(), "summary": summary(s)}


@router.get("/selections/{sid}/rows")
def selection_rows(sid: str, limit: int = 500):
    s = current()
    sel = s.get_selection(sid)
    rows = sel.rows[:limit]
    return {"rows": rows.tolist(), "labels": s.obs_labels(rows), "n": int(sel.rows.size)}


# ----------------------------------------------------------------------------- projects
class SaveReq(BaseModel):
    path: str
    ui: dict[str, Any] | None = None


@router.post("/project/save")
def save_project(req: SaveReq):
    """Save the whole project (all datasets). `ui` is the current UI state of the dataset of the request."""
    if not STORE.has():
        raise UserError("Nothing to save yet.")
    if req.ui is not None:
        s = current()
        s.ui = {**s.ui, **{k: v for k, v in req.ui.items() if k in ("enabled", "page", "pageState")}}
    sessions = list(STORE.sessions.values())
    path = project.save(sessions, req.path, STORE.name or sessions[0].title, STORE.active)
    STORE.path = path
    appdata.add_recent(path, "project", sum(x.n_rows for x in sessions), max(x.df.shape[1] for x in sessions), title=STORE.name, n_datasets=len(sessions))
    return {"path": path, "workspace": STORE.listing()}


@router.post("/project/open")
def open_project(req: PathReq):
    res = project.load(req.path)
    STORE.set(None)
    for s in res["sessions"]:
        STORE.add(s, activate=False)
    STORE.active = res["active"]
    STORE.name = res["name"]
    STORE.path = req.path
    sessions = res["sessions"]
    appdata.add_recent(req.path, "project", sum(x.n_rows for x in sessions), max(x.df.shape[1] for x in sessions), title=STORE.name, n_datasets=len(sessions))
    s = STORE.sessions[STORE.active]
    return {**summary(s), "workspace": STORE.listing(), "ui": s.ui}


# ----------------------------------------------------------------------------- datasets of the project
@router.get("/workspace")
def workspace():
    return {"loaded": STORE.has(), **STORE.listing()}


class WorkspaceReq(BaseModel):
    name: str


@router.put("/workspace")
def rename_workspace(req: WorkspaceReq):
    STORE.name = req.name.strip()[:120]
    return STORE.listing()


class ActivateReq(BaseModel):
    id: str


@router.post("/workspace/activate")
def activate(req: ActivateReq):
    s = STORE.activate(req.id)
    return {**summary(s), "workspace": STORE.listing(), "ui": s.ui}


class TitleReq(BaseModel):
    title: str


@router.put("/workspace/datasets/{did}")
def rename_dataset(did: str, req: TitleReq):
    title = req.title.strip()[:120]
    if not title:
        raise UserError("A dataset needs a name.")
    if any(x.title == title and x.id != did for x in STORE.sessions.values()):
        raise UserError(f"There is already a dataset called “{title}”.", "Pick a different name.")
    STORE.by_id(did).title = title
    return STORE.listing()


class DuplicateReq(BaseModel):
    title: str | None = None


@router.post("/workspace/datasets/{did}/duplicate")
def duplicate_dataset(did: str, req: DuplicateReq | None = None):
    src = STORE.by_id(did)
    d = duplicate(src, (req.title or "").strip() or None if req else None)
    STORE.add(d, activate=False)
    STORE.move(d.id, list(STORE.sessions).index(src.id) + 1)
    return {**STORE.listing(), "new_id": d.id}


@router.delete("/workspace/datasets/{did}")
def remove_dataset(did: str):
    STORE.remove(did)
    return {"loaded": STORE.has(), **STORE.listing()}


class MoveReq(BaseModel):
    id: str
    index: int


@router.post("/workspace/move")
def move_dataset(req: MoveReq):
    STORE.move(req.id, req.index)
    return STORE.listing()


@router.post("/export")
def export_data(req: SaveReq):
    """Export the processed dataset to CSV: the active rows (row filters and exclusions applied), outlier rules
    applied (removed values left empty, clipped values clipped), values on their original scale, incl. app-created columns."""
    s = current()
    rows = s.active_rows()
    p = Path(req.path)
    if p.suffix.lower() not in (".csv", ".txt"):
        p = p.with_suffix(".csv")
    out = s.df.iloc[rows].copy()
    treated = [c for c, cc in s.config.columns.items() if cc.outliers is not None and cc.kind == "numeric" and c in out.columns]
    for c in treated:
        out[c] = s.numeric(c)[rows]
    try:
        out.to_csv(p, index=False)
    except OSError as exc:
        raise UserError(f"Could not write file: {exc}") from exc
    return {"path": str(p), "rows": int(rows.size), "n_outlier_rules": len(treated)}


def _jsonable_levels(values) -> list:
    return [to_jsonable(v) for v in values]


# ----------------------------------------------------------------------------- outliers
class OutlierPreviewReq(BaseModel):
    column: str
    rule: OutlierRule


@router.post("/outliers/preview")
def outlier_preview(req: OutlierPreviewReq):
    """Live preview of a rule on one variable: limits, flagged count, histogram."""
    s = current()
    if s.col(req.column).kind != "numeric":
        raise UserError(f"'{req.column}' is not numeric.")
    rows = s.active_rows()
    v = s.numeric(req.column, cleaned=False)[rows]
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        raise UserError(f"'{req.column}' has no values in the active rows.")
    n_out, lo, hi = count_flagged(v, req.rule)
    lo_r, hi_r = float(fin.min()), float(fin.max())
    if hi_r == lo_r:
        lo_r, hi_r = lo_r - 0.5, hi_r + 0.5
    edges = np.linspace(lo_r, hi_r, 61)
    counts, _ = np.histogram(fin, bins=edges)
    with np.errstate(invalid="ignore"):
        flagged = fin[(fin < lo) | (fin > hi)]
    flagged_counts, _ = np.histogram(flagged, bins=edges)
    idx_all = rows[np.isfinite(v)]
    order = np.argsort(np.abs(fin - np.median(fin)))[::-1]
    extremes = []
    for i in order[: min(6, n_out)]:
        row = int(idx_all[i])
        extremes.append({"row": row, "value": float(fin[i]), "label": s.obs_labels(np.array([row]))[0]})
    return {
        "column": req.column, "n": int(fin.size), "n_flagged": n_out, "share": n_out / fin.size,
        "lo": lo if np.isfinite(lo) else None, "hi": hi if np.isfinite(hi) else None,
        "edges": edges.tolist(), "counts": counts.tolist(), "flagged_counts": flagged_counts.tolist(),
        "median": float(np.median(fin)), "min": float(fin.min()), "max": float(fin.max()),
        "extremes": extremes, "description": describe_rule(req.rule),
    }


@router.get("/outliers/scan")
def outlier_scan(method: str = "mad", k: float = 3.5):
    """How many values each numeric variable would lose under a rule (default: robust z > 3.5)."""
    s = current()
    rule = OutlierRule(method=method if method in ("mad", "iqr") else "mad", k=k)
    rows = s.active_rows()
    out = []
    for c in s.df.columns:
        cc = s.config.columns[c]
        if cc.kind != "numeric" or cc.role in ("id", "excluded", "time"):
            continue
        v = s.numeric(c, cleaned=False)[rows]
        fin = v[np.isfinite(v)]
        if fin.size < 3:
            continue
        n_out, lo, hi = count_flagged(v, rule)
        share = n_out / fin.size
        status = "ok" if n_out == 0 else "suggested" if share <= 0.02 else "check" if share <= 0.05 else "structured"
        out.append({
            "name": c, "role": cc.role, "n": int(fin.size), "n_flagged": n_out, "share": share, "status": status,
            "lo": lo if np.isfinite(lo) else None, "hi": hi if np.isfinite(hi) else None,
            "min": float(fin.min()), "max": float(fin.max()), "spark": sparkline(fin),
            "rule": cc.outliers.model_dump() if cc.outliers else None,
            "rule_text": describe_rule(cc.outliers) if cc.outliers else None,
        })
    rank = {"suggested": 0, "check": 1, "structured": 2, "ok": 3}
    out.sort(key=lambda d: (d["rule"] is None, rank[d["status"]], -d["share"]))
    return {"method": rule.method, "k": rule.k, "variables": out}


class ExcludeReq(BaseModel):
    rows: list[int] | None = None
    selection: str | None = None
    pca: Literal["t2", "dmodx", "either"] | None = None
    alpha: float = 0.99


@router.post("/rows/exclude")
def exclude_rows(req: ExcludeReq):
    """Remove whole observations from every analysis (reversible)."""
    s = current()
    rows = np.empty(0, dtype=int)
    what = ""
    if req.rows:
        rows = np.asarray(req.rows, dtype=int)
        what = "selected observations"
    elif req.selection:
        sel = s.get_selection(req.selection)
        rows = sel.rows
        what = f"group '{sel.name}'"
    elif req.pca:
        from ..core.mv import dmodx_limit, get_embedding, t2_limit

        model = get_embedding(s, "pca").extra["model"]
        n, m = model.mv.X.shape
        A = model.n_comp
        over_t2 = model.t2 > t2_limit(n, A, req.alpha)
        over_d = model.dmodx > dmodx_limit(n, m, A, req.alpha)
        flag = {"t2": over_t2, "dmodx": over_d, "either": over_t2 | over_d}[req.pca]
        rows = model.mv.rows[flag]
        label = "T\u00b2 or DModX" if req.pca == "either" else ("T\u00b2" if req.pca == "t2" else "DModX")
        what = f"PCA outliers, {label} beyond the {req.alpha:.0%} limit"
    rows = rows[(rows >= 0) & (rows < s.n_rows)]
    if rows.size == 0:
        raise UserError("Nothing to exclude.")
    before = set(s.config.excluded_rows)
    new_rows = sorted(before | {int(r) for r in rows})
    s.update_config(s.config.model_copy(update={"excluded_rows": new_rows}))
    added = sorted(set(new_rows) - before)
    out = summary(s)
    out["message"] = f"{len(added):,} observation(s) excluded ({what})." if added else "Those observations were already excluded."
    out["added_rows"] = added
    return out


class IncludeReq(BaseModel):
    rows: list[int]


@router.post("/rows/include")
def include_rows(req: IncludeReq):
    """Undo: put specific excluded observations back."""
    s = current()
    back = set(req.rows)
    remaining = [r for r in s.config.excluded_rows if r not in back]
    n = len(s.config.excluded_rows) - len(remaining)
    s.update_config(s.config.model_copy(update={"excluded_rows": remaining}))
    out = summary(s)
    out["message"] = f"{n:,} observation(s) restored."
    return out


@router.post("/rows/restore")
def restore_rows():
    s = current()
    n = len(set(s.config.excluded_rows))
    s.update_config(s.config.model_copy(update={"excluded_rows": []}))
    out = summary(s)
    out["message"] = f"{n:,} excluded observation(s) restored."
    return out


MODULE = ModuleSpec(id="dataset", title="Dataset", router=router, order=10, description="Import data and define roles, encodings and preprocessing.")
