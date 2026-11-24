"""Univariate & bivariate exploration: statistics, distributions, time series, correlations."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from scipy import stats as sps
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from ..core import colorby
from ..core.errors import UserError, require
from ..core.infer import sparkline
from ..core.jsonresp import finite_list
from ..core.registry import ModuleSpec
from ..core.sampling import minmax_decimate, random_subset
from ..core.session import Session, current
from ..core.stats import box_stats, describe, kde_curve, safe_range

router = APIRouter()

MAX_OVERLAY_GROUPS = 8
MAX_VIOLIN_GROUPS = 30


# ----------------------------------------------------------------------------- helpers
def _values(s: Session, column: str, transformed: bool = False) -> np.ndarray:
    cc = s.col(column)
    require(cc.kind in ("numeric", "datetime") or pd.api.types.is_numeric_dtype(s.df[column]),
            f"'{column}' is not numeric.", "Pick a numeric variable, or change its type in Dataset setup.")
    return s.numeric(column, transformed=transformed)


def _groups(s: Session, by: str | None, rows: np.ndarray, max_groups: int) -> list[tuple[str, np.ndarray]]:
    """[(level, row positions)] for stratification; rare levels folded into 'Other'."""
    if not by:
        return [("All", rows)]
    lab = s.labels(by, max_levels=max_groups).to_numpy()[rows]
    levels = s.level_order(pd.Series(lab))
    out = []
    for lv in levels:
        m = lab == lv
        if m.any():
            out.append((str(lv), rows[m]))
    return out


def _group_colors(s: Session, by: str | None) -> dict[str, str] | None:
    from ..core.session import SELECTION_COLUMN

    if by == SELECTION_COLUMN:
        return {**s.selection_colors(), "Unassigned": "#6b7078"}
    return None


def numeric_columns(s: Session, include_excluded: bool = False) -> list[str]:
    out = []
    for c in s.df.columns:
        cc = s.config.columns[c]
        if cc.kind != "numeric":
            continue
        if cc.role == "excluded" and not include_excluded:
            continue
        if cc.role in ("id",) and not include_excluded:
            continue
        out.append(c)
    return out


# ----------------------------------------------------------------------------- statistics
@router.get("/stats")
def statistics(include_excluded: bool = False, transformed: bool = False):
    s = current()
    rows = s.active_rows()
    numeric = []
    for c in numeric_columns(s, include_excluded):
        v = s.numeric(c, transformed=transformed)[rows]
        d = describe(v)
        d.update(name=c, role=s.config.columns[c].role, transform=s.config.columns[c].transform, spark=sparkline(v[np.isfinite(v)]))
        numeric.append(d)
    categorical = []
    for c in s.df.columns:
        cc = s.config.columns[c]
        if cc.kind not in ("categorical", "text") and c not in s.derived:
            continue
        lab = s.labels(c).iloc[rows]
        vc = lab.value_counts()
        n_missing = int((lab == "(missing)").sum())
        categorical.append({
            "name": c, "role": cc.role, "levels": int(len(vc)), "missing": n_missing, "n": int(len(lab)),
            "top": [[str(k), int(v)] for k, v in vc.head(8).items()],
            "mode": str(vc.index[0]) if len(vc) else None,
            "mode_frac": float(vc.iloc[0] / len(lab)) if len(vc) else 0.0,
        })
    return {"numeric": numeric, "categorical": categorical, "n_rows": int(rows.size)}


class VarReq(BaseModel):
    column: str
    by: str | None = None
    transformed: bool = False


@router.post("/describe")
def describe_var(req: VarReq):
    s = current()
    rows = s.active_rows()
    v = _values(s, req.column, req.transformed)
    out = {"column": req.column, "all": describe(v[rows]), "groups": []}
    if req.by:
        groups = _groups(s, req.by, rows, MAX_VIOLIN_GROUPS)
        samples = []
        for name, idx in groups:
            d = describe(v[idx])
            d["name"] = name
            out["groups"].append(d)
            x = v[idx]
            x = x[np.isfinite(x)]
            if x.size >= 2:
                samples.append(x if x.size <= 20000 else np.random.default_rng(0).choice(x, 20000, replace=False))
        if len(samples) >= 2:
            try:
                out["tests"] = {
                    "kruskal_p": float(sps.kruskal(*samples).pvalue),
                    "anova_p": float(sps.f_oneway(*samples).pvalue),
                }
            except ValueError:
                pass
    return out


# ----------------------------------------------------------------------------- histogram
class HistReq(VarReq):
    bins: int | None = None
    norm: Literal["count", "percent", "density"] = "count"
    kde: bool = True
    clip_outliers: bool = False


@router.post("/histogram")
def histogram(req: HistReq):
    s = current()
    rows = s.active_rows()
    v = _values(s, req.column, req.transformed)
    va = v[rows]
    fin = va[np.isfinite(va)]
    require(fin.size > 0, f"'{req.column}' has no numeric values in the active rows.")
    if req.clip_outliers and fin.size > 20:
        lo, hi = np.percentile(fin, [0.5, 99.5])
    else:
        lo, hi = safe_range(fin)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    if req.bins:
        nb = int(np.clip(req.bins, 2, 400))
    else:  # Freedman-Diaconis, bounded
        iqr = np.subtract(*np.percentile(fin, [75, 25]))
        width = 2 * iqr / np.cbrt(fin.size) if iqr > 0 else (hi - lo) / 30
        nb = int(np.clip(np.ceil((hi - lo) / width) if width > 0 else 30, 5, 120))
        uniq = np.unique(fin[:20000])
        if uniq.size <= 30 and np.all(np.mod(uniq, 1) == 0):  # discrete integers
            nb = int(max(uniq.size, 2))
            lo, hi = uniq.min() - 0.5, uniq.max() + 0.5
    edges = np.linspace(lo, hi, nb + 1)
    grid = np.linspace(lo, hi, 200)
    groups = []
    for name, idx in _groups(s, req.by, rows, MAX_OVERLAY_GROUPS):
        x = v[idx]
        x = x[np.isfinite(x)]
        counts, _ = np.histogram(np.clip(x, lo, hi), bins=edges)
        width = edges[1] - edges[0]
        if req.norm == "percent":
            yv = counts / max(x.size, 1) * 100
        elif req.norm == "density":
            yv = counts / max(x.size, 1) / width
        else:
            yv = counts.astype(float)
        g: dict[str, Any] = {"name": name, "y": finite_list(yv, 6), "n": int(x.size),
                             "mean": float(x.mean()) if x.size else None, "median": float(np.median(x)) if x.size else None}
        if req.kde and x.size > 2:
            dens = kde_curve(x, grid)
            scale = {"count": x.size * width, "percent": 100 * width, "density": 1.0}[req.norm]
            g["kde"] = finite_list(dens * scale, 6)
        groups.append(g)
    return {
        "column": req.column, "edges": finite_list(edges, 8), "grid": finite_list(grid, 8), "groups": groups,
        "norm": req.norm, "colors": _group_colors(s, req.by), "stats": describe(va),
        "n_missing": int(va.size - fin.size),
    }


# ----------------------------------------------------------------------------- violin / box
class DistReq(VarReq):
    max_points: int = 400


@router.post("/distribution")
def distribution(req: DistReq):
    s = current()
    rows = s.active_rows()
    v = _values(s, req.column, req.transformed)
    lo, hi = safe_range(v[rows])
    pad = (hi - lo) * 0.08
    groups = []
    samples = []
    for name, idx in _groups(s, req.by, rows, MAX_VIOLIN_GROUPS):
        x = v[idx]
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        g_lo, g_hi = float(x.min()), float(x.max())
        span = max(g_hi - g_lo, 1e-12)
        grid = np.linspace(g_lo - 0.05 * span, g_hi + 0.05 * span, 120)
        dens = kde_curve(x, grid)
        pts = x if x.size <= req.max_points else np.random.default_rng(1).choice(x, req.max_points, replace=False)
        groups.append({
            "name": name, "grid": finite_list(grid, 8), "density": finite_list(dens, 8),
            "box": box_stats(x), "points": finite_list(pts, 8),
        })
        if x.size >= 2:
            samples.append(x if x.size <= 20000 else np.random.default_rng(0).choice(x, 20000, replace=False))
    tests = None
    if len(samples) >= 2:
        try:
            tests = {"kruskal_p": float(sps.kruskal(*samples).pvalue), "anova_p": float(sps.f_oneway(*samples).pvalue)}
        except ValueError:
            tests = None
    n_levels = int(s.df[req.by].nunique(dropna=False)) if req.by else 1
    return {
        "column": req.column, "by": req.by, "groups": groups, "range": [lo - pad, hi + pad], "tests": tests,
        "colors": _group_colors(s, req.by),
        "note": f"'{req.by}' has {n_levels} levels - the {MAX_VIOLIN_GROUPS - 1} most frequent are shown." if n_levels > MAX_VIOLIN_GROUPS else None,
    }


# ----------------------------------------------------------------------------- ECDF & QQ
@router.post("/ecdf")
def ecdf(req: VarReq):
    s = current()
    rows = s.active_rows()
    v = _values(s, req.column, req.transformed)
    groups = []
    for name, idx in _groups(s, req.by, rows, MAX_OVERLAY_GROUPS):
        x = np.sort(v[idx][np.isfinite(v[idx])])
        if x.size == 0:
            continue
        y = np.arange(1, x.size + 1) / x.size
        if x.size > 800:
            pick = np.unique(np.linspace(0, x.size - 1, 800).astype(int))
            x, y = x[pick], y[pick]
        groups.append({"name": name, "x": finite_list(x, 8), "y": finite_list(y, 6)})
    # QQ against the normal distribution (all active rows)
    x = np.sort(v[rows][np.isfinite(v[rows])])
    qq = None
    if x.size >= 3:
        n = x.size
        pick = np.unique(np.linspace(0, n - 1, min(n, 600)).astype(int))
        probs = (pick + 0.5) / n
        theo = sps.norm.ppf(probs)
        sample = x[pick]
        q1, q3 = np.percentile(x, [25, 75])
        t1, t3 = sps.norm.ppf([0.25, 0.75])
        slope = (q3 - q1) / (t3 - t1) if t3 != t1 else 1.0
        inter = q1 - slope * t1
        qq = {"theoretical": finite_list(theo, 6), "sample": finite_list(sample, 8), "line": [float(inter), float(slope)]}
    return {"column": req.column, "groups": groups, "qq": qq, "colors": _group_colors(s, req.by)}


# ----------------------------------------------------------------------------- time series
class TSReq(BaseModel):
    columns: list[str]
    x: str | None = None  # time / numeric column, or None for row order
    by: str | None = None
    window: int = 1
    stat: Literal["mean", "median", "min", "max", "std"] = "mean"
    band: bool = False
    show_raw: bool = True
    normalize: bool = False
    transformed: bool = False
    max_points: int = 3000


@router.post("/timeseries")
def timeseries(req: TSReq):
    s = current()
    require(len(req.columns) > 0, "Choose at least one variable.")
    require(len(req.columns) <= 12, "Choose at most 12 variables for the time series view.")
    rows = s.active_rows()
    x_is_time = False
    if req.x and req.x != colorby.ROW_ORDER:
        cc = s.col(req.x)
        x_is_time = cc.kind == "datetime"
        xv = s.numeric(req.x)
    else:
        xv = np.arange(s.n_rows, dtype=float)
    groups = _groups(s, req.by, rows, 400)
    many = len(groups) > MAX_OVERLAY_GROUPS
    per_trace = max(300, req.max_points // max(1, min(len(groups), 20)))
    # stretches of rows removed by filters / exclusions break the lines (no line is drawn across them)
    mask = s.row_mask()
    filtered = not mask.all()
    all_groups = dict(_groups(s, req.by, np.arange(s.n_rows), 400)) if req.by and filtered else {}
    segs = {g: _filtered_segments(xv, all_groups.get(g, np.arange(s.n_rows)), mask) if filtered else None for g, _ in groups}
    series = []
    for col in req.columns:
        v = _values(s, col, req.transformed)
        mu = np.nanmean(v[rows]) if req.normalize else 0.0
        sd = np.nanstd(v[rows]) if req.normalize else 1.0
        sd = sd if sd and np.isfinite(sd) else 1.0
        for gname, idx in groups:
            xs, ys = xv[idx], (v[idx] - mu) / sd
            ok = np.isfinite(xs)
            xs, ys = xs[ok], ys[ok]
            order = np.argsort(xs, kind="stable")
            xs, ys = xs[order], ys[order]
            if xs.size == 0:
                continue
            seg = segs[gname]
            tr: dict[str, Any] = {"var": col, "group": gname, "n": int(xs.size)}
            if req.window > 1:
                ser = pd.Series(ys)
                # smooth within each uninterrupted stretch only
                win = ser.groupby(seg, sort=False) if seg is not None and seg[-1] > 0 else ser
                sm = getattr(win.rolling(req.window, min_periods=max(1, req.window // 3), center=True), req.stat)().to_numpy()
                sx, sy, si = minmax_decimate(xs, sm, per_trace, return_index=True)
                sx, sy = _break_at(sx, sy, si, seg)
                tr["smooth"] = {"x": _xout(sx, x_is_time), "y": finite_list(sy, 6)}
                if req.band:
                    rs = win.rolling(req.window, min_periods=max(2, req.window // 3), center=True).std().to_numpy()
                    rm = win.rolling(req.window, min_periods=max(1, req.window // 3), center=True).mean().to_numpy()
                    bi = np.arange(0, xs.size, max(1, xs.size // per_trace))
                    bx, blo = _break_at(xs[bi], (rm - rs)[bi], bi, seg)
                    _, bhi = _break_at(xs[bi], (rm + rs)[bi], bi, seg)
                    tr["band"] = {"x": _xout(bx, x_is_time), "lo": finite_list(blo, 6), "hi": finite_list(bhi, 6)}
            if req.show_raw or req.window <= 1:
                rx, ry, ri = minmax_decimate(xs, ys, per_trace, return_index=True)
                rx, ry = _break_at(rx, ry, ri, seg)
                tr["raw"] = {"x": _xout(rx, x_is_time), "y": finite_list(ry, 6)}
            series.append(tr)
    return {
        "columns": req.columns, "x": req.x, "x_is_time": x_is_time, "series": series,
        "groups": [g for g, _ in groups], "many_groups": many, "colors": _group_colors(s, req.by),
        "normalized": req.normalize,
    }


def _filtered_segments(xv: np.ndarray, group_rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Stretch number of each active row of a group, in x order: it increases wherever rows of the same group
    that are filtered out or excluded lie in between (same stable x order as the plotted points)."""
    gx = xv[group_rows]
    fin = np.isfinite(gx)
    g = group_rows[fin][np.argsort(gx[fin], kind="stable")]
    act = mask[g]
    removed_before = np.cumsum(~act)[act]
    if removed_before.size == 0:
        return removed_before
    return np.concatenate([[0], np.cumsum(np.diff(removed_before) > 0)])


def _break_at(x: np.ndarray, y: np.ndarray, pos: np.ndarray, seg: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Insert a missing point wherever consecutive kept points (at positions pos) lie in different stretches."""
    if seg is None or x.size < 2 or seg[-1] == 0:
        return x, y
    cut = np.flatnonzero(np.diff(seg[pos]) != 0) + 1
    if cut.size == 0:
        return x, y
    return np.insert(np.asarray(x, dtype=float), cut, x[cut]), np.insert(np.asarray(y, dtype=float), cut, np.nan)


def _xout(x: np.ndarray, is_time: bool) -> list:
    if is_time:
        return pd.to_datetime(x * 1e9).strftime("%Y-%m-%dT%H:%M:%S").tolist()
    return finite_list(x, 8)


# ----------------------------------------------------------------------------- correlation
class CorrReq(BaseModel):
    columns: list[str] | None = None
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    cluster: bool = True
    transformed: bool = False


@router.post("/correlation")
def correlation(req: CorrReq):
    s = current()
    cols = req.columns or [c for c in numeric_columns(s) if s.config.columns[c].role in ("feature", "target")]
    cols = [c for c in cols if s.config.columns[c].kind in ("numeric", "datetime")]
    require(len(cols) >= 2, "At least two numeric variables are needed for a correlation matrix.")
    require(len(cols) <= 300, "Too many variables for a readable heat map (max 300).", "Select a subset of variables.")
    rows = s.active_rows()
    limit = {"pearson": 1_000_000, "spearman": 200_000, "kendall": 5_000}[req.method]
    rows = rows[random_subset(rows.size, limit)] if rows.size > limit else rows
    frame = pd.DataFrame({c: s.numeric(c, req.transformed)[rows] for c in cols})
    std = frame.std()
    const = [c for c in cols if not (np.isfinite(std[c]) and std[c] > 0)]
    if const:
        cols = [c for c in cols if c not in const]
        frame = frame[cols]
    require(len(cols) >= 2, "Not enough non-constant variables.")
    corr = frame.corr(method=req.method, min_periods=3).to_numpy()
    n = frame.notna().astype(float)
    npair = (n.T @ n).to_numpy()
    order = list(range(len(cols)))
    if req.cluster and len(cols) > 2:
        d = 1 - np.abs(np.nan_to_num(corr, nan=0.0))
        np.fill_diagonal(d, 0)
        d = (d + d.T) / 2
        try:
            link = hierarchy.linkage(squareform(np.clip(d, 0, None), checks=False), method="average")
            order = hierarchy.leaves_list(link).tolist()
        except ValueError:
            pass
    names = [cols[i] for i in order]
    mat = corr[np.ix_(order, order)]
    # p-values (t approximation) for the ranked list
    with np.errstate(all="ignore"):
        t = corr * np.sqrt((npair - 2) / np.clip(1 - corr ** 2, 1e-12, None))
        p = 2 * sps.t.sf(np.abs(t), np.clip(npair - 2, 1, None))
    iu = np.triu_indices(len(cols), 1)
    pairs = sorted(
        ({"a": cols[i], "b": cols[j], "r": float(corr[i, j]), "p": float(p[i, j]), "n": int(npair[i, j])}
         for i, j in zip(*iu) if np.isfinite(corr[i, j])),
        key=lambda d: -abs(d["r"]),
    )[:40]
    return {
        "names": names, "matrix": finite_list(mat, 4), "method": req.method, "top": pairs,
        "roles": [s.config.columns[c].role for c in names], "n_rows": int(rows.size), "dropped_constant": const,
    }


# ----------------------------------------------------------------------------- scatter
class ScatterReq(BaseModel):
    x: str
    y: str
    color: str | None = None
    size: str | None = None  # numeric variable for the bubble size
    trend: Literal["none", "ols", "lowess"] = "ols"
    mode: Literal["points", "density"] = "points"
    max_points: int = 20000
    transformed: bool = False


@router.post("/scatter")
def scatter(req: ScatterReq):
    s = current()
    rows = s.active_rows()
    xv = _values(s, req.x, req.transformed)
    yv = _values(s, req.y, req.transformed)
    ok = np.isfinite(xv[rows]) & np.isfinite(yv[rows])
    rows = rows[ok]
    require(rows.size >= 2, "Not enough rows where both variables have values.")
    x, y = xv[rows], yv[rows]
    out: dict[str, Any] = {"x_name": req.x, "y_name": req.y, "n": int(rows.size)}
    r, p = sps.pearsonr(x, y) if np.std(x) > 0 and np.std(y) > 0 else (np.nan, np.nan)
    rho = sps.spearmanr(x[:200000], y[:200000]).statistic if rows.size > 2 else np.nan
    out["stats"] = {"pearson_r": _f(r), "p": _f(p), "spearman_rho": _f(rho), "r2": _f(r * r)}
    if req.trend == "ols" and np.std(x) > 0:
        slope, inter = np.polyfit(x, y, 1)
        lx = np.array(safe_range(x))
        out["trend"] = {"x": lx.tolist(), "y": (inter + slope * lx).tolist(), "slope": float(slope), "intercept": float(inter)}
    elif req.trend == "lowess" and np.std(x) > 0:
        sub = random_subset(rows.size, 3000, 2)
        xs, ys = x[sub], y[sub]
        o = np.argsort(xs)
        xs, ys = xs[o], ys[o]
        grid = np.linspace(xs.min(), xs.max(), 60)
        bw = (xs.max() - xs.min()) / 6 or 1
        sm = []
        for g in grid:
            w = np.exp(-0.5 * ((xs - g) / bw) ** 2)
            W = w.sum()
            if W <= 0:
                sm.append(np.nan)
                continue
            mx, my = (w * xs).sum() / W, (w * ys).sum() / W
            vx = (w * (xs - mx) ** 2).sum()
            b = (w * (xs - mx) * (ys - my)).sum() / vx if vx > 0 else 0
            sm.append(my + b * (g - mx))
        out["trend"] = {"x": finite_list(grid, 8), "y": finite_list(np.array(sm), 8)}
    if req.mode == "density":
        H, xe, ye = np.histogram2d(x, y, bins=80)
        out["density"] = {"z": H.T.tolist(), "x": finite_list((xe[:-1] + xe[1:]) / 2, 8), "y": finite_list((ye[:-1] + ye[1:]) / 2, 8)}
    else:
        pick = random_subset(rows.size, req.max_points, 3)
        prow = rows[pick]
        out["points"] = {"x": finite_list(x[pick], 8), "y": finite_list(y[pick], 8), "rows": prow.tolist(), "labels": s.obs_labels(prow)}
        out["color"] = colorby.encode(s, req.color, prow)
        out["sampled"] = bool(pick.size < rows.size)
        if req.size:
            require(req.size in s.df.columns and s.col(req.size).kind == "numeric", f"'{req.size}' is not a numeric variable.")
            sv = _values(s, req.size, req.transformed)[prow]
            fin = sv[np.isfinite(sv)]
            q = np.quantile(fin, [0.02, 0.5, 0.98]) if fin.size else [np.nan] * 3
            out["size"] = {
                "name": req.size, "values": finite_list(sv, 8), "n_missing": int((~np.isfinite(sv)).sum()),
                "p02": _f(q[0]), "p50": _f(q[1]), "p98": _f(q[2]),
                "min": _f(fin.min()) if fin.size else None, "max": _f(fin.max()) if fin.size else None,
            }
    return out


def _f(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


# ----------------------------------------------------------------------------- pairs
class PairsReq(BaseModel):
    columns: list[str]
    color: str | None = None
    max_points: int = 2500
    transformed: bool = False


@router.post("/pairs")
def pairs(req: PairsReq):
    s = current()
    require(2 <= len(req.columns) <= 10, "Choose between 2 and 10 variables for the pair plot.")
    rows = s.active_rows()
    pick = rows[random_subset(rows.size, req.max_points, 4)]
    dims = []
    for c in req.columns:
        v = _values(s, c, req.transformed)
        dims.append({"name": c, "values": finite_list(v[pick], 6)})
    frame = pd.DataFrame({c: s.numeric(c, req.transformed)[rows[random_subset(rows.size, 200000, 5)]] for c in req.columns})
    corr = frame.corr().to_numpy()
    return {
        "dims": dims, "color": colorby.encode(s, req.color, pick), "labels": s.obs_labels(pick), "rows": pick.tolist(),
        "corr": finite_list(corr, 3), "n": int(rows.size), "sampled": bool(pick.size < rows.size),
    }


# ----------------------------------------------------------------------------- categorical
class CatReq(BaseModel):
    column: str
    by: str | None = None
    norm: Literal["count", "percent"] = "count"
    max_levels: int = 25


@router.post("/categorical")
def categorical(req: CatReq):
    s = current()
    rows = s.active_rows()
    lab = s.labels(req.column, max_levels=req.max_levels).to_numpy()[rows]
    levels = s.level_order(pd.Series(lab))
    counts = pd.Series(lab).value_counts()
    levels = sorted(levels, key=lambda lv: -counts.get(lv, 0)) if len(levels) > 12 else levels
    out: dict[str, Any] = {"column": req.column, "levels": levels, "n": int(rows.size)}
    if req.by:
        glab = s.labels(req.by, max_levels=MAX_OVERLAY_GROUPS).to_numpy()[rows]
        ct = pd.crosstab(pd.Series(lab, name="a"), pd.Series(glab, name="b"))
        ct = ct.reindex(index=levels, fill_value=0)
        glevels = s.level_order(pd.Series(glab))
        ct = ct.reindex(columns=glevels, fill_value=0)
        if req.norm == "percent":
            ct = ct.div(ct.sum(axis=0).replace(0, 1), axis=1) * 100
        out["groups"] = [{"name": g, "y": ct[g].astype(float).tolist()} for g in glevels]
        try:
            chi = sps.chi2_contingency(pd.crosstab(lab, glab).to_numpy())
            out["chi2_p"] = float(chi.pvalue)
        except ValueError:
            pass
        out["colors"] = _group_colors(s, req.by)
    else:
        y = np.array([counts.get(lv, 0) for lv in levels], dtype=float)
        if req.norm == "percent":
            y = y / max(rows.size, 1) * 100
        out["groups"] = [{"name": "All", "y": y.tolist()}]
    out["norm"] = req.norm
    return out


# ----------------------------------------------------------------------------- missing values
@router.get("/missing")
def missing(bins: int = 120):
    s = current()
    rows = s.active_rows()
    cols = list(s.df.columns)
    isna = s.df.iloc[rows].isna().to_numpy()
    frac = isna.mean(axis=0) if rows.size else np.zeros(len(cols))
    nb = int(min(bins, max(rows.size, 1)))
    edges = np.linspace(0, rows.size, nb + 1).astype(int)
    pattern = np.array([isna[a:b].mean(axis=0) if b > a else np.zeros(len(cols)) for a, b in zip(edges[:-1], edges[1:])])
    row_complete = float((~isna.any(axis=1)).mean()) if rows.size else 1.0
    return {
        "columns": cols, "frac": finite_list(frac, 4), "pattern": finite_list(pattern, 3),
        "row_edges": edges.tolist(), "complete_rows": row_complete, "n_rows": int(rows.size),
    }


MODULE = ModuleSpec(id="univariate", title="Explore", router=router, order=20, description="Statistics, distributions, time series and correlations.")
