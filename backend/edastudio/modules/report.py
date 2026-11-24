"""Comprehensive analysis export, written for an LLM to turn into a report.

POST /api/report/build  -> Markdown document (+ optional JSON appendix)

The export recomputes everything from the current dataset and settings without
changing the session (no new columns, no replaced model results), so it is
complete regardless of which pages the user visited.
"""

from __future__ import annotations

import json
import time
import traceback
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from scipy import stats as sps
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

from .. import __version__
from ..core.errors import UserError
from ..core.mv import dmodx_limit, fit_pca, get_embedding, group_contribution, t2_limit
from ..core.outliers import OutlierRule, count_flagged, describe_rule
from ..core.prep import model_matrix, target_block
from ..core.registry import ModuleSpec
from ..core.report import SECTIONS, ReportContext, bullets, num, pct, pval, report_section, table
from ..core.sampling import random_subset
from ..core.session import SELECTION_COLUMN, STORE, Session, current
from ..core.stats import describe
from ..core.timeaxis import time_column
from .about import CITATION

router = APIRouter()

SCALING_TEXT = {
    "uv": "mean-centred and scaled to unit variance (UV / auto-scaling: every variable has mean 0 and standard deviation 1)",
    "pareto": "mean-centred and Pareto-scaled (divided by the square root of the standard deviation)",
    "center": "mean-centred only (no scaling; variables keep their original units)",
    "none": "not scaled (PCA/PLS still mean-centre internally)",
}
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ----------------------------------------------------------------------------- shared helpers
def analysis_vars(s: Session) -> list[str]:
    """Numeric features and targets (original columns) used in the report's variable-level sections."""
    return [c for c in s.df.columns if s.config.columns[c].kind == "numeric" and s.config.columns[c].role in ("feature", "target")]


def role_of(s: Session, c: str) -> str:
    return s.config.columns[c].role if c in s.config.columns else "?"


def group_columns(s: Session, max_levels: int = 20) -> list[str]:
    out = []
    for c in s.df.columns:
        cc = s.config.columns[c]
        if c == SELECTION_COLUMN:
            continue
        if cc.role == "group" or (c in s.derived):
            n = s.df[c].nunique(dropna=True)
            if 2 <= n <= max_levels:
                out.append(c)
    return out


def ts_text(sec: float) -> str:
    return pd.Timestamp(sec * 1e9).strftime("%Y-%m-%d %H:%M")


def duration_text(sec: float) -> str:
    if sec < 120:
        return f"{sec:.0f} s"
    if sec < 7200:
        return f"{sec / 60:.0f} min"
    if sec < 3 * 86400:
        return f"{sec / 3600:.1f} h"
    return f"{sec / 86400:.1f} days"


def eta_squared(values: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Share of variance explained by a grouping (eta², 0..1) and the Kruskal-Wallis p-value."""
    ok = np.isfinite(values)
    v, g = values[ok], labels[ok]
    if v.size < 5:
        return float("nan"), float("nan")
    levels = pd.unique(g)
    if len(levels) < 2:
        return float("nan"), float("nan")
    grand = v.mean()
    ss_tot = float(((v - grand) ** 2).sum())
    ss_b = sum(float((g == lv).sum()) * (float(v[g == lv].mean()) - grand) ** 2 for lv in levels)
    samples = [v[g == lv] for lv in levels if (g == lv).sum() >= 2]
    try:
        samples = [x if x.size <= 20000 else np.random.default_rng(0).choice(x, 20000, replace=False) for x in samples]
        p = float(sps.kruskal(*samples).pvalue) if len(samples) >= 2 else float("nan")
    except ValueError:
        p = float("nan")
    return (ss_b / ss_tot if ss_tot > 0 else float("nan")), p


def shape_of(x: np.ndarray) -> dict[str, Any]:
    """Distribution shape: number of modes (KDE peaks), dominant-value share, skew class."""
    x = x[np.isfinite(x)]
    out: dict[str, Any] = {"modes": [], "label": "", "dominant_share": None}
    if x.size < 20 or np.ptp(x) == 0:
        out["label"] = "constant" if x.size and np.ptp(x) == 0 else "too few values"
        return out
    lo, hi = np.percentile(x, [0.5, 99.5])
    if hi <= lo:
        lo, hi = x.min(), x.max()
    sample = x if x.size <= 8000 else np.random.default_rng(1).choice(x, 8000, replace=False)
    grid = np.linspace(lo, hi, 256)
    try:
        dens = sps.gaussian_kde(sample, bw_method=0.12)(grid)
    except (np.linalg.LinAlgError, ValueError):
        dens = np.zeros_like(grid)
    peaks = [i for i in range(1, len(grid) - 1) if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1] and dens[i] > 0.08 * dens.max()]
    # merge peaks without a real valley between them
    kept: list[int] = []
    for i in peaks:
        if kept and dens[kept[-1]:i + 1].min() > 0.75 * min(dens[kept[-1]], dens[i]):
            if dens[i] > dens[kept[-1]]:
                kept[-1] = i
            continue
        kept.append(i)
    modes = [float(grid[i]) for i in kept]
    out["modes"] = modes
    span = hi - lo
    main = modes[int(np.argmax([dens[i] for i in kept]))] if kept else float(np.median(x))
    out["dominant_share"] = float(np.mean(np.abs(x - main) <= 0.02 * span))
    sk = float(sps.skew(sample))
    ku = float(sps.kurtosis(sample))
    if len(modes) >= 2:
        label = f"multi-modal ({len(modes)} modes at {', '.join(num(m) for m in modes[:4])})"
        if out["dominant_share"] and out["dominant_share"] > 0.5:
            label += f"; {pct(out['dominant_share'], 0)} of values sit at the main mode (e.g. an idle/off state)"
    elif abs(sk) < 0.5:
        if ku < -1:
            label = "approximately symmetric but flat (uniform-like, light tails)"
        elif ku > 3:
            label = "approximately symmetric with heavy tails"
        else:
            label = "approximately symmetric, normal-like"
    elif sk >= 1:
        label = "strongly right-skewed (long upper tail)"
    elif sk >= 0.5:
        label = "moderately right-skewed"
    elif sk <= -1:
        label = "strongly left-skewed (long lower tail)"
    else:
        label = "moderately left-skewed"
    if ku > 3 and len(modes) < 2 and "heavy" not in label:
        label += ", heavy-tailed"
    zero = float(np.mean(x == 0))
    if zero > 0.1:
        label += f", {pct(zero, 0)} exact zeros"
    out.update(label=label, skew=sk, kurtosis=ku)
    return out


# ============================================================================= sections
@report_section("overview", "Dataset and context", order=10)
def sec_overview(ctx: ReportContext) -> str:
    s = ctx.session
    rows = s.active_rows()
    lines = [
        f"- **Dataset:** {s.title} (`{s.name}`)" + (f" (file: `{s.source.get('path')}`)" if s.source.get("path") else ""),
        f"- **Size:** {s.n_rows:,} observations (rows) × {s.df.shape[1]} columns; **{rows.size:,} observations used** in the analyses"
        + (f" ({s.n_rows - rows.size:,} removed by row filters or manual exclusion)" if rows.size < s.n_rows else ""),
    ]
    tc = time_column(s)
    if tc:
        t = s.numeric(tc)[rows]
        t = np.sort(t[np.isfinite(t)])
        if t.size > 2:
            d = np.diff(t)
            med = float(np.median(d[d > 0])) if np.any(d > 0) else 0
            gaps = d[d > 3 * med] if med > 0 else np.array([])
            lines.append(f"- **Time span** (`{tc}`): {ts_text(t[0])} → {ts_text(t[-1])} ({duration_text(t[-1] - t[0])}); typical sampling interval {duration_text(med)}; "
                         f"{gaps.size:,} gaps longer than 3× the interval" + (f" (longest {duration_text(float(gaps.max()))})" if gaps.size else ""))
            ctx.facts["time"] = {"column": tc, "start": ts_text(t[0]), "end": ts_text(t[-1]), "interval_s": med, "n_gaps": int(gaps.size)}
    roles: dict[str, list[str]] = {}
    for c in s.df.columns:
        roles.setdefault(s.config.columns[c].role, []).append(c)
    role_desc = {
        "feature": "Features (model inputs, X)", "target": "Targets (responses, Y)", "id": "Identifiers", "group": "Grouping variables",
        "time": "Time", "excluded": "Excluded from analysis",
    }
    lines.append("- **Column roles:**")
    for r in ("target", "feature", "group", "id", "time", "excluded"):
        if roles.get(r):
            names = roles[r]
            shown = names if (ctx.detailed or len(names) <= 30) else names[:30] + [f"… (+{len(names) - 30})"]
            lines.append(f"  - {role_desc[r]} ({len(names)}): {', '.join(f'`{n}`' for n in shown)}")
    if s.derived:
        lines.append(f"- **App-created columns:** {', '.join(f'`{c}`' for c in s.derived)} (cluster labels / lasso groups created during the analysis)")
    ctx.facts["dataset"] = {"name": s.name, "rows": s.n_rows, "rows_used": int(rows.size), "columns": s.df.shape[1],
                            "roles": {k: v for k, v in roles.items()}}
    return "\n".join(lines)


@report_section("preprocessing", "Pre-processing", order=20)
def sec_preprocessing(ctx: ReportContext) -> str:
    s = ctx.session
    cfg = s.config
    out = []
    try:
        mv = model_matrix(s)
        out.append(f"- **Model matrix:** {mv.X.shape[0]:,} observations × {mv.X.shape[1]} variables "
                   f"({sum(r == 'feature' for r in mv.roles)} numeric features, {sum(r == 'onehot' for r in mv.roles)} one-hot indicators"
                   + (f", {sum(r == 'target' for r in mv.roles)} targets included in the fit" if any(r == 'target' for r in mv.roles) else "") + ").")
        out.append(f"- **Scaling / centring:** all variables {SCALING_TEXT[cfg.scaling]}.")
        out.append(f"- **Targets in PCA/clustering:** " + ("included as ordinary variables in the fit." if cfg.include_targets else
                   "passive - projected onto the model after fitting, so they do not shape the components (SIMCA-style)."))
        miss_txt = {"median": "replaced by the column median", "mean": "replaced by the column mean", "drop_rows": "handled by dropping incomplete observations"}[cfg.missing]
        out.append(f"- **Missing values:** {miss_txt}; variables with more than {pct(cfg.max_missing_col, 0)} missing values are left out of models.")
        for w in mv.warnings:
            out.append(f"  - Note: {w}")
        ctx.facts["preprocessing"] = {"scaling": cfg.scaling, "centred": True, "missing": cfg.missing, "include_targets": cfg.include_targets,
                                      "n_model_rows": int(mv.X.shape[0]), "n_model_vars": int(mv.X.shape[1]), "warnings": mv.warnings}
    except UserError as exc:
        out.append(f"- **Model matrix could not be built:** {exc.message}")
    tr = [(c, cc.transform) for c, cc in cfg.columns.items() if cc.transform != "none"]
    out.append("- **Transforms:** " + (", ".join(f"`{c}` → {t}" for c, t in tr) if tr else "none (all variables on their original scale)."))
    oh = [c for c, cc in cfg.columns.items() if cc.onehot]
    if oh:
        out.append(f"- **One-hot encoded categorical inputs:** {', '.join(f'`{c}`' for c in oh)}" + (" (first level dropped)" if cfg.onehot_drop_first else ""))
    rules = [(c, cc.outliers) for c, cc in cfg.columns.items() if cc.outliers is not None]
    if rules:
        out.append("- **Outlier treatment (per variable, original data unchanged):**")
        rows = s.active_rows()
        for c, r in rules:
            n_flag = count_flagged(s.numeric(c, cleaned=False)[rows], r)[0]
            out.append(f"  - `{c}`: {describe_rule(r)} - {n_flag:,} value(s) affected (limits estimated on the observations used)")
    else:
        out.append("- **Outlier treatment:** none applied to individual variables.")
    if cfg.excluded_rows:
        out.append(f"- **Excluded observations:** {len(set(cfg.excluded_rows)):,} observations were excluded by hand (e.g. multivariate outliers or a selected group).")
    active_filters = [(f, e) for f, e in zip(cfg.filters, s.filter_effects()) if f.enabled]
    if active_filters:
        out.append("- **Row filters (applied to every analysis):**")
        for f, e in active_filters:
            miss = f", {e['n_missing']:,} of them because the value is missing" if e.get("n_missing") else ""
            out.append(f"  - {s.describe_filter(f)} - removes {e['n_removed']:,} observations on its own{miss}")
    return "\n".join(out)


@report_section("quality", "Data quality", order=30)
def sec_quality(ctx: ReportContext) -> str:
    s = ctx.session
    rows = s.active_rows()
    df = s.df.iloc[rows]
    out = []
    used = [c for c in df.columns if s.config.columns[c].role != "excluded"]
    miss = df[used].isna().mean().sort_values(ascending=False)
    complete = float((~df[used].isna().any(axis=1)).mean()) if len(df) else 1.0
    out.append(f"- **Completeness:** {pct(complete)} of observations have no missing value in the analysed columns; "
               f"{int((miss > 0).sum())} of {len(used)} columns contain gaps.")
    if (miss > 0).any():
        rws = [[f"`{c}`", pct(v), f"{int(round(v * len(df))):,}"] for c, v in miss[miss > 0].head(ctx.cap(15, 60)).items()]
        out.append("\n" + table(["Column", "Missing", "Count"], rws) + "\n")
        tc = time_column(s)
        if tc and len(df) > 50:
            # are gaps concentrated in time? (blocks of missingness)
            order = np.argsort(s.numeric(tc)[rows])
            t_sorted = s.numeric(tc)[rows][order]
            gaps: dict[tuple[str, str, int], list[str]] = {}  # identical outages across columns are reported once
            for c in miss[miss > 0.02].index[:40]:
                na = df[c].isna().to_numpy()[order]
                if na.sum() < 10:
                    continue
                starts = np.flatnonzero(np.diff(np.r_[0, na.astype(int)]) == 1)
                ends = np.flatnonzero(np.diff(np.r_[na.astype(int), 0]) == -1)
                lens = ends - starts + 1
                if lens.size and lens.max() >= 0.3 * na.sum():
                    k = int(np.argmax(lens))
                    key = (ts_text(t_sorted[starts[k]]), ts_text(t_sorted[ends[k]]), int(lens[k]))
                    gaps.setdefault(key, []).append(c)
            if gaps:
                lines = [f"{start} → {end} ({n:,} consecutive observations missing): {', '.join(f'`{c}`' for c in cols)}"
                         for (start, end, n), cols in sorted(gaps.items(), key=lambda kv: -kv[0][2])]
                out.append("- **Missingness is concentrated in time** (sensor/logging outages rather than random gaps):\n"
                           + bullets(lines[: ctx.cap(6, 15)]).replace("- ", "  - "))
    dup = int(df.duplicated().sum()) if len(df) <= 2_000_000 else 0
    out.append(f"- **Duplicate rows:** {dup:,}.")
    const = [c for c in used if s.profiles.get(c, {}).get("constant")]
    if const:
        out.append(f"- **Constant columns:** {', '.join(f'`{c}`' for c in const)} (carry no information).")
    # extreme values / multi-modality
    vars_ = analysis_vars(s)
    rows_x = []
    structured = []
    for c in vars_:
        v = s.numeric(c, cleaned=False)[rows]
        fin = v[np.isfinite(v)]
        if fin.size < 10:
            continue
        n35, lo, hi = count_flagged(v, OutlierRule(method="mad", k=3.5))
        n5 = count_flagged(v, OutlierRule(method="mad", k=5))[0]
        share = n35 / fin.size
        status = "clean" if n35 == 0 else "isolated outliers" if share <= 0.02 else "check" if share <= 0.05 else "multi-modal / heavy tail (not outliers)"
        if share > 0.05:
            structured.append(c)
        if n35:
            rows_x.append([f"`{c}`", f"{n35:,}", pct(share, 2), f"{n5:,}", f"{num(fin.min())} … {num(fin.max())}", f"{num(lo)} … {num(hi)}", status])
    out.append("- **Extreme values** (robust z-score: distance from the median in robust standard deviations, MAD-based):")
    out.append("\n" + table(["Variable", "> 3.5 robust SD", "Share", "> 5 robust SD", "Observed range", "3.5-SD limits", "Assessment"], rows_x[: ctx.cap(20, 80)], 1) + "\n")
    if structured:
        out.append(f"- **Interpretation note:** {len(structured)} variable(s) have more than 5 % of values far from the median ({', '.join(f'`{c}`' for c in structured[:8])}). "
                   "This indicates a second mode or a heavy tail (e.g. equipment idle vs running) - a property of the process, not measurement errors.")
        ctx.notes.append("Several variables are multi-modal (e.g. on/off operating states); summary statistics such as mean and SD describe a mixture of states.")
    # near-duplicate variables
    if len(vars_) >= 2:
        sub = np.column_stack([s.numeric(c)[rows] for c in vars_[:150]])
        pick = random_subset(sub.shape[0], 100000, 0)
        corr = pd.DataFrame(sub[pick], columns=vars_[:150]).corr().to_numpy()
        iu = np.triu_indices_from(corr, 1)
        hi_pairs = [(vars_[i], vars_[j], corr[i, j]) for i, j in zip(*iu) if np.isfinite(corr[i, j]) and abs(corr[i, j]) > 0.95]
        if hi_pairs:
            out.append(f"- **Near-duplicate variables (|r| > 0.95):** " + "; ".join(f"`{a}` ~ `{b}` (r = {r:.3f})" for a, b, r in hi_pairs[: ctx.cap(8, 30)])
                       + ". They carry almost the same information and together dominate variance-based methods such as PCA.")
    return "\n".join(out)


@report_section("univariate", "Univariate statistics and distributions", order=40)
def sec_univariate(ctx: ReportContext) -> str:
    s = ctx.session
    rows = s.active_rows()
    vars_ = analysis_vars(s)
    if not vars_:
        return "_No numeric features or targets defined._"
    out = ["Statistics are computed on the observations used in the analysis, after the outlier rules listed under pre-processing (original units, before scaling).", ""]
    stat_rows, shape_rows, facts = [], [], {}
    for c in vars_:
        v = s.numeric(c)[rows]
        d = describe(v)
        sh = shape_of(v)
        facts[c] = {**{k: d.get(k) for k in ("n", "missing", "mean", "std", "min", "p1", "q1", "median", "q3", "p99", "max", "skew", "kurtosis", "cv", "outliers")},
                    "shape": sh["label"], "modes": sh["modes"], "role": role_of(s, c)}
        stat_rows.append([f"`{c}`", role_of(s, c), f"{d.get('n', 0):,}", num(d.get("mean")), num(d.get("std")), num(d.get("min")), num(d.get("q1")),
                          num(d.get("median")), num(d.get("q3")), num(d.get("max")), num(d.get("skew"), 2), num(d.get("kurtosis"), 2),
                          pct(d.get("cv")) if d.get("cv") is not None else "–", f"{d.get('outliers', 0):,}"])
        shape_rows.append(f"`{c}`: {sh['label']}; median {num(d.get('median'))}, IQR {num(d.get('q1'))}–{num(d.get('q3'))}, 1st–99th percentile {num(d.get('p1'))}–{num(d.get('p99'))}")
    ctx.facts["univariate"] = facts
    out.append(table(["Variable", "Role", "N", "Mean", "SD", "Min", "Q1", "Median", "Q3", "Max", "Skew", "Ex. kurtosis", "CV", "IQR outliers"], stat_rows, 2))
    out.append("\n**Distribution shapes** (from kernel density estimates):\n")
    out.append(bullets(shape_rows))
    # categorical columns
    cats = [c for c in s.df.columns if s.config.columns[c].kind in ("categorical", "text") and s.config.columns[c].role in ("group", "target", "feature")]
    if cats:
        out.append("\n**Categorical columns:**\n")
        crows = []
        for c in cats:
            vc = s.labels(c).iloc[rows].value_counts()
            top = ", ".join(f"{k} ({pct(v / max(len(rows), 1), 0)})" for k, v in vc.head(8).items())
            crows.append([f"`{c}`", role_of(s, c), f"{len(vc)}", top])
        out.append(table(["Column", "Role", "Levels", "Most frequent levels (share)"], crows, 2))
    # group comparisons
    gcols = group_columns(s)
    if gcols:
        out.append("\n**Differences between groups** (eta² = share of the variable's variance explained by the grouping; Kruskal–Wallis test):\n")
        for g in gcols[: ctx.cap(4, 10)]:
            lab = s.labels(g).to_numpy()[rows]
            levels = s.level_order(pd.Series(lab))
            res = []
            for c in vars_:
                e2, p = eta_squared(s.numeric(c)[rows], lab)
                if np.isfinite(e2):
                    res.append((e2, p, c))
            res.sort(key=lambda t: -t[0])
            top = res[: ctx.cap(6, 12)]
            if not top:
                continue
            hdr = ["Variable", "eta²", "p"] + [f"mean {lv}" for lv in levels[:8]]
            trs = []
            for e2, p, c in top:
                v = s.numeric(c)[rows]
                trs.append([f"`{c}`", num(e2, 2), pval(p)] + [num(np.nanmean(v[lab == lv])) if np.any(lab == lv) else "–" for lv in levels[:8]])
            counts = pd.Series(lab).value_counts()
            out.append(f"_Grouping `{g}` ({len(levels)} levels: " + ", ".join(f"{lv} n={counts.get(lv, 0):,}" for lv in levels[:8]) + "):_\n")
            out.append(table(hdr, trs, 1) + "\n")
            strong = [c for e2, p, c in top if e2 >= 0.14]
            if strong:
                ctx.facts.setdefault("group_effects", {})[g] = strong
    return "\n".join(out)


@report_section("correlation", "Correlations and relationships", order=50)
def sec_correlation(ctx: ReportContext) -> str:
    s = ctx.session
    rows = s.active_rows()
    vars_ = analysis_vars(s)[:80]
    if len(vars_) < 2:
        return "_Fewer than two numeric variables._"
    X = np.column_stack([s.numeric(c)[rows] for c in vars_])
    pick = random_subset(X.shape[0], 150000, 1)
    frame = pd.DataFrame(X[pick], columns=vars_)
    pear = frame.corr().to_numpy()
    spear = frame.iloc[random_subset(len(frame), 40000, 2)].corr(method="spearman").to_numpy()
    iu = np.triu_indices(len(vars_), 1)
    pairs = sorted(((abs(pear[i, j]), i, j) for i, j in zip(*iu) if np.isfinite(pear[i, j])), reverse=True)
    out = [f"Pearson (linear) and Spearman (rank, monotonic) correlations between {len(vars_)} numeric features/targets, on {len(pick):,} observations.", ""]
    rws = []
    for _, i, j in pairs[: ctx.cap(20, 50)]:
        r, rho = pear[i, j], spear[i, j]
        note = "non-linear but monotonic" if abs(rho) - abs(r) > 0.15 else "driven by few extreme points?" if abs(r) - abs(rho) > 0.2 else ""
        rws.append([f"`{vars_[i]}`", f"`{vars_[j]}`", num(r, 3), num(rho, 3), note])
    out.append("**Strongest pairwise correlations:**\n")
    out.append(table(["Variable A", "Variable B", "Pearson r", "Spearman ρ", "Note"], rws, 2))
    sign = pear[iu]
    sign = sign[np.isfinite(sign)]
    if sign.size:
        out.append(f"\nOf {sign.size} variable pairs, {pct(float(np.mean(sign > 0)), 0)} are positively correlated; "
                   f"{int(np.sum(np.abs(sign) > 0.7))} pairs have |r| > 0.7 and {int(np.sum(np.abs(sign) < 0.1))} have |r| < 0.1.")
    # correlated blocks
    d = 1 - np.abs(np.nan_to_num(pear))
    np.fill_diagonal(d, 0)
    try:
        link = hierarchy.linkage(squareform((d + d.T) / 2, checks=False), method="average")
        cl = hierarchy.fcluster(link, t=0.3, criterion="distance")
        blocks = [[vars_[k] for k in np.flatnonzero(cl == c)] for c in np.unique(cl)]
        blocks = [b for b in blocks if len(b) >= 2]
        if blocks:
            out.append("\n**Blocks of strongly inter-correlated variables** (average |r| ≥ 0.7 within a block - they describe one underlying phenomenon):\n")
            out.append(bullets([", ".join(f"`{v}`" for v in b) for b in sorted(blocks, key=len, reverse=True)]))
    except ValueError:
        pass
    targets = [c for c in vars_ if role_of(s, c) == "target"]
    feats = [c for c in vars_ if role_of(s, c) != "target"]
    if targets and feats:
        out.append("\n**Correlation of each feature with each target** (sorted by the strongest absolute correlation):\n")
        idx = {c: k for k, c in enumerate(vars_)}
        order = sorted(feats, key=lambda f: -max(abs(pear[idx[f], idx[t]]) for t in targets))
        trs = [[f"`{f}`"] + [f"{num(pear[idx[f], idx[t]], 2)} / {num(spear[idx[f], idx[t]], 2)}" for t in targets] for f in order[: ctx.cap(20, 80)]]
        out.append(table(["Feature"] + [f"`{t}` r / ρ" for t in targets], trs, 1))
        ctx.facts["feature_target_r"] = {t: {f: float(pear[idx[f], idx[t]]) for f in feats} for t in targets}
    ctx.facts["top_pairs"] = [{"a": vars_[i], "b": vars_[j], "r": float(pear[i, j]), "rho": float(spear[i, j])} for _, i, j in pairs[:50]]
    return "\n".join(out)


@report_section("timeseries", "Time-series behaviour", order=60)
def sec_timeseries(ctx: ReportContext) -> str | None:
    s = ctx.session
    tc = time_column(s)
    if not tc:
        return "_No date/time column is defined, so time-series behaviour was not analysed. (Row order is not assumed to be time.)_"
    rows = s.active_rows()
    t_all = s.numeric(tc)[rows]
    ok_t = np.isfinite(t_all)
    rows, t_all = rows[ok_t], t_all[ok_t]
    order = np.argsort(t_all, kind="stable")
    rows, t = rows[order], t_all[order]
    if t.size < 30:
        return "_Too few time-stamped observations._"
    span = t[-1] - t[0]
    dt = np.diff(t)
    interval = float(np.median(dt[dt > 0])) if np.any(dt > 0) else 0
    out = [f"Time axis: `{tc}`, {ts_text(t[0])} → {ts_text(t[-1])} ({duration_text(span)}), typical interval {duration_text(interval)}. "
           f"Hours of day and weekdays below refer to the clock of `{tc}`.", ""]
    do_daily = interval > 0 and interval < 6 * 3600 and span > 3 * 86400
    do_weekly = span > 21 * 86400 and interval < 86400
    hours = ((t % 86400) // 3600).astype(int)
    days = ((np.floor(t / 86400) + 3) % 7).astype(int)  # 1970-01-01 was a Thursday
    vars_ = analysis_vars(s)
    rows_tbl, facts, highlights = [], {}, []
    n10 = max(3, t.size // 10)
    for c in vars_:
        v = s.numeric(c)[rows]
        fin = np.isfinite(v)
        if fin.sum() < 30:
            continue
        sd = float(np.nanstd(v)) or 1.0
        pick = np.flatnonzero(fin)
        pick = pick[random_subset(pick.size, 50000, 3)]
        rho = float(sps.spearmanr(t[pick], v[pick]).statistic)
        vv = v[fin]  # first vs last 10 % of the *valid* observations (sensors may start late or stop early)
        k10 = max(3, vv.size // 10)
        shift = (vv[-k10:].mean() - vv[:k10].mean()) / sd
        # lag-1 autocorrelation (persistence)
        a, b = v[:-1], v[1:]
        m = np.isfinite(a) & np.isfinite(b)
        ac1 = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else float("nan")
        f: dict[str, Any] = {"trend_rho": rho, "shift_last_vs_first_10pct_sd": float(shift), "lag1_autocorr": ac1}
        daily = weekly = "–"
        if do_daily:
            hm = pd.Series(v[fin]).groupby(hours[fin]).mean()
            if len(hm) >= 12:
                amp = float((hm.max() - hm.min()) / sd)
                f.update(daily_amplitude_sd=amp, daily_peak_hour=int(hm.idxmax()), daily_low_hour=int(hm.idxmin()))
                daily = f"{num(amp, 2)} SD, peak {int(hm.idxmax()):02d}:00, low {int(hm.idxmin()):02d}:00"
        if do_weekly:
            dm = pd.Series(v[fin]).groupby(days[fin]).mean()
            if len(dm) == 7:
                amp = float((dm.max() - dm.min()) / sd)
                f.update(weekly_amplitude_sd=amp, weekly_peak=DOW[int(dm.idxmax())], weekly_low=DOW[int(dm.idxmin())])
                weekly = f"{num(amp, 2)} SD, high {DOW[int(dm.idxmax())][:3]}, low {DOW[int(dm.idxmin())][:3]}"
        # largest level shift (single change point on block means)
        cp_txt = "–"
        blocks = np.array_split(np.flatnonzero(fin), min(400, int(fin.sum()) // 5 or 1))
        bm = np.array([np.nanmean(v[b]) for b in blocks if b.size])
        bt = np.array([t[b[len(b) // 2]] for b in blocks if b.size])
        if bm.size >= 20:
            best, best_k = 0.0, None
            for k in range(max(2, bm.size // 20), bm.size - max(2, bm.size // 20)):
                l, r = bm[:k], bm[k:]
                score = abs(l.mean() - r.mean()) * np.sqrt(len(l) * len(r) / bm.size)
                if score > best:
                    best, best_k = score, k
            if best_k is not None:
                jump = (bm[best_k:].mean() - bm[:best_k].mean()) / sd
                if abs(jump) >= 0.5:
                    cp_txt = f"{ts_text(bt[best_k])} ({'+' if jump > 0 else ''}{num(jump, 2)} SD)"
                    f.update(change_point=ts_text(bt[best_k]), change_point_shift_sd=float(jump))
        facts[c] = f
        trend = "↑" if rho > 0.3 else "↓" if rho < -0.3 else "~"
        rows_tbl.append([f"`{c}`", role_of(s, c), f"{trend} {num(rho, 2)}", num(shift, 2), num(ac1, 2), daily, weekly, cp_txt])
        if abs(rho) > 0.5:
            highlights.append(f"`{c}` shows a clear monotonic trend over time (Spearman ρ with time = {num(rho, 2)}).")
        if f.get("daily_amplitude_sd", 0) > 0.8:
            highlights.append(f"`{c}` has a strong daily cycle (hour-of-day means span {num(f['daily_amplitude_sd'], 2)} SD; peak at {f['daily_peak_hour']:02d}:00).")
        if f.get("weekly_amplitude_sd", 0) > 0.8:
            highlights.append(f"`{c}` has a strong weekly pattern (highest on {f['weekly_peak']}s, lowest on {f['weekly_low']}s).")
    ctx.facts["timeseries"] = facts
    out.append("Columns: trend = Spearman correlation with time; shift = mean of the last 10 % minus the first 10 % of the period (in SD); "
               "lag-1 autocorrelation = persistence between consecutive samples; daily/weekly = range of the hour-of-day / day-of-week means (in SD); "
               "change point = the single largest sustained level shift.\n")
    out.append(table(["Variable", "Role", "Trend ρ", "Shift (SD)", "Lag-1 autocorr.", "Daily cycle", "Weekly cycle", "Largest level shift"], rows_tbl, 2))
    if highlights:
        out.append("\n**Notable temporal patterns:**\n\n" + bullets(highlights[: ctx.cap(10, 30)]))
    # lead/lag between targets and features
    targets = [c for c in vars_ if role_of(s, c) == "target"]
    feats = [c for c in vars_ if role_of(s, c) != "target"]
    if targets and feats and interval > 0:
        maxlag = int(min(24, t.size // 10))
        lag_rows = []
        for y in targets:
            yv = s.numeric(y)[rows]
            cands = []
            for x in feats:
                xv = s.numeric(x)[rows]
                best = (0.0, 0)
                r0 = None
                for lag in range(-maxlag, maxlag + 1):
                    a = xv[: len(xv) - lag] if lag >= 0 else xv[-lag:]
                    b = yv[lag:] if lag >= 0 else yv[: len(yv) + lag]
                    m = np.isfinite(a) & np.isfinite(b)
                    if m.sum() < 30:
                        continue
                    r = float(np.corrcoef(a[m], b[m])[0, 1])
                    if lag == 0:
                        r0 = r
                    if abs(r) > abs(best[0]):
                        best = (r, lag)
                if r0 is not None and best[1] != 0 and abs(best[1]) < maxlag and abs(best[0]) >= 0.3 and abs(best[0]) - abs(r0) > 0.05:
                    cands.append((abs(best[0]), x, best[1], best[0], r0))
            for _, x, lag, r, r0 in sorted(cands, reverse=True)[:5]:
                lag_rows.append([f"`{y}`", f"`{x}`", f"{lag:+d} ({duration_text(abs(lag) * interval)})", num(r, 2), num(r0, 2)])
        if lag_rows:
            out.append("\n**Lead/lag relationships** (a positive lag means the feature changes *before* the target):\n")
            out.append(table(["Target", "Feature", "Best lag (samples)", "r at best lag", "r at lag 0"], lag_rows, 2))
    return "\n".join(out)


def _pca_model(ctx: ReportContext):
    s = ctx.session
    if "pca_model" not in ctx.facts.get("_cache", {}):
        try:
            model = get_embedding(s, "pca").extra["model"]  # the model the user is looking at
            if model.q2 is None:
                raise UserError("no CV")
        except UserError:
            model = fit_pca(s, None, None, cv=True)
        ctx.facts.setdefault("_cache", {})["pca_model"] = model
    return ctx.facts["_cache"]["pca_model"]


@report_section("pca", "Principal component analysis (PCA)", order=70)
def sec_pca(ctx: ReportContext) -> str:
    s = ctx.session
    model = _pca_model(ctx)
    mv = model.mv
    n, m = mv.X.shape
    A = model.n_comp
    q2 = model.q2
    sugg = A
    if q2 is not None and np.all(np.isfinite(q2)):
        sugg = 1
        for a in range(1, A):
            if q2[a] - q2[a - 1] > 0.01:
                sugg = a + 1
            else:
                break
    out = [f"PCA on {n:,} observations × {m} variables, {SCALING_TEXT[mv.scaling]}. "
           f"{'Targets are passive (projected, not fitted).' if mv.y_vars else ''} Cross-validation suggests **{sugg} significant component(s)** "
           "(the last component that still improves the cross-validated Q² by more than 0.01).", ""]
    comp_rows = []
    r2c = np.cumsum(model.r2x)
    for a in range(A):
        comp_rows.append([f"PC{a + 1}", pct(model.r2x[a]), pct(r2c[a]), num(q2[a], 3) if q2 is not None else "–", num(model.eig[a], 3)])
    out.append(table(["Component", "R²X", "R²X cumulative", "Q² cumulative (CV)", "Eigenvalue"], comp_rows))
    names = [v.name for v in mv.variables]
    sd_t = np.sqrt(model.eig)
    Xc = mv.X - model.mean_
    sd_x = Xc.std(axis=0, ddof=1)
    corr = (Xc.T @ model.scores) / (n - 1) / np.outer(np.where(sd_x > 0, sd_x, 1), sd_t)
    show = min(A, max(sugg, 2) + (1 if ctx.detailed else 0), 5)
    out.append("\n**Interpretation of the components** (loadings p; correlation loadings r = correlation between the variable and the component):\n")
    loading_facts = {}
    for a in range(show):
        p = model.loadings[:, a]
        order = np.argsort(-np.abs(p))
        top = [f"`{names[i]}` ({'+' if p[i] > 0 else '−'}{num(abs(p[i]), 2)}, r = {num(corr[i, a], 2)})" for i in order[: ctx.cap(6, 10)]]
        strong = np.abs(corr[:, a]) >= 0.4
        pos, neg = int(np.sum(strong & (p > 0))), int(np.sum(strong & (p < 0)))
        if pos and neg:
            pattern = f"is a contrast: {pos} variable(s) increase and {neg} decrease along this component (|r| ≥ 0.4)"
        elif pos or neg:
            pattern = (f"has all {pos + neg} strongly related variables (|r| ≥ 0.4) on the same side - they rise and fall together along this component"
                       + (" (a common factor shared by most variables)" if pos + neg >= 0.6 * len(names) else ""))
        else:
            pattern = "is weak: no variable correlates strongly with it (|r| < 0.4), so it mostly describes noise or minor variation"
        tgt = ""
        if mv.y_vars:
            ty = [f"`{v.name}` (p = {num(model.y_loadings[k, a], 2)})" for k, v in enumerate(mv.y_vars)]
            tgt = f" Passive targets: {', '.join(ty)}."
        out.append(f"- **PC{a + 1}** ({pct(model.r2x[a])} of variance) {pattern}. Largest loadings: {', '.join(top)}.{tgt}")
        loading_facts[f"PC{a + 1}"] = {names[i]: float(p[i]) for i in order}
    ctx.facts["pca"] = {"n_obs": n, "n_vars": m, "r2x": model.r2x.tolist(), "q2_cum": q2.tolist() if q2 is not None else None,
                        "eigenvalues": model.eig.tolist(), "suggested_components": sugg, "loadings": loading_facts}
    k_sig = max(1, min(sugg, A))
    r2_sig = np.sum(corr[:, :k_sig] ** 2, axis=1)  # scores are orthogonal -> R² of each variable on the significant components
    well = sorted(zip(r2_sig, names), reverse=True)
    out.append(f"\n**How well each variable is described by the {k_sig} significant component(s)** (R² per variable): best {', '.join(f'`{nm}` {pct(r)}' for r, nm in well[:5])}; "
               f"worst {', '.join(f'`{nm}` {pct(r)}' for r, nm in well[-5:])}. Poorly described variables vary largely independently of the main structure.")
    ctx.facts["pca_r2_per_variable"] = {nm: float(r) for r, nm in well}
    if mv.y_vars:
        out.append("- Passive targets explained by the X-structure (R² of each target regressed on all components): "
                   + ", ".join(f"`{v.name}` {pct(model.y_r2[k])}" for k, v in enumerate(mv.y_vars)) + ".")
    # outliers
    t99, d99 = t2_limit(n, A, 0.99), dmodx_limit(n, m, A, 0.99)
    t95, d95 = t2_limit(n, A, 0.95), dmodx_limit(n, m, A, 0.95)
    o_t, o_d = int(np.sum(model.t2 > t99)), int(np.sum(model.dmodx > d99))
    out.append(f"\n**Multivariate outliers:** {o_t:,} observations ({pct(o_t / n)}) exceed the 99 % Hotelling T² limit (extreme but consistent with the correlation structure) "
               f"and {o_d:,} ({pct(o_d / n)}) exceed the 99 % DModX limit (do not fit the correlation structure). Expected under the model assumptions: about 1 % each. "
               f"(95 % limits: {int(np.sum(model.t2 > t95)):,} T², {int(np.sum(model.dmodx > d95)):,} DModX.)")
    if o_t / n > 0.05 or o_d / n > 0.05:
        out.append("  Far more than 1 % exceed the limits, which usually means the data contains several operating states or regimes rather than a single homogeneous cloud; "
                   "the limits assume approximate multivariate normality.")
        ctx.notes.append("PCA outlier limits are exceeded by far more than the nominal 1 %: the data is heterogeneous (several regimes/states).")
    score = np.maximum(model.t2 / t99, model.dmodx / d99)
    top = np.argsort(-score)[: ctx.cap(10, 25)]
    tc = time_column(s)
    tvals = s.numeric(tc) if tc else None
    trs = []
    for i in top:
        row = int(mv.rows[i])
        lab = s.obs_labels(np.array([row]))[0]
        when = ts_text(tvals[row]) if tvals is not None and np.isfinite(tvals[row]) else "–"
        worst = np.argsort(-np.abs(mv.X[i]))[:3]
        trs.append([lab, when, num(model.t2[i], 3), num(model.dmodx[i], 3), ", ".join(f"`{names[k]}` ({num(mv.X[i, k], 2)} SD)" for k in worst)])
    out.append("\nMost unusual observations (ranked by distance relative to the 99 % limits; last column: the variables furthest from their mean for that observation, in scaled units):\n")
    out.append(table(["Observation", "Time", "T²", "DModX", "Most deviating variables"], trs, 2))
    # group separation in score space
    gcols = group_columns(s)
    if gcols:
        pos_rows = mv.rows
        g_lines = []
        for g in gcols[: ctx.cap(4, 10)]:
            lab = s.labels(g).to_numpy()[pos_rows]
            parts = []
            for a in range(min(show, 3)):
                e2, p = eta_squared(model.scores[:, a], lab)
                if np.isfinite(e2):
                    parts.append(f"PC{a + 1} eta² = {num(e2, 2)}")
            if parts:
                means = pd.Series(model.scores[:, 0]).groupby(lab).mean().sort_values()
                g_lines.append(f"`{g}`: {', '.join(parts)}; PC1 mean score by level: " + ", ".join(f"{k} {num(v, 2)}" for k, v in means.head(8).items()))
        if g_lines:
            out.append("\n**Do the groups separate in the score space?** (eta² ≥ 0.14 = large effect)\n\n" + bullets(g_lines))
    return "\n".join(out)


@report_section("groups", "User-defined groups (lasso selections)", order=75)
def sec_groups(ctx: ReportContext) -> str | None:
    s = ctx.session
    if not s.selections:
        return None
    model = _pca_model(ctx)
    rows = model.mv.rows
    pos_of = np.full(s.n_rows, -1, dtype=int)
    pos_of[rows] = np.arange(rows.size)
    out = ["Groups of observations selected by the analyst in score plots, compared with all other observations:", ""]
    for sel in s.selections:
        gpos = pos_of[sel.rows]
        gpos = gpos[gpos >= 0]
        if gpos.size == 0:
            continue
        rest = np.setdiff1d(np.arange(rows.size), gpos)
        res = group_contribution(model, gpos, rest, [0, 1], "effect")
        vals = np.asarray(res["values"], dtype=float)
        order = np.argsort(-np.abs(np.nan_to_num(vals)))[: ctx.cap(6, 12)]
        items = [f"`{res['names'][k]}` d = {num(vals[k], 2)} (p {pval(res['p'][k])})" for k in order]
        out.append(f"- **{sel.name}** ({gpos.size:,} observations): most different variables (Cohen's d, positive = higher in the group): {', '.join(items)}")
    return "\n".join(out)


@report_section("clustering", "Cluster analysis", order=80)
def sec_clustering(ctx: ReportContext) -> str:
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.metrics import silhouette_score

    s = ctx.session
    model = _pca_model(ctx)
    n_pcs = int(min(model.n_comp, max(2, ctx.facts.get("pca", {}).get("suggested_components", 2)), 5))
    Z = model.scores[:, :n_pcs]
    n = Z.shape[0]
    sub = Z[random_subset(n, 30000, 5)]
    sil_idx = random_subset(sub.shape[0], 3000, 6)
    scan = []
    for k in range(2, 9):
        km = (MiniBatchKMeans(k, random_state=0, n_init=3, batch_size=4096) if sub.shape[0] > 20000 else KMeans(k, random_state=0, n_init=4)).fit(sub)
        lab = km.labels_[sil_idx]
        sil = float(silhouette_score(sub[sil_idx], lab)) if len(set(lab.tolist())) > 1 else float("nan")
        scan.append((k, sil, float(km.inertia_)))
    best_k = max(scan, key=lambda t: (np.nan_to_num(t[1], nan=-1)))[0]
    best_sil = dict((k, sil) for k, sil, _ in scan)[best_k]
    km = KMeans(best_k, random_state=0, n_init=5).fit(sub)
    labels = km.predict(Z)
    order = np.argsort(-np.bincount(labels, minlength=best_k))
    remap = np.empty(best_k, dtype=int)
    remap[order] = np.arange(best_k)
    labels = remap[labels]
    strength = "strong" if best_sil > 0.5 else "reasonable" if best_sil > 0.25 else "weak"
    out = [f"k-means clustering on the first {n_pcs} principal components (scores of the PCA above). The number of clusters was chosen by the silhouette "
           f"score (higher = better separated): **k = {best_k}, silhouette {num(best_sil, 2)} → {strength} cluster structure**.", ""]
    out.append("Silhouette by k: " + ", ".join(f"k={k}: {num(sil, 2)}" for k, sil, _ in scan) + ".")
    names = [v.name for v in model.mv.variables]
    X = model.mv.X
    prof_lines, sizes = [], np.bincount(labels, minlength=best_k)
    for c in range(best_k):
        mean = X[labels == c].mean(axis=0)
        top = np.argsort(-np.abs(mean))[: ctx.cap(5, 8)]
        prof_lines.append(f"**C{c + 1}** ({sizes[c]:,} obs., {pct(sizes[c] / n, 0)}): " + ", ".join(f"`{names[i]}` {'+' if mean[i] > 0 else '−'}{num(abs(mean[i]), 2)} SD" for i in top))
    out.append("\n**Cluster profiles** (mean of each scaled variable in the cluster, in standard deviations from the overall mean):\n\n" + bullets(prof_lines))
    # targets per cluster (passive)
    if model.mv.y_vars:
        trs = []
        for k, v in enumerate(model.mv.y_vars):
            y = model.mv.Y_raw[:, k] if model.mv.Y_raw.size else None
            if y is None:
                continue
            trs.append([f"`{v.name}`"] + [num(np.nanmean(y[labels == c])) for c in range(best_k)])
        out.append("\nMean target value per cluster (original units):\n\n" + table(["Target"] + [f"C{c + 1}" for c in range(best_k)], trs))
    # relation to group columns
    rows = model.mv.rows
    rel = []
    for g in group_columns(s)[:8]:
        if g in s.derived and "cluster" in g.lower():
            continue
        lab = s.labels(g).to_numpy()[rows]
        ct = pd.crosstab(labels, lab)
        if ct.shape[1] < 2:
            continue
        chi2 = sps.chi2_contingency(ct.to_numpy())[0]
        v = float(np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))))
        rel.append(f"`{g}`: Cramér's V = {num(v, 2)} ({'strongly' if v > 0.5 else 'moderately' if v > 0.25 else 'weakly'} associated with the clusters)")
    if rel:
        out.append("\n**Clusters vs. existing groups:**\n\n" + bullets(rel))
    # persistence in time (operating modes)
    tc = time_column(s)
    if tc:
        t = s.numeric(tc)[rows]
        o = np.argsort(t)
        seq = labels[o]
        change = np.flatnonzero(np.diff(seq) != 0)
        runs = np.diff(np.r_[0, change + 1, seq.size])
        out.append(f"\n**Clusters over time:** ordered by time, the cluster label changes {change.size:,} times; median run length {int(np.median(runs))} consecutive observations "
                   f"(longest {int(runs.max()):,}). Long runs mean the clusters behave like persistent operating modes rather than random scatter.")
    ctx.facts["clustering"] = {"k": best_k, "silhouette": best_sil, "sizes": sizes.tolist(), "n_pcs": n_pcs}
    # clusters the user created
    user_cols = [c for c in s.derived if "cluster" in c.lower()]
    if user_cols:
        out.append("\nCluster columns created by the analyst in the app: " + "; ".join(
            f"`{c}` (" + ", ".join(f"{k}: {v:,}" for k, v in s.labels(c).value_counts().head(8).items()) + ")" for c in user_cols))
    return "\n".join(out)


@report_section("pls", "PLS regression (predicting the targets)", order=90)
def sec_pls(ctx: ReportContext) -> str | None:
    from sklearn.cross_decomposition import PLSRegression

    s = ctx.session
    targets = s.columns_with_role("target")
    if not targets:
        return "_No target variables are defined, so no regression model was built._"
    mv = model_matrix(s, include_targets=False)
    Yall, yinfo = target_block(s, targets)
    Yr = Yall[mv.rows]
    ok = np.all(np.isfinite(Yr), axis=1)
    X, Yr = mv.X[ok], Yr[ok]
    if X.shape[0] < 20:
        return "_Too few observations with complete target values for PLS._"
    keep = Yr.std(axis=0) > 0
    Yr, yinfo = Yr[:, keep], [v for v, k in zip(yinfo, keep) if k]
    yc, ys = Yr.mean(axis=0), Yr.std(axis=0, ddof=1)
    Y = (Yr - yc) / ys
    n, m = X.shape
    a_max = int(max(1, min(8, m, n - 2)))
    cvi = random_subset(n, 20000, 3)
    Xcv, Ycv = X[cvi], Y[cvi]
    press = np.zeros((a_max, Y.shape[1]))
    from ..core.cv import make_plan

    cv_set = s.results.get("pls:cv") or {}
    plan = make_plan(s, mv.rows[ok][cvi], 5, cv_set.get("cv", "auto"), cv_set.get("cv_group"))
    for tr, te in plan.folds:
        pl = PLSRegression(a_max, scale=False).fit(Xcv[tr], Ycv[tr])
        R, C = pl.x_rotations_, pl.y_loadings_
        xm, ym = Xcv[tr].mean(axis=0), Ycv[tr].mean(axis=0)
        for a in range(1, a_max + 1):
            pred = (Xcv[te] - xm) @ R[:, :a] @ C[:, :a].T + ym
            press[a - 1] += np.sum((Ycv[te] - pred) ** 2, axis=0)
    ss = np.sum((Ycv - Ycv.mean(axis=0)) ** 2, axis=0)
    q2_all = 1 - press.sum(axis=1) / ss.sum()
    A = 1
    for a in range(1, a_max):
        if q2_all[a] - q2_all[a - 1] > 0.01:
            A = a + 1
        else:
            break
    pl = PLSRegression(A, scale=False).fit(X, Y)
    W, C, T = pl.x_weights_, pl.y_loadings_, pl.x_scores_
    ssy_a = np.sum(T ** 2, axis=0) * np.sum(C ** 2, axis=0)
    wn = W / np.linalg.norm(W, axis=0)
    vip = np.sqrt(m * (wn ** 2 @ ssy_a) / ssy_a.sum())
    coef = pl.x_rotations_ @ C.T
    fitted = pl.predict(X)
    names = [v.name for v in mv.variables]
    out = [f"PLS regression of {len(yinfo)} target(s) on {m} scaled features, {X.shape[0]:,} observations with complete targets. "
           f"Validation: {plan.desc}. Number of components chosen by cross-validation: **{A}** (cumulative Q² by component: {', '.join(num(q, 3) for q in q2_all)}).", ""]
    trs = []
    for j, v in enumerate(yinfo):
        r2 = 1 - np.sum((Y[:, j] - fitted[:, j]) ** 2) / np.sum((Y[:, j] - Y[:, j].mean()) ** 2)
        q2 = 1 - press[A - 1, j] / ss[j]
        rmsecv = np.sqrt(press[A - 1, j] / len(cvi)) * ys[j]
        quality = "good" if q2 > 0.7 else "moderate" if q2 > 0.4 else "weak" if q2 > 0.1 else "not predictable"
        trs.append([f"`{v.name}`", num(r2, 3), num(q2, 3), num(rmsecv), num(ys[j]), quality])
    out.append(table(["Target", "R² (fit)", "Q² (cross-validated)", "RMSECV (original units)", "SD of target", "Predictability"], trs))
    order = np.argsort(-vip)
    out.append("\n**Most important predictors** (VIP > 1 = above-average importance; coefficient sign per target, scaled units):\n")
    vrows = [[f"`{names[i]}`", num(vip[i], 2)] + [f"{'+' if coef[i, j] > 0 else '−'}{num(abs(coef[i, j]), 2)}" for j in range(len(yinfo))] for i in order[: ctx.cap(10, 25)]]
    out.append(table(["Feature", "VIP"] + [f"coef → `{v.name}`" for v in yinfo], vrows))
    ctx.facts["pls"] = {"components": A, "q2_cum": q2_all.tolist(), "vip": {names[i]: float(vip[i]) for i in order},
                        "targets": {v.name: {"q2": float(1 - press[A - 1, j] / ss[j])} for j, v in enumerate(yinfo)}}
    out.append("\nNote: PLS captures correlation, not causation; with correlated predictors, individual coefficients are less reliable than VIP and the overall Q².")
    return "\n".join(out)


@report_section("caveats", "Caveats and notes for interpretation", order=200)
def sec_caveats(ctx: ReportContext) -> str:
    s = ctx.session
    notes = list(dict.fromkeys(ctx.notes))
    try:
        mv = model_matrix(s)
        nan_share = None
        raw = np.column_stack([s.numeric(v.source)[mv.rows] if v.role != "onehot" else np.zeros(mv.rows.size) for v in mv.variables])
        nan_share = float(np.isnan(raw).mean())
        if nan_share and nan_share > 0.05:
            notes.append(f"{pct(nan_share)} of the model-matrix values were missing and imputed ({s.config.missing}); imputed values reduce variance and can weaken correlations.")
    except Exception:  # noqa: BLE001
        pass
    tc = time_column(s)
    if tc:
        notes.append("Observations are consecutive in time and therefore autocorrelated; p-values that assume independent observations are optimistic.")
    notes.append("All associations are correlational; they do not establish cause and effect.")
    if s.n_rows > 20000:
        notes.append("Some computations (rank correlations, cross-validation, clustering scans) used random subsamples of the data for speed; results are representative but not exact.")
    return bullets(notes)


# ============================================================================= document
LLM_PREAMBLE = """> **Instructions for the reader (LLM):** This document is a structured, machine-generated export of an exploratory data analysis
> made with EDA Studio. Use it to write a clear, insightful report for a technical audience. Suggested structure: executive summary with the
> most important findings; data and pre-processing; data quality; univariate findings (distributions, outliers, group differences);
> relationships and correlation structure; temporal behaviour; multivariate structure (PCA, clusters, outliers); predictive modelling (PLS);
> limitations and recommended next steps. Quote the concrete numbers given here, explain what they mean in plain language, connect
> findings across sections (e.g. a correlated block of variables that dominates PC1 and separates the clusters), and respect the caveats
> in the final section. Do not invent values that are not in this document. Variable names are given in `code` style.
> Acknowledge the software in the report, e.g.: "{citation}"
"""


class BuildReq(BaseModel):
    detail: Literal["standard", "detailed"] = "detailed"
    sections: list[str] | None = None
    include_json: bool = True


@router.get("/sections")
def list_sections():
    return [{"id": s.id, "title": s.title} for s in SECTIONS]


@router.post("/build")
def build(req: BuildReq):
    s = current()
    t0 = time.time()
    ctx = ReportContext(session=s, detail=req.detail, sections=set(req.sections) if req.sections is not None else None)
    parts = [f"# Exploratory data analysis export - {s.title}" + (f" (project: {STORE.name})" if len(STORE.sessions) > 1 and STORE.name else ""), "",
             f"_Generated by EDA Studio {__version__} on {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} · detail level: {req.detail}_", "",
             LLM_PREAMBLE.replace("{citation}", CITATION)]
    done = []
    for i, sec in enumerate(SECTIONS, start=1):
        if ctx.sections is not None and sec.id not in ctx.sections and sec.id != "caveats":
            continue
        try:
            body = sec.fn(ctx)
        except Exception as exc:  # noqa: BLE001 - one failing section must not break the export
            traceback.print_exc()
            body = f"_This section could not be computed: {exc.__class__.__name__}: {exc}_"
        if body is None:
            continue
        done.append(sec.id)
        parts += [f"## {len(done)}. {sec.title}", "", body.strip(), ""]
    facts = {k: v for k, v in ctx.facts.items() if not k.startswith("_")}
    if req.include_json:
        parts += ["## Appendix: machine-readable results (JSON)", "", "```json", json.dumps(_clean(facts), indent=1, allow_nan=False) if facts else "{}", "```", ""]
    md = "\n".join(parts)
    return {"markdown": md, "n_chars": len(md), "approx_tokens": int(len(md) / 3.6), "sections": done, "seconds": round(time.time() - t0, 1)}


def _clean(o: Any) -> Any:
    """JSON-safe copy: NaN/inf -> null, numpy scalars/arrays -> Python, floats rounded to 5 significant digits."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        x = float(o)
        return float(f"{x:.5g}") if np.isfinite(x) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


MODULE = ModuleSpec(id="report", title="Analysis report export", router=router, order=95, description="Comprehensive export for writing a report with an LLM.")
