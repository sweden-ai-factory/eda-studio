"""Row-wise prediction of a target: pre-trained TabICLv2, neural network (TabM) or gradient boosting, with PLS on the same folds.

Everything is judged by cross-validation. When the data has a time axis the folds are contiguous blocks of time,
because neighbouring rows of process data are nearly identical and random folds would give over-optimistic scores.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from ..core import foundation, jobs
from ..core.errors import UserError, require
from ..core.jsonresp import finite_list
from ..core.neural import TabMConfig, fit_tabm, torch_available, torch_lib
from ..core.prep import display_sample, model_matrix
from ..core.registry import ModuleSpec
from ..core.session import Session, current
from ..core.cv import auto_text, group_candidates, inner_split, make_plan
from ..core.timeaxis import time_axis

router = APIRouter()

MODELS = {"icl": "Pre-trained TabICLv2", "nn": "Neural network (TabM)", "gbm": "Gradient boosting"}
MAX_CLASSES = 20
IMPORTANCE_ROWS = 4000
CURVE_ROWS = 300
DISPLAY_MAX = 15000


@dataclass
class IclPreset:
    """TabICLv2 (in-context learning): it reads example rows instead of training, so the cost is in reading and predicting."""
    estimators: int  # ensemble of views (feature / class shuffles)
    max_context: int  # example rows per fold (further limited by free memory)
    eval_per_fold: int  # held-out rows predicted per fold (the rest of a large fold is not scored)
    imp_budget: int  # permuted rows per fold for permutation importance (shared by all variables)
    curve_bg: int  # background rows per response-curve point
    curve_grid: int


@dataclass
class Preset:
    folds: int
    max_fit_rows: int
    tabm: TabMConfig
    gbm_iter: int
    icl: IclPreset


PRESETS = {
    "quick": Preset(folds=5, max_fit_rows=8000, gbm_iter=300,
                    tabm=TabMConfig(k=16, width=128, n_blocks=2, dropout=0.1, batch=512, max_epochs=60, patience=8, time_budget=15),
                    icl=IclPreset(estimators=4, max_context=3000, eval_per_fold=2000, imp_budget=3000, curve_bg=48, curve_grid=16)),
    "thorough": Preset(folds=5, max_fit_rows=30000, gbm_iter=800,
                       tabm=TabMConfig(k=32, width=256, n_blocks=3, dropout=0.1, batch=512, max_epochs=150, patience=12, time_budget=90),
                       icl=IclPreset(estimators=8, max_context=10000, eval_per_fold=6000, imp_budget=8000, curve_bg=96, curve_grid=20)),
}
ICL_CHUNK = 512  # rows per prediction call (progress, cancel, memory)


class TrainReq(BaseModel):
    target: str
    model: Literal["icl", "nn", "gbm"] = "nn"
    preset: Literal["quick", "thorough"] = "quick"
    task: Literal["auto", "regression", "classification"] = "auto"
    cv: Literal["auto", "random", "time", "group"] = "auto"
    cv_group: str | None = None  # column whose rows stay together (cv='group')


def result_key(model: str, target: str) -> str:
    return f"predict:{model}:{target}"


# ----------------------------------------------------------------------------- data
def _task_for(s: Session, target: str, task: str) -> str:
    if task != "auto":
        return task
    return "regression" if s.col(target).kind in ("numeric", "datetime") else "classification"


def _prepare(s: Session, target: str, task: str) -> dict[str, Any]:
    require(target in s.df.columns, f"Unknown target '{target}'.")
    mv = model_matrix(s, include_targets=False, min_vars=1)
    X, rows = mv.X, mv.rows
    notes = list(mv.warnings)
    if task == "regression":
        require(s.col(target).kind in ("numeric", "datetime"), f"'{target}' is not numeric.", "Use classification for categorical targets.")
        y_all = s.numeric(target, transformed=True)
        y = y_all[rows]
        ok = np.isfinite(y)
        classes: list[str] = []
    else:
        lab = s.labels(target, max_levels=MAX_CLASSES, other="Other").to_numpy()[rows]
        ok = lab != "(missing)"
        levels, counts = np.unique(lab[ok], return_counts=True)
        rare = levels[counts < 5]
        if rare.size:
            notes.append(f"{rare.size} class(es) with fewer than 5 observations left out: {', '.join(map(str, rare[:5]))}")
            ok &= ~np.isin(lab, rare)
        classes = [str(c) for c in np.unique(lab[ok])]
        require(len(classes) >= 2, f"'{target}' needs at least two classes with 5 or more observations.")
        y = np.searchsorted(classes, lab)
    n_missing = int((~ok).sum())
    if n_missing:
        notes.append(f"{n_missing:,} observation(s) without a target value were left out.")
    X, y, rows = X[ok], y[ok].astype(float if task == "regression" else int), rows[ok]
    require(len(rows) >= 30, "Too few observations with a target value (at least 30 are needed).")
    if task == "regression":
        require(np.std(y) > 0, f"'{target}' is constant.")
    groups: dict[str, list[int]] = {}
    for j, v in enumerate(mv.variables):
        groups.setdefault(v.source, []).append(j)
    tax = time_axis(s)
    tsec = tax.values[rows] if tax else None
    return {"X": X, "y": y, "rows": rows, "classes": classes, "groups": groups, "mv": mv, "notes": notes,
            "time_col": tax.col if tax else None, "time_kind": tax.kind if tax else None, "time_scale": (tax.unit_seconds or 1.0) if tax else 1.0, "tsec": tsec}


# ----------------------------------------------------------------------------- models
class _Model:
    """A fitted fold model with a uniform predict interface (values for regression, probabilities for classification)."""

    def __init__(self, kind: str, obj: Any, task: str, n_classes: int):
        self.kind, self.obj, self.task, self.n_classes = kind, obj, task, n_classes

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.kind in ("nn", "pls"):
            return self.obj.predict(X)
        if self.task == "regression":
            return self.obj.predict(X)
        p = np.zeros((len(X), self.n_classes))
        p[:, self.obj.classes_.astype(int)] = self.obj.predict_proba(X)
        return p


def icl_context_rows(n_features: int, preset: IclPreset) -> tuple[int, float]:
    """Example rows TabICL may read per fold so that it stays within the free memory (measured on CPU:
    about 0.45 GB per 1,000 rows at 20 features and 4 estimators, growing with features^0.7 and linearly with estimators)."""
    free = foundation.available_ram_gb()
    budget = max(0.6, min(free * 0.55, 8.0) - 0.4)
    per_1k = 0.45 * (preset.estimators / 4) * (max(n_features, 20) / 20) ** 0.7
    return int(np.clip(budget / per_1k * 1000, 300, preset.max_context)), free


def _fit_icl(X, y, task, n_classes, preset: IclPreset, path) -> _Model:
    from tabicl import TabICLClassifier, TabICLRegressor

    # the context cache makes predictions much faster; TabICL supports it for regression and up to 10 classes
    kv = task == "regression" or n_classes <= 10
    kw = dict(n_estimators=preset.estimators, kv_cache=kv, device="cpu", model_path=path, allow_auto_download=False, random_state=0)
    obj = TabICLRegressor(**kw) if task == "regression" else TabICLClassifier(**kw)
    model = _Model("icl", obj.fit(X, y), task, n_classes)
    model.chunk = ICL_CHUNK if kv else 4096  # without the cache every call re-reads the examples: fewer, larger calls
    return model


def _predict_chunks(model: _Model, X: np.ndarray, job: jobs.Job | None = None, on_chunk=None) -> np.ndarray:
    out = []
    chunk = getattr(model, "chunk", ICL_CHUNK)
    for i in range(0, len(X), chunk):
        out.append(model.predict(X[i:i + chunk]))
        if job is not None:
            job.check()
        if on_chunk:
            on_chunk(min(1.0, (i + chunk) / max(len(X), 1)))
    return np.concatenate(out) if out else model.predict(X[:0])


def _fit_gbm(X, y, task, n_classes, iters) -> _Model:
    kw = dict(max_iter=iters, learning_rate=0.06, early_stopping=True, validation_fraction=0.15, n_iter_no_change=25, l2_regularization=1e-3, random_state=0)
    obj = HistGradientBoostingRegressor(**kw) if task == "regression" else HistGradientBoostingClassifier(**kw)
    return _Model("gbm", obj.fit(X, y), task, n_classes)


def _fit_pls(Xtr, ytr, Xva, yva, task, n_classes) -> _Model:
    """PLS / PLS-DA with the number of components chosen on the validation rows."""
    Ytr = ytr[:, None] if task == "regression" else np.eye(n_classes)[ytr]
    ym, ys = Ytr.mean(axis=0), Ytr.std(axis=0)
    ys = np.where(ys > 0, ys, 1)
    a_max = int(max(1, min(10, Xtr.shape[1], len(Xtr) - 2)))
    pl = PLSRegression(n_components=a_max, scale=False, max_iter=1000).fit(Xtr, (Ytr - ym) / ys)
    R, C, xm = pl.x_rotations_, pl.y_loadings_, Xtr.mean(axis=0)

    def pred(X, a):
        return ((X - xm) @ R[:, :a] @ C[:, :a].T) * ys + ym

    def score(a):
        p = pred(Xva, a)
        if task == "regression":
            return -np.mean((p[:, 0] - yva) ** 2)
        return float(np.mean(p.argmax(axis=1) == yva))

    best = max(range(1, a_max + 1), key=score) if len(Xva) else a_max

    class P:
        def predict(self, X):
            p = pred(X, best)
            if task == "regression":
                return p[:, 0]
            e = np.exp(p - p.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

    return _Model("pls", P(), task, n_classes)


# ----------------------------------------------------------------------------- metrics
def _reg_metrics(y, p) -> dict[str, float]:
    res = y - p
    ss = float(np.sum((y - y.mean()) ** 2))
    return {"r2": float(1 - np.sum(res ** 2) / ss) if ss > 0 else None, "rmse": float(np.sqrt(np.mean(res ** 2))), "mae": float(np.mean(np.abs(res))),
            "bias": float(np.mean(-res))}


def _clf_metrics(y, prob, n_classes) -> dict[str, Any]:
    pred = prob.argmax(axis=1)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y, pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    ll = float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], 1e-7, 1))))
    return {"accuracy": float(np.mean(pred == y)), "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()), "log_loss": ll,
            "confusion": cm.tolist(), "recall": finite_list(recall, 4), "precision": finite_list(precision, 4)}


def _score(y, p, task) -> float:
    """Higher is better: R² for regression, accuracy for classification (for permutation importance)."""
    if task == "regression":
        ss = np.sum((y - y.mean()) ** 2)
        return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else 0.0
    return float(np.mean(p.argmax(axis=1) == y))


# ----------------------------------------------------------------------------- training job
def _train(job: jobs.Job, s: Session, req: TrainReq) -> dict[str, Any]:
    t0 = time.time()
    task = _task_for(s, req.target, req.task)
    d = _prepare(s, req.target, task)
    X, y, rows, classes, groups, mv = d["X"], d["y"], d["rows"], d["classes"], d["groups"], d["mv"]
    n, m = X.shape
    n_classes = len(classes) if task == "classification" else 1
    preset = PRESETS[req.preset]
    k = int(min(preset.folds, max(2, n // 10)))
    plan = make_plan(s, rows, k, req.cv, req.cv_group, y=y, classification=task == "classification")
    folds, cv_desc = plan.folds, plan.desc
    k = len(folds)
    rng = np.random.default_rng(0)
    oof = np.zeros(n) if task == "regression" else np.zeros((n, n_classes))
    oof_pls = np.zeros_like(oof)
    scored = np.zeros(n, bool)  # rows with an out-of-fold prediction (TabICL scores a sample of large folds)
    fold_models: list[_Model] = []
    imp = {g: [] for g in groups}
    curves_hist: list[dict[str, list[float]]] = []
    notes = list(d["notes"])
    icl = req.model == "icl"
    if icl:
        torch_lib()  # thread settings
        icl_path = foundation.ensure("tabicl-reg" if task == "regression" else "tabicl-clf", job)
        ckpt = str(next(p for p in icl_path.iterdir() if p.suffix == ".ckpt"))
        ctx_rows, free_gb = icl_context_rows(m, preset.icl)
        ctx_used = 0
        if max(len(tr) for tr, _ in folds) > ctx_rows:
            limit = "the preset" if ctx_rows == preset.icl.max_context else f"the free memory ({free_gb:.1f} GB)"
            notes.append(f"TabICL read {ctx_rows:,} randomly chosen example rows per fold (limited by {limit}); "
                         "a larger sample can be more accurate but needs more memory and time.")
        if task == "classification" and n_classes > 10:
            notes.append(f"{n_classes} classes: TabICL handles more than 10 classes without its speed-up cache, so this run takes longer.")
        if max(len(te) for _, te in folds) > preset.icl.eval_per_fold:
            notes.append(f"To keep the run short, up to {preset.icl.eval_per_fold:,} held-out rows per fold were predicted and scored "
                         "(a random sample - the scores are still unbiased).")
    elif max(len(tr) for tr, _ in folds) > preset.max_fit_rows:
        notes.append(f"Each fold model was trained on a random subset of {preset.max_fit_rows:,} rows (preset '{req.preset}').")

    for f, (tr, te) in enumerate(folds):
        job.update(stage=f"Fold {f + 1} of {k}", fold=f + 1, folds=k, pct=f / k)
        fit, val = inner_split(tr, plan, preset.max_fit_rows, rng)
        if icl:
            ctx = tr if tr.size <= ctx_rows else np.sort(rng.choice(tr, ctx_rows, replace=False))
            ctx_used = max(ctx_used, int(ctx.size))
            job.update(stage=f"Fold {f + 1} of {k}: reading {ctx.size:,} example rows", pct=f / k)
            model = _fit_icl(X[ctx], y[ctx], task, n_classes, preset.icl, ckpt)
            te = te if te.size <= preset.icl.eval_per_fold else np.sort(rng.choice(te, preset.icl.eval_per_fold, replace=False))
            job.update(stage=f"Fold {f + 1} of {k}: predicting {te.size:,} held-out rows")
            oof[te] = _predict_chunks(model, X[te], job, lambda fr, f=f: job.update(pct=(f + 0.3 + 0.5 * fr) / k))
        elif req.model == "nn":
            hist_f: dict[str, list[float]] = {"train": [], "val": []}
            curves_hist.append(hist_f)
            max_ep = preset.tabm.max_epochs

            def on_epoch(ep, tl, vl, f=f, hist_f=hist_f, max_ep=max_ep):
                hist_f["train"].append(float(tl))
                hist_f["val"].append(float(vl))
                job.update(epoch=ep, epochs=max_ep, pct=(f + min(ep / max_ep * 2.5, 1)) / k, curves=curves_hist)

            fm = fit_tabm(X[fit], y[fit], X[val], y[val], task, n_classes, preset.tabm, on_epoch=on_epoch, seed=f)
            model = _Model("nn", fm, task, n_classes)
        else:
            model = _fit_gbm(np.concatenate([X[fit], X[val]]), np.concatenate([y[fit], y[val]]), task, n_classes, preset.gbm_iter)
        job.check()
        fold_models.append(model)
        if not icl:
            oof[te] = model.predict(X[te])
        scored[te] = True
        oof_pls[te] = _fit_pls(X[fit], y[fit], X[val], y[val], task, n_classes).predict(X[te])
        # permutation importance on the held-out block (all one-hot columns of a variable are permuted together)
        n_imp = int(np.clip(preset.icl.imp_budget // max(len(groups), 1), 30, 400)) if icl else IMPORTANCE_ROWS
        ti = te if te.size <= n_imp else np.sort(rng.choice(te, n_imp, replace=False))
        if icl:
            job.update(stage=f"Fold {f + 1} of {k}: variable importance")
        base = _score(y[ti], oof[ti] if icl else model.predict(X[ti]), task)
        for g, cols in groups.items():
            Xp = X[ti].copy()
            perm = rng.permutation(len(ti))
            Xp[:, cols] = Xp[perm][:, cols]
            imp[g].append(base - _score(y[ti], _predict_chunks(model, Xp, job) if icl else model.predict(Xp), task))
        job.update(pct=(f + 1) / k)

    # ---- metrics (on the scored rows - all rows except for a sampled TabICL run)
    ys_, o_, op_ = y[scored], oof[scored], oof_pls[scored]
    if task == "regression":
        metrics = {"model": _reg_metrics(ys_, o_), "pls": _reg_metrics(ys_, op_)}
    else:
        metrics = {"model": _clf_metrics(ys_, o_, n_classes), "pls": _clf_metrics(ys_, op_, n_classes)}
    importance = sorted(
        ({"name": g, "value": float(np.mean(v)), "sd": float(np.std(v)), "n_cols": len(groups[g])} for g, v in imp.items()),
        key=lambda r: -r["value"],
    )

    # ---- response curves (partial dependence averaged over the fold models) for the most important numeric variables
    job.update(stage="Response curves", pct=1.0)
    bg = X[rng.choice(n, size=min(preset.icl.curve_bg if icl else CURVE_ROWS, n), replace=False)]
    curve_models = fold_models[:1] if icl else fold_models  # TabICL: one fold model (each prediction is costly)
    n_grid = preset.icl.curve_grid if icl else 24
    curves = []
    numeric_feats = {v.source: j for j, v in enumerate(mv.variables) if v.role == "feature"}
    for r in importance:
        if len(curves) >= 6 or r["value"] <= 0:
            break
        j = numeric_feats.get(r["name"])
        if j is None:
            continue
        grid = np.unique(np.quantile(X[:, j], np.linspace(0.02, 0.98, n_grid)))
        if grid.size < 2:
            continue
        Xg = np.repeat(bg[None], grid.size, axis=0)
        Xg[:, :, j] = grid[:, None]
        Xg = Xg.reshape(-1, m)  # all grid points in one batch
        preds = [(_predict_chunks(mdl, Xg, job) if icl else mdl.predict(Xg)) for mdl in curve_models]
        vals = np.mean([p.reshape(grid.size, len(bg), *p.shape[1:]).mean(axis=1) for p in preds], axis=0)
        x_orig = grid * mv.scale[j] + mv.center[j]
        cc = s.col(r["name"])
        curves.append({
            "name": r["name"], "x": finite_list(x_orig, 6), "transform": cc.transform if cc.transform != "none" else None,
            "y": finite_list(vals, 6) if task == "regression" else [finite_list(vals[:, c], 5) for c in range(n_classes)],
            "x_obs": finite_list(np.quantile(X[:, j] * mv.scale[j] + mv.center[j], [0.05, 0.25, 0.5, 0.75, 0.95]), 6),
        })

    # ---- display payload
    scored_idx = np.flatnonzero(scored)
    disp = scored_idx[display_sample(scored_idx.size, DISPLAY_MAX)]
    drows = rows[disp]
    pred_payload: dict[str, Any] = {"rows": drows.tolist(), "labels": s.obs_labels(drows)}
    if task == "regression":
        pred_payload.update(observed=finite_list(y[disp], 6), predicted=finite_list(oof[disp], 6), pls=finite_list(oof_pls[disp], 6))
    else:
        pred_payload.update(observed=y[disp].astype(int).tolist(), predicted=oof[disp].argmax(axis=1).tolist(), prob=finite_list(oof[disp].max(axis=1), 4))
    if d["tsec"] is not None:
        tdisp = d["tsec"][disp]
        pred_payload["t"] = finite_list(tdisp, 1)
        order = np.argsort(tdisp, kind="stable")  # numeric sort: rows without a time stamp (NaN) go last
        for key in ("rows", "labels", "observed", "predicted", "pls", "prob", "t"):
            if key in pred_payload:
                pred_payload[key] = [pred_payload[key][i] for i in order]

    model_info: dict[str, Any] = {"name": MODELS[req.model]}
    if icl:
        model_info.update(params=28_000_000, context_rows=ctx_used, estimators=preset.icl.estimators, scored_rows=int(scored.sum()),
                          architecture=(f"TabICLv2: pre-trained transformer that reads up to {ctx_used:,} example rows per fold (in-context learning, "
                                        f"no training), ensemble of {preset.icl.estimators} views"))
    elif req.model == "nn":
        cfg = preset.tabm
        model_info.update(members=cfg.k, width=cfg.width, blocks=cfg.n_blocks, params=cfg.n_params(m, 1 if task == "regression" else n_classes),
                          epochs=[mdl.obj.epochs for mdl in fold_models], best_epochs=[mdl.obj.best_epoch for mdl in fold_models],
                          architecture=f"TabM-mini: {cfg.k} ensemble members sharing {cfg.n_blocks} hidden layers × {cfg.width} units")
    else:
        model_info.update(trees=[int(mdl.obj.n_iter_) for mdl in fold_models],
                          architecture=f"Histogram gradient boosting, up to {preset.gbm_iter} trees with early stopping")
    return {
        "target": req.target, "task": task, "model": req.model, "preset": req.preset, "classes": classes,
        "n_obs": int(n), "n_scored": int(scored.sum()), "n_x": int(m), "n_vars": len(groups), "cv": {**plan.to_json(), "time_col": d["time_col"], "time_kind": d["time_kind"], "time_scale": d["time_scale"]},
        "metrics": metrics, "importance": importance, "curves": curves, "pred": pred_payload, "model_info": model_info,
        "history": curves_hist, "notes": notes, "seconds": round(time.time() - t0, 1), "version": s.version,
        "importance_metric": "drop in cross-validated R²" if task == "regression" else "drop in cross-validated accuracy",
    }


# ----------------------------------------------------------------------------- endpoints
@router.get("/info")
def info():
    s = current()
    tgt = []
    for c in s.columns_with_role("target"):
        tgt.append({"name": c, "task": _task_for(s, c, "auto"), "kind": s.col(c).kind})
    tax = time_axis(s)
    fm = foundation.status()
    return {"targets": tgt, "torch": torch_available(), "time_col": tax.col if tax else None, "models": MODELS,
            "n_rows": int(s.row_mask().sum()), "ram_gb": round(foundation.available_ram_gb(), 1),
            "pretrained": {"classification": fm["tabicl-clf"], "regression": fm["tabicl-reg"]},
            "cv": {"auto": auto_text(s), "has_time": tax is not None, "groups": group_candidates(s)}}


@router.post("/train")
def train(req: TrainReq):
    s = current()
    if req.model in ("nn", "icl") and not torch_available():
        raise UserError("The neural-network engine (PyTorch) is not available in this installation.", "Use gradient boosting instead.")
    _task_for(s, req.target, req.task)
    key = result_key(req.model, req.target)

    def done(res):
        s.results[key] = res

    job = jobs.start("predict", key, f"{MODELS[req.model]} for {req.target}", s.id, lambda j: _train(j, s, req), on_done=done)
    return {"job": job.to_json()}


@router.get("/result")
def result(model: str, target: str):
    s = current()
    return {"result": s.results.get(result_key(model, target))}


MODULE = ModuleSpec(id="predict", title="Prediction models", router=router, order=62,
                    description="Pre-trained TabICLv2, neural network (TabM) and gradient boosting for targets, compared with PLS.")


# ----------------------------------------------------------------------------- LLM report
from ..core.report import ReportContext, num, report_section, table  # noqa: E402


def _curve_shape(x: list, yv: list) -> str:
    xs, ys_ = np.array(x, dtype=float), np.array(yv, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys_)
    xs, ys_ = xs[ok], ys_[ok]
    if ys_.size < 3:
        return "–"
    span = float(ys_.max() - ys_.min())
    dy = np.diff(ys_)
    tol = 0.05 * span if span > 0 else 0
    up, down = int(np.sum(dy > tol)), int(np.sum(dy < -tol))
    if span == 0 or (up == 0 and down == 0):
        return "flat"
    if down == 0:
        return f"rises (effect {num(span)})"
    if up == 0:
        return f"falls (effect {num(span)})"
    i, j = int(np.argmax(ys_)), int(np.argmin(ys_))
    inner_max, inner_min = 0 < i < ys_.size - 1, 0 < j < ys_.size - 1
    if inner_max and (not inner_min or ys_[i] - ys_.mean() > ys_.mean() - ys_[j]):
        return f"peaks near {num(xs[i])} (effect {num(span)})"
    if inner_min:
        return f"lowest near {num(xs[j])} (effect {num(span)})"
    return f"non-monotonic (effect {num(span)})"


@report_section("models", "Prediction models (TabICLv2, neural network, gradient boosting)", order=92)
def report_models(ctx: ReportContext) -> str | None:
    s = ctx.session
    res = [v for k, v in s.results.items() if isinstance(k, str) and k.startswith("predict:")]
    if not res:
        return None
    out = ["Non-linear models trained in the app to predict targets row by row, each compared with PLS on exactly the same "
           "cross-validation folds. Scores are out-of-fold (every observation predicted by a model that did not see it)."]
    for r in sorted(res, key=lambda r: (r["target"], r["model"])):
        mi, cv = r["model_info"], r["cv"]
        out += ["", f"### {mi['name']} → `{r['target']}` ({r['task']})", ""]
        out.append(f"- Model: {mi['architecture']}" + (f", {mi['params']:,} parameters" if mi.get("params") else "")
                   + f"; preset '{r['preset']}', trained in {r['seconds']} s.")
        scored_txt = f" ({r['n_scored']:,} of them predicted and scored)" if r.get("n_scored") and r["n_scored"] < r["n_obs"] else ""
        out.append(f"- Validation: {cv['desc']}; {r['n_obs']:,} observations{scored_txt}, {r['n_vars']} predictor variables ({r['n_x']} model columns).")
        if r.get("version") != s.version:
            out.append("- Note: computed with earlier dataset settings (roles/pre-processing changed since).")
        m, p = r["metrics"]["model"], r["metrics"]["pls"]
        if r["task"] == "regression":
            out.append("")
            out.append(table(["Model", "R² (cross-validated)", "RMSE", "MAE", "Bias"],
                             [[mi["name"], num(m["r2"], 3), num(m["rmse"]), num(m["mae"]), num(m["bias"])],
                              ["PLS (same folds)", num(p["r2"], 3), num(p["rmse"]), num(p["mae"]), num(p["bias"])]]))
            gain = (m["r2"] or 0) - (p["r2"] or 0)
            if gain > 0.05:
                verdict = "The non-linear model clearly outperforms the linear PLS model, which points to non-linear effects or interactions."
            elif gain > -0.02:
                verdict = "The non-linear model adds little over PLS - the relationship is largely linear."
            else:
                verdict = "PLS is at least as good - the extra flexibility does not pay off here."
            out.append("\n" + verdict)
        else:
            out.append("")
            out.append(table(["Model", "Accuracy", "Balanced accuracy", "Macro F1", "Log loss"],
                             [[mi["name"], num(m["accuracy"], 3), num(m["balanced_accuracy"], 3), num(m["macro_f1"], 3), num(m["log_loss"], 3)],
                              ["PLS-DA (same folds)", num(p["accuracy"], 3), num(p["balanced_accuracy"], 3), num(p["macro_f1"], 3), num(p["log_loss"], 3)]]))
            recalls = ", ".join(f"`{c}` (recall {num(rc, 2)})" for c, rc in zip(r["classes"], m["recall"]))
            out.append(f"\nClasses: {recalls}; chance level ≈ {num(1 / len(r['classes']), 2)}.")
        imp = [i for i in r["importance"] if i["value"] > 0][: ctx.cap(8, 15)]
        if imp:
            out.append(f"\n**Most important variables** ({r['importance_metric']} when the variable is scrambled; correlated variables share importance):\n")
            out.append(table(["Variable", "Importance", "± between folds"], [[f"`{i['name']}`", num(i["value"], 3), num(i["sd"], 2)] for i in imp]))
        if r["curves"] and r["task"] == "regression":
            out.append("\n**Response curves** (average model prediction when one variable is varied over its observed range, others as observed):\n")
            crow = [[f"`{c['name']}`" + (f" ({c['transform']})" if c.get("transform") else ""), _curve_shape(c["x"], c["y"])] for c in r["curves"]]
            out.append(table(["Variable", f"Effect on `{r['target']}`"], crow))
        ctx.facts.setdefault("prediction_models", []).append({
            "target": r["target"], "model": r["model"], "task": r["task"], "cv": cv["desc"],
            "metrics": {k: v for k, v in m.items() if k != "confusion"}, "pls": {k: v for k, v in p.items() if k != "confusion"},
            "importance": {i["name"]: i["value"] for i in r["importance"][:15]},
        })
    return "\n".join(out)
