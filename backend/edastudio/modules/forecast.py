"""Time-series prediction of a target with a pre-trained Chronos-2 model (no training) or TimeXer (a lightweight
Transformer for exogenous variables, trained on the data).

Two modes:
* forecast   - the next H steps of the target from its own recent history plus the recent history of the sensors;
* softsensor - TimeXer: the target at each time point from the recent history of the sensors only (no target values used);
               Chronos-2: the target over the H steps after its last measured value, from its history and the sensors
               measured at the same time (e.g. between lab samples).

Evaluation is strictly chronological (train -> validation -> test) and always shown next to simple baselines
(persistence, same time yesterday, and a linear model on the same windows): a Transformer has to beat them to be
worth using.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.linear_model import Ridge

from ..core import foundation, jobs
from ..core.errors import UserError, require
from ..core.jsonresp import finite_list
from ..core.neural import TimeXerConfig, build_timexer, count_params, seed_all, torch_available, torch_lib
from ..core.registry import ModuleSpec
from ..core.session import Session, current
from ..core.timeaxis import step_text, time_axis, time_role_problem, typical_step

router = APIRouter()


@dataclass
class Preset:
    cfg: TimeXerConfig
    max_train: int
    max_val: int
    max_test: int


PRESETS = {
    "quick": Preset(TimeXerConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.1, lr=1e-3, batch=128, max_epochs=25, patience=4, time_budget=90),
                    max_train=12000, max_val=3000, max_test=8000),
    "thorough": Preset(TimeXerConfig(d_model=128, n_layers=2, n_heads=8, d_ff=256, dropout=0.1, lr=5e-4, batch=128, max_epochs=60, patience=8, time_budget=600),
                       max_train=40000, max_val=6000, max_test=15000),
}
MAX_EXO_MISSING = 0.6
DISPLAY_WINDOWS = 1500
IMPORTANCE_WINDOWS = 2000


class ForecastReq(BaseModel):
    target: str
    model: Literal["timexer", "chronos"] = "timexer"
    mode: Literal["forecast", "softsensor"] = "forecast"
    horizon: int = 12
    lookback: int | None = None
    calendar: bool = True
    preset: Literal["quick", "thorough"] = "quick"
    gaps: Literal["auto", "split", "sequence"] = "auto"  # split windows at gaps in time, or treat the rows as one sequence


MIN_ROWS = 40
MIN_WINDOWS = 30
SMALL_TRAIN = 2000  # fewer training windows -> a compact, more regularised model
SEQUENCE_STRETCH = 24  # typical uninterrupted stretch shorter than this -> Auto treats the rows as one sequence


def result_key(mode: str, target: str, model: str = "timexer") -> str:
    # TimeXer keeps the original key (results in saved projects); Chronos-2 results get their own
    return f"forecast:{mode}:{target}" if model == "timexer" else f"forecast:{model}:{mode}:{target}"


# ----------------------------------------------------------------------------- data
def _series(s: Session, req: ForecastReq) -> dict[str, Any]:
    tax = time_axis(s)
    if tax is None:
        raise UserError("Time-series prediction needs a time column.",
                        time_role_problem(s) or "In Dataset setup, give a date/time column or a numeric time column (e.g. elapsed seconds) the role 'Time'.")
    tc = tax.col
    secs = tax.in_seconds
    require(req.target in s.df.columns and s.col(req.target).kind == "numeric", f"'{req.target}' must be a numeric target.")
    t_all = tax.values
    has_t = np.flatnonzero(np.isfinite(t_all))
    idx = has_t[np.argsort(t_all[has_t], kind="stable")]
    t = t_all[idx]
    require(t.size >= MIN_ROWS, f"At least {MIN_ROWS} time-stamped observations are needed.")
    dup = float(np.mean(np.diff(t) == 0))
    require(dup < 0.05, f"{dup:.0%} of the time stamps are duplicates.",
            "Time-series models need one row per time point - filter the data to one series (e.g. one reactor or batch) first.")
    step = typical_step(t)
    require(step is not None and step > 0, "Could not determine the sampling interval.")
    notes: list[str] = []
    if not tax.clock:
        notes.append(f"Time axis {tax.describe()}" + ("; time-of-day and weekday inputs need a date/time column and are not used." if req.calendar else "."))
    d = np.diff(t)
    regular = float(np.mean(np.abs(d - step) <= 0.1 * step))
    if regular < 0.8:
        notes.append(f"Only {regular:.0%} of the time steps are {step_text(step, secs)} apart - windows are formed on consecutive rows.")
    seg = np.concatenate([[0], np.cumsum(d > 1.5 * step)])
    n_breaks = int(seg[-1])
    gaps = _gap_mode(req, seg)
    if n_breaks and gaps == "split":
        notes.append(f"{n_breaks} gap(s) in the time axis (longer than 1.5 × {step_text(step, secs)}); no window crosses a gap.")
    elif n_breaks:
        notes.append(f"{n_breaks} gap(s) in the time axis are bridged: the rows are treated as one ordered sequence "
                     f"(typical uninterrupted stretch: {_segment_len(seg)} rows - too short to split).")
        seg = np.zeros_like(seg)

    mask = s.row_mask()[idx]
    if not mask.all():
        notes.append(f"{int((~mask).sum()):,} rows removed by row filters or exclusions are not used: they are neither predicted nor scored, "
                     "and their values are not model inputs (they stay in the time axis as gaps).")
    y = s.numeric(req.target, transformed=True)[idx].astype(float)
    y[~mask] = np.nan
    exo_names: list[str] = []
    cols: list[np.ndarray] = []
    for c in s.df.columns:
        cc = s.config.columns[c]
        if c == req.target or cc.role != "feature" or cc.kind != "numeric":
            continue
        v = s.numeric(c, transformed=True)[idx].astype(float)
        v[~mask] = np.nan
        if np.mean(np.isnan(v)) > MAX_EXO_MISSING or np.nanstd(v) <= 0:
            continue
        exo_names.append(c)
        cols.append(v)
    n_cat = sum(1 for c in s.df.columns if s.config.columns[c].role == "feature" and s.config.columns[c].kind in ("categorical", "text"))
    if n_cat:
        notes.append(f"{n_cat} categorical feature(s) not used - the time-series models take numeric sensors only.")
    skipped = sum(1 for c in s.df.columns if s.config.columns[c].role == "feature" and s.config.columns[c].kind == "numeric" and c != req.target) - len(exo_names)
    if skipped:
        notes.append(f"{skipped} feature(s) left out (more than {MAX_EXO_MISSING:.0%} missing or constant).")
    n_sensor = len(exo_names)
    steps_per_day = 86400 / step if secs else 0.0  # unknown units: no daily defaults / baselines
    if req.calendar and tax.clock and steps_per_day >= 4:
        tod = (t % 86400) / 86400
        cols += [np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)]
        exo_names += ["time of day (sin)", "time of day (cos)"]
        if t[-1] - t[0] > 7 * 86400:
            dow = ((np.floor(t / 86400) + 3) % 7) / 7  # 1970-01-01 was a Thursday -> Monday = 0
            cols += [np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)]
            exo_names += ["weekday (sin)", "weekday (cos)"]
    if req.mode == "softsensor":
        require(n_sensor > 0, "The soft sensor needs at least one numeric feature (sensor) besides the target.")
    exo = np.column_stack(cols) if cols else np.zeros((t.size, 0))
    return {"t": t, "y": y, "exo": exo, "exo_names": exo_names, "n_sensor": n_sensor, "seg": seg, "step": step,
            "steps_per_day": steps_per_day, "gaps": gaps, "time_col": tc, "time_kind": tax.kind, "in_seconds": secs, "time_scale": tax.unit_seconds or 1.0, "notes": notes, "rows": idx}


def _segment_len(seg: np.ndarray) -> int:
    """Median length of the uninterrupted stretches (e.g. one batch) weighted by rows."""
    _, counts = np.unique(seg, return_counts=True)
    return int(np.median(np.repeat(counts, counts))) if counts.size else 0


def _gap_mode(req: ForecastReq, seg: np.ndarray) -> str:
    """'split' at gaps when the uninterrupted stretches can hold whole windows (e.g. batches), else one sequence."""
    if req.gaps != "auto":
        return req.gaps
    return "split" if int(seg[-1]) == 0 or _segment_len(seg) >= SEQUENCE_STRETCH else "sequence"


def _lookback(req: ForecastReq, steps_per_day: float, n: int, seg_len: int | None = None, after: int | None = None) -> tuple[int, int]:
    """Look-back (history length) and patch size. `after`: steps that must fit after the window inside one stretch."""
    after = (req.horizon if req.mode == "forecast" else 0) if after is None else after
    if req.lookback:
        L = int(req.lookback)
    else:
        L = int(round(min(max(96, steps_per_day), 512))) if steps_per_day >= 24 else 96  # about one day of history
        if n < 2000:  # small data: a short look-back keeps enough windows
            L = min(L, int(np.clip(n // 20, 6, 48)))
        if seg_len:  # short batches / stretches between gaps: leave room for the horizon inside one stretch
            L = min(L, max(4, (seg_len - after) // 2))
    L = int(np.clip(L, 4, max(4, n // 4)))
    P = int(max(2 if L < 48 else 4, round(L / 12)))
    L = max(P * 2, P * (L // P))
    return L, P


def _cumcount(ok: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(ok.astype(np.int64))])


def thin(a: np.ndarray, k: int) -> np.ndarray:
    """At most k evenly spaced elements of a."""
    return a if a.size <= k else a[np.unique(np.linspace(0, a.size - 1, k).round().astype(int))]


# ----------------------------------------------------------------------------- windows, split, scores, baselines (shared by all models)
def _windows(job: jobs.Job, s: Session, req: ForecastReq, history: bool, H: int, limits: tuple[int, int, int]) -> dict[str, Any]:
    """Prediction windows ending at each usable time point, split chronologically into train / validation / test.

    history: the model uses the target's own recent values (forecast mode, and Chronos-2 in every mode);
    otherwise only the sensors (TimeXer soft sensor, H = 1)."""
    job.update(stage="Preparing windows", pct=0.0)
    d = _series(s, req)
    y, exo, seg = d["y"], d["exo"], d["seg"]
    n, C = exo.shape
    L, P = _lookback(req, d["steps_per_day"], n, _segment_len(seg) if d["gaps"] == "split" else None, after=H if history else 0)
    require(n > L + H + 10, f"The series is too short for a look-back of {L} and a horizon of {H} steps.",
            "Use a shorter look-back or horizon.")
    notes = list(d["notes"])

    # model inputs: the target history with short gaps (<= 3 steps) interpolated; true values stay untouched
    y_in = pd.Series(y).interpolate(limit=3, limit_area="inside").to_numpy()
    after = H if history else 0
    ends = np.arange(L - 1, n - after)
    ok = seg[ends - L + 1] == seg[ends + after]
    if history:
        cy = _cumcount(np.isfinite(y_in))
        cf = _cumcount(np.isfinite(y))
        ok &= (cy[ends + 1] - cy[ends - L + 1]) == L
        target_ok = ok & ((cf[ends + H + 1] - cf[ends + 1]) == H)
    else:
        sensors_now = np.isfinite(exo[:, : d["n_sensor"]]).mean(axis=1) >= 0.5 if d["n_sensor"] else np.ones(n, bool)
        ok &= sensors_now[ends]
        target_ok = ok & np.isfinite(y[ends])
    usable = ends[ok]  # windows the model can be applied to
    labelled = ends[target_ok]  # ... and that have true target values (train / evaluate)
    if labelled.size < MIN_WINDOWS:
        hint = ("Shorten the look-back or horizon" + (", or choose 'Treat rows as one sequence' for gaps" if d["gaps"] == "split" and int(seg[-1]) else "")
                + " - or check that the target has values.")
        raise UserError(f"Only {labelled.size} complete windows with a look-back of {L} and a horizon of {H} (at least {MIN_WINDOWS} are needed).", hint)

    # chronological split with a gap so that no target value is shared between the parts
    b1 = labelled[int(0.70 * labelled.size)]
    b2 = labelled[int(0.85 * labelled.size)]
    gap = H if history else 0
    tr = labelled[labelled <= b1 - gap]
    va = labelled[(labelled > b1) & (labelled <= b2 - gap)]
    te = labelled[labelled > b2]
    require(tr.size >= 15 and va.size >= 4 and te.size >= 4, "Not enough windows for a train / validation / test split.",
            "Use a shorter look-back or horizon.")
    if labelled.size < 300:
        notes.append(f"Only {labelled.size} windows ({tr.size} for training, {te.size} for testing): the scores are uncertain - "
                     "compare them with the baselines and prefer the simpler model when they are close.")
    tr_s, va_s, te_s = thin(tr, limits[0]), thin(va, limits[1]), thin(te, limits[2])

    # scaling from the training period only
    train_rows = np.arange(0, b1 + 1)
    em = np.nanmean(exo[train_rows], axis=0) if C else np.zeros(0)
    es = np.nanstd(exo[train_rows], axis=0) if C else np.ones(0)
    em, es = np.nan_to_num(em), np.where(np.isfinite(es) & (es > 0), es, 1.0)
    ym, ys = float(np.nanmean(y[train_rows])), float(np.nanstd(y[train_rows])) or 1.0
    return {"d": d, "y": y, "y_in": y_in, "exo": exo, "seg": seg, "n": n, "C": C, "L": L, "P": P, "H": H, "history": history,
            "usable": usable, "tr": tr, "va": va, "te": te, "tr_s": tr_s, "va_s": va_s, "te_s": te_s, "b1": b1,
            "em": em, "es": es, "ym": ym, "ys": ys, "notes": notes}


def _actual(w: dict[str, Any], e_idx: np.ndarray) -> np.ndarray:
    """True target values (N, H) for windows ending at e_idx."""
    if w["history"]:
        return w["y"][e_idx[:, None] + np.arange(1, w["H"] + 1)]
    return w["y"][e_idx].reshape(-1, 1)


def _scores(p: np.ndarray, actual: np.ndarray) -> dict[str, Any]:
    err = p - actual
    okm = np.isfinite(err)
    H = actual.shape[1]
    per_rmse = [float(np.sqrt(np.mean(err[okm[:, h], h] ** 2))) if okm[:, h].any() else None for h in range(H)]
    per_mae = [float(np.mean(np.abs(err[okm[:, h], h]))) if okm[:, h].any() else None for h in range(H)]
    a = actual[okm]
    sst = float(np.sum((a - a.mean()) ** 2)) if a.size else 0.0
    return {"rmse": float(np.sqrt(np.mean(err[okm] ** 2))) if okm.any() else None, "mae": float(np.mean(np.abs(err[okm]))) if okm.any() else None,
            "r2": float(1 - np.sum(err[okm] ** 2) / sst) if sst > 0 else None, "rmse_h": per_rmse, "mae_h": per_mae, "coverage": float(okm.mean())}


def _baselines(w: dict[str, Any], te_s: np.ndarray, future_sensors: bool = False) -> tuple[dict[str, Any], str]:
    """Persistence, same time yesterday and a ridge model on the same test windows.
    future_sensors: the ridge model also gets the sensor values at the predicted time points (soft sensor with history)."""
    d, y, y_in, exo, L, H, C = w["d"], w["y"], w["y_in"], w["exo"], w["L"], w["H"], w["C"]
    em, es, ym, ys, history = w["em"], w["es"], w["ym"], w["ys"], w["history"]
    actual = _actual(w, te_s)
    fut = np.arange(1, H + 1)
    metrics: dict[str, Any] = {}
    if history:
        metrics["persistence"] = _scores(np.repeat(y_in[te_s][:, None], H, axis=1), actual)
        season = int(round(d["steps_per_day"]))
        if abs(d["steps_per_day"] - season) < 0.01 and season > H and te_s.min() - season >= 0:
            metrics["seasonal"] = _scores(y[te_s[:, None] + fut - season], actual)
    sub = max(1, L // 48)
    ns = d["n_sensor"]

    def feats(e_idx: np.ndarray) -> np.ndarray:
        parts = []
        if C:
            win = np.nan_to_num((exo[e_idx[:, None] + np.arange(-L + 1, 1)] - em) / es)
            parts += [win[:, -1, :], win.mean(axis=1)]
        if history:
            hist_y = (y_in[e_idx[:, None] + np.arange(-L + 1, 1)] - ym) / ys
            parts.append(hist_y[:, ::-1][:, ::sub][:, ::-1] - hist_y.mean(axis=1, keepdims=True))
        if future_sensors and ns:
            fx = np.nan_to_num((exo[e_idx[:, None] + fut][:, :, :ns] - em[:ns]) / es[:ns])
            parts.append(fx.reshape(len(e_idx), -1))
        return np.hstack(parts) if parts else np.zeros((len(e_idx), 1))

    def level(e_idx: np.ndarray) -> np.ndarray:
        return ((y_in[e_idx[:, None] + np.arange(-L + 1, 1)] - ym) / ys).mean(axis=1, keepdims=True)

    def target(e_idx: np.ndarray) -> np.ndarray:
        if history:
            return (y[e_idx[:, None] + fut] - ym) / ys - level(e_idx)
        return ((y[e_idx] - ym) / ys)[:, None]

    def back(e_idx: np.ndarray, p: np.ndarray) -> np.ndarray:
        return (p + level(e_idx) if history else p) * ys + ym

    ltr = thin(w["tr_s"], 10000)
    Xl, Yl = feats(ltr), target(ltr)
    ok_tr = np.isfinite(Yl).all(axis=1)
    Xv, Yv = feats(w["va_s"]), target(w["va_s"])
    ok_va = np.isfinite(Yv).all(axis=1)
    best_a = min((0.1, 1.0, 10.0, 100.0, 1000.0),
                 key=lambda a: float(np.mean((Ridge(alpha=a).fit(Xl[ok_tr], Yl[ok_tr]).predict(Xv[ok_va]) - Yv[ok_va]) ** 2)))
    ridge = Ridge(alpha=best_a).fit(Xl[ok_tr], Yl[ok_tr])
    metrics["linear"] = _scores(back(te_s, ridge.predict(feats(te_s)).reshape(len(te_s), -1)), actual)
    what = "the last values and window means of the sensors" + (" and the recent target history" if history else "") + (
        " plus the sensors at the predicted time points" if future_sensors and ns else "")
    return metrics, f"Ridge regression on {what} (α = {best_a:g})."


def _test_view(w: dict[str, Any], te_s: np.ndarray, pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, Any]:
    tt, y, L, H, history = w["d"]["t"], w["y"], w["L"], w["H"], w["history"]
    n = w["n"]
    actual = _actual(w, te_s)
    disp = thin(te_s, DISPLAY_WINDOWS)
    di = np.searchsorted(te_s, disp)
    fut = np.arange(1, H + 1)
    view = {
        "t_end": finite_list(tt[disp], 1),
        "t_target": finite_list(tt[disp[:, None] + fut] if history else tt[disp][:, None], 1),
        "pred": finite_list(pred[di], 6), "actual": finite_list(actual[di], 6),
    }
    if lo is not None and hi is not None:
        view["lo"], view["hi"] = finite_list(lo[di], 6), finite_list(hi[di], 6)
    lo_i, hi_i = int(te_s.min() - L), int(min(n - 1, te_s.max() + H))
    ctx = np.arange(max(0, lo_i), hi_i + 1)
    ctx = ctx if ctx.size <= 5000 else ctx[np.linspace(0, ctx.size - 1, 5000).round().astype(int)]
    view["series_t"] = finite_list(tt[ctx], 1)
    view["series_y"] = finite_list(y[ctx], 6)
    return view


def _common(w: dict[str, Any], req: ForecastReq) -> dict[str, Any]:
    d, tt = w["d"], w["d"]["t"]
    return {
        "target": req.target, "mode": req.mode, "model": req.model, "preset": req.preset, "lookback": w["L"], "horizon": w["H"], "patch": w["P"],
        "step": d["step"], "step_text": step_text(d["step"], d["in_seconds"]), "time_col": d["time_col"], "time_kind": d["time_kind"],
        "in_seconds": d["in_seconds"], "time_scale": d["time_scale"],
        "n_windows": {"train": int(w["tr"].size), "val": int(w["va"].size), "test": int(w["te"].size), "train_used": int(w["tr_s"].size), "test_used": int(w["te_s"].size)},
        "periods": {"train": [float(tt[w["tr"].min()]), float(tt[w["tr"].max()])], "val": [float(tt[w["va"].min()]), float(tt[w["va"].max()])],
                    "test": [float(tt[w["te"].min()]), float(tt[w["te"].max()])]},
        "exo": d["exo_names"], "n_sensors": d["n_sensor"],
    }


# ----------------------------------------------------------------------------- training job
def _train(job: jobs.Job, s: Session, req: ForecastReq) -> dict[str, Any]:
    return _train_chronos(job, s, req) if req.model == "chronos" else _train_timexer(job, s, req)


def _train_timexer(job: jobs.Job, s: Session, req: ForecastReq) -> dict[str, Any]:
    t0 = time.time()
    torch = torch_lib()
    forecast = req.mode == "forecast"
    H = int(np.clip(req.horizon, 1, 1000)) if forecast else 1
    preset = PRESETS[req.preset]
    w = _windows(job, s, req, history=forecast, H=H, limits=(preset.max_train, preset.max_val, preset.max_test))
    d, y, y_in, exo, seg = w["d"], w["y"], w["y_in"], w["exo"], w["seg"]
    n, C, L, P = w["n"], w["C"], w["L"], w["P"]
    tr, tr_s, va_s, te_s = w["tr"], w["tr_s"], w["va_s"], w["te_s"]
    em, es, ym, ys = w["em"], w["es"], w["ym"], w["ys"]
    step = d["step"]
    cfg = replace(preset.cfg, patch=P)
    notes = w["notes"]
    if tr.size < SMALL_TRAIN:  # small data: a compact, more regularised model and small batches
        cfg = replace(cfg, d_model=32, n_heads=4, d_ff=64, n_layers=1, dropout=0.2, weight_decay=1e-3,
                      batch=int(np.clip(tr.size // 8, 8, 64)), max_epochs=max(cfg.max_epochs, 150), patience=max(cfg.patience, 20))
        notes.append("Small dataset: a compact TimeXer (d = 32, one layer, more dropout) is used to limit over-fitting.")
    if tr.size > tr_s.size:
        notes.append(f"Training used {tr_s.size:,} of {tr.size:,} windows (evenly spaced, preset '{req.preset}').")

    E = torch.as_tensor(np.nan_to_num((exo - em) / es), dtype=torch.float32) if C else None
    Yin = torch.as_tensor(np.nan_to_num((y_in - ym) / ys), dtype=torch.float32)
    Ytrue = torch.as_tensor(np.nan_to_num((y - ym) / ys), dtype=torch.float32)
    offs = torch.arange(-L + 1, 1)
    fut = torch.arange(1, H + 1)

    def batch(e_idx: np.ndarray, perm_var: int | None = None, perm_endo: bool = False):
        e_t = torch.as_tensor(e_idx)
        win = e_t[:, None] + offs
        ex = E[win] if C else None
        if perm_var is not None and ex is not None:
            ex = ex.clone()
            ex[:, :, perm_var] = ex[torch.randperm(len(e_idx)), :, perm_var]
        if forecast:
            en = Yin[win]
            if perm_endo:
                en = en[torch.randperm(len(e_idx))]
            level = en.mean(dim=1, keepdim=True)  # instance normalisation of the level (robust to drift)
            target = Ytrue[e_t[:, None] + fut] - level
            return en - level, ex, target, level
        return None, ex, Ytrue[e_t][:, None], torch.zeros(len(e_idx), 1)

    seed_all(0)
    model = build_timexer(L, H, C, use_endo=forecast, cfg=cfg)
    n_par = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def predict(e_idx: np.ndarray, **kw) -> tuple[np.ndarray, np.ndarray | None]:
        """Predictions in original units (N, H) and mean cross-attention per exogenous variable (N, C)."""
        model.eval()
        out, att = [], []
        with torch.no_grad():
            for i in range(0, len(e_idx), 1024):
                en, ex, _, level = batch(e_idx[i:i + 1024], **kw)
                p, a = model(en, ex)
                out.append(((p + level) * ys + ym).numpy())
                if a:
                    att.append(torch.stack(a).mean(0).numpy())
        return (np.concatenate(out) if out else np.zeros((0, H))), (np.concatenate(att) if att else None)

    def val_loss() -> float:
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(va_s), 1024):
                en, ex, tg, _ = batch(va_s[i:i + 1024])
                tot += float(((model(en, ex)[0] - tg) ** 2).sum())
        return tot / (len(va_s) * H)

    hist: dict[str, list[float]] = {"train": [], "val": []}
    best, best_state, bad, best_epoch, epoch = math.inf, None, 0, 0, 0
    rng = np.random.default_rng(0)
    n_batches = math.ceil(len(tr_s) / cfg.batch)
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = rng.permutation(tr_s)
        tot = 0.0
        for b in range(n_batches):
            en, ex, tg, _ = batch(order[b * cfg.batch:(b + 1) * cfg.batch])
            loss = ((model(en, ex)[0] - tg) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(tg)
            if b % 25 == 0:
                job.update(stage=f"Epoch {epoch}", epoch=epoch, epochs=cfg.max_epochs, pct=min(0.95, (epoch - 1 + b / n_batches) / max(cfg.max_epochs * 0.5, 1)))
        v = val_loss()
        hist["train"].append(tot / len(tr_s))
        hist["val"].append(v)
        job.update(epoch=epoch, curves=[hist])
        if v < best - 1e-7:
            best, best_state, bad, best_epoch = v, {k: x.clone() for k, x in model.state_dict().items()}, 0, epoch
        else:
            bad += 1
        if bad >= cfg.patience or time.time() - t0 > cfg.time_budget:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- evaluation on the test period
    job.update(stage="Evaluating", pct=0.96)
    pred, att = predict(te_s)
    actual = _actual(w, te_s)
    metrics: dict[str, Any] = {"model": _scores(pred, actual)}
    base, lin_note = _baselines(w, te_s)
    metrics.update(base)

    # ---- importance: permutation on the test windows (+ mean cross-attention)
    job.update(stage="Sensor importance", pct=0.98)
    imp_idx = thin(te_s, IMPORTANCE_WINDOWS)
    base_pred, _ = predict(imp_idx)
    act_i = actual[np.searchsorted(te_s, imp_idx)]

    def rmse(p):
        e = p - act_i
        m = np.isfinite(e)
        return float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else np.nan

    base_rmse = rmse(base_pred)
    importance = []
    att_mean = att.mean(axis=0) if att is not None and len(att) else np.zeros(C)
    for c, name in enumerate(d["exo_names"]):
        torch.manual_seed(c)
        importance.append({"name": name, "value": (rmse(predict(imp_idx, perm_var=c)[0]) - base_rmse) / base_rmse, "attention": float(att_mean[c]),
                           "calendar": c >= d["n_sensor"]})
    if forecast:
        importance.append({"name": f"{req.target} (own history)", "value": (rmse(predict(imp_idx, perm_endo=True)[0]) - base_rmse) / base_rmse,
                           "attention": None, "own": True})
    importance.sort(key=lambda r: -(r["value"] if np.isfinite(r["value"]) else -1))

    tt = d["t"]
    extra: dict[str, Any] = {}
    if forecast:
        # forecast from the latest window with a complete target history (the last rows may lack target values)
        cands = np.arange(L - 1, n)
        cy_all = _cumcount(np.isfinite(y_in))
        good = (seg[cands - L + 1] == seg[cands]) & ((cy_all[cands + 1] - cy_all[cands - L + 1]) == L)
        e_last = int(cands[good].max()) if good.any() else -1
        if e_last >= 0:
            if e_last < n - 1:
                when = f"{pd.Timestamp(tt[e_last] * 1e9):%Y-%m-%d %H:%M}" if d["time_kind"] == "datetime" else f"{d['time_col']} = {tt[e_last]:g}"
                notes.append(f"The forecast ahead starts at the last complete target history ({when}), "
                             f"{n - 1 - e_last:,} step(s) before the end of the data.")
            # the forecast beyond the end of the data (no true values exist yet, so it is built outside `batch`)
            model.eval()
            with torch.no_grad():
                wi = torch.arange(e_last - L + 1, e_last + 1)
                en = Yin[wi][None, :]
                lvl = en.mean(dim=1, keepdim=True)
                ex = E[wi][None, :, :] if C else None
                p, _ = model(en - lvl, ex)
                fc = ((p + lvl) * ys + ym).numpy()[0]
            extra["ahead"] = {
                "hist_t": finite_list(tt[e_last - L + 1:e_last + 1], 1), "hist_y": finite_list(y[e_last - L + 1:e_last + 1], 6),
                "t": finite_list(tt[e_last] + step * np.arange(1, H + 1), 1), "y": finite_list(fc, 6),
            }
    else:
        # soft sensor estimate along the whole timeline, including periods without target values
        est_idx = thin(w["usable"], 20000)
        est, _ = predict(est_idx)
        extra["timeline"] = {"t": finite_list(tt[est_idx], 1), "estimate": finite_list(est[:, 0], 6), "actual": finite_list(y[est_idx], 6),
                             "n_without_target": int(np.sum(~np.isfinite(y[w["usable"]])))}

    return {
        **_common(w, req),
        "model_info": {"name": "TimeXer", "params": n_par, "d_model": cfg.d_model, "layers": cfg.n_layers, "heads": cfg.n_heads, "epochs": epoch, "best_epoch": best_epoch,
                       "trained": True,
                       "architecture": (f"TimeXer: target history in {L // P} patches of {P} steps + {C} variate tokens, {cfg.n_layers} layers × d={cfg.d_model}"
                                        if forecast else f"TimeXer (soft sensor): global token cross-attending to {C} variate tokens, {cfg.n_layers} layers × d={cfg.d_model}")},
        "metrics": metrics, "baseline_notes": {"linear": lin_note}, "importance": importance, "history": [hist],
        "test": _test_view(w, te_s, pred), **extra, "notes": notes, "seconds": round(time.time() - t0, 1), "version": s.version,
    }


# ----------------------------------------------------------------------------- Chronos-2 (pre-trained, zero-shot)
@dataclass
class ChronosPreset:
    model: str  # foundation model name
    context: int  # history length per window (steps)
    max_cov: int  # sensors used as covariates (most related to the target)
    budget: float  # seconds for the test windows
    max_windows: int
    imp_budget: float  # seconds for sensor importance


CHRONOS = {
    "quick": ChronosPreset("chronos-2-small", context=512, max_cov=20, budget=60, max_windows=150, imp_budget=40),
    "thorough": ChronosPreset("chronos-2", context=1024, max_cov=30, budget=240, max_windows=300, imp_budget=120),
}
# measured CPU seconds per window at a 512-step context and 10 covariates (4 threads), scaled by (1 + covariates / 10)
CHRONOS_COST = {"chronos-2-small": 0.052, "chronos-2": 0.21}
CHRONOS_BATCH = 16
QUANTILES = [0.1, 0.5, 0.9]
_PIPES: dict[str, Any] = {}


def _chronos_pipeline(name: str, job: jobs.Job):
    if name not in _PIPES:
        path = foundation.ensure(name, job)
        torch = torch_lib()
        job.update(stage=f"Loading {foundation.SPECS[name].label}")
        from chronos import Chronos2Pipeline

        _PIPES.clear()  # keep one model in memory
        _PIPES[name] = Chronos2Pipeline.from_pretrained(str(path), device_map="cpu", dtype=torch.float32)
    return _PIPES[name]


def _calendar_future(d: dict[str, Any], t_future: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if "time of day (sin)" in d["exo_names"]:
        tod = (t_future % 86400) / 86400
        out["time of day (sin)"], out["time of day (cos)"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)
    if "weekday (sin)" in d["exo_names"]:
        dow = ((np.floor(t_future / 86400) + 3) % 7) / 7
        out["weekday (sin)"], out["weekday (cos)"] = np.sin(2 * np.pi * dow), np.cos(2 * np.pi * dow)
    return out


def _train_chronos(job: jobs.Job, s: Session, req: ForecastReq) -> dict[str, Any]:
    """Zero-shot Chronos-2: no training - it reads each window's history (target, sensors, calendar) and predicts.

    forecast: the next H steps from the history; the sensors are past-only inputs (their future is unknown).
    softsensor: the target over the next H steps after its last measured value, from its history and the sensors measured at
    the same time (known-future inputs) - e.g. between lab samples."""
    t0 = time.time()
    forecast = req.mode == "forecast"
    cp = CHRONOS[req.preset]
    H = int(np.clip(req.horizon, 1, 1000))
    w = _windows(job, s, req, history=True, H=H, limits=(10**9, 10**9, 10**9))
    d, y, exo, seg, n = w["d"], w["y"], w["exo"], w["seg"], w["n"]
    ns, names = d["n_sensor"], d["exo_names"]
    notes = w["notes"]
    pipe = _chronos_pipeline(cp.model, job)
    n_params = int(sum(p.numel() for p in pipe.model.parameters()))

    # sensors: at most cp.max_cov, the ones most related to the target in the training period
    sensors = list(range(ns))
    if ns > cp.max_cov:
        rows = np.arange(0, w["b1"] + 1)
        yv = y[rows]

        def rel(c):
            xv = exo[rows, c]
            okr = np.isfinite(xv) & np.isfinite(yv)
            return abs(np.corrcoef(xv[okr], yv[okr])[0, 1]) if okr.sum() > 10 and np.std(xv[okr]) > 0 else 0.0

        sensors = sorted(sorted(range(ns), key=lambda c: -np.nan_to_num(rel(c)))[: cp.max_cov])
        notes.append(f"Chronos-2 used the {cp.max_cov} of {ns} sensors that are most correlated with the target (preset '{req.preset}').")
    calendar = list(range(ns, len(names)))
    cov = sensors + calendar
    segstart = np.r_[0, np.flatnonzero(np.diff(seg)) + 1][seg]
    ctx_len = cp.context

    def start_of(e: int) -> int:
        return int(max(0, e - ctx_len + 1, segstart[e]))

    def inputs(e_idx: np.ndarray, perm_cov: int | None = None, perm_own: bool = False, crop: int | None = None) -> list[dict[str, Any]]:
        """Chronos-2 inputs for windows ending at e_idx. perm_cov / perm_own take that series from another window (importance);
        crop: equal history length for all windows (so series can be swapped between them)."""
        perm = np.random.default_rng(perm_cov if perm_cov is not None else 99).permutation(len(e_idx))
        out = []
        for i, e in enumerate(e_idx):
            a = start_of(int(e)) if crop is None else int(e) - crop + 1
            j_own = e_idx[perm[i]] if perm_own else e
            item: dict[str, Any] = {"target": y[int(j_own) - (e - a):int(j_own) + 1].astype(np.float32), "past_covariates": {}}
            fut: dict[str, np.ndarray] = {}
            for c in cov:
                e_c = int(e_idx[perm[i]]) if perm_cov == c else int(e)
                item["past_covariates"][names[c]] = exo[e_c - (e - a):e_c + 1, c].astype(np.float32)
                if c in calendar or not forecast:
                    fut[names[c]] = exo[e_c + 1:e_c + H + 1, c].astype(np.float32)
            if fut:
                item["future_covariates"] = fut
            out.append(item)
        return out

    def predict(e_idx: np.ndarray, pct0: float = 0.0, pct1: float = 1.0, **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo, med, hi = [], [], []
        for i in range(0, len(e_idx), CHRONOS_BATCH):
            q, _ = pipe.predict_quantiles(inputs(e_idx[i:i + CHRONOS_BATCH], **kw), prediction_length=H, quantile_levels=QUANTILES, batch_size=CHRONOS_BATCH)
            for qi in q:
                a = qi[0].numpy()
                lo.append(a[:, 0])
                med.append(a[:, 1])
                hi.append(a[:, 2])
            job.update(pct=pct0 + (pct1 - pct0) * min(1.0, (i + CHRONOS_BATCH) / len(e_idx)))
        return np.array(med), np.array(lo), np.array(hi)

    # how many test windows fit the time budget (CPU cost grows with history length and covariates)
    per_win = CHRONOS_COST[cp.model] * (1 + len(cov) / 10) * (ctx_len / 512)
    n_test = int(np.clip(cp.budget / per_win, 40, cp.max_windows))
    te_s = thin(w["te"], n_test)
    if w["te"].size > te_s.size:
        notes.append(f"Chronos-2 predicted {te_s.size:,} of the {w['te'].size:,} test windows (evenly spaced over the test period) to keep the run short; "
                     "the baselines are scored on the same windows.")
    w["te_s"] = te_s
    job.update(stage=f"Predicting {te_s.size:,} test windows")
    pred, lo, hi = predict(te_s, 0.05, 0.75)
    actual = _actual(w, te_s)
    metrics: dict[str, Any] = {"model": _scores(pred, actual)}
    okc = np.isfinite(actual)
    metrics["model"]["interval80"] = float(np.mean((actual[okc] >= lo[okc]) & (actual[okc] <= hi[okc]))) if okc.any() else None
    base, lin_note = _baselines(w, te_s, future_sensors=not forecast)
    metrics.update(base)

    # importance: scramble one input series across windows; all windows get the same history length so series can be swapped
    importance: list[dict[str, Any]] = []
    n_imp = int(min(40, cp.imp_budget / (per_win * (len(cov) + 2))))
    avail = np.array([int(e) - start_of(int(e)) + 1 for e in te_s])
    crop = int(min(ctx_len, max(np.quantile(avail, 0.25), 8)))  # keep the 75% of windows with the longest histories
    imp_idx = thin(te_s[avail >= crop], n_imp)
    if imp_idx.size >= 8:
        job.update(stage="Input importance")
        act_i = _actual(w, imp_idx)

        def rmse(p):
            e = p - act_i
            m = np.isfinite(e)
            return float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else np.nan

        base_rmse = rmse(predict(imp_idx, 0.75, 0.78, crop=crop)[0])
        steps = len(cov) + 1
        for k, c in enumerate(cov):
            v = rmse(predict(imp_idx, 0.78 + 0.2 * k / steps, 0.78 + 0.2 * (k + 1) / steps, perm_cov=c, crop=crop)[0])
            importance.append({"name": names[c], "value": (v - base_rmse) / base_rmse, "attention": None, "calendar": c >= ns})
        v = rmse(predict(imp_idx, 0.98, 0.99, perm_own=True, crop=crop)[0])
        importance.append({"name": f"{req.target} (own history)", "value": (v - base_rmse) / base_rmse, "attention": None, "own": True})
        importance.sort(key=lambda r: -(r["value"] if np.isfinite(r["value"]) else -1))
    else:
        notes.append("Input importance was skipped to keep the run short (too many inputs for the time budget) - the Thorough preset allows more time.")

    # forecast beyond the end of the data (sensors' future unknown -> only the calendar is known ahead)
    extra: dict[str, Any] = {}
    tt, step = d["t"], d["step"]
    if forecast:
        e_last = n - 1
        a = start_of(e_last)
        if np.isfinite(y[a:]).sum() >= 4:
            t_f = tt[e_last] + step * np.arange(1, H + 1)
            item: dict[str, Any] = {"target": y[a:].astype(np.float32), "past_covariates": {names[c]: exo[a:, c].astype(np.float32) for c in cov}}
            fut = {k: v.astype(np.float32) for k, v in _calendar_future(d, t_f).items() if k in item["past_covariates"]}
            if fut:
                item["future_covariates"] = fut
            q, _ = pipe.predict_quantiles([item], prediction_length=H, quantile_levels=QUANTILES)
            qa = q[0][0].numpy()
            last_y = int(np.flatnonzero(np.isfinite(y))[-1])
            if last_y < n - 1:
                notes.append(f"The forecast ahead starts at the end of the data; the target's last value is {n - 1 - last_y:,} step(s) earlier "
                             "(Chronos-2 bridges the missing values).")
            show = slice(max(a, n - max(w["L"], 4 * H)), n)
            extra["ahead"] = {"hist_t": finite_list(tt[show], 1), "hist_y": finite_list(y[show], 6), "t": finite_list(t_f, 1),
                              "y": finite_list(qa[:, 1], 6), "lo": finite_list(qa[:, 0], 6), "hi": finite_list(qa[:, 2], 6)}

    label = foundation.SPECS[cp.model].label
    how = ("its history and the sensors' history" if forecast else "its history and the sensors measured at the same time")
    res = {
        **_common(w, req),
        "lookback": ctx_len,
        "model_info": {"name": label, "params": n_params, "trained": False, "context": ctx_len, "covariates": len(cov),
                       "architecture": f"{label}: pre-trained time-series model (no training) that predicts the target from {how}; "
                                       f"up to {ctx_len} steps of history, {len(cov)} input series, 80% prediction intervals"},
        "metrics": metrics, "baseline_notes": {"linear": lin_note}, "importance": importance, "history": [],
        "test": _test_view(w, te_s, pred, lo, hi), **extra, "notes": notes, "seconds": round(time.time() - t0, 1), "version": s.version,
    }
    return res


# ----------------------------------------------------------------------------- endpoints
@router.get("/info")
def info(horizon: int = 12, gaps: str = "auto"):
    s = current()
    tax = time_axis(s)
    fm = foundation.status()
    out: dict[str, Any] = {"torch": torch_available(), "time_col": tax.col if tax else None, "time_problem": None if tax else time_role_problem(s),
                           "targets": [c for c in s.columns_with_role("target") if s.col(c).kind == "numeric"],
                           "pretrained": {k: {**fm[c.model], "context": c.context} for k, c in CHRONOS.items()}}
    if tax:
        t = np.sort(tax.values[np.isfinite(tax.values)])
        step = typical_step(t)
        out.update(time_kind=tax.kind, in_seconds=tax.in_seconds, time_desc=tax.describe(), n=int(t.size),
                   step=step, step_text=step_text(step, tax.in_seconds) if step else None)
        if step:
            seg = np.concatenate([[0], np.cumsum(np.diff(t) > 1.5 * step)])
            seg_len = _segment_len(seg)
            spd = 86400 / step if tax.in_seconds else 0.0
            auto_gaps = _gap_mode(ForecastReq(target=""), seg)
            eff = seg_len if (gaps if gaps != "auto" else auto_gaps) == "split" else None
            out.update(segment_len=seg_len, n_segments=int(seg[-1]) + 1, calendar_possible=tax.clock, auto_gaps=auto_gaps,
                       default_lookback={m: _lookback(ForecastReq(target="", mode=m, horizon=horizon), spd, int(t.size), eff)[0] for m in ("forecast", "softsensor")})
    return out


@router.post("/train")
def train(req: ForecastReq):
    s = current()
    require(torch_available(), "The neural-network engine (PyTorch) is not available in this installation.")
    _series(s, req)  # validate early (fast) so the user gets errors immediately
    key = result_key(req.mode, req.target, req.model)

    def done(res):
        s.results[key] = res

    name = "Chronos-2" if req.model == "chronos" else "TimeXer"
    task = "forecast" if req.mode == "forecast" else "soft sensor"
    job = jobs.start("forecast", key, f"{name} {task} for {req.target}", s.id, lambda j: _train(j, s, req), on_done=done)
    return {"job": job.to_json()}


@router.get("/result")
def result(mode: str, target: str, model: str = "timexer"):
    return {"result": current().results.get(result_key(mode, target, model))}


MODULE = ModuleSpec(id="forecast", title="Time-series prediction", router=router, order=64,
                    description="Pre-trained Chronos-2 or a TimeXer Transformer: forecast a target or estimate it from sensors (soft sensor).")


# ----------------------------------------------------------------------------- LLM report
from ..core.report import ReportContext, num, pct, report_section, table  # noqa: E402

BASELINE_NAMES = {"model": "TimeXer (Transformer)", "persistence": "Persistence (last value)", "seasonal": "Same time yesterday", "linear": "Linear model (ridge)"}


@report_section("forecasting", "Time-series prediction (Chronos-2, TimeXer)", order=94)
def report_forecasting(ctx: ReportContext) -> str | None:
    s = ctx.session
    res = [v for k, v in s.results.items() if isinstance(k, str) and k.startswith("forecast:")]
    if not res:
        return None
    out = ["Time-series models in the app: TimeXer is trained on the data, Chronos-2 is a pre-trained model used without training "
           "(zero-shot). Evaluation is strictly chronological (training period → validation period → test period, no overlap of "
           "target values); scores are on the unseen test period and always compared with simple baselines."]
    for r in sorted(res, key=lambda r: (r["target"], r["mode"], r.get("model", "timexer"))):
        mi = r["model_info"]
        names = {**BASELINE_NAMES, "model": mi["name"] if mi.get("trained") is False else BASELINE_NAMES["model"]}
        chronos = mi.get("trained") is False
        H, L, stp = r["horizon"], r["lookback"], r["step"]
        def span(k: int) -> str:
            return f"{num(k * stp / 3600, 3)} h" if r.get("in_seconds", True) else f"{k} steps"

        if r["mode"] == "forecast":
            task = (f"forecast the next {H} step(s) (up to {span(H)} ahead) of `{r['target']}` from its own last {L} steps "
                    f"({span(L)}) and the sensors")
        elif chronos:
            task = (f"estimate `{r['target']}` over the {H} step(s) (up to {span(H)}) after its last measured value, from its own history and "
                    "the sensors measured at the same time (soft sensor between measurements)")
        else:
            task = f"estimate `{r['target']}` at each time point from the last {L} steps ({span(L)}) of the sensors only (soft sensor)"
        title = "Forecast" if r["mode"] == "forecast" else "Soft sensor"
        out += ["", f"### {title} ({names['model']}): `{r['target']}`", "", f"- Task: {task}; sampling interval {r['step_text']}."]
        if chronos:
            out.append(f"- Model: {mi['architecture']}; {mi['params']:,} parameters; used without training; {r['seconds']} s.")
        else:
            out.append(f"- Model: {mi['architecture']}; {mi['params']:,} parameters; stopped after {mi['epochs']} epochs (best {mi['best_epoch']}); {r['seconds']} s.")
        nw = r["n_windows"]
        cal = ", plus calendar features" if len(r["exo"]) > r["n_sensors"] else ""
        out.append(f"- Windows: {nw['train']:,} training, {nw['val']:,} validation, {nw['test']:,} test. "
                   f"Inputs: {len(r['exo'])} exogenous series ({r['n_sensors']} sensors{cal}).")
        if r.get("version") != s.version:
            out.append("- Note: computed with earlier dataset settings.")
        rows = []
        pers = r["metrics"].get("persistence", {}).get("rmse")
        for k, m in r["metrics"].items():
            skill = (1 - m["rmse"] / pers) if pers and m.get("rmse") is not None and k != "persistence" else None
            rows.append([names.get(k, k), num(m["rmse"]), num(m["mae"]), num(m["r2"], 3), pct(skill) if skill is not None else "–"])
        out += ["", table(["Model", "RMSE (test)", "MAE (test)", "R² (test)", "Skill vs persistence"], rows)]
        mm = r["metrics"]["model"]
        others = {k: v["rmse"] for k, v in r["metrics"].items() if k != "model" and v.get("rmse") is not None}
        if others and mm.get("rmse") is not None:
            best_k = min(others, key=others.get)
            short = "Chronos-2" if chronos else "TimeXer"
            if mm["rmse"] < others[best_k]:
                out.append(f"\n{short} is the most accurate model on the test period.")
            else:
                out.append(f"\n{short} does **not** beat the best baseline ({names.get(best_k, best_k)}) - the simpler model is preferable here.")
        if mm.get("interval80") is not None:
            out.append(f"Its 80% prediction intervals contained {pct(mm['interval80'])} of the test values (well calibrated near 80%).")
        if H > 1 and mm["rmse_h"][0] is not None:
            out.append(f"Error growth over the horizon: RMSE {num(mm['rmse_h'][0])} one step ahead → {num(mm['rmse_h'][-1])} {H} steps ahead.")
        imp = [i for i in r["importance"] if i["value"] and i["value"] > 0][: ctx.cap(8, 15)]
        if imp:
            out.append("\n**What the model relies on** (increase in test RMSE when the series is scrambled across windows; attention = average "
                       "cross-attention weight of the target's global token on that series):\n")
            irow = [[f"`{i['name']}`", pct(i["value"]), num(i["attention"], 2) if i.get("attention") is not None else "–"] for i in imp]
            out.append(table(["Input series", "RMSE increase", "Attention"], irow))
        if r.get("ahead"):
            a = r["ahead"]
            start = pd.Timestamp(a["hist_t"][-1] * 1e9).strftime("%Y-%m-%d %H:%M") if r.get("time_kind", "datetime") == "datetime" else f"{r['time_col']} = {a['hist_t'][-1]:g}"
            out.append(f"\nForecast beyond the data (from {start}): {num(a['y'][0])} after one step → {num(a['y'][-1])} after {H} steps "
                       f"(last observed value {num(a['hist_y'][-1])}).")
        ctx.facts.setdefault("time_series_models", []).append({
            "target": r["target"], "mode": r["mode"], "model": names["model"], "horizon": H, "lookback": L, "step_seconds": stp,
            "metrics": {k: {m: v.get(m) for m in ("rmse", "mae", "r2")} for k, v in r["metrics"].items()},
            "importance": {i["name"]: i["value"] for i in r["importance"][:15]},
        })
    return "\n".join(out)
