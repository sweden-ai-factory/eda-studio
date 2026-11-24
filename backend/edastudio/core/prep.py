"""Build analysis-ready matrices from a :class:`Session`.

``model_matrix(session)`` returns a :class:`MVData`: the scaled X block that
multivariate methods fit on, plus the (scaled) target block that is either part
of X (``include_targets=True``) or kept aside for passive projection.
The result is cached per configuration version, so every module shares the
same preprocessing and new modules get it for free.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .errors import UserError
from .session import Session

MAX_ONEHOT_LEVELS = 60


@dataclass
class VarInfo:
    name: str
    role: str  # 'feature' | 'onehot' | 'target'
    source: str  # original column


@dataclass
class MVData:
    X: np.ndarray  # scaled, no NaN (rows x vars)
    variables: list[VarInfo]
    rows: np.ndarray  # positional indices into session.df
    center: np.ndarray
    scale: np.ndarray
    Y: np.ndarray  # scaled targets kept aside (may contain NaN); empty if none / included
    y_vars: list[VarInfo]
    Y_raw: np.ndarray  # unscaled targets (NaN possible) aligned with rows
    y_center: np.ndarray
    y_scale: np.ndarray
    warnings: list[str] = field(default_factory=list)
    scaling: str = "uv"

    @property
    def names(self) -> list[str]:
        return [v.name for v in self.variables]

    @property
    def roles(self) -> list[str]:
        return [v.role for v in self.variables]


def _onehot(session: Session, col: str, drop_first: bool) -> tuple[pd.DataFrame, list[str]]:
    lab = session.labels(col, max_levels=MAX_ONEHOT_LEVELS)
    levels = session.level_order(lab)
    levels = [lv for lv in levels if lv != "(missing)"]
    if drop_first and len(levels) > 1:
        levels = levels[1:]
    arr = lab.to_numpy()
    data = {f"{col}={lv}": (arr == lv).astype(float) for lv in levels}
    missing = arr == "(missing)"
    frame = pd.DataFrame(data)
    if missing.any():
        frame.loc[missing, :] = np.nan
    return frame, list(data)


def feature_frame(session: Session, include_targets: bool) -> tuple[pd.DataFrame, list[VarInfo], pd.DataFrame, list[VarInfo], list[str]]:
    """Unscaled numeric features (+ one-hot) and targets over *all* rows."""
    warnings: list[str] = []
    cfg = session.config
    blocks: dict[str, np.ndarray] = {}
    infos: list[VarInfo] = []
    t_blocks: dict[str, np.ndarray] = {}
    t_infos: list[VarInfo] = []

    for c in session.df.columns:
        cc = cfg.columns[c]
        if cc.role in ("feature", "target"):
            if cc.kind in ("numeric", "datetime"):
                v = session.numeric(c, transformed=True)
                if cc.role == "target":
                    t_blocks[c] = v
                    t_infos.append(VarInfo(c, "target", c))
                else:
                    blocks[c] = v
                    infos.append(VarInfo(c, "feature", c))
            elif cc.kind in ("categorical", "text") and not cc.onehot:
                warnings.append(f"'{c}' is categorical - enable one-hot encoding to use it in models (skipped).")
        if cc.onehot and cc.kind in ("categorical", "text") and cc.role != "excluded":
            frame, names = _onehot(session, c, cfg.onehot_drop_first)
            for n in names:
                if cc.role == "target":
                    t_blocks[n] = frame[n].to_numpy()
                    t_infos.append(VarInfo(n, "target", c))
                else:
                    blocks[n] = frame[n].to_numpy()
                    infos.append(VarInfo(n, "onehot", c))

    X = pd.DataFrame(blocks, index=session.df.index)
    Y = pd.DataFrame(t_blocks, index=session.df.index)
    if include_targets and len(t_infos):
        X = pd.concat([X, Y], axis=1)
        infos = infos + t_infos
        Y = pd.DataFrame(index=session.df.index)
        t_infos = []
    return X, infos, Y, t_infos, warnings


def _scale_params(X: np.ndarray, scaling: str) -> tuple[np.ndarray, np.ndarray]:
    center = np.nanmean(X, axis=0) if scaling != "none" else np.zeros(X.shape[1])
    sd = np.nanstd(X, axis=0, ddof=1) if X.shape[0] > 1 else np.ones(X.shape[1])
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    if scaling == "uv":
        scale = sd
    elif scaling == "pareto":
        scale = np.sqrt(sd)
    else:
        scale = np.ones(X.shape[1])
    return np.nan_to_num(center), scale


def model_matrix(session: Session, include_targets: bool | None = None, min_vars: int = 2) -> MVData:
    if include_targets is None:
        include_targets = session.config.include_targets
    key = ("mv", include_targets, session.version)
    if key not in session.cache:
        session.cache[key] = _build_matrix(session, include_targets)
    mv = session.cache[key]
    if len(mv.variables) < min_vars:
        raise UserError(
            f"At least {min_vars} usable numeric variables are needed (found {len(mv.variables)}).",
            "Mark more columns as 'Feature' in Dataset setup (or one-hot encode categorical ones).",
        )
    return mv


def _build_matrix(session: Session, include_targets: bool) -> MVData:
    cfg = session.config
    X, infos, Y, t_infos, warnings = feature_frame(session, include_targets)
    rows = session.active_rows()
    if rows.size == 0:
        raise UserError("All rows are filtered out.", "Relax the row filters in Dataset setup.")
    X = X.iloc[rows]
    Y = Y.iloc[rows]

    if X.shape[1] == 0:
        raise UserError(
            "No numeric variables are marked as features.",
            "In Dataset setup, set the role of numeric columns to 'Feature' (or one-hot encode categorical ones).",
        )
    # drop columns that are mostly missing or constant
    miss = X.isna().mean().to_numpy()
    too_missing = miss > cfg.max_missing_col
    if too_missing.any():
        names = [infos[i].name for i in np.flatnonzero(too_missing)]
        warnings.append(f"{len(names)} variable(s) with >{cfg.max_missing_col:.0%} missing values ignored: {', '.join(names[:6])}{'…' if len(names) > 6 else ''}")
    keep = ~too_missing
    Xv = np.array(X.to_numpy(dtype=float), copy=True)
    with np.errstate(all="ignore"):
        sd = np.nanstd(Xv, axis=0)
    const = ~(np.isfinite(sd) & (sd > 1e-12))
    const &= keep
    if const.any():
        names = [infos[i].name for i in np.flatnonzero(const)]
        warnings.append(f"{len(names)} constant variable(s) ignored: {', '.join(names[:6])}{'…' if len(names) > 6 else ''}")
    keep &= ~const
    Xv = Xv[:, keep]
    infos = [v for v, k in zip(infos, keep) if k]
    if not infos:
        raise UserError("All feature variables are constant or mostly missing.", "Check the Data health notes in Dataset setup.")
    Yv = np.array(Y.to_numpy(dtype=float), copy=True) if Y.shape[1] else np.empty((len(rows), 0))

    # missing values
    nan_mask = np.isnan(Xv)
    if nan_mask.any():
        if cfg.missing == "drop_rows":
            ok = ~nan_mask.any(axis=1)
            dropped = int((~ok).sum())
            if ok.sum() < 3:
                raise UserError("Too few complete rows after dropping rows with missing values.", "Switch missing value handling to 'impute median'.")
            Xv, Yv, rows = Xv[ok], Yv[ok], rows[ok]
            warnings.append(f"{dropped} row(s) with missing values dropped.")
        else:
            fill = np.nanmedian(Xv, axis=0) if cfg.missing == "median" else np.nanmean(Xv, axis=0)
            idx = np.where(nan_mask)
            Xv[idx] = np.take(fill, idx[1])
            warnings.append(f"{int(nan_mask.sum())} missing value(s) imputed with the column {cfg.missing}.")

    center, scale = _scale_params(Xv, cfg.scaling)
    Xs = (Xv - center) / scale
    if Yv.shape[1]:
        yc, ys = _scale_params(Yv, cfg.scaling)
        Ys = (Yv - yc) / ys
    else:
        yc, ys, Ys = np.zeros(0), np.ones(0), Yv
    mv = MVData(
        X=Xs, variables=infos, rows=rows, center=center, scale=scale, Y=Ys, y_vars=t_infos, Y_raw=Yv,
        y_center=yc, y_scale=ys, warnings=warnings, scaling=cfg.scaling,
    )
    return mv


def target_block(session: Session, targets: list[str]) -> tuple[np.ndarray, list[VarInfo]]:
    """Raw (transformed) target values over all rows, one-hot expanded if categorical."""
    cols: list[np.ndarray] = []
    infos: list[VarInfo] = []
    for t in targets:
        cc = session.col(t)
        if cc.kind in ("numeric", "datetime"):
            cols.append(session.numeric(t, transformed=True))
            infos.append(VarInfo(t, "target", t))
        else:
            frame, names = _onehot(session, t, False)
            for n in names:
                cols.append(frame[n].to_numpy())
                infos.append(VarInfo(n, "target", t))
    if not cols:
        return np.empty((session.n_rows, 0)), []
    return np.column_stack(cols), infos


def display_sample(n: int, max_points: int, seed: int = 0) -> np.ndarray:
    """Positions (0..n-1) to display; all if n <= max_points, else a fixed random subset."""
    if n <= max_points:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_points, replace=False))
