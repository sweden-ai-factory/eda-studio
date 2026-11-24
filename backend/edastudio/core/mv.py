"""Shared multivariate machinery.

* :func:`fit_pca` - PCA with SIMCA-style diagnostics (R2X, cross-validated Q2,
  Hotelling T2, DModX) and passive projection of targets.
* :class:`Embedding` - any 2-D/k-D map of observations (PCA scores, PLS scores,
  t-SNE ...). Modules register their result with :func:`store_embedding`, which
  gives them lasso-selection, coloring and group contributions for free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats as sps
from sklearn.decomposition import PCA

from .errors import UserError
from .prep import MVData, display_sample, model_matrix
from .session import Session

MAX_DISPLAY = 60000
CV_MAX_ROWS = 4000


# ----------------------------------------------------------------------------- embeddings
@dataclass
class Embedding:
    key: str
    title: str
    coords: np.ndarray  # (n_model_rows, k)
    rows: np.ndarray  # positional rows into session.df
    axes: list[str]
    version: int
    display: np.ndarray  # positions into coords that are sent to the UI
    extra: dict[str, Any] = field(default_factory=dict)


def store_embedding(session: Session, emb: Embedding) -> None:
    session.results[f"emb:{emb.key}"] = emb


def get_embedding(session: Session, key: str) -> Embedding:
    emb = session.results.get(f"emb:{key}")
    if emb is None:
        raise UserError("Run the model first.", status=409)
    if emb.version != session.version:
        raise UserError("The dataset settings changed since this model was run.", "Press Run to refit the model.", status=409)
    return emb


# ----------------------------------------------------------------------------- PCA
@dataclass
class PCAModel:
    mv: MVData
    n_comp: int
    scores: np.ndarray  # (n, A)
    loadings: np.ndarray  # (m, A)
    eig: np.ndarray  # score variances
    r2x: np.ndarray
    q2: np.ndarray | None  # cumulative Q2 per component
    t2: np.ndarray
    dmodx: np.ndarray
    spe: np.ndarray
    y_loadings: np.ndarray  # passive targets (k, A)
    r2vx: np.ndarray  # per-variable cumulative explained variance
    y_r2: np.ndarray
    version: int
    mean_: np.ndarray


def _press_cv(X: np.ndarray, A: int, folds: int = 7, seed: int = 0) -> np.ndarray:
    """Cumulative Q2 for 1..A components using element-wise (ekf) cross validation.

    For every held-out row and variable j the scores are estimated from the other
    variables only, which avoids the optimistic bias of plain row-wise CV. Uses the
    closed form pred_j = (x P P_j - x_j h_j) / (1 - h_j) with h_j = |p_j|^2.
    """
    n = X.shape[0]
    if n > CV_MAX_ROWS:
        X = X[np.random.default_rng(seed).choice(n, CV_MAX_ROWS, replace=False)]
        n = CV_MAX_ROWS
    folds = int(min(folds, n))
    if folds < 2:
        return np.full(A, np.nan)
    fold_id = np.random.default_rng(seed).permutation(n) % folds
    press = np.zeros(A)
    ss = 0.0
    for f in range(folds):
        tr, te = X[fold_id != f], X[fold_id == f]
        if tr.shape[0] <= A:
            return np.full(A, np.nan)
        mu = tr.mean(axis=0)
        trc, tec = tr - mu, te - mu
        _, _, vt = np.linalg.svd(trc, full_matrices=False)
        P = vt[:A].T  # m x A
        ss += float(np.sum(tec ** 2))
        for a in range(1, A + 1):
            Pa = P[:, :a]
            h = np.sum(Pa ** 2, axis=1)  # m
            B = tec @ Pa  # n x a
            BP = B @ Pa.T  # n x m
            denom = np.clip(1 - h, 1e-6, None)
            pred = (BP - tec * h) / denom
            press[a - 1] += float(np.sum((tec - pred) ** 2))
    return 1 - press / ss if ss > 0 else np.full(A, np.nan)


def fit_pca(session: Session, n_comp: int | None = None, include_targets: bool | None = None, cv: bool = True) -> PCAModel:
    mv = model_matrix(session, include_targets)
    X = mv.X
    n, m = X.shape
    if n < 3:
        raise UserError("PCA needs at least 3 observations.")
    a_max = int(min(m, n - 1, 20))
    A = int(min(n_comp or min(10, a_max), a_max))
    A = max(A, 1)
    solver = "full" if min(n, m) < 500 else "randomized"
    pca = PCA(n_components=A, svd_solver=solver, random_state=0)
    T = pca.fit_transform(X)
    P = pca.components_.T  # m x A
    # sign convention: largest absolute loading positive (stable plots across refits)
    signs = np.sign(P[np.argmax(np.abs(P), axis=0), np.arange(A)])
    signs[signs == 0] = 1
    P *= signs
    T *= signs
    eig = T.var(axis=0, ddof=1)
    Xc = X - pca.mean_
    ss_tot = float(np.sum(Xc ** 2))
    r2x = np.sum(T ** 2, axis=0) / ss_tot if ss_tot > 0 else np.zeros(A)  # loadings are orthonormal
    q2 = _press_cv(X, A) if cv else None
    # Hotelling T2 over all A components
    t2 = np.sum(T ** 2 / eig, axis=1)
    # residuals -> SPE and DModX (chunked to keep memory bounded)
    spe = np.empty(n)
    ss_var_res = np.zeros(m)
    step = max(1, int(2e6 // max(m, 1)))
    for a0 in range(0, n, step):
        E = Xc[a0:a0 + step] - T[a0:a0 + step] @ P.T
        spe[a0:a0 + step] = np.sum(E ** 2, axis=1)
        ss_var_res += np.sum(E ** 2, axis=0)
    dof_var = max(m - A, 1)
    s_i = np.sqrt(spe / dof_var)
    s0 = np.sqrt(np.sum(spe) / (max(n - A - 1, 1) * dof_var))
    dmodx = s_i / s0 if s0 > 0 else np.zeros(n)
    ss_var = np.sum(Xc ** 2, axis=0)
    r2vx = 1 - ss_var_res / np.where(ss_var > 0, ss_var, 1)
    # passive projection of targets: p_y = Y't / t't (identical formula to active loadings)
    y_load = np.zeros((len(mv.y_vars), A))
    y_r2 = np.zeros(len(mv.y_vars))
    for k in range(len(mv.y_vars)):
        y = mv.Y[:, k]
        ok = np.isfinite(y)
        if ok.sum() < 3:
            continue
        yc = y[ok] - y[ok].mean()
        Tk = T[ok]
        y_load[k] = (yc @ Tk) / np.sum(Tk ** 2, axis=0)
        fit = Tk @ y_load[k]
        y_r2[k] = 1 - np.sum((yc - fit) ** 2) / max(np.sum(yc ** 2), 1e-12)
    model = PCAModel(
        mv=mv, n_comp=A, scores=T, loadings=P, eig=eig, r2x=np.asarray(r2x), q2=q2, t2=t2, dmodx=dmodx, spe=spe,
        y_loadings=y_load, r2vx=r2vx, y_r2=y_r2, version=session.version, mean_=pca.mean_,
    )
    return model


def t2_limit(n: int, A: int, alpha: float = 0.95) -> float:
    if n - A <= 0:
        return float("nan")
    return float(A * (n - 1) * (n + 1) / (n * (n - A)) * sps.f.ppf(alpha, A, n - A))


def dmodx_limit(n: int, m: int, A: int, alpha: float = 0.95) -> float:
    d1 = max(m - A, 1)
    d2 = max((n - A - 1) * (m - A), 1)
    return float(np.sqrt(sps.f.ppf(alpha, d1, d2)))


def ellipse(eig_a: float, eig_b: float, n: int, alpha: float = 0.95, npts: int = 120) -> dict[str, list[float]]:
    lim = t2_limit(n, 2, alpha)
    th = np.linspace(0, 2 * np.pi, npts)
    return {"x": (np.sqrt(lim * eig_a) * np.cos(th)).tolist(), "y": (np.sqrt(lim * eig_b) * np.sin(th)).tolist()}


def pca_embedding(session: Session, model: PCAModel) -> Embedding:
    disp = display_sample(model.scores.shape[0], MAX_DISPLAY)
    return Embedding(
        key="pca", title="PCA scores", coords=model.scores, rows=model.mv.rows,
        axes=[f"PC{i + 1}" for i in range(model.n_comp)], version=model.version, display=disp,
        extra={"model": model},
    )


def cached_pca(session: Session, n_comp: int | None = None, include_targets: bool | None = None) -> PCAModel:
    """Reuse the last PCA if it is still valid and has enough components, else refit."""
    emb = session.results.get("emb:pca")
    want_targets = session.config.include_targets if include_targets is None else include_targets
    if emb is not None and emb.version == session.version:
        m: PCAModel = emb.extra["model"]
        has_targets = any(v.role == "target" for v in m.mv.variables)
        if (n_comp is None or m.n_comp >= n_comp) and (has_targets == want_targets or not (m.mv.y_vars or has_targets)):
            return m
    model = fit_pca(session, n_comp, include_targets, cv=False)
    store_embedding(session, pca_embedding(session, model))
    return model


# ----------------------------------------------------------------------------- contributions
def group_contribution(
    model: PCAModel, group_pos: np.ndarray, ref_pos: np.ndarray, comps: list[int], method: str,
) -> dict[str, Any]:
    """Which variables drive the difference between a group and a reference set of observations.

    method = 'weighted' : scaled mean difference x loading-weighted score distance
                          (sums to the T2 distance between the two group means in the chosen components)
             'difference': mean difference in scaled units (auto-scaled: standard deviations)
             'effect'    : Cohen's d with Welch t-test p-values
    """
    mv = model.mv
    X = mv.X
    names = [v.name for v in mv.variables] + [v.name for v in mv.y_vars]
    roles = [v.role for v in mv.variables] + ["target"] * len(mv.y_vars)
    Xg, Xr = X[group_pos], X[ref_pos]
    diff = Xg.mean(axis=0) - Xr.mean(axis=0)
    if mv.y_vars:
        Yg, Yr = mv.Y[group_pos], mv.Y[ref_pos]
        ydiff = np.nanmean(Yg, axis=0) - np.nanmean(Yr, axis=0)
    else:
        ydiff = np.zeros(0)
    if method == "weighted":
        comps = [c for c in comps if 0 <= c < model.n_comp] or [0, 1][: model.n_comp]
        P = model.loadings[:, comps]
        Py = model.y_loadings[:, comps] if mv.y_vars else np.zeros((0, len(comps)))
        d_scores = model.scores[group_pos][:, comps].mean(axis=0) - model.scores[ref_pos][:, comps].mean(axis=0)
        w = d_scores / model.eig[comps]
        val = diff * (P @ w)
        yval = ydiff * (Py @ w) if mv.y_vars else ydiff
        values = np.concatenate([val, yval])
        pvals = [None] * len(values)
        unit = "Contribution to T² distance"
    elif method == "effect":
        values, pvals = [], []
        full = [X[:, j] for j in range(X.shape[1])] + [mv.Y[:, k] for k in range(len(mv.y_vars))]
        for col in full:
            a, b = col[group_pos], col[ref_pos]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if a.size < 2 or b.size < 2:
                values.append(np.nan)
                pvals.append(None)
                continue
            sp = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
            values.append((a.mean() - b.mean()) / sp if sp > 0 else 0.0)
            p = sps.ttest_ind(a, b, equal_var=False).pvalue
            pvals.append(float(p) if np.isfinite(p) else None)
        values = np.asarray(values, dtype=float)
        unit = "Effect size (Cohen's d)"
    else:
        values = np.concatenate([diff, ydiff])
        pvals = [None] * len(values)
        unit = "Mean difference (scaled units)"
    return {"names": names, "roles": roles, "values": values, "p": pvals, "unit": unit}
