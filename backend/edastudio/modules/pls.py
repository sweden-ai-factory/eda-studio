"""Partial least squares regression of the target variables on the features."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.cross_decomposition import PLSRegression
from typing import Literal

from ..core.cv import make_plan
from ..core.errors import UserError, require
from ..core.jsonresp import finite_list
from ..core.mv import Embedding, store_embedding
from ..core.prep import _scale_params, display_sample, model_matrix, target_block
from ..core.registry import ModuleSpec
from ..core.sampling import random_subset
from ..core.session import current

router = APIRouter()

CV_MAX = 20000
DISPLAY_MAX = 20000


class PLSReq(BaseModel):
    targets: list[str] | None = None
    n_comp: int | None = None  # None -> chosen by cross validation
    folds: int = 7
    cv: Literal["auto", "random", "time", "group"] = "auto"
    cv_group: str | None = None


def _pls(A: int) -> PLSRegression:
    return PLSRegression(n_components=A, scale=False, max_iter=1000, tol=1e-7)


@router.post("/run")
def run(req: PLSReq):
    s = current()
    targets = req.targets or s.columns_with_role("target")
    require(len(targets) > 0, "No target variables defined.",
            "In Dataset setup, give one or more columns the role 'Target' to use PLS regression.")
    mv = model_matrix(s, include_targets=False)
    Yall, yinfo = target_block(s, targets)
    require(len(yinfo) > 0, "The chosen targets have no usable values.")
    Yraw = Yall[mv.rows]
    ok = np.all(np.isfinite(Yraw), axis=1)
    require(ok.sum() >= 5, "Too few observations with complete target values.")
    X = mv.X[ok]
    Yr = Yraw[ok]
    rows = mv.rows[ok]
    notes = list(mv.warnings)
    if (~ok).sum():
        notes.append(f"{int((~ok).sum())} observation(s) without target values were left out.")
    ysd = Yr.std(axis=0)
    const_y = ysd <= 0
    require(not const_y.all(), "The target variable(s) are constant.")
    if const_y.any():
        notes.append("Constant target(s) ignored: " + ", ".join(v.name for v, c in zip(yinfo, const_y) if c))
        Yr = Yr[:, ~const_y]
        yinfo = [v for v, c in zip(yinfo, const_y) if not c]
    yc, ys = _scale_params(Yr, mv.scaling)
    Y = (Yr - yc) / ys
    n, m = X.shape
    k = Y.shape[1]
    a_max = int(max(1, min(10, m, n - 2)))

    # ---- cross validation (on a subsample for very large data)
    cvi = random_subset(n, CV_MAX, 3)
    Xcv, Ycv = X[cvi], Y[cvi]
    folds = int(np.clip(req.folds, 2, min(10, Xcv.shape[0])))
    plan = make_plan(s, rows[cvi], folds, req.cv, req.cv_group)
    folds = len(plan.folds)
    s.results["pls:cv"] = {"cv": req.cv, "cv_group": req.cv_group}  # the LLM report validates PLS the same way
    press = np.zeros((a_max, k))
    cv_pred = np.zeros((a_max, Xcv.shape[0], k))
    for tr, te in plan.folds:
        a_fold = int(min(a_max, len(tr) - 1, m))
        pl = _pls(a_fold).fit(Xcv[tr], Ycv[tr])
        xm, ym = Xcv[tr].mean(axis=0), Ycv[tr].mean(axis=0)
        R, C = pl.x_rotations_, pl.y_loadings_
        Xte = Xcv[te] - xm
        for a in range(1, a_max + 1):
            aa = min(a, a_fold)
            pred = Xte @ R[:, :aa] @ C[:, :aa].T + ym
            cv_pred[a - 1, te] = pred
            press[a - 1] += np.sum((Ycv[te] - pred) ** 2, axis=0)
    ss_y_cv = np.sum((Ycv - Ycv.mean(axis=0)) ** 2, axis=0)
    q2_per_y = 1 - press / np.where(ss_y_cv > 0, ss_y_cv, 1)
    q2_cum = 1 - press.sum(axis=1) / max(ss_y_cv.sum(), 1e-12)
    if req.n_comp:
        A = int(np.clip(req.n_comp, 1, a_max))
    else:
        A = 1
        for a in range(1, a_max):
            if q2_cum[a] - q2_cum[a - 1] > 0.01:
                A = a + 1
            else:
                break

    # ---- final model
    pl = _pls(A).fit(X, Y)
    T, U = pl.x_scores_, pl.y_scores_
    W, P, C, R = pl.x_weights_, pl.x_loadings_, pl.y_loadings_, pl.x_rotations_
    coef = R @ C.T  # m x k (scaled units)
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    ssx, ssy = float(np.sum(Xc ** 2)), float(np.sum(Yc ** 2))
    tt = np.sum(T ** 2, axis=0)
    r2x = tt * np.sum(P ** 2, axis=0) / ssx
    ssy_a = tt * np.sum(C ** 2, axis=0)
    r2y = ssy_a / ssy
    wn = W / np.linalg.norm(W, axis=0)
    vip = np.sqrt(m * (wn ** 2 @ ssy_a) / ssy_a.sum())
    fitted_s = pl.predict(X)
    fitted = fitted_s * ys + yc
    cvp = cv_pred[A - 1] * ys + yc
    y_orig_cv = Yr[cvi]
    per_y = []
    for j, v in enumerate(yinfo):
        res = Yr[:, j] - fitted[:, j]
        res_cv = y_orig_cv[:, j] - cvp[:, j]
        ssj = np.sum((Yr[:, j] - Yr[:, j].mean()) ** 2)
        per_y.append({
            "name": v.name, "source": v.source,
            "r2": float(1 - np.sum(res ** 2) / ssj) if ssj > 0 else None,
            "q2": float(q2_per_y[A - 1, j]),
            "rmsee": float(np.sqrt(np.mean(res ** 2))), "rmsecv": float(np.sqrt(np.mean(res_cv ** 2))),
            "coef": finite_list(coef[:, j], 6),
            "coef_raw": finite_list(coef[:, j] * ys[j] / mv.scale, 8),
        })
    # ---- display payloads
    disp = display_sample(n, DISPLAY_MAX)
    cdisp = display_sample(cvi.size, DISPLAY_MAX, 1)
    drows = rows[disp]
    obs_pred = {
        "observed": finite_list(Yr[disp], 6), "fitted": finite_list(fitted[disp], 6),
        "cv_observed": finite_list(y_orig_cv[cdisp], 6), "cv_pred": finite_list(cvp[cdisp], 6),
        "cv_rows": rows[cvi[cdisp]].tolist(),
    }
    emb = Embedding(key="pls", title="PLS scores", coords=T, rows=rows, axes=[f"t{i + 1}" for i in range(A)],
                    version=s.version, display=disp)
    store_embedding(s, emb)
    xvars = [{"name": v.name, "role": v.role, "source": v.source} for v in mv.variables]
    return {
        "summary": {
            "n_obs": int(n), "n_x": int(m), "n_y": int(k), "n_comp": A, "a_max": a_max, "scaling": mv.scaling,
            "r2x": finite_list(r2x, 5), "r2y": finite_list(r2y, 5),
            "r2x_cum": finite_list(np.cumsum(r2x), 5), "r2y_cum": finite_list(np.cumsum(r2y), 5),
            "q2_cum_all": finite_list(q2_cum, 5), "q2_cum": finite_list(q2_cum[:A], 5),
            "cv_folds": folds, "cv_desc": plan.desc, "cv_scheme": plan.scheme, "cv_rows": int(cvi.size), "auto": req.n_comp is None, "notes": notes,
        },
        "x_vars": xvars, "y_vars": per_y, "vip": finite_list(vip, 5),
        "weights": {"wstar": finite_list(R, 6), "c": finite_list(C, 6)},
        "scores": {"t": finite_list(T[disp], 5), "u": finite_list(U[disp], 5), "rows": drows.tolist(), "labels": s.obs_labels(drows)},
        "pred": obs_pred,
        "version": s.version,
    }


MODULE = ModuleSpec(id="pls", title="PLS regression", router=router, order=60, description="Predict targets from features with PLS.")
