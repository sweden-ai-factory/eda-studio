"""Principal Component Analysis with SIMCA-style diagnostics."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from ..core.jsonresp import finite_list
from ..core.mv import dmodx_limit, fit_pca, pca_embedding, store_embedding, t2_limit
from ..core.registry import ModuleSpec
from ..core.session import current

router = APIRouter()


class PCAReq(BaseModel):
    n_comp: int | None = None
    include_targets: bool | None = None
    cv: bool = True


@router.post("/run")
def run(req: PCAReq):
    s = current()
    model = fit_pca(s, req.n_comp, req.include_targets, cv=req.cv)
    emb = pca_embedding(s, model)
    store_embedding(s, emb)
    mv = model.mv
    n, m = mv.X.shape
    A = model.n_comp
    T, P = model.scores, model.loadings

    # correlation loadings (comparable for active and passive variables)
    sd_t = np.sqrt(model.eig)
    Xc = mv.X - model.mean_
    sd_x = Xc.std(axis=0, ddof=1)
    corr = (Xc.T @ T) / (n - 1) / np.outer(np.where(sd_x > 0, sd_x, 1), sd_t)
    variables = []
    for j, v in enumerate(mv.variables):
        variables.append({
            "name": v.name, "role": v.role, "source": v.source, "passive": False,
            "p": finite_list(P[j], 6), "corr": finite_list(corr[j], 5), "r2": float(model.r2vx[j]),
        })
    for k, v in enumerate(mv.y_vars):
        y = mv.Y[:, k]
        ok = np.isfinite(y)
        yc = y[ok] - y[ok].mean()
        sy = yc.std(ddof=1) if ok.sum() > 1 else 1.0
        cy = (yc @ T[ok]) / max(ok.sum() - 1, 1) / (sy * sd_t) if sy > 0 else np.zeros(A)
        variables.append({
            "name": v.name, "role": "target", "source": v.source, "passive": True,
            "p": finite_list(model.y_loadings[k], 6), "corr": finite_list(cy, 5), "r2": float(model.y_r2[k]),
        })

    disp = emb.display
    rows = mv.rows[disp]
    r2x_cum = np.cumsum(model.r2x)
    q2 = model.q2
    # component suggestion: stop when Q2 no longer improves by > 1 %
    suggest = A
    if q2 is not None and np.all(np.isfinite(q2)):
        suggest = 1
        for a in range(1, A):
            if q2[a] - q2[a - 1] > 0.01:
                suggest = a + 1
            else:
                break
    return {
        "summary": {
            "n_obs": int(n), "n_vars": int(m), "n_comp": A, "scaling": mv.scaling,
            "r2x": finite_list(model.r2x, 5), "r2x_cum": finite_list(r2x_cum, 5),
            "q2_cum": finite_list(q2, 5) if q2 is not None else None,
            "eig": finite_list(model.eig, 6), "suggested": int(suggest),
            "include_targets": any(v.role == "target" for v in mv.variables),
            "n_passive": len(mv.y_vars), "warnings": mv.warnings,
            "n_display": int(disp.size), "sampled": bool(disp.size < n),
        },
        "variables": variables,
        "scores": {
            "rows": rows.tolist(), "coords": finite_list(T[disp], 5),
            "t2": finite_list(model.t2[disp], 4), "dmodx": finite_list(model.dmodx[disp], 4),
            "labels": s.obs_labels(rows),
        },
        "limits": {
            "t2_95": t2_limit(n, A, 0.95), "t2_99": t2_limit(n, A, 0.99),
            "t2_2_95": t2_limit(n, 2, 0.95), "t2_2_99": t2_limit(n, 2, 0.99),
            "dmodx_95": dmodx_limit(n, m, A, 0.95), "dmodx_99": dmodx_limit(n, m, A, 0.99),
        },
        "outliers": {
            "t2_99": int(np.sum(model.t2 > t2_limit(n, A, 0.99))),
            "dmodx_99": int(np.sum(model.dmodx > dmodx_limit(n, m, A, 0.99))),
            "either_99": int(np.sum((model.t2 > t2_limit(n, A, 0.99)) | (model.dmodx > dmodx_limit(n, m, A, 0.99)))),
            "t2_95": int(np.sum(model.t2 > t2_limit(n, A, 0.95))),
            "dmodx_95": int(np.sum(model.dmodx > dmodx_limit(n, m, A, 0.95))),
            "either_95": int(np.sum((model.t2 > t2_limit(n, A, 0.95)) | (model.dmodx > dmodx_limit(n, m, A, 0.95)))),
        },
        "version": model.version,
    }


MODULE = ModuleSpec(id="pca", title="PCA", router=router, order=30, description="Principal component analysis: scores, loadings, diagnostics.")
