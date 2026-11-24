"""Clustering: k-means (with elbow / silhouette scan), DBSCAN and HDBSCAN.

Clusters are found either on the first principal components ("pcs") or on all
preprocessed variables ("variables" - the same centred/scaled matrix PCA uses);
results are always displayed in the PCA score space.
Cluster labels are written to an app-created column so they can be used for
coloring and stratifying everywhere else in the app.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from ..core.errors import require
from ..core.jsonresp import finite_list
from ..core.mv import cached_pca, pca_embedding
from ..core.registry import ModuleSpec
from ..core.sampling import random_subset
from ..core.session import Session, current
from .dataset import summary

router = APIRouter()

FIT_MAX = 200_000
DBSCAN_MAX = 30_000
SIL_MAX = 4000


Space = Literal["pcs", "variables"]


def _space(s: Session, n_pcs: int, space: Space = "pcs"):
    """(PCA model for display, matrix to cluster on, #PCs used or None, description)."""
    model = cached_pca(s, n_comp=max(n_pcs, 2))
    if space == "variables":
        Z = model.mv.X  # identical rows to the PCA scores, preprocessed (centred + scaled)
        return model, Z, None, f"all {Z.shape[1]} preprocessed variables"
    n_pcs = int(min(n_pcs, model.n_comp))
    return model, model.scores[:, :n_pcs], n_pcs, f"the first {n_pcs} principal components"


def _result(s: Session, model, labels: np.ndarray, column_name: str, extra: dict[str, Any]) -> dict[str, Any]:
    """Common payload: labels for display points, sizes, profiles, derived column."""
    emb = pca_embedding(s, model)
    disp = emb.display
    lab_str = np.where(labels < 0, "Noise", np.char.add("C", (labels + 1).astype(str))).astype(object)
    uniq = sorted(set(labels.tolist()), key=lambda v: (v < 0, v))
    levels = ["Noise" if u < 0 else f"C{u + 1}" for u in uniq]
    sizes = {lv: int(np.sum(lab_str == lv)) for lv in levels}
    # profiles: mean of scaled variables per cluster
    X = model.mv.X
    names = [v.name for v in model.mv.variables]
    prof = np.array([X[labels == u].mean(axis=0) for u in uniq]) if uniq else np.zeros((0, len(names)))
    # full-length derived column (rows outside the model -> 'Not modelled')
    full = np.full(s.n_rows, "Not modelled", dtype=object)
    full[model.mv.rows] = lab_str
    col = s.add_derived(column_name, full)
    rows = model.mv.rows[disp]
    ndisp = min(model.n_comp, 10)
    # cluster centres shown in the score plot = mean score of the members (a linear projection,
    # so this equals the projected centroid whether clustering ran on PCs or on all variables)
    centers = [model.scores[labels == u, :ndisp].mean(axis=0) for u in uniq if u >= 0]
    return {
        "centers": finite_list(np.array(centers), 5) if centers else [],
        "center_levels": [lv for lv in levels if lv != "Noise"],
        "labels": lab_str[disp].tolist(), "levels": levels, "sizes": sizes,
        "coords": finite_list(model.scores[disp][:, : min(model.n_comp, 10)], 5),
        "axes": [f"PC{i + 1}" for i in range(min(model.n_comp, 10))],
        "r2x": finite_list(model.r2x[:10], 4),
        "rows": rows.tolist(), "obs": s.obs_labels(rows),
        "profiles": {"names": names, "roles": [v.role for v in model.mv.variables], "levels": levels, "matrix": finite_list(prof, 4)},
        "column": col, "summary": summary(s), "n_obs": int(labels.size), **extra,
    }


def _silhouette(Z: np.ndarray, labels: np.ndarray) -> float | None:
    ok = labels >= 0
    if len(set(labels[ok].tolist())) < 2:
        return None
    idx = np.flatnonzero(ok)
    idx = idx[random_subset(idx.size, SIL_MAX, 11)]
    if len(set(labels[idx].tolist())) < 2:
        return None
    return float(silhouette_score(Z[idx], labels[idx]))


# ----------------------------------------------------------------------------- k-means
class KMeansReq(BaseModel):
    space: Space = "pcs"
    n_pcs: int = 3
    k: int = 3
    scan: bool = True
    k_max: int = 10
    seed: int = 0


def _kmeans(k: int, n: int, seed: int, n_init: int = 10):
    if n > FIT_MAX:
        return MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096)
    return KMeans(n_clusters=k, random_state=seed, n_init=n_init)


@router.post("/kmeans")
def kmeans(req: KMeansReq):
    s = current()
    model, Z, n_pcs, space_desc = _space(s, req.n_pcs, req.space)
    n = Z.shape[0]
    require(n >= 3, "Too few observations for clustering.")
    k = int(np.clip(req.k, 2, min(30, n - 1)))
    scan = None
    if req.scan:
        sub = Z[random_subset(n, 50000, 5)]
        ks, inertia, sil = [], [], []
        for kk in range(2, int(min(req.k_max, sub.shape[0] - 1)) + 1):
            km = _kmeans(kk, sub.shape[0], req.seed, n_init=3).fit(sub)
            ks.append(kk)
            inertia.append(float(km.inertia_))
            sil.append(_silhouette(sub, km.labels_))
        best = ks[int(np.nanargmax([v if v is not None else -1 for v in sil]))] if ks else k
        scan = {"k": ks, "inertia": inertia, "silhouette": sil, "best_k": best}
    km = _kmeans(k, n, req.seed).fit(Z)
    labels = km.labels_.astype(int)
    # relabel by size (C1 = largest) for stable colors
    order = np.argsort(-np.bincount(labels, minlength=k))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    labels = remap[labels]
    extra = {
        "method": "kmeans", "k": k, "n_pcs": n_pcs, "space": req.space, "space_desc": space_desc, "scan": scan, "silhouette": _silhouette(Z, labels),
    }
    return _result(s, model, labels, "k-means cluster", extra)


# ----------------------------------------------------------------------------- density based
class DensityReq(BaseModel):
    space: Space = "pcs"
    n_pcs: int = 3
    method: Literal["dbscan", "hdbscan"] = "dbscan"
    eps: float | None = None
    min_samples: int = 10
    min_cluster_size: int = 25


def _kdist(Z: np.ndarray, k: int) -> dict[str, Any]:
    sub = Z[random_subset(Z.shape[0], 5000, 7)]
    k = int(min(max(k, 2), sub.shape[0] - 1))
    nn = NearestNeighbors(n_neighbors=k).fit(sub)
    d = np.sort(nn.kneighbors(sub)[0][:, -1])
    # knee: point furthest from the line joining first and last point
    x = np.linspace(0, 1, d.size)
    y = (d - d[0]) / (d[-1] - d[0]) if d[-1] > d[0] else np.zeros_like(d)
    knee = int(np.argmax(x - y)) if d.size > 2 else 0
    pick = np.unique(np.linspace(0, d.size - 1, min(d.size, 400)).astype(int))
    return {"x": pick.tolist(), "y": finite_list(d[pick], 6), "suggested_eps": float(d[knee]) if d.size else 0.5, "knee": knee}


@router.post("/density")
def density(req: DensityReq):
    s = current()
    model, Z, n_pcs, space_desc = _space(s, req.n_pcs, req.space)
    n = Z.shape[0]
    require(n >= 5, "Too few observations for clustering.")
    kd = _kdist(Z, req.min_samples)
    fit_idx = random_subset(n, DBSCAN_MAX, 9)
    Zf = Z[fit_idx]
    eps = float(req.eps) if req.eps and req.eps > 0 else kd["suggested_eps"]
    if req.method == "dbscan":
        algo = DBSCAN(eps=eps, min_samples=int(max(2, req.min_samples))).fit(Zf)
        lab_f = algo.labels_
        core = Zf[algo.core_sample_indices_] if len(algo.core_sample_indices_) else np.empty((0, Z.shape[1]))
        core_lab = lab_f[algo.core_sample_indices_] if len(algo.core_sample_indices_) else np.empty(0, dtype=int)
    else:
        algo = HDBSCAN(min_cluster_size=int(max(2, req.min_cluster_size)), min_samples=int(max(1, req.min_samples)), copy=True).fit(Zf)
        lab_f = algo.labels_
        core = Zf[lab_f >= 0]
        core_lab = lab_f[lab_f >= 0]
    labels = np.full(n, -1, dtype=int)
    labels[fit_idx] = lab_f
    rest = np.setdiff1d(np.arange(n), fit_idx)
    note = None
    if rest.size and core.shape[0]:
        nn = NearestNeighbors(n_neighbors=1).fit(core)
        dist, ind = nn.kneighbors(Z[rest])
        radius = eps if req.method == "dbscan" else np.percentile(nn.kneighbors(core, 2)[0][:, 1], 95) * 2
        labels[rest] = np.where(dist[:, 0] <= radius, core_lab[ind[:, 0]], -1)
        note = f"Fitted on a sample of {fit_idx.size:,} observations; the rest were assigned to the nearest core point."
    # relabel clusters by size
    pos = labels >= 0
    if pos.any():
        counts = np.bincount(labels[pos])
        order = np.argsort(-counts)
        remap = np.empty(counts.size, dtype=int)
        remap[order] = np.arange(counts.size)
        labels[pos] = remap[labels[pos]]
    n_clusters = int(len(set(labels[pos].tolist())))
    extra = {
        "method": req.method, "eps": eps, "n_pcs": n_pcs, "space": req.space, "space_desc": space_desc, "kdist": kd, "n_clusters": n_clusters,
        "n_noise": int(np.sum(labels < 0)), "silhouette": _silhouette(Z, labels), "note": note,
    }
    col = "DBSCAN cluster" if req.method == "dbscan" else "HDBSCAN cluster"
    return _result(s, model, labels, col, extra)


MODULE = ModuleSpec(id="cluster", title="Clustering", router=router, order=40, description="k-means, DBSCAN and HDBSCAN in PCA space.")
