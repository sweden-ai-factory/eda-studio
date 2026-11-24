"""t-SNE maps of the observations (on PCA scores or scaled variables)."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from sklearn.manifold import TSNE

from ..core.errors import require
from ..core.jsonresp import finite_list
from ..core.mv import Embedding, cached_pca, store_embedding
from ..core.prep import model_matrix
from ..core.registry import ModuleSpec
from ..core.sampling import random_subset
from ..core.session import current

router = APIRouter()


class TSNEReq(BaseModel):
    input: Literal["pcs", "variables"] = "pcs"
    n_pcs: int = 10
    perplexity: float = 30
    max_rows: int = 5000
    seed: int = 0
    early_exaggeration: float = 12.0


@router.post("/run")
def run(req: TSNEReq):
    s = current()
    t0 = time.time()
    if req.input == "pcs":
        model = cached_pca(s, n_comp=max(2, req.n_pcs))
        Z = model.scores[:, : min(req.n_pcs, model.n_comp)]
        rows_all = model.mv.rows
        source = f"first {Z.shape[1]} principal components"
    else:
        mv = model_matrix(s)
        Z = mv.X
        rows_all = mv.rows
        source = f"{Z.shape[1]} scaled variables"
    n = Z.shape[0]
    require(n >= 10, "t-SNE needs at least 10 observations.")
    max_rows = int(np.clip(req.max_rows, 100, 30000))
    pick = random_subset(n, max_rows, req.seed)
    Zs = Z[pick]
    perp = float(np.clip(req.perplexity, 2, max(2, (Zs.shape[0] - 1) / 3)))
    try:  # openTSNE (FFT accelerated) is much faster for large n; sklearn as fallback
        from openTSNE import TSNE as OpenTSNE

        res = OpenTSNE(perplexity=perp, n_jobs=-1, random_state=req.seed, initialization="pca",
                       early_exaggeration=req.early_exaggeration).fit(np.ascontiguousarray(Zs, dtype=float))
        Y, kl, engine = np.asarray(res), float(res.kl_divergence), "openTSNE"
    except ImportError:
        ts = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=req.seed,
                  early_exaggeration=req.early_exaggeration, method="barnes_hut")
        Y, kl, engine = ts.fit_transform(Zs), float(ts.kl_divergence_), "scikit-learn"
    rows = rows_all[pick]
    emb = Embedding(key="tsne", title="t-SNE", coords=Y, rows=rows, axes=["t-SNE 1", "t-SNE 2"],
                    version=s.version, display=np.arange(rows.size))
    store_embedding(s, emb)
    return {
        "coords": finite_list(Y, 4), "rows": rows.tolist(), "labels": s.obs_labels(rows),
        "n_used": int(rows.size), "n_total": int(n), "perplexity": perp, "source": source,
        "kl": kl, "engine": engine, "seconds": round(time.time() - t0, 1),
        "sampled": bool(rows.size < n),
    }


MODULE = ModuleSpec(id="tsne", title="t-SNE", router=router, order=50, description="Non-linear neighbour embedding of the observations.")
