"""Generic operations on any observation map (PCA / PLS scores, t-SNE ...):
coloring, lasso / box selection into named groups, and group contribution plots."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from ..core import colorby
from ..core.errors import UserError, require
from ..core.jsonresp import finite_list
from ..core.mv import cached_pca, get_embedding, group_contribution
from ..core.registry import ModuleSpec
from ..core.sampling import points_in_polygon
from ..core.session import current
from .dataset import summary

router = APIRouter()


class ColorReq(BaseModel):
    model: str
    column: str | None = None


@router.post("/color")
def color(req: ColorReq):
    s = current()
    emb = get_embedding(s, req.model)
    rows = emb.rows[emb.display]
    return {"model": req.model, "color": colorby.encode(s, req.column, rows)}


class Poly(BaseModel):
    x: list[float]
    y: list[float]


class SelectReq(BaseModel):
    model: str
    axes: list[int] = [0, 1]
    polygon: Poly | None = None
    range: Poly | None = None  # box select: x=[x0,x1], y=[y0,y1]
    points: list[int] | None = None  # display positions (fallback)
    name: str | None = None


@router.post("/select")
def select(req: SelectReq):
    s = current()
    emb = get_embedding(s, req.model)
    a, b = req.axes[0], req.axes[1] if len(req.axes) > 1 else 1
    require(0 <= a < emb.coords.shape[1] and 0 <= b < emb.coords.shape[1], "Invalid axes for selection.")
    x, y = emb.coords[:, a], emb.coords[:, b]
    if req.polygon and len(req.polygon.x) >= 3:
        mask = points_in_polygon(x, y, req.polygon.x, req.polygon.y)
    elif req.range and len(req.range.x) == 2 and len(req.range.y) == 2:
        x0, x1 = sorted(req.range.x)
        y0, y1 = sorted(req.range.y)
        mask = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    elif req.points:
        mask = np.zeros(emb.coords.shape[0], dtype=bool)
        pts = np.asarray(req.points, dtype=int)
        pts = pts[(pts >= 0) & (pts < emb.display.size)]
        mask[emb.display[pts]] = True
    else:
        raise UserError("Nothing selected.", "Draw a lasso or box around points in the plot.")
    rows = emb.rows[mask]
    require(rows.size > 0, "No observations inside the selection.")
    sel = s.add_selection(rows, req.name, source=req.model)
    return {"selection": sel.to_json(), "summary": summary(s)}


class ContribReq(BaseModel):
    group: str
    reference: str = "rest"  # 'rest' | 'all' | selection id
    method: Literal["weighted", "difference", "effect"] = "weighted"
    comps: list[int] = [0, 1]


@router.post("/contribution")
def contribution(req: ContribReq):
    s = current()
    try:
        model = get_embedding(s, "pca").extra["model"]  # the model the user is looking at
    except UserError:
        model = cached_pca(s)
    rows = model.mv.rows
    pos_of = np.full(s.n_rows, -1, dtype=int)
    pos_of[rows] = np.arange(rows.size)
    g = s.get_selection(req.group)
    gpos = pos_of[g.rows]
    gpos = gpos[gpos >= 0]
    require(gpos.size > 0, f"None of the observations in '{g.name}' are part of the current model.",
            "Row filters or dropped rows may have removed them.")
    if req.reference == "all":
        rpos = np.arange(rows.size)
        ref_name = "all observations"
    elif req.reference == "rest":
        m = np.ones(rows.size, dtype=bool)
        m[gpos] = False
        rpos = np.flatnonzero(m)
        ref_name = "the rest"
    else:
        r = s.get_selection(req.reference)
        rpos = pos_of[r.rows]
        rpos = rpos[rpos >= 0]
        ref_name = r.name
    require(rpos.size > 0, "The reference set is empty.")
    res = group_contribution(model, gpos, rpos, req.comps, req.method)
    return {
        "group": g.to_json(), "reference": ref_name, "n_group": int(gpos.size), "n_ref": int(rpos.size),
        "names": res["names"], "roles": res["roles"], "values": finite_list(res["values"], 6), "p": res["p"],
        "unit": res["unit"], "method": req.method, "comps": req.comps,
    }


MODULE = ModuleSpec(id="embed", title="Observation maps", router=router, order=90)
